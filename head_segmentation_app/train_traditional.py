"""Build and calibrate the traditional sperm-head pipeline.

This is intentionally not a neural-network trainer.  It uses the existing
frame-level bounding-box annotations to crop candidate sperm regions, runs the
classical preprocessing/threshold/connected-component segmenter, and writes
the resulting ROI/masks plus a CSV quality report.  The small parameter sweep
selects the threshold candidate that best satisfies the annotated candidate
box constraints; no model weights are created or loaded.
"""
from __future__ import annotations

import argparse
import csv
import copy
import json
import sys
from pathlib import Path

import cv2
import yaml

ROOT = Path(__file__).resolve().parents[1]
SRC = ROOT / "src"
if str(SRC) not in sys.path:
    sys.path.insert(0, str(SRC))

from sperm_morphology.crop import crop_roi
from sperm_morphology.dataset import load_config, load_dataset
from sperm_morphology.preprocess import preprocess_roi
from sperm_morphology.segment_head import segment_head, save_mask_result
from sperm_morphology.utils import read_image_unicode, write_image_unicode


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Train/calibrate the traditional crop + sperm-head segmentation pipeline."
    )
    parser.add_argument("--config", default="configs/morphology.yaml")
    parser.add_argument("--image-dir", action="append", default=[], help="image directory; repeat for multiple folders")
    parser.add_argument("--label-dir", default=None, help="shared directory containing frame-level .txt labels")
    parser.add_argument("--output", default="outputs/traditional_training")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--max-samples", type=int, default=0, help="0 means all annotated targets")
    parser.add_argument("--save-overlays", action="store_true")
    parser.add_argument("--no-sweep", action="store_true", help="use config as-is; skip calibration sweep")
    return parser.parse_args()


def _score(result: dict, roi_info: dict) -> float:
    """Unsupervised score using only the frame-level candidate box."""
    if result is None:
        return -1.0
    area = float(result.get("area", 0.0))
    target = roi_info.get("target_bbox_local") or [0, 0, 1, 1]
    tx1, ty1, tx2, ty2 = map(float, target)
    target_area = max((tx2 - tx1) * (ty2 - ty1), 1.0)
    center = result.get("center") or [0.0, 0.0]
    inside = tx1 <= float(center[0]) <= tx2 and ty1 <= float(center[1]) <= ty2
    ratio = area / target_area
    # Prefer a compact region centered in the annotated sperm candidate.
    area_term = max(0.0, 1.0 - abs(ratio - 1.0) / 3.0)
    return (2.0 if inside else 0.0) + area_term


def _candidate_configs(config: dict) -> list[dict]:
    base = copy.deepcopy(config)
    if base.get("segmentation", {}).get("method") in {"traditional", "threshold", "classical"}:
        pass
    configs = []
    for method in ("otsu_binary", "otsu_binary_inv", "adaptive_binary", "adaptive_binary_inv"):
        item = copy.deepcopy(base)
        item.setdefault("segmentation", {})["preferred_method"] = method
        configs.append(item)
    return configs


def _run_one(sample: dict, config: dict, output: Path, save_overlays: bool) -> dict:
    image = read_image_unicode(sample["image_path"])
    if image is None:
        raise FileNotFoundError(sample["image_path"])
    roi_info = crop_roi(image, sample["bbox"], config, sample["image_id"], sample["target_id"])
    roi_pre = preprocess_roi(roi_info["roi"], config)
    mask, quality = segment_head(roi_pre, roi_info["target_bbox_local"], config)

    stem = f"{sample['image_id']}_target{sample['target_id']}"
    roi_dir, mask_dir = output / "rois", output / "masks"
    before_dir, overlay_dir = output / "before", output / "after"
    roi_dir.mkdir(parents=True, exist_ok=True)
    mask_dir.mkdir(parents=True, exist_ok=True)
    write_image_unicode(roi_dir / f"{stem}.png", roi_info["roi"])
    mask_path = save_mask_result(mask, quality, {"data": {"output_dir": str(output)}}, sample["image_id"], sample["target_id"])

    row = {
        "image_id": sample["image_id"], "target_id": sample["target_id"],
        "image_path": sample["image_path"], "bbox": sample["bbox"],
        "success": bool(quality.get("success", False)), "method": quality.get("method", ""),
        "reason": quality.get("reason", ""), "area": quality.get("area", 0),
        "region_score": quality.get("region_score", 0), "mask_path": mask_path,
    }
    if save_overlays:
        before_dir.mkdir(parents=True, exist_ok=True)
        before = image.copy()
        cv2.rectangle(
            before,
            tuple(map(int, sample["bbox"][:2])),
            tuple(map(int, sample["bbox"][2:])),
            (0, 165, 255),
            2,
        )
        cv2.putText(before, "before: annotated candidate", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 165, 255), 1, cv2.LINE_AA)
        write_image_unicode(before_dir / f"{stem}.png", before)

    if save_overlays and mask is not None:
        overlay_dir.mkdir(parents=True, exist_ok=True)
        canvas = image.copy()
        rx1, ry1, _, _ = map(int, roi_info["roi_bbox_global"])
        contours, _ = cv2.findContours((mask > 0).astype("uint8") * 255, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
        cv2.rectangle(canvas, tuple(map(int, sample["bbox"][:2])), tuple(map(int, sample["bbox"][2:])), (0, 165, 255), 1)
        for contour in contours:
            cv2.drawContours(canvas, [contour + [rx1, ry1]], -1, (0, 255, 0), 1)
        cv2.putText(canvas, "after: traditional head mask", (10, 24), cv2.FONT_HERSHEY_SIMPLEX, 0.55, (0, 255, 0), 1, cv2.LINE_AA)
        write_image_unicode(overlay_dir / f"{stem}.png", canvas)
    return row


def _evaluate_config(samples: list[dict], config: dict) -> float:
    total = 0.0
    for sample in samples:
        image = read_image_unicode(sample["image_path"])
        if image is None:
            continue
        roi_info = crop_roi(image, sample["bbox"], config)
        roi_pre = preprocess_roi(roi_info["roi"], config)
        mask, quality = segment_head(roi_pre, roi_info["target_bbox_local"], config)
        total += _score(quality if mask is not None else None, roi_info)
    return total / max(len(samples), 1)


def _load_folder_samples(image_dir: str, label_dir: str, config: dict) -> list[dict]:
    """Load TXT frame boxes or LabelMe JSON polygons as candidate boxes."""
    local = copy.deepcopy(config)
    local["data"]["image_dir"] = image_dir
    local["data"]["label_dir"] = label_dir
    txt_samples = load_dataset(local)
    if txt_samples:
        return txt_samples

    samples = []
    for image_path in sorted(Path(image_dir).glob("*.jpg")):
        json_path = Path(label_dir) / f"{image_path.stem}.json"
        if not json_path.exists():
            continue
        data = json.loads(json_path.read_text(encoding="utf-8"))
        target_id = 0
        for shape in data.get("shapes", []):
            points = shape.get("points") or []
            if len(points) < 2:
                continue
            xs = [float(point[0]) for point in points]
            ys = [float(point[1]) for point in points]
            samples.append({
                "image_path": str(image_path), "label_path": str(json_path),
                "image_id": image_path.stem, "target_id": target_id,
                "bbox": [min(xs), min(ys), max(xs), max(ys)],
            })
            target_id += 1
    return samples


def main() -> None:
    args = parse_args()
    config = load_config(args.config)
    config.setdefault("segmentation", {})["method"] = "traditional"
    config.setdefault("deep_segmentation", {})["enabled"] = False
    image_dirs = args.image_dir or [config["data"]["image_dir"]]
    label_dir = args.label_dir or config["data"]["label_dir"]
    samples = []
    for image_dir in image_dirs:
        local_config = copy.deepcopy(config)
        local_config["data"]["image_dir"] = image_dir
        local_config["data"]["label_dir"] = label_dir
        folder_tag = Path(image_dir).name
        for sample in _load_folder_samples(image_dir, label_dir, local_config):
            # Keep outputs unique if different folders contain the same frame name.
            sample["image_id"] = f"{folder_tag}_{sample['image_id']}"
            samples.append(sample)
    if args.max_samples > 0:
        samples = samples[: args.max_samples]
    if not samples:
        raise RuntimeError("No image/label pairs were found; check configs/morphology.yaml paths.")

    output = Path(args.output)
    candidates = [config] if args.no_sweep else _candidate_configs(config)
    calibration_samples = samples[: min(len(samples), 200)]
    scores = [_evaluate_config(calibration_samples, candidate) for candidate in candidates]
    best_index = max(range(len(candidates)), key=lambda index: scores[index])
    selected_config = candidates[best_index]
    print(f"selected traditional method: {selected_config['segmentation'].get('preferred_method', 'auto')} (score={scores[best_index]:.4f})")
    rows = []
    for index, sample in enumerate(samples, 1):
        try:
            row = _run_one(sample, selected_config, output, args.save_overlays)
            rows.append(row)
        except Exception as exc:
            rows.append({"image_id": sample["image_id"], "target_id": sample["target_id"], "success": False, "reason": str(exc)})
        if index % 100 == 0 or index == len(samples):
            print(f"processed {index}/{len(samples)}")

    output.mkdir(parents=True, exist_ok=True)
    with (output / "traditional_config.yaml").open("w", encoding="utf-8") as handle:
        yaml.safe_dump(selected_config, handle, allow_unicode=True, sort_keys=False)
    with (output / "traditional_training_report.csv").open("w", newline="", encoding="utf-8") as handle:
        fields = sorted({key for row in rows for key in row})
        writer = csv.DictWriter(handle, fieldnames=fields)
        writer.writeheader()
        writer.writerows(rows)
    success = sum(bool(row.get("success")) for row in rows)
    print(f"finished: {success}/{len(rows)} successful")
    print(f"report: {output / 'traditional_training_report.csv'}")
    print(f"selected config: {output / 'traditional_config.yaml'}")


if __name__ == "__main__":
    main()
