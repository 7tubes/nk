from __future__ import annotations

import argparse
import json
import random
import shutil
from pathlib import Path

import cv2
import numpy as np


ROOT = Path(__file__).resolve().parent
IMAGE_EXTENSIONS = {".jpg", ".jpeg", ".png", ".bmp", ".tif", ".tiff"}


def read_image(path: Path, flags: int) -> np.ndarray | None:
    data = np.fromfile(str(path), dtype=np.uint8)
    if data.size == 0:
        return None
    return cv2.imdecode(data, flags)


def write_image(path: Path, image: np.ndarray) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    suffix = path.suffix or ".png"
    ok, encoded = cv2.imencode(suffix, image)
    if not ok:
        raise OSError(f"failed to encode image: {path}")
    encoded.tofile(str(path))


def find_translated_image(images_dir: Path, mask_stem: str, suffix: str) -> Path | None:
    translated_stem = f"{mask_stem}{suffix}"
    for extension in IMAGE_EXTENSIONS:
        candidate = images_dir / f"{translated_stem}{extension}"
        if candidate.exists():
            return candidate
    return next(
        (
            path
            for path in images_dir.iterdir()
            if path.is_file() and path.stem == translated_stem and path.suffix.lower() in IMAGE_EXTENSIONS
        ),
        None,
    )


def mask_to_polygons(mask: np.ndarray, min_area: float) -> list[np.ndarray]:
    binary = np.where(mask > 0, 255, 0).astype(np.uint8)
    contours, _ = cv2.findContours(binary, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    polygons = []
    for contour in contours:
        if cv2.contourArea(contour) < min_area:
            continue
        epsilon = max(0.5, 0.002 * cv2.arcLength(contour, closed=True))
        polygon = cv2.approxPolyDP(contour, epsilon, closed=True).reshape(-1, 2)
        if polygon.shape[0] >= 3:
            polygons.append(polygon.astype(np.float32))
    return polygons


def polygon_to_yolo_line(polygon: np.ndarray, width: int, height: int) -> str:
    points = polygon.copy()
    points[:, 0] = np.clip(points[:, 0] / float(width), 0.0, 1.0)
    points[:, 1] = np.clip(points[:, 1] / float(height), 0.0, 1.0)
    values = " ".join(f"{value:.8f}" for value in points.reshape(-1))
    return f"0 {values}"


def reset_dataset(output_dir: Path) -> None:
    for split in ("train", "val"):
        for kind in ("images", "labels"):
            path = output_dir / kind / split
            if path.exists():
                shutil.rmtree(path)
            path.mkdir(parents=True, exist_ok=True)


def write_dataset_yaml(output_dir: Path) -> Path:
    yaml_path = output_dir / "dataset.yaml"
    dataset_path = output_dir.resolve().as_posix()
    yaml_path.write_text(
        f'path: "{dataset_path}"\n'
        "train: images/train\n"
        "val: images/val\n"
        "test: images/val\n"
        "nc: 1\n"
        "names:\n"
        "  - head\n",
        encoding="utf-8",
    )
    return yaml_path


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser(
        description="Build a YOLOv8-Seg dataset from translated head patches and binary masks."
    )
    parser.add_argument("--images-dir", default=str(ROOT / "outputs"))
    parser.add_argument("--masks-dir", default=str(ROOT / "datasets" / "stain_head_masks"))
    parser.add_argument("--output-dir", default=str(ROOT / "segmentation_dataset_style_transfer"))
    parser.add_argument("--translated-suffix", default="_transparent")
    parser.add_argument("--val-ratio", type=float, default=0.2)
    parser.add_argument("--seed", type=int, default=20261216)
    parser.add_argument("--min-area", type=float, default=6.0)
    parser.add_argument("--clean", action=argparse.BooleanOptionalAction, default=True)
    return parser.parse_args()


def main() -> None:
    args = parse_args()
    images_dir = Path(args.images_dir)
    masks_dir = Path(args.masks_dir)
    output_dir = Path(args.output_dir)

    if not images_dir.exists():
        raise FileNotFoundError(f"translated image directory not found: {images_dir}")
    if not masks_dir.exists():
        raise FileNotFoundError(f"mask directory not found: {masks_dir}")
    if not 0.0 < args.val_ratio < 1.0:
        raise ValueError("val-ratio must be between 0 and 1")

    mask_paths = sorted(
        path for path in masks_dir.iterdir() if path.is_file() and path.suffix.lower() in IMAGE_EXTENSIONS
    )
    samples = []
    skipped = {"missing_image": 0, "unreadable_image": 0, "unreadable_mask": 0, "size_mismatch": 0, "empty_mask": 0}

    for mask_path in mask_paths:
        image_path = find_translated_image(images_dir, mask_path.stem, args.translated_suffix)
        if image_path is None:
            skipped["missing_image"] += 1
            continue
        image = read_image(image_path, cv2.IMREAD_COLOR)
        mask = read_image(mask_path, cv2.IMREAD_GRAYSCALE)
        if image is None:
            skipped["unreadable_image"] += 1
            continue
        if mask is None:
            skipped["unreadable_mask"] += 1
            continue
        if image.shape[:2] != mask.shape[:2]:
            skipped["size_mismatch"] += 1
            continue
        polygons = mask_to_polygons(mask, args.min_area)
        if not polygons:
            skipped["empty_mask"] += 1
            continue
        samples.append({"mask_path": str(mask_path), "image_path": str(image_path), "image": image, "polygons": polygons})

    if len(samples) < 2:
        raise ValueError("fewer than two usable translated image/mask pairs")

    rng = random.Random(args.seed)
    rng.shuffle(samples)
    val_count = max(1, int(round(len(samples) * args.val_ratio)))
    val_count = min(val_count, len(samples) - 1)
    split_samples = {"val": samples[:val_count], "train": samples[val_count:]}

    if args.clean:
        reset_dataset(output_dir)
    else:
        for split in ("train", "val"):
            for kind in ("images", "labels"):
                (output_dir / kind / split).mkdir(parents=True, exist_ok=True)

    manifest = []
    counts = {}
    for split, split_items in split_samples.items():
        item_count = 0
        polygon_count = 0
        for item in split_items:
            stem = Path(item["mask_path"]).stem
            image_target = output_dir / "images" / split / f"{stem}.png"
            label_target = output_dir / "labels" / split / f"{stem}.txt"
            write_image(image_target, item["image"])
            height, width = item["image"].shape[:2]
            lines = [polygon_to_yolo_line(polygon, width, height) for polygon in item["polygons"]]
            label_target.write_text("\n".join(lines) + "\n", encoding="utf-8")
            manifest.append({
                "split": split,
                "source_mask": item["mask_path"],
                "translated_image": item["image_path"],
                "image": str(image_target),
                "label": str(label_target),
                "polygon_count": len(lines),
            })
            item_count += 1
            polygon_count += len(lines)
        counts[split] = {"images": item_count, "polygons": polygon_count}

    output_dir.mkdir(parents=True, exist_ok=True)
    dataset_yaml = write_dataset_yaml(output_dir)
    summary = {
        "images_dir": str(images_dir),
        "masks_dir": str(masks_dir),
        "output_dir": str(output_dir),
        "translated_suffix": args.translated_suffix,
        "val_ratio": args.val_ratio,
        "seed": args.seed,
        "min_area": args.min_area,
        "source_masks": len(mask_paths),
        "usable_pairs": len(samples),
        "counts": counts,
        "skipped": skipped,
        "dataset_yaml": str(dataset_yaml),
    }
    (output_dir / "manifest.json").write_text(json.dumps(manifest, ensure_ascii=False, indent=2), encoding="utf-8")
    (output_dir / "summary.json").write_text(json.dumps(summary, ensure_ascii=False, indent=2), encoding="utf-8")
    print(json.dumps(summary, ensure_ascii=False, indent=2))


if __name__ == "__main__":
    main()
