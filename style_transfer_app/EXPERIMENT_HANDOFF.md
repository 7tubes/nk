# 风格转换路线实验交接说明

## 1. 已定位的代码

当前分支为 `style-transformation`，风格转换模块位于 `style_transfer_app/`：

- `train.py`：自实现的 CycleGAN 式无配对训练入口。
- `infer.py`：加载 `G_stain2transparent`，将染色图像转换为透明/DIC-like 风格。
- `extract_stain_heads.py`：从染色多精子图像中按颜色、连通域和形态学规则提取头部 patch，并同步生成二值 mask 与 YOLO 框标签。
- `prepare_segmentation_dataset.py`：新增的数据桥接脚本，将风格转换输出与头部 mask 转为 YOLOv8-Seg 数据集。

当前头部分割主模块位于 `head_segmentation_app/`，训练入口为 `train_yolo_seg.py`，原流程使用 LabelMe polygon 转 YOLOv8-Seg。

## 2. 当前数据清点

截至 2026 年 12 月 17 日，本地工作区中已发现：

| 数据目录 | 数量 | 用途 |
|---|---:|---|
| `datasets/stain` | 300 张 JPG，示例尺寸 1280×1024 | 染色多精子原图 |
| `datasets/stain_heads` | 300 张 PNG，尺寸 256×256 | 自动提取的单头部染色 patch |
| `datasets/stain_head_masks` | 300 张 PNG | 与单头部 patch 对齐的二值 mask |
| `datasets/stain_head_labels` | 300 个 TXT | 单头部 patch 的 YOLO 框标签 |
| `datasets/stain_head_debug` | 412 个调试文件，约 32 MB | 自动提取过程的 debug、mask 和得分图 |
| `datasets/transparent` | 300 张 JPG，示例尺寸 640×480 | 透明/DIC-like 目标域图像 |
| `datasets/transparent_labels` | 300 个 TXT，合计 1781 个框 | 目标域图像中的头部框，仅用于训练时引导裁剪 |

本次整理已解除 `style_transfer_app/datasets/` 下数据文件的 Git 忽略规则，完整数据集可以随代码提交；训练 checkpoint 和推理输出仍保持忽略，避免把生成权重和临时结果提交到仓库。`style_transfer_app/checkpoints/` 当前为空，因此本地没有可直接推理的风格转换权重。

完整 `datasets/` 目录现已解除 Git 忽略规则，提交后合作成员可直接获得上述原始图像、头部 patch、mask、标签和调试文件。

## 3. 现有方法的实际流程

```text
染色多精子图像
  -> extract_stain_heads.py
  -> 单头部染色 patch + 自动二值 mask
  -> train.py 的无配对 CycleGAN
  -> infer.py 生成单头部透明/DIC-like patch
  -> prepare_segmentation_dataset.py
  -> YOLOv8-Seg 头部分割训练
```

`train.py` 的两个域并不是一一对应的：

- 染色域默认使用 `stain_heads/`，每张图是一个 256×256 的单头部 patch。
- 目标域默认使用 `transparent/`，每张图是多精子显微图；训练时读取 `transparent_labels/`，优先在某个头部附近裁剪 256×256 区域。
- 训练目标由对抗损失、循环一致性损失和 identity 损失共同构成。
- 推理时只加载 `G_stain2transparent`，输出文件名为 `<原文件名>_transparent.png`。

## 4. 需要在论文中客观说明的边界

1. 该路线的核心作用是进行成像风格迁移，代码采用的是 CycleGAN 思路，方法本身没有明显结构创新。
2. 染色域头部 patch 与 mask 来自 `extract_stain_heads.py` 的颜色和连通域规则，属于自动提取/伪标注结果，不等同于人工精确标注。
3. 风格转换训练采用无配对数据，因此生成图像与目标域图像没有像素级对应关系。
4. 当前代码的风格转换输入主要是单头部 patch，不能直接证明它已经完成了多精子整幅图像上的头部实例分割。
5. 风格转换后训练分割模型时，应使用同一批独立人工标注测试集评价，不能只比较各自训练集上的 loss 或可视化效果。
6. 当前仓库没有旧的 checkpoint，也没有训练日志，所以不能根据现有文件回填历史训练轮数、最终 loss 或准确率；这些数值需要重新训练后记录。

## 5. 推荐的复现实验顺序

### 5.1 先确认环境

建议在实验室电脑上使用 Python 3.10 或 3.11，并确认 PyTorch、Torchvision、OpenCV、Pillow、tqdm 和 Ultralytics 可导入。当前这台机器的 `python.exe` 只是 WindowsApps 占位入口，无法启动解释器，因此尚未开始训练。

### 5.2 训练风格转换模型

队友电脑有 GPU 时，从项目根目录运行 `style_transfer_app/README.md` 中“有 GPU 电脑的正式训练与日志”一节的命令，使用 `--device cuda` 和输出目录 `style_transfer_app/checkpoints/gpu_full_01/`。训练完成后，`latest.pt` 可用于推理；`train_steps.csv`、`train_epochs.csv` 和 `sessions.jsonl` 用于保存训练过程。

### 5.3 生成风格转换数据

```powershell
python style_transfer_app\infer.py `
  --input style_transfer_app\datasets\stain_heads `
  --checkpoint style_transfer_app\checkpoints\cpu_full_01\latest.pt `
  --output style_transfer_app\outputs\style_transfer_heads `
  --grayscale
```

### 5.4 转换为分割训练集

```powershell
python style_transfer_app\prepare_segmentation_dataset.py `
  --images-dir style_transfer_app\outputs\style_transfer_heads `
  --masks-dir style_transfer_app\datasets\stain_head_masks `
  --output-dir style_transfer_app\segmentation_dataset_style_transfer `
  --val-ratio 0.2 `
  --seed 20261216
```

脚本会生成：

```text
segmentation_dataset_style_transfer/
  images/train, images/val
  labels/train, labels/val
  dataset.yaml
  manifest.json
  summary.json
```

`manifest.json` 用于追踪每一个风格转换图像对应的原始 mask，`summary.json` 用于论文记录样本数、划分和跳过原因。

### 5.5 训练 YOLOv8-Seg

训练入口已增加 `--dataset-yaml` 参数。建议使用独立的实验名称：

```powershell
python head_segmentation_app\train_yolo_seg.py `
  --no-prepare `
  --dataset-yaml style_transfer_app\segmentation_dataset_style_transfer\dataset.yaml `
  --model yolov8n-seg.pt `
  --epochs 120 `
  --imgsz 640 `
  --batch 4 `
  --name sperm_head_seg_style_transfer
```

## 6. 三种方法比较时的控制变量

- 使用相同的 YOLOv8-Seg 主干、输入尺寸、训练轮数、优化器和随机种子。
- 尽量使用同一批独立人工标注测试图像，统一计算 box/mask Precision、Recall、mAP50、mAP50-95 和推理时间。
- 对风格转换路线额外记录生成图像的视觉质量、头部轮廓保持情况、背景伪影和 mask 偏移。
- 论文中把自动提取 mask 的误差、无配对训练的不确定性、单头部 patch 与整幅多精子图像之间的域差异列为局限性。
- 最终采用人工框选或人工 polygon 标注路线时，应明确说明其标注成本较高，但监督信号更直接，最终效果更稳定；具体结论要以同一测试集的实测指标为准。

## 7. 当前待办

1. 在队友电脑确认 CUDA 版 PyTorch 可用，并确认 `torch.cuda.is_available()` 输出为 `True`。
2. 按 README 中的 GPU 正式命令训练，检查 sample 图像是否保留头部结构且完成灰度/DIC 风格迁移。
3. 运行完整训练并归档 checkpoint、日志和 sample 图像。
4. 生成风格转换数据并运行新增的数据转换脚本。
5. 在固定测试集上训练和评价分割模型，记录可用于论文的定量结果。
