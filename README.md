working station：（y/n）
qyt：n
ljr：n
dzh：n

常用git代码：
git pull：把github上其他人更新的代码版本更新过来
git push：把自己的修改上传到仓库git

task：
1）精子筛选（高倍率）
2）多目标跟踪算法（操作倍率）
3）精子姿态检测与调整
4）精子吸取

日志：
7.6-7.17task: 精子筛选（高倍率）

7.14：qyt：
今天主要完成精子形态筛选任务中“ROI 预处理”和“阈值分割候选生成”两部分代码。我的工作重点是把 dzh 后续裁剪出的精子候选 ROI 图像，先处理成适合分割的增强灰度图，再基于增强后的 ROI 生成多个头部分割候选 mask，为后续连通域筛选、精子头部特征提取和形态评分做准备。

目前主要编写和整理了以下 3 个 Python 文件：

1）`nk/src/sperm_morphology/preprocess.py`

作用：
该文件负责 ROI 图像预处理，也就是把原始候选区域图像处理成更适合分割的灰度增强图。由于显微图像中可能存在背景亮度不均、噪声、对比度低等问题，如果直接做阈值分割，容易把背景颗粒或尾部误分成头部，所以需要先做预处理。

核心函数：
`preprocess_roi(roi_gray, config)`

输入：
- `roi_gray`：dzh 裁剪得到的单个精子候选 ROI，可以是灰度图，也可以是 BGR/BGRA 图。
- `config`：预处理参数字典，例如去噪方式、卷积核大小、背景校正方式、CLAHE 对比度增强参数等。

主要处理流程：
- 检查输入图像是否合法。
- 将输入图像统一转换为单通道灰度图。
- 将灰度值归一化到 `0-255`。
- 使用 Gaussian 或 median blur 去噪。
- 使用大核 Gaussian blur 估计背景亮度，并通过除法或减法进行背景校正。
- 使用 CLAHE 增强局部对比度，使精子头部边缘更明显。

输出：
- `enhanced_roi`：经过归一化、去噪、背景校正和 CLAHE 增强后的 `uint8` 单通道灰度图。

预期效果：
- 提高精子头部和背景之间的对比度。
- 减少显微图像背景不均对分割的影响。
- 为后续 Otsu 和 adaptive threshold 分割提供更稳定的输入。

2）`nk/src/sperm_morphology/segment_head.py`

作用：
该文件目前只完成任务二的内容：根据预处理后的 ROI 图像生成多个二值分割候选结果。因为不同图像中精子头部可能表现为偏亮或偏暗，单一阈值方法不稳定，所以同时生成多种候选 mask，后续再由连通域筛选模块选择最像头部的一个。

核心函数：
`threshold_candidates(roi_pre, config=None)`

输入：
- `roi_pre`：由 `preprocess_roi()` 输出的预处理后 ROI 灰度图。
- `config`：阈值分割参数字典，例如自适应阈值方法、邻域大小、常数 C、阈值前轻微平滑核大小等。

当前实现的 4 种分割候选：
- `otsu_binary`：Otsu 正向阈值，适合目标比背景更亮的情况。
- `otsu_binary_inv`：Otsu 反向阈值，适合目标比背景更暗的情况。
- `adaptive_binary`：自适应阈值正向，适合局部亮度不均且目标偏亮的情况。
- `adaptive_binary_inv`：自适应阈值反向，适合局部亮度不均且目标偏暗的情况。

输出：
返回一个列表，每个元素是一个字典：

```python
[
    {"method": "otsu_binary", "mask": otsu_binary},
    {"method": "otsu_binary_inv", "mask": otsu_binary_inv},
    {"method": "adaptive_binary", "mask": adaptive_binary},
    {"method": "adaptive_binary_inv", "mask": adaptive_binary_inv},
]
```

其中：
- `method` 表示该候选 mask 的生成方法。
- `mask` 是二值图像，像素值为 `0` 或 `255`。

预期效果：
- 对同一个 ROI 同时提供多种分割可能。
- 解决精子头部有时偏亮、有时偏暗的问题。
- 为后续“形态学清理”和“候选连通域筛选”提供输入。

3）`nk/src/sperm_morphology/utils.py`

作用：
该文件用于存放 `preprocess.py` 和 `segment_head.py` 中都会用到的公共工具函数，避免两个文件重复写同样的输入检查、灰度转换和卷积核处理代码。

目前包含两个函数：

`ensure_odd_kernel(value, default_value=3, minimum=1)`

输入：
- `value`：用户配置的卷积核大小。
- `default_value`：配置不合法时使用的默认值。
- `minimum`：允许的最小核大小。

输出：
- 返回一个不小于 `minimum` 的正奇数，保证可以用于 Gaussian blur、median blur、adaptive threshold 等 OpenCV 操作。

作用：
- 防止卷积核为偶数或非法值导致 OpenCV 报错。

`normalize_gray_uint8(image, name="image")`

输入：
- `image`：待处理图像，可以是灰度图、BGR 图或 BGRA 图。
- `name`：图像名称，用于错误提示。

输出：
- 单通道、`uint8`、灰度范围为 `0-255` 的图像。

作用：
- 统一完成输入检查、通道转换、浮点异常值处理和灰度归一化。
- `preprocess.py` 和 `segment_head.py` 都可以直接调用，避免重复代码。

当前完成进度：
- 已完成作业 1：`preprocess.py` 中的 ROI 预处理函数。
- 已完成作业 2：`segment_head.py` 中的四种阈值分割候选生成函数。
- 额外整理了公共工具文件 `utils.py`，用于减少重复代码。

后续工作计划：
- 在任务三中继续实现二值 mask 的形态学清理，例如开运算、闭运算、轻微腐蚀和膨胀。
- 在任务四中继续实现候选连通域筛选，从多个 mask 中选出最像精子头部的区域。
- 最终将输出的 head mask 交给 ljr，用于计算 L、W、R、SAS、LAS、HA、HD 等形态特征。

7.15：ljr：
今天主要完成精子形态筛选任务中“形态特征计算”“评分分级”“可视化复核”和“结果抽查脚本”四部分代码。我的工作重点是把 qyt 输出的精子头部二值 mask 转换成可解释的形态学指标，再根据拟合优度、长轴比和均匀度进行量化评分，最后生成 overlay 图，方便人工检查分割和评分是否合理。

目前主要编写和整理了以下 4 个 Python 文件：

1）`nk/src/sperm_morphology/features.py`

作用：
该文件负责从精子头部 `head_mask` 和预处理后的 `roi_pre` 中提取形态学特征。它是后续评分分级的基础模块，主要把二值 mask 转换成 L、W、R、SAS、LAS、HA、HD、fit_iou、gray_uniformity 和 uniformity 等指标。

核心函数：
`compute_features(head_mask, roi_pre, config)`

输入：
- `head_mask`：qyt 分割得到的精子头部二值 mask。
- `roi_pre`：qyt 预处理后的 ROI 灰度图。
- `config`：配置字典，包括显微镜标定、面积阈值和评分相关参数等。

主要处理流程：
- 使用 `find_head_contour()` 从 head mask 中寻找最大外轮廓。
- 使用 `fit_head_ellipse()` 对头部轮廓进行椭圆拟合，并保证长轴 `L` 大于等于短轴 `W`。
- 计算基础形态指标：`L_px`、`W_px`、`R`、`HA_px2`、`HD_px`。
- 如果 `config["calibration"]["um_per_pixel"]` 存在，则额外输出 `L_um`、`W_um`、`HA_um2`、`HD_um`，不伪造微米单位。
- 根据椭圆角度把 mask 旋转到主轴坐标系，计算短轴对称性 `SAS` 和长轴对称性 `LAS`。
- 生成拟合椭圆 mask，计算 head mask 和椭圆 mask 的 IoU，得到 `fit_iou`。
- 在 head mask 内统计灰度均匀度 `gray_uniformity`，并结合 `min(SAS, LAS)` 得到综合均匀度 `uniformity`。

失败处理：
- mask 为空时返回 `empty_mask`。
- 找不到轮廓时返回 `no_contour`。
- 轮廓点数小于 5 时返回 `not_enough_contour_points`。
- 椭圆拟合失败时返回 `ellipse_fit_failed`。
- 短轴过小时返回 `minor_axis_too_small`。
- mask 和 ROI 尺寸不一致时返回 `shape_mismatch`。

输出：
成功时返回包含 `success=True`、椭圆信息和全部形态指标的字典；失败时返回：

```python
{
    "success": False,
    "reason": "ellipse_fit_failed",
}
```

预期效果：
- 对每个成功 mask 都能稳定得到头部中心、长轴、短轴、角度和面积等基础形态指标。
- 可以量化头部是否接近椭圆、是否对称、内部灰度是否均匀。
- 给后续 `scoring.py` 提供稳定字段，方便 dzh 写入 CSV。

2）`nk/src/sperm_morphology/scoring.py`

作用：
该文件负责把 `features.py` 输出的连续形态指标转换成 0-100 分的子评分、总分和 A/B/C/D/Reject 等级。评分维度对应方案中的三项：拟合优度、长轴比和均匀度。

核心函数：
`score_features(features, config)`

输入：
- `features`：`compute_features()` 输出的特征字典。
- `config`：评分配置字典，支持从 `config["scoring"]` 读取权重、阈值和等级分界线。

主要评分公式：
- `fit_score = clamp((fit_iou - 0.60) / (0.85 - 0.60), 0, 1) * 100`
- `axis_score = clamp(1 - abs(R - 1.62) / 0.35, 0, 1) * 100`
- `uniformity_score = clamp((uniformity - 0.60) / (0.85 - 0.60), 0, 1) * 100`
- `total_score = 0.40 * fit_score + 0.30 * axis_score + 0.30 * uniformity_score`

硬性剔除条件：
- 特征计算失败：`Reject`。
- 头部面积 `HA_px2` 小于最小阈值：`area_too_small`。
- 头部面积 `HA_px2` 大于最大阈值：`area_too_large`。
- 长宽比 `R` 极端异常：`axis_ratio_extreme`。
- `min(SAS, LAS) < 0.55`：`low_symmetry`。
- `fit_iou < 0.50`：`bad_fit`。

输出字段：
- `fit_score`
- `axis_score`
- `uniformity_score`
- `total_score`
- `grade`
- `reject_reason`

预期效果：
- 正常样本输出 A/B/C/D 等级。
- 明显异常样本直接进入 Reject，不强行给普通等级。
- 后续调阈值时只需要改配置，不需要改评分代码。

3）`nk/src/sperm_morphology/visualize.py`

作用：
该文件负责把每个候选精子的检测、分割、拟合和评分结果画回原图，保存为 overlay 图，供人工复核。

核心函数：
`save_overlay(image, roi_info, head_mask, features, scores, config)`

输入：
- `image`：原始整图。
- `roi_info`：dzh 裁剪 ROI 时返回的坐标映射信息。
- `head_mask`：qyt 输出的头部 mask。
- `features`：ljr 计算出的形态特征。
- `scores`：ljr 计算出的评分和等级。
- `config`：配置字典，主要用于读取输出目录。

overlay 图中绘制内容：
- 原始 ROI 范围。
- 目标 bbox。
- 头部轮廓。
- 拟合椭圆。
- 椭圆长轴和短轴。
- `grade` 和 `total_score`。

输出位置：
默认保存到：

```text
outputs/overlays/
```

命名方式：
- 成功样本：`sample_target0_A_91.2.png`
- 剔除样本：`sample_target0_Reject_bad_fit.png`

预期效果：
- 人工打开 overlay 图后，可以直接看到 bbox、mask、椭圆和评分是否一致。
- 当分数异常时，可以快速判断问题来自分割、椭圆拟合还是评分阈值。
- 为后续人工抽查和调参提供直观依据。

4）`nk/scripts/review_results.py`

作用：
该脚本用于复核批处理输出的 `morphology_scores.csv`，快速统计等级分布和 Reject 原因，并随机列出每个等级的 overlay 路径供人工抽查。

运行方式：

```bash
python scripts/review_results.py --csv outputs/morphology_scores.csv --per-grade 20
```

主要功能：
- 读取 `outputs/morphology_scores.csv`。
- 统计 A/B/C/D/Reject 的数量。
- 统计 Reject 的失败原因分布。
- 按等级随机抽取若干张 overlay，打印路径给人工检查。

预期效果：
- 能快速知道当前阈值下优质、可疑和剔除样本比例。
- 能发现主要失败原因，例如 `bad_fit`、`low_symmetry` 或 `area_too_small`。
- 能帮助后续判断是需要找 qyt 调分割，还是需要调整 ljr 的评分阈值。

当前完成进度：
- 已完成作业 1：`features.py` 中的轮廓提取和椭圆拟合。
- 已完成作业 2：基础形态指标 L、W、R、HA、HD 计算。
- 已完成作业 3：SAS 和 LAS 对称性指标计算。
- 已完成作业 4：拟合优度 fit_iou、灰度均匀度 gray_uniformity 和综合均匀度 uniformity 计算。
- 已完成作业 5：统一总特征函数 `compute_features()`。
- 已完成作业 6：`scoring.py` 中的三项子评分、总分、等级和 Reject 规则。
- 已完成作业 7：明确了 CSV 中需要保留 `mask_path`、`overlay_path` 和 `reject_reason`，便于 dzh 主流程写表。
- 已完成作业 8：`visualize.py` 中的 overlay 保存函数。
- 已完成作业 9：`review_results.py` 复核脚本。

后续工作计划：
- 等 dzh 的批处理主流程完成后，把 `compute_features()`、`score_features()` 和 `save_overlay()` 接入 `batch_run.py`。
- 等真实数据跑出第一批结果后，根据人工复核结果调整 `fit_iou_good/bad`、`uniformity_good/bad`、面积阈值和长宽比目标值。
- 如果传统分割产生较多边界异常，需要和 qyt 对齐 mask 质量控制规则，避免尾部粘连或重叠杂质进入高等级样本。

7.15：qyt：
今天在 7.14 已完成的 ROI 预处理和阈值候选生成基础上，继续补全了 qyt 作业单中剩余的核心部分，并对代码接口进行了整理，使我的分割输出可以直接衔接 ljr 的 `features.py`、`scoring.py` 和 `visualize.py`。

主要更新文件：

1）`nk/src/sperm_morphology/preprocess.py`

作用：
继续作为 ROI 预处理模块，输入 dzh 裁剪得到的 ROI，输出增强后的灰度图。

本次整合内容：
- 现在既可以接收完整配置 `config`，也可以只接收 `config["preprocess"]`。
- 这样 dzh 主流程中直接传总配置时，预处理参数仍然能正确读取。

输入：
- `roi_gray`：原始 ROI 图像。
- `config`：完整配置或预处理配置。

输出：
- `enhanced_roi`：`uint8` 单通道增强灰度图。

2）`nk/src/sperm_morphology/segment_head.py`

作用：
该文件现在负责从预处理后的 ROI 中得到最终精子头部 mask，并给出分割质量信息。

目前包含的主要函数：

`threshold_candidates(roi_pre, config)`
- 输入：预处理后的 ROI。
- 输出：4 种二值候选 mask，包括 Otsu 正向、Otsu 反向、自适应正向、自适应反向。

`clean_binary_mask(mask, config)`
- 输入：单个二值候选 mask。
- 处理：开运算去噪、闭运算补孔、轻微腐蚀尝试断开尾部、必要膨胀恢复边界。
- 输出：清理后的二值 mask。

`extract_candidate_regions(mask, target_bbox_local, config)`
- 输入：清理后的 mask 和目标 bbox 在 ROI 中的局部坐标。
- 输出：候选连通域列表，每个候选包含面积、外接框、中心点、是否能拟合椭圆、长短轴比、失败原因等信息。

`score_region_candidate(region, target_bbox_local, config)`
- 输入：单个候选区域。
- 输出：`0-1` 范围的质量分。
- 评分依据包括面积是否合理、是否靠近目标框中心、椭圆长短轴比是否合理、区域填充度是否像头部。

`segment_head(roi_pre, target_bbox_local, config)`
- 输入：
  - `roi_pre`：预处理后的 ROI。
  - `target_bbox_local`：目标框在 ROI 内的局部坐标。
  - `config`：完整配置或分割配置。
- 输出：
  - `head_mask`：最终选出的精子头部二值 mask，失败时为 `None`。
  - `quality_info`：分割质量信息。

成功时 `quality_info` 示例：

```python
{
    "success": True,
    "method": "otsu_binary_inv",
    "region_score": 0.83,
    "area": 42,
    "reason": "",
    "bbox": [x1, y1, x2, y2],
    "center": [cx, cy],
    "axis_ratio": 1.7,
    "mask_path": "",
}
```

失败时支持的原因包括：
- `no_foreground`
- `no_valid_contour`
- `area_too_small`
- `area_too_large`
- `cannot_fit_ellipse`
- `tail_connected`
- `overlap_or_debris`

`save_mask_result(head_mask, quality_info, config, image_id, target_id)`
- 作用：将成功或失败的 mask 保存到 `outputs/masks/`。
- 输出：mask 保存路径，并写回 `quality_info["mask_path"]`。

3）`nk/src/sperm_morphology/utils.py`

作用：
继续作为公共工具模块，避免 `preprocess.py` 和 `segment_head.py` 重复写输入检查、灰度归一化和卷积核处理代码。

当前整体接口衔接：

```python
roi_pre = preprocess_roi(roi, config)
head_mask, quality_info = segment_head(roi_pre, target_bbox_local, config)

features = compute_features(head_mask, roi_pre, config)
scores = score_features(features, config)
overlay_path = save_overlay(image, roi_info, head_mask, features, scores, config)
```

当前完成进度：
- 已完成作业 1：ROI 预处理。
- 已完成作业 2：四种阈值分割候选。
- 已完成作业 3：二值 mask 形态学清理。
- 已完成作业 4：候选连通域提取与质量评分。
- 已完成作业 5：统一头部分割主函数 `segment_head()`。
- 已完成作业 6：mask 保存函数 `save_mask_result()`。

后续工作计划：
- 等 dzh 的批处理主流程完成后，把 `preprocess_roi()`、`segment_head()`、`save_mask_result()` 接入批处理循环。
- 用真实 ROI 跑一批结果后，根据失败原因统计调整面积阈值、形态学核大小和长短轴比范围。

7.16：dzh:
今天主要完成精子形态筛选任务中“数据读取”“ROI 裁剪”“批处理流程搭建”和“项目配置管理”部分代码。我的工作重点是搭建整个形态筛选流程的数据入口和运行框架，使后续 qyt 的精子头部分割模块以及 ljr 的形态特征计算、评分模块能够通过统一接口接入，实现完整批处理流程。

目前主要编写和整理了以下文件：

1）`nk/configs/morphology.yaml`

作用：

该文件作为整个精子形态筛选项目的统一配置文件，用于集中管理数据路径、ROI 裁剪参数、图像预处理参数、分割参数和评分参数。

主要内容包括：

- 数据集图像和标签路径配置。
- ROI 裁剪扩展边距和尺寸限制。
- 图像预处理相关参数。
- 精子头部分割相关阈值参数。
- 形态评分权重和等级划分阈值。

预期效果：

- 后续调整路径和算法参数时无需修改源码，只需要修改配置文件。
- qyt 和 ljr 模块可以读取同一份配置，实现参数统一管理。
- 方便后续整体流程调试和参数优化。

2）`nk/src/sperm_morphology/dataset.py`

作用：

该文件负责读取原始图像和标签文件，是整个精子形态筛选流程的数据入口模块。

核心函数：

`load_config(config_path)`

- 读取 `morphology.yaml` 配置文件。

`list_image_label_pairs(config)`

- 遍历 `image_dir` 下的所有图像文件。
- 根据图像名称寻找对应的 `.txt` 标签文件。
- 建立图像与标签之间的对应关系。

`parse_label_file(label_path)`

- 按照当前数据集标签格式：

```text
id x1 y1 x2 y2
```

解析每个候选精子的目标编号和 bbox 坐标。

- 对空标签、格式错误、非法坐标等情况进行异常处理。

`load_dataset(config)`

输出统一样本格式：

```python
{
    "image_id": "0000",
    "image_path": "...",
    "label_path": "...",
    "target_id": 0,
    "bbox": [x1,y1,x2,y2]
}
```

预期效果：

- 能稳定读取数据集。
- 单个异常标签不会导致整个流程中断。
- 为后续 ROI 裁剪提供统一输入。

3）`nk/src/sperm_morphology/crop.py`

作用：

该文件负责根据 `dataset.py` 输出的 bbox 信息裁剪单个精子候选 ROI，并完成原图坐标与 ROI 局部坐标之间的转换。

核心函数：

`clamp_bbox()`

- 将 bbox 限制在原始图像范围内。
- 避免裁剪过程中出现越界。

`expand_bbox()`

- 在目标框四周增加一定像素范围。
- 保留目标周围背景信息，提高后续精子头部分割稳定性。

`crop_roi()`

输出：

```python
{
    "roi": roi_image,
    "roi_bbox_global": [rx1, ry1, rx2, ry2],
    "target_bbox_local": [x1, y1, x2, y2]
}
```

其中：

- `roi` 提供给 qyt 进行预处理和分割。
- `target_bbox_local` 用于 ROI 内候选区域筛选。
- `roi_bbox_global ` 用于后续 overlay 绘制。

4）`nk/src/sperm_morphology/batch_run.py`

作用：

该文件负责整个精子形态筛选流程的批处理调度，将 `dzh`、`qyt` 和 `ljr` 三个人的模块连接起来，实现从图像读取、ROI 裁剪、头部分割、特征计算到评分保存的完整流程。

核心函数：

`run_batch(config_path)`

主要处理流程：

- 读取配置文件，并加载图像和标签数据。
- 自动创建 `outputs/` 下的结果目录。
- 遍历所有候选精子目标。
- 根据 bbox 信息裁剪 ROI。
- 调用 `preprocess_roi()` 和 `segment_head()` 获取头部 mask。
- 调用 `compute_features()` 计算形态指标。
- 调用 `score_features()` 完成评分和等级划分。
- 调用 `save_overlay()` 保存可视化结果。
- 最终生成结果 CSV 文件。

模块接口：

提供给 qyt：

```python
roi_info["roi"]
roi_info["target_bbox_local"]
config
```

接收：

```python
mask
quality_info
```

提供给 ljr：

```python
mask
roi_pre
roi_info
sample
config
```

接收：

```python
features
scores
overlay_path
```

结果保存：

成功样本保存至：

```text
outputs/morphology_scores.csv
```

失败样本保存至：

```text
outputs/failed_cases.csv
```

5）`nk/scripts/run_morphology_screening.py`

作用：

该文件负责提供整个精子形态筛选流程的命令行入口，使其他成员不需要直接运行源码，只需要执行脚本即可启动批处理任务。

运行方式：

```text
python scripts/run_morphology_screening.py --config configs/morphology.yaml
```

功能：

- 读取命令行参数。
- 调用批处理主流程。
- 方便其他成员直接运行完整筛选流程。

当前完成进度（全部完成）：

- 已完成项目基础目录搭建，包括 `configs`、`src/sperm_morphology`、`scripts` 和 `outputs` 等目录。
- 已完成 `morphology.yaml` 配置文件编写，统一管理数据路径、裁剪参数、预处理参数、分割参数和评分阈值。
- 已完成 `dataset.py`，实现图像与标签读取、标签解析、异常情况记录以及统一样本格式输出。
- 已完成 `crop.py`，实现 bbox 边界限制、ROI 扩展和裁剪，并提供全局坐标与局部坐标映射。
- 已完成 `batch_run.py` 主流程框架，实现三个模块之间的接口连接和批处理逻辑。
- 已完成 `run_morphology_screening.py`，提供项目统一运行入口。

后续工作计划：

- 与 qyt、ljr 模块进行整体联调。
- 使用真实数据运行完整流程，检查 ROI 裁剪、mask 输出、特征计算和评分结果是否正常。
- 根据测试结果优化异常处理和结果保存格式。

7.20：ljr：

今天主要完成深度学习“识别”结果与形态筛选结果的结合工作，并在本机建立独立 `.venv` 运行环境，安装和验证 `numpy`、`opencv-python`、`PyYAML`、`streamlit`、`ultralytics`、`torch` 等依赖。我的工作重点是把 YOLO 识别出来的精子检测框作为筛选流水线的新入口，让每一个识别框都能继续完成 ROI 裁剪、头部分割、形态特征计算、评分分级，并最终按照筛选质量映射成红、黄、绿三种颜色画回原图。

目前主要编写和整理了以下 4 个部分：

1：`src/sperm_morphology/detection_screening.py`

作用：
该文件负责把深度学习识别框和传统形态筛选模块连接起来，是本次“识别 + 筛选 + 三色可视化”的核心桥接层。

核心函数：

`screen_detection(image, detection, config, image_id, target_id)`

输入：
- `image`：原始整张显微图像。
- `detection`：YOLO 或测试流程输出的单个检测框，格式中包含 `xyxy` 和 `conf`。
- `config`：形态筛选配置字典。
- `image_id`、`target_id`：用于追踪结果来源。

主要处理流程：
- 将 YOLO 检测框统一转换为 `[x1, y1, x2, y2]` 坐标。
- 调用 `crop_roi()` 从原图中裁剪识别出来的精子候选 ROI。
- 调用 `preprocess_roi()` 对 ROI 做灰度增强、去噪和背景校正。
- 调用 `segment_head()` 分割精子头部 mask。
- 调用 `compute_features()` 计算 L、W、R、SAS、LAS、HA、HD、fit_iou 和 uniformity 等形态指标。
- 调用 `score_features()` 计算总分和 A/B/C/D/Reject 等级。
- 调用 `grade_to_traffic_color()` 将等级映射为三色结果：A/B 为绿色，C 为黄色，D/Reject 为红色。

输出：
返回一个结果字典，包含检测框、识别置信度、头部 mask、形态特征、评分结果和最终三色标记。

2：`scripts/run_detection_screening.py`

作用：
该脚本是命令行入口，用于读取单张 JPG/PNG 图片，运行 YOLO 识别并立刻接入形态筛选，最终输出一张带红黄绿标注的整图 overlay 和一份 CSV 结果表。

运行方式：

```powershell
python scripts/run_detection_screening.py --image 28b9b3b6f49449007760d8213e1fcde6.jpg
```

如果当前电脑还没有训练好的 `best.pt` 权重，也可以先用手工框测试识别与筛选的结合链路：

```powershell
python scripts/run_detection_screening.py --image 28b9b3b6f49449007760d8213e1fcde6.jpg --bbox 100,100,140,140
```

输出位置：
- `outputs/detection_screening/combined_overlay.png`
- `outputs/detection_screening/combined_results.csv`

3：`deep_learning_app/app.py`

作用：
在原有 Streamlit YOLO 识别界面中加入 `Morphology screening colors` 开关。开启后，上传图片的检测结果不再只显示绿色识别框，而是继续进入形态筛选模块，并按照筛选质量在原图上画出红、黄、绿三种颜色。

界面效果：
- 绿色：形态评分较好，默认对应 A/B。
- 黄色：形态可疑，默认对应 C。
- 红色：形态较差或分割/评分失败，默认对应 D/Reject。
- 可视化优化：为避免筛选阶段的 head_mask 分割轮廓在图上形成杂乱线条，当前三色筛选图只显示红/黄/绿方框、A/B/C/D/Reject 等级、总分和 YOLO 置信度；mask 轮廓仍可通过调试输出单独复核。

4：`tests/test_detection_screening.py`

作用：
新增结合逻辑的单元测试，使用合成图像和手工检测框验证：
- A/B/C/D/Reject 能正确映射到红黄绿。
- 单个识别框可以进入筛选流水线。
- 最终 overlay 图片可以正常保存。

当前完成进度：
- 已完成本机 `.venv` 独立环境创建。
- 已完成项目依赖安装，并验证 `cv2`、`yaml`、`streamlit`、`ultralytics` 可导入。
- 已完成 YOLO 检测框到形态筛选模块的接口整合。
- 已完成红、黄、绿三色筛选规则映射。
- 已完成命令行单图测试入口。
- 已完成 Streamlit 界面中的筛选颜色开关。
- 已完成筛选结果显示优化：`Morphology screening colors` 开启后不再绘制 head_mask 轮廓，只保留红/黄/绿方框、等级、分数和 conf，便于汇报展示和人工复核。
- 已完成结合逻辑的单元测试。

后续工作计划：
- 将训练得到的 `deep_learning_app/runs/sperm_detection/weights/best.pt` 放入指定位置后，使用真实权重对 JPG 图片进行完整识别与筛选测试。
- 根据真实 overlay 中红黄绿分布和人工复核结果，继续调整 `configs/morphology.yaml` 中的分割面积阈值、长宽比目标值和评分分界线。
- 如果真实 YOLO 框偏小或偏大，需要同步调整检测置信度、NMS IoU 和形态筛选的 ROI margin。

7.30：dzh：

今天主要完成精子风格转换代码与当前最新版精子识别与筛选系统的融合工作。我的工作重点是在不修改现有 YOLO 识别、形态筛选、三色可视化和批处理逻辑的前提下，把“染色精子显微图像 -> 透明/DIC-like 风格图像”的非配对风格转换模块作为独立功能加入当前项目，方便后续把染色图像转换后的结果继续用于检测、筛选或分割训练。

目前主要编写和整理了以下 5 个部分：

1：`style_transfer_app/train.py`

作用：
该文件是风格转换训练入口，采用 CycleGAN 风格的双生成器和双判别器结构，训练 `G_stain2transparent` 将染色精子图像转换为透明/DIC-like 风格，同时训练 `G_transparent2stain` 做反向重建，通过 cycle consistency 保持精子头部几何结构稳定。

本次融合内容：
- 从旧项目迁移训练代码到当前项目的 `style_transfer_app/` 目录。
- 将默认数据路径绑定到 `style_transfer_app/datasets/`，将默认权重路径绑定到 `style_transfer_app/checkpoints/`，避免影响当前项目根目录和现有模块。
- 将模型参数调回更标准的 CycleGAN 训练状态，包括 `epochs=100`、`decay_epochs=100`、`load_size=286`、`crop_size=256`、`base_channels=64`、`res_blocks=9`、`lambda_cycle=10.0`、`lambda_identity=5.0`，便于同伴们直接开始正式训练。

2：`style_transfer_app/infer.py`

作用：
该文件是风格转换推理入口，用于加载训练好的 `latest.pt` 或指定 checkpoint，把单张染色图像或整个文件夹转换成透明/DIC-like 风格图像，并保存到 `style_transfer_app/outputs/`。

本次融合内容：
- 从旧项目迁移推理代码。
- 将默认输入路径设置为 `style_transfer_app/datasets/stain_heads/`。
- 将默认 checkpoint 设置为 `style_transfer_app/checkpoints/latest.pt`。
- 将默认输出路径设置为 `style_transfer_app/outputs/`。

3：`style_transfer_app/extract_stain_heads.py`

作用：
该文件用于在没有人工标注的染色显微图中，根据紫蓝染色区域自动提取精子头部 patch，并同步生成头部 mask 和 YOLO label，为风格转换训练准备更干净的染色输入域。

本次融合内容：
- 从旧项目迁移染色头部提取代码。
- 将默认输入路径设置为 `style_transfer_app/datasets/stain/`。
- 将默认输出路径统一设置到 `style_transfer_app/datasets/stain_heads/`、`style_transfer_app/datasets/stain_head_masks/` 和 `style_transfer_app/datasets/stain_head_labels/`。

4：`style_transfer_app/README.md`

作用：
该文件是新增风格转换模块的中文说明文档，详细说明模块作用、目录结构、实现过程、数据准备、标准训练参数、训练命令、推理命令、输出结果和常见问题。

文档重点：
- 说明本模块采用非配对图像到图像转换，不要求染色图像和透明图像一一对应。
- 说明如何先提取染色头部 patch，再训练风格转换模型。
- 说明标准训练参数和快速调试参数的区别。
- 说明风格转换结果如何继续衔接当前的深度学习识别与形态筛选流程。
- 强调 mask 不做风格转换，后续分割训练继续复用原始 mask。

5：依赖与目录管理

本次新增并整理：
- `style_transfer_app/requirements.txt`，单独记录风格转换模块依赖。
- 根目录 `requirements.txt` 中同步加入 `torch`、`torchvision`、`tqdm` 和 `pillow`。
- `.gitignore` 继续忽略 `style_transfer_app/checkpoints/` 和 `style_transfer_app/outputs/`，同时解除 `style_transfer_app/datasets/` 的忽略规则，便于合作成员直接取得完整实验数据。
- 为 `style_transfer_app/datasets/` 添加 `.gitkeep`，保留项目结构。

当前完成进度：
- 已完成旧风格转换代码向当前项目的独立模块迁移。
- 已完成训练、推理、染色头部提取三个入口的路径适配。
- 已完成模型默认参数标准化，便于后续正式训练。
- 已完成风格转换模块中文 README 文档编写。
- 已完成项目依赖和数据/权重输出目录整理，并加入训练过程 CSV/JSONL 日志记录。
- 已新增 `style_transfer_app/论文预备文段.md`，整理风格转换方法、评价方式和局限性。
- 已完成代码语法编译检查，确认新增 Python 文件可正常编译。

后续工作计划：
- 将真实染色图像放入 `style_transfer_app/datasets/stain/`，透明/DIC 风格图像放入 `style_transfer_app/datasets/transparent/` ，标签放入 `style_transfer_app/datasets/transparent_labels/` 后，先运行头部提取并检查 debug 图。
- 使用标准参数训练第一版 `G_stain2transparent` 模型，并重点观察 `checkpoints/samples/` 中的生成效果。
- 将转换后的透明风格图像接入当前 YOLO 识别与形态筛选流程，比较转换前后检测框、头部分割和评分结果的稳定性。
- 如果转换结果保留了头部结构，可以继续整理成图像和 mask 对齐的数据集，用于后续精子头部分割模型训练。

8.13：dzh：

今天主要完成精子形态筛选系统中“头部分割模块深度学习化”的第一版接入工作。由于之前尝试的精子风格转换方法在头部几何结构保留和跨域稳定性上效果不理想，本阶段先暂停风格转换路线，改为直接使用人工精确 polygon 标注训练头部实例分割模型。

本次新增并整理了独立模块 `head_segmentation_app/`，用于把 LabelMe 标注数据转换成 YOLOv8-Seg 数据集。转换脚本只读取 `head` 类 polygon，忽略 `tail` 标注，输出格式为 `class_id x1 y1 x2 y2 ...` 的 YOLO segmentation 标签，并支持默认 tile 切片训练，提升小尺寸精子头部在训练输入中的相对占比。

主要新增文件：

1）`head_segmentation_app/src/labelme_to_yolo_seg.py`

作用：
- 读取 LabelMe JSON 与同名图片。
- 筛选 `label == "head"` 的 polygon 标注。
- 将 polygon 坐标归一化为 YOLOv8-Seg 格式。
- 支持整图转换和 tile 切片转换。
- 自动划分 train/val，并生成 `head_segmentation_app/dataset.yaml`。

2）`head_segmentation_app/prepare_dataset.py`

作用：
- 提供数据集转换命令行入口。
- 默认读取 `sperm_polygon_annotations_final`。
- 默认输出到 `head_segmentation_app/dataset/`。

运行方式：

```powershell
python head_segmentation_app\prepare_dataset.py --source-dir （你的路径）
```

3）`head_segmentation_app/train_yolo_seg.py`

作用：
- 提供 YOLOv8-Seg 训练入口。
- 默认模型为 `yolov8n-seg.pt`。
- 默认训练结果保存到 `head_segmentation_app/runs/sperm_head_seg/weights/best.pt`。

运行方式：

```powershell
python head_segmentation_app\train_yolo_seg.py --model yolov8n-seg.pt --epochs 120 --imgsz 640 --batch 4 --name sperm_head_seg
```

4）`head_segmentation_app/infer_masks.py`

作用：
- 加载训练好的 YOLOv8-Seg 权重。
- 对单张图片或整个目录生成头部 mask。
- 保存 mask、overlay 和 `head_segmentation_features.csv`。
- 直接复用现有 `compute_features()` 提取 `HA_px2`、`L_px`、`W_px`、`R`、`SAS`、`LAS`、`fit_iou`、`uniformity` 等形态指标。

5）`src/sperm_morphology/deep_head_segmenter.py`

作用：
- 将 YOLOv8-Seg 推理结果转换成现有系统可直接使用的二值头部 mask。
- 当模型输出多个 mask 时，根据目标框距离、面积、长宽比和模型置信度选择最像头部的结果。
- 输出格式与传统 `segment_head()` 完全一致，后续特征计算、评分和可视化不需要改接口。

6）`src/sperm_morphology/segment_head.py`

本次改动：
- 新增 `deep_segmentation` 配置入口。
- 当配置开启且权重存在时，优先使用 YOLOv8-Seg 头部分割。
- 如果深度模型权重不存在、推理失败或没有有效 mask，默认自动回退到原来的传统阈值分割，保证现有筛选流程仍可运行。

配置文件 `configs/morphology.yaml` 新增：

```yaml
deep_segmentation:
  enabled: false
  model_path: "head_segmentation_app/runs/sperm_head_seg/weights/best.pt"
  conf: 0.15
  imgsz: 640
  max_det: 8
  fallback_to_traditional: true
```

当前完成进度：
- 已完成 LabelMe Polygon 到 YOLOv8-Seg 数据格式转换模块。
- 已完成 YOLOv8-Seg 训练入口。
- 已完成独立 mask 推理与形态特征导出入口。
- 已完成深度分割 mask 与现有形态筛选系统的接口衔接。
- 已保留传统分割作为 fallback，避免权重未训练好时影响主流程。
- 已新增 `head_segmentation_app/README.md` 中文说明文档，记录实现过程、运行命令、输出结果和接入方式。

后续工作计划：
- 在安装好 `opencv-python`、`ultralytics` 和合适 Python 版本后，先运行数据集转换并检查 YOLO-Seg 标签。
- 训练第一版 `sperm_head_seg` 权重，重点观察验证集预测图中的头部 mask 是否贴合人工 polygon。
- 将 `configs/morphology.yaml` 中 `deep_segmentation.enabled` 改为 `true`，用真实识别结果跑完整红/黄/绿筛选流程。
- 根据深度 mask 统计结果重新校准头部面积、长宽比、拟合优度和均匀度阈值。
