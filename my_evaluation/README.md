# Design2Code 预测结果评测指南

本文档介绍如何使用**已生成好的预测结果（JSONL）**评测 Design2Code 任务（网页截图 -> HTML）。

说明：本仓库已移除 `my_evaluation/example_inference.py` 中“调用模型推理”的示例流程；当前只支持从现成的预测结果文件直接评测。

## 目录

- [环境准备](#环境准备)
- [数据集说明](#数据集说明)
- [预测结果格式要求](#预测结果格式要求)
- [评测指标](#评测指标)
- [使用方式](#使用方式)
- [文件说明](#文件说明)
- [常见问题](#常见问题)

---

## 环境准备

### 1. 安装依赖

推荐（如果你能安装完整依赖）：

```bash
pip install -r requirements.txt
```

如果你只想跑评测、并且 `requirements.txt` 里某些包（例如 `flash-attn` / `apex`）在你的环境不好装，可以先安装评测所需的最小依赖集合：

```bash
python -m pip install \
  numpy pillow tqdm beautifulsoup4 scipy scikit-learn colormath matplotlib \
  opencv-python-headless openai-clip playwright joblib
```

并确保已安装 `torch` / `torchvision`（CLIP 指标依赖）。

### 2. 安装 Playwright (用于截图)

```bash
pip install playwright
playwright install chromium
```

如果你安装了 `opencv-python` 但导入时报 `libGL.so.1` 等系统库错误，建议改用：

```bash
python -m pip install -U opencv-python-headless
```

---

## 数据集说明

评测时需要用到**参考 HTML**（ground truth）。本代码支持两种常见的数据集落盘形式：

### 形式 A: Parquet (默认)

- 路径：`data/train-00000-of-00001.parquet`
- 字段：
  - `image.bytes`: PNG 截图 bytes
  - `text`: 参考 HTML

### 形式 B: JSONL + 图片目录

- 路径：`train-00000-of-00001.jsonl`
- 图片目录：`design2code_images/`
- 参考 HTML（ground truth）来源满足其一即可：
  - 扁平字段：`text` / `reference_html` / `html` / `answer` / `target`
  - LlamaFactory 对话格式：`messages` 中 `role=assistant` 的 `content`
- 图片路径（可选，用于推理/检查，不影响评测）：`images[0]` 或 `image` / `image_path`

注意：评测会用 Playwright 将 reference/prediction 的 HTML 渲染成截图后计算指标，不直接使用数据集自带的 `images` 截图；`design2code_images/` 主要用于索引对齐/推理读取图片（评测本身通常不需要 `--images_dir`）。

---

## 预测结果格式要求

评测输入为一个 JSONL 文件（命令行参数 `--results_file`），每行一个 JSON 对象。

### 推荐格式

每行至少包含：

- `index` (int): 样本索引（0-based）
- `response` (string): 模型生成的完整 HTML

可选：

- `example_id` (string): `sample_{index:04d}`（不提供会自动补齐）

示例：

```jsonl
{"index": 0, "response": "<!DOCTYPE html>..."}
{"example_id": "sample_0001", "index": 1, "response": "<html>...</html>"}
```

### 兼容字段

为方便直接评测不同来源的预测文件，脚本还兼容：

- 预测 HTML 字段名：`response` / `predict` / `prediction` / `pred` / `pred_html` / `generated_html` / `output` / `generated`
- LlamaFactory 对话格式：`messages` 中 `role=assistant` 的 `content` 会作为预测 HTML
- 如果缺少 `index`：优先从 `images[0]` 的文件名解析（例如 `000123.png` -> 123），否则使用该行的行号（从 0 开始）；此时要求预测文件的行数/顺序与数据集一致
- 示例：`design2code_qwen2_5vl_3b_predictions.jsonl` 每行是 `{ "prompt": ..., "predict": ... }`，没有 `index`，因此默认用行号对齐
- 如果 HTML 被 ``` 或 ```html 包裹：会自动去掉 code fence，仅保留中间的 HTML

---

## 评测指标

Design2Code 使用以下 5 个指标评估生成的 HTML 与原始网页的相似度：

### 1. Block-Match (块匹配)

衡量所有视觉元素是否被正确复现，计算匹配块的总面积占所有块面积的比例。

### 2. Text (文本相似度)

使用字符级 Sørensen-Dice 相似度计算匹配块之间的文本相似度。

### 3. Position (位置相似度)

计算匹配块中心点位置的相似度，使用归一化坐标。

### 4. Color (颜色相似度)

使用 CIEDE2000 颜色差异公式评估文本颜色的感知差异。

### 5. CLIP (视觉相似度)

使用 CLIP-ViT-B/32 计算截图的视觉嵌入相似度（遮盖文本区域后）。

### 最终分数

```
Final Score = 0.2 × (Block-Match + Text + Position + Color + CLIP)
```

---

## 使用方式

### 直接评测已有预测结果

如果你的数据集为 `train-00000-of-00001.jsonl` + `design2code_images/`（ground truth），并且你的预测结果文件是单独的 JSONL（例如本仓库提供的 `design2code_qwen2_5vl_3b_predictions.jsonl`，字段为 `predict`），可以使用：

```bash
python my_evaluation/run_evaluation.py \
    --project_path . \
    --dataset_jsonl train-00000-of-00001.jsonl \
    --results_file design2code_qwen2_5vl_3b_predictions.jsonl \
    --model_name qwen2_5vl_3b \
    --n_jobs 8
```

如果你的数据集 JSONL 里 `images[0]` 只有文件名（没有 `design2code_images/` 前缀），再额外加：`--images_dir design2code_images`。

注意：`--results_file` 应该指向“预测输出”，不要和 `--dataset_jsonl` 使用同一个 ground truth 文件，否则等价于 self-eval。

如果你使用默认的 parquet 数据集（`data/train-00000-of-00001.parquet` 存在），并且预测结果是单独的 JSONL 文件，则可以省略 `--dataset_jsonl` / `--images_dir`：

```bash
python my_evaluation/run_evaluation.py \
    --project_path . \
    --results_file results/design2code_mymodel_results.jsonl \
    --model_name mymodel \
    --n_jobs 8
```

说明：`--n_jobs` 并行需要安装 `joblib`；未安装时会自动降级为单进程顺序评测。

---

## 文件说明

### 项目结构

```
Design2Code/
├── my_evaluation/                      # 评测脚本
│   ├── design2code_dataset.py          # 数据集封装类（支持 parquet / jsonl+images）
│   ├── run_evaluation.py               # 评测入口（读取预测 JSONL，计算指标）
│   └── README.md                       # 本文档
├── data/
│   └── train-00000-of-00001.parquet    # 数据集（可选，如果使用 parquet 格式）
├── train-00000-of-00001.jsonl          # 数据集（可选，如果使用 jsonl+images 格式）
├── design2code_images/                 # 图片目录（可选）
├── Design2Code/
│   └── metrics/
│       ├── visual_score.py             # 评测核心逻辑
│       ├── ocr_free_utils.py           # OCR-free 文本检测
│       ├── screenshot_single.py        # 截图工具
│       └── multi_processing_eval.py    # 多进程评测（原始脚本）
├── rick.jpg                            # 占位图片
├── requirements.txt                    # 依赖列表
└── viewer.py                           # 数据集可视化工具
```

### 输出文件

| 文件 | 说明 |
|------|------|
| `evaluation_output/{model}/reference/` | 参考 HTML 文件 |
| `evaluation_output/{model}/predictions/` | 预测 HTML 文件 |
| `evaluation_output/{model}/results_{model}.json` | 详细评测结果 |
| `evaluation_output/{model}/summary_{model}.json` | 评测摘要 |

---

## 常见问题

### Q: 预测 HTML 必须是完整的 HTML 吗？

A: 是的，输出应该是完整的、可渲染的 HTML 文件，建议包含 `<!DOCTYPE html>`, `<html>`, `<head>`, `<body>` 等标签。

### Q: 如何处理图片中的外部图片？

A: 数据集中所有外部图片已被替换为占位图 `rick.jpg`。生成的 HTML 中如果引用图片，建议也使用 `rick.jpg` 或内联 base64 图片。

### Q: 评测需要 GPU 吗？

A: CLIP 指标在有 GPU 时会更快；没有 GPU 也可以使用 CPU（较慢）。

### Q: 评测报错 "No detected blocks"？

A: 这通常是因为生成的 HTML 无法正确渲染。检查你的 HTML 是否完整、语法正确。

### Q: 如何只评测部分样本？

A: 在 `--results_file` 里只包含你想评测的样本即可。

---
