# Design2Code 自定义模型评测指南

本文档介绍如何使用自己的模型输出来评测 Design2Code 任务（网页截图转 HTML 代码）。

## 目录

- [环境准备](#环境准备)
- [数据集说明](#数据集说明)
- [输出格式要求](#输出格式要求)
- [Prompt 格式](#prompt-格式)
- [评测指标](#评测指标)
- [使用方式](#使用方式)
- [文件说明](#文件说明)
- [常见问题](#常见问题)

---

## 环境准备

### 1. 安装依赖

```bash
pip install -r requirements.txt
```

### 2. 安装 Playwright (用于截图)

```bash
pip install playwright
playwright install chromium
```

### 3. 完整依赖列表

```
accelerate
beautifulsoup4==4.12.2
cssutils==2.9.0
datasets
huggingface-hub
matplotlib==3.8.1
numpy==1.26.1
open-clip-torch
openai-clip==1.0.1
torch==2.2.0
torchvision
transformers
tqdm==4.66.2
pillow==10.2.0
scipy
scikit-learn
colormath
playwright
opencv-python
pandas
pyarrow
joblib
```

---

## 数据集说明

### 数据格式

数据集存储在 `data/train-00000-of-00001.parquet` 文件中，包含 **484** 个样本。

每个样本包含两个字段：

| 字段 | 类型 | 说明 |
|------|------|------|
| `image` | dict | 包含 `bytes` 字段，存储 PNG 格式的网页截图 |
| `text` | string | 对应的 HTML 源代码 |

### 数据特点

- 所有图片中的外部图片已被替换为占位图 `rick.jpg`
- HTML 代码是完整的、可渲染的网页
- 来自 C4 validation set 的 484 个真实网页

---

## 输出格式要求

你的模型输出需要保存为 **JSONL 文件**，每行一个 JSON 对象：

```jsonl
{"example_id": "sample_0000", "index": 0, "response": "<!DOCTYPE html>..."}
{"example_id": "sample_0001", "index": 1, "response": "<!DOCTYPE html>..."}
```

### 字段说明

| 字段 | 类型 | 说明 |
|------|------|------|
| `example_id` | string | 样本 ID，格式为 `sample_{index:04d}` |
| `index` | int | 样本在数据集中的索引 (0-483) |
| `response` | string | 模型生成的 HTML 代码（完整的 HTML 文件） |

### 示例

```json
{
  "example_id": "sample_0000",
  "index": 0,
  "response": "<!DOCTYPE html>\n<html lang=\"en\">\n<head>\n<meta charset=\"UTF-8\">\n<title>Example</title>\n</head>\n<body>\n<h1>Hello World</h1>\n</body>\n</html>"
}
```

---

## Prompt 格式

### System Prompt

```
(空)
```

### User Prompt

```
You are an expert web developer who specializes in writing HTML/CSS code based on a given screenshot. I have a screenshot of a webpage, but there is no corresponding source code available. I need your help to generate the HTML code that can reproduce the webpage based on the screenshot I provide.
Please generate a complete, self-contained HTML file that visually matches the screenshot as closely as possible.
Now, please give me the HTML code that reproduces the webpage below.
```

### 输入

- **文本**: 上述 User Prompt
- **图片**: 从 parquet 文件中读取的网页截图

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

### 方式 1: 修改 example_inference.py 运行推理

1. 打开 `my_evaluation/example_inference.py`

2. 修改 `your_model_inference()` 函数，替换为你的模型调用逻辑：
   - 输入: `image` (PIL Image), `prompt` (str)
   - 输出: 完整的 HTML 代码字符串

3. 修改 `MODEL_NAME` 变量为你的模型名称

4. 运行推理：
   ```bash
   python my_evaluation/example_inference.py
   ```

5. 结果将保存到 `results/design2code_{MODEL_NAME}_results.jsonl`

### 方式 2: 已有结果文件，直接评测

```bash
python my_evaluation/run_evaluation.py \
    --results_file results/design2code_mymodel_results.jsonl \
    --model_name mymodel \
    --n_jobs 8
```


## 文件说明

### 项目结构

```
Design2Code/
├── my_evaluation/                      # 自定义评测脚本
│   ├── design2code_dataset.py          # 数据集封装类
│   ├── run_evaluation.py               # 评测脚本
│   └── README.md                       # 本文档
├── data/
│   └── train-00000-of-00001.parquet    # 数据集文件
├── Design2Code/
│   └── metrics/
│       ├── visual_score.py             # 评测核心逻辑
│       ├── ocr_free_utils.py           # OCR-free 文本检测
│       ├── screenshot_single.py        # 截图工具
│       └── multi_processing_eval.py    # 多进程评测
├── rick.jpg                            # 占位图片
├── requirements.txt                    # 依赖列表
└── viewer.py                           # 数据集可视化工具
```

### 输出文件

| 文件 | 说明 |
|------|------|
| `results/design2code_{model}_results.jsonl` | 模型输出 |
| `evaluation_output/{model}/reference/` | 参考 HTML 文件 |
| `evaluation_output/{model}/predictions/` | 预测 HTML 文件 |
| `evaluation_output/{model}/results_{model}.json` | 详细评测结果 |
| `evaluation_output/{model}/summary_{model}.json` | 评测摘要 |



## 常见问题

### Q: 模型输出必须是完整的 HTML 吗？

A: 是的，输出应该是完整的、可渲染的 HTML 文件，包含 `<!DOCTYPE html>`, `<html>`, `<head>`, `<body>` 等标签。

### Q: 如何处理图片中的外部图片？

A: 数据集中所有外部图片已被替换为 `rick.jpg`。你的模型生成的 HTML 中如果引用图片，建议也使用 `rick.jpg` 或内联 base64 图片。

### Q: 评测需要 GPU 吗？

A: 是的，CLIP 评测需要 GPU。如果没有 GPU，会自动使用 CPU（较慢）。

### Q: 如何查看数据集内容？

A: 使用 viewer.py 可视化工具：

```bash
python viewer.py
# 访问 http://localhost:7860
```

### Q: 评测报错 "No detected blocks"？

A: 这通常是因为生成的 HTML 无法正确渲染。检查你的 HTML 是否完整、语法正确。

### Q: 如何只评测部分样本？

A: 在 results.jsonl 文件中只包含你想评测的样本即可。

---

