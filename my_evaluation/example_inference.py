import os
import sys
import base64
import io
from PIL import Image
from tqdm import tqdm

PROJECT_PATH = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(PROJECT_PATH, "my_evaluation"))

from design2code_dataset import Design2CodeDataset


def image_to_base64(image: Image.Image) -> str:
    buffer = io.BytesIO()
    image.save(buffer, format="PNG")
    return base64.b64encode(buffer.getvalue()).decode()


def your_model_inference(image: Image.Image, prompt: str) -> str:
    """
    替换为你自己的模型推理函数
    
    Args:
        image: PIL Image 对象 (网页截图)
        prompt: 用户提示词
    
    Returns:
        模型输出 (完整的 HTML 代码)
    
    示例 - 调用 OpenAI GPT-4V:
    
        import openai
        client = openai.OpenAI()
        
        response = client.chat.completions.create(
            model="gpt-4-vision-preview",
            messages=[{
                "role": "user",
                "content": [
                    {"type": "text", "text": prompt},
                    {"type": "image_url", "image_url": {
                        "url": f"data:image/png;base64,{image_to_base64(image)}"
                    }}
                ]
            }],
            max_tokens=4096
        )
        return response.choices[0].message.content
    
    示例 - 调用 Anthropic Claude:
    
        import anthropic
        client = anthropic.Anthropic()
        
        response = client.messages.create(
            model="claude-3-opus-20240229",
            max_tokens=4096,
            messages=[{
                "role": "user",
                "content": [
                    {"type": "image", "source": {
                        "type": "base64",
                        "media_type": "image/png",
                        "data": image_to_base64(image)
                    }},
                    {"type": "text", "text": prompt}
                ]
            }]
        )
        return response.content[0].text
    """
    # ============================================
    # TODO: 在这里实现你的模型调用逻辑
    # ============================================
    
    response = """<!DOCTYPE html>
<html lang="en">
<head>
    <meta charset="UTF-8">
    <meta name="viewport" content="width=device-width, initial-scale=1.0">
    <title>Generated Page</title>
</head>
<body>
    <h1>Placeholder</h1>
    <p>Your model should generate actual HTML code here.</p>
</body>
</html>"""
    
    return response


def main():
    # ============================================
    # 配置
    # ============================================
    MODEL_NAME = "mymodel"
    OUTPUT_FILE = os.path.join(
        PROJECT_PATH, 
        f"results/design2code_{MODEL_NAME}_results.jsonl"
    )
    
    # ============================================
    # 1. 加载数据集
    # ============================================
    print("Loading dataset...")
    dataset = Design2CodeDataset(project_path=PROJECT_PATH)
    print(f"Total samples: {len(dataset)}")
    
    # 可选: 加载已有结果 (断点续传)
    if os.path.exists(OUTPUT_FILE):
        dataset.load_existing_results(OUTPUT_FILE)
        remaining = dataset.get_remaining_items()
        print(f"Loaded existing results. Remaining samples: {len(remaining)}")
    else:
        remaining = list(dataset)
    
    if len(remaining) == 0:
        print("All samples already processed!")
        return
    
    # ============================================
    # 2. 遍历数据集，调用模型
    # ============================================
    print("\nRunning inference...")
    for item in tqdm(remaining):
        example_id = item["example_id"]
        index = item["index"]
        prompt = item["prompt"]
        
        image = dataset.get_image(index)
        
        response = your_model_inference(image, prompt)
        
        dataset.save_result(example_id, response)
        
        # 可选: 每处理 N 个样本保存一次 (防止中断丢失)
        # if len(dataset.results) % 10 == 0:
        #     dataset.export_results(OUTPUT_FILE)
    
    # ============================================
    # 3. 导出结果
    # ============================================
    os.makedirs(os.path.dirname(OUTPUT_FILE), exist_ok=True)
    print(f"\nExporting results to {OUTPUT_FILE}")
    dataset.export_results(OUTPUT_FILE)
    
    # ============================================
    # 4. 运行评测提示
    # ============================================
    print("\n" + "=" * 60)
    print("To run evaluation, execute:")
    print("=" * 60)
    print(f"""
cd {PROJECT_PATH}

python my_evaluation/run_evaluation.py \\
    --project_path {PROJECT_PATH} \\
    --results_file {OUTPUT_FILE} \\
    --model_name {MODEL_NAME} \\
    --n_jobs 8
""")


if __name__ == "__main__":
    main()
