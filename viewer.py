#!/usr/bin/env python3
import os
os.environ["GRADIO_TEMP_DIR"] = os.path.join(os.path.dirname(os.path.abspath(__file__)), ".gradio_cache")

import pandas as pd
import gradio as gr
from PIL import Image
import io

PARQUET_PATH = "data/train-00000-of-00001.parquet"
df = pd.read_parquet(PARQUET_PATH)
total_samples = len(df)

def load_sample(index: int):
    if index < 0 or index >= total_samples:
        return None, "索引超出范围", f"有效范围: 0 - {total_samples - 1}"
    
    row = df.iloc[index]
    img_bytes = row['image']['bytes']
    image = Image.open(io.BytesIO(img_bytes))
    html_code = row['text']
    info = f"样本 {index + 1} / {total_samples} | 图片尺寸: {image.size[0]}x{image.size[1]}"
    
    return image, html_code, info

def prev_sample(current_index):
    new_index = max(0, current_index - 1)
    img, html, info = load_sample(new_index)
    return new_index, img, html, info

def next_sample(current_index):
    new_index = min(total_samples - 1, current_index + 1)
    img, html, info = load_sample(new_index)
    return new_index, img, html, info

def jump_to_sample(index):
    index = int(index)
    img, html, info = load_sample(index)
    return index, img, html, info

def render_html(html_code):
    return f'<iframe srcdoc="{html_code.replace(chr(34), "&quot;")}" style="width:100%;height:600px;border:1px solid #ccc;"></iframe>'

with gr.Blocks(title="Design2Code Viewer") as demo:
    gr.Markdown("# 🎨 Design2Code Parquet Viewer")
    gr.Markdown(f"数据集: `{PARQUET_PATH}` | 共 **{total_samples}** 条数据")
    
    current_index = gr.State(value=0)
    
    with gr.Row():
        with gr.Column(scale=1):
            prev_btn = gr.Button("⬅️ 上一个", size="sm")
        with gr.Column(scale=2):
            index_input = gr.Number(label="跳转到索引", value=0, minimum=0, maximum=total_samples-1, step=1)
        with gr.Column(scale=1):
            next_btn = gr.Button("下一个 ➡️", size="sm")
    
    info_text = gr.Markdown(value="点击导航按钮或输入索引加载数据")
    
    with gr.Tabs():
        with gr.TabItem("📷 原始图片"):
            image_display = gr.Image(label="网页截图", type="pil")
        
        with gr.TabItem("💻 HTML 代码"):
            html_code_display = gr.Code(language="html", label="HTML 源码", lines=30)
        
        with gr.TabItem("🌐 HTML 渲染预览"):
            html_preview = gr.HTML(label="渲染效果")
    
    prev_btn.click(
        fn=prev_sample,
        inputs=[current_index],
        outputs=[current_index, image_display, html_code_display, info_text]
    ).then(
        fn=render_html,
        inputs=[html_code_display],
        outputs=[html_preview]
    )
    
    next_btn.click(
        fn=next_sample,
        inputs=[current_index],
        outputs=[current_index, image_display, html_code_display, info_text]
    ).then(
        fn=render_html,
        inputs=[html_code_display],
        outputs=[html_preview]
    )
    
    index_input.submit(
        fn=jump_to_sample,
        inputs=[index_input],
        outputs=[current_index, image_display, html_code_display, info_text]
    ).then(
        fn=render_html,
        inputs=[html_code_display],
        outputs=[html_preview]
    )
    
    demo.load(
        fn=lambda: jump_to_sample(0),
        outputs=[current_index, image_display, html_code_display, info_text]
    ).then(
        fn=render_html,
        inputs=[html_code_display],
        outputs=[html_preview]
    )

if __name__ == "__main__":
    demo.launch(server_name="0.0.0.0", server_port=7860, share=False)
