import gradio as gr
import os
import cv2
import numpy as np
import time
from pathlib import Path

# 引入推理类
from src.infer_multiscore import MultiScoreInferencer

# 配置
MODEL_PATH = "data/models/skeleton_transformer_v2.pt"
YOLO_MODEL = "yolov8n-pose.pt"
NUM_SCORES = 10

# 评分维度的名称（示例，你可以修改为真实的维度名）
SCORE_NAMES = [
    "预备姿势", "起动加速", "身体姿态", "步伐节奏", 
    "摆臂幅度", "核心稳定性", "动作连贯性", "力量感", 
    "精神面貌", "总体印象"
]

# 初始化推理器 (全局单例，避免重复加载)
# 注意：在 Gradio reload 模式下可能会重置
try:
    inferencer = MultiScoreInferencer(
        model_path=MODEL_PATH,
        num_scores=NUM_SCORES,
        yolo_model=YOLO_MODEL
    )
    print("Model loaded successfully.")
except Exception as e:
    print(f"Error loading model: {e}")
    inferencer = None

def process_video(video_path):
    if inferencer is None:
        return "模型加载失败，请检查控制台输出。", {}, "❌ Error"

    if video_path is None:
        return "请先上传或录制视频。", {}, "⚠️ No Video"

    print(f"Processing {video_path}...")
    start_time = time.time()
    
    try:
        # 调用推理
        result = inferencer.infer_video(video_path)
        
        if "error" in result:
            return f"处理出错: {result['error']}", {}, "❌ Error"

        # 格式化输出
        scores = result["scores"]
        
        # 1. 雷达图数据 / 条形图数据
        # Gradio Label 组件可以显示 Key-Value 条形图
        score_dict = {name: round(score, 1) for name, score in zip(SCORE_NAMES, scores)}
        
        # 2. 总体评价文本
        avg_score = np.mean(scores)
        
        if avg_score >= 8.5:
            verdict = "🏆 优秀 (Excellent)"
            color = "green"
        elif avg_score >= 7.0:
            verdict = "✅ 良好 (Good)"
            color = "blue"
        elif avg_score >= 6.0:
            verdict = "⚠️ 及格 (Pass)"
            color = "orange"
        else:
            verdict = "❌ 需努力 (Improvement Needed)"
            color = "red"

        summary_md = f"""
        ### 📊 分析报告
        - **状态**: {result['message']}
        - **动作置信度**: {result['action_prob']:.2f}
        - **总耗时**: {time.time() - start_time:.2f}s
        
        ## <span style="color:{color}">最终评级: {verdict}</span>
        ## <span style="color:{color}">平均分: {avg_score:.1f} / 10</span>
        """
        
        return summary_md, score_dict, f"{avg_score:.1f}"

    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"发生内部错误: {str(e)}", {}, "Error"


# 构建 Gradio 界面
custom_css = """
.container { max-width: 1200px; margin: auto; }
.header { text-align: center; margin-bottom: 20px; }
.score-box { font-size: 3em; font-weight: bold; text-align: center; }
"""

with gr.Blocks(theme=gr.themes.Soft(), css=custom_css, title="AI 智能动作评分系统") as demo:
    
    with gr.Column(elem_classes="container"):
        gr.Markdown(
            """
            # 🤸‍♂️ AI 智能体测动作评分系统
            ### 基于 Transformer 与计算机视觉的自动评分展示
            """, 
            elem_classes="header"
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                # 视频输入区：Tab 切换上传和录制
                with gr.Tab("📹 上传视频"):
                    video_upload = gr.Video(label="点击上传视频文件", sources=["upload"])
                with gr.Tab("🔴 摄像头录制"):
                    video_record = gr.Video(label="点击开始录制", sources=["webcam"])
                
                submit_btn = gr.Button("🚀 开始分析", variant="primary", size="lg")
            
            with gr.Column(scale=1):
                # 结果展示区
                total_score_display = gr.Textbox(label="综合得分", value="-", elem_classes="score-box")
                result_markdown = gr.Markdown("请上传视频并点击分析...")
                
                # 细分评分图表
                gr.Markdown("### 📋 细分维度评分")
                score_chart = gr.Label(num_top_classes=10, label="各维度得分 (1-10)")

    # 逻辑绑定
    def on_submit(v_up, v_rec):
        # 优先使用上传的视频，如果为空则使用录制的
        video = v_up if v_up is not None else v_rec
        return process_video(video)

    submit_btn.click(
        fn=on_submit,
        inputs=[video_upload, video_record],
        outputs=[result_markdown, score_chart, total_score_display]
    )

if __name__ == "__main__":
    demo.launch()
