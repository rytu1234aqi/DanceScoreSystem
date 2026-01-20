import gradio as gr
import time
import pandas as pd
from src.infer_v2_class import InferV2

# 配置
MODEL_PATH = "data/models/skeleton_transformer_v2.pt" # 或 best.pt
YOLO_MODEL = "yolov8n-pose.pt"

try:
    inferencer = InferV2(MODEL_PATH, YOLO_MODEL)
    print("V2 Model loaded.")
except Exception as e:
    print(f"Error loading V2 model: {e}")
    inferencer = None

def process_video_v2(video_path):
    if inferencer is None:
        return "模型加载失败", None, "Error"
    if video_path is None:
        return "请上传视频", None, "No Video"
        
    start_time = time.time()
    try:
        res = inferencer.infer(video_path)
        if "error" in res:
            return f"Error: {res['error']}", None, "Error"
            
        segs = res["segments"]
        overall = res["overall_score"]
        
        # 构造表格数据
        # 列: Start(s), End(s), Quality, Score, Prob(Bad), Prob(Mid), Prob(Good)
        table_data = []
        for s in segs:
            probs = s["quality_probs"]
            row = [
                f"{s['start_sec']:.2f}",
                f"{s['end_sec']:.2f}",
                s["quality_pred"].upper(),
                f"{s['quality_score']:.1f}",
                f"{probs['bad']:.2f}",
                f"{probs['mid']:.2f}",
                f"{probs['good']:.2f}"
            ]
            table_data.append(row)
            
        headers = ["开始(s)", "结束(s)", "质量评级", "得分", "P(Bad)", "P(Mid)", "P(Good)"]
        df = pd.DataFrame(table_data, columns=headers)
        
        # 评级
        if overall >= 85:
            verdict = "优秀 (Excellent)"
            color = "green"
        elif overall >= 70:
            verdict = "良好 (Good)"
            color = "blue"
        elif overall >= 60:
            verdict = "及格 (Pass)"
            color = "orange"
        else:
            verdict = "不及格 (Fail)"
            color = "red"
            
        summary = f"""
        ### 分析完成
        - **检测片段数**: {len(segs)}
        - **耗时**: {time.time() - start_time:.2f}s
        
        ## <span style="color:{color}">综合评级: {verdict}</span>
        ## <span style="color:{color}">总分: {overall:.1f}</span>
        """
        
        return summary, df, f"{overall:.1f}"
        
    except Exception as e:
        import traceback
        traceback.print_exc()
        return f"内部错误: {e}", None, "Error"

# UI
custom_css = """
.container { max-width: 1200px; margin: auto; }
.header { text-align: center; }
.score-box { font-size: 3em; font-weight: bold; text-align: center; }
"""

with gr.Blocks(theme=gr.themes.Soft(), css=custom_css, title="AI 动作评分系统 (V2)") as demo:
    with gr.Column(elem_classes="container"):
        gr.Markdown(
            """
            # 🤸‍♂️ AI 智能体测动作评分系统 (V2 模型)
            ### 基于时序动作检测与质量分类
            """, elem_classes="header"
        )
        
        with gr.Row():
            with gr.Column(scale=1):
                with gr.Tab("上传视频"):
                    v_up = gr.Video(sources=["upload"])
                with gr.Tab("录制视频"):
                    v_rec = gr.Video(sources=["webcam"])
                btn = gr.Button("开始分析", variant="primary", size="lg")
                
            with gr.Column(scale=1):
                score_display = gr.Textbox(label="综合得分", value="-", elem_classes="score-box")
                md_res = gr.Markdown("等待分析...")
                
                gr.Markdown("### 📋 动作片段详情")
                df_res = gr.Dataframe(
                    headers=["开始(s)", "结束(s)", "质量评级", "得分", "P(Bad)", "P(Mid)", "P(Good)"],
                    datatype=["str", "str", "str", "str", "str", "str", "str"],
                    interactive=False
                )
                
    def on_click(v1, v2):
        v = v1 if v1 is not None else v2
        return process_video_v2(v)
        
    btn.click(on_click, inputs=[v_up, v_rec], outputs=[md_res, df_res, score_display])

if __name__ == "__main__":
    demo.launch()
