import gradio as gr
import cv2
import numpy as np
import torch
import sys
import os
from pathlib import Path
import json
import matplotlib.pyplot as plt

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

from ultralytics import YOLO
from src.infer_multiscore import MultiScoreInferencer
from src.train_transformer_multiscore import SkeletonTransformerMultiScore
from src.preprocess_pose import preprocess_one

# --- Configuration ---
SCORE_NAMES = [
    "姿势", "握持", "平衡", "足部动作", "拉丁动作",
    "身体动作", "准备动作与恢复", "连续旋转", "绝缘与协调", "动力学"
]

MODEL_PATH = "data/models/skeleton_transformer_multiscore_best.pt"
YOLO_MODEL = "yolov8n-pose.pt"
WINDOW_SIZE = 160
DOWNSAMPLE = 2
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"

# --- Plotting Helper ---
def create_radar_chart(scores):
    """Creates a radar chart for the 10 scores."""
    categories = SCORE_NAMES
    N = len(categories)

    # We need to repeat the first value to close the circular graph:
    values = scores + [scores[0]]
    angles = [n / float(N) * 2 * np.pi for n in range(N)]
    angles += [angles[0]]

    fig, ax = plt.subplots(figsize=(6, 6), subplot_kw=dict(polar=True))
    
    # Draw one axe per variable + add labels
    plt.xticks(angles[:-1], categories, color='grey', size=8)
    
    # Draw ylabels
    ax.set_rlabel_position(0)
    plt.yticks([2, 4, 6, 8, 10], ["2", "4", "6", "8", "10"], color="grey", size=7)
    plt.ylim(0, 10)
    
    # Plot data
    ax.plot(angles, values, linewidth=1, linestyle='solid')
    ax.fill(angles, values, 'b', alpha=0.1)

    return fig

# --- Backend Logic: Video File Analysis ---
def analyze_video(video_path):
    if not video_path:
        return None, "请先上传或录制视频"
    
    try:
        inferencer = MultiScoreInferencer(
            model_path=MODEL_PATH,
            window=WINDOW_SIZE,
            downsample=DOWNSAMPLE,
            num_scores=10,
            yolo_model=YOLO_MODEL
        )
        
        result = inferencer.infer_video(video_path)
        
        if "error" in result:
            return None, f"错误: {result['error']}"
        
        scores = result["scores"]
        fig = create_radar_chart(scores)
        
        # Text report
        report = f"动作置信度: {result.get('action_prob', 0):.2f}\n"
        report += f"检测状态: {result.get('message', '')}\n\n"
        report += "--- 详细评分 ---\n"
        for name, val in zip(SCORE_NAMES, scores):
            report += f"{name}: {val:.1f}\n"
            
        return fig, report
        
    except Exception as e:
        return None, f"发生异常: {str(e)}"

# --- Backend Logic: Real-time Streaming ---
class RealtimeProcessor:
    def __init__(self):
        self.yolo = YOLO(YOLO_MODEL)
        self.model = SkeletonTransformerMultiScore(window=WINDOW_SIZE, num_scores=10).to(DEVICE)
        
        if os.path.exists(MODEL_PATH):
            state = torch.load(MODEL_PATH, map_location=DEVICE)
            if "model_state_dict" in state:
                state = state["model_state_dict"]
            self.model.load_state_dict(state)
        else:
            print(f"Warning: Model not found at {MODEL_PATH}")
            
        self.model.eval()
        self.buffer = []
        self.capacity = WINDOW_SIZE * DOWNSAMPLE
        
        # Drawing config
        self.skeleton = [
            (5, 7), (7, 9), (6, 8), (8, 10),
            (11, 13), (13, 15), (12, 14), (14, 16),
            (5, 6), (11, 12), (5, 11), (6, 12)
        ]

    def process(self, frame):
        if frame is None:
            return None, "No Signal"
            
        # 1. YOLO
        results = self.yolo(frame, verbose=False, stream=True)
        current_kpts = np.zeros((17, 3), dtype=np.float32)
        has_person = False
        
        for r in results:
            if len(r.keypoints.data) > 0:
                kpts = r.keypoints.data[0].cpu().numpy()
                current_kpts = kpts
                has_person = True
                
                # Draw Pose
                for i, (x, y, conf) in enumerate(kpts):
                    if conf > 0.3:
                        cv2.circle(frame, (int(x), int(y)), 4, (0, 255, 0), -1)
                for i, j in self.skeleton:
                    if kpts[i][2] > 0.3 and kpts[j][2] > 0.3:
                        pt1 = (int(kpts[i][0]), int(kpts[i][1]))
                        pt2 = (int(kpts[j][0]), int(kpts[j][1]))
                        cv2.line(frame, pt1, pt2, (0, 255, 0), 2)
                break
        
        # 2. Buffer Update
        self.buffer.append(current_kpts)
        if len(self.buffer) > self.capacity:
            self.buffer.pop(0)
            
        # 3. Inference
        action_detected = False
        scores = []
        msg = "等待动作..."
        
        if len(self.buffer) == self.capacity and has_person:
            raw_full = np.array(self.buffer, dtype=np.float32)
            raw_seq = raw_full[::DOWNSAMPLE]
            
            norm_seq, _, _ = preprocess_one(raw_seq, smooth_k=3)
            inp = torch.from_numpy(norm_seq).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                logits, pred_scores = self.model(inp)
                probs = torch.softmax(logits, dim=1)
                prob = probs[0, 1].item()
                
                if prob > 0.5: # Threshold
                    action_detected = True
                    scores = pred_scores[0].cpu().numpy()
                    msg = f"检测到动作 ({prob:.2f})"
        
        # 4. OSD (On Screen Display)
        if action_detected:
            avg = scores.mean()
            cv2.putText(frame, f"AVG SCORE: {avg:.1f}", (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 1, (0, 255, 255), 2)
            
            # Show top 3 scores or summary
            y = 80
            for i, s in enumerate(scores):
                name = SCORE_NAMES[i]
                cv2.putText(frame, f"{name}: {s:.1f}", (10, y), cv2.FONT_HERSHEY_SIMPLEX, 0.5, (200, 200, 200), 1)
                y += 20
        else:
            progress = len(self.buffer) / self.capacity
            cv2.rectangle(frame, (10, 10), (int(100 * progress), 20), (0, 255, 0), -1)
            cv2.putText(frame, msg, (10, 40), cv2.FONT_HERSHEY_SIMPLEX, 0.8, (0, 0, 255), 2)
            
        return frame

# --- Gradio App Interface ---
def stream_logic(image, state):
    if state is None:
        state = RealtimeProcessor()
    
    out_frame = state.process(image)
    return out_frame, state

with gr.Blocks(title="动作评分系统") as app:
    gr.Markdown("# 💃 智能舞蹈动作评分系统")
    
    with gr.Tab("📹 视频分析 (上传/录制)"):
        with gr.Row():
            with gr.Column():
                video_input = gr.Video(label="上传或录制视频", sources=["upload", "webcam"])
                analyze_btn = gr.Button("开始分析", variant="primary")
            
            with gr.Column():
                radar_output = gr.Plot(label="评分雷达图")
                text_output = gr.Textbox(label="详细报告", lines=12)
        
        analyze_btn.click(
            fn=analyze_video,
            inputs=[video_input],
            outputs=[radar_output, text_output]
        )

    with gr.Tab("🔴 实时检测 (Webcam)"):
        gr.Markdown("请允许浏览器访问摄像头。系统需要约10秒钟的数据缓冲才能开始评分。")
        with gr.Row():
            # streaming=True enables frame-by-frame processing (handled by .stream() in newer Gradio)
            cam_input = gr.Image(sources=["webcam"], label="摄像头")
            cam_output = gr.Image(label="实时反馈")
        
        # State to hold the processor
        processor_state = gr.State()
        
        cam_input.stream(
            fn=stream_logic,
            inputs=[cam_input, processor_state],
            outputs=[cam_output, processor_state]
        )

if __name__ == "__main__":
    app.launch()