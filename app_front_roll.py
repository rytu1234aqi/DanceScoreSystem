import os
import tempfile
from typing import Any, Tuple, Optional, Dict, List

import cv2
import numpy as np
import gradio as gr
import mediapipe as mp

# -----------------------------
# 你的评分逻辑（来自你之前的脚本，基本原样搬过来）
# -----------------------------

# MediaPipe Pose landmark index (11/12肩, 15/16手腕, 23/24髋)
L_SHO, R_SHO = 11, 12
L_WRI, R_WRI = 15, 16
L_HIP, R_HIP = 23, 24


def unit(v):
    n = np.linalg.norm(v) + 1e-9
    return v / n


def ema(arr, alpha=0.25):
    out = arr.copy()
    for i in range(1, len(arr)):
        out[i] = alpha * arr[i] + (1 - alpha) * out[i - 1]
    return out


# 为了更快：全局复用 landmarker（避免每次点按钮都重新加载模型）
_LANDMARKER = None
_LANDMARKER_MODEL_PATH = None


def get_landmarker(model_path: str):
    global _LANDMARKER, _LANDMARKER_MODEL_PATH

    if _LANDMARKER is not None and _LANDMARKER_MODEL_PATH == model_path:
        return _LANDMARKER

    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,  # VIDEO 模式（逐帧+timestamp_ms）
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    _LANDMARKER = PoseLandmarker.create_from_options(options)
    _LANDMARKER_MODEL_PATH = model_path
    return _LANDMARKER


def extract_world_landmarks(video_path: str, model_path: str):
    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)
    if not fps or fps < 1e-6:
        fps = 30.0

    landmarker = get_landmarker(model_path)

    frames_world = []
    frame_idx = 0

    while True:
        ok, frame_bgr = cap.read()
        if not ok:
            break

        frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
        mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

        timestamp_ms = int((frame_idx / fps) * 1000)
        result = landmarker.detect_for_video(mp_image, timestamp_ms)

        if result.pose_world_landmarks:
            w = result.pose_world_landmarks[0]
            pts = np.array([[lm.x, lm.y, lm.z] for lm in w], dtype=np.float32)
            frames_world.append(pts)

        frame_idx += 1

    cap.release()

    if len(frames_world) < 10:
        raise RuntimeError("Valid pose frames too few：请确保全身入镜、光线充足、人物无遮挡、画面清晰。")

    W = np.stack(frames_world, axis=0)
    return W, fps


def compute_3_penalties(W: np.ndarray, fps: float):
    T = W.shape[0]
    dt = 1.0 / fps

    shoulder_mid = (W[:, L_SHO] + W[:, R_SHO]) / 2
    hip_mid      = (W[:, L_HIP] + W[:, R_HIP]) / 2
    wrist_y      = np.minimum(W[:, L_WRI, 1], W[:, R_WRI, 1])

    shoulder_width = np.linalg.norm(W[:, R_SHO] - W[:, L_SHO], axis=1) + 1e-6

    hip_mid_sm = ema(hip_mid, alpha=0.2)
    wrist_y_sm = ema(wrist_y, alpha=0.2)

    # (1) 轴线偏移（斜侧机位更稳：投影到身体左右轴）
    u = unit(W[0, R_SHO] - W[0, L_SHO])
    s = np.dot(hip_mid_sm - hip_mid_sm[0], u)
    axis_drift = float(np.std(s / shoulder_width))

    # (2) 连贯性停顿次数
    v = np.linalg.norm(np.diff(hip_mid_sm, axis=0), axis=1) / dt
    v = ema(v, alpha=0.2)
    v_med = np.median(v)
    v_th  = max(0.05, 0.25 * v_med)

    min_pause_sec = 0.30
    min_pause_n   = int(min_pause_sec * fps)

    pauses = 0
    run = 0
    for i in range(len(v)):
        if v[i] < v_th:
            run += 1
        else:
            if run >= min_pause_n:
                pauses += 1
            run = 0
    if run >= min_pause_n:
        pauses += 1

    # (3) 附加支撑比例（末段 0.6 秒窗口）
    tail_sec = 0.6
    tail_n   = max(5, int(tail_sec * fps))
    a = max(0, T - tail_n)
    b = T

    ground_y = np.percentile(wrist_y_sm[a:b], 5)
    eps = 0.03  # 建议你后续用样本校准
    support_mask = (wrist_y_sm[a:b] <= ground_y + eps).astype(np.float32)
    extra_support_ratio = float(support_mask.mean())

    # 扣分（体测风格）
    score = 100
    reasons = []

    if extra_support_ratio < 0.10:
        pass
    elif extra_support_ratio < 0.35:
        score -= 10
        reasons.append(f"略带支撑：起立末段手撑垫比例={extra_support_ratio:.2f}（-10）")
    else:
        score -= 20
        reasons.append(f"明显手撑垫：起立末段手撑垫比例={extra_support_ratio:.2f}（-20）")

    if pauses >= 1:
        ded = min(20, pauses * 10)
        score -= ded
        reasons.append(f"动作不连贯：检测到停顿次数={pauses}（-{ded}）")

    if axis_drift < 0.05:
        pass
    elif axis_drift < 0.12:
        score -= 5
        reasons.append(f"方向轻微跑偏：axis_drift={axis_drift:.3f}（-5）")
    else:
        score -= 15
        reasons.append(f"方向明显跑偏：axis_drift={axis_drift:.3f}（-15）")

    score = max(0, score)

    metrics = {
        "axis_drift": axis_drift,
        "pauses": pauses,
        "extra_support_ratio": extra_support_ratio,
        "fps": fps,
        "frames": int(T),
    }
    return score, metrics, reasons


# -----------------------------
# Gradio 前端
# -----------------------------

def normalize_gradio_video_input(video: Any) -> Optional[str]:
    """
    兼容不同 gradio 版本的 Video 输入格式：
    - 可能是 str（文件路径）
    - 可能是 dict / tuple（包含路径）
    """
    if video is None:
        return None
    if isinstance(video, str):
        return video
    if isinstance(video, dict):
        # 常见键：'path'
        if "path" in video and isinstance(video["path"], str):
            return video["path"]
    if isinstance(video, (tuple, list)) and len(video) > 0:
        # 有些版本返回 (path, ...) 或 (numpy, ...)
        if isinstance(video[0], str):
            return video[0]
    return None


def score_video(upload_video, webcam_video, model_path: str):
    video_path = normalize_gradio_video_input(upload_video) or normalize_gradio_video_input(webcam_video)
    if not video_path:
        return gr.Markdown("请先上传或录制一个视频。"), None, None

    if not os.path.exists(model_path):
        return gr.Markdown(f"模型文件不存在：`{model_path}`"), None, None

    try:
        W, fps = extract_world_landmarks(video_path, model_path)
        score, metrics, reasons = compute_3_penalties(W, fps)

        # 好看的展示
        lines = [
            f"## 总分：**{score}/100**",
            "",
            "### 指标（原始值）",
            f"- 轴线偏移 axis_drift：`{metrics['axis_drift']:.4f}`（越小越好）",
            f"- 停顿次数 pauses：`{metrics['pauses']}`（越少越好）",
            f"- 附加支撑比例 extra_support_ratio：`{metrics['extra_support_ratio']:.2f}`（越小越好）",
            "",
            "### 扣分原因",
        ]
        if reasons:
            lines += [f"- {r}" for r in reasons]
        else:
            lines += ["- 无（3项均未触发扣分）"]

        md = "\n".join(lines)
        return gr.Markdown(md), metrics, reasons

    except Exception as e:
        return gr.Markdown(f"评分失败：`{e}`"), None, None


CSS = """
#title {font-size: 28px; font-weight: 700; margin-bottom: 6px;}
#subtitle {color: #666; margin-bottom: 14px;}
.card {border: 1px solid rgba(0,0,0,.08); border-radius: 14px; padding: 14px;}
"""

def build_ui(default_model_path: str):
    theme = gr.themes.Soft()

    with gr.Blocks(theme=theme, css=CSS, title="前滚翻体测评分") as demo:
        gr.Markdown('<div id="title">前滚翻体测评分（MVP）</div>')
        gr.Markdown('<div id="subtitle">上传或录制一段“只包含一次前滚翻”的短视频，点击开始评分。</div>')

        with gr.Row():
            with gr.Column(scale=1):
                with gr.Tab("上传视频"):
                    upload_video = gr.Video(
                        label="上传视频（建议 3–6 秒，只含一次前滚翻）",
                        sources=["upload"],  # upload / webcam 来源由 Gradio Video 支持 :contentReference[oaicite:2]{index=2}
                    )
                with gr.Tab("录制视频"):
                    webcam_video = gr.Video(
                        label="录制视频（摄像头）",
                        sources=["webcam"],  # 录制同样由 Video 组件支持 :contentReference[oaicite:3]{index=3}
                    )

                model_path = gr.Textbox(
                    label="Pose Landmarker 模型路径（.task）",
                    value=default_model_path,
                )

                btn = gr.Button("开始评分", variant="primary")

            with gr.Column(scale=1):
                with gr.Group(elem_classes=["card"]):
                    result_md = gr.Markdown("等待评分…")
                metrics_json = gr.JSON(label="metrics（便于你后续做阈值校准）")
                reasons_json = gr.JSON(label="reasons（扣分列表）")

        btn.click(
            fn=score_video,
            inputs=[upload_video, webcam_video, model_path],
            outputs=[result_md, metrics_json, reasons_json],
        )

        gr.Markdown(
            "#### 提示\n"
            "- 浏览器可播放的视频通常需要合适的容器/编码（如 mp4+h264）。Gradio 文档也明确了可播放的组合，并会在必要时尝试转换。"

        )

    return demo


if __name__ == "__main__":
    # 把这里改成你本机的默认模型路径
    demo = build_ui(default_model_path=r".\models\pose_landmarker_full.task")
    demo.launch()
