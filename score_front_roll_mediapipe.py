import argparse
import cv2
import numpy as np
import mediapipe as mp

# --------- MediaPipe landmark index（官方列表）---------
# 11 left shoulder, 12 right shoulder, 15 left wrist, 16 right wrist, 23 left hip, 24 right hip
# 来源：Pose Landmarker 的 “Pose landmarker model” 列表 :contentReference[oaicite:6]{index=6}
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

def extract_world_landmarks(video_path: str, model_path: str):
    """
    返回：
      W: [T,33,3] world landmarks（None帧会被丢弃）
      fps: 帧率
    """
    BaseOptions = mp.tasks.BaseOptions
    PoseLandmarker = mp.tasks.vision.PoseLandmarker
    PoseLandmarkerOptions = mp.tasks.vision.PoseLandmarkerOptions
    RunningMode = mp.tasks.vision.RunningMode

    cap = cv2.VideoCapture(video_path)
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = cap.get(cv2.CAP_PROP_FPS)  # OpenCV 视频属性 :contentReference[oaicite:7]{index=7}
    if not fps or fps < 1e-6:
        fps = 30.0

    options = PoseLandmarkerOptions(
        base_options=BaseOptions(model_asset_path=model_path),
        running_mode=RunningMode.VIDEO,  # VIDEO 模式 :contentReference[oaicite:8]{index=8}
        num_poses=1,
        min_pose_detection_confidence=0.5,
        min_pose_presence_confidence=0.5,
        min_tracking_confidence=0.5
    )

    frames_world = []

    with PoseLandmarker.create_from_options(options) as landmarker:
        frame_idx = 0
        while True:
            ok, frame_bgr = cap.read()
            if not ok:
                break

            frame_rgb = cv2.cvtColor(frame_bgr, cv2.COLOR_BGR2RGB)
            mp_image = mp.Image(image_format=mp.ImageFormat.SRGB, data=frame_rgb)

            # 官方建议：VIDEO 模式用 timestamp_ms :contentReference[oaicite:9]{index=9}
            timestamp_ms = int((frame_idx / fps) * 1000)

            result = landmarker.detect_for_video(mp_image, timestamp_ms)
            if result.pose_world_landmarks:
                w = result.pose_world_landmarks[0]
                pts = np.array([[lm.x, lm.y, lm.z] for lm in w], dtype=np.float32)
                frames_world.append(pts)

            frame_idx += 1

    cap.release()

    if len(frames_world) < 10:
        raise RuntimeError("Valid pose frames too few. 请确保全身入镜、光线充足、人物无遮挡。")

    W = np.stack(frames_world, axis=0)
    return W, fps

def compute_3_penalties(W: np.ndarray, fps: float):
    """
    输入 W: [T,33,3] world landmarks
    输出：三个指标 + 扣分建议
    """
    T = W.shape[0]
    dt = 1.0 / fps

    shoulder_mid = (W[:, L_SHO] + W[:, R_SHO]) / 2
    hip_mid      = (W[:, L_HIP] + W[:, R_HIP]) / 2
    wrist_y      = np.minimum(W[:, L_WRI, 1], W[:, R_WRI, 1])  # 越“低”越接近地面（world坐标方向请用你视频确认）

    shoulder_width = np.linalg.norm(W[:, R_SHO] - W[:, L_SHO], axis=1) + 1e-6

    # 轻度平滑，减少抖动
    hip_mid_sm = ema(hip_mid, alpha=0.2)
    hip_x_sm   = ema(hip_mid_sm[:, 0], alpha=0.2)
    wrist_y_sm = ema(wrist_y, alpha=0.2)

    # -------------------------
    # (1) 轴线偏移：用“身体左右轴”投影（斜侧机位更稳）
    # -------------------------
    u = unit(W[0, R_SHO] - W[0, L_SHO])         # 身体左右方向
    s = np.dot(hip_mid_sm - hip_mid_sm[0], u)  # 在左右轴上的位移投影
    axis_drift = float(np.std(s / shoulder_width))  # 归一化后标准差，越小越直

    # -------------------------
    # (2) 连贯性停顿次数：髋中心速度在一段时间内过低 => 停顿
    # -------------------------
    v = np.linalg.norm(np.diff(hip_mid_sm, axis=0), axis=1) / dt  # [T-1]
    v = ema(v, alpha=0.2)

    # 用“中位速度”的一小部分做阈值（自适应，不同人/距离更稳）
    v_med = np.median(v)
    v_th  = max(0.05, 0.25 * v_med)  # 经验：低于中位数的 25% 认为在“明显慢/停”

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

    # -------------------------
    # (3) 附加支撑比例：动作末段（起立阶段）手腕是否仍贴近“地面高度”
    #    体测语义：无附加支撑 / 略带支撑 / 明显手撑垫
    # -------------------------
    # 先粗略取最后 0.6 秒作为“起立/结束窗口”（你先用剪好的单次动作视频）
    tail_sec = 0.6
    tail_n   = max(5, int(tail_sec * fps))
    a = max(0, T - tail_n)
    b = T

    # 用窗口内 wrist_y 的低分位数近似“地面高度”
    ground_y = np.percentile(wrist_y_sm[a:b], 5)
    eps = 0.03  # 这个阈值需要你用数据校准（见下方“校准方法”）
    support_mask = (wrist_y_sm[a:b] <= ground_y + eps).astype(np.float32)
    extra_support_ratio = float(support_mask.mean())

    # -------------------------
    # 把三个指标转成扣分（体测风格：先给满分，再扣）
    # -------------------------
    score = 100
    reasons = []

    # 附加支撑扣分（分档）
    if extra_support_ratio < 0.10:
        pass
    elif extra_support_ratio < 0.35:
        score -= 10
        reasons.append(f"略带支撑：起立末段手撑垫比例={extra_support_ratio:.2f}（-10）")
    else:
        score -= 20
        reasons.append(f"明显手撑垫：起立末段手撑垫比例={extra_support_ratio:.2f}（-20）")

    # 停顿扣分
    if pauses >= 1:
        ded = min(20, pauses * 10)
        score -= ded
        reasons.append(f"动作不连贯：检测到停顿次数={pauses}（-{ded}）")

    # 轴线偏移扣分（阈值先给一套可用默认值）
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
        "frames": T
    }
    return score, metrics, reasons

def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--video", required=True, help="剪好的、只包含一次前滚翻的短视频")
    ap.add_argument("--model", required=True, help="models/pose_landmarker_full.task")
    args = ap.parse_args()

    W, fps = extract_world_landmarks(args.video, args.model)
    score, metrics, reasons = compute_3_penalties(W, fps)

    print("\n=== 体测式前滚翻：3项扣分报告 ===")
    print(f"Total Score: {score}/100")
    print("Metrics:", {k: (round(v, 4) if isinstance(v, float) else v) for k, v in metrics.items()})

    if reasons:
        print("\nDeductions:")
        for r in reasons:
            print(" -", r)
    else:
        print("\nDeductions: 无（3项均未触发扣分）")

if __name__ == "__main__":
    main()
