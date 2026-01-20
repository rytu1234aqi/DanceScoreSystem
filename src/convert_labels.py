import json
import math
from pathlib import Path
import cv2

DATA_DIR = Path("data")
LABELS_SEC = DATA_DIR / "labels" / "labels_sec.json"
LABELS_FRAMES = DATA_DIR / "labels" / "labels_frames.json"
META_DIR = DATA_DIR / "meta"
VIDEOS_DIR = DATA_DIR / "videos"

def get_fps_from_video(video_path):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        return None
    fps = float(cap.get(cv2.CAP_PROP_FPS))
    cap.release()
    return fps

def sec_to_frame_floor_ceil(start_sec: float, end_sec: float, fps: float):
    # 更保守：起点向下取整、终点向上取整，避免漏掉动作边界
    start_f = int(math.floor(start_sec * fps))
    end_f = int(math.ceil(end_sec * fps))
    return start_f, end_f

def main():
    with open(LABELS_SEC, "r", encoding="utf-8") as f:
        labels_sec = json.load(f)

    labels_frames = {}

    for video_id, segs in labels_sec.items():
        meta_path = META_DIR / f"{video_id}.json"
        fps = None

        if meta_path.exists():
            with open(meta_path, "r", encoding="utf-8") as f:
                meta = json.load(f)
            fps = float(meta["fps"])
        else:
            # fallback: read fps from video file
            video_path = VIDEOS_DIR / f"{video_id}.mp4"
            fps = get_fps_from_video(video_path)
            if fps is None:
                raise FileNotFoundError(
                    f"Missing meta.json and cannot read video for video_id={video_id}. "
                    f"Expected meta: {meta_path} or video: {video_path}"
                )


        out_segs = []
        for s in segs:
            start_sec = float(s["start_sec"])
            end_sec = float(s["end_sec"])
            if end_sec <= start_sec:
                raise ValueError(f"Invalid segment (end<=start) in {video_id}: {s}")

            start_f, end_f = sec_to_frame_floor_ceil(start_sec, end_sec, fps)
            out_segs.append({
                "start_sec": start_sec,
                "end_sec": end_sec,
                "fps": fps,
                "start_frame": start_f,
                "end_frame": end_f,
                "action": s["action"],
                "quality": s.get("quality", None)
            })

        labels_frames[video_id] = out_segs

    LABELS_FRAMES.parent.mkdir(parents=True, exist_ok=True)
    with open(LABELS_FRAMES, "w", encoding="utf-8") as f:
        json.dump(labels_frames, f, ensure_ascii=False, indent=2)

    print(f"Saved: {LABELS_FRAMES}")

if __name__ == "__main__":
    main()