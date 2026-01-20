#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


def extract_pose(video_path: Path, out_pose_path: Path, out_meta_path: Path, model_path: str):
    model = YOLO(model_path)

    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    all_kpts = []
    J = 17  # YOLOv8 COCO-17

    for _ in tqdm(range(frame_count), desc=f"pose: {video_path.name}"):
        ok, frame = cap.read()
        if not ok:
            break

        res = model.predict(frame, verbose=False)[0]

        if res.keypoints is None or len(res.keypoints) == 0:
            all_kpts.append(np.zeros((J, 3), dtype=np.float32))
            continue

        kpts = res.keypoints.data.cpu().numpy().astype(np.float32)  # [N, J, 3]
        # 选“平均置信度最高”的那个人（单人视频足够）
        person_conf = kpts[:, :, 2].mean(axis=1)  # [N]
        idx = int(np.argmax(person_conf))
        one = kpts[idx]  # [J,3]

        # 防御：如果 J 不是 17（理论上不该），则截断或补零
        if one.shape[0] != J:
            tmp = np.zeros((J, 3), dtype=np.float32)
            m = min(J, one.shape[0])
            tmp[:m] = one[:m]
            one = tmp

        all_kpts.append(one)

    cap.release()

    pose_raw = np.stack(all_kpts, axis=0)  # [T,J,3]
    out_pose_path.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_pose_path, pose_raw)

    meta = {
        "video": video_path.name,
        "fps": fps,
        "width": w,
        "height": h,
        "frame_count": int(pose_raw.shape[0]),
        "joints": J,
        "format": "x,y,conf",
        "pose_model": model_path
    }
    out_meta_path.parent.mkdir(parents=True, exist_ok=True)
    with open(out_meta_path, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)

    print(f"[OK] saved pose_raw: {out_pose_path}")
    print(f"[OK] saved meta:     {out_meta_path}")


def main():
    parser = argparse.ArgumentParser(description="Extract YOLOv8 pose to pose_raw.npy ([T,17,3])")
    parser.add_argument("--video", type=str, required=True, help="Path to input video")
    parser.add_argument("--out_pose", type=str, default="", help="Output .npy path (default: data/pose_raw/<video_id>.npy)")
    parser.add_argument("--out_meta", type=str, default="", help="Output meta.json path (default: data/meta/<video_id>.json)")
    parser.add_argument("--model", type=str, default="yolov8n-pose.pt", help="Ultralytics pose model path/name")
    args = parser.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(video_path)

    video_id = video_path.stem
    out_pose_path = Path(args.out_pose) if args.out_pose else Path("data/pose_raw") / f"{video_id}.npy"
    out_meta_path = Path(args.out_meta) if args.out_meta else Path("data/meta") / f"{video_id}.json"

    extract_pose(video_path, out_pose_path, out_meta_path, args.model)


if __name__ == "__main__":
    main()
