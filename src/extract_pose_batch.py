#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from tqdm import tqdm
from ultralytics import YOLO


def extract_one(model, video_path: Path, out_pose: Path, out_meta: Path, joints: int = 17):
    cap = cv2.VideoCapture(str(video_path))
    if not cap.isOpened():
        raise RuntimeError(f"Cannot open video: {video_path}")

    fps = float(cap.get(cv2.CAP_PROP_FPS))
    w = int(cap.get(cv2.CAP_PROP_FRAME_WIDTH))
    h = int(cap.get(cv2.CAP_PROP_FRAME_HEIGHT))
    frame_count = int(cap.get(cv2.CAP_PROP_FRAME_COUNT))

    all_kpts = []
    for _ in tqdm(range(frame_count), desc=f"pose: {video_path.name}", leave=False):
        ok, frame = cap.read()
        if not ok:
            break

        res = model.predict(frame, verbose=False)[0]
        if res.keypoints is None or len(res.keypoints) == 0:
            all_kpts.append(np.zeros((joints, 3), dtype=np.float32))
            continue

        kpts = res.keypoints.data.cpu().numpy().astype(np.float32)  # [N, J, 3]
        # 单人MVP：取均值置信度最高的那个人
        person_conf = kpts[:, :, 2].mean(axis=1)
        idx = int(np.argmax(person_conf))
        one = kpts[idx]

        if one.shape[0] != joints:
            tmp = np.zeros((joints, 3), dtype=np.float32)
            m = min(joints, one.shape[0])
            tmp[:m] = one[:m]
            one = tmp

        all_kpts.append(one)

    cap.release()

    pose_raw = np.stack(all_kpts, axis=0)  # [T,J,3]
    out_pose.parent.mkdir(parents=True, exist_ok=True)
    np.save(out_pose, pose_raw)

    meta = {
        "video": video_path.name,
        "fps": fps,
        "width": w,
        "height": h,
        "frame_count": int(pose_raw.shape[0]),
        "joints": joints,
        "format": "x,y,conf"
    }
    out_meta.parent.mkdir(parents=True, exist_ok=True)
    with open(out_meta, "w", encoding="utf-8") as f:
        json.dump(meta, f, ensure_ascii=False, indent=2)


def main():
    p = argparse.ArgumentParser(description="Batch extract YOLOv8 pose to data/pose_raw and data/meta")
    p.add_argument("--video_dir", type=str, default="data/videos")
    p.add_argument("--out_pose_dir", type=str, default="data/pose_raw")
    p.add_argument("--out_meta_dir", type=str, default="data/meta")
    p.add_argument("--model", type=str, default="yolov8n-pose.pt")
    p.add_argument("--pattern", type=str, default="*.mp4")
    args = p.parse_args()

    video_dir = Path(args.video_dir)
    out_pose_dir = Path(args.out_pose_dir)
    out_meta_dir = Path(args.out_meta_dir)

    vids = sorted(video_dir.glob(args.pattern))
    if not vids:
        raise FileNotFoundError(f"No videos found in {video_dir} with pattern {args.pattern}")

    model = YOLO(args.model)

    for vp in tqdm(vids, desc="Videos"):
        vid = vp.stem
        out_pose = out_pose_dir / f"{vid}.npy"
        out_meta = out_meta_dir / f"{vid}.json"
        extract_one(model, vp, out_pose, out_meta)
        print(f"[OK] {vid}: pose_raw -> {out_pose}, meta -> {out_meta}")


if __name__ == "__main__":
    main()
