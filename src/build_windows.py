#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np


QUALITY_MAP = {"bad": 0, "mid": 1, "good": 2}


def load_segments(labels_frames: Dict, video_id: str, target_action: str) -> List[dict]:
    if video_id not in labels_frames:
        raise KeyError(f"video_id '{video_id}' not found in labels_frames.json keys={list(labels_frames.keys())[:10]}...")

    segs = []
    for s in labels_frames[video_id]:
        if s.get("action") != target_action:
            continue
        if "start_frame" not in s or "end_frame" not in s:
            raise ValueError(f"Segment missing start_frame/end_frame: {s}")
        segs.append(s)
    return segs


def overlap_ratio(ws: int, we: int, ss: int, se: int) -> float:
    """Overlap ratio between window [ws,we) and segment [ss,se) w.r.t window length."""
    inter = max(0, min(we, se) - max(ws, ss))
    return inter / max(1, (we - ws))


def window_label(
    ws: int,
    we: int,
    segs: List[dict],
    overlap_thr: float
) -> Tuple[int, int, int]:
    """
    Returns:
      y_action: 0/1
      y_quality: {-1,0,1,2}
      quality_mask: 0/1
    """
    best_r = 0.0
    best_seg = None
    for s in segs:
        r = overlap_ratio(ws, we, int(s["start_frame"]), int(s["end_frame"]))
        if r > best_r:
            best_r = r
            best_seg = s

    if best_r >= overlap_thr and best_seg is not None:
        y_action = 1
        q = best_seg.get("quality", None)
        if q is None:
            # 允许没有质量标注：仍为方步，但不给质量监督
            return y_action, -1, 0
        if q not in QUALITY_MAP:
            raise ValueError(f"Unknown quality '{q}', expected one of {list(QUALITY_MAP.keys())}")
        return y_action, QUALITY_MAP[q], 1
    else:
        return 0, -1, 0


def build_windows(
    pose_norm: np.ndarray,  # [T,17,2]
    mask: np.ndarray,       # [T,17]
    segs: List[dict],
    window: int,
    stride: int,
    overlap_thr: float
) -> Dict[str, np.ndarray]:
    T = pose_norm.shape[0]
    if T < window:
        raise ValueError(f"Sequence too short: T={T} < window={window}")

    X_list, M_list, yA_list, yQ_list, qmask_list, ws_list = [], [], [], [], [], []

    for ws in range(0, T - window + 1, stride):
        we = ws + window
        x = pose_norm[ws:we]          # [window,17,2]
        m = mask[ws:we]               # [window,17]

        y_action, y_quality, qmask = window_label(ws, we, segs, overlap_thr)

        X_list.append(x.astype(np.float32))
        M_list.append(m.astype(np.uint8))
        yA_list.append(int(y_action))
        yQ_list.append(int(y_quality))
        qmask_list.append(int(qmask))
        ws_list.append(int(ws))

    X = np.stack(X_list, axis=0)           # [N,window,17,2]
    M = np.stack(M_list, axis=0)           # [N,window,17]
    y_action = np.array(yA_list, np.int64) # [N]
    y_quality = np.array(yQ_list, np.int64)# [N]
    qmask = np.array(qmask_list, np.uint8) # [N]
    wstart = np.array(ws_list, np.int64)   # [N]

    return {
        "X": X,
        "mask": M,
        "y_action": y_action,
        "y_quality": y_quality,
        "quality_mask": qmask,
        "window_start": wstart
    }


def main():
    parser = argparse.ArgumentParser(description="Build sliding-window dataset from pose_norm + mask + labels_frames.json")
    parser.add_argument("--video_id", type=str, default="box_step1", help="Video id (stem of mp4/npy/json)")
    parser.add_argument("--pose_dir", type=str, default="data/pose_norm", help="Directory containing *_pose_norm.npy and *_mask.npy")
    parser.add_argument("--labels", type=str, default="data/labels/labels_frames.json", help="labels_frames.json path")
    parser.add_argument("--out", type=str, default="data/windows/box_step1_windows.npz", help="Output .npz path")
    parser.add_argument("--action", type=str, default="box_step", help="Target action label name")
    parser.add_argument("--window", type=int, default=64, help="Window length in frames")
    parser.add_argument("--stride", type=int, default=16, help="Stride in frames")
    parser.add_argument("--overlap_thr", type=float, default=0.5, help="Overlap ratio threshold for action=1")
    args = parser.parse_args()

    pose_dir = Path(args.pose_dir)
    pose_path = pose_dir / f"{args.video_id}_pose_norm.npy"
    mask_path = pose_dir / f"{args.video_id}_mask.npy"

    if not pose_path.exists():
        raise FileNotFoundError(f"Missing pose_norm: {pose_path}")
    if not mask_path.exists():
        raise FileNotFoundError(f"Missing mask: {mask_path}")

    pose_norm = np.load(pose_path)  # [T,17,2]
    mask = np.load(mask_path)       # [T,17]

    with open(args.labels, "r", encoding="utf-8") as f:
        labels_frames = json.load(f)

    segs = load_segments(labels_frames, args.video_id, args.action)

    out = build_windows(
        pose_norm=pose_norm,
        mask=mask,
        segs=segs,
        window=args.window,
        stride=args.stride,
        overlap_thr=args.overlap_thr
    )

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(out_path, **out)

    # 简单统计
    n = out["X"].shape[0]
    n_action = int(out["y_action"].sum())
    n_q = int(out["quality_mask"].sum())

    print(f"[OK] saved: {out_path}")
    print(f"  windows: {n}")
    print(f"  action=1 windows: {n_action} ({n_action/n:.1%})")
    print(f"  quality supervised windows: {n_q} ({n_q/n:.1%})")
    if n_action == 0:
        print("  WARNING: no positive action windows. Check your labels_frames segments and overlap_thr.")
    if n_q == 0:
        print("  NOTE: no quality labels used (quality missing or all non-action). This is OK for stage-1 action training.")


if __name__ == "__main__":
    main()
