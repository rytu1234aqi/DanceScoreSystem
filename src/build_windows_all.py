#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np

QUALITY_MAP = {"bad": 0, "mid": 1, "good": 2}


def overlap_ratio(ws: int, we: int, ss: int, se: int) -> float:
    inter = max(0, min(we, se) - max(ws, ss))
    return inter / max(1, (we - ws))


def window_label(ws: int, we: int, segs: List[dict], overlap_thr: float) -> Tuple[int, int, int]:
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
            return y_action, -1, 0
        if q not in QUALITY_MAP:
            raise ValueError(f"Unknown quality '{q}', expected {list(QUALITY_MAP.keys())}")
        return y_action, QUALITY_MAP[q], 1
    return 0, -1, 0


def get_action_segs(labels_frames: Dict, video_id: str, action: str) -> List[dict]:
    if video_id not in labels_frames:
        return []
    segs = []
    for s in labels_frames[video_id]:
        if s.get("action") == action:
            segs.append(s)
    return segs


def build_for_video(pose_norm: np.ndarray, mask: np.ndarray, segs: List[dict],
                    window: int, stride: int, overlap_thr: float):
    T = pose_norm.shape[0]
    if T < window:
        return None

    X_list, M_list, yA_list, yQ_list, qmask_list, vid_list, ws_list = [], [], [], [], [], [], []

    for ws in range(0, T - window + 1, stride):
        we = ws + window
        x = pose_norm[ws:we].astype(np.float32)  # [W,17,2]
        m = mask[ws:we].astype(np.uint8)         # [W,17]

        yA, yQ, qm = window_label(ws, we, segs, overlap_thr)

        X_list.append(x)
        M_list.append(m)
        yA_list.append(yA)
        yQ_list.append(yQ)
        qmask_list.append(qm)
        ws_list.append(ws)

    if not X_list:
        return None

    return {
        "X": np.stack(X_list, axis=0),
        "mask": np.stack(M_list, axis=0),
        "y_action": np.array(yA_list, dtype=np.int64),
        "y_quality": np.array(yQ_list, dtype=np.int64),
        "quality_mask": np.array(qmask_list, dtype=np.uint8),
        "window_start": np.array(ws_list, dtype=np.int64),
    }


def main():
    p = argparse.ArgumentParser(description="Build merged window dataset from all pose_norm files.")
    p.add_argument("--pose_dir", type=str, default="data/pose_norm")
    p.add_argument("--labels", type=str, default="data/labels/labels_frames.json")
    p.add_argument("--out", type=str, default="data/windows/dataset_windows.npz")
    p.add_argument("--action", type=str, default="box_step")
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--stride", type=int, default=16)
    p.add_argument("--overlap_thr", type=float, default=0.5)
    args = p.parse_args()

    pose_dir = Path(args.pose_dir)
    pose_files = sorted(pose_dir.glob("*_pose_norm.npy"))
    if not pose_files:
        raise FileNotFoundError(f"No *_pose_norm.npy found in {pose_dir}")

    with open(args.labels, "r", encoding="utf-8") as f:
        labels_frames = json.load(f)

    all_X, all_M = [], []
    all_yA, all_yQ, all_qm = [], [], []
    all_vid_idx, all_ws = [], []

    video_ids = [pf.name.replace("_pose_norm.npy", "") for pf in pose_files]
    vid_to_idx = {vid: i for i, vid in enumerate(video_ids)}

    for pf in pose_files:
        video_id = pf.name.replace("_pose_norm.npy", "")
        mask_path = pose_dir / f"{video_id}_mask.npy"
        if not mask_path.exists():
            raise FileNotFoundError(f"Missing mask for {video_id}: {mask_path}")

        pose_norm = np.load(pf)
        mask = np.load(mask_path)

        segs = get_action_segs(labels_frames, video_id, args.action)
        out = build_for_video(pose_norm, mask, segs, args.window, args.stride, args.overlap_thr)
        if out is None:
            print(f"[SKIP] {video_id}: too short or no windows")
            continue

        n = out["X"].shape[0]
        all_X.append(out["X"])
        all_M.append(out["mask"])
        all_yA.append(out["y_action"])
        all_yQ.append(out["y_quality"])
        all_qm.append(out["quality_mask"])
        all_ws.append(out["window_start"])
        all_vid_idx.append(np.full((n,), vid_to_idx[video_id], dtype=np.int64))

        pos = int(out["y_action"].sum())
        qsup = int(out["quality_mask"].sum())
        print(f"[OK] {video_id}: windows={n}, action1={pos}, q_sup={qsup}, segs={len(segs)}")

    if not all_X:
        raise RuntimeError("No windows generated from any video.")

    X = np.concatenate(all_X, axis=0)
    M = np.concatenate(all_M, axis=0)
    yA = np.concatenate(all_yA, axis=0)
    yQ = np.concatenate(all_yQ, axis=0)
    qm = np.concatenate(all_qm, axis=0)
    ws = np.concatenate(all_ws, axis=0)
    vid_idx = np.concatenate(all_vid_idx, axis=0)

    out_path = Path(args.out)
    out_path.parent.mkdir(parents=True, exist_ok=True)
    np.savez_compressed(
        out_path,
        X=X, mask=M,
        y_action=yA, y_quality=yQ, quality_mask=qm,
        window_start=ws, video_index=vid_idx,
        video_ids=np.array(video_ids, dtype=object)
    )

    print(f"[DONE] saved dataset: {out_path}")
    print(f"  total windows: {X.shape[0]}")
    print(f"  action=1: {int(yA.sum())} ({float(yA.mean()):.1%})")
    print(f"  quality supervised: {int(qm.sum())} ({float(qm.mean()):.1%})")


if __name__ == "__main__":
    main()
