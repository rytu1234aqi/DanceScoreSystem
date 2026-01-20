#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

# ====== Model (must match training architecture) ======

class SkeletonTransformer(nn.Module):
    def __init__(self, window=64, joints=17, in_dim=2, d_model=128, nhead=4, depth=3, dropout=0.1):
        super().__init__()
        self.window = window
        self.in_feat = joints * in_dim

        self.proj = nn.Linear(self.in_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=depth)

        self.action_head = nn.Linear(d_model, 2)
        self.quality_head = nn.Linear(d_model, 3)

    def forward(self, x):
        # x: [B,W,17,2]
        B, W, J, C = x.shape
        x = x.reshape(B, W, J * C)
        z = self.proj(x) + self.pos[:, :W, :]
        z = self.enc(z)
        feat = z.mean(dim=1)
        return self.action_head(feat), self.quality_head(feat)

# ====== Helpers ======

QUALITY_ID2NAME = {0: "bad", 1: "mid", 2: "good"}

def softmax_np(logits: np.ndarray, axis=-1):
    x = logits - logits.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-9)

def sliding_windows(X: np.ndarray, window: int, stride: int) -> Tuple[np.ndarray, np.ndarray]:
    """
    X: [T,17,2]
    return:
      WINS: [N,window,17,2]
      starts: [N]
    """
    T = X.shape[0]
    if T < window:
        return np.zeros((0, window, 17, 2), np.float32), np.zeros((0,), np.int64)
    wins = []
    starts = []
    for s in range(0, T - window + 1, stride):
        wins.append(X[s:s+window])
        starts.append(s)
    return np.stack(wins, axis=0).astype(np.float32), np.array(starts, dtype=np.int64)

def smooth_1d_binary(p: np.ndarray, k: int) -> np.ndarray:
    """Moving average smoothing for probabilities then threshold outside."""
    if k <= 1:
        return p
    pad = k // 2
    pp = np.pad(p, (pad, pad), mode="edge")
    kernel = np.ones(k, dtype=np.float32) / float(k)
    out = np.convolve(pp, kernel, mode="valid")
    return out.astype(np.float32)

def decode_segments_from_windows(
    starts: np.ndarray,
    p_action: np.ndarray,
    window: int,
    stride: int,
    fps: float,
    thr: float = 0.6,
    smooth_k: int = 3,
    min_len_frames: int = 30
) -> List[dict]:
    """
    Convert window-level action probabilities into frame-level segments.
    Strategy:
      - Smooth window probs
      - Threshold -> positive windows
      - Merge consecutive positive windows (by start index adjacency)
      - Convert merged region to frame interval
    """
    if len(starts) == 0:
        return []

    p_s = smooth_1d_binary(p_action, smooth_k)
    pos = p_s >= thr

    segs = []
    i = 0
    n = len(starts)
    while i < n:
        if not pos[i]:
            i += 1
            continue
        j = i
        while j + 1 < n and pos[j + 1] and (starts[j + 1] - starts[j] == stride):
            j += 1

        # merged windows [i..j]
        start_frame = int(starts[i])
        end_frame = int(starts[j] + window)

        if end_frame - start_frame >= min_len_frames:
            segs.append({
                "start_frame": start_frame,
                "end_frame": end_frame,
                "start_sec": start_frame / fps,
                "end_sec": end_frame / fps,
                "mean_p_action": float(p_s[i:j+1].mean()),
                "n_windows": int(j - i + 1),
                "win_i": int(i),
                "win_j": int(j),
            })

        i = j + 1

    return segs

def aggregate_quality_for_segment(
    seg: dict,
    starts: np.ndarray,
    quality_probs: np.ndarray,  # [N,3]
    window: int,
    stride: int
) -> dict:
    """
    For a decoded segment defined by windows [win_i..win_j], aggregate quality probs by mean.
    """
    i = seg["win_i"]
    j = seg["win_j"]
    qp = quality_probs[i:j+1]  # [k,3]
    mean_q = qp.mean(axis=0)
    pred_id = int(mean_q.argmax())
    seg = dict(seg)
    seg["quality_probs"] = {QUALITY_ID2NAME[k]: float(mean_q[k]) for k in range(3)}
    seg["quality_pred"] = QUALITY_ID2NAME[pred_id]
    # A simple scalar score (0-100): bad=50, mid=75, good=90 baseline, weighted by probs
    base = np.array([50.0, 75.0, 90.0], dtype=np.float32)
    seg["quality_score"] = float((mean_q * base).sum())
    return seg

# ====== Main ======

def main():
    p = argparse.ArgumentParser(description="Infer box_step segments and quality score from a video.")
    p.add_argument("--video", type=str, required=True, help="Path to input mp4")
    p.add_argument("--model_ckpt", type=str, default="data/models/skeleton_transformer_best.pt")
    p.add_argument("--window", type=int, default=64)
    p.add_argument("--stride", type=int, default=16)
    p.add_argument("--action_thr", type=float, default=0.6)
    p.add_argument("--smooth_k", type=int, default=3)
    p.add_argument("--min_len_sec", type=float, default=1.0)
    p.add_argument("--device", type=str, default="cpu")
    p.add_argument("--tmp_dir", type=str, default="data/tmp_infer", help="temp outputs pose_raw/meta/pose_norm")
    p.add_argument("--out_dir", type=str, default="data/infer")
    p.add_argument("--yolo_model", type=str, default="yolov8n-pose.pt", help="YOLO pose model for extraction")
    args = p.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    video_id = video_path.stem

    tmp_dir = Path(args.tmp_dir)
    tmp_dir.mkdir(parents=True, exist_ok=True)

    # Reuse your existing pipeline scripts by importing them is not reliable across setups,
    # so we implement minimal meta reading assumption:
    # We expect you already used extract_pose.py / preprocess_pose.py outputs.
    #
    # For practical use, we assume you have generated:
    #   data/pose_norm/<video_id>_pose_norm.npy
    #   data/meta/<video_id>.json
    #
    # If you prefer fully automatic in one command, tell me, I will give you a unified runner script.

    pose_norm_path = Path("data/pose_norm") / f"{video_id}_pose_norm.npy"
    meta_path = Path("data/meta") / f"{video_id}.json"

    if not pose_norm_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing required files for inference.\n"
            f"Need: {pose_norm_path} and {meta_path}\n"
            f"Please run:\n"
            f"  python -u src/extract_pose.py --video {video_path}\n"
            f"  python -u src/preprocess_pose.py\n"
        )

    pose_norm = np.load(pose_norm_path).astype(np.float32)  # [T,17,2]
    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    fps = float(meta["fps"])

    # Build windows
    WINS, starts = sliding_windows(pose_norm, args.window, args.stride)
    if len(starts) == 0:
        print("[WARN] video too short for windowing.")
        return

    # Load model
    model = SkeletonTransformer(window=args.window).to(args.device)
    sd = torch.load(args.model_ckpt, map_location=args.device)
    model.load_state_dict(sd)
    model.eval()

    # Inference
    X = torch.from_numpy(WINS).to(args.device)  # [N,W,17,2]
    with torch.no_grad():
        logitsA, logitsQ = model(X)
        logitsA = logitsA.cpu().numpy()
        logitsQ = logitsQ.cpu().numpy()

    pA = softmax_np(logitsA, axis=1)[:, 1]   # P(action=1)
    pQ = softmax_np(logitsQ, axis=1)         # [N,3]

    # Decode segments
    min_len_frames = int(max(1.0, args.min_len_sec) * fps)
    segs = decode_segments_from_windows(
        starts=starts,
        p_action=pA,
        window=args.window,
        stride=args.stride,
        fps=fps,
        thr=args.action_thr,
        smooth_k=args.smooth_k,
        min_len_frames=min_len_frames
    )

    # Aggregate quality for segments
    segs2 = [aggregate_quality_for_segment(s, starts, pQ, args.window, args.stride) for s in segs]

    # Build overall score (simple aggregation)
    if segs2:
        overall = float(np.mean([s["quality_score"] for s in segs2]))
    else:
        overall = 0.0

    out = {
        "video_id": video_id,
        "fps": fps,
        "window": args.window,
        "stride": args.stride,
        "action_thr": args.action_thr,
        "smooth_k": args.smooth_k,
        "n_windows": int(len(starts)),
        "segments": segs2,
        "overall_score": overall
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video_id}_pred.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[OK] saved: {out_path}")
    print(f"Detected segments: {len(segs2)} | overall_score={overall:.2f}")
    for i, s in enumerate(segs2, start=1):
        print(
            f"  #{i} {s['start_sec']:.2f}-{s['end_sec']:.2f}s "
            f"pA={s['mean_p_action']:.2f} quality={s['quality_pred']} score={s['quality_score']:.1f}"
        )


if __name__ == "__main__":
    main()
