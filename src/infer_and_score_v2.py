#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import argparse
import json
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
import torch
import torch.nn as nn

QUALITY_ID2NAME = {0: "bad", 1: "mid", 2: "good"}
QUALITY_NAME2ID = {v: k for k, v in QUALITY_ID2NAME.items()}

def softmax_np(logits: np.ndarray, axis=-1):
    x = logits - logits.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-9)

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
        B, W, J, C = x.shape
        x = x.reshape(B, W, J * C)
        z = self.proj(x) + self.pos[:, :W, :]
        z = self.enc(z)
        feat = z.mean(dim=1)
        return self.action_head(feat), self.quality_head(feat)

def sliding_windows(X: np.ndarray, window: int, stride: int):
    T = X.shape[0]
    if T < window:
        return np.zeros((0, window, 17, 2), np.float32), np.zeros((0,), np.int64)
    wins, starts = [], []
    for s in range(0, T - window + 1, stride):
        wins.append(X[s:s+window])
        starts.append(s)
    return np.stack(wins, axis=0).astype(np.float32), np.array(starts, dtype=np.int64)

def moving_average_1d(x: np.ndarray, k: int) -> np.ndarray:
    if k <= 1:
        return x.astype(np.float32)
    k = int(k)
    pad = k // 2
    xp = np.pad(x, (pad, pad), mode="edge")
    kernel = np.ones(k, dtype=np.float32) / float(k)
    y = np.convolve(xp, kernel, mode="valid")
    return y.astype(np.float32)

def pose_motion_energy(pose_norm: np.ndarray) -> np.ndarray:
    """
    pose_norm: [T,17,2]
    return motion: [T]  (motion[0]=0)
    使用帧间 L2 位移的平均作为运动能量，越大表示动作越明显。
    """
    T = pose_norm.shape[0]
    if T <= 1:
        return np.zeros((T,), dtype=np.float32)

    diff = pose_norm[1:] - pose_norm[:-1]               # [T-1,17,2]
    motion = np.sqrt((diff ** 2).sum(axis=-1)).mean(axis=1)  # [T-1]
    motion = np.concatenate([np.array([0.0], dtype=np.float32), motion.astype(np.float32)], axis=0)
    return motion.astype(np.float32)

def motion_gate_from_energy(motion: np.ndarray, smooth_k: int = 11, q: float = 0.85) -> Tuple[np.ndarray, float]:
    """
    motion -> gate in [0,1]
    - 先平滑
    - 用分位数确定阈值（q越大越严格）
    - gate = clip(motion / thr, 0, 1)
    返回 gate 和 motion_thr
    """
    m = moving_average_1d(motion, smooth_k)
    thr = float(np.quantile(m, q)) if len(m) > 0 else 0.0
    thr = max(thr, 1e-6)
    gate = np.clip(m / thr, 0.0, 1.0).astype(np.float32)
    return gate, thr

def longest_run(x: np.ndarray, cond: np.ndarray) -> int:
    best = cur = 0
    for v in cond.tolist():
        if v:
            cur += 1
            best = max(best, cur)
        else:
            cur = 0
    return best


def windows_to_frame_heatmap(
    starts: np.ndarray,
    p_action: np.ndarray,
    T: int,
    window: int
) -> np.ndarray:
    """
    将窗口级 p_action 投票到帧级 heatmap：
    heat[t] = 覆盖该帧的窗口 p_action 的平均值
    """
    heat = np.zeros((T,), dtype=np.float32)
    cnt = np.zeros((T,), dtype=np.float32)

    for s, p in zip(starts.tolist(), p_action.tolist()):
        e = min(T, s + window)
        heat[s:e] += float(p)
        cnt[s:e] += 1.0

    heat = heat / np.maximum(cnt, 1.0)
    return heat

def hysteresis_segments(
    heat: np.ndarray,
    fps: float,
    enter_thr: float,
    exit_thr: float,
    min_len_sec: float,
    min_gap_sec: float,
    pad_sec: float = 0.10,
) -> List[Dict]:
    """
    帧级滞回阈值分段：
    - heat>=enter_thr 进入段
    - heat<=exit_thr 退出段
    - gap>=min_gap_sec 分段
    - 段长<min_len_sec 丢弃
    - pad_sec 对段边界做轻微扩展
    """
    assert enter_thr >= exit_thr, "enter_thr should be >= exit_thr"

    T = len(heat)
    min_len = int(min_len_sec * fps)
    min_gap = int(min_gap_sec * fps)
    pad = int(pad_sec * fps)

    segs = []
    in_seg = False
    start = 0
    last_high = -10**9  # last frame index where heat was "high enough to consider continuous"

    for t in range(T):
        h = float(heat[t])

        if not in_seg:
            if h >= enter_thr:
                in_seg = True
                start = t
                last_high = t
        else:
            # 认为 heat 高于 exit_thr 是“仍可能属于段内”
            if h >= exit_thr:
                last_high = t

            # 如果距离 last_high 的空窗超过 min_gap，则认为段结束
            if t - last_high >= min_gap:
                end = last_high + 1
                # pad
                s2 = max(0, start - pad)
                e2 = min(T, end + pad)
                if e2 - s2 >= min_len:
                    segs.append((s2, e2))
                in_seg = False

    # 尾段
    if in_seg:
        end = last_high + 1
        s2 = max(0, start - pad)
        e2 = min(T, end + pad)
        if e2 - s2 >= min_len:
            segs.append((s2, e2))

    # 合并可能重叠的段（pad 后可能相邻粘连）
    merged = []
    for s, e in segs:
        if not merged:
            merged.append([s, e])
        else:
            if s <= merged[-1][1]:
                merged[-1][1] = max(merged[-1][1], e)
            else:
                merged.append([s, e])

    out = []
    for s, e in merged:
        out.append({
            "start_frame": int(s),
            "end_frame": int(e),
            "start_sec": float(s / fps),
            "end_sec": float(e / fps),
        })
    return out

def segment_window_indices(starts: np.ndarray, seg: Dict, window: int) -> np.ndarray:
    """
    选取与该段有显著重叠的窗口索引：
    overlap_ratio >= 0.3
    """
    ss = seg["start_frame"]
    se = seg["end_frame"]
    we = starts + window
    ws = starts

    inter = np.maximum(0, np.minimum(we, se) - np.maximum(ws, ss))
    ratio = inter / np.maximum(1.0, float(window))
    idx = np.where(ratio >= 0.30)[0]
    return idx

def aggregate_quality_topk(
    idx: np.ndarray,
    p_action: np.ndarray,
    q_probs: np.ndarray,
    topk_ratio: float = 0.5
) -> Dict:
    """
    段内质量聚合：对候选窗口按 p_action 排序，取 top-k 做质量概率平均（更抗边界噪声）
    """
    if len(idx) == 0:
        # fallback：返回未知
        return {
            "quality_probs": {"bad": 0.0, "mid": 0.0, "good": 0.0},
            "quality_pred": "mid",
            "quality_score": 75.0,
            "n_used_windows": 0
        }

    idx = idx.astype(np.int64)
    scores = p_action[idx]
    order = np.argsort(-scores)  # desc
    k = max(1, int(math.ceil(len(idx) * topk_ratio)))
    use = idx[order[:k]]

    mean_q = q_probs[use].mean(axis=0)
    pred_id = int(mean_q.argmax())

    # 你可替换为更专业的映射；这里仍给一个可解释 baseline
    base = np.array([50.0, 75.0, 90.0], dtype=np.float32)
    score = float((mean_q * base).sum())

    return {
        "quality_probs": {QUALITY_ID2NAME[i]: float(mean_q[i]) for i in range(3)},
        "quality_pred": QUALITY_ID2NAME[pred_id],
        "quality_score": score,
        "n_used_windows": int(len(use))
    }

def main():
    p = argparse.ArgumentParser(description="Infer box_step segments and quality score with frame-level hysteresis decoding.")
    p.add_argument("--video", type=str, required=True)
    p.add_argument("--model_ckpt", type=str, default="data/models/skeleton_transformer_best.pt")
    p.add_argument("--device", type=str, default="cpu")

    p.add_argument("--window", type=int, default=64)
    p.add_argument("--stride", type=int, default=16)

    # new decoding params
    p.add_argument("--enter_thr", type=float, default=0.80)
    p.add_argument("--exit_thr", type=float, default=0.65)
    p.add_argument("--smooth_frames", type=int, default=11)
    p.add_argument("--min_len_sec", type=float, default=0.90)
    p.add_argument("--min_gap_sec", type=float, default=0.35)
    p.add_argument("--pad_sec", type=float, default=0.10)

    # quality aggregation
    p.add_argument("--topk_ratio", type=float, default=0.5)

    p.add_argument("--out_dir", type=str, default="data/infer")
    args = p.parse_args()

    video_path = Path(args.video)
    if not video_path.exists():
        raise FileNotFoundError(video_path)
    video_id = video_path.stem

    pose_norm_path = Path("data/pose_norm") / f"{video_id}_pose_norm.npy"
    meta_path = Path("data/meta") / f"{video_id}.json"
    if not pose_norm_path.exists() or not meta_path.exists():
        raise FileNotFoundError(
            f"Missing {pose_norm_path} or {meta_path}. Please run extract_pose.py + preprocess_pose.py first."
        )

    pose_norm = np.load(pose_norm_path).astype(np.float32)  # [T,17,2]
    T = pose_norm.shape[0]

    with open(meta_path, "r", encoding="utf-8") as f:
        meta = json.load(f)
    fps = float(meta["fps"])

    # windows
    WINS, starts = sliding_windows(pose_norm, args.window, args.stride)
    if len(starts) == 0:
        print("[WARN] video too short for windowing.")
        return

    # model
    model = SkeletonTransformer(window=args.window).to(args.device)
    sd = torch.load(args.model_ckpt, map_location=args.device)
    model.load_state_dict(sd)
    model.eval()

    X = torch.from_numpy(WINS).to(args.device)
    with torch.no_grad():
        logitsA, logitsQ = model(X)
        logitsA = logitsA.cpu().numpy()
        logitsQ = logitsQ.cpu().numpy()

    pA = softmax_np(logitsA, axis=1)[:, 1]   # [N]
    pQ = softmax_np(logitsQ, axis=1)         # [N,3]

    # frame heatmap + smoothing
    heat = windows_to_frame_heatmap(starts, pA, T=T, window=args.window)
    heat_s = moving_average_1d(heat, args.smooth_frames)

    motion = pose_motion_energy(pose_norm)
    gate, motion_thr = motion_gate_from_energy(motion, smooth_k=args.smooth_frames, q=0.6)

    combined = heat_s * gate

    low = combined < 0.35  # 先用 exit_thr 附近的值
    print("[DEBUG] longest low run (combined<0.35):", longest_run(combined, low), "frames",
          "=", longest_run(combined, low) / fps, "sec")

    print(f"[DEBUG] heat_s: min={heat_s.min():.3f}, max={heat_s.max():.3f}")
    print(f"[DEBUG] motion_thr(q=0.6)={motion_thr:.6f} | gate: min={gate.min():.3f}, max={gate.max():.3f}")
    print(f"[DEBUG] combined: min={combined.min():.3f}, max={combined.max():.3f}")
    import sys;
    sys.stdout.flush()

    segs = hysteresis_segments(
        heat=combined,
        fps=fps,
        enter_thr=args.enter_thr,
        exit_thr=args.exit_thr,
        min_len_sec=args.min_len_sec,
        min_gap_sec=args.min_gap_sec,
        pad_sec=args.pad_sec,
    )

    # quality aggregation per segment
    out_segs = []
    for seg in segs:
        idx = segment_window_indices(starts, seg, window=args.window)
        q = aggregate_quality_topk(idx, pA, pQ, topk_ratio=args.topk_ratio)
        seg2 = dict(seg)
        seg2["n_windows_overlap"] = int(len(idx))
        seg2.update(q)
        # 也把段内 action 可信度给出来（用 overlap windows 的平均 pA）
        if len(idx) > 0:
            seg2["mean_p_action"] = float(pA[idx].mean())
        else:
            seg2["mean_p_action"] = 0.0
        out_segs.append(seg2)

    overall = float(np.mean([s["quality_score"] for s in out_segs])) if out_segs else 0.0

    out = {
        "video_id": video_id,
        "fps": fps,
        "window": args.window,
        "stride": args.stride,
        "enter_thr": args.enter_thr,
        "exit_thr": args.exit_thr,
        "smooth_frames": args.smooth_frames,
        "min_len_sec": args.min_len_sec,
        "min_gap_sec": args.min_gap_sec,
        "pad_sec": args.pad_sec,
        "topk_ratio": args.topk_ratio,
        "n_windows": int(len(starts)),
        "n_frames": int(T),
        "segments": out_segs,
        "overall_score": overall,
    }

    out_dir = Path(args.out_dir)
    out_dir.mkdir(parents=True, exist_ok=True)
    out_path = out_dir / f"{video_id}_pred_v2.json"
    with open(out_path, "w", encoding="utf-8") as f:
        json.dump(out, f, ensure_ascii=False, indent=2)

    print(f"[OK] saved: {out_path}")
    print(f"Detected segments: {len(out_segs)} | overall_score={overall:.2f}")
    for i, s in enumerate(out_segs, start=1):
        print(
            f"  #{i} {s['start_sec']:.2f}-{s['end_sec']:.2f}s "
            f"pA={s['mean_p_action']:.2f} quality={s['quality_pred']} score={s['quality_score']:.1f} "
            f"(overlap_windows={s['n_windows_overlap']}, used={s['n_used_windows']})"
        )

if __name__ == "__main__":
    main()
