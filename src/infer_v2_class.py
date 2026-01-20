#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import math
import json
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn
from ultralytics import YOLO

from src.preprocess_pose import preprocess_one

# --------------------------
# Model Definition
# --------------------------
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

# --------------------------
# Utils
# --------------------------
QUALITY_ID2NAME = {0: "bad", 1: "mid", 2: "good"}

def softmax_np(logits: np.ndarray, axis=-1):
    x = logits - logits.max(axis=axis, keepdims=True)
    e = np.exp(x)
    return e / (e.sum(axis=axis, keepdims=True) + 1e-9)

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
    T = pose_norm.shape[0]
    if T <= 1:
        return np.zeros((T,), dtype=np.float32)
    diff = pose_norm[1:] - pose_norm[:-1]
    motion = np.sqrt((diff ** 2).sum(axis=-1)).mean(axis=1)
    motion = np.concatenate([np.array([0.0], dtype=np.float32), motion.astype(np.float32)], axis=0)
    return motion.astype(np.float32)

def motion_gate_from_energy(motion: np.ndarray, smooth_k: int = 11, q: float = 0.85) -> Tuple[np.ndarray, float]:
    m = moving_average_1d(motion, smooth_k)
    thr = float(np.quantile(m, q)) if len(m) > 0 else 0.0
    thr = max(thr, 1e-6)
    gate = np.clip(m / thr, 0.0, 1.0).astype(np.float32)
    return gate, thr

def windows_to_frame_heatmap(starts: np.ndarray, p_action: np.ndarray, T: int, window: int) -> np.ndarray:
    heat = np.zeros((T,), dtype=np.float32)
    cnt = np.zeros((T,), dtype=np.float32)
    for s, p in zip(starts.tolist(), p_action.tolist()):
        e = min(T, s + window)
        heat[s:e] += float(p)
        cnt[s:e] += 1.0
    heat = heat / np.maximum(cnt, 1.0)
    return heat

def hysteresis_segments(heat: np.ndarray, fps: float, enter_thr: float, exit_thr: float, min_len_sec: float, min_gap_sec: float, pad_sec: float) -> List[Dict]:
    T = len(heat)
    min_len = int(min_len_sec * fps)
    min_gap = int(min_gap_sec * fps)
    pad = int(pad_sec * fps)

    segs = []
    in_seg = False
    start = 0
    last_high = -10**9

    for t in range(T):
        h = float(heat[t])
        if not in_seg:
            if h >= enter_thr:
                in_seg = True
                start = t
                last_high = t
        else:
            if h >= exit_thr:
                last_high = t
            if t - last_high >= min_gap:
                end = last_high + 1
                s2 = max(0, start - pad)
                e2 = min(T, end + pad)
                if e2 - s2 >= min_len:
                    segs.append((s2, e2))
                in_seg = False
    if in_seg:
        end = last_high + 1
        s2 = max(0, start - pad)
        e2 = min(T, end + pad)
        if e2 - s2 >= min_len:
            segs.append((s2, e2))

    # Merge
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
    ss = seg["start_frame"]
    se = seg["end_frame"]
    we = starts + window
    ws = starts
    inter = np.maximum(0, np.minimum(we, se) - np.maximum(ws, ss))
    ratio = inter / np.maximum(1.0, float(window))
    idx = np.where(ratio >= 0.30)[0]
    return idx

def aggregate_quality_topk(idx: np.ndarray, p_action: np.ndarray, q_probs: np.ndarray, topk_ratio: float = 0.5) -> Dict:
    if len(idx) == 0:
        return {
            "quality_probs": {"bad": 0.0, "mid": 0.0, "good": 0.0},
            "quality_pred": "mid",
            "quality_score": 75.0,
            "n_used_windows": 0
        }
    idx = idx.astype(np.int64)
    scores = p_action[idx]
    order = np.argsort(-scores)
    k = max(1, int(math.ceil(len(idx) * topk_ratio)))
    use = idx[order[:k]]

    mean_q = q_probs[use].mean(axis=0)
    pred_id = int(mean_q.argmax())
    base = np.array([50.0, 75.0, 90.0], dtype=np.float32)
    score = float((mean_q * base).sum())

    return {
        "quality_probs": {QUALITY_ID2NAME[i]: float(mean_q[i]) for i in range(3)},
        "quality_pred": QUALITY_ID2NAME[pred_id],
        "quality_score": score,
        "n_used_windows": int(len(use))
    }


# --------------------------
# Inference Class
# --------------------------
class InferV2:
    def __init__(self, model_path, yolo_model="yolov8n-pose.pt", device="cpu"):
        self.device = device
        self.window = 64
        self.stride = 16
        
        # Load Transformer
        self.model = SkeletonTransformer(window=self.window).to(device)
        if Path(model_path).exists():
            state = torch.load(model_path, map_location=device)
            self.model.load_state_dict(state)
            print(f"Loaded transformer from {model_path}")
        else:
            print(f"[WARN] Model {model_path} not found")
            
        self.model.eval()
        
        # Load YOLO
        self.yolo = YOLO(yolo_model)
        
    def infer(self, video_path):
        # 1. Pose
        results = self.yolo(video_path, stream=True, verbose=False)
        pose_raw_list = []
        for r in results:
            kpts = r.keypoints.data.cpu().numpy()
            if len(kpts) == 0:
                pose_raw_list.append(np.zeros((17, 3), dtype=np.float32))
            else:
                pose_raw_list.append(kpts[0])
        pose_raw = np.array(pose_raw_list, dtype=np.float32)
        T = pose_raw.shape[0]
        
        if T < self.window:
            return {"error": f"Video too short ({T} frames)"}
            
        # 2. Preprocess
        pose_norm, mask, meta = preprocess_one(
            pose_raw, conf_thr=0.2, min_scale=30.0, smooth_k=3, do_interp=True
        )
        fps = 30.0 # simplified assumption or extract from video metadata if needed
        
        # 3. Windows
        WINS, starts = sliding_windows(pose_norm, self.window, self.stride)
        if len(starts) == 0:
            return {"error": "No windows"}
            
        # 4. Model
        X = torch.from_numpy(WINS).to(self.device)
        with torch.no_grad():
            logitsA, logitsQ = self.model(X)
            logitsA = logitsA.cpu().numpy()
            logitsQ = logitsQ.cpu().numpy()
            
        pA = softmax_np(logitsA, axis=1)[:, 1]
        pQ = softmax_np(logitsQ, axis=1)
        
        # 5. Decode
        heat = windows_to_frame_heatmap(starts, pA, T, self.window)
        heat_s = moving_average_1d(heat, 11)
        motion = pose_motion_energy(pose_norm)
        gate, _ = motion_gate_from_energy(motion, smooth_k=11, q=0.6)
        combined = heat_s * gate
        
        segs = hysteresis_segments(combined, fps, 0.8, 0.65, 0.9, 0.35, 0.1)
        
        out_segs = []
        for seg in segs:
            idx = segment_window_indices(starts, seg, self.window)
            q = aggregate_quality_topk(idx, pA, pQ, topk_ratio=0.5)
            seg2 = dict(seg)
            seg2.update(q)
            if len(idx) > 0:
                seg2["mean_p_action"] = float(pA[idx].mean())
            else:
                seg2["mean_p_action"] = 0.0
            out_segs.append(seg2)
            
        overall = float(np.mean([s["quality_score"] for s in out_segs])) if out_segs else 0.0
        
        return {
            "segments": out_segs,
            "overall_score": overall,
            "T": T
        }
