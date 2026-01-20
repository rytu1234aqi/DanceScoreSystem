#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
from pathlib import Path
from typing import List, Dict, Tuple

import numpy as np
from tqdm import tqdm

"""
构建支持多维评分（Multi-Score）的滑动窗口数据集。
用法示例：
python src/build_windows_multiscore.py --labels data/labels/labels_multiscore.json --out data/windows/dataset_multiscore.npz --num_scores 10
"""

def load_segments_multiscore(labels_data: Dict, video_id: str, target_action: str, num_scores: int, fps: float) -> List[dict]:
    """
    从标签字典中加载指定 video_id 的片段。
    期望每个 segment 包含 "scores": [s1, s2, ..., s10]
    支持 start_sec/end_sec 自动转换为 frame
    """
    if video_id not in labels_data:
        return []

    segs = []
    for s in labels_data[video_id]:
        # 过滤动作类型
        if s.get("action") != target_action:
            continue
        
        # 自动转换秒数到帧数
        if "start_frame" not in s:
            if "start_sec" in s:
                s["start_frame"] = int(round(s["start_sec"] * fps))
            else:
                print(f"[WARN] Segment missing start_sec/start_frame in {video_id}: {s}")
                continue
                
        if "end_frame" not in s:
            if "end_sec" in s:
                s["end_frame"] = int(round(s["end_sec"] * fps))
            else:
                print(f"[WARN] Segment missing end_sec/end_frame in {video_id}: {s}")
                continue
            
        # 尝试获取 scores
        scores = s.get("scores", [])
        if scores is None:
            scores = []
            
        # 检查分数维度
        valid_scores = False
        if len(scores) == num_scores:
            valid_scores = True
        elif len(scores) > 0:
            print(f"[WARN] {video_id} segment has {len(scores)} scores, expected {num_scores}. Ignoring scores.")
            
        s["_parsed_scores"] = np.array(scores, dtype=np.float32) if valid_scores else np.zeros(num_scores, dtype=np.float32)
        s["_has_scores"] = 1.0 if valid_scores else 0.0
        
        segs.append(s)
    return segs

def get_window_label(
    start_frame: int, 
    window: int, 
    segments: List[dict], 
    overlap_thr: float
) -> Tuple[int, np.ndarray, float]:
    """
    判断当前窗口 [start_frame, start_frame+window) 的标签。
    返回:
      action_label: 0 or 1
      score_label: [num_scores] float array
      score_mask: 1.0 if scores valid, else 0.0
    """
    end_frame = start_frame + window
    
    best_iou = 0.0
    best_seg = None
    
    # 简单的 IoU / 包含判断
    # 这里沿用原逻辑：计算窗口与 GT 的重叠比例
    # 如果重叠部分占窗口的比例 > overlap_thr，则认为是正样本
    
    # 找到重叠最大的 segment
    for seg in segments:
        s_start = seg["start_frame"]
        s_end = seg["end_frame"]
        
        # Intersection
        inter_start = max(start_frame, s_start)
        inter_end = min(end_frame, s_end)
        inter_len = max(0, inter_end - inter_start)
        
        if inter_len > 0:
            # Ratio relative to window size OR segment size
            # If action is short (e.g. 3s) and window is long (10s), we want to detect it if it's fully inside.
            # If action is long (20s) and window is short (10s), we want to detect it if window is fully inside.
            seg_len = s_end - s_start
            denominator = min(window, seg_len)
            
            if denominator > 0:
                ratio = inter_len / denominator
            else:
                ratio = 0.0
                
            if ratio > best_iou:
                best_iou = ratio
                best_seg = seg
                
    # 判定
    num_scores = len(segments[0]["_parsed_scores"]) if segments else 10 # fallback
    
    if best_iou >= overlap_thr and best_seg is not None:
        return 1, best_seg["_parsed_scores"], best_seg["_has_scores"]
    else:
        return 0, np.zeros(num_scores, dtype=np.float32), 0.0

def main():
    p = argparse.ArgumentParser(description="Build sliding-window dataset for Multi-Score regression.")
    p.add_argument("--pose_dir", type=str, default="data/pose_norm")
    p.add_argument("--labels", type=str, required=True, help="Path to json labels with 'scores' field")
    p.add_argument("--out", type=str, default="data/windows/dataset_multiscore.npz")
    p.add_argument("--action", type=str, default="box_step")
    p.add_argument("--window", type=int, default=160)
    p.add_argument("--stride", type=int, default=16)
    p.add_argument("--downsample", type=int, default=2, help="Downsample rate (e.g. 2 means skip 1 frame)")
    p.add_argument("--overlap_thr", type=float, default=0.5)
    p.add_argument("--num_scores", type=int, default=10, help="Number of score dimensions (e.g. 10)")
    args = p.parse_args()

    pose_dir = Path(args.pose_dir)
    pose_files = sorted(pose_dir.glob("*_pose_norm.npy"))
    if not pose_files:
        raise FileNotFoundError(f"No *_pose_norm.npy found in {pose_dir}")

    if not Path(args.labels).exists():
        raise FileNotFoundError(f"Labels file not found: {args.labels}")

    with open(args.labels, "r", encoding="utf-8") as f:
        labels_data = json.load(f)

    # Containers
    all_X = []
    all_yA = []       # Action label (0/1)
    all_yS = []       # Score labels [N, num_scores]
    all_sm = []       # Score mask [N]
    
    # Diagnostic
    total_windows = 0
    pos_windows = 0
    scored_windows = 0

    print(f"Scanning {len(pose_files)} videos...")
    
    for pf in tqdm(pose_files):
        video_id = pf.name.replace("_pose_norm.npy", "")
        mask_path = pose_dir / f"{video_id}_mask.npy"
        
        if not mask_path.exists():
            print(f"[Skip] Missing mask for {video_id}")
            continue

        pose_norm = np.load(pf)     # [T, 17, 2]
        mask = np.load(mask_path)   # [T, 17]
        T = pose_norm.shape[0]

        # 尝试从 meta 读取 fps
        meta_path = pose_dir / f"{video_id}_preprocess_meta.json"
        fps = 30.0 # default
        if meta_path.exists():
            try:
                with open(meta_path, "r", encoding="utf-8") as f:
                    meta = json.load(f)
                    fps = float(meta.get("fps", 30.0))
            except Exception as e:
                print(f"[WARN] Failed to read meta for {video_id}: {e}")
        
        # Get segments for this video
        segs = load_segments_multiscore(labels_data, video_id, args.action, args.num_scores, fps)
        
        # Sliding window
        raw_window = args.window * args.downsample
        
        for t in range(0, T - raw_window + 1, args.stride):
            # 1. Input
            # Downsample: take every k-th frame
            win_X = pose_norm[t : t + raw_window : args.downsample] # [W, 17, 2]
            
            # Check mask quality (optional: skip windows with too many missing joints?)
            # win_M = mask[t : t + args.window]
            # 这里简单起见暂时不丢弃，因为pose_norm已经做过插值
            
            # 2. Label
            # Use raw_window for label coverage calculation (actual time span)
            y_act, y_score, y_mask = get_window_label(t, raw_window, segs, args.overlap_thr)
            
            all_X.append(win_X)
            all_yA.append(y_act)
            all_yS.append(y_score)
            all_sm.append(y_mask)
            
            total_windows += 1
            if y_act == 1:
                pos_windows += 1
            if y_mask > 0.5:
                scored_windows += 1

    if total_windows == 0:
        print("No windows generated. Check your paths and labels.")
        return

    # Stack
    print("Stacking arrays...")
    X_np = np.stack(all_X, axis=0).astype(np.float32)       # [N, W, 17, 2]
    yA_np = np.array(all_yA, dtype=np.int64)                # [N]
    yS_np = np.stack(all_yS, axis=0).astype(np.float32)     # [N, num_scores]
    sm_np = np.array(all_sm, dtype=np.float32)              # [N]

    print(f"Generated {total_windows} windows.")
    print(f"  Positive Action: {pos_windows} ({pos_windows/total_windows:.1%})")
    print(f"  Scored Windows:  {scored_windows} ({scored_windows/total_windows:.1%})")
    print(f"  Shape X: {X_np.shape}")
    print(f"  Shape yS: {yS_np.shape}")

    out_dir = Path(args.out).parent
    out_dir.mkdir(parents=True, exist_ok=True)
    
    np.savez_compressed(
        args.out,
        X=X_np,
        y_action=yA_np,
        y_scores=yS_np,
        score_mask=sm_np,
        num_scores=args.num_scores
    )
    print(f"[OK] Saved to {args.out}")

if __name__ == "__main__":
    main()