#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
import json
import math
from pathlib import Path
from typing import List, Dict, Tuple, Optional

import numpy as np
import torch
import torch.nn as nn

# 导入你的模型定义（或者如果你不想依赖文件，可以直接把类复制过来）
# 这里假设 src 目录在 python path 中，或者我们在同一目录下运行
try:
    from src.train_transformer_multiscore import SkeletonTransformerMultiScore
except ImportError:
    # Fallback if running from root without package structure
    import sys
    sys.path.append(str(Path(__file__).parent))
    from train_transformer_multiscore import SkeletonTransformerMultiScore

from src.preprocess_pose import preprocess_one

# 假设用户已经有 extract_pose.py 里的逻辑，或者我们可以直接调用 YOLO
# 为了方便集成，我们这里尽量复用现有的 extract_pose 逻辑，但为了 Gradio 实时性/易用性，
# 我们可能需要一个端到端的推理函数。

def softmax_np(x):
    e_x = np.exp(x - np.max(x, axis=-1, keepdims=True))
    return e_x / e_x.sum(axis=-1, keepdims=True)

class MultiScoreInferencer:
    def __init__(self, 
                 model_path: str, 
                 device: str = "cpu",
                 window: int = 160,
                 downsample: int = 2,
                 num_scores: int = 10,
                 yolo_model: str = "yolov8n-pose.pt"):
        self.device = device
        self.window = window
        self.downsample = downsample
        self.num_scores = num_scores
        
        # Load Transformer
        self.model = SkeletonTransformerMultiScore(window=window, num_scores=num_scores)
        if not Path(model_path).exists():
            print(f"[WARN] Model path {model_path} not found. Initializing random weights for demo.")
        else:
            state = torch.load(model_path, map_location=device)
            self.model.load_state_dict(state)
        
        self.model.to(device)
        self.model.eval()
        
        # Load YOLO
        try:
            from ultralytics import YOLO
            self.yolo = YOLO(yolo_model)
        except ImportError:
            raise ImportError("Please install ultralytics: pip install ultralytics")

    def infer_video(self, video_path: str, conf_thr=0.2) -> Dict:
        """
        端到端推理：视频 -> 姿态 -> 窗口 -> 评分
        """
        # 1. Extract Pose (YOLO)
        results = self.yolo(video_path, stream=True, verbose=False)
        
        pose_raw_list = []
        for r in results:
            # r.keypoints.data: [N_people, 17, 3] (x, y, conf)
            # 我们假设只有一个人，取 conf 最高的那个
            kpts = r.keypoints.data.cpu().numpy() # [N, 17, 3]
            if len(kpts) == 0:
                pose_raw_list.append(np.zeros((17, 3), dtype=np.float32))
            else:
                # 简单策略：取第一个人，或者 conf 总和最大的
                # 这里取第一个
                pose_raw_list.append(kpts[0])
        
        pose_raw = np.array(pose_raw_list, dtype=np.float32) # [T, 17, 3]
        T = pose_raw.shape[0]
        
        if T < self.window * self.downsample:
            return {"error": f"Video too short ({T} frames), need at least {self.window * self.downsample}"}

        # 2. Preprocess
        pose_norm, mask, meta = preprocess_one(
            pose_raw, 
            conf_thr=conf_thr, 
            min_scale=30.0, 
            smooth_k=3,
            do_interp=True
        ) # [T, 17, 2]

        # 3. Build Windows
        # We need raw_window frames to produce one window of size self.window after downsampling
        raw_window = self.window * self.downsample
        stride = 16 # inference stride
        
        starts = list(range(0, T - raw_window + 1, stride))
        if not starts:
             return {"error": "No windows extracted"}

        windows = []
        for s in starts:
            # Slice with step=downsample
            # pose_norm[s : s+raw_window : downsample] -> [window, 17, 2]
            win = pose_norm[s : s + raw_window : self.downsample]
            if win.shape[0] != self.window:
                # Should not happen if math is right, but safety check
                continue
            windows.append(win)
        
        if not windows:
            return {"error": "No valid windows extracted"}
            
        X = np.stack(windows).astype(np.float32) # [N_win, W, 17, 2]
        X_tensor = torch.from_numpy(X).to(self.device)

        # 4. Model Forward
        with torch.no_grad():
            logitsA, predsS = self.model(X_tensor)
            
        pA = torch.softmax(logitsA, dim=1)[:, 1].cpu().numpy() # [N_win]
        scores = predsS.cpu().numpy() # [N_win, 10]

        # 5. Aggregate / Decode
        # 简单解码：找到 pA > 0.5 的连续段
        # 这里为了展示，我们找 pA 最高的那个窗口，或者 pA > 0.5 的所有窗口的平均分
        
        valid_indices = np.where(pA > 0.5)[0]
        
        if len(valid_indices) == 0:
            # 没有检测到动作，返回 pA 最高的那个时刻
            best_idx = np.argmax(pA)
            final_scores = scores[best_idx]
            detected = False
            message = "未检测到完整动作，展示最高置信度帧的评分"
        else:
            # 对所有 valid 窗口的分数取平均
            final_scores = np.mean(scores[valid_indices], axis=0)
            detected = True
            message = f"检测到动作 ({len(valid_indices)} 个窗口聚合)"

        # 限制分数在 1-10 范围
        final_scores = np.clip(final_scores, 1.0, 10.0)

        return {
            "detected": detected,
            "message": message,
            "scores": final_scores.tolist(), # list of 10 floats
            "action_prob": float(np.mean(pA[valid_indices])) if len(valid_indices) > 0 else float(np.max(pA)),
            "fps": 30.0, # 假设
            "frame_count": T
        }

if __name__ == "__main__":
    # Test
    inf = MultiScoreInferencer(model_path="data/models/skeleton_transformer_multiscore_best.pt")
    # print(inf.infer_video("test.mp4"))
