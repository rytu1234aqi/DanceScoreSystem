#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
import torch.nn as nn
from ultralytics import YOLO
from src.preprocess_pose import preprocess_one

# -----------------------------------------------------------
# Configuration
# -----------------------------------------------------------
YOLO_MODEL = "yolov8n-pose.pt"
TRANSFORMER_MODEL = "data/models/skeleton_transformer_v2.pt" 
WINDOW_SIZE = 64
CONF_THR = 0.5   # Action detection threshold
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FONT = cv2.FONT_HERSHEY_SIMPLEX

# --------------------------
# Model Definition (V2)
# --------------------------
# Must match the architecture in skeleton_transformer_v2.pt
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
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
    (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
    (5, 6), (11, 12), (5, 11), (6, 12)  # Torso
]

QUALITY_CLASSES = ["BAD", "MID", "GOOD"]
QUALITY_COLORS = [(0, 0, 255), (0, 255, 255), (0, 255, 0)] # Red, Yellow, Green

def draw_pose(img, kpts, color=(0, 255, 0), thickness=2):
    """Draws 17 keypoints and skeleton on the image."""
    h, w, _ = img.shape
    for i, (x, y, conf) in enumerate(kpts):
        if conf > 0.3:
            cv2.circle(img, (int(x), int(y)), 4, color, -1)
    
    for i, j in SKELETON:
        if kpts[i][2] > 0.3 and kpts[j][2] > 0.3:
            pt1 = (int(kpts[i][0]), int(kpts[i][1]))
            pt2 = (int(kpts[j][0]), int(kpts[j][1]))
            cv2.line(img, pt1, pt2, color, thickness)

def main():
    print(f"Loading YOLO: {YOLO_MODEL}...")
    yolo = YOLO(YOLO_MODEL)
    
    print(f"Loading V2 Transformer: {TRANSFORMER_MODEL}...")
    model = SkeletonTransformer(window=WINDOW_SIZE).to(DEVICE)
    try:
        state = torch.load(TRANSFORMER_MODEL, map_location=DEVICE)
        model.load_state_dict(state)
        print("V2 Transformer loaded successfully.")
    except Exception as e:
        print(f"[WARN] Could not load V2 model: {e}")
        return

    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    pose_buffer = []
    
    print("Starting Real-time Demo (V2). Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 1. Run YOLO
        results = yolo(frame, verbose=False, stream=True)
        
        current_kpts = np.zeros((17, 3), dtype=np.float32)
        has_person = False
        
        for r in results:
            if len(r.keypoints.data) > 0:
                kpts = r.keypoints.data[0].cpu().numpy()
                current_kpts = kpts
                has_person = True
                draw_pose(frame, current_kpts)
                break
        
        # 2. Update Buffer
        pose_buffer.append(current_kpts)
        if len(pose_buffer) > WINDOW_SIZE:
            pose_buffer.pop(0)
            
        # 3. Inference
        action_detected = False
        quality_idx = 1 # Default MID
        quality_probs = [0.0, 0.0, 0.0]
        action_prob = 0.0
        
        if len(pose_buffer) == WINDOW_SIZE and has_person:
            raw_seq = np.array(pose_buffer, dtype=np.float32)
            norm_seq, _, _ = preprocess_one(raw_seq, smooth_k=3)
            inp = torch.from_numpy(norm_seq).unsqueeze(0).to(DEVICE)
            
            with torch.no_grad():
                logits_action, logits_quality = model(inp)
                
                # Action Prob
                probs_a = torch.softmax(logits_action, dim=1)
                action_prob = probs_a[0, 1].item()
                
                # Quality Prob
                probs_q = torch.softmax(logits_quality, dim=1)
                quality_probs = probs_q[0].cpu().numpy()
                quality_idx = np.argmax(quality_probs)
                
            if action_prob > CONF_THR:
                action_detected = True

        # 4. Visualization
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 120), (0, 0, 0), -1)
        
        # Action Status
        color = (0, 255, 0) if action_detected else (0, 0, 255)
        text = "ACTION: DETECTED" if action_detected else "ACTION: IDLE"
        cv2.putText(frame, f"{text} ({action_prob:.2f})", (10, 30), FONT, 0.8, color, 2)
        
        if action_detected:
            q_text = QUALITY_CLASSES[quality_idx]
            q_color = QUALITY_COLORS[quality_idx]
            q_prob = quality_probs[quality_idx]
            
            # Big Result
            cv2.putText(frame, f"RATING: {q_text}", (10, 80), FONT, 1.2, q_color, 3)
            
            # Probabilities Bars
            bar_w = 150
            start_x = w - bar_w - 20
            for i, (cls, prob) in enumerate(zip(QUALITY_CLASSES, quality_probs)):
                y = 30 + i * 30
                # Label
                cv2.putText(frame, f"{cls}", (start_x - 60, y + 5), FONT, 0.6, (200, 200, 200), 1)
                # Bar background
                cv2.rectangle(frame, (start_x, y - 10), (start_x + bar_w, y + 10), (50, 50, 50), -1)
                # Bar fill
                fill_w = int(bar_w * prob)
                cv2.rectangle(frame, (start_x, y - 10), (start_x + fill_w, y + 10), QUALITY_COLORS[i], -1)
                # Value
                cv2.putText(frame, f"{prob:.2f}", (start_x + bar_w + 5, y + 5), FONT, 0.5, (255, 255, 255), 1)

        else:
            cv2.putText(frame, "Waiting for action...", (10, 80), FONT, 0.8, (150, 150, 150), 2)
            
        cv2.imshow("Real-time Action Scoring (V2 Model)", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()
