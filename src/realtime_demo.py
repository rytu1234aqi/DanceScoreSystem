#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import cv2
import numpy as np
import sys
import os

# Add project root to sys.path
sys.path.append(os.path.abspath(os.path.join(os.path.dirname(__file__), "..")))

import torch
from ultralytics import YOLO
from src.train_transformer_multiscore import SkeletonTransformerMultiScore
from src.preprocess_pose import preprocess_one

# -----------------------------------------------------------
# Configuration
# -----------------------------------------------------------
YOLO_MODEL = "yolov8n-pose.pt"
TRANSFORMER_MODEL = "data/models/best_multiscore.pt"  # Assumes trained model
WINDOW_SIZE = 160
DOWNSAMPLE = 2
CONF_THR = 0.5   # Action detection threshold
DEVICE = "cuda" if torch.cuda.is_available() else "cpu"
FONT = cv2.FONT_HERSHEY_SIMPLEX

# Skeleton connections for drawing
SKELETON = [
    (5, 7), (7, 9), (6, 8), (8, 10),  # Arms
    (11, 13), (13, 15), (12, 14), (14, 16),  # Legs
    (5, 6), (11, 12), (5, 11), (6, 12)  # Torso
]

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
    
    print(f"Loading Transformer: {TRANSFORMER_MODEL}...")
    model = SkeletonTransformerMultiScore(window=WINDOW_SIZE, num_scores=10).to(DEVICE)
    try:
        state = torch.load(TRANSFORMER_MODEL, map_location=DEVICE)
        # Handle state dict wrapper if present (e.g. "model_state_dict" or just state)
        if "model_state_dict" in state:
            state = state["model_state_dict"]
        model.load_state_dict(state)
        print("Transformer loaded successfully.")
    except Exception as e:
        print(f"[WARN] Could not load transformer model: {e}")
        print("Starting in DEMO MODE (Inference will be random/untrained initialized)")
    model.eval()

    cap = cv2.VideoCapture(0)
    if not cap.isOpened():
        print("Error: Could not open webcam.")
        return

    # Buffer to store raw keypoints [WINDOW_SIZE * DOWNSAMPLE, 17, 3]
    # Initialize with zeros
    pose_buffer = []
    buffer_capacity = WINDOW_SIZE * DOWNSAMPLE
    
    print(f"Starting Real-time Demo. Buffer capacity: {buffer_capacity} (Window {WINDOW_SIZE} x Downsample {DOWNSAMPLE})")
    print("Press 'q' to exit.")

    while True:
        ret, frame = cap.read()
        if not ret:
            break
            
        # 1. Run YOLO
        results = yolo(frame, verbose=False, stream=True)
        
        # Get the person with highest confidence (simplification)
        current_kpts = np.zeros((17, 3), dtype=np.float32)
        has_person = False
        
        for r in results:
            if len(r.keypoints.data) > 0:
                # Take first person
                kpts = r.keypoints.data[0].cpu().numpy() # [17, 3]
                current_kpts = kpts
                has_person = True
                draw_pose(frame, current_kpts)
                break
        
        # 2. Update Buffer
        pose_buffer.append(current_kpts)
        if len(pose_buffer) > buffer_capacity:
            pose_buffer.pop(0)
            
        # 3. Inference (only if buffer full)
        action_detected = False
        scores = np.zeros(10)
        action_prob = 0.0
        
        if len(pose_buffer) == buffer_capacity and has_person:
            # Prepare input: [T, 17, 3]
            # Downsample here
            raw_full = np.array(pose_buffer, dtype=np.float32) # [256, 17, 3]
            raw_seq = raw_full[::DOWNSAMPLE]                   # [128, 17, 3]
            
            # Normalize (using same logic as training)
            # preprocess_one returns: norm_pose [T, 17, 2], mask [T], meta
            # We need [1, 128, 17, 2]
            norm_seq, _, _ = preprocess_one(raw_seq, smooth_k=3)
            
            inp = torch.from_numpy(norm_seq).unsqueeze(0).to(DEVICE) # [1, 128, 17, 2]
            
            with torch.no_grad():
                logits_action, pred_scores = model(inp)
                
                # Action Prob
                probs = torch.softmax(logits_action, dim=1)
                action_prob = probs[0, 1].item()
                
                # Scores
                scores = pred_scores[0].cpu().numpy()
                
            if action_prob > CONF_THR:
                action_detected = True

        # 4. Visualization
        # Status Bar
        h, w = frame.shape[:2]
        cv2.rectangle(frame, (0, 0), (w, 100), (0, 0, 0), -1)
        
        # Action Status
        color = (0, 255, 0) if action_detected else (0, 0, 255)
        text = "ACTION: DETECTED" if action_detected else "ACTION: IDLE"
        cv2.putText(frame, f"{text} ({action_prob:.2f})", (10, 30), FONT, 0.8, color, 2)
        
        if action_detected:
            # Draw Scores (Average + Details)
            avg_score = scores.mean()
            
            # Color for score
            if avg_score > 8.0: s_color = (0, 255, 0)
            elif avg_score > 6.0: s_color = (0, 255, 255)
            else: s_color = (0, 0, 255)
            
            cv2.putText(frame, f"SCORE: {avg_score:.1f}/10", (10, 70), FONT, 1.0, s_color, 2)
            
            # Draw individual scores on the right
            start_y = 120
            for i, s in enumerate(scores):
                cv2.putText(frame, f"S{i+1}: {s:.1f}", (w - 120, start_y + i*25), FONT, 0.6, (200, 200, 200), 1)

        else:
            cv2.putText(frame, "Waiting for action...", (10, 70), FONT, 0.7, (150, 150, 150), 2)
            
        cv2.imshow("Real-time Action Scoring", frame)
        
        if cv2.waitKey(1) & 0xFF == ord('q'):
            break
            
    cap.release()
    cv2.destroyAllWindows()

if __name__ == "__main__":
    main()