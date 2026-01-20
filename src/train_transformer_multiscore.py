#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader

"""
训练支持多维评分（Multi-Score）的 Transformer 模型。
该脚本读取由 build_windows_multiscore.py 生成的 .npz 数据集。
"""

class MultiScoreDataset(Dataset):
    def __init__(self, npz_path: str):
        d = np.load(npz_path, allow_pickle=True)
        self.X = d["X"].astype(np.float32)              # [N,W,17,2]
        self.yA = d["y_action"].astype(np.int64)        # [N]
        self.yS = d["y_scores"].astype(np.float32)      # [N, num_scores]
        self.sm = d["score_mask"].astype(np.float32)    # [N]
        
        # 也可以从 npz 读取 num_scores，但为了简单这里由外部保证
        if "num_scores" in d:
            self.num_scores_in_file = int(d["num_scores"])
        else:
            self.num_scores_in_file = self.yS.shape[1]

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),
            torch.tensor(self.yA[idx]),
            torch.from_numpy(self.yS[idx]),
            torch.tensor(self.sm[idx]),
        )

class SkeletonTransformerMultiScore(nn.Module):
    def __init__(self, window=160, joints=17, in_dim=2, d_model=128, nhead=4, depth=3, dropout=0.1, num_scores=10):
        super().__init__()
        self.window = window
        self.in_feat = joints * in_dim
        
        # Embedding
        self.proj = nn.Linear(self.in_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))

        # Transformer Encoder
        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model,
            nhead=nhead,
            dim_feedforward=4 * d_model,
            dropout=dropout,
            batch_first=True,
            activation="gelu",
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=depth)

        # Heads
        self.action_head = nn.Linear(d_model, 2)            # Binary classification
        self.score_head = nn.Linear(d_model, num_scores)    # Regression for N scores

    def forward(self, x):
        # x: [B,W,17,2]
        B, W, J, C = x.shape
        x = x.reshape(B, W, J * C)
        
        # Projection + Positional Encoding
        z = self.proj(x) + self.pos[:, :W, :]
        
        # Encoder
        z = self.enc(z)
        
        # Global Average Pooling
        feat = z.mean(dim=1)  # [B, d_model]
        
        return self.action_head(feat), self.score_head(feat)

def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/windows/dataset_multiscore.npz")
    parser.add_argument("--epochs", type=int, default=50)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--lambda_s", type=float, default=1.0, help="Weight for score regression loss")
    parser.add_argument("--num_scores", type=int, default=10, help="Output dimensions for scores")
    parser.add_argument("--save_dir", type=str, default="data/models")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    # Reproducibility
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print(f"TRAIN MultiScore (num_scores={args.num_scores})")
    
    # Load Data
    ds = MultiScoreDataset(args.data)
    print(f"Dataset loaded: {len(ds)} windows. (File reports {ds.num_scores_in_file} score dims)")
    
    if ds.num_scores_in_file != args.num_scores:
        print(f"WARNING: Dataset has {ds.num_scores_in_file} scores but --num_scores={args.num_scores}. Model might mismatch.")

    # Split
    n = len(ds)
    n_train = max(1, int(0.8 * n))
    n_val = n - n_train
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, drop_last=False)

    # Model
    W = ds[0][0].shape[0]
    model = SkeletonTransformerMultiScore(window=W, num_scores=args.num_scores).to(args.device)

    # Losses
    ce_action = nn.CrossEntropyLoss()
    mse_score = nn.MSELoss(reduction='none') # We need manual masking

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    # Save paths
    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "skeleton_transformer_multiscore_best.pt"
    last_path = save_dir / "skeleton_transformer_multiscore_last.pt"

    best_val_loss = 1e9

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_total_sum = 0.0
        loss_a_sum = 0.0
        loss_s_sum = 0.0
        steps = 0
        
        for X, yA, yS, sm in train_loader:
            X = X.to(args.device)
            yA = yA.to(args.device)
            yS = yS.to(args.device)
            sm = sm.to(args.device) # [B]

            predA, predS = model(X)

            # Action Loss
            l_a = ce_action(predA, yA)

            # Score Loss (Masked MSE)
            # predS: [B, 10], yS: [B, 10]
            l_s_raw = mse_score(predS, yS) # [B, 10]
            # Average over 10 dimensions first -> [B]
            l_s_per_sample = l_s_raw.mean(dim=1)
            # Apply mask
            l_s_masked = l_s_per_sample * sm
            
            # Normalize by number of valid samples
            valid_count = sm.sum()
            if valid_count > 0:
                l_s = l_s_masked.sum() / valid_count
            else:
                l_s = torch.tensor(0.0, device=args.device)

            loss = l_a + args.lambda_s * l_s

            opt.zero_grad()
            loss.backward()
            opt.step()

            loss_total_sum += loss.item()
            loss_a_sum += l_a.item()
            loss_s_sum += l_s.item()
            steps += 1

        train_loss = loss_total_sum / steps if steps > 0 else 0

        # Validation
        model.eval()
        val_loss_sum = 0.0
        val_steps = 0
        
        # Metrics
        correct_a = 0
        total_a = 0
        mae_s_sum = 0.0
        total_s_samples = 0

        with torch.no_grad():
            for X, yA, yS, sm in val_loader:
                X = X.to(args.device)
                yA = yA.to(args.device)
                yS = yS.to(args.device)
                sm = sm.to(args.device)

                predA, predS = model(X)
                
                # Loss for selection
                l_a = ce_action(predA, yA)
                l_s_raw = mse_score(predS, yS).mean(dim=1) * sm
                l_s = l_s_raw.sum() / (sm.sum() + 1e-6)
                val_loss = l_a + args.lambda_s * l_s
                
                val_loss_sum += val_loss.item()
                val_steps += 1

                # Acc
                preds_cls = torch.argmax(predA, dim=1)
                correct_a += (preds_cls == yA).sum().item()
                total_a += yA.size(0)

                # MAE for scores
                # predS: [B, 10], yS: [B, 10]
                abs_diff = torch.abs(predS - yS).mean(dim=1) # [B]
                masked_mae = abs_diff * sm
                mae_s_sum += masked_mae.sum().item()
                total_s_samples += sm.sum().item()

        avg_val_loss = val_loss_sum / val_steps if val_steps > 0 else 0
        val_acc = correct_a / total_a if total_a > 0 else 0
        val_mae = mae_s_sum / total_s_samples if total_s_samples > 0 else 0

        print(f"Ep {ep}/{args.epochs} | Train L={train_loss:.4f} (A={loss_a_sum/steps:.4f} S={loss_s_sum/steps:.4f}) | Val L={avg_val_loss:.4f} Acc={val_acc:.1%} MAE={val_mae:.4f}")

        if avg_val_loss < best_val_loss:
            best_val_loss = avg_val_loss
            torch.save(model.state_dict(), best_path)
            # print(f"  [Saved Best] {best_path}")

    torch.save(model.state_dict(), last_path)
    print(f"[Done] Saved best model to {best_path}")

if __name__ == "__main__":
    main()