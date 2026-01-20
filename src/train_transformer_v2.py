#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class WindowsDataset(Dataset):
    def __init__(self, npz_path: str):
        d = np.load(npz_path, allow_pickle=True)
        self.X = d["X"].astype(np.float32)              # [N,W,17,2]
        self.yA = d["y_action"].astype(np.int64)        # [N]
        self.yQ = d["y_quality"].astype(np.int64)       # [N]
        self.qm = d["quality_mask"].astype(np.float32)  # [N]

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),
            torch.tensor(self.yA[idx]),
            torch.tensor(self.yQ[idx]),
            torch.tensor(self.qm[idx]),
        )


class SkeletonTransformer(nn.Module):
    def __init__(self, window=64, joints=17, in_dim=2, d_model=128, nhead=4, depth=3, dropout=0.1):
        super().__init__()
        self.window = window
        self.in_feat = joints * in_dim

        self.proj = nn.Linear(self.in_feat, d_model)
        self.pos = nn.Parameter(torch.zeros(1, window, d_model))

        enc_layer = nn.TransformerEncoderLayer(
            d_model=d_model, nhead=nhead, dim_feedforward=4*d_model,
            dropout=dropout, batch_first=True, activation="gelu"
        )
        self.enc = nn.TransformerEncoder(enc_layer, num_layers=depth)

        self.action_head = nn.Linear(d_model, 2)
        self.quality_head = nn.Linear(d_model, 3)

    def forward(self, x):
        # x: [B,W,17,2]
        B, W, J, C = x.shape
        x = x.reshape(B, W, J*C)             # [B,W,34]
        z = self.proj(x) + self.pos[:, :W]   # [B,W,d]
        z = self.enc(z)                      # [B,W,d]
        feat = z.mean(dim=1)                 # [B,d]
        return self.action_head(feat), self.quality_head(feat)


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/windows/dataset_windows.npz")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")
    parser.add_argument("--lambda_q", type=float, default=1.0)
    args = parser.parse_args()

    print("TRAIN START")
    ds = WindowsDataset(args.data)
    print("Dataset windows:", len(ds))

    # 80/20 split
    n = len(ds)
    n_train = max(1, int(0.8 * n))
    n_val = n - n_train
    train_ds, val_ds = torch.utils.data.random_split(ds, [n_train, n_val], generator=torch.Generator().manual_seed(42))

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, drop_last=False)

    W = ds[0][0].shape[0]
    model = SkeletonTransformer(window=W).to(args.device)

    ce_action = nn.CrossEntropyLoss()
    ce_quality = nn.CrossEntropyLoss()
    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    def eval_epoch():
        model.eval()
        total_a = correct_a = 0
        total_q = correct_q = 0
        with torch.no_grad():
            for X, yA, yQ, qm in val_loader:
                X = X.to(args.device)
                yA = yA.to(args.device)
                yQ = yQ.to(args.device)
                qm = qm.to(args.device)

                logitsA, logitsQ = model(X)
                predA = logitsA.argmax(dim=1)
                total_a += yA.numel()
                correct_a += (predA == yA).sum().item()

                mask_idx = qm > 0.5
                if mask_idx.sum().item() > 0:
                    predQ = logitsQ.argmax(dim=1)
                    total_q += mask_idx.sum().item()
                    correct_q += (predQ[mask_idx] == yQ[mask_idx]).sum().item()

        acc_a = correct_a / max(1, total_a)
        acc_q = correct_q / max(1, total_q) if total_q > 0 else float("nan")
        return acc_a, acc_q

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0

        for step, (X, yA, yQ, qm) in enumerate(train_loader, start=1):
            X = X.to(args.device)
            yA = yA.to(args.device)
            yQ = yQ.to(args.device)
            qm = qm.to(args.device)

            logitsA, logitsQ = model(X)

            lossA = ce_action(logitsA, yA)

            mask_idx = qm > 0.5
            if mask_idx.sum().item() > 0:
                lossQ = ce_quality(logitsQ[mask_idx], yQ[mask_idx]).mean()
            else:
                lossQ = torch.tensor(0.0, device=args.device)

            loss = lossA + args.lambda_q * lossQ

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += loss.item()

        acc_a, acc_q = eval_epoch()
        print(f"Epoch {ep:03d} | loss={loss_sum/max(1,len(train_loader)):.4f} | val_action_acc={acc_a:.3f} | val_quality_acc={acc_q}")
        import sys; sys.stdout.flush()

    out_dir = Path("data/models")
    out_dir.mkdir(parents=True, exist_ok=True)
    torch.save(model.state_dict(), out_dir / "skeleton_transformer_v2.pt")
    print("[OK] saved model to data/models/skeleton_transformer_v2.pt")


if __name__ == "__main__":
    main()
