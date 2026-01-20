#!/usr/bin/env python3
# -*- coding: utf-8 -*-

import argparse
from pathlib import Path
from typing import Dict, Tuple

import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import Dataset, DataLoader


class WindowsDataset(Dataset):
    """
    Expect npz fields:
      X: [N,W,17,2] float32
      y_action: [N] int64 (0/1)
      y_quality: [N] int64 (-1 or 0/1/2)
      quality_mask: [N] uint8/float (0/1)
    """
    def __init__(self, npz_path: str):
        d = np.load(npz_path, allow_pickle=True)
        self.X = d["X"].astype(np.float32)
        self.yA = d["y_action"].astype(np.int64)
        self.yQ = d["y_quality"].astype(np.int64)
        self.qm = d["quality_mask"].astype(np.float32)

    def __len__(self):
        return self.X.shape[0]

    def __getitem__(self, idx):
        return (
            torch.from_numpy(self.X[idx]),           # [W,17,2]
            torch.tensor(self.yA[idx], dtype=torch.long),
            torch.tensor(self.yQ[idx], dtype=torch.long),
            torch.tensor(self.qm[idx], dtype=torch.float32),
        )


class SkeletonTransformer(nn.Module):
    """
    Minimal skeleton transformer:
      flatten joints -> proj -> transformer encoder -> mean pooling -> two heads
    """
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
        x = x.reshape(B, W, J * C)                   # [B,W,34]
        z = self.proj(x) + self.pos[:, :W, :]        # [B,W,d]
        z = self.enc(z)                              # [B,W,d]
        feat = z.mean(dim=1)                         # [B,d]
        return self.action_head(feat), self.quality_head(feat)


def summarize_dataset(ds: WindowsDataset) -> Dict:
    yA = ds.yA
    qm = ds.qm
    yQ = ds.yQ

    n = len(ds)
    n_pos = int(yA.sum())
    n_neg = n - n_pos
    n_q = int((qm > 0.5).sum())

    q_vals = yQ[qm > 0.5].tolist()
    q_dist = {0: 0, 1: 0, 2: 0}
    for v in q_vals:
        if v in q_dist:
            q_dist[v] += 1

    return {
        "N": n,
        "action_pos": n_pos,
        "action_neg": n_neg,
        "quality_supervised": n_q,
        "quality_dist": q_dist,   # 0/1/2 counts
    }


@torch.no_grad()
def eval_epoch(model: nn.Module, loader: DataLoader, device: str) -> Tuple[float, float]:
    model.eval()
    total_a = correct_a = 0
    total_q = correct_q = 0

    for X, yA, yQ, qm in loader:
        X = X.to(device)
        yA = yA.to(device)
        yQ = yQ.to(device)
        qm = qm.to(device)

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


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--data", type=str, default="data/windows/dataset_windows.npz")
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--batch", type=int, default=16)
    parser.add_argument("--lr", type=float, default=1e-3)
    parser.add_argument("--device", type=str, default="cpu")  # you have torch cpu build
    parser.add_argument("--lambda_q", type=float, default=1.0)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--save_dir", type=str, default="data/models")
    args = parser.parse_args()

    # Repro
    torch.manual_seed(args.seed)
    np.random.seed(args.seed)

    print("TRAIN START")
    ds = WindowsDataset(args.data)
    info = summarize_dataset(ds)
    print("Dataset summary:", info)

    # Basic sanity checks (not fatal but informative)
    if info["action_pos"] == 0 or info["action_neg"] == 0:
        print("WARNING: action labels are single-class. Add non-box videos or non-action segments for negatives.")
    if info["quality_supervised"] == 0:
        print("WARNING: no quality supervision windows. Add 'quality' in labels for box_step segments.")
    else:
        # If only one quality class, quality head will be degenerate
        nonzero_classes = sum(1 for k, v in info["quality_dist"].items() if v > 0)
        if nonzero_classes < 2:
            print("WARNING: quality supervision has <2 classes. Add mid/bad/good for meaningful quality learning.")

    # Split 80/20
    n = len(ds)
    n_train = max(1, int(0.8 * n))
    n_val = n - n_train
    train_ds, val_ds = torch.utils.data.random_split(
        ds, [n_train, n_val], generator=torch.Generator().manual_seed(args.seed)
    )

    train_loader = DataLoader(train_ds, batch_size=args.batch, shuffle=True, drop_last=False)
    val_loader = DataLoader(val_ds, batch_size=args.batch, shuffle=False, drop_last=False)

    W = ds[0][0].shape[0]
    model = SkeletonTransformer(window=W).to(args.device)

    ce_action = nn.CrossEntropyLoss()
    ce_quality = nn.CrossEntropyLoss()

    opt = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=1e-4)

    save_dir = Path(args.save_dir)
    save_dir.mkdir(parents=True, exist_ok=True)
    best_path = save_dir / "skeleton_transformer_best.pt"
    last_path = save_dir / "skeleton_transformer_last.pt"

    best_score = -1e9  # combined score for selection
    best_metrics = None

    for ep in range(1, args.epochs + 1):
        model.train()
        loss_sum = 0.0
        lossA_sum = 0.0
        lossQ_sum = 0.0
        steps = 0

        for X, yA, yQ, qm in train_loader:
            X = X.to(args.device)
            yA = yA.to(args.device)
            yQ = yQ.to(args.device)
            qm = qm.to(args.device)

            logitsA, logitsQ = model(X)

            lossA = ce_action(logitsA, yA)

            # Only compute quality loss on supervised subset to avoid yQ=-1
            mask_idx = qm > 0.5
            if mask_idx.sum().item() > 0:
                lossQ = ce_quality(logitsQ[mask_idx], yQ[mask_idx])
            else:
                lossQ = torch.tensor(0.0, device=args.device)

            loss = lossA + args.lambda_q * lossQ

            opt.zero_grad()
            loss.backward()
            nn.utils.clip_grad_norm_(model.parameters(), 1.0)
            opt.step()

            loss_sum += loss.item()
            lossA_sum += lossA.item()
            lossQ_sum += float(lossQ.item())
            steps += 1

        # Validation
        acc_a, acc_q = eval_epoch(model, val_loader, args.device)

        # Log
        denom = max(1, steps)
        print(
            f"Epoch {ep:03d} | "
            f"loss={loss_sum/denom:.4f} (A={lossA_sum/denom:.4f}, Q={lossQ_sum/denom:.4f}) | "
            f"val_action_acc={acc_a:.3f} | val_quality_acc={acc_q}"
        )
        import sys; sys.stdout.flush()

        # Save last
        torch.save(model.state_dict(), last_path)

        # Best selection: prioritize action accuracy, then quality accuracy
        # (quality may be nan if no supervised samples in val split)
        q_part = 0.0 if (acc_q != acc_q) else float(acc_q)  # nan-safe
        score = 1000.0 * float(acc_a) + 1.0 * q_part

        if score > best_score:
            best_score = score
            best_metrics = (acc_a, acc_q)
            torch.save(model.state_dict(), best_path)
            print(f"[BEST] updated best checkpoint -> {best_path} | best_metrics={best_metrics}")
            import sys; sys.stdout.flush()

    print("[DONE] saved last:", last_path)
    print("[DONE] saved best:", best_path)
    if best_metrics is not None:
        print("[DONE] best_metrics:", best_metrics)


if __name__ == "__main__":
    main()
