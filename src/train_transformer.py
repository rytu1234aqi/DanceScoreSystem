import numpy as np
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, Dataset

print("TRAIN SCRIPT STARTED"); import sys; sys.stdout.flush()

class DS(Dataset):
    def __init__(self, path):
        d = np.load(path)
        self.X = d["X"].astype(np.float32)
        self.y = d["y_action"].astype(np.int64)
    def __len__(self): return len(self.y)
    def __getitem__(self, i):
        return torch.from_numpy(self.X[i]), torch.tensor(self.y[i])

class M(nn.Module):
    def __init__(self):
        super().__init__()
        self.fc = nn.Linear(64*17*2, 2)
    def forward(self, x):
        b = x.shape[0]
        return self.fc(x.reshape(b, -1))

ds = DS("data/windows/box_step1_windows.npz")
print("Loaded dataset size:", len(ds)); sys.stdout.flush()

dl = DataLoader(ds, batch_size=4, shuffle=True)
model = M()
opt = torch.optim.Adam(model.parameters(), lr=1e-3)
loss_fn = nn.CrossEntropyLoss()

for epoch in range(3):
    for X, y in dl:
        logits = model(X)
        loss = loss_fn(logits, y)
        opt.zero_grad()
        loss.backward()
        opt.step()
        print(f"epoch {epoch} loss {loss.item():.4f}")
        sys.stdout.flush()

print("DONE")
