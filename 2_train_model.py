import os
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
from torch.utils.data import DataLoader, TensorDataset


FEATURE_COLS = ["mood", "energy", "focus", "is_workout", "is_latenight", "need_rhythm"]
DATA_PATH = os.path.join("data", "train_data.csv")
MODEL_DIR = "model"
MODEL_PATH = os.path.join(MODEL_DIR, "mood_mlp.pth")


class MoodMLP(nn.Module):
    """6 輸入 -> 4 輸出的情境分類多層感知器模型。"""

    def __init__(self, input_dim: int = 6, num_classes: int = 4) -> None:
        super().__init__()
        self.net = nn.Sequential(
            nn.Linear(input_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 16),
            nn.ReLU(),
            nn.Linear(16, num_classes),
        )

    def forward(self, x: torch.Tensor) -> torch.Tensor:
        return self.net(x)


def train_model(epochs: int = 100, batch_size: int = 32, lr: float = 0.006) -> None:
    if not os.path.exists(DATA_PATH):
        raise FileNotFoundError(f"找不到訓練資料 {DATA_PATH}，請先執行 python 1_generate_data.py")

    torch.manual_seed(42)
    np.random.seed(42)

    df = pd.read_csv(DATA_PATH)
    X = df[FEATURE_COLS].values.astype(np.float32)
    y = df["label"].values.astype(np.int64)

    # 打亂並切分 80% 訓練集、20% 驗證集
    indices = np.random.permutation(len(X))
    split_idx = int(len(X) * 0.8)
    train_idx, val_idx = indices[:split_idx], indices[split_idx:]

    X_train = torch.tensor(X[train_idx])
    y_train = torch.tensor(y[train_idx])
    X_val = torch.tensor(X[val_idx])
    y_val = torch.tensor(y[val_idx])

    train_loader = DataLoader(TensorDataset(X_train, y_train), batch_size=batch_size, shuffle=True)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    model = MoodMLP().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=lr)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(optimizer, T_max=epochs)

    X_val_dev = X_val.to(device)
    y_val_dev = y_val.to(device)

    best_val_acc = 0.0
    best_state = None

    print(f"開始訓練 MoodMLP 模型 (樣本數: 訓練={len(X_train)}, 驗證={len(X_val)}, Epochs={epochs})...")
    for epoch in range(1, epochs + 1):
        model.train()
        total_loss = 0.0
        for batch_x, batch_y in train_loader:
            batch_x, batch_y = batch_x.to(device), batch_y.to(device)
            optimizer.zero_grad()
            logits = model(batch_x)
            loss = criterion(logits, batch_y)
            loss.backward()
            optimizer.step()
            total_loss += loss.item() * len(batch_x)

        scheduler.step()
        avg_loss = total_loss / len(X_train)

        model.eval()
        with torch.no_grad():
            val_logits = model(X_val_dev)
            val_preds = torch.argmax(val_logits, dim=1)
            val_acc = (val_preds == y_val_dev).float().mean().item() * 100.0

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            best_state = {k: v.cpu().clone() for k, v in model.state_dict().items()}

        if epoch == 1 or epoch % 10 == 0 or epoch == epochs:
            print(f"Epoch [{epoch:3d}/{epochs}] | Train Loss: {avg_loss:.4f} | Val Accuracy: {val_acc:.2f}%")

    os.makedirs(MODEL_DIR, exist_ok=True)
    torch.save(best_state if best_state is not None else model.state_dict(), MODEL_PATH)
    print(f"\n訓練完成！最佳驗證集準確率: {best_val_acc:.2f}%")
    print(f"模型權重已儲存至: {MODEL_PATH}")


if __name__ == "__main__":
    train_model()
