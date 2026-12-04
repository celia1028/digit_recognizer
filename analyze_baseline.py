from pathlib import Path

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
import torch
from torch import nn
from torch.utils.data import DataLoader
from sklearn.model_selection import train_test_split
from sklearn.metrics import ConfusionMatrixDisplay


# 1. 定义与训练时完全相同的网络结构
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Conv2d(32, 64, kernel_size=3, padding=1),
            nn.ReLU(),
            nn.MaxPool2d(2),

            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)


root = Path(__file__).resolve().parent
save_dir = root / "runs" / "baseline_v1"
device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)


# 2. 按训练时相同的设置，还原同一份验证集
df = pd.read_csv(root / "data" / "train.csv")

X = df.drop(columns=["label"]).to_numpy(dtype=np.float32) / 255.0
X = X.reshape(-1, 1, 28, 28)
y = df["label"].to_numpy(dtype=np.int64)

_, X_val, _, y_val = train_test_split(
    X, y,
    test_size=0.2,
    random_state=42,
    stratify=y,
)


# 3. 加载保存的模型参数
checkpoint = torch.load(
    save_dir / "best_model.pt",
    map_location="cpu",
    weights_only=True,
)

model = DigitCNN()
model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()


# 4. 按原始顺序预测验证集
val_loader = DataLoader(
    torch.from_numpy(X_val),
    batch_size=256,
    shuffle=False,
    num_workers=0,
)

prediction_batches = []

with torch.no_grad():
    for images in val_loader:
        logits = model(images.to(device))
        prediction_batches.append(logits.argmax(dim=1).cpu())

val_preds = torch.cat(prediction_batches).numpy()

# 找出预测错误的图片编号
wrong_indices = np.flatnonzero(val_preds != y_val)

print(f"验证准确率：{(val_preds == y_val).mean():.4%}")
print(f"预测错误数量：{len(wrong_indices)} / {len(y_val)}")


# 5. 显示前 20 张预测错误的图片
fig, axes = plt.subplots(4, 5, figsize=(12, 9))

for i, ax in enumerate(axes.flat):
    ax.axis("off")

    if i >= len(wrong_indices):
        continue

    idx = wrong_indices[i]
    ax.imshow(X_val[idx, 0], cmap="gray", vmin=0, vmax=1)
    ax.set_title(f"True: {y_val[idx]} | Pred: {val_preds[idx]}")

fig.tight_layout()
fig.savefig(save_dir / "wrong_examples.png", dpi=150)


# 6. 绘制混淆矩阵
fig_cm, ax_cm = plt.subplots(figsize=(8, 8))

ConfusionMatrixDisplay.from_predictions(
    y_val,
    val_preds,
    labels=np.arange(10),
    cmap="Blues",
    values_format="d",
    colorbar=False,
    ax=ax_cm,
)

ax_cm.set_title("Validation confusion matrix")
fig_cm.tight_layout()
fig_cm.savefig(save_dir / "confusion_matrix.png", dpi=150)

plt.show()