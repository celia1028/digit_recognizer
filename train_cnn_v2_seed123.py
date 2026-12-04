from pathlib import Path
import random
import time

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset,Dataset
from sklearn.model_selection import train_test_split
from torchvision.transforms import RandomAffine, InterpolationMode

# 1. 实验配置
SEED = 123
EPOCHS = 30
BATCH_SIZE = 128

random.seed(SEED)
np.random.seed(SEED)
torch.manual_seed(SEED)

root = Path(__file__).resolve().parent
save_dir = root / "runs" / "cnn_v2_seed123"
save_dir.mkdir(parents=True, exist_ok=True)

device = torch.device(
    "mps" if torch.backends.mps.is_available() else "cpu"
)
print("运行设备：", device)


# 2. 读取、缩放并划分数据
df = pd.read_csv(root / "data" / "train.csv")

# float32 图片；除以 255，将像素缩放到 [0, 1]
X = df.drop(columns=["label"]).to_numpy(dtype=np.float32) / 255.0

# CNN 输入格式：(图片数量, 通道数, 高, 宽)
X = X.reshape(-1, 1, 28, 28)
y = df["label"].to_numpy(dtype=np.int64)

X_train, X_val, y_train, y_val = train_test_split(
    X,
    y,
    test_size=0.2,
    random_state=42,  # 后续实验也保持这个划分种子
    stratify=y,
)

train_ds = TensorDataset(
    torch.from_numpy(X_train), torch.from_numpy(y_train)
)
val_ds = TensorDataset(
    torch.from_numpy(X_val), torch.from_numpy(y_val)
)
class AugmentedDataset(Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]

        # 每次读取图片时，随机生成一个变化后的版本
        image = self.transform(image)

        # 图片变化，标签保持相同
        return image, label


train_transform = RandomAffine(
    degrees=10,
    translate=(0.07, 0.07),
    scale=(0.9, 1.1),
    interpolation=InterpolationMode.BILINEAR,
    fill=0,
)

train_ds = AugmentedDataset(train_ds, train_transform)


train_loader = DataLoader(
    train_ds, batch_size=BATCH_SIZE, shuffle=True, num_workers=0
)
val_loader = DataLoader(
    val_ds, batch_size=256, shuffle=False, num_workers=0
)

print("训练集：", len(train_ds))
print("验证集：", len(val_ds))


# 3. 定义 CNN
class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            # 第一组：两层卷积，之后缩小图片
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),

            nn.MaxPool2d(2),  # 输出：32×14×14

            # 第二组：继续提取特征，再缩小图片
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),

            nn.MaxPool2d(2),  # 输出：64×7×7

            # 分类部分
            nn.Flatten(),
            nn.Linear(64 * 7 * 7, 128),
            nn.ReLU(),
            nn.Dropout(0.25),
            nn.Linear(128, 10),
        )

    def forward(self, x):
        return self.net(x)

model = DigitCNN().to(device)
criterion = nn.CrossEntropyLoss()
optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
    optimizer,
    T_max=EPOCHS,
    eta_min=0.00001,
)

# 4. 训练，每轮结束后验证并保存最好模型
best_acc = -1.0
best_epoch = 0
history = []

for epoch in range(1, EPOCHS + 1):
    start = time.perf_counter()

    model.train()
    train_loss_sum = 0.0

    for images, labels in train_loader:
        images = images.to(device)
        labels = labels.to(device)

        optimizer.zero_grad(set_to_none=True)
        logits = model(images)
        loss = criterion(logits, labels)
        loss.backward()
        optimizer.step()

        train_loss_sum += loss.item() * labels.size(0)

    model.eval()
    val_loss_sum = 0.0
    val_correct = 0

    with torch.no_grad():
        for images, labels in val_loader:
            images = images.to(device)
            labels = labels.to(device)

            logits = model(images)
            loss = criterion(logits, labels)

            val_loss_sum += loss.item() * labels.size(0)
            val_correct += (logits.argmax(dim=1) == labels).sum().item()

    train_loss = train_loss_sum / len(train_ds)
    val_loss = val_loss_sum / len(val_ds)
    val_acc = val_correct / len(val_ds)
    seconds = time.perf_counter() - start

    if val_acc > best_acc:
        best_acc = val_acc
        best_epoch = epoch

        # 保存到 CPU，方便之后在其他设备加载
        weights = {
            name: value.detach().cpu()
            for name, value in model.state_dict().items()
        }
        torch.save(
            {
                "model_state_dict": weights,
                "epoch": epoch,
                "val_acc": val_acc,
                "seed": SEED,
            },
            save_dir / "best_model.pt",
        )

    history.append({
        "epoch": epoch,
        "train_loss": train_loss,
        "val_loss": val_loss,
        "val_acc": val_acc,
        "seconds": seconds,
    })
    pd.DataFrame(history).to_csv(save_dir / "history.csv", index=False)

    print(
    f"Epoch {epoch:02d}/{EPOCHS} | "
    f"train_loss={train_loss:.4f} | "
    f"val_loss={val_loss:.4f} | "
    f"val_acc={val_acc:.4%} | "
    f"lr={optimizer.param_groups[0]['lr']:.6f} | "
    f"{seconds:.1f}s",
    flush=True,
    )
    scheduler.step()

print(f"\n最佳验证准确率：{best_acc:.4%}，来自第 {best_epoch} 轮")
print("模型和训练记录保存在：", save_dir)
# 5. 加载验证准确率最高的模型
checkpoint = torch.load(
    save_dir / "best_model.pt",
    map_location="cpu",
    weights_only=True,
)

model.load_state_dict(checkpoint["model_state_dict"])
model.to(device)
model.eval()

print(
    f"加载第 {checkpoint['epoch']} 轮模型，"
    f"验证准确率：{checkpoint['val_acc']:.4%}"
)


# 6. 读取测试图片，采用与训练时相同的预处理
test_df = pd.read_csv(root / "data" / "test.csv")

X_test = test_df.to_numpy(dtype=np.float32) / 255.0
X_test = X_test.reshape(-1, 1, 28, 28)
X_test = torch.from_numpy(X_test)

test_loader = DataLoader(
    X_test,
    batch_size=256,
    shuffle=False,  # 保持原始图片顺序
    num_workers=0,
)


# 7. 分批预测
prediction_batches = []

with torch.no_grad():
    for images in test_loader:
        images = images.to(device)
        logits = model(images)

        predictions = logits.argmax(dim=1)
        prediction_batches.append(predictions.cpu())

# 按原顺序拼接所有 batch，再转换成 NumPy 数组
predictions = torch.cat(prediction_batches).numpy()


# 8. 生成符合比赛格式的 CSV
submission = pd.DataFrame({
    "ImageId": np.arange(1, len(predictions) + 1),
    "Label": predictions,
})

assert len(submission) == len(test_df) == 28000
assert submission["Label"].between(0, 9).all()

submission_path = save_dir / "submission.csv"
submission.to_csv(submission_path, index=False)

print("提交文件形状：", submission.shape)
print(submission.head())
print("提交文件已保存：", submission_path)