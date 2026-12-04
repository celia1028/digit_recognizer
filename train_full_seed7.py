import argparse
import json
import random
import time
from pathlib import Path

import numpy as np
import pandas as pd
import torch
from torch import nn
from torch.utils.data import DataLoader, Dataset, TensorDataset
from torchvision.transforms import InterpolationMode, RandomAffine


SEED = 7
FULL_EPOCHS = 29
COSINE_PERIOD = 30
BATCH_SIZE = 128


class AugmentedDataset(Dataset):
    def __init__(self, base_dataset, transform):
        self.base_dataset = base_dataset
        self.transform = transform

    def __len__(self):
        return len(self.base_dataset)

    def __getitem__(self, idx):
        image, label = self.base_dataset[idx]
        return self.transform(image), label


class DigitCNN(nn.Module):
    def __init__(self):
        super().__init__()
        self.net = nn.Sequential(
            nn.Conv2d(1, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.Conv2d(32, 32, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(32),
            nn.ReLU(),
            nn.MaxPool2d(2),
            nn.Conv2d(32, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
            nn.ReLU(),
            nn.Conv2d(64, 64, kernel_size=3, padding=1, bias=False),
            nn.BatchNorm2d(64),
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


def train_full(images, labels, output_dir, device, epochs=FULL_EPOCHS):
    random.seed(SEED)
    np.random.seed(SEED)
    torch.manual_seed(SEED)
    output_dir.mkdir(parents=True, exist_ok=True)

    transform = RandomAffine(
        degrees=10,
        translate=(0.07, 0.07),
        scale=(0.9, 1.1),
        interpolation=InterpolationMode.BILINEAR,
        fill=0,
    )
    dataset = AugmentedDataset(
        TensorDataset(torch.from_numpy(images), torch.from_numpy(labels)),
        transform,
    )
    loader = DataLoader(
        dataset, batch_size=BATCH_SIZE, shuffle=True, num_workers=0,
    )
    model = DigitCNN().to(device)
    criterion = nn.CrossEntropyLoss()
    optimizer = torch.optim.Adam(model.parameters(), lr=0.001)
    scheduler = torch.optim.lr_scheduler.CosineAnnealingLR(
        optimizer, T_max=COSINE_PERIOD, eta_min=0.00001,
    )

    print("运行设备：", device, flush=True)
    print("全量训练样本数：", len(dataset), flush=True)
    print(f"固定训练 {epochs} 轮，余弦周期 {COSINE_PERIOD} 轮。", flush=True)
    history = []

    for epoch in range(1, epochs + 1):
        start = time.perf_counter()
        current_lr = optimizer.param_groups[0]["lr"]
        model.train()
        loss_sum = 0.0
        for batch_images, batch_labels in loader:
            batch_images = batch_images.to(device)
            batch_labels = batch_labels.to(device)
            optimizer.zero_grad(set_to_none=True)
            loss = criterion(model(batch_images), batch_labels)
            loss.backward()
            optimizer.step()
            loss_sum += loss.item() * len(batch_labels)

        train_loss = loss_sum / len(dataset)
        seconds = time.perf_counter() - start
        history.append({
            "epoch": epoch, "train_loss": train_loss,
            "lr": current_lr, "seconds": seconds,
        })
        pd.DataFrame(history).to_csv(output_dir / "history.csv", index=False)
        print(
            f"Epoch {epoch:02d}/{epochs} | train_loss={train_loss:.4f} | "
            f"lr={current_lr:.6f} | {seconds:.1f}s",
            flush=True,
        )
        scheduler.step()

    # 全量数据已包含原验证集：按预先确定的轮数保存最终参数。
    checkpoint = {
        "model_state_dict": {
            name: value.detach().cpu() for name, value in model.state_dict().items()
        },
        "seed": SEED,
        "epoch": epochs,
        "training_rows": len(dataset),
        "validation_rows": 0,
        "cosine_period": COSINE_PERIOD,
        "reference_experiment": "cnn_v2_seed7",
    }
    torch.save(checkpoint, output_dir / "model_final.pt")
    config = {
        "seed": SEED, "epochs": epochs, "cosine_period": COSINE_PERIOD,
        "batch_size": BATCH_SIZE, "initial_lr": 0.001, "minimum_lr": 0.00001,
        "training_rows": len(dataset), "validation_rows": 0,
        "augmentation": {
            "degrees": 10, "translate": [0.07, 0.07],
            "scale": [0.9, 1.1], "interpolation": "BILINEAR", "fill": 0,
        },
        "torch_version": torch.__version__,
    }
    (output_dir / "config.json").write_text(
        json.dumps(config, ensure_ascii=False, indent=2), encoding="utf-8",
    )
    return model


@torch.no_grad()
def predict_labels(model, images, device):
    model.eval()
    loader = DataLoader(
        torch.from_numpy(images), batch_size=256,
        shuffle=False, num_workers=0,
    )
    batches = []
    for batch in loader:
        batches.append(model(batch.to(device)).argmax(dim=1).cpu())
    return torch.cat(batches).numpy()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--project-dir", type=Path, default=Path(__file__).resolve().parent)
    parser.add_argument("--output-dir", type=Path)
    args = parser.parse_args()
    project = args.project_dir.resolve()
    output_dir = args.output_dir or project / "runs" / "cnn_v2_full_seed7"
    device = torch.device("mps" if torch.backends.mps.is_available() else "cpu")

    train_df = pd.read_csv(project / "data" / "train.csv")
    test_df = pd.read_csv(project / "data" / "test.csv")
    pixel_columns = train_df.drop(columns=["label"]).columns
    assert list(test_df.columns) == list(pixel_columns)
    assert len(train_df) == 42000 and len(test_df) == 28000

    images = (train_df[pixel_columns].to_numpy(dtype=np.float32) / 255.0).reshape(-1, 1, 28, 28)
    labels = train_df["label"].to_numpy(dtype=np.int64)
    test_images = (test_df.to_numpy(dtype=np.float32) / 255.0).reshape(-1, 1, 28, 28)

    model = train_full(images, labels, output_dir, device)
    predictions = predict_labels(model, test_images, device)
    submission = pd.DataFrame({
        "ImageId": np.arange(1, len(predictions) + 1),
        "Label": predictions,
    })
    assert submission.shape == (28000, 2)
    assert submission["Label"].between(0, 9).all()
    submission_path = output_dir / "submission.csv"
    submission.to_csv(submission_path, index=False)
    print("全量模型已保存：", output_dir / "model_final.pt", flush=True)
    print("提交文件已保存：", submission_path, flush=True)
    print("这份全量模型的效果以新的 Kaggle 评分记录。", flush=True)


if __name__ == "__main__":
    main()
