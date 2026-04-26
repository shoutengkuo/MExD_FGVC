import argparse
import os
import random

import numpy as np
import torch
import torchvision.transforms as T
from torch.utils.data import DataLoader
from torchvision.models import resnet50, ResNet50_Weights

from cub_image_dataset import CUBImageClassificationDataset


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)


def run_epoch(loader, model, criterion, optimizer, device, train: bool):
    model.train(mode=train)
    total_loss, total_correct, total_count = 0.0, 0, 0
    for images, labels in loader:
        images = images.to(device)
        labels = labels.to(device)
        with torch.set_grad_enabled(train):
            logits = model(images)
            loss = criterion(logits, labels)
            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()
        pred = logits.argmax(dim=1)
        total_correct += (pred == labels).sum().item()
        total_count += labels.size(0)
        total_loss += loss.item()
    return total_loss / max(len(loader), 1), total_correct / max(total_count, 1)


def main():
    parser = argparse.ArgumentParser("ResNet baseline on CUB-200")
    parser.add_argument("--cub_root", type=str, default="../data/CUB_200_2011")
    parser.add_argument("--epochs", type=int, default=20)
    parser.add_argument("--batch_size", type=int, default=16)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--lr", type=float, default=1e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    set_seed(args.seed)
    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")

    train_tf = T.Compose(
        [
            T.Resize((448, 448)),
            T.RandomHorizontalFlip(),
            T.RandomCrop(448),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )
    val_tf = T.Compose(
        [
            T.Resize((448, 448)),
            T.CenterCrop(448),
            T.ToTensor(),
            T.Normalize(mean=(0.485, 0.456, 0.406), std=(0.229, 0.224, 0.225)),
        ]
    )

    train_ds = CUBImageClassificationDataset(args.cub_root, split="train", transform=train_tf)
    val_ds = CUBImageClassificationDataset(args.cub_root, split="val", transform=val_tf)
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True, num_workers=args.num_workers)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False, num_workers=args.num_workers)

    model = resnet50(weights=ResNet50_Weights.IMAGENET1K_V2)
    model.fc = torch.nn.Linear(model.fc.in_features, 200)
    model = model.to(device)

    criterion = torch.nn.CrossEntropyLoss()
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)

    best_val_acc = 0.0
    os.makedirs("checkpoints", exist_ok=True)
    for epoch in range(1, args.epochs + 1):
        tr_loss, tr_acc = run_epoch(train_loader, model, criterion, optimizer, device, train=True)
        va_loss, va_acc = run_epoch(val_loader, model, criterion, optimizer, device, train=False)
        print(
            f"[ResNet][{epoch:03d}] train_loss={tr_loss:.4f} train_acc={tr_acc:.4f} "
            f"val_loss={va_loss:.4f} val_acc={va_acc:.4f}"
        )
        if va_acc >= best_val_acc:
            best_val_acc = va_acc
            torch.save(model.state_dict(), "checkpoints/resnet50_cub_best.pt")

    print(f"[ResNet] Best val acc: {best_val_acc:.4f}")


if __name__ == "__main__":
    main()
