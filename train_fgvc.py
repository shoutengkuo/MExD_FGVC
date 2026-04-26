import argparse
import os
import random
from datetime import datetime

import numpy as np
import torch
from torch.utils.data import DataLoader
from torch.utils.tensorboard import SummaryWriter

from fgvc_dataset import CUBOfflineFeatureDataset
from moe_fgvc import OfflineFeatureMoE

try:
    from torchmetrics.classification import MulticlassF1Score
except Exception:
    MulticlassF1Score = None

try:
    from sklearn.metrics import f1_score as sklearn_f1_score
except Exception:
    sklearn_f1_score = None

try:
    import wandb
except Exception:
    wandb = None


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    torch.cuda.manual_seed_all(seed)
    torch.backends.cudnn.deterministic = True
    torch.backends.cudnn.benchmark = False


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser("MExD_FGVC offline feature training skeleton")
    parser.add_argument("--train_csv", type=str, required=True)
    parser.add_argument("--val_csv", type=str, required=True)
    parser.add_argument("--root_dir", type=str, default="")
    parser.add_argument("--num_classes", type=int, default=200)
    parser.add_argument("--feat_dim", type=int, required=True)
    parser.add_argument("--num_experts", type=int, default=2)
    parser.add_argument("--hidden_dim", type=int, default=256)
    parser.add_argument("--adapter_heads", type=int, default=8)
    parser.add_argument("--adapter_dropout", type=float, default=0.1)
    parser.add_argument("--top_k_tokens_per_expert", type=int, default=32)
    parser.add_argument("--epochs", type=int, default=30)
    parser.add_argument("--lr", type=float, default=2e-4)
    parser.add_argument("--weight_decay", type=float, default=1e-4)
    parser.add_argument("--num_workers", type=int, default=2)
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--balance_loss_weight", type=float, default=0.1)
    parser.add_argument("--average_f1", type=str, default="macro", choices=["macro", "weighted"])
    parser.add_argument("--exp_root", type=str, default="runs")
    parser.add_argument("--exp_name", type=str, default="")
    parser.add_argument("--save_every", type=int, default=5)
    parser.add_argument("--use_wandb", action="store_true")
    parser.add_argument("--wandb_project", type=str, default="mexd-fgvc")
    return parser.parse_args()


def run_epoch(loader, model, optimizer, device, balance_loss_weight, train: bool):
    model.train(mode=train)
    ce_loss_fn = torch.nn.CrossEntropyLoss()

    total_loss = 0.0
    total_correct = 0
    total_count = 0
    preds_all = []
    labels_all = []

    for labels, feats in loader:
        # batch_size=1 is recommended because each sample can have different token count.
        labels = labels.to(device)
        feats = feats.squeeze(0).to(device)  # from [1,N,D] to [N,D]

        with torch.set_grad_enabled(train):
            out, balance_loss = model(feats)
            logits = out["Y_logits"]  # [1, C]
            ce_loss = ce_loss_fn(logits, labels)
            loss = ce_loss + balance_loss_weight * balance_loss

            if train:
                optimizer.zero_grad()
                loss.backward()
                optimizer.step()

        pred = out["Y_hat"]
        total_correct += (pred == labels).sum().item()
        total_count += labels.size(0)
        total_loss += loss.item()
        preds_all.append(pred.detach())
        labels_all.append(labels.detach())

    avg_loss = total_loss / max(len(loader), 1)
    avg_acc = total_correct / max(total_count, 1)
    preds_all = torch.cat(preds_all, dim=0)
    labels_all = torch.cat(labels_all, dim=0)
    return avg_loss, avg_acc, preds_all, labels_all


def compute_f1(preds: torch.Tensor, labels: torch.Tensor, num_classes: int, average: str, device: torch.device) -> float:
    if MulticlassF1Score is not None:
        metric = MulticlassF1Score(num_classes=num_classes, average=average).to(device)
        return float(metric(preds.to(device), labels.to(device)).item())
    if sklearn_f1_score is not None:
        return float(
            sklearn_f1_score(
                labels.cpu().numpy(),
                preds.cpu().numpy(),
                average=average,
                zero_division=0,
            )
        )
    raise RuntimeError("Neither torchmetrics nor sklearn is available for F1 calculation.")


def main():
    args = parse_args()
    set_seed(args.seed)

    device = torch.device("cuda" if torch.cuda.is_available() else "cpu")
    exp_name = args.exp_name or datetime.now().strftime("fgvc_%Y%m%d_%H%M%S")
    exp_dir = os.path.join(args.exp_root, exp_name)
    ckpt_dir = os.path.join(exp_dir, "checkpoints")
    os.makedirs(ckpt_dir, exist_ok=True)
    writer = SummaryWriter(log_dir=os.path.join(exp_dir, "tb"))

    if args.use_wandb:
        if wandb is None:
            raise RuntimeError("use_wandb is set but wandb is not installed.")
        wandb.init(project=args.wandb_project, name=exp_name, config=vars(args))

    train_dataset = CUBOfflineFeatureDataset(args.train_csv, args.root_dir)
    val_dataset = CUBOfflineFeatureDataset(args.val_csv, args.root_dir)

    train_loader = DataLoader(
        train_dataset, batch_size=1, shuffle=True, num_workers=args.num_workers, pin_memory=True
    )
    val_loader = DataLoader(
        val_dataset, batch_size=1, shuffle=False, num_workers=args.num_workers, pin_memory=True
    )

    model = OfflineFeatureMoE(
        feat_dim=args.feat_dim,
        num_classes=args.num_classes,
        num_experts=args.num_experts,
        hidden_dim=args.hidden_dim,
        adapter_heads=args.adapter_heads,
        adapter_dropout=args.adapter_dropout,
        top_k_tokens_per_expert=args.top_k_tokens_per_expert,
    ).to(device)

    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )

    best_val_acc = 0.0
    best_val_f1 = 0.0
    for epoch in range(1, args.epochs + 1):
        train_loss, train_acc, train_preds, train_labels = run_epoch(
            train_loader, model, optimizer, device, args.balance_loss_weight, train=True
        )
        val_loss, val_acc, val_preds, val_labels = run_epoch(
            val_loader, model, optimizer, device, args.balance_loss_weight, train=False
        )
        train_f1 = compute_f1(train_preds, train_labels, args.num_classes, args.average_f1, device)
        val_f1 = compute_f1(val_preds, val_labels, args.num_classes, args.average_f1, device)

        print(
            f"[Epoch {epoch:03d}] "
            f"train_loss={train_loss:.4f} train_acc={train_acc:.4f} train_f1={train_f1:.4f} "
            f"val_loss={val_loss:.4f} val_acc={val_acc:.4f} val_f1={val_f1:.4f}"
        )

        writer.add_scalar("train/loss", train_loss, epoch)
        writer.add_scalar("train/acc", train_acc, epoch)
        writer.add_scalar(f"train/f1_{args.average_f1}", train_f1, epoch)
        writer.add_scalar("val/loss", val_loss, epoch)
        writer.add_scalar("val/acc", val_acc, epoch)
        writer.add_scalar(f"val/f1_{args.average_f1}", val_f1, epoch)

        if args.use_wandb:
            wandb.log(
                {
                    "epoch": epoch,
                    "train_loss": train_loss,
                    "train_acc": train_acc,
                    f"train_f1_{args.average_f1}": train_f1,
                    "val_loss": val_loss,
                    "val_acc": val_acc,
                    f"val_f1_{args.average_f1}": val_f1,
                }
            )

        if val_acc >= best_val_acc:
            best_val_acc = val_acc
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best_moe_fgvc_by_acc.pt"))
        if val_f1 >= best_val_f1:
            best_val_f1 = val_f1
            torch.save(model.state_dict(), os.path.join(ckpt_dir, "best_moe_fgvc_by_f1.pt"))
        if epoch % args.save_every == 0:
            torch.save(model.state_dict(), os.path.join(ckpt_dir, f"epoch_{epoch:03d}.pt"))

    torch.save(model.state_dict(), os.path.join(ckpt_dir, "last.pt"))
    writer.close()
    if args.use_wandb:
        wandb.finish()
    print(f"Best validation accuracy: {best_val_acc:.4f}")
    print(f"Best validation {args.average_f1}-F1: {best_val_f1:.4f}")
    print(f"Experiment artifacts saved under: {exp_dir}")


if __name__ == "__main__":
    main()
