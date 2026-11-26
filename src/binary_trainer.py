"""Binary ANFIS experiment: real vs fake only.

Run from project root after copying this file into src/:
  python -m src.binary_trainer --mode train --epochs 60
  python -m src.binary_trainer --mode evaluate --split validation

This reuses the existing five-signal caches, excludes satire and partially true,
and writes binary-specific checkpoints/history so the four-class run is preserved.
"""
from __future__ import annotations
import argparse, csv, os, random
from pathlib import Path

import numpy as np
import torch
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .config import DEVICE
from .trainable_model import MultimodalFuzzyModel, SIGNAL_NAMES
from .trainer import load_signal_dataset, get_root, seed_everything

BINARY_NAMES = ["real", "fake"]
BINARY_IDS = [0, 1]  # Original class order: real=0, fake=1, satire=2, partially true=3


def atomic_torch_save(payload, path):
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_binary_split(root, split):
    x, y, df = load_signal_dataset(root, split)
    mask = y < 2
    x_bin = x[mask]
    y_bin = y[mask]
    df_bin = df.loc[mask.numpy()].reset_index(drop=True)
    if len(y_bin) == 0:
        raise ValueError(f"No real/fake examples remain in {split}.")
    counts = torch.bincount(y_bin, minlength=2)
    if (counts == 0).any():
        raise ValueError(f"{split} must contain both real and fake; counts={counts.tolist()}")
    print(f"[{split}] Binary rows={len(y_bin)} | real={int(counts[0])} fake={int(counts[1])} "
          f"| excluded={len(y)-len(y_bin)}")
    return x_bin, y_bin, df_bin


def binary_class_weights(labels):
    counts = torch.bincount(labels, minlength=2).float()
    weights = counts.clamp_min(1).rsqrt()
    return (weights / weights.mean()).to(DEVICE)


def evaluate_model(model, x, y, criterion=None):
    model.eval()
    with torch.no_grad():
        logits = model(x.to(DEVICE))
        loss = float(criterion(logits, y.to(DEVICE)).item()) if criterion else float("nan")
        pred = logits.argmax(1).cpu().numpy()
    truth = y.numpy()
    return {
        "loss": loss,
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, labels=[0, 1], average="macro", zero_division=0)),
        "pred": pred,
        "cm": confusion_matrix(truth, pred, labels=[0, 1]),
    }


def save_history(rows, path):
    if not rows:
        return
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train(args):
    root = Path(args.root).resolve()
    train_x, train_y, _ = load_binary_split(root, "train")
    val_x, val_y, _ = load_binary_split(root, "validation")

    seed_everything(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size,
                        shuffle=True, generator=generator)

    model = MultimodalFuzzyModel(len(SIGNAL_NAMES), args.num_rules, num_classes=2).to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss(weight=binary_class_weights(train_y))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    models = root / "models"
    outputs = root / "outputs"
    models.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    best_path = models / "anfis_binary_best.pt"
    latest_path = models / "anfis_binary_latest.pt"
    history_path = outputs / "anfis_binary_history.csv"
    best_f1, stale, history = -1.0, 0, []

    for epoch in range(1, args.epochs + 1):
        model.train()
        batch_losses = []
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx)
            loss = criterion(logits, by)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            batch_losses.append(float(loss.item()))

        tr = evaluate_model(model, train_x, train_y, criterion)
        va = evaluate_model(model, val_x, val_y, criterion)
        scheduler.step(va["macro_f1"])
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(batch_losses)),
            "train_accuracy": tr["accuracy"],
            "train_macro_f1": tr["macro_f1"],
            "val_loss": va["loss"],
            "val_accuracy": va["accuracy"],
            "val_macro_f1": va["macro_f1"],
            "val_real_f1": float(f1_score(val_y.numpy(), va["pred"], labels=[0], average="macro", zero_division=0)),
            "val_fake_f1": float(f1_score(val_y.numpy(), va["pred"], labels=[1], average="macro", zero_division=0)),
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | train loss={row['train_loss']:.4f} "
            f"train macro-F1={row['train_macro_f1']:.4f} | val loss={row['val_loss']:.4f} "
            f"val macro-F1={row['val_macro_f1']:.4f} "
            f"(real F1={row['val_real_f1']:.4f}, fake F1={row['val_fake_f1']:.4f})"
        )

        if va["macro_f1"] > best_f1 + args.min_delta:
            best_f1, stale = va["macro_f1"], 0
            atomic_torch_save({
                "task": "binary_real_fake",
                "signal_version": 2,
                "signal_names": SIGNAL_NAMES,
                "class_names": BINARY_NAMES,
                "model_state_dict": model.state_dict(),
                "epoch": epoch,
                "best_macro_f1": best_f1,
                "args": vars(args),
            }, best_path)
            print(f"  [best] {best_path.name}: macro-F1={best_f1:.4f}")
        else:
            stale += 1

        atomic_torch_save({
            "task": "binary_real_fake",
            "signal_version": 2,
            "signal_names": SIGNAL_NAMES,
            "class_names": BINARY_NAMES,
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch,
            "best_macro_f1": best_f1,
            "stale_epochs": stale,
            "history": history,
            "args": vars(args),
        }, latest_path)
        save_history(history, history_path)

        if stale >= args.patience:
            print(f"[early stop] No validation macro-F1 improvement for {args.patience} epochs.")
            break

    best = torch.load(best_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    result = evaluate_model(model, val_x, val_y, criterion)
    print("\nBest binary validation report:")
    print(classification_report(
        val_y.numpy(), result["pred"], labels=[0, 1],
        target_names=BINARY_NAMES, zero_division=0
    ))
    print("Confusion matrix (rows=true, columns=predicted; order=real, fake):\n", result["cm"])
    print(f"Best epoch={best['epoch']}; best validation macro-F1={best['best_macro_f1']:.4f}")
    print(f"History: {history_path}")
    print(f"Best checkpoint: {best_path}")


def evaluate(args):
    root = Path(args.root).resolve()
    ck_path = Path(args.checkpoint) if args.checkpoint else root / "models" / "anfis_binary_best.pt"
    ck = torch.load(ck_path, map_location=DEVICE, weights_only=False)
    if ck.get("task") != "binary_real_fake" or ck.get("signal_names") != SIGNAL_NAMES:
        raise ValueError("Checkpoint is not a compatible binary real/fake ANFIS model.")
    model = MultimodalFuzzyModel(
        len(SIGNAL_NAMES), int(ck.get("args", {}).get("num_rules", args.num_rules)), num_classes=2
    ).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    x, y, _ = load_binary_split(root, args.split)
    result = evaluate_model(model, x, y)
    print(f"\n===== {args.split.upper()} BINARY EVALUATION =====")
    print(f"Accuracy: {result['accuracy']:.4f}\nMacro-F1: {result['macro_f1']:.4f}")
    print(classification_report(y.numpy(), result["pred"], labels=[0, 1],
                                target_names=BINARY_NAMES, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; order=real, fake):\n", result["cm"])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["train", "evaluate"], required=True)
    p.add_argument("--root", default=str(get_root()))
    p.add_argument("--split", choices=["validation", "test"], default="validation")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-rules", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--checkpoint", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
