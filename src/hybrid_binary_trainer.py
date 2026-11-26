"""Hybrid binary ANFIS: compressed multimodal 16D features + 5 interpretable signals.

Run from fuzzyproj root:
  python -m src.hybrid_binary_trainer --mode train --epochs 60
  python -m src.hybrid_binary_trainer --mode evaluate --split validation

Expected 16D NPZ files are discovered in one of:
  features/HinglishMemeX/{split}/{split}_16d.npz
  features/HinglishMemeX/{split}/{split}_16d.npz (same path; documented for clarity)
  features/{split}_16d.npz

NPZ should contain X and ideally y, image_filenames (or filenames). The loader validates
row alignment against the CSV and the signal cache whenever filenames are available.
This script trains binary real-vs-fake only and does not evaluate the test set by default.
"""
from __future__ import annotations

import argparse
import csv
import os
import random
import re
from pathlib import Path

import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset

from .config import DEVICE

CLASS_NAMES = ["real", "fake", "satire", "partially true"]
SIGNAL_NAMES = [
    "text_ocr_overlap", "text_image_similarity", "ocr_image_similarity",
    "ocr_text_presence", "linguistic_style_risk",
]
BINARY_NAMES = ["real", "fake"]
SIGNAL_VERSION = 2


def seed_everything(seed: int = 42):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def get_root() -> Path:
    return Path(__file__).resolve().parent.parent


def atomic_torch_save(payload, path: Path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, tmp)
    os.replace(tmp, path)


def load_split_df(root: Path, split: str):
    folder = root / "dataset" / "HinglishMemeX" / split
    csv_path = folder / f"{split}.csv"
    if not csv_path.exists():
        candidates = list(folder.glob("*.csv"))
        if len(candidates) != 1:
            raise FileNotFoundError(f"Cannot identify CSV in {folder}: {candidates}")
        csv_path = candidates[0]
    df = pd.read_csv(csv_path).reset_index(drop=True)
    needed = {"label", "image_filename"}
    if not needed.issubset(df.columns):
        raise ValueError(f"{csv_path} missing columns {needed - set(df.columns)}")
    df["image_filename"] = df["image_filename"].astype(str)
    df["label"] = (df["label"].fillna("").astype(str).str.strip().str.lower()
                   .str.replace("_", " ", regex=False).replace({"partiallytrue": "partially true"}))
    unknown = sorted(set(df.label) - set(CLASS_NAMES))
    if unknown:
        raise ValueError(f"Unexpected labels in {split}: {unknown}")
    if df.image_filename.duplicated().any():
        raise ValueError(f"Duplicate filenames in {split} CSV")
    df["label_id"] = df.label.map({name: i for i, name in enumerate(CLASS_NAMES)}).astype(int)
    return df


def find_16d_path(root: Path, split: str) -> Path:
    candidates = [
        root / "features" / "HinglishMemeX" / split / f"{split}_16d.npz",
        root / "features" / f"{split}_16d.npz",
        root / "features" / "HinglishMemeX" / f"{split}_16d.npz",
    ]
    for path in candidates:
        if path.exists():
            return path
    tried = "\n".join(str(p) for p in candidates)
    raise FileNotFoundError(
        f"Could not find the {split} 16D NPZ. Tried:\n{tried}\n"
        "If the actual file is elsewhere, pass --features-dir or move/copy it to a supported path."
    )


def npz_to_names(arr):
    if arr is None:
        return None
    result = []
    for value in np.asarray(arr).tolist():
        if isinstance(value, bytes):
            value = value.decode("utf-8")
        result.append(str(value))
    return result


def load_16d(root: Path, split: str, df: pd.DataFrame, explicit_dir: str | None = None):
    if explicit_dir:
        path = Path(explicit_dir) / f"{split}_16d.npz"
        if not path.exists():
            raise FileNotFoundError(path)
    else:
        path = find_16d_path(root, split)
    with np.load(path, allow_pickle=True) as data:
        keys = set(data.files)
        x_key = "X" if "X" in keys else ("features" if "features" in keys else None)
        if x_key is None:
            raise ValueError(f"{path} must contain 'X' or 'features'; found {sorted(keys)}")
        X = np.asarray(data[x_key], dtype=np.float32)
        names_key = next((k for k in ("image_filenames", "filenames", "filename") if k in keys), None)
        names = npz_to_names(data[names_key]) if names_key else None
        y = np.asarray(data["y"]).reshape(-1) if "y" in keys else None
    if X.ndim != 2 or X.shape[1] != 16:
        raise ValueError(f"Expected 16D features in {path}, got shape {X.shape}")
    if len(X) != len(df):
        raise ValueError(f"16D rows ({len(X)}) != CSV rows ({len(df)}) for {split}: {path}")
    if not np.isfinite(X).all():
        raise ValueError(f"Non-finite values in {path}")
    if names is not None and names != df.image_filename.tolist():
        # If exact row order differs, reorder by filename instead of silently mismatching.
        if len(set(names)) != len(names) or set(names) != set(df.image_filename.tolist()):
            raise ValueError(f"16D filenames do not match CSV filenames for {split}")
        index = {name: i for i, name in enumerate(names)}
        order = [index[name] for name in df.image_filename.tolist()]
        X = X[order]
        names = [names[i] for i in order]
        print(f"[{split}] Reordered 16D features to match CSV filenames")
    if y is not None:
        if len(y) != len(df):
            raise ValueError(f"16D labels length mismatch in {path}")
        # Only validate labels if the NPZ labels appear to use the original 0..3 mapping.
        expected = df.label_id.to_numpy()
        if np.array_equal(np.unique(y), np.array([0, 1, 2, 3])) or np.array_equal(np.unique(y), np.unique(expected)):
            if names is None and not np.array_equal(y.astype(int), expected):
                raise ValueError(f"16D labels don't align with CSV labels for {split}; filenames absent to reorder safely")
    print(f"[{split}] Loaded 16D: {tuple(X.shape)} from {path}")
    return torch.from_numpy(X), path


def load_signals(root: Path, split: str, df: pd.DataFrame):
    path = root / "features" / f"{split}_interpretable_signals.pt"
    if not path.exists():
        raise FileNotFoundError(f"Missing {path}; generate the {split} signal cache first")
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("signal_version") != SIGNAL_VERSION:
        raise ValueError(f"Signal cache version mismatch: {path}")
    if data.get("signal_names") != SIGNAL_NAMES:
        raise ValueError(f"Signal names mismatch: {path}")
    if data.get("image_filenames") != df.image_filename.tolist():
        raise ValueError(f"Signal rows do not match {split} CSV order: {path}")
    expected_y = torch.tensor(df.label_id.tolist(), dtype=torch.long)
    if not torch.equal(data["labels"].long(), expected_y):
        raise ValueError(f"Signal labels do not match CSV labels: {path}")
    signals = data["signals"].float()
    if signals.shape != (len(df), len(SIGNAL_NAMES)):
        raise ValueError(f"Unexpected signal shape {tuple(signals.shape)}")
    if not torch.isfinite(signals).all() or (signals < 0).any() or (signals > 1).any():
        raise ValueError("Signals must be finite and in [0,1]")
    return signals


def load_binary_split(root: Path, split: str, features_dir: str | None = None):
    df = load_split_df(root, split)
    X16, _ = load_16d(root, split, df, features_dir)
    signals = load_signals(root, split, df)
    labels4 = torch.tensor(df.label_id.tolist(), dtype=torch.long)
    keep = (labels4 == 0) | (labels4 == 1)
    # Binary mapping: real=0, fake=1; discard satire/partially true.
    y = labels4[keep]
    x16 = X16[keep]
    sig = signals[keep]
    print(f"[{split}] Binary rows={len(y)} | real={(y == 0).sum().item()} "
          f"fake={(y == 1).sum().item()} | excluded={(~keep).sum().item()}")
    return x16, sig, y, df.loc[keep.numpy()].reset_index(drop=True)


class GaussianSugenoANFIS(nn.Module):
    """ANFIS-style layer with trainable Gaussian antecedents and first-order Sugeno consequents."""
    def __init__(self, input_dim: int, num_rules: int = 16, num_classes: int = 2, min_width: float = 0.04):
        super().__init__()
        self.input_dim = input_dim
        self.num_rules = num_rules
        self.num_classes = num_classes
        self.min_width = min_width
        self.centres = nn.Parameter(torch.rand(num_rules, input_dim) * 0.8 + 0.1)
        self.raw_widths = nn.Parameter(torch.full((num_rules, input_dim), -1.0))
        self.consequent_weights = nn.Parameter(torch.zeros(num_rules, input_dim, num_classes))
        self.consequent_bias = nn.Parameter(torch.zeros(num_rules, num_classes))
        nn.init.normal_(self.consequent_weights, mean=0.0, std=0.02)

    def forward(self, x, return_details=False):
        x = x.float().clamp(0.0, 1.0)
        widths = F.softplus(self.raw_widths) + self.min_width
        z = (x.unsqueeze(1) - self.centres.unsqueeze(0)) / widths.unsqueeze(0)
        membership = torch.exp(-0.5 * z.square()).clamp_min(1e-8)
        strengths = torch.softmax(torch.log(membership).sum(dim=-1), dim=-1)
        rule_logits = torch.einsum("bi,ric->brc", x, self.consequent_weights)
        rule_logits = rule_logits + self.consequent_bias.unsqueeze(0)
        logits = (strengths.unsqueeze(-1) * rule_logits).sum(dim=1)
        if return_details:
            return logits, {"memberships": membership, "rule_strengths": strengths,
                            "rule_centres": self.centres, "rule_widths": widths}
        return logits


class HybridANFIS(nn.Module):
    """Maps 16D latent vectors to bounded latent cues, combines them with 5 named signals, then ANFIS."""
    def __init__(self, vector_dim=16, signal_dim=5, latent_dim=4, num_rules=16, num_classes=2, dropout=0.15):
        super().__init__()
        self.vector_encoder = nn.Sequential(
            nn.Linear(vector_dim, 32),
            nn.LayerNorm(32),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(32, latent_dim),
            nn.Sigmoid(),
        )
        self.anfis = GaussianSugenoANFIS(latent_dim + signal_dim, num_rules, num_classes)
        self.latent_dim = latent_dim
        self.signal_dim = signal_dim

    def forward(self, x16, signals, return_details=False):
        latent = self.vector_encoder(x16.float())
        combined = torch.cat([latent, signals.float().clamp(0.0, 1.0)], dim=1)
        if return_details:
            logits, details = self.anfis(combined, return_details=True)
            details.update({"latent_features": latent, "combined_features": combined})
            return logits, details
        return self.anfis(combined)


def get_weights(y):
    counts = torch.bincount(y, minlength=2).float().clamp_min(1)
    # Inverse square-root weighting, normalized to mean 1.
    weights = counts.rsqrt()
    return (weights / weights.mean()).to(DEVICE)


def evaluate(model, x16, sig, y, criterion=None):
    model.eval()
    with torch.no_grad():
        logits = model(x16.to(DEVICE), sig.to(DEVICE))
        loss = float(criterion(logits, y.to(DEVICE)).item()) if criterion else float("nan")
        pred = logits.argmax(1).cpu().numpy()
    truth = y.cpu().numpy()
    return {
        "loss": loss,
        "accuracy": float(accuracy_score(truth, pred)),
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "pred": pred,
        "cm": confusion_matrix(truth, pred, labels=[0, 1]),
        "real_f1": float(f1_score(truth, pred, labels=[0], average="macro", zero_division=0)),
        "fake_f1": float(f1_score(truth, pred, labels=[1], average="macro", zero_division=0)),
    }


def write_history(rows, path):
    if not rows:
        return
    path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader()
        writer.writerows(rows)


def train(args):
    root = Path(args.root).resolve()
    seed_everything(args.seed)
    train16, train_sig, train_y, _ = load_binary_split(root, "train", args.features_dir)
    val16, val_sig, val_y, _ = load_binary_split(root, "validation", args.features_dir)

    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TensorDataset(train16, train_sig, train_y), batch_size=args.batch_size,
                        shuffle=True, generator=generator)
    model = HybridANFIS(latent_dim=args.latent_dim, num_rules=args.num_rules,
                        num_classes=2, dropout=args.dropout).to(DEVICE)
    criterion = nn.CrossEntropyLoss(weight=get_weights(train_y))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=0.5, patience=3)

    models = root / "models"
    outputs = root / "outputs"
    models.mkdir(parents=True, exist_ok=True)
    outputs.mkdir(parents=True, exist_ok=True)
    best_path = models / "anfis_hybrid_binary_best.pt"
    latest_path = models / "anfis_hybrid_binary_latest.pt"
    history_path = outputs / "anfis_hybrid_binary_history.csv"
    start_epoch, best_f1, stale, history = 1, -1.0, 0, []

    if args.resume and latest_path.exists():
        ck = torch.load(latest_path, map_location=DEVICE, weights_only=False)
        if ck.get("model_type") != "hybrid_binary_16d_plus_5signals_v1":
            raise ValueError("Resume checkpoint architecture mismatch")
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        start_epoch = int(ck["epoch"]) + 1
        best_f1 = float(ck["best_macro_f1"])
        stale = int(ck["stale_epochs"])
        history = list(ck.get("history", []))
        random.setstate(ck["python_rng_state"])
        np.random.set_state(ck["numpy_rng_state"])
        torch.set_rng_state(ck["torch_rng_state"].cpu())
        if torch.cuda.is_available() and ck.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng_state_all"])
        print(f"[resume] Continuing at epoch {start_epoch}")

    for epoch in range(start_epoch, args.epochs + 1):
        model.train()
        losses = []
        for bx16, bsig, by in loader:
            bx16, bsig, by = bx16.to(DEVICE), bsig.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx16, bsig)
            loss = criterion(logits, by)
            if not torch.isfinite(loss):
                raise RuntimeError("Non-finite training loss")
            loss.backward()
            torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step()
            losses.append(float(loss.item()))

        tr = evaluate(model, train16, train_sig, train_y, criterion)
        va = evaluate(model, val16, val_sig, val_y, criterion)
        scheduler.step(va["macro_f1"])
        row = {
            "epoch": epoch,
            "train_loss": float(np.mean(losses)),
            "train_accuracy": tr["accuracy"],
            "train_macro_f1": tr["macro_f1"],
            "val_loss": va["loss"],
            "val_accuracy": va["accuracy"],
            "val_macro_f1": va["macro_f1"],
            "val_real_f1": va["real_f1"],
            "val_fake_f1": va["fake_f1"],
            "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(f"Epoch {epoch:03d}/{args.epochs} | train loss={row['train_loss']:.4f} "
              f"train macro-F1={row['train_macro_f1']:.4f} | val loss={row['val_loss']:.4f} "
              f"val macro-F1={row['val_macro_f1']:.4f} "
              f"(real F1={row['val_real_f1']:.4f}, fake F1={row['val_fake_f1']:.4f})")

        improved = va["macro_f1"] > best_f1 + args.min_delta
        if improved:
            best_f1, stale = va["macro_f1"], 0
            atomic_torch_save({
                "model_type": "hybrid_binary_16d_plus_5signals_v1",
                "model_state_dict": model.state_dict(),
                "epoch": epoch, "best_macro_f1": best_f1,
                "args": vars(args), "signal_names": SIGNAL_NAMES,
                "class_names": BINARY_NAMES,
            }, best_path)
            print(f"  [best] {best_path.name}: macro-F1={best_f1:.4f}")
        else:
            stale += 1

        atomic_torch_save({
            "model_type": "hybrid_binary_16d_plus_5signals_v1",
            "model_state_dict": model.state_dict(),
            "optimizer_state_dict": optimizer.state_dict(),
            "scheduler_state_dict": scheduler.state_dict(),
            "epoch": epoch, "best_macro_f1": best_f1, "stale_epochs": stale,
            "history": history, "args": vars(args),
            "python_rng_state": random.getstate(),
            "numpy_rng_state": np.random.get_state(),
            "torch_rng_state": torch.get_rng_state(),
            "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
        }, latest_path)
        write_history(history, history_path)
        if stale >= args.patience:
            print(f"[early stop] No validation macro-F1 improvement for {args.patience} epochs")
            break

    best = torch.load(best_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    result = evaluate(model, val16, val_sig, val_y, criterion)
    print("\nBest hybrid binary validation report:")
    print(classification_report(val_y.numpy(), result["pred"], labels=[0, 1],
                               target_names=BINARY_NAMES, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted; real, fake):\n", result["cm"])
    print(f"Best epoch={best['epoch']}; best validation macro-F1={best['best_macro_f1']:.4f}")
    print("Checkpoint:", best_path)
    print("History:", history_path)


def evaluate_split(args):
    root = Path(args.root).resolve()
    ck_path = Path(args.checkpoint) if args.checkpoint else root / "models" / "anfis_hybrid_binary_best.pt"
    ck = torch.load(ck_path, map_location=DEVICE, weights_only=False)
    if ck.get("model_type") != "hybrid_binary_16d_plus_5signals_v1":
        raise ValueError("Not a compatible hybrid binary checkpoint")
    cfg = ck.get("args", {})
    model = HybridANFIS(latent_dim=int(cfg.get("latent_dim", 4)),
                        num_rules=int(cfg.get("num_rules", 16)), num_classes=2,
                        dropout=float(cfg.get("dropout", 0.15))).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    for split in args.splits:
        x16, sig, y, _ = load_binary_split(root, split, args.features_dir)
        result = evaluate(model, x16, sig, y)
        print(f"\n===== {split.upper()} =====")
        print(f"Accuracy: {result['accuracy']:.4f} | Macro-F1: {result['macro_f1']:.4f}")
        print(classification_report(y.numpy(), result["pred"], labels=[0, 1],
                                    target_names=BINARY_NAMES, zero_division=0))
        print("Confusion matrix (rows=true, columns=predicted; real, fake):\n", result["cm"])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["train", "evaluate"], required=True)
    p.add_argument("--root", default=str(get_root()))
    p.add_argument("--features-dir", default=None,
                   help="Optional directory containing {split}_16d.npz files")
    p.add_argument("--splits", nargs="+", choices=["train", "validation", "test"], default=["validation"])
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--latent-dim", type=int, default=4,
                   help="Learned bounded latent features derived from the 16D vector")
    p.add_argument("--num-rules", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.15)
    p.add_argument("--lr", type=float, default=5e-4)
    p.add_argument("--weight-decay", type=float, default=1e-3)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode == "train":
        train(args)
    else:
        evaluate_split(args)


if __name__ == "__main__":
    main()
