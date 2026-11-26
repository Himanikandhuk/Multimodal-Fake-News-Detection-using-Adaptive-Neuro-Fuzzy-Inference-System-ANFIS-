"""
Hybrid multimodal binary neuro-fuzzy trainer: original 2048-D fusion + 5 signals.

Input caches expected under <project_root>/features:
  train_features.pt, validation_features.pt
  train_interpretable_signals.pt, validation_interpretable_signals.pt

Embedding concatenation order:
  text_features (768) + image_features (512) + ocr_features (768) = 2048

This experiment uses ALL 2048 raw fused features as input to a trainable
dimensionality-reduction network (not PCA), then concatenates the 5
interpretable signals. A compact differentiable Sugeno-style fuzzy layer
operates on the resulting 21-D representation. This avoids constructing a
full grid of fuzzy rules over 2053 raw inputs, which would be intractable.

Only binary labels "real" and "fake" are used; satire and partially true are
excluded to match the existing binary experiments. Validation is used for
early stopping/model selection. The test split is deliberately not loaded.
"""

from __future__ import annotations

import argparse
import copy
import csv
import random
from pathlib import Path
from typing import Any

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, TensorDataset
from sklearn.preprocessing import StandardScaler


CLASS_NAMES = ["real", "fake", "satire", "partially true"]
SIGNAL_NAMES = [
    "text_ocr_overlap",
    "text_image_similarity",
    "ocr_image_similarity",
    "ocr_text_presence",
    "linguistic_style_risk",
]


def set_seed(seed: int) -> None:
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def load_pt(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required cache not found: {path}")
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict):
        raise ValueError(f"Expected a dictionary cache in {path}")
    return data


def to_numpy(x: Any) -> np.ndarray:
    if isinstance(x, torch.Tensor):
        return x.detach().cpu().numpy()
    return np.asarray(x)


def filenames_from(data: dict[str, Any], path: Path) -> list[str]:
    for key in ("image_filenames", "filenames", "image_filename"):
        if key in data:
            return [str(x) for x in list(data[key])]
    raise KeyError(f"No image filename list found in {path}")


def labels_from(data: dict[str, Any], path: Path) -> np.ndarray:
    if "labels" not in data:
        raise KeyError(f"No labels found in {path}")
    labels = to_numpy(data["labels"]).reshape(-1)
    return labels


def encode_labels(raw_labels: np.ndarray, class_names: list[str]) -> np.ndarray:
    # Accept either integer labels or textual labels.
    result = []
    for value in raw_labels:
        if isinstance(value, (bytes, np.bytes_)):
            value = value.decode("utf-8")
        if isinstance(value, (str, np.str_)):
            label = str(value).strip().lower()
            if label not in class_names:
                raise ValueError(f"Unexpected label {label!r}; class_names={class_names}")
            result.append(class_names.index(label))
        else:
            result.append(int(value))
    return np.asarray(result, dtype=np.int64)


def build_fused(data: dict[str, Any], path: Path) -> np.ndarray:
    required = ("text_features", "image_features", "ocr_features")
    missing = [key for key in required if key not in data]
    if missing:
        raise KeyError(f"{path} missing feature keys: {missing}")
    text = to_numpy(data["text_features"]).astype(np.float32)
    image = to_numpy(data["image_features"]).astype(np.float32)
    ocr = to_numpy(data["ocr_features"]).astype(np.float32)
    n = len(text)
    if text.ndim != 2 or image.ndim != 2 or ocr.ndim != 2:
        raise ValueError(f"Feature arrays must be 2-D in {path}")
    if not (len(image) == len(ocr) == n):
        raise ValueError(f"Feature row count mismatch in {path}")
    fused = np.concatenate([text, image, ocr], axis=1)
    if fused.shape[1] != 2048:
        raise ValueError(
            f"Expected 2048 fused dimensions (768+512+768), got {fused.shape[1]} in {path}"
        )
    if not np.isfinite(fused).all():
        raise ValueError(f"NaN/Inf found in fused features: {path}")
    return fused


def align_signals(
    feature_data: dict[str, Any],
    signal_data: dict[str, Any],
    feature_path: Path,
    signal_path: Path,
) -> np.ndarray:
    feature_names = filenames_from(feature_data, feature_path)
    signal_names = filenames_from(signal_data, signal_path)
    if feature_names == signal_names:
        signals = to_numpy(signal_data["signals"]).astype(np.float32)
    else:
        lookup = {name: i for i, name in enumerate(signal_names)}
        missing = [name for name in feature_names if name not in lookup]
        if missing:
            raise ValueError(
                f"Could not align {len(missing)} signal rows; examples: {missing[:3]}"
            )
        sig_arr = to_numpy(signal_data["signals"]).astype(np.float32)
        signals = sig_arr[[lookup[name] for name in feature_names]]
    if signals.shape != (len(feature_names), 5):
        raise ValueError(f"Expected signals shape ({len(feature_names)}, 5), got {signals.shape}")
    if not np.isfinite(signals).all():
        raise ValueError(f"NaN/Inf found in signal cache: {signal_path}")
    return signals


def load_split(root: Path, split: str) -> tuple[np.ndarray, np.ndarray, np.ndarray, list[str]]:
    feat_path = root / "features" / f"{split}_features.pt"
    sig_path = root / "features" / f"{split}_interpretable_signals.pt"
    feat_data = load_pt(feat_path)
    sig_data = load_pt(sig_path)

    x = build_fused(feat_data, feat_path)
    signals = align_signals(feat_data, sig_data, feat_path, sig_path)
    class_names = list(feat_data.get("class_names", CLASS_NAMES))
    raw_labels = labels_from(feat_data, feat_path)
    y_all = encode_labels(raw_labels, class_names)

    if len(x) != len(signals) or len(x) != len(y_all):
        raise ValueError(f"Feature/signal/label row mismatch in {split}")

    # Binary task only: 0=real, 1=fake. Ignore satire and partially true.
    real_id = class_names.index("real")
    fake_id = class_names.index("fake")
    keep = np.isin(y_all, [real_id, fake_id])
    y = (y_all[keep] == fake_id).astype(np.int64)
    filenames = filenames_from(feat_data, feat_path)
    x, signals = x[keep], signals[keep]
    filenames = [name for name, use in zip(filenames, keep) if use]
    print(
        f"[{split}] 2048D={x.shape} signals={signals.shape} "
        f"binary rows={len(y)} real={(y == 0).sum()} fake={(y == 1).sum()} "
        f"excluded={(~keep).sum()}"
    )
    return x, signals, y, filenames


class HybridNeuroFuzzy(nn.Module):
    """
    Trainable reduction + compact Sugeno-style fuzzy mixture.

    2048-D fused embeddings -> learned 16-D representation
    16-D representation + 5 signals -> 21-D fuzzy input
    Each fuzzy rule has an RBF-like antecedent and linear Sugeno consequent.
    """

    def __init__(
        self, input_dim: int = 2048, latent_dim: int = 16, n_rules: int = 12,
        hidden1: int = 256, hidden2: int = 64, dropout: float = 0.35,
    ):
        super().__init__()
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, hidden1),
            nn.LayerNorm(hidden1),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden1, hidden2),
            nn.LayerNorm(hidden2),
            nn.GELU(),
            nn.Dropout(dropout),
            nn.Linear(hidden2, latent_dim),
        )
        fuzzy_dim = latent_dim + 5
        self.centers = nn.Parameter(torch.empty(n_rules, fuzzy_dim))
        nn.init.normal_(self.centers, mean=0.0, std=0.35)
        self.log_width = nn.Parameter(torch.zeros(n_rules, fuzzy_dim))
        self.consequents = nn.Parameter(torch.zeros(n_rules, fuzzy_dim + 1))
        nn.init.xavier_uniform_(self.consequents)

    def forward(self, fused: torch.Tensor, signals: torch.Tensor) -> torch.Tensor:
        latent = self.encoder(fused)
        fuzzy_x = torch.cat([latent, signals], dim=1)
        widths = torch.exp(self.log_width).clamp(0.15, 5.0)
        standardized = (fuzzy_x[:, None, :] - self.centers[None, :, :]) / widths[None, :, :]
        # Log firing strengths are numerically stable versus multiplying 21 memberships.
        log_firing = -0.5 * torch.sum(standardized.square(), dim=2)
        rule_weights = torch.softmax(log_firing, dim=1)
        consequent_input = torch.cat(
            [fuzzy_x, torch.ones((len(fuzzy_x), 1), device=fuzzy_x.device, dtype=fuzzy_x.dtype)],
            dim=1,
        )
        rule_outputs = torch.einsum("bd,rd->br", consequent_input, self.consequents)
        logits = torch.sum(rule_weights * rule_outputs, dim=1)
        return logits


def binary_metrics(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, float]:
    tp_real = int(((y_true == 0) & (y_pred == 0)).sum())
    fn_real = int(((y_true == 0) & (y_pred == 1)).sum())
    fp_real = int(((y_true == 1) & (y_pred == 0)).sum())
    tp_fake = int(((y_true == 1) & (y_pred == 1)).sum())
    fn_fake = fp_real
    fp_fake = fn_real

    def prf(tp: int, fp: int, fn: int) -> tuple[float, float, float]:
        p = tp / (tp + fp) if tp + fp else 0.0
        r = tp / (tp + fn) if tp + fn else 0.0
        f = 2 * p * r / (p + r) if p + r else 0.0
        return p, r, f

    rp, rr, rf = prf(tp_real, fp_real, fn_real)
    fp, fr, ff = prf(tp_fake, fp_fake, fn_fake)
    return {
        "accuracy": float((y_true == y_pred).mean()),
        "macro_f1": (rf + ff) / 2,
        "real_precision": rp, "real_recall": rr, "real_f1": rf,
        "fake_precision": fp, "fake_recall": fr, "fake_f1": ff,
        "tn_real": float(tp_real), "real_as_fake": float(fn_real),
        "fake_as_real": float(fn_fake), "tp_fake": float(tp_fake),
    }


def run_epoch(
    model: nn.Module,
    loader: DataLoader,
    optimizer: torch.optim.Optimizer | None,
    device: torch.device,
    pos_weight: torch.Tensor,
) -> tuple[float, dict[str, float]]:
    training = optimizer is not None
    model.train(training)
    total_loss, total_n = 0.0, 0
    ys, preds = [], []
    for fused, signals, labels in loader:
        fused, signals, labels = fused.to(device), signals.to(device), labels.to(device)
        if training:
            optimizer.zero_grad(set_to_none=True)
        with torch.set_grad_enabled(training):
            logits = model(fused, signals)
            loss = nn.functional.binary_cross_entropy_with_logits(
                logits, labels.float(), pos_weight=pos_weight
            )
            if training:
                loss.backward()
                nn.utils.clip_grad_norm_(model.parameters(), 2.0)
                optimizer.step()
        n = len(labels)
        total_loss += float(loss.detach()) * n
        total_n += n
        ys.extend(labels.detach().cpu().numpy().astype(int).tolist())
        preds.extend((torch.sigmoid(logits).detach().cpu().numpy() >= 0.5).astype(int).tolist())
    return total_loss / max(total_n, 1), binary_metrics(np.asarray(ys), np.asarray(preds))


def main() -> None:
    parser = argparse.ArgumentParser()
    parser.add_argument("--root", type=str, default="/content/drive/MyDrive/fuzzyproj")
    parser.add_argument("--epochs", type=int, default=60)
    parser.add_argument("--batch-size", type=int, default=64)
    parser.add_argument("--lr", type=float, default=3e-4)
    parser.add_argument("--weight-decay", type=float, default=1e-4)
    parser.add_argument("--patience", type=int, default=10)
    parser.add_argument("--latent-dim", type=int, default=16)
    parser.add_argument("--rules", type=int, default=12)
    parser.add_argument("--hidden1", type=int, default=256)
    parser.add_argument("--hidden2", type=int, default=64)
    parser.add_argument("--dropout", type=float, default=0.35)
    parser.add_argument("--run-name", type=str, default="reg035_wd001")
    parser.add_argument("--seed", type=int, default=42)
    parser.add_argument("--cpu", action="store_true")
    args = parser.parse_args()

    set_seed(args.seed)
    root = Path(args.root)
    out_dir = root / "models"
    history_dir = root / "outputs"
    out_dir.mkdir(parents=True, exist_ok=True)
    history_dir.mkdir(parents=True, exist_ok=True)

    x_train, s_train, y_train, names_train = load_split(root, "train")
    x_val, s_val, y_val, names_val = load_split(root, "validation")

    # Normalize each of the 2048 raw dimensions using TRAINING data only.
    # Fit after binary filtering; validation is transformed, never refit.
    scaler = StandardScaler()
    x_train = scaler.fit_transform(x_train).astype(np.float32)
    x_val = scaler.transform(x_val).astype(np.float32)

    # Keep signal values on their natural interpretable scale. The trainable
    # fuzzy layer learns widths for the 5 signal dimensions.
    device = torch.device(
        "cpu" if args.cpu or not torch.cuda.is_available() else "cuda"
    )
    print(f"Device: {device}")
    print(f"Architecture: 2048 -> {args.hidden1} -> {args.hidden2} -> {args.latent_dim}; "
          f"dropout={args.dropout:.2f}; weight_decay={args.weight_decay:g}; "
          f"{args.latent_dim + 5}D fuzzy input; {args.rules} rules; run={args.run_name}")

    train_ds = TensorDataset(
        torch.from_numpy(x_train), torch.from_numpy(s_train),
        torch.from_numpy(y_train.astype(np.float32))
    )
    val_ds = TensorDataset(
        torch.from_numpy(x_val), torch.from_numpy(s_val),
        torch.from_numpy(y_val.astype(np.float32))
    )
    train_loader = DataLoader(train_ds, batch_size=args.batch_size, shuffle=True)
    val_loader = DataLoader(val_ds, batch_size=args.batch_size, shuffle=False)

    # Mild class weighting, derived only from the training labels.
    n_pos = max(int((y_train == 1).sum()), 1)
    n_neg = max(int((y_train == 0).sum()), 1)
    pos_weight = torch.tensor([n_neg / n_pos], dtype=torch.float32, device=device)

    model = HybridNeuroFuzzy(
        latent_dim=args.latent_dim, n_rules=args.rules,
        hidden1=args.hidden1, hidden2=args.hidden2, dropout=args.dropout,
    ).to(device)
    optimizer = torch.optim.AdamW(
        model.parameters(), lr=args.lr, weight_decay=args.weight_decay
    )
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer, mode="max", factor=0.5, patience=3
    )

    best_f1 = -1.0
    best_epoch = 0
    no_improve = 0
    best_state = None
    history: list[dict[str, float]] = []

    run_name = "".join(ch if ch.isalnum() or ch in "-_" else "_" for ch in args.run_name)
    best_path = out_dir / f"anfis_hybrid_2048_binary_{run_name}_best.pt"
    latest_path = out_dir / f"anfis_hybrid_2048_binary_{run_name}_latest.pt"
    scaler_path = out_dir / f"anfis_hybrid_2048_binary_{run_name}_scaler.npz"
    history_path = history_dir / f"anfis_hybrid_2048_binary_{run_name}_history.csv"

    for epoch in range(1, args.epochs + 1):
        train_loss, train_m = run_epoch(model, train_loader, optimizer, device, pos_weight)
        val_loss, val_m = run_epoch(model, val_loader, None, device, pos_weight)
        scheduler.step(val_m["macro_f1"])

        row = {
            "epoch": epoch, "train_loss": train_loss, "val_loss": val_loss,
            **{f"train_{k}": v for k, v in train_m.items()},
            **{f"val_{k}": v for k, v in val_m.items()},
            "lr": float(optimizer.param_groups[0]["lr"]),
        }
        history.append(row)
        print(
            f"Epoch {epoch:03d}/{args.epochs} | "
            f"train loss={train_loss:.4f} macro-F1={train_m['macro_f1']:.4f} "
            f"(fake F1={train_m['fake_f1']:.4f}) | "
            f"val loss={val_loss:.4f} macro-F1={val_m['macro_f1']:.4f} "
            f"(real F1={val_m['real_f1']:.4f}, fake F1={val_m['fake_f1']:.4f}, "
            f"fake recall={val_m['fake_recall']:.4f})"
        )

        checkpoint = {
            "model_state_dict": model.state_dict(),
            "model_config": {
                "input_dim": 2048, "latent_dim": args.latent_dim,
                "hidden1": args.hidden1, "hidden2": args.hidden2,
                "dropout": args.dropout, "weight_decay": args.weight_decay,
                "n_rules": args.rules, "signal_names": SIGNAL_NAMES,
                "class_names": ["real", "fake"],
                "architecture": "trainable 2048D encoder + compact Sugeno-style fuzzy layer",
            },
            "epoch": epoch, "val_macro_f1": val_m["macro_f1"],
            "val_metrics": val_m, "seed": args.seed,
        }
        torch.save(checkpoint, latest_path)

        if val_m["macro_f1"] > best_f1 + 1e-6:
            best_f1 = val_m["macro_f1"]
            best_epoch = epoch
            no_improve = 0
            best_state = copy.deepcopy(model.state_dict())
            torch.save(checkpoint, best_path)
            print(f"  [best] saved {best_path.name}: macro-F1={best_f1:.4f}")
        else:
            no_improve += 1
        if no_improve >= args.patience:
            print(f"[early stop] No validation macro-F1 improvement for {args.patience} epochs")
            break

    # Save the train-fitted scaler parameters without pickling sklearn objects.
    np.savez_compressed(
        scaler_path,
        mean_=scaler.mean_.astype(np.float32),
        scale_=scaler.scale_.astype(np.float32),
        var_=scaler.var_.astype(np.float32),
    )

    if best_state is not None:
        model.load_state_dict(best_state)
        _, best_val_metrics = run_epoch(model, val_loader, None, device, pos_weight)
        print("\nBest 2048D + 5-signal hybrid validation results")
        print(f"Best epoch={best_epoch}; macro-F1={best_f1:.4f}")
        print(f"Accuracy={best_val_metrics['accuracy']:.4f}")
        print(f"Real: precision={best_val_metrics['real_precision']:.4f}, "
              f"recall={best_val_metrics['real_recall']:.4f}, F1={best_val_metrics['real_f1']:.4f}")
        print(f"Fake: precision={best_val_metrics['fake_precision']:.4f}, "
              f"recall={best_val_metrics['fake_recall']:.4f}, F1={best_val_metrics['fake_f1']:.4f}")
        print(
            "Confusion matrix [[real->real, real->fake], [fake->real, fake->fake]]: "
            f"[[{int(best_val_metrics['tn_real'])}, {int(best_val_metrics['real_as_fake'])}], "
            f"[{int(best_val_metrics['fake_as_real'])}, {int(best_val_metrics['tp_fake'])}]]"
        )

    with history_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(history[0].keys()))
        writer.writeheader()
        writer.writerows(history)

    print("\nSaved:")
    print(f"  Best checkpoint: {best_path}")
    print(f"  Latest checkpoint: {latest_path}")
    print(f"  Training scaler: {scaler_path}")
    print(f"  History: {history_path}")
    print("Test split was not loaded or evaluated.")


if __name__ == "__main__":
    main()
