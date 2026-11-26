
"""
End-to-end resumable training for the multimodal learned-reduction + ANFIS model.

Pipeline:
    text -> frozen XLM-R -> 768 -> MLP -> 16
    image -> frozen CLIP -> 512 -> MLP -> 16
    OCR text -> frozen XLM-R -> 768 -> MLP -> 16
    48-D -> sparse ANFIS -> 4 classes

No 2048-D feature cache is written.

Checkpoints are saved periodically and contain:
    model, optimizer, scheduler, epoch, batch, best validation loss,
    history, RNG states.

Training can be resumed after a Colab disconnect.
"""

from __future__ import annotations

import argparse
import csv
import json
import math
import os
import random
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn as nn
from sklearn.metrics import accuracy_score, f1_score, precision_score, recall_score
from torch.utils.data import DataLoader

from .config import DEVICE
from .dataset_adapter import HinglishMemeDataset, LABELS
from .feature_extractor import MultimodalFeatureExtractor
from .ocr_training import OptimizedTrainingOCR
from .trainable_model import MultimodalFuzzyModel


def seed_everything(seed):
    random.seed(seed)
    np.random.seed(seed)
    torch.manual_seed(seed)
    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(seed)


def atomic_torch_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    torch.save(obj, tmp)
    os.replace(tmp, path)


def atomic_json_save(obj, path):
    path = Path(path)
    tmp = path.with_suffix(path.suffix + ".tmp")
    tmp.write_text(json.dumps(obj, indent=2), encoding="utf-8")
    os.replace(tmp, path)


def make_class_weights(dataset, mode="inverse_sqrt"):
    counts = np.bincount(
        dataset.df["label_id"].to_numpy(),
        minlength=len(LABELS)
    ).astype(np.float64)

    if mode == "none":
        return None

    if mode == "inverse":
        weights = counts.sum() / (len(LABELS) * np.maximum(counts, 1))
    elif mode == "inverse_sqrt":
        weights = 1.0 / np.sqrt(np.maximum(counts, 1))
        weights = weights / weights.mean()
    else:
        raise ValueError(mode)

    return torch.tensor(weights, dtype=torch.float32, device=DEVICE)


def collate_fn(batch):
    return batch


def extract_batch_features(extractor, batch):
    """
    Extracts frozen representations one sample at a time.

    We deliberately do not concatenate or save 2048-D features.
    Returned tensors are immediately consumed by the trainable model.
    """
    text_features = []
    image_features = []
    ocr_features = []

    for item in batch:
        result = extractor.extract(
            item["text"],
            item["image_path"],
        )
        text_features.append(result["text_features"])
        image_features.append(result["image_features"])
        ocr_features.append(result["ocr_features"])

    text = torch.stack(text_features).to(DEVICE).float()
    image = torch.stack(image_features).to(DEVICE).float()
    ocr = torch.stack(ocr_features).to(DEVICE).float()
    labels = torch.tensor(
        [item["label"] for item in batch],
        dtype=torch.long,
        device=DEVICE,
    )

    return text, image, ocr, labels


def run_validation(model, extractor, loader, criterion):
    model.eval()
    total_loss = 0.0
    total_n = 0
    y_true, y_pred = [], []

    with torch.no_grad():
        for batch in loader:
            text, image, ocr, labels = extract_batch_features(
                extractor, batch
            )
            logits = model(text, image, ocr)
            loss = criterion(logits, labels)

            n = labels.size(0)
            total_loss += loss.item() * n
            total_n += n

            y_true.extend(labels.cpu().tolist())
            y_pred.extend(logits.argmax(dim=1).cpu().tolist())

    return {
        "loss": total_loss / max(total_n, 1),
        "accuracy": accuracy_score(y_true, y_pred),
        "macro_f1": f1_score(
            y_true, y_pred, labels=list(range(len(LABELS))),
            average="macro", zero_division=0
        ),
        "weighted_f1": f1_score(
            y_true, y_pred, average="weighted", zero_division=0
        ),
        "macro_precision": precision_score(
            y_true, y_pred, labels=list(range(len(LABELS))),
            average="macro", zero_division=0
        ),
        "macro_recall": recall_score(
            y_true, y_pred, labels=list(range(len(LABELS))),
            average="macro", zero_division=0
        ),
    }


def save_history(history, path):
    path = Path(path)
    if not history:
        return
    keys = sorted({k for row in history for k in row.keys()})
    tmp = path.with_suffix(".tmp")
    with tmp.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=keys)
        writer.writeheader()
        writer.writerows(history)
    os.replace(tmp, path)


def save_checkpoint(
    path,
    model,
    optimizer,
    scheduler,
    epoch,
    batch_in_epoch,
    global_step,
    best_val_loss,
    history,
    args,
):
    state = {
        "model": model.state_dict(),
        "optimizer": optimizer.state_dict(),
        "scheduler": scheduler.state_dict() if scheduler else None,
        "epoch": epoch,
        "batch_in_epoch": batch_in_epoch,
        "global_step": global_step,
        "best_val_loss": best_val_loss,
        "history": history,
        "args": vars(args),
        "rng_python": random.getstate(),
        "rng_numpy": np.random.get_state(),
        "rng_torch": torch.get_rng_state(),
    }
    if torch.cuda.is_available():
        state["rng_cuda"] = torch.cuda.get_rng_state_all()

    atomic_torch_save(state, path)


def load_checkpoint(path, model, optimizer, scheduler):
    ckpt = torch.load(path, map_location=DEVICE)

    model.load_state_dict(ckpt["model"])
    optimizer.load_state_dict(ckpt["optimizer"])

    if scheduler is not None and ckpt.get("scheduler") is not None:
        scheduler.load_state_dict(ckpt["scheduler"])

    try:
        random.setstate(ckpt["rng_python"])
        np.random.set_state(ckpt["rng_numpy"])
        torch.set_rng_state(ckpt["rng_torch"])
        if torch.cuda.is_available() and "rng_cuda" in ckpt:
            torch.cuda.set_rng_state_all(ckpt["rng_cuda"])
    except Exception:
        print("Warning: RNG state could not be fully restored.")

    return ckpt


def main(args):
    seed_everything(args.seed)

    project_root = Path(args.project_root)
    model_dir = project_root / "models"
    output_dir = project_root / "outputs"
    model_dir.mkdir(parents=True, exist_ok=True)
    output_dir.mkdir(parents=True, exist_ok=True)

    train_dir = project_root / "dataset" / "HinglishMemeX" / "train"
    val_dir = project_root / "dataset" / "HinglishMemeX" / "validation"

    train_ds = HinglishMemeDataset(train_dir)
    val_ds = HinglishMemeDataset(val_dir)

    print(f"Train samples: {len(train_ds)}")
    print(f"Validation samples: {len(val_ds)}")
    print(f"Device: {DEVICE}")
    print(f"Labels: {LABELS}")

    train_loader = DataLoader(
        train_ds,
        batch_size=args.batch_size,
        shuffle=True,
        num_workers=0,
        collate_fn=collate_fn,
    )

    val_loader = DataLoader(
        val_ds,
        batch_size=args.batch_size,
        shuffle=False,
        num_workers=0,
        collate_fn=collate_fn,
    )

    # Optimized OCR: English first, multilingual only when needed.
    ocr = OptimizedTrainingOCR(
        confidence_threshold=args.ocr_confidence,
        script_threshold=args.ocr_script,
    )

    extractor = MultimodalFeatureExtractor(ocr=ocr)

    model = MultimodalFuzzyModel(
        reduced_dim=args.reduced_dim,
        hidden_dim=args.hidden_dim,
        num_classes=len(LABELS),
        num_rules=args.num_rules,
        dropout=args.dropout,
    ).to(DEVICE)

    class_weights = make_class_weights(
        train_ds,
        mode=args.class_weight_mode
    )
    if class_weights is not None:
        print("Class weights:", class_weights.detach().cpu().numpy())

    criterion = nn.CrossEntropyLoss(weight=class_weights)

    optimizer = torch.optim.AdamW(
        model.parameters(),
        lr=args.lr,
        weight_decay=args.weight_decay,
    )

    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(
        optimizer,
        mode="min",
        factor=0.5,
        patience=args.lr_patience,
    )

    checkpoint_path = model_dir / "latest_checkpoint.pt"
    best_path = model_dir / "best_model.pt"
    history_path = output_dir / "training_history.csv"
    config_path = output_dir / "training_config.json"

    atomic_json_save(vars(args), config_path)

    start_epoch = 0
    resume_batch = 0
    global_step = 0
    best_val_loss = math.inf
    history = []

    if args.resume and checkpoint_path.exists():
        print(f"\nResuming from: {checkpoint_path}")
        ckpt = load_checkpoint(
            checkpoint_path, model, optimizer, scheduler
        )
        start_epoch = int(ckpt["epoch"])
        resume_batch = int(ckpt.get("batch_in_epoch", 0))
        global_step = int(ckpt.get("global_step", 0))
        best_val_loss = float(ckpt.get("best_val_loss", math.inf))
        history = ckpt.get("history", [])
        print(
            f"Resume position: epoch={start_epoch}, "
            f"batch={resume_batch}, step={global_step}"
        )

    for epoch in range(start_epoch, args.epochs):
        model.train()
        epoch_start = time.time()

        # Recreate the deterministic order for resumability.
        generator = torch.Generator()
        generator.manual_seed(args.seed + epoch)

        train_loader = DataLoader(
            train_ds,
            batch_size=args.batch_size,
            shuffle=True,
            generator=generator,
            num_workers=0,
            collate_fn=collate_fn,
        )

        total_loss = 0.0
        total_n = 0
        y_true, y_pred = [], []

        for batch_idx, batch in enumerate(train_loader):
            if epoch == start_epoch and batch_idx < resume_batch:
                continue

            text, image, ocr, labels = extract_batch_features(
                extractor, batch
            )

            optimizer.zero_grad(set_to_none=True)

            logits = model(text, image, ocr)
            loss = criterion(logits, labels)

            if not torch.isfinite(loss):
                raise RuntimeError(
                    f"Non-finite loss at epoch={epoch}, batch={batch_idx}"
                )

            loss.backward()

            torch.nn.utils.clip_grad_norm_(
                model.parameters(),
                max_norm=args.grad_clip
            )

            optimizer.step()

            n = labels.size(0)
            total_loss += loss.item() * n
            total_n += n

            y_true.extend(labels.detach().cpu().tolist())
            y_pred.extend(logits.detach().argmax(dim=1).cpu().tolist())

            global_step += 1

            # Checkpoint frequently enough to survive disconnects.
            if (
                global_step % args.checkpoint_every_steps == 0
            ):
                save_checkpoint(
                    checkpoint_path,
                    model,
                    optimizer,
                    scheduler,
                    epoch,
                    batch_idx + 1,
                    global_step,
                    best_val_loss,
                    history,
                    args,
                )
                print(
                    f"[checkpoint] epoch={epoch+1} "
                    f"batch={batch_idx+1} step={global_step}"
                )

        # The epoch has completed. Clear the resume offset.
        resume_batch = 0

        train_loss = total_loss / max(total_n, 1)
        train_acc = accuracy_score(y_true, y_pred)
        train_macro_f1 = f1_score(
            y_true, y_pred,
            labels=list(range(len(LABELS))),
            average="macro", zero_division=0
        )

        val_metrics = run_validation(
            model, extractor, val_loader, criterion
        )

        scheduler.step(val_metrics["loss"])

        row = {
            "epoch": epoch + 1,
            "train_loss": train_loss,
            "train_accuracy": train_acc,
            "train_macro_f1": train_macro_f1,
            "val_loss": val_metrics["loss"],
            "val_accuracy": val_metrics["accuracy"],
            "val_macro_f1": val_metrics["macro_f1"],
            "val_weighted_f1": val_metrics["weighted_f1"],
            "val_macro_precision": val_metrics["macro_precision"],
            "val_macro_recall": val_metrics["macro_recall"],
            "lr": optimizer.param_groups[0]["lr"],
            "epoch_seconds": time.time() - epoch_start,
        }

        history.append(row)
        save_history(history, history_path)

        print(
            f"\nEpoch {epoch+1}/{args.epochs} | "
            f"train loss={train_loss:.4f} | "
            f"train acc={train_acc:.4f} | "
            f"train F1={train_macro_f1:.4f} | "
            f"val loss={val_metrics['loss']:.4f} | "
            f"val acc={val_metrics['accuracy']:.4f} | "
            f"val macro-F1={val_metrics['macro_f1']:.4f}"
        )

        if val_metrics["loss"] < best_val_loss:
            best_val_loss = val_metrics["loss"]
            atomic_torch_save(
                {
                    "model": model.state_dict(),
                    "epoch": epoch + 1,
                    "val_metrics": val_metrics,
                    "args": vars(args),
                },
                best_path,
            )
            print(f"[best] saved -> {best_path}")

        # Always save a clean epoch-end checkpoint.
        save_checkpoint(
            checkpoint_path,
            model,
            optimizer,
            scheduler,
            epoch + 1,
            0,
            global_step,
            best_val_loss,
            history,
            args,
        )

        # Simple overfitting warning.
        if len(history) >= args.overfit_patience:
            recent = history[-args.overfit_patience:]
            train_down = recent[-1]["train_loss"] < recent[0]["train_loss"]
            val_up = recent[-1]["val_loss"] > recent[0]["val_loss"]

            if train_down and val_up:
                print(
                    "WARNING: training loss is decreasing while "
                    "validation loss is increasing. Possible overfitting."
                )

        # Early stopping.
        if len(history) >= args.early_stopping_patience:
            recent_val = [
                row["val_loss"]
                for row in history[-args.early_stopping_patience:]
            ]
            if min(recent_val) >= best_val_loss:
                print("Early stopping: no validation improvement.")
                break

    print("\nTraining finished.")
    print(f"Latest checkpoint: {checkpoint_path}")
    print(f"Best model:        {best_path}")
    print(f"History:           {history_path}")


def build_parser():
    p = argparse.ArgumentParser()

    p.add_argument(
        "--project-root",
        default="/content/drive/MyDrive/fuzzyproj"
    )
    p.add_argument("--epochs", type=int, default=30)
    p.add_argument("--batch-size", type=int, default=4)

    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--lr-patience", type=int, default=2)
    p.add_argument("--grad-clip", type=float, default=1.0)

    p.add_argument("--reduced-dim", type=int, default=16)
    p.add_argument("--hidden-dim", type=int, default=128)
    p.add_argument("--num-rules", type=int, default=16)
    p.add_argument("--dropout", type=float, default=0.10)

    p.add_argument(
        "--class-weight-mode",
        choices=["none", "inverse", "inverse_sqrt"],
        default="inverse_sqrt",
    )

    p.add_argument("--ocr-confidence", type=float, default=0.75)
    p.add_argument("--ocr-script", type=float, default=0.50)

    p.add_argument("--checkpoint-every-steps", type=int, default=25)
    p.add_argument("--early-stopping-patience", type=int, default=6)
    p.add_argument("--overfit-patience", type=int, default=3)

    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")

    return p


if __name__ == "__main__":
    main(build_parser().parse_args())
