"""Train a plain 2048D-only binary fake-news baseline using logistic regression.

No MLP, no PCA, no engineered signals, and no fuzzy layer.
Input = text(768) + image(512) + OCR(768) = 2048 dimensions.
Only real/fake examples are retained. Validation is used for reporting only;
the held-out test split is never loaded.

Expected files:
  features/train_features.pt
  features/validation_features.pt
"""
from __future__ import annotations
import argparse
import csv
import json
from pathlib import Path
from typing import Any

import joblib
import numpy as np
import torch
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import StandardScaler
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import (
    accuracy_score, f1_score, precision_score, recall_score,
    classification_report, confusion_matrix,
)

DEFAULT_CLASS_NAMES = ["real", "fake", "satire", "partially true"]


def load_pt(path: Path) -> dict[str, Any]:
    if not path.exists():
        raise FileNotFoundError(f"Required feature cache not found: {path}")
    try:
        data = torch.load(path, map_location="cpu", weights_only=False)
    except TypeError:
        data = torch.load(path, map_location="cpu")
    if not isinstance(data, dict):
        raise ValueError(f"Expected a dictionary in {path}")
    return data


def as_numpy(value: Any) -> np.ndarray:
    if isinstance(value, torch.Tensor):
        return value.detach().cpu().numpy()
    return np.asarray(value)


def binary_labels(raw_labels: np.ndarray, class_names: list[str]) -> tuple[np.ndarray, np.ndarray]:
    normalized_names = [str(name).strip().lower() for name in class_names]
    if "real" not in normalized_names or "fake" not in normalized_names:
        raise ValueError(f"class_names must contain 'real' and 'fake'; got {class_names}")
    real_idx, fake_idx = normalized_names.index("real"), normalized_names.index("fake")
    parsed = []
    for value in raw_labels.reshape(-1):
        if isinstance(value, (bytes, np.bytes_)):
            value = value.decode("utf-8")
        if isinstance(value, (str, np.str_)):
            label = str(value).strip().lower()
            if label not in normalized_names:
                raise ValueError(f"Unexpected label {label!r}; class_names={class_names}")
            parsed.append(normalized_names.index(label))
        else:
            parsed.append(int(value))
    parsed = np.asarray(parsed, dtype=np.int64)
    keep = np.isin(parsed, [real_idx, fake_idx])
    # Positive class 1 = fake; negative class 0 = real.
    y = (parsed[keep] == fake_idx).astype(np.int64)
    return keep, y


def load_split(root: Path, split: str) -> tuple[np.ndarray, np.ndarray]:
    path = root / "features" / f"{split}_features.pt"
    data = load_pt(path)
    needed = ["text_features", "image_features", "ocr_features", "labels"]
    missing = [key for key in needed if key not in data]
    if missing:
        raise KeyError(f"{path} is missing keys: {missing}")

    parts = [as_numpy(data[key]).astype(np.float32) for key in needed[:3]]
    expected_dims = [768, 512, 768]
    actual_dims = [part.shape[1] if part.ndim == 2 else None for part in parts]
    if actual_dims != expected_dims:
        raise ValueError(f"Expected text/image/OCR dims {expected_dims}, got {actual_dims} in {path}")
    if len({len(part) for part in parts}) != 1:
        raise ValueError(f"Feature row counts do not match in {path}")
    x = np.concatenate(parts, axis=1)
    if x.shape[1] != 2048:
        raise ValueError(f"Expected 2048 features, got {x.shape[1]}")
    if not np.isfinite(x).all():
        raise ValueError(f"NaN or Inf found in feature vectors: {path}")

    class_names = list(data.get("class_names", DEFAULT_CLASS_NAMES))
    keep, y = binary_labels(as_numpy(data["labels"]), class_names)
    x = x[keep]
    print(f"[{split}] full vectors={x.shape}; real={(y == 0).sum()}; fake={(y == 1).sum()}; excluded={(~keep).sum()}")
    return x, y


def summarize(y_true: np.ndarray, y_pred: np.ndarray) -> dict[str, Any]:
    cm = confusion_matrix(y_true, y_pred, labels=[0, 1])
    report = classification_report(
        y_true, y_pred, labels=[0, 1], target_names=["real", "fake"],
        output_dict=True, zero_division=0,
    )
    return {
        "accuracy": float(accuracy_score(y_true, y_pred)),
        "macro_f1": float(f1_score(y_true, y_pred, average="macro", zero_division=0)),
        "real_precision": float(precision_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "real_recall": float(recall_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "real_f1": float(f1_score(y_true, y_pred, pos_label=0, zero_division=0)),
        "fake_precision": float(precision_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "fake_recall": float(recall_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "fake_f1": float(f1_score(y_true, y_pred, pos_label=1, zero_division=0)),
        "confusion_matrix_labels_real_fake": cm.tolist(),
        "classification_report": report,
    }


def main() -> None:
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--root", default="/content/drive/MyDrive/fuzzyproj")
    parser.add_argument("--max-iter", type=int, default=3000)
    parser.add_argument("--C", type=float, default=1.0, help="Inverse regularization strength for logistic regression")
    parser.add_argument("--class-weight", choices=["balanced", "none"], default="balanced")
    parser.add_argument("--seed", type=int, default=42)
    args = parser.parse_args()

    root = Path(args.root)
    models_dir, outputs_dir = root / "models", root / "outputs"
    models_dir.mkdir(parents=True, exist_ok=True)
    outputs_dir.mkdir(parents=True, exist_ok=True)

    x_train, y_train = load_split(root, "train")
    x_val, y_val = load_split(root, "validation")

    # StandardScaler is fitted only on training data via the pipeline.
    model = Pipeline([
        ("scaler", StandardScaler()),
        ("classifier", LogisticRegression(
            max_iter=args.max_iter,
            C=args.C,
            class_weight=None if args.class_weight == "none" else "balanced",
            solver="lbfgs",
            random_state=args.seed,
        )),
    ])
    print("Training plain 2048D logistic-regression baseline (no MLP/PCA/signals/fuzzy layer)...")
    model.fit(x_train, y_train)
    pred = model.predict(x_val)
    metrics = summarize(y_val, pred)

    model_path = models_dir / "logistic_2048d_only_binary.joblib"
    metrics_path = outputs_dir / "logistic_2048d_only_binary_validation_metrics.json"
    pred_path = outputs_dir / "logistic_2048d_only_binary_validation_predictions.csv"
    joblib.dump({
        "model": model,
        "input_dim": 2048,
        "feature_order": ["text_768", "image_512", "ocr_768"],
        "class_mapping": {"real": 0, "fake": 1},
        "description": "StandardScaler + LogisticRegression on 2048D fused features only; no engineered signals, PCA, MLP, or fuzzy layer.",
        "C": args.C,
        "class_weight": args.class_weight,
        "seed": args.seed,
    }, model_path)
    with metrics_path.open("w", encoding="utf-8") as f:
        json.dump(metrics, f, indent=2)
    with pred_path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.writer(f)
        writer.writerow(["row_in_binary_validation_subset", "actual_label", "predicted_label"])
        for i, (actual, predicted) in enumerate(zip(y_val, pred)):
            writer.writerow([i, "fake" if actual else "real", "fake" if predicted else "real"])

    print("\nValidation results (labels order: real=0, fake=1)")
    print(f"Accuracy:    {metrics['accuracy']:.4f}")
    print(f"Macro-F1:    {metrics['macro_f1']:.4f}")
    print(f"Real P/R/F1: {metrics['real_precision']:.4f} / {metrics['real_recall']:.4f} / {metrics['real_f1']:.4f}")
    print(f"Fake P/R/F1: {metrics['fake_precision']:.4f} / {metrics['fake_recall']:.4f} / {metrics['fake_f1']:.4f}")
    print("Confusion matrix [[real->real, real->fake], [fake->real, fake->fake]]:")
    print(np.asarray(metrics["confusion_matrix_labels_real_fake"]))
    print("\nSaved artifacts:")
    print(model_path)
    print(metrics_path)
    print(pred_path)
    print("Test split was not loaded or evaluated.")


if __name__ == "__main__":
    main()
