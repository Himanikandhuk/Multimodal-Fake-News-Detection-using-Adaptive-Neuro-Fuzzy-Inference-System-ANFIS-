"""Signal extraction, training, checkpoint/resume and evaluation.

Run from the project root:
  python -m src.trainer --mode signals --splits train validation --force
  python -m src.trainer --mode train --epochs 60
  python -m src.trainer --mode evaluate --splits validation

Evaluate test only after selecting the model using validation.
"""
from __future__ import annotations
import argparse, csv, json, os, random, re
from pathlib import Path
import numpy as np
import pandas as pd
import torch
import torch.nn.functional as F
from sklearn.metrics import accuracy_score, classification_report, confusion_matrix, f1_score
from torch.utils.data import DataLoader, TensorDataset
from .config import DEVICE, CLIP_MODEL_NAME, CLIP_PRETRAINED, CLASS_NAMES
from .trainable_model import MultimodalFuzzyModel, SIGNAL_NAMES

LABELS = list(CLASS_NAMES)
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}
SPLITS = ("train", "validation", "test")
SIGNAL_VERSION = 2


def seed_everything(seed=42):
    random.seed(seed); np.random.seed(seed); torch.manual_seed(seed)
    if torch.cuda.is_available(): torch.cuda.manual_seed_all(seed)


def get_root():
    return Path(__file__).resolve().parent.parent


def get_paths(root, split):
    folder = Path(root) / "dataset" / "HinglishMemeX" / split
    csv_path = folder / f"{split}.csv"
    if not csv_path.exists():
        candidates = list(folder.glob("*.csv"))
        if len(candidates) != 1:
            raise FileNotFoundError(f"Cannot identify CSV in {folder}: {candidates}")
        csv_path = candidates[0]
    image_dir = folder / "images"
    if not csv_path.exists() or not image_dir.is_dir():
        raise FileNotFoundError(f"Missing split assets: {csv_path} / {image_dir}")
    return csv_path, image_dir


def load_df(root, split):
    csv_path, image_dir = get_paths(root, split)
    df = pd.read_csv(csv_path).reset_index(drop=True)
    required = {"text", "label", "image_filename"}
    if not required.issubset(df.columns):
        raise ValueError(f"{csv_path} missing columns {required-set(df.columns)}")
    df["text"] = df["text"].fillna("").astype(str)
    df["image_filename"] = df["image_filename"].astype(str)
    df["label"] = (df["label"].fillna("").astype(str).str.strip().str.lower()
                   .str.replace("_", " ", regex=False).replace({"partiallytrue": "partially true"}))
    unknown = sorted(set(df.label) - set(LABEL_TO_ID))
    if unknown: raise ValueError(f"Unknown labels in {split}: {unknown}")
    if df.image_filename.duplicated().any(): raise ValueError(f"Duplicate image_filename in {split}")
    missing = [n for n in df.image_filename if not (image_dir / n).is_file()]
    if missing: raise FileNotFoundError(f"{len(missing)} images missing; first={missing[0]}")
    df["label_id"] = df.label.map(LABEL_TO_ID).astype(int)
    return df


def load_features(root, split, df=None):
    path = Path(root) / "features" / f"{split}_features.pt"
    if not path.exists(): raise FileNotFoundError(f"Missing frozen feature cache: {path}")
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("class_names") != LABELS:
        raise ValueError(f"Class order mismatch in {path}: {data.get('class_names')}")
    if df is not None and data.get("image_filenames") != df.image_filename.tolist():
        raise ValueError(f"Feature rows do not match {split} CSV order")
    labels = data["labels"].long()
    if df is not None and not torch.equal(labels, torch.tensor(df.label_id.tolist(), dtype=torch.long)):
        raise ValueError(f"Cached labels do not match {split} CSV")
    image = data["image_features"].float()
    if image.ndim != 2 or len(image) != len(labels) or not torch.isfinite(image).all():
        raise ValueError(f"Invalid image feature tensor in {path}")
    return data, image, labels


def read_ocr_entry(entry):
    if isinstance(entry, dict):
        text = entry.get("text", entry.get("ocr_text", ""))
    else:
        text = entry if entry is not None else ""
    return str(text or "")


def load_ocr_cache(root, split, df):
    path = Path(root) / "ocr_cache" / f"{split}_ocr.json"
    if not path.exists(): raise FileNotFoundError(f"Missing OCR cache: {path}")
    cache = json.loads(path.read_text(encoding="utf-8"))
    if not isinstance(cache, dict): raise ValueError(f"OCR cache must be an object: {path}")
    expected, actual = set(df.image_filename.tolist()), set(cache.keys())
    if expected != actual:
        raise ValueError(f"OCR cache keys mismatch: missing={len(expected-actual)}, extra={len(actual-expected)}")
    return cache


TOKEN_RE = re.compile(r"[^\W_]+", flags=re.UNICODE)

def token_jaccard(post, ocr):
    a = set(TOKEN_RE.findall(str(post or "").lower().strip()))
    b = set(TOKEN_RE.findall(str(ocr or "").lower().strip()))
    return len(a & b) / max(len(a | b), 1)


def linguistic_style_risk(text):
    """Weak surface heuristic, not a truth/fakeness judgement."""
    s = str(text or "").strip()
    if not s: return 0.0
    exclam = min(s.count("!") / 3.0, 1.0)
    question = min(s.count("?") / 3.0, 1.0)
    letters = sum(c.isalpha() for c in s)
    upper = sum(c.isalpha() and c.isupper() for c in s)
    uppercase_ratio = upper / max(letters, 1)
    terms = ("shocking", "viral", "breaking", "forward", "share now",
             "must share", "चौंकाने", "वायरल", "బ్రేకింగ్")
    term_score = min(sum(term in s.lower() for term in terms) / 2.0, 1.0)
    return float(np.clip(.25*exclam + .10*question + .25*uppercase_ratio + .40*term_score, 0, 1))


def atomic_torch_save(payload, path):
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(path.suffix + ".partial")
    torch.save(payload, tmp); os.replace(tmp, path)


def extract_signal_features(root, split, batch_size=32, seed=42, force=False):
    """Build signal cache using existing frozen image features and OCR text."""
    seed_everything(seed)
    root = Path(root); df = load_df(root, split)
    _, image_features, labels = load_features(root, split, df)
    out_path = root / "features" / f"{split}_interpretable_signals.pt"
    if out_path.exists() and not force:
        saved = torch.load(out_path, map_location="cpu", weights_only=False)
        if (saved.get("signal_version") == SIGNAL_VERSION
            and saved.get("image_filenames") == df.image_filename.tolist()
            and saved.get("signal_names") == SIGNAL_NAMES):
            print(f"[signals] Verified v{SIGNAL_VERSION} cache: {out_path}")
            return out_path

    cache = load_ocr_cache(root, split, df)
    ocr_texts = [read_ocr_entry(cache[n]) for n in df.image_filename.tolist()]
    present = torch.tensor([float(bool(t.strip())) for t in ocr_texts], dtype=torch.float32)
    overlap = torch.tensor([token_jaccard(a, b) for a, b in zip(df.text.tolist(), ocr_texts)])
    style = torch.tensor([linguistic_style_risk(t) for t in df.text.tolist()])

    import open_clip
    print(f"[signals] Loading CLIP {CLIP_MODEL_NAME} ({CLIP_PRETRAINED})")
    model, _, _ = open_clip.create_model_and_transforms(CLIP_MODEL_NAME, pretrained=CLIP_PRETRAINED)
    model = model.to(DEVICE).eval()
    for p in model.parameters(): p.requires_grad_(False)
    tokenizer = open_clip.get_tokenizer(CLIP_MODEL_NAME)
    post_sims, ocr_sims = [], []
    image_features = image_features.to(DEVICE)

    with torch.no_grad():
        for start in range(0, len(df), batch_size):
            stop = min(start + batch_size, len(df))
            post_tokens = tokenizer(df.text.iloc[start:stop].tolist()).to(DEVICE)
            ocr_tokens = tokenizer(ocr_texts[start:stop]).to(DEVICE)
            post_emb = F.normalize(model.encode_text(post_tokens).float(), dim=-1)
            ocr_emb = F.normalize(model.encode_text(ocr_tokens).float(), dim=-1)
            img_emb = F.normalize(image_features[start:stop].float(), dim=-1)
            post_cos = F.cosine_similarity(post_emb, img_emb, dim=-1)
            ocr_cos = F.cosine_similarity(ocr_emb, img_emb, dim=-1)
            post_sims.extend(((post_cos + 1) / 2).clamp(0, 1).cpu().tolist())
            ocr_sims.extend(((ocr_cos + 1) / 2).clamp(0, 1).cpu().tolist())
            print(f"[signals:{split}] batch {start//batch_size+1}/{(len(df)+batch_size-1)//batch_size}")

    del model
    if torch.cuda.is_available(): torch.cuda.empty_cache()
    ocr_sims = torch.tensor(ocr_sims, dtype=torch.float32)
    # Missing OCR is neutral for the comparison, with explicit presence flag.
    ocr_sims = torch.where(present.bool(), ocr_sims, torch.full_like(ocr_sims, 0.5))
    signals = torch.stack([
        overlap, torch.tensor(post_sims, dtype=torch.float32), ocr_sims, present, style
    ], dim=1).float()
    if signals.shape != (len(df), len(SIGNAL_NAMES)):
        raise RuntimeError(f"Bad signal shape {tuple(signals.shape)}")
    if not torch.isfinite(signals).all() or (signals < 0).any() or (signals > 1).any():
        raise RuntimeError("Signal values must be finite and in [0,1]")

    payload = {
        "signal_version": SIGNAL_VERSION, "split": split,
        "image_filenames": df.image_filename.tolist(), "labels": labels.cpu(),
        "class_names": LABELS, "signal_names": SIGNAL_NAMES, "signals": signals.cpu(),
        "signal_explanations": {
            "text_ocr_overlap": "Token-set Jaccard overlap; literal overlap, not truth.",
            "text_image_similarity": "CLIP post-text/image cosine mapped to [0,1].",
            "ocr_image_similarity": "CLIP OCR-text/image cosine mapped to [0,1]; 0.5 when OCR is absent.",
            "ocr_text_presence": "1 if OCR produced nonempty text, otherwise 0.",
            "linguistic_style_risk": "Weak surface-style heuristic, not a truth judgement.",
        },
    }
    atomic_torch_save(payload, out_path)
    print(f"[signals] Saved {tuple(signals.shape)} -> {out_path}")
    print("Means:", {n: round(float(signals[:, i].mean()), 4) for i, n in enumerate(SIGNAL_NAMES)})
    return out_path


def load_signal_dataset(root, split):
    root = Path(root); df = load_df(root, split)
    path = root / "features" / f"{split}_interpretable_signals.pt"
    if not path.exists(): raise FileNotFoundError(f"Missing {path}; run --mode signals first")
    data = torch.load(path, map_location="cpu", weights_only=False)
    if data.get("signal_version") != SIGNAL_VERSION:
        raise ValueError(f"Outdated signal cache at {path}; run --mode signals --force")
    if data.get("image_filenames") != df.image_filename.tolist():
        raise ValueError(f"Signal rows do not match {split} CSV order")
    if data.get("signal_names") != SIGNAL_NAMES: raise ValueError("Signal schema mismatch")
    labels = torch.tensor(df.label_id.tolist(), dtype=torch.long)
    if not torch.equal(data["labels"].long(), labels): raise ValueError("Signal labels mismatch")
    x = data["signals"].float()
    if x.shape != (len(df), len(SIGNAL_NAMES)) or not torch.isfinite(x).all():
        raise ValueError(f"Invalid signal tensor shape/values: {tuple(x.shape)}")
    if (x < 0).any() or (x > 1).any(): raise ValueError("Signals must be in [0,1]")
    return x, labels, df


def get_class_weights(labels):
    counts = torch.bincount(labels, minlength=len(LABELS)).float()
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
        "macro_f1": float(f1_score(truth, pred, average="macro", zero_division=0)),
        "pred": pred,
        "cm": confusion_matrix(truth, pred, labels=list(range(len(LABELS)))),
    }


def save_history(rows, path):
    if not rows: return
    path = Path(path); path.parent.mkdir(parents=True, exist_ok=True)
    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        writer.writeheader(); writer.writerows(rows)


def checkpoint_payload(model, optimizer, scheduler, epoch, best_f1, stale, history, args):
    return {
        "signal_version": SIGNAL_VERSION, "signal_names": SIGNAL_NAMES, "class_names": LABELS,
        "model_state_dict": model.state_dict(), "optimizer_state_dict": optimizer.state_dict(),
        "scheduler_state_dict": scheduler.state_dict(), "epoch": epoch,
        "best_macro_f1": best_f1, "stale_epochs": stale, "history": history, "args": vars(args),
        "python_rng_state": random.getstate(), "numpy_rng_state": np.random.get_state(),
        "torch_rng_state": torch.get_rng_state(),
        "cuda_rng_state_all": torch.cuda.get_rng_state_all() if torch.cuda.is_available() else None,
    }


def train(args):
    root = Path(args.root).resolve()
    train_x, train_y, _ = load_signal_dataset(root, "train")
    val_x, val_y, _ = load_signal_dataset(root, "validation")
    seed_everything(args.seed)
    generator = torch.Generator().manual_seed(args.seed)
    loader = DataLoader(TensorDataset(train_x, train_y), batch_size=args.batch_size,
                        shuffle=True, generator=generator)
    model = MultimodalFuzzyModel(len(SIGNAL_NAMES), args.num_rules, len(LABELS)).to(DEVICE)
    criterion = torch.nn.CrossEntropyLoss(weight=get_class_weights(train_y))
    optimizer = torch.optim.AdamW(model.parameters(), lr=args.lr, weight_decay=args.weight_decay)
    scheduler = torch.optim.lr_scheduler.ReduceLROnPlateau(optimizer, mode="max", factor=.5, patience=3)

    models = root / "models"; outputs = root / "outputs"
    models.mkdir(parents=True, exist_ok=True); outputs.mkdir(parents=True, exist_ok=True)
    best_path = models / "anfis_interpretable_best.pt"
    latest_path = models / "anfis_interpretable_latest.pt"
    history_path = outputs / "anfis_interpretable_history.csv"
    start, best_f1, stale, history = 1, -1.0, 0, []

    if args.resume and latest_path.exists():
        ck = torch.load(latest_path, map_location=DEVICE, weights_only=False)
        if ck.get("signal_version") != SIGNAL_VERSION or ck.get("signal_names") != SIGNAL_NAMES:
            raise ValueError("Checkpoint signal schema mismatch; start a fresh run.")
        model.load_state_dict(ck["model_state_dict"])
        optimizer.load_state_dict(ck["optimizer_state_dict"])
        scheduler.load_state_dict(ck["scheduler_state_dict"])
        start, best_f1, stale = int(ck["epoch"]) + 1, float(ck["best_macro_f1"]), int(ck["stale_epochs"])
        history = list(ck.get("history", []))
        random.setstate(ck["python_rng_state"]); np.random.set_state(ck["numpy_rng_state"])
        torch.set_rng_state(ck["torch_rng_state"].cpu())
        if torch.cuda.is_available() and ck.get("cuda_rng_state_all") is not None:
            torch.cuda.set_rng_state_all(ck["cuda_rng_state_all"])
        print(f"[resume] Continuing from epoch {start}")

    for epoch in range(start, args.epochs + 1):
        model.train(); batch_losses = []
        for bx, by in loader:
            bx, by = bx.to(DEVICE), by.to(DEVICE)
            optimizer.zero_grad(set_to_none=True)
            logits = model(bx); loss = criterion(logits, by)
            if not torch.isfinite(loss): raise RuntimeError("Non-finite loss")
            loss.backward(); torch.nn.utils.clip_grad_norm_(model.parameters(), 5.0)
            optimizer.step(); batch_losses.append(float(loss.item()))

        tr = evaluate_model(model, train_x, train_y, criterion)
        va = evaluate_model(model, val_x, val_y, criterion)
        scheduler.step(va["macro_f1"])
        row = {
            "epoch": epoch, "train_loss": float(np.mean(batch_losses)),
            "train_accuracy": tr["accuracy"], "train_macro_f1": tr["macro_f1"],
            "val_loss": va["loss"], "val_accuracy": va["accuracy"],
            "val_macro_f1": va["macro_f1"], "learning_rate": optimizer.param_groups[0]["lr"],
        }
        history.append(row)
        print(f"Epoch {epoch:03d}/{args.epochs} | train loss={row['train_loss']:.4f} "
              f"train F1={row['train_macro_f1']:.4f} | val loss={row['val_loss']:.4f} "
              f"val macro-F1={row['val_macro_f1']:.4f}")

        if va["macro_f1"] > best_f1 + args.min_delta:
            best_f1, stale = va["macro_f1"], 0
            atomic_torch_save({
                "signal_version": SIGNAL_VERSION, "signal_names": SIGNAL_NAMES,
                "class_names": LABELS, "model_state_dict": model.state_dict(),
                "epoch": epoch, "best_macro_f1": best_f1, "args": vars(args),
            }, best_path)
            print(f"  [best] {best_path.name}: macro-F1={best_f1:.4f}")
        else:
            stale += 1

        atomic_torch_save(checkpoint_payload(model, optimizer, scheduler, epoch,
                          best_f1, stale, history, args), latest_path)
        save_history(history, history_path)
        if stale >= args.patience:
            print(f"[early stop] No validation macro-F1 improvement for {args.patience} epochs.")
            break

    best = torch.load(best_path, map_location=DEVICE, weights_only=False)
    model.load_state_dict(best["model_state_dict"])
    result = evaluate_model(model, val_x, val_y, criterion)
    print("\nBest validation report:")
    print(classification_report(val_y.numpy(), result["pred"], labels=list(range(len(LABELS))),
                               target_names=LABELS, zero_division=0))
    print("Confusion matrix (rows=true, columns=predicted):\n", result["cm"])
    print(f"Best epoch={best['epoch']}; best val macro-F1={best['best_macro_f1']:.4f}")
    print("History:", history_path)


def evaluate(args):
    root = Path(args.root).resolve()
    ck_path = Path(args.checkpoint) if args.checkpoint else root / "models" / "anfis_interpretable_best.pt"
    ck = torch.load(ck_path, map_location=DEVICE, weights_only=False)
    if ck.get("signal_version") != SIGNAL_VERSION or ck.get("signal_names") != SIGNAL_NAMES:
        raise ValueError("Checkpoint signal schema mismatch")
    model = MultimodalFuzzyModel(len(SIGNAL_NAMES), int(ck.get("args", {}).get("num_rules", args.num_rules)),
                                 len(LABELS)).to(DEVICE)
    model.load_state_dict(ck["model_state_dict"])
    for split in args.splits:
        x, y, _ = load_signal_dataset(root, split)
        result = evaluate_model(model, x, y)
        print(f"\n===== {split.upper()} =====\nAccuracy: {result['accuracy']:.4f}\nMacro-F1: {result['macro_f1']:.4f}")
        print(classification_report(
            y.numpy(), result["pred"], labels=list(range(len(LABELS))),
            target_names=LABELS, zero_division=0
        ))
        print("Confusion matrix (rows=true, columns=predicted):\n", result["cm"])


def parse_args():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--mode", choices=["signals", "train", "evaluate"], required=True)
    p.add_argument("--root", default=str(get_root()))
    p.add_argument("--splits", nargs="+", choices=SPLITS, default=["train", "validation"])
    p.add_argument("--signal-batch-size", type=int, default=32)
    p.add_argument("--force", action="store_true")
    p.add_argument("--epochs", type=int, default=60)
    p.add_argument("--batch-size", type=int, default=64)
    p.add_argument("--num-rules", type=int, default=16)
    p.add_argument("--lr", type=float, default=1e-3)
    p.add_argument("--weight-decay", type=float, default=1e-4)
    p.add_argument("--patience", type=int, default=10)
    p.add_argument("--min-delta", type=float, default=1e-4)
    p.add_argument("--seed", type=int, default=42)
    p.add_argument("--resume", action="store_true")
    p.add_argument("--checkpoint", default=None)
    return p.parse_args()


def main():
    args = parse_args()
    if args.mode == "signals":
        for split in args.splits:
            extract_signal_features(args.root, split, args.signal_batch_size, args.seed, args.force)
    elif args.mode == "train":
        train(args)
    else:
        evaluate(args)


if __name__ == "__main__":
    main()
