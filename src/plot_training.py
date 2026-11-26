
from pathlib import Path
import pandas as pd
import matplotlib.pyplot as plt


def main():
    project_root = Path("/content/drive/MyDrive/fuzzyproj")
    history_path = project_root / "outputs" / "training_history.csv"
    output_path = project_root / "outputs" / "training_curves.png"

    df = pd.read_csv(history_path)

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df["epoch"], df["train_loss"], label="Train loss")
    ax.plot(df["epoch"], df["val_loss"], label="Validation loss")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Cross-entropy loss")
    ax.set_title("Training vs Validation Loss")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(output_path, dpi=180)
    plt.show()

    fig, ax = plt.subplots(figsize=(9, 5))
    ax.plot(df["epoch"], df["train_macro_f1"], label="Train macro-F1")
    ax.plot(df["epoch"], df["val_macro_f1"], label="Validation macro-F1")
    ax.set_xlabel("Epoch")
    ax.set_ylabel("Macro-F1")
    ax.set_title("Training vs Validation Macro-F1")
    ax.legend()
    ax.grid(True, alpha=0.25)
    fig.tight_layout()
    fig.savefig(
        project_root / "outputs" / "training_f1_curves.png",
        dpi=180
    )
    plt.show()


if __name__ == "__main__":
    main()
