
from pathlib import Path
import pandas as pd
from torch.utils.data import Dataset


LABELS = ["real", "fake", "satire", "partially true"]
LABEL_TO_ID = {name: i for i, name in enumerate(LABELS)}


def normalize_label(value):
    value = str(value).strip().lower().replace("_", " ")
    aliases = {
        "partiallytrue": "partially true",
        "partially true": "partially true",
    }
    return aliases.get(value, value)


class HinglishMemeDataset(Dataset):
    """
    Reads an existing split:
        split_dir/train.csv
        split_dir/images/

    Required CSV columns:
        text
        label
        image_filename

    img_id is retained as sample_id when available.

    Claim/Evidence are deliberately not used.
    """
    def __init__(self, split_dir):
        self.split_dir = Path(split_dir)
        csv_path = self.split_dir / f"{self.split_dir.name}.csv"

        # validation/test folders normally have validation.csv/test.csv.
        if not csv_path.exists():
            candidates = list(self.split_dir.glob("*.csv"))
            if len(candidates) != 1:
                raise FileNotFoundError(
                    f"Could not uniquely find CSV in {self.split_dir}"
                )
            csv_path = candidates[0]

        self.df = pd.read_csv(csv_path).reset_index(drop=True)
        self.image_dir = self.split_dir / "images"

        required = {"text", "label", "image_filename"}
        missing = required - set(self.df.columns)
        if missing:
            raise ValueError(f"Missing columns: {sorted(missing)}")

        self.df["text"] = self.df["text"].fillna("").astype(str)
        self.df["label"] = self.df["label"].map(normalize_label)

        unknown = sorted(set(self.df["label"]) - set(LABELS))
        if unknown:
            raise ValueError(f"Unknown labels: {unknown}")

        self.df["label_id"] = self.df["label"].map(LABEL_TO_ID)

    def __len__(self):
        return len(self.df)

    def __getitem__(self, index):
        row = self.df.iloc[index]
        image_path = self.image_dir / str(row["image_filename"])

        if not image_path.is_file():
            raise FileNotFoundError(image_path)

        return {
            "index": int(index),
            "sample_id": str(row["img_id"]) if "img_id" in row else str(index),
            "text": row["text"],
            "image_path": str(image_path),
            "label": int(row["label_id"]),
        }
