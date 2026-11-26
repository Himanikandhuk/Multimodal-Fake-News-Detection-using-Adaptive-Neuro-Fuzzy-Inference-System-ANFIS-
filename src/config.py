from pathlib import Path
import torch


# ============================================================
# PROJECT PATHS
# ============================================================

PROJECT_ROOT = Path("/content/drive/MyDrive/fuzzyproj")

DATASET_ROOT = PROJECT_ROOT / "dataset" / "HinglishMemeX"

TRAIN_DIR = DATASET_ROOT / "train"
VALIDATION_DIR = DATASET_ROOT / "validation"
TEST_DIR = DATASET_ROOT / "test"

TRAIN_CSV = TRAIN_DIR / "train.csv"
VALIDATION_CSV = VALIDATION_DIR / "validation.csv"
TEST_CSV = TEST_DIR / "test.csv"

MODEL_DIR = PROJECT_ROOT / "models"
OUTPUT_DIR = PROJECT_ROOT / "outputs"


# ============================================================
# PRETRAINED MODELS
# ============================================================

TEXT_MODEL_NAME = "xlm-roberta-base"

CLIP_MODEL_NAME = "ViT-B-32"
CLIP_PRETRAINED = "openai"


# ============================================================
# FEATURE DIMENSIONS
# ============================================================

TEXT_FEATURE_DIM = 768
IMAGE_FEATURE_DIM = 512
OCR_FEATURE_DIM = 768

FUSED_FEATURE_DIM = (
    TEXT_FEATURE_DIM
    + IMAGE_FEATURE_DIM
    + OCR_FEATURE_DIM
)


# ============================================================
# FUZZY MODEL
# ============================================================

FUZZY_INPUT_DIM = 16

NUM_CLASSES = 4

CLASS_NAMES = [
    "real",
    "fake",
    "satire",
    "partially true",
]


# ============================================================
# DEVICE
# ============================================================

if torch.cuda.is_available():
    DEVICE = torch.device(f"cuda:{torch.cuda.current_device()}")
else:
    DEVICE = torch.device("cpu")


# ============================================================
# REPRODUCIBILITY
# ============================================================

RANDOM_SEED = 42


# ============================================================
# MULTILINGUAL OCR
# ============================================================

OCR_ENGINE = "transformers"

# "auto" = multilingual OCR mode
# Specific language can optionally be supplied later.
OCR_MODE = "auto"

OCR_LANGUAGE = None

# Initial Indian-language model families
OCR_LANGUAGE_GROUPS = {
    "devanagari": [
        "hi",      # Hindi
        "mr",      # Marathi
        "ne",      # Nepali
        "bh",      # Bihari
        "mai",     # Maithili
        "bho",     # Bhojpuri
        "mah",     # Magahi
        "gom",     # Konkani
        "sa",      # Sanskrit
        "bgc",     # Haryanvi
        "new",     # Newari
    ],

    "tamil": [
        "ta"
    ],

    "telugu": [
        "te"
    ],

    "english": [
        "en"
    ],
}