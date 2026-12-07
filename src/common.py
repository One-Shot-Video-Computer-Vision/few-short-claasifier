"""Shared paths, class list and helpers for the Task 3 pipeline."""
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
META = ROOT / "data" / "meta"
IMAGES = ROOT / "data" / "images"
CHECKPOINTS = ROOT / "checkpoints"

CLASSES = ["coyote", "deer", "rabbit", "opossum", "raccoon", "bobcat",
           "dog", "squirrel", "cat", "skunk", "fox"]

IMAGE_URL = "https://storage.googleapis.com/public-datasets-lila/caltech-unzipped/cct_images/{}"

# Feature extractors, in the order they appear in tables and plots.
EXTRACTORS = {
    "H": "HOG (handcrafted)",
    "R1": "ResNet-50, ImageNet supervised",
    "R2": "DINO ResNet-50",
    "A": "DINO ViT-S/16",
    "B": "DoRA ViT-S/16, WT-Venice 100ep",
    "B300": "DoRA ViT-S/16, WT-Venice 300ep",
    "C": "DoRA fine-tuned (persons 1-2)",
    "D": "DINO fine-tuned (person 3)",
    # Reference models: bigger data or biology data, outside the DoRA vs DINO comparison.
    "V2S": "DINOv2 ViT-S/14",
    "V2B": "DINOv2 ViT-B/14",
    "CLIP": "CLIP ViT-B/16, OpenAI",
    "BIO": "BioCLIP ViT-B/16",
    "BIO2": "BioCLIP 2 ViT-L/14",
}
REFERENCE = {"V2S", "V2B", "CLIP", "BIO", "BIO2"}

# "<ID>_crop" is the same extractor run on the animal box (largest CCT box plus a margin)
# instead of the whole image. It has its own feature file and shows up as its own row.
CROP = "_crop"
CROP_MARGIN = 0.15  # added on each side, as a fraction of the box width/height

ROLES = ["support", "test_candidate", "e3_query", "e4_query"]


def run_dir(run):
    d = ROOT / "runs" / run
    d.mkdir(parents=True, exist_ok=True)
    return d


def load_index(run):
    return pd.read_csv(run_dir(run) / "images.csv")


def feat_path(run, ext):
    return run_dir(run) / "features" / f"feats_{ext}.npz"


def load_feats(run, ext, index):
    """Load an extractor's features, checking row order matches images.csv."""
    z = np.load(feat_path(run, ext))
    if list(z["image_ids"]) != list(index.image_id):
        raise ValueError(f"feats_{ext} rows do not match images.csv; re-run extract.py")
    return z["feats"]


def available_extractors(run):
    """Extractor IDs with features on disk; each crop variant right after its whole-image one."""
    return [v for e in EXTRACTORS for v in (e, e + CROP) if feat_path(run, v).exists()]


def ext_name(ext):
    base = ext.removesuffix(CROP)
    return EXTRACTORS[base] + (", animal crop" if ext != base else "")


def l2n(x, axis=-1):
    return x / np.linalg.norm(x, axis=axis, keepdims=True).clip(min=1e-12)
