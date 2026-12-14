"""Shared configuration: seed, paths, Kaggle detection.

Every script imports from here so paths and the seed are the same on Kaggle
and on a laptop. Override the data cache location with TOOLSAFE_DATA_DIR.
"""
from __future__ import annotations

import os
import random
from pathlib import Path

SEED = 42

REPO_ROOT = Path(__file__).resolve().parents[1]


def on_kaggle() -> bool:
    return Path("/kaggle/working").is_dir()


def _default_data_dir() -> Path:
    if os.environ.get("TOOLSAFE_DATA_DIR"):
        return Path(os.environ["TOOLSAFE_DATA_DIR"])
    if on_kaggle():
        return Path("/kaggle/working/data_cache")
    return REPO_ROOT / ".data_cache"


# Raw downloads + processed tables + embedding caches. Never committed to git.
DATA_DIR = _default_data_dir()
RAW_DIR = DATA_DIR / "raw"
PROCESSED_DIR = DATA_DIR / "processed"
CACHE_DIR = DATA_DIR / "cache"  # embeddings etc.

# Small, committed outputs.
RESULTS_DIR = REPO_ROOT / "results"
REPORT_DIR = REPO_ROOT / "report"
SAMPLE_DIR = REPO_ROOT / "data" / "sample"


def set_seed(seed: int = SEED) -> None:
    """Seed python, numpy and (if installed) torch."""
    os.environ["PYTHONHASHSEED"] = str(seed)
    random.seed(seed)
    try:
        import numpy as np

        np.random.seed(seed)
    except ImportError:
        pass
    try:
        import torch

        torch.manual_seed(seed)
        if torch.cuda.is_available():
            torch.cuda.manual_seed_all(seed)
    except ImportError:
        pass
