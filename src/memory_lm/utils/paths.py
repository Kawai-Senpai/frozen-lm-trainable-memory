import os
from pathlib import Path

# Project root is three levels up from this file: src/memory_lm/utils/paths.py
PROJECT_DIR = Path(__file__).resolve().parents[3]
MODELS_DIR = PROJECT_DIR / "models"
EXPERIMENTS_DIR = PROJECT_DIR / "experiments"

HF_HOME_DIR = MODELS_DIR / "hf_home"
HF_HUB_CACHE_DIR = MODELS_DIR


def ensure_dirs() -> None:
    """Create all standard project directories and set HF env vars."""
    for d in (MODELS_DIR, EXPERIMENTS_DIR, HF_HOME_DIR, HF_HUB_CACHE_DIR):
        d.mkdir(parents=True, exist_ok=True)

    os.environ.setdefault("HF_HOME", str(HF_HOME_DIR))
    os.environ.setdefault("HF_HUB_CACHE", str(HF_HUB_CACHE_DIR))
