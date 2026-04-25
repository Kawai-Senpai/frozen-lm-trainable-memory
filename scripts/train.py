"""
Train a memory-augmented Qwen model from a YAML config file.

Usage:
    python scripts/train.py --config configs/overfit_100_short_code_seed1234.yaml

The script writes all output into experiments/<run_name>/.
"""

import argparse
import sys
from pathlib import Path

# Make the src package importable when running scripts directly.
sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lm.utils.paths import ensure_dirs

ensure_dirs()

import yaml
from memory_lm.training.trainer import train


def parse_args():
    p = argparse.ArgumentParser(description="Train memory-augmented Qwen.")
    p.add_argument("--config", required=True, type=Path, help="Path to YAML config file.")
    return p.parse_args()


def main():
    args = parse_args()

    with args.config.open(encoding="utf-8") as f:
        cfg = yaml.safe_load(f)

    run_dir = train(cfg)
    print(f"\nRun complete: {run_dir}")


if __name__ == "__main__":
    main()
