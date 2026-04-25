"""
Evaluate a trained run (exact-match accuracy + memory-on/off loss).

Usage:
    python scripts/evaluate.py --run experiments/overfit_100_short_code_seed1234

Writes results to experiments/<run>/test_results/.
"""

import argparse
import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lm.utils.paths import ensure_dirs

ensure_dirs()

from memory_lm.evaluation.evaluate import evaluate_run


def parse_args():
    p = argparse.ArgumentParser(description="Evaluate a trained memory model run.")
    p.add_argument("--run", required=True, type=Path, help="Path to run directory.")
    p.add_argument("--num_facts",      type=int, default=50,  help="Facts per split for exact-match.")
    p.add_argument("--loss_facts",     type=int, default=128, help="Facts per split for loss eval.")
    p.add_argument("--max_new_tokens", type=int, default=16)
    p.add_argument("--batch_size",     type=int, default=8)
    return p.parse_args()


def main():
    args = parse_args()
    result = evaluate_run(
        run_dir=args.run,
        num_facts=args.num_facts,
        loss_facts=args.loss_facts,
        max_new_tokens=args.max_new_tokens,
        batch_size=args.batch_size,
    )
    print(json.dumps(result, indent=2))


if __name__ == "__main__":
    main()
