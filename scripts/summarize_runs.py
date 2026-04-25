"""
Collect all run results and write results/paper_tables/main_results.csv
and results/paper_tables/ablation_results.csv.

Usage:
    python scripts/summarize_runs.py
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lm.utils.paths import ensure_dirs

ensure_dirs()

from memory_lm.analysis.make_tables import make_main_table, make_ablation_table


def main():
    make_main_table()
    make_ablation_table()


if __name__ == "__main__":
    main()
