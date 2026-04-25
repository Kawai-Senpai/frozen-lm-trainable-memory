"""
Generate paper-ready figures from existing run data.

Usage:
    python scripts/plot_runs.py

Writes to results/paper_figures/.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lm.utils.paths import ensure_dirs

ensure_dirs()

from memory_lm.analysis.make_plots import (
    plot_seen_unseen_accuracy,
    plot_memory_ablation_loss,
    plot_loss_curves,
)


def main():
    plot_seen_unseen_accuracy()
    plot_memory_ablation_loss()
    plot_loss_curves()


if __name__ == "__main__":
    main()
