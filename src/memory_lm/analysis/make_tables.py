"""
Build paper-ready CSV tables from collected run records.
Output goes into docs/figures/ so the paper document can reference them.
"""

import csv
from pathlib import Path

from ..utils.paths import PROJECT_DIR
from .collect_runs import collect_run_records

FIGURES_DIR = PROJECT_DIR / "docs" / "figures"

MAIN_COLUMNS = [
    "run_name", "seed", "data_mode", "train_facts",
    "seen_accuracy", "unseen_accuracy",
    "seen_with_memory", "seen_without_memory",
    "unseen_with_memory", "unseen_without_memory",
]

ABLATION_COLUMNS = [
    "run_name", "seed", "data_mode",
    "seen_with_memory", "seen_without_memory",
    "unseen_with_memory", "unseen_without_memory",
]


def make_main_table(output_path: Path | None = None) -> list[dict]:
    records = collect_run_records()
    records = [r for r in records if "seen_accuracy" in r]

    out = output_path or FIGURES_DIR / "main_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=MAIN_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    print(f"Wrote {len(records)} rows -> {out}")
    return records


def make_ablation_table(output_path: Path | None = None) -> list[dict]:
    records = collect_run_records()
    records = [r for r in records if "seen_with_memory" in r]

    out = output_path or FIGURES_DIR / "ablation_results.csv"
    out.parent.mkdir(parents=True, exist_ok=True)

    with out.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=ABLATION_COLUMNS, extrasaction="ignore")
        writer.writeheader()
        writer.writerows(records)

    print(f"Wrote {len(records)} rows -> {out}")
    return records
