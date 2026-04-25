"""
Scan experiments/ and assemble one record per completed run.
A run is considered complete if it has config.json and
test_results/exact_match_summary.json.
"""

import json
from pathlib import Path

from ..utils.paths import EXPERIMENTS_DIR


def collect_run_records(experiments_dir: Path | None = None) -> list[dict]:
    root = experiments_dir or EXPERIMENTS_DIR
    records = []

    for run_dir in sorted(root.iterdir()):
        if not run_dir.is_dir():
            continue

        config_path = run_dir / "config.json"
        exact_path  = run_dir / "test_results" / "exact_match_summary.json"
        loss_path   = run_dir / "test_results" / "loss_eval_memory_on_off.json"

        if not config_path.exists():
            continue

        cfg = json.loads(config_path.read_text(encoding="utf-8"))
        record: dict = {
            "run_name":    run_dir.name,
            "seed":        cfg.get("seed"),
            "data_mode":   cfg.get("data_mode"),
            "train_facts": cfg.get("train_facts"),
            "steps":       cfg.get("steps"),
            "num_slots":   cfg.get("num_slots"),
            "top_k":       cfg.get("top_k"),
        }

        if exact_path.exists():
            exact = json.loads(exact_path.read_text(encoding="utf-8"))
            record["seen_accuracy"]   = exact.get("seen_accuracy")
            record["unseen_accuracy"] = exact.get("unseen_accuracy")

        if loss_path.exists():
            loss = json.loads(loss_path.read_text(encoding="utf-8"))
            record["seen_with_memory"]      = loss.get("seen_with_memory")
            record["seen_without_memory"]   = loss.get("seen_without_memory")
            record["unseen_with_memory"]    = loss.get("unseen_with_memory")
            record["unseen_without_memory"] = loss.get("unseen_without_memory")

        summary_path = run_dir / "summary.json"
        if summary_path.exists():
            s = json.loads(summary_path.read_text(encoding="utf-8"))
            record["final_train_loss"] = s.get("loss", {}).get("final")
            record["best_train_loss"]  = s.get("loss", {}).get("best")

        records.append(record)

    return records
