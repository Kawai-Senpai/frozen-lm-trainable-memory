"""
Generate paper-ready figures from run data.
Output goes into docs/figures/ so the paper document can reference them.
"""

import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
import csv
from pathlib import Path

from ..utils.paths import EXPERIMENTS_DIR, PROJECT_DIR
from .collect_runs import collect_run_records

FIGURES_DIR = PROJECT_DIR / "docs" / "figures"


def plot_seen_unseen_accuracy(output_path: Path | None = None) -> None:
    records = collect_run_records()
    records = [r for r in records if "seen_accuracy" in r and "unseen_accuracy" in r]

    if not records:
        print("No records with accuracy data found.")
        return

    labels   = [r["run_name"] for r in records]
    seen_acc = [r["seen_accuracy"]   for r in records]
    unsn_acc = [r["unseen_accuracy"] for r in records]

    x = range(len(labels))
    fig, ax = plt.subplots(figsize=(max(9, len(labels) * 1.8), 5))
    bars_seen = ax.bar([i - 0.2 for i in x], seen_acc, 0.38, label="Seen", color="#2196F3")
    bars_unsn = ax.bar([i + 0.2 for i in x], unsn_acc, 0.38, label="Unseen", color="#FF7043")
    ax.set_xticks(list(x))
    ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
    ax.set_ylim(0, 1.15)
    ax.set_ylabel("Exact-match accuracy")
    ax.set_title("Seen vs Unseen Exact-Match Accuracy by Run")
    ax.axhline(1.0, color="gray", lw=0.8, ls="--", alpha=0.5)
    ax.legend()
    for bar in bars_seen:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7)
    for bar in bars_unsn:
        h = bar.get_height()
        ax.text(bar.get_x() + bar.get_width()/2, h + 0.02, f"{h:.2f}", ha="center", va="bottom", fontsize=7)
    fig.tight_layout()

    out = output_path or FIGURES_DIR / "seen_unseen_accuracy.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved -> {out}")


def plot_memory_ablation_loss(output_path: Path | None = None) -> None:
    records = collect_run_records()
    records = [r for r in records if "seen_with_memory" in r]

    if not records:
        print("No records with loss ablation data found.")
        return

    labels  = [r["run_name"]           for r in records]
    s_on    = [r["seen_with_memory"]    for r in records]
    s_off   = [r["seen_without_memory"] for r in records]
    us_on   = [r["unseen_with_memory"]  for r in records]
    us_off  = [r["unseen_without_memory"] for r in records]

    x = range(len(labels))
    fig, axes = plt.subplots(1, 2, figsize=(max(12, len(labels) * 2.5), 5), sharey=False)

    for ax, on_vals, off_vals, title in [
        (axes[0], s_on,  s_off,  "Seen Facts: Memory ON vs OFF"),
        (axes[1], us_on, us_off, "Unseen Facts: Memory ON vs OFF"),
    ]:
        bars_on  = ax.bar([i - 0.2 for i in x], on_vals,  0.38, label="Memory ON",  color="#4CAF50")
        bars_off = ax.bar([i + 0.2 for i in x], off_vals, 0.38, label="Memory OFF", color="#F44336")
        ax.set_xticks(list(x))
        ax.set_xticklabels(labels, rotation=28, ha="right", fontsize=8)
        ax.set_ylabel("Average cross-entropy loss")
        ax.set_title(title)
        ax.legend()
        for bar in bars_on:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=7)
        for bar in bars_off:
            h = bar.get_height()
            ax.text(bar.get_x() + bar.get_width()/2, h + 0.05, f"{h:.2f}", ha="center", va="bottom", fontsize=7)

    fig.suptitle("Memory Ablation: Cross-Entropy Loss With and Without Memory", fontsize=13)
    fig.tight_layout()

    out = output_path or FIGURES_DIR / "memory_ablation_loss.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved -> {out}")


def plot_loss_curves(run_names: list[str] | None = None, output_path: Path | None = None) -> None:
    """Overlay training loss curves from multiple runs."""
    COLORS_MAP = {
        "overfit_100_short_code_seed2025": "#2196F3",
        "overfit_100_short_code_seed777":  "#03A9F4",
        "overfit_100_full_code_seed1234":  "#9C27B0",
        "run_2026-04-25_13-42-44":         "#00BCD4",
        "run_2026-04-25_13-10-54":         "#F44336",
    }
    fig, ax = plt.subplots(figsize=(11, 6))

    candidates = run_names or [p.name for p in sorted(EXPERIMENTS_DIR.iterdir()) if p.is_dir()]

    for name in candidates:
        metrics_path = EXPERIMENTS_DIR / name / "metrics.csv"
        if not metrics_path.exists():
            continue
        with metrics_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        steps  = [int(r["step"])   for r in rows]
        losses = [float(r["loss"]) for r in rows]
        color  = COLORS_MAP.get(name)
        style  = "--" if "13-10-54" in name else "-"
        ax.plot(steps, losses, lw=1.5, label=name, color=color, ls=style)

    ax.set_xlabel("Training Step")
    ax.set_ylabel("Cross-Entropy Loss")
    ax.set_title("Training Loss Curves: All Runs")
    ax.legend(fontsize=7, loc="upper right")
    ax.grid(alpha=0.25)
    fig.tight_layout()

    out = output_path or FIGURES_DIR / "loss_curves.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved -> {out}")


def plot_gate_and_slots(run_names: list[str] | None = None, output_path: Path | None = None) -> None:
    """Overlay gate mean and unique slots used across runs."""
    fig, axes = plt.subplots(1, 2, figsize=(14, 5))

    candidates = run_names or [p.name for p in sorted(EXPERIMENTS_DIR.iterdir()) if p.is_dir()]

    for name in candidates:
        metrics_path = EXPERIMENTS_DIR / name / "metrics.csv"
        if not metrics_path.exists():
            continue
        with metrics_path.open(encoding="utf-8") as f:
            rows = list(csv.DictReader(f))
        steps = [int(r["step"])            for r in rows]
        gates = [float(r["gate_mean"])     for r in rows]
        slots = [float(r["unique_slots"])  for r in rows]
        style = "--" if "13-10-54" in name else "-"
        axes[0].plot(steps, gates, lw=1.3, label=name, ls=style)
        axes[1].plot(steps, slots, lw=1.3, label=name, ls=style)

    axes[0].set_title("Memory Gate Mean Over Training")
    axes[0].set_xlabel("Step"); axes[0].set_ylabel("Gate Mean (0-1)")
    axes[0].legend(fontsize=7); axes[0].grid(alpha=0.25)

    axes[1].set_title("Unique Memory Slots Used Per Logged Step")
    axes[1].set_xlabel("Step"); axes[1].set_ylabel("Unique Slots")
    axes[1].legend(fontsize=7); axes[1].grid(alpha=0.25)

    fig.tight_layout()

    out = output_path or FIGURES_DIR / "gate_and_slots.png"
    out.parent.mkdir(parents=True, exist_ok=True)
    fig.savefig(out, dpi=180)
    plt.close(fig)
    print(f"Saved -> {out}")
