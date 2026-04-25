# train.py
#
# Menu-driven training runner for the memory-augmented Qwen experiment.
#
# What this script does:
#     1. Keeps model downloads inside ./models
#     2. Creates one clean run folder per experiment
#     3. Trains the memory system
#     4. Logs metrics to metrics.csv
#     5. Saves config.json, summary.json, summary.md
#     6. Saves charts as PNG files
#     7. Saves memory checkpoints
#
# Run:
#     python train.py
#
# Do not run model_memory.py directly.
# model_memory.py defines the model.
# train.py actually runs the experiment.


# ---------------------------------------------------------------------
# Force Hugging Face files into this project directory
# ---------------------------------------------------------------------
#
# This must happen before importing transformers when possible.
#
# We also pass cache_dir directly to from_pretrained later.
# That direct cache_dir is the main thing.
#
# Folder layout:
#
#     memory_qwen_test/
#       models/
#       runs/
#       train.py
#       model_memory.py
#       synthetic_data.py

import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
RUNS_DIR = PROJECT_DIR / "runs"
HF_HOME_DIR = MODELS_DIR / "hf_home"
HF_HUB_CACHE_DIR = MODELS_DIR

MODELS_DIR.mkdir(parents=True, exist_ok=True)
RUNS_DIR.mkdir(parents=True, exist_ok=True)

HF_HOME_DIR.mkdir(parents=True, exist_ok=True)
HF_HUB_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ["HF_HOME"] = str(HF_HOME_DIR)
os.environ["HF_HUB_CACHE"] = str(HF_HUB_CACHE_DIR)


# ---------------------------------------------------------------------
# Imports
# ---------------------------------------------------------------------

import argparse
import csv
import json
import random
import time
from datetime import datetime

import torch
from torch.optim import AdamW, SparseAdam
from tqdm import trange
from transformers import AutoModelForCausalLM, AutoTokenizer

import matplotlib

# Use non-interactive backend so charts save correctly on servers/SSH.
matplotlib.use("Agg")

import matplotlib.pyplot as plt

from model_memory import MemoryConfig, MemoryAugmentedLM
from synthetic_data import make_examples, build_batch


# ---------------------------------------------------------------------
# Terminal colors
# ---------------------------------------------------------------------
#
# No external package needed.
# These are ANSI escape codes.
#
# If your terminal does not support color, it will still run.
# It will just look less pretty.


class C:
    RESET = "\033[0m"
    BOLD = "\033[1m"

    RED = "\033[91m"
    GREEN = "\033[92m"
    YELLOW = "\033[93m"
    BLUE = "\033[94m"
    MAGENTA = "\033[95m"
    CYAN = "\033[96m"
    WHITE = "\033[97m"
    GRAY = "\033[90m"


def color(text: str, c: str) -> str:
    return f"{c}{text}{C.RESET}"


def print_header(title: str):
    print()
    print(color("=" * 72, C.CYAN))
    print(color(title, C.BOLD + C.CYAN))
    print(color("=" * 72, C.CYAN))


def print_ok(text: str):
    print(color(f"[OK] {text}", C.GREEN))


def print_warn(text: str):
    print(color(f"[WARN] {text}", C.YELLOW))


def print_bad(text: str):
    print(color(f"[BAD] {text}", C.RED))


# ---------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------


def count_params(model):
    trainable = 0
    frozen = 0

    for _, p in model.named_parameters():
        if p.requires_grad:
            trainable += p.numel()
        else:
            frozen += p.numel()

    return trainable, frozen


def split_params(model):
    dense_params = []
    sparse_params = []

    for name, p in model.named_parameters():
        if not p.requires_grad:
            continue

        if "memory.values.weight" in name:
            sparse_params.append(p)
        else:
            dense_params.append(p)

    return dense_params, sparse_params


def now_string() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def make_run_dir(run_name: str | None = None) -> Path:
    if not run_name:
        run_name = f"run_{now_string()}"

    # Make name filesystem-safe.
    run_name = run_name.strip().replace(" ", "_")

    run_dir = RUNS_DIR / run_name
    charts_dir = run_dir / "charts"
    checkpoints_dir = run_dir / "checkpoints"

    charts_dir.mkdir(parents=True, exist_ok=True)
    checkpoints_dir.mkdir(parents=True, exist_ok=True)

    return run_dir


def bytes_to_gib(x: int | float) -> float:
    return float(x) / (1024 ** 3)


def get_gpu_memory_gib() -> tuple[float, float]:
    """
    Returns:
        current_allocated_gib
        peak_allocated_gib

    If no CUDA GPU is available:
        returns 0.0, 0.0
    """

    if not torch.cuda.is_available():
        return 0.0, 0.0

    current = torch.cuda.memory_allocated()
    peak = torch.cuda.max_memory_allocated()

    return bytes_to_gib(current), bytes_to_gib(peak)


def save_json(path: Path, data: dict):
    with path.open("w", encoding="utf-8") as f:
        json.dump(data, f, indent=2)


def save_metrics_csv(path: Path, metrics: list[dict]):
    if not metrics:
        return

    fieldnames = list(metrics[0].keys())

    with path.open("w", newline="", encoding="utf-8") as f:
        writer = csv.DictWriter(f, fieldnames=fieldnames)
        writer.writeheader()
        writer.writerows(metrics)


def moving_average(values: list[float], window: int = 25) -> list[float]:
    if not values:
        return []

    smoothed = []

    for i in range(len(values)):
        start = max(0, i - window + 1)
        chunk = values[start:i + 1]
        smoothed.append(sum(chunk) / len(chunk))

    return smoothed


def safe_min(values: list[float]) -> float | None:
    return min(values) if values else None


def safe_max(values: list[float]) -> float | None:
    return max(values) if values else None


def safe_last(values: list[float]) -> float | None:
    return values[-1] if values else None


# ---------------------------------------------------------------------
# Chart generation
# ---------------------------------------------------------------------


def save_line_chart(
    x: list[int],
    y: list[float],
    path: Path,
    title: str,
    xlabel: str,
    ylabel: str,
    smooth: bool = False,
):
    if not x or not y:
        return

    plt.figure(figsize=(10, 6))

    plt.plot(x, y, linewidth=1.5, label="raw")

    if smooth and len(y) >= 5:
        y_smooth = moving_average(y, window=25)
        plt.plot(x, y_smooth, linewidth=2.5, label="moving average")

    plt.title(title)
    plt.xlabel(xlabel)
    plt.ylabel(ylabel)
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(path, dpi=180)
    plt.close()


def save_dashboard(metrics: list[dict], charts_dir: Path):
    if not metrics:
        return

    steps = [int(m["step"]) for m in metrics]
    losses = [float(m["loss"]) for m in metrics]
    gate_means = [float(m["gate_mean"]) for m in metrics]
    unique_slots = [float(m["unique_slots"]) for m in metrics]
    step_seconds = [float(m["step_seconds"]) for m in metrics]
    gpu_peak = [float(m["gpu_peak_gib"]) for m in metrics]

    # A dashboard is useful for papers and quick run inspection.
    # This one uses subplots because it is a dashboard, not a single chart.
    fig, axs = plt.subplots(2, 3, figsize=(18, 10))

    axs[0, 0].plot(steps, losses, linewidth=1.5, label="raw")
    axs[0, 0].plot(steps, moving_average(losses, 25), linewidth=2.2, label="moving avg")
    axs[0, 0].set_title("Training Loss")
    axs[0, 0].set_xlabel("Step")
    axs[0, 0].set_ylabel("Loss")
    axs[0, 0].grid(True, alpha=0.3)
    axs[0, 0].legend()

    axs[0, 1].plot(steps, gate_means, linewidth=1.5)
    axs[0, 1].set_title("Memory Gate Mean")
    axs[0, 1].set_xlabel("Step")
    axs[0, 1].set_ylabel("Gate Mean")
    axs[0, 1].grid(True, alpha=0.3)

    axs[0, 2].plot(steps, unique_slots, linewidth=1.5)
    axs[0, 2].set_title("Unique Memory Slots Used")
    axs[0, 2].set_xlabel("Step")
    axs[0, 2].set_ylabel("Unique Slots")
    axs[0, 2].grid(True, alpha=0.3)

    axs[1, 0].plot(steps, step_seconds, linewidth=1.5)
    axs[1, 0].set_title("Step Time")
    axs[1, 0].set_xlabel("Step")
    axs[1, 0].set_ylabel("Seconds")
    axs[1, 0].grid(True, alpha=0.3)

    axs[1, 1].plot(steps, gpu_peak, linewidth=1.5)
    axs[1, 1].set_title("Peak GPU Memory")
    axs[1, 1].set_xlabel("Step")
    axs[1, 1].set_ylabel("GiB")
    axs[1, 1].grid(True, alpha=0.3)

    # A simple final stats text panel.
    axs[1, 2].axis("off")

    final_loss = safe_last(losses)
    best_loss = safe_min(losses)
    final_gate = safe_last(gate_means)
    max_unique = safe_max(unique_slots)
    peak_mem = safe_max(gpu_peak)

    text = (
        "Run Summary\n\n"
        f"Final loss: {final_loss:.4f}\n"
        f"Best loss: {best_loss:.4f}\n"
        f"Final gate mean: {final_gate:.4f}\n"
        f"Max unique slots: {max_unique:.0f}\n"
        f"Peak GPU memory: {peak_mem:.2f} GiB\n"
    )

    axs[1, 2].text(
        0.05,
        0.95,
        text,
        va="top",
        ha="left",
        fontsize=13,
        family="monospace",
    )

    fig.suptitle("Memory-Augmented Qwen Training Dashboard", fontsize=18)
    fig.tight_layout()
    fig.savefig(charts_dir / "dashboard.png", dpi=180)
    plt.close(fig)


def create_charts(metrics: list[dict], run_dir: Path):
    charts_dir = run_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    if not metrics:
        print_warn("No metrics available, charts were not created.")
        return

    steps = [int(m["step"]) for m in metrics]
    losses = [float(m["loss"]) for m in metrics]
    gate_means = [float(m["gate_mean"]) for m in metrics]
    unique_slots = [float(m["unique_slots"]) for m in metrics]
    step_seconds = [float(m["step_seconds"]) for m in metrics]
    gpu_current = [float(m["gpu_current_gib"]) for m in metrics]
    gpu_peak = [float(m["gpu_peak_gib"]) for m in metrics]

    save_line_chart(
        steps,
        losses,
        charts_dir / "loss_curve.png",
        title="Training Loss",
        xlabel="Step",
        ylabel="Loss",
        smooth=True,
    )

    save_line_chart(
        steps,
        gate_means,
        charts_dir / "gate_mean.png",
        title="Memory Gate Mean",
        xlabel="Step",
        ylabel="Gate Mean",
        smooth=True,
    )

    save_line_chart(
        steps,
        unique_slots,
        charts_dir / "unique_slots.png",
        title="Unique Memory Slots Used Per Logged Step",
        xlabel="Step",
        ylabel="Unique Slots",
        smooth=False,
    )

    save_line_chart(
        steps,
        step_seconds,
        charts_dir / "step_time.png",
        title="Training Step Time",
        xlabel="Step",
        ylabel="Seconds",
        smooth=True,
    )

    plt.figure(figsize=(10, 6))
    plt.plot(steps, gpu_current, linewidth=1.5, label="current allocated")
    plt.plot(steps, gpu_peak, linewidth=1.5, label="peak allocated")
    plt.title("GPU Memory")
    plt.xlabel("Step")
    plt.ylabel("GiB")
    plt.grid(True, alpha=0.3)
    plt.legend()
    plt.tight_layout()
    plt.savefig(charts_dir / "gpu_memory.png", dpi=180)
    plt.close()

    save_dashboard(metrics, charts_dir)

    print_ok(f"Charts saved to: {charts_dir}")


# ---------------------------------------------------------------------
# Summary generation
# ---------------------------------------------------------------------


def build_summary(config: dict, metrics: list[dict], run_dir: Path) -> dict:
    losses = [float(m["loss"]) for m in metrics]
    gate_means = [float(m["gate_mean"]) for m in metrics]
    unique_slots = [float(m["unique_slots"]) for m in metrics]
    step_seconds = [float(m["step_seconds"]) for m in metrics]
    gpu_peak = [float(m["gpu_peak_gib"]) for m in metrics]

    summary = {
        "run_dir": str(run_dir),
        "config": config,
        "num_logged_points": len(metrics),
        "loss": {
            "first": losses[0] if losses else None,
            "final": safe_last(losses),
            "best": safe_min(losses),
        },
        "gate_mean": {
            "first": gate_means[0] if gate_means else None,
            "final": safe_last(gate_means),
            "max": safe_max(gate_means),
        },
        "unique_slots": {
            "final": safe_last(unique_slots),
            "max": safe_max(unique_slots),
        },
        "step_seconds": {
            "mean": sum(step_seconds) / len(step_seconds) if step_seconds else None,
            "max": safe_max(step_seconds),
        },
        "gpu_memory_gib": {
            "peak": safe_max(gpu_peak),
        },
    }

    return summary


def write_summary_markdown(summary: dict, path: Path):
    cfg = summary["config"]

    lines = []
    lines.append("# Memory-Augmented Qwen Run Summary")
    lines.append("")
    lines.append("## Config")
    lines.append("")
    lines.append(f"- Model: `{cfg['model_name']}`")
    lines.append(f"- Insert layer: `{cfg['insert_layer']}`")
    lines.append(f"- Memory slots: `{cfg['num_slots']}`")
    lines.append(f"- Key dim: `{cfg['key_dim']}`")
    lines.append(f"- Top-k: `{cfg['top_k']}`")
    lines.append(f"- Steps: `{cfg['steps']}`")
    lines.append(f"- Batch size: `{cfg['batch_size']}`")
    lines.append(f"- Train facts: `{cfg['train_facts']}`")
    lines.append(f"- Dense LR: `{cfg['lr_dense']}`")
    lines.append(f"- Sparse LR: `{cfg['lr_sparse']}`")
    lines.append(f"- Seed: `{cfg['seed']}`")
    lines.append("")
    lines.append("## Results")
    lines.append("")

    loss = summary["loss"]
    gate = summary["gate_mean"]
    slots = summary["unique_slots"]
    step_time = summary["step_seconds"]
    gpu = summary["gpu_memory_gib"]

    lines.append(f"- First logged loss: `{loss['first']}`")
    lines.append(f"- Final logged loss: `{loss['final']}`")
    lines.append(f"- Best logged loss: `{loss['best']}`")
    lines.append(f"- Final gate mean: `{gate['final']}`")
    lines.append(f"- Max gate mean: `{gate['max']}`")
    lines.append(f"- Final unique slots: `{slots['final']}`")
    lines.append(f"- Max unique slots: `{slots['max']}`")
    lines.append(f"- Mean step time: `{step_time['mean']}` seconds")
    lines.append(f"- Peak GPU memory: `{gpu['peak']}` GiB")
    lines.append("")
    lines.append("## Generated files")
    lines.append("")
    lines.append("- `metrics.csv`")
    lines.append("- `summary.json`")
    lines.append("- `charts/loss_curve.png`")
    lines.append("- `charts/gate_mean.png`")
    lines.append("- `charts/unique_slots.png`")
    lines.append("- `charts/gpu_memory.png`")
    lines.append("- `charts/step_time.png`")
    lines.append("- `charts/dashboard.png`")
    lines.append("- `checkpoints/memory.pt`")
    lines.append("- `checkpoints/memory_values.fp16.bin`")
    lines.append("")

    path.write_text("\n".join(lines), encoding="utf-8")


# ---------------------------------------------------------------------
# Menu input helpers
# ---------------------------------------------------------------------


def ask_str(prompt: str, default: str) -> str:
    value = input(color(f"{prompt} [{default}]: ", C.CYAN)).strip()
    return value if value else default


def ask_int(prompt: str, default: int) -> int:
    while True:
        value = input(color(f"{prompt} [{default}]: ", C.CYAN)).strip()

        if not value:
            return default

        try:
            return int(value)
        except ValueError:
            print_bad("Enter a valid integer.")


def ask_float(prompt: str, default: float) -> float:
    while True:
        value = input(color(f"{prompt} [{default}]: ", C.CYAN)).strip()

        if not value:
            return default

        try:
            return float(value)
        except ValueError:
            print_bad("Enter a valid number.")


def ask_yes_no(prompt: str, default: bool = True) -> bool:
    default_text = "y" if default else "n"

    while True:
        value = input(color(f"{prompt} [{default_text}]: ", C.CYAN)).strip().lower()

        if not value:
            return default

        if value in {"y", "yes"}:
            return True

        if value in {"n", "no"}:
            return False

        print_bad("Enter y or n.")


def default_config() -> dict:
    return {
        "model_name": "Qwen/Qwen2.5-0.5B",
        "insert_layer": 8,
        "num_slots": 1_000,
        "key_dim": 128,
        "top_k": 8,
        "steps": 3_000,
        "batch_size": 16,
        "train_facts": 100,
        "max_length": 96,
        "lr_dense": 3e-4,
        "lr_sparse": 1e-2,
        "seed": 1234,
        "log_every": 10,
        "run_name": "",
        "data_mode": "short_code",
    }


def quick_smoke_config() -> dict:
    cfg = default_config()
    cfg.update(
        {
            "num_slots": 2_000,
            "steps": 20,
            "batch_size": 2,
            "train_facts": 500,
            "log_every": 1,
            "run_name": "smoke_test",
        }
    )
    return cfg


def overfit_100_config() -> dict:
    cfg = default_config()
    cfg.update(
        {
            "run_name": "overfit_100_short_code",
            "num_slots": 1_000,
            "steps": 3_000,
            "batch_size": 16,
            "train_facts": 100,
            "top_k": 8,
            "lr_dense": 3e-4,
            "lr_sparse": 1e-2,
            "log_every": 10,
            "data_mode": "short_code",
        }
    )
    return cfg


def custom_config_menu() -> dict:
    print_header("Custom training config")

    cfg = default_config()

    cfg["run_name"] = ask_str("Run name, blank means timestamp", "")
    cfg["model_name"] = ask_str("Model name", cfg["model_name"])
    cfg["insert_layer"] = ask_int("Memory insert layer", cfg["insert_layer"])
    cfg["num_slots"] = ask_int("Number of memory slots", cfg["num_slots"])
    cfg["key_dim"] = ask_int("Key/query dimension", cfg["key_dim"])
    cfg["top_k"] = ask_int("Top-k memory rows per token", cfg["top_k"])
    cfg["steps"] = ask_int("Training steps", cfg["steps"])
    cfg["batch_size"] = ask_int("Batch size", cfg["batch_size"])
    cfg["train_facts"] = ask_int("Number of synthetic facts", cfg["train_facts"])
    cfg["max_length"] = ask_int("Max token length", cfg["max_length"])
    cfg["lr_dense"] = ask_float("Dense LR", cfg["lr_dense"])
    cfg["lr_sparse"] = ask_float("Sparse memory LR", cfg["lr_sparse"])
    cfg["seed"] = ask_int("Random seed", cfg["seed"])
    cfg["log_every"] = ask_int("Log every N steps", cfg["log_every"])
    cfg["data_mode"] = ask_str(
        "Data mode: word, short_code, full_code",
        cfg["data_mode"],
    )

    if cfg["data_mode"] not in {"word", "short_code", "full_code"}:
        print_warn("Invalid data mode. Falling back to short_code.")
        cfg["data_mode"] = "short_code"

    return cfg


def download_model_only_menu():
    print_header("Download model files only")

    model_name = ask_str("Model name", default_config()["model_name"])

    print(color(f"Model: {model_name}", C.MAGENTA))
    print(color(f"Cache dir: {HF_HUB_CACHE_DIR}", C.MAGENTA))

    print_header("Downloading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        model_name,
        cache_dir=str(HF_HUB_CACHE_DIR),
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print_ok("Tokenizer downloaded")

    print_header("Downloading base model")
    _ = AutoModelForCausalLM.from_pretrained(
        model_name,
        cache_dir=str(HF_HUB_CACHE_DIR),
        torch_dtype=torch.float32,
        device_map=None,
    )

    print_ok("Base model downloaded")
    print_ok("No training was started.")


# ---------------------------------------------------------------------
# Training
# ---------------------------------------------------------------------


def train_run(cfg: dict):
    run_dir = make_run_dir(cfg.get("run_name") or None)
    charts_dir = run_dir / "charts"
    checkpoints_dir = run_dir / "checkpoints"

    print_header("Starting memory-augmented Qwen run")
    print(color(f"Run dir: {run_dir}", C.MAGENTA))
    print(color(f"Model cache dir: {MODELS_DIR}", C.MAGENTA))

    random.seed(cfg["seed"])
    torch.manual_seed(cfg["seed"])

    if torch.cuda.is_available():
        torch.cuda.manual_seed_all(cfg["seed"])
        torch.cuda.reset_peak_memory_stats()

    device = "cuda" if torch.cuda.is_available() else "cpu"
    print(color(f"Device: {device}", C.GREEN if device == "cuda" else C.YELLOW))

    # Save config immediately so even failed runs have a record.
    run_config = dict(cfg)
    run_config["project_dir"] = str(PROJECT_DIR)
    run_config["models_dir"] = str(MODELS_DIR)
    run_config["run_dir"] = str(run_dir)
    run_config["device"] = device

    save_json(run_dir / "config.json", run_config)

    print_header("Loading tokenizer")
    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_name"],
        cache_dir=str(MODELS_DIR),
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    print_ok("Tokenizer loaded")

    print_header("Building model")

    memory_config = MemoryConfig(
        model_name=cfg["model_name"],
        insert_layer=cfg["insert_layer"],
        num_slots=cfg["num_slots"],
        key_dim=cfg["key_dim"],
        top_k=cfg["top_k"],
    )

    model = MemoryAugmentedLM(memory_config).to(device)
    model.train()

    trainable, frozen = count_params(model)

    print_ok(f"Trainable params: {trainable:,}")
    print_ok(f"Frozen params:    {frozen:,}")
    print_ok(f"Memory inserted after layer: {cfg['insert_layer']}")

    dense_params, sparse_params = split_params(model)

    opt_dense = AdamW(dense_params, lr=cfg["lr_dense"])
    opt_sparse = SparseAdam(sparse_params, lr=cfg["lr_sparse"])

    print_header("Creating synthetic dataset")
    examples = make_examples(
        cfg["train_facts"],
        offset=0,
        seed=cfg["seed"],
        mode=cfg.get("data_mode", "short_code"),
    )
    print_ok(f"Synthetic facts: {len(examples):,}")

    metrics = []
    metrics_path = run_dir / "metrics.csv"

    print_header("Training")

    # Deterministic cycling so all facts are repeatedly trained.
    order = list(range(len(examples)))
    random.shuffle(order)
    cursor = 0

    def next_batch_examples():
        nonlocal cursor, order

        batch = []

        while len(batch) < cfg["batch_size"]:
            if cursor >= len(order):
                random.shuffle(order)
                cursor = 0

            idx = order[cursor]
            cursor += 1
            batch.append(examples[idx])

        return batch

    for step in trange(cfg["steps"], desc="training"):
        step_start = time.time()

        batch_examples = next_batch_examples()

        batch = build_batch(
            tokenizer=tokenizer,
            examples=batch_examples,
            device=device,
            max_length=cfg["max_length"],
        )

        out = model(**batch)
        loss = out.loss

        opt_dense.zero_grad(set_to_none=True)
        opt_sparse.zero_grad(set_to_none=True)

        loss.backward()

        dense_grad_norm = torch.nn.utils.clip_grad_norm_(
            dense_params,
            max_norm=1.0,
        )

        opt_dense.step()
        opt_sparse.step()

        if device == "cuda":
            torch.cuda.synchronize()

        step_seconds = time.time() - step_start
        gpu_current_gib, gpu_peak_gib = get_gpu_memory_gib()

        should_log = (
            step % cfg["log_every"] == 0
            or step == cfg["steps"] - 1
        )

        if should_log:
            row = {
                "step": step,
                "loss": float(loss.item()),
                "unique_slots": int(model.memory.last_unique_ids),
                "gate_mean": float(model.memory.last_gate_mean),
                "dense_grad_norm": float(dense_grad_norm),
                "step_seconds": float(step_seconds),
                "gpu_current_gib": float(gpu_current_gib),
                "gpu_peak_gib": float(gpu_peak_gib),
                "lr_dense": float(cfg["lr_dense"]),
                "lr_sparse": float(cfg["lr_sparse"]),
            }

            metrics.append(row)

            print(
                color(
                    f"step={step} "
                    f"loss={row['loss']:.4f} "
                    f"unique_slots={row['unique_slots']} "
                    f"gate_mean={row['gate_mean']:.4f} "
                    f"grad_norm={row['dense_grad_norm']:.3f} "
                    f"step_s={row['step_seconds']:.3f} "
                    f"gpu_peak={row['gpu_peak_gib']:.2f}GiB",
                    C.WHITE,
                )
            )

            # Save during training too.
            # If the run crashes later, you still have partial logs.
            save_metrics_csv(metrics_path, metrics)

    print_header("Saving checkpoint")

    memory_path = checkpoints_dir / "memory.pt"
    values_path = checkpoints_dir / "memory_values.fp16.bin"

    model.save_memory(str(memory_path))
    model.export_values_fp16(str(values_path))

    print_ok(f"Saved memory checkpoint: {memory_path}")
    print_ok(f"Saved raw fp16 values:   {values_path}")

    print_header("Saving metrics and charts")

    save_metrics_csv(metrics_path, metrics)

    summary = build_summary(run_config, metrics, run_dir)
    save_json(run_dir / "summary.json", summary)
    write_summary_markdown(summary, run_dir / "summary.md")

    create_charts(metrics, run_dir)

    print_header("Run complete")

    print_ok(f"Run folder: {run_dir}")
    print_ok(f"Metrics CSV: {metrics_path}")
    print_ok(f"Summary: {run_dir / 'summary.md'}")
    print_ok(f"Dashboard: {charts_dir / 'dashboard.png'}")

    final_loss = summary["loss"]["final"]
    best_loss = summary["loss"]["best"]
    final_gate = summary["gate_mean"]["final"]
    max_unique = summary["unique_slots"]["max"]

    print()
    print(color("Final quick read:", C.BOLD + C.CYAN))
    print(f"  Final loss:       {final_loss}")
    print(f"  Best loss:        {best_loss}")
    print(f"  Final gate mean:  {final_gate}")
    print(f"  Max unique slots: {max_unique}")
    print()

    if final_gate is not None and final_gate < 0.01:
        print_warn("Gate is almost closed. Memory may be getting ignored.")

    if max_unique is not None and max_unique < max(10, cfg["top_k"] * 2):
        print_warn("Very few unique slots used. Router may be collapsing.")

    return run_dir


# ---------------------------------------------------------------------
# Plot-only mode
# ---------------------------------------------------------------------


def load_metrics_csv(path: Path) -> list[dict]:
    if not path.exists():
        raise FileNotFoundError(f"Missing metrics file: {path}")

    rows = []

    with path.open("r", encoding="utf-8") as f:
        reader = csv.DictReader(f)

        for row in reader:
            rows.append(row)

    return rows


def regenerate_charts_menu():
    print_header("Regenerate charts from existing run")

    if not RUNS_DIR.exists():
        print_bad("No runs directory found.")
        return

    run_dirs = sorted([p for p in RUNS_DIR.iterdir() if p.is_dir()])

    if not run_dirs:
        print_bad("No runs found.")
        return

    for i, p in enumerate(run_dirs, start=1):
        print(color(f"{i}. {p.name}", C.WHITE))

    choice = ask_int("Choose run number", 1)

    if choice < 1 or choice > len(run_dirs):
        print_bad("Invalid run number.")
        return

    run_dir = run_dirs[choice - 1]
    metrics_path = run_dir / "metrics.csv"

    metrics = load_metrics_csv(metrics_path)
    create_charts(metrics, run_dir)

    print_ok(f"Charts regenerated for: {run_dir}")


# ---------------------------------------------------------------------
# Main menu
# ---------------------------------------------------------------------


def main_menu():
    while True:
        print_header("Memory-Augmented Qwen Research Runner")

        print(color("1. Quick smoke test", C.GREEN))
        print(color("2. Overfit 100 facts test", C.CYAN))
        print(color("3. Full default training run", C.BLUE))
        print(color("4. Custom training run", C.MAGENTA))
        print(color("5. Download model files only", C.BLUE))
        print(color("6. Regenerate charts from existing run", C.YELLOW))
        print(color("7. Show folders", C.WHITE))
        print(color("0. Exit", C.RED))
        print()

        choice = input(color("Choose option: ", C.BOLD + C.CYAN)).strip()

        if choice == "1":
            cfg = quick_smoke_config()

            print_warn("Smoke test only checks that the pipeline runs.")
            print_warn("It will not prove the research idea.")
            train_run(cfg)

        elif choice == "2":
            cfg = overfit_100_config()
            print_warn("This is the real first research test.")
            print_warn("Goal: prove memory can overfit 100 synthetic bindings.")
            train_run(cfg)

        elif choice == "3":
            cfg = default_config()
            train_run(cfg)

        elif choice == "4":
            cfg = custom_config_menu()

            print_header("Confirm config")
            print(json.dumps(cfg, indent=2))

            if ask_yes_no("Start this run?", True):
                train_run(cfg)
            else:
                print_warn("Run cancelled.")

        elif choice == "5":
            download_model_only_menu()

        elif choice == "6":
            regenerate_charts_menu()

        elif choice == "7":
            print_header("Project folders")
            print(f"Project dir: {PROJECT_DIR}")
            print(f"Models dir:  {MODELS_DIR}")
            print(f"Runs dir:    {RUNS_DIR}")

        elif choice == "0":
            print_ok("Exiting.")
            break

        else:
            print_bad("Invalid choice.")


if __name__ == "__main__":
    main_menu()