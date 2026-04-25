"""
Core training loop.

Takes a flat config dict (matching the YAML schema) and returns the run directory.
"""

import json
import random
import time
from datetime import datetime
from pathlib import Path

import torch
from transformers import AutoTokenizer

from ..config import ModelConfig
from ..data.synthetic import make_examples, build_batch
from ..model_wrapper import MemoryAugmentedLM
from ..utils.device import get_device, get_gpu_memory_gib, reset_peak_memory
from ..utils.io import save_json, save_csv
from ..utils.paths import EXPERIMENTS_DIR, HF_HUB_CACHE_DIR
from ..utils.seeds import set_seed
from .logging_utils import print_header, print_ok, save_all_charts
from .optimizers import build_optimizers, split_params


def _now() -> str:
    return datetime.now().strftime("%Y-%m-%d_%H-%M-%S")


def _make_run_dir(run_name: str) -> Path:
    name = (run_name.strip().replace(" ", "_") or f"run_{_now()}")
    run_dir = EXPERIMENTS_DIR / name
    (run_dir / "charts").mkdir(parents=True, exist_ok=True)
    (run_dir / "checkpoints").mkdir(parents=True, exist_ok=True)
    return run_dir


def _count_params(model) -> tuple[int, int]:
    trainable = sum(p.numel() for p in model.parameters() if p.requires_grad)
    frozen    = sum(p.numel() for p in model.parameters() if not p.requires_grad)
    return trainable, frozen


def _build_summary(run_config: dict, metrics: list[dict], run_dir: Path) -> dict:
    losses = [float(m["loss"]) for m in metrics]
    gates  = [float(m["gate_mean"]) for m in metrics]
    slots  = [float(m["unique_slots"]) for m in metrics]
    times  = [float(m["step_seconds"]) for m in metrics]
    gpus   = [float(m["gpu_peak_gib"]) for m in metrics]

    return {
        "run_dir": str(run_dir),
        "config": run_config,
        "num_logged_points": len(metrics),
        "loss":           {"first": losses[0] if losses else None, "final": losses[-1] if losses else None, "best": min(losses) if losses else None},
        "gate_mean":      {"final": gates[-1]  if gates  else None, "max": max(gates)  if gates  else None},
        "unique_slots":   {"final": slots[-1]  if slots  else None, "max": max(slots)  if slots  else None},
        "step_seconds":   {"mean": sum(times) / len(times) if times else None, "max": max(times) if times else None},
        "gpu_memory_gib": {"peak": max(gpus) if gpus else None},
    }


def _write_summary_md(summary: dict, path: Path) -> None:
    cfg = summary["config"]
    lines = [
        "# Memory-Augmented Qwen Run Summary", "",
        "## Config", "",
        f"- Model: `{cfg['model_name']}`",
        f"- Insert layer: `{cfg['insert_layer']}`",
        f"- Memory slots: `{cfg['num_slots']}`",
        f"- Key dim: `{cfg['key_dim']}`",
        f"- Top-k: `{cfg['top_k']}`",
        f"- Steps: `{cfg['steps']}`",
        f"- Batch size: `{cfg['batch_size']}`",
        f"- Train facts: `{cfg['train_facts']}`",
        f"- Dense LR: `{cfg['lr_dense']}`",
        f"- Sparse LR: `{cfg['lr_sparse']}`",
        f"- Seed: `{cfg['seed']}`",
        f"- Data mode: `{cfg['data_mode']}`",
        "", "## Results", "",
    ]
    loss  = summary["loss"]
    gate  = summary["gate_mean"]
    slots = summary["unique_slots"]
    lines += [
        f"- Final loss: `{loss['final']}`",
        f"- Best loss:  `{loss['best']}`",
        f"- Final gate mean: `{gate['final']}`",
        f"- Max unique slots: `{slots['max']}`",
    ]
    path.write_text("\n".join(lines), encoding="utf-8")


def train(cfg: dict) -> Path:
    """
    Run one training experiment described by `cfg` (flat dict matching YAML schema).
    Returns the experiment directory path.
    """
    run_dir         = _make_run_dir(cfg.get("run_name", ""))
    checkpoints_dir = run_dir / "checkpoints"
    metrics_path    = run_dir / "metrics.csv"

    device = get_device()
    reset_peak_memory()
    set_seed(cfg["seed"])

    # Persist config immediately so failed runs still have a record.
    run_config = {**cfg, "device": device, "run_dir": str(run_dir)}
    save_json(run_dir / "config.json", run_config)

    print_header(f"Run: {run_dir.name}")

    tokenizer = AutoTokenizer.from_pretrained(
        cfg["model_name"], cache_dir=str(HF_HUB_CACHE_DIR)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    model_cfg = ModelConfig(
        model_name=cfg["model_name"],
        insert_layer=cfg["insert_layer"],
        num_slots=cfg["num_slots"],
        key_dim=cfg["key_dim"],
        top_k=cfg["top_k"],
    )
    model = MemoryAugmentedLM(model_cfg, cache_dir=str(HF_HUB_CACHE_DIR)).to(device)
    model.train()

    trainable, frozen = _count_params(model)
    print_ok(f"Trainable: {trainable:,}  Frozen: {frozen:,}")

    opt_dense, opt_sparse = build_optimizers(model, cfg["lr_dense"], cfg["lr_sparse"])
    dense_params, _ = split_params(model)

    examples = make_examples(
        cfg["train_facts"], offset=0, seed=cfg["seed"], mode=cfg.get("data_mode", "short_code")
    )
    print_ok(f"Synthetic facts: {len(examples)}")

    metrics: list[dict] = []
    order = list(range(len(examples)))
    random.shuffle(order)
    cursor = 0

    def next_batch():
        nonlocal cursor, order
        batch = []
        while len(batch) < cfg["batch_size"]:
            if cursor >= len(order):
                random.shuffle(order)
                cursor = 0
            batch.append(examples[order[cursor]])
            cursor += 1
        return batch

    try:
        from tqdm import trange
        step_iter = trange(cfg["steps"], desc="training")
    except ImportError:
        step_iter = range(cfg["steps"])

    for step in step_iter:
        t0 = time.time()

        batch = build_batch(
            tokenizer, next_batch(), device=device, max_length=cfg.get("max_length", 96)
        )
        out  = model(**batch)
        loss = out.loss

        opt_dense.zero_grad(set_to_none=True)
        opt_sparse.zero_grad(set_to_none=True)
        loss.backward()

        grad_norm = torch.nn.utils.clip_grad_norm_(dense_params, 1.0)
        opt_dense.step()
        opt_sparse.step()

        if device == "cuda":
            torch.cuda.synchronize()

        step_s = time.time() - t0
        gpu_cur, gpu_peak = get_gpu_memory_gib()

        log_every = cfg.get("log_every", 10)
        if step % log_every == 0 or step == cfg["steps"] - 1:
            row = {
                "step": step,
                "loss": float(loss.item()),
                "unique_slots": int(model.memory.last_unique_ids),
                "gate_mean": float(model.memory.last_gate_mean),
                "dense_grad_norm": float(grad_norm),
                "step_seconds": float(step_s),
                "gpu_current_gib": float(gpu_cur),
                "gpu_peak_gib": float(gpu_peak),
                "lr_dense": float(cfg["lr_dense"]),
                "lr_sparse": float(cfg["lr_sparse"]),
            }
            metrics.append(row)
            save_csv(metrics_path, metrics)

    model.save_memory(checkpoints_dir / "memory.pt")
    model.export_values_fp16(checkpoints_dir / "memory_values.fp16.bin")
    print_ok(f"Checkpoint saved: {checkpoints_dir / 'memory.pt'}")

    save_csv(metrics_path, metrics)
    summary = _build_summary(run_config, metrics, run_dir)
    save_json(run_dir / "summary.json", summary)
    _write_summary_md(summary, run_dir / "summary.md")

    save_all_charts(metrics, run_dir)
    print_ok(f"Run complete: {run_dir}")
    return run_dir
