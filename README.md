# Trainable Memory for Language Models

A frozen Qwen2.5-0.5B language model augmented with a trainable vector memory
injected as a residual update into one transformer layer. The memory system
learns to bind arbitrary key-value facts that the base model was never trained on.

---

## Quick start

```bash
# 1. Install dependencies
pip install torch --index-url https://download.pytorch.org/whl/cu128
pip install -r requirements.txt

# 2. Install the package in editable mode
pip install -e .

# 3. Train (reproduces the main result: 100 facts, short_code, seed 1234)
python scripts/train.py --config configs/overfit_100_short_code_seed1234.yaml

# 4. Evaluate the trained run
python scripts/evaluate.py --run experiments/overfit_100_short_code_seed1234

# 5. Rebuild paper tables and figures from all completed runs
python scripts/summarize_runs.py
python scripts/plot_runs.py
```

All model files are stored in `models/` (excluded from Git).
All run output is stored in `experiments/` (checkpoints excluded from Git).
Paper-ready tables and figures are written to `results/`.

---

## Reproducing the main result

The three successful runs that appear in the paper table are:

| Config file | Seed | Mode | Expected seen acc | Expected unseen acc |
|---|---|---|---|---|
| `overfit_100_short_code_seed1234.yaml` | 1234 | short\_code | 1.00 | 0.00 |
| `overfit_100_short_code_seed2025.yaml` | 2025 | short\_code | 1.00 | 0.00 |
| `overfit_100_short_code_seed777.yaml`  |  777 | short\_code | 1.00 | 0.00 |
| `overfit_100_full_code_seed1234.yaml`  | 1234 | full\_code  | 1.00 | 0.00 |

Run each with:
```bash
python scripts/train.py --config configs/<name>.yaml
python scripts/evaluate.py --run experiments/<name>
```

---

## Repository layout

```
configs/           # One YAML file per experiment -- defines every hyperparameter
src/memory_lm/    # Library code (import as `from memory_lm.xxx import ...`)
  config.py        # ModelConfig, TrainConfig dataclasses
  memory.py        # TrainableMemory module
  model_wrapper.py # MemoryAugmentedLM (loads Qwen, freezes it, injects memory)
  disk_table.py    # DiskValueTable (disk-backed inference, not used in main exps)
  data/            # Synthetic dataset generation
  training/        # Training loop, optimizers, chart logging
  evaluation/      # Exact-match eval, loss eval, generation helpers
  analysis/        # Collect runs -> paper tables and figures
  utils/           # paths, seeds, IO, device helpers
scripts/           # Thin CLI wrappers over library code
experiments/              # Raw experiment output (one dir per run)
results/           # Cleaned tables and figures for the paper
tests/             # Unit tests (pytest)
```

---

## Dataset

Facts are generated deterministically from a seeded RNG:

```
ENTITY-000042  ->  FROST-32   (short_code mode)
ENTITY-000042  ->  FROST-3932 (full_code mode)
```

**Split convention** (fixed across all experiments):
- Seen IDs: `0` to `train_facts - 1` (default: 0-99)
- Unseen IDs: `20000` onward

The exact mapping for any (entity_id, seed, mode) triple is given by
`src/memory_lm/data/synthetic.py:make_fact`.

---

## Architecture

```
Qwen hidden state h  [B, T, 896]
        │
   MemoryRouter  →  query q  [B, T, 128]
        │
   cosine search over keys  [20000, 128]
        │
   top-k=8 slot IDs + softmax weights
        │
   value table lookup  [B, T, 8, 896]
        │
   weighted sum  →  mixed  [B, T, 896]
        │
   value_proj  →  delta  [B, T, 896]
        │
   gate (sigmoid scalar per token)
        │
   h_new = h + gate * delta
```

Memory is injected after transformer layer 8. All Qwen weights are frozen.
Only the router, keys, value table, value projection, and gate are trained.

---

## Running tests

```bash
pytest tests/
```

Tests cover: synthetic data determinism, code extraction regex,
memory output shapes, and label masking.

---

## Hardware

Experiments run on a single GPU. The 100-fact runs complete in ~5 minutes
on a consumer GPU with 8 GiB VRAM.
