# experiments/

Raw experiment output. Each subdirectory is one training run.

## Directory layout per run

```
experiments/<run_name>/
  config.json                  # full config snapshot (written at start)
  metrics.csv                  # per-step training metrics
  summary.json                 # aggregate stats (loss, gate, slots, GPU)
  summary.md                   # human-readable version of summary.json
  charts/
    loss_curve.png
    gate_mean.png
    unique_slots.png
    step_time.png
    gpu_memory.png
    dashboard.png              # 2x3 subplot overview
  checkpoints/
    memory.pt                  # trainable memory weights (router, keys, values, gate)
    memory_values.fp16.bin     # raw fp16 value table for disk-backed inference
  test_results/
    seen_exact_match.csv       # per-fact generation results (IDs 0..train_facts-1)
    unseen_exact_match.csv     # per-fact generation results (IDs 20000+)
    exact_match_summary.json   # seen/unseen accuracy
    loss_eval_memory_on_off.json  # seen/unseen loss with memory enabled vs disabled
```

## Note on Git

Checkpoints (`.pt`, `.bin`) are excluded from Git via `.gitignore`.
To share a run, upload `config.json`, `metrics.csv`, `summary.json`,
and the `test_results/` folder — that is everything needed to reproduce
the paper table row.
