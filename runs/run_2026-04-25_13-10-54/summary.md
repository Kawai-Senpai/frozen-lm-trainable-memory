# Memory-Augmented Qwen Run Summary

## Config

- Model: `Qwen/Qwen2.5-0.5B`
- Insert layer: `8`
- Memory slots: `20000`
- Key dim: `128`
- Top-k: `4`
- Steps: `800`
- Batch size: `8`
- Train facts: `10000`
- Dense LR: `0.0001`
- Sparse LR: `0.003`
- Seed: `1234`

## Results

- First logged loss: `3.8193485736846924`
- Final logged loss: `1.3546288013458252`
- Best logged loss: `1.2707773447036743`
- Final gate mean: `0.79709792137146`
- Max gate mean: `0.8204663991928101`
- Final unique slots: `137.0`
- Max unique slots: `181.0`
- Mean step time: `0.13049955545745281` seconds
- Peak GPU memory: `2.8742618560791016` GiB

## Generated files

- `metrics.csv`
- `summary.json`
- `charts/loss_curve.png`
- `charts/gate_mean.png`
- `charts/unique_slots.png`
- `charts/gpu_memory.png`
- `charts/step_time.png`
- `charts/dashboard.png`
- `checkpoints/memory.pt`
- `checkpoints/memory_values.fp16.bin`
