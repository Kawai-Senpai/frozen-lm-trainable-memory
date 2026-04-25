# Memory-Augmented Qwen Run Summary

## Config

- Model: `Qwen/Qwen2.5-0.5B`
- Insert layer: `8`
- Memory slots: `1000`
- Key dim: `128`
- Top-k: `8`
- Steps: `5000`
- Batch size: `16`
- Train facts: `100`
- Dense LR: `0.0003`
- Sparse LR: `0.01`
- Seed: `1234`

## Results

- First logged loss: `3.6511318683624268`
- Final logged loss: `1.1372241715434939e-05`
- Best logged loss: `9.082137694349512e-06`
- Final gate mean: `0.6971800923347473`
- Max gate mean: `0.8513320088386536`
- Final unique slots: `366.0`
- Max unique slots: `387.0`
- Mean step time: `0.20796006644319392` seconds
- Peak GPU memory: `3.432663917541504` GiB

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
