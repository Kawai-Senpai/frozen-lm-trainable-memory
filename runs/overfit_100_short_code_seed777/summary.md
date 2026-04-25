# Memory-Augmented Qwen Run Summary

## Config

- Model: `Qwen/Qwen2.5-0.5B`
- Insert layer: `8`
- Memory slots: `1000`
- Key dim: `128`
- Top-k: `8`
- Steps: `3000`
- Batch size: `16`
- Train facts: `100`
- Dense LR: `0.0003`
- Sparse LR: `0.01`
- Seed: `777`

## Results

- First logged loss: `4.1061601638793945`
- Final logged loss: `2.806568045343738e-05`
- Best logged loss: `2.025211142608896e-05`
- Final gate mean: `0.6760398745536804`
- Max gate mean: `0.8295727968215942`
- Final unique slots: `289.0`
- Max unique slots: `317.0`
- Mean step time: `0.2017408858898074` seconds
- Peak GPU memory: `3.3222475051879883` GiB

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
