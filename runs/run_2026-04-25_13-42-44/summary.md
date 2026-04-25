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
- Seed: `1234`

## Results

- First logged loss: `4.1203413009643555`
- Final logged loss: `1.6524241800652817e-05`
- Best logged loss: `1.4328160432341974e-05`
- Final gate mean: `0.7343170642852783`
- Max gate mean: `0.8548969626426697`
- Final unique slots: `314.0`
- Max unique slots: `335.0`
- Mean step time: `0.20092033547816482` seconds
- Peak GPU memory: `3.3208017349243164` GiB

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
