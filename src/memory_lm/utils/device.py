import torch


def get_device() -> str:
    return "cuda" if torch.cuda.is_available() else "cpu"


def reset_peak_memory() -> None:
    if torch.cuda.is_available():
        torch.cuda.reset_peak_memory_stats()


def get_gpu_memory_gib() -> tuple[float, float]:
    """Return (current_allocated_gib, peak_allocated_gib). Both 0.0 if no GPU."""
    if not torch.cuda.is_available():
        return 0.0, 0.0
    factor = 1024 ** 3
    return (
        torch.cuda.memory_allocated() / factor,
        torch.cuda.max_memory_allocated() / factor,
    )
