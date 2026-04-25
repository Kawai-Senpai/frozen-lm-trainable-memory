import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
from pathlib import Path


# ---------------------------------------------------------------------------
# ANSI terminal colours
# ---------------------------------------------------------------------------

class C:
    RESET = "\033[0m"; BOLD = "\033[1m"
    RED = "\033[91m";  GREEN = "\033[92m"; YELLOW = "\033[93m"
    BLUE = "\033[94m"; MAGENTA = "\033[95m"; CYAN = "\033[96m"
    WHITE = "\033[97m"; GRAY = "\033[90m"


def color(text: str, c: str) -> str:
    return f"{c}{text}{C.RESET}"


def print_header(title: str) -> None:
    print(); print(color("=" * 72, C.CYAN))
    print(color(title, C.BOLD + C.CYAN))
    print(color("=" * 72, C.CYAN))


def print_ok(text: str)   -> None: print(color(f"[OK]   {text}", C.GREEN))
def print_warn(text: str) -> None: print(color(f"[WARN] {text}", C.YELLOW))
def print_bad(text: str)  -> None: print(color(f"[BAD]  {text}", C.RED))


# ---------------------------------------------------------------------------
# Chart helpers
# ---------------------------------------------------------------------------

def _moving_average(values: list[float], window: int = 25) -> list[float]:
    out = []
    for i in range(len(values)):
        chunk = values[max(0, i - window + 1): i + 1]
        out.append(sum(chunk) / len(chunk))
    return out


def save_dashboard(metrics: list[dict], charts_dir: Path) -> None:
    if not metrics:
        return

    steps  = [int(m["step"])          for m in metrics]
    losses = [float(m["loss"])         for m in metrics]
    gates  = [float(m["gate_mean"])    for m in metrics]
    slots  = [float(m["unique_slots"]) for m in metrics]
    times  = [float(m["step_seconds"]) for m in metrics]
    gpus   = [float(m["gpu_peak_gib"]) for m in metrics]

    fig, axs = plt.subplots(2, 3, figsize=(18, 10))

    axs[0, 0].plot(steps, losses, lw=1.5, label="raw")
    axs[0, 0].plot(steps, _moving_average(losses), lw=2.2, label="moving avg")
    axs[0, 0].set(title="Training Loss", xlabel="Step", ylabel="Loss")
    axs[0, 0].grid(alpha=0.3); axs[0, 0].legend()

    axs[0, 1].plot(steps, gates, lw=1.5)
    axs[0, 1].set(title="Memory Gate Mean", xlabel="Step", ylabel="Gate Mean")
    axs[0, 1].grid(alpha=0.3)

    axs[0, 2].plot(steps, slots, lw=1.5)
    axs[0, 2].set(title="Unique Memory Slots Used", xlabel="Step", ylabel="Unique Slots")
    axs[0, 2].grid(alpha=0.3)

    axs[1, 0].plot(steps, times, lw=1.5)
    axs[1, 0].set(title="Step Time", xlabel="Step", ylabel="Seconds")
    axs[1, 0].grid(alpha=0.3)

    axs[1, 1].plot(steps, gpus, lw=1.5)
    axs[1, 1].set(title="Peak GPU Memory", xlabel="Step", ylabel="GiB")
    axs[1, 1].grid(alpha=0.3)

    axs[1, 2].axis("off")
    summary_text = (
        "Run Summary\n\n"
        f"Final loss:  {losses[-1]:.4f}\n"
        f"Best loss:   {min(losses):.4f}\n"
        f"Final gate:  {gates[-1]:.4f}\n"
        f"Max slots:   {max(slots):.0f}\n"
        f"Peak GPU:    {max(gpus):.2f} GiB\n"
    )
    axs[1, 2].text(0.05, 0.95, summary_text, va="top", ha="left",
                   fontsize=13, family="monospace")

    fig.suptitle("Memory-Augmented Qwen Training Dashboard", fontsize=18)
    fig.tight_layout()
    charts_dir.mkdir(parents=True, exist_ok=True)
    fig.savefig(charts_dir / "dashboard.png", dpi=180)
    plt.close(fig)


def save_all_charts(metrics: list[dict], run_dir: Path) -> None:
    if not metrics:
        return

    charts_dir = run_dir / "charts"
    charts_dir.mkdir(parents=True, exist_ok=True)

    steps  = [int(m["step"])          for m in metrics]
    losses = [float(m["loss"])         for m in metrics]
    gates  = [float(m["gate_mean"])    for m in metrics]
    slots  = [float(m["unique_slots"]) for m in metrics]
    times  = [float(m["step_seconds"]) for m in metrics]
    cur_g  = [float(m["gpu_current_gib"]) for m in metrics]
    peak_g = [float(m["gpu_peak_gib"])    for m in metrics]

    def _line(x, y, path, title, xlabel, ylabel, smooth=False):
        plt.figure(figsize=(10, 6))
        plt.plot(x, y, lw=1.5, label="raw")
        if smooth and len(y) >= 5:
            plt.plot(x, _moving_average(y), lw=2.5, label="moving avg")
        plt.title(title); plt.xlabel(xlabel); plt.ylabel(ylabel)
        plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
        plt.savefig(path, dpi=180); plt.close()

    _line(steps, losses, charts_dir / "loss_curve.png",  "Training Loss",      "Step", "Loss",      smooth=True)
    _line(steps, gates,  charts_dir / "gate_mean.png",   "Memory Gate Mean",   "Step", "Gate Mean", smooth=True)
    _line(steps, slots,  charts_dir / "unique_slots.png","Unique Slots Used",  "Step", "Unique Slots")
    _line(steps, times,  charts_dir / "step_time.png",   "Training Step Time", "Step", "Seconds",   smooth=True)

    plt.figure(figsize=(10, 6))
    plt.plot(steps, cur_g,  lw=1.5, label="current")
    plt.plot(steps, peak_g, lw=1.5, label="peak")
    plt.title("GPU Memory"); plt.xlabel("Step"); plt.ylabel("GiB")
    plt.grid(alpha=0.3); plt.legend(); plt.tight_layout()
    plt.savefig(charts_dir / "gpu_memory.png", dpi=180); plt.close()

    save_dashboard(metrics, charts_dir)
    print_ok(f"Charts saved to: {charts_dir}")
