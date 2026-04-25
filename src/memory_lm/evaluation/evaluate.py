import csv
from pathlib import Path

import torch

from ..data.synthetic import make_fact, UNSEEN_START_ID
from ..utils.io import save_json
from .generate import generate_answer, extract_code
from .metrics import evaluate_loss


@torch.no_grad()
def evaluate_exact_match(
    model,
    tokenizer,
    device: str,
    start_id: int,
    num_facts: int,
    seed: int,
    data_mode: str,
    max_new_tokens: int = 16,
    save_path: Path | None = None,
) -> float:
    """
    Run greedy generation on `num_facts` facts and measure exact-match accuracy.
    Optionally write per-example results to `save_path` (CSV).
    """
    correct = 0
    rows = []

    for i in range(num_facts):
        fact = make_fact(start_id + i, seed=seed, mode=data_mode)
        output = generate_answer(model, tokenizer, device, fact["prompt"], max_new_tokens)
        predicted = extract_code(output, data_mode)
        is_correct = predicted == fact["code"]
        if is_correct:
            correct += 1
        rows.append({
            "fact_id": start_id + i,
            "entity": fact["entity"],
            "expected": fact["code"],
            "predicted": predicted or "",
            "raw_output": output,
            "correct": int(is_correct),
        })

    if save_path is not None:
        save_path.parent.mkdir(parents=True, exist_ok=True)
        with save_path.open("w", newline="", encoding="utf-8") as f:
            writer = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
            writer.writeheader()
            writer.writerows(rows)

    return correct / max(1, num_facts)


def evaluate_run(
    run_dir: Path,
    num_facts: int = 50,
    loss_facts: int = 128,
    max_new_tokens: int = 16,
    batch_size: int = 8,
    cache_dir: str | None = None,
) -> dict:
    """
    Load a trained run, run seen/unseen exact-match and loss evaluation,
    write results under run_dir/test_results/, and return a summary dict.
    """
    import json
    from transformers import AutoTokenizer
    from ..model_wrapper import MemoryAugmentedLM
    from ..utils.paths import HF_HUB_CACHE_DIR

    config_path = run_dir / "config.json"
    run_cfg = json.loads(config_path.read_text(encoding="utf-8"))
    seed      = int(run_cfg.get("seed", 1234))
    data_mode = run_cfg.get("data_mode", "short_code")

    cache = cache_dir or str(HF_HUB_CACHE_DIR)

    model = MemoryAugmentedLM.load_from_checkpoint(
        run_dir / "checkpoints" / "memory.pt",
        cache_dir=cache,
    )

    device = "cuda" if __import__("torch").cuda.is_available() else "cpu"
    model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        run_cfg["model_name"], cache_dir=cache
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    results_dir = run_dir / "test_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    seen_acc = evaluate_exact_match(
        model, tokenizer, device,
        start_id=0, num_facts=num_facts,
        seed=seed, data_mode=data_mode,
        max_new_tokens=max_new_tokens,
        save_path=results_dir / "seen_exact_match.csv",
    )
    unseen_acc = evaluate_exact_match(
        model, tokenizer, device,
        start_id=UNSEEN_START_ID, num_facts=num_facts,
        seed=seed, data_mode=data_mode,
        max_new_tokens=max_new_tokens,
        save_path=results_dir / "unseen_exact_match.csv",
    )

    seen_on   = evaluate_loss(model, tokenizer, device, 0,                loss_facts, seed, data_mode, batch_size, True)
    seen_off  = evaluate_loss(model, tokenizer, device, 0,                loss_facts, seed, data_mode, batch_size, False)
    unseen_on = evaluate_loss(model, tokenizer, device, UNSEEN_START_ID,  loss_facts, seed, data_mode, batch_size, True)
    unseen_off= evaluate_loss(model, tokenizer, device, UNSEEN_START_ID,  loss_facts, seed, data_mode, batch_size, False)

    exact_summary = {
        "seen_start_id": 0,
        "unseen_start_id": UNSEEN_START_ID,
        "num_facts_per_split": num_facts,
        "seen_accuracy": seen_acc,
        "unseen_accuracy": unseen_acc,
        "max_new_tokens": max_new_tokens,
    }
    loss_summary = {
        "num_facts_per_split": loss_facts,
        "batch_size": batch_size,
        "seen_with_memory": seen_on,
        "seen_without_memory": seen_off,
        "unseen_with_memory": unseen_on,
        "unseen_without_memory": unseen_off,
    }
    save_json(results_dir / "exact_match_summary.json", exact_summary)
    save_json(results_dir / "loss_eval_memory_on_off.json", loss_summary)

    return {
        "run_dir": str(run_dir),
        "run_name": run_dir.name,
        "seed": seed,
        "data_mode": data_mode,
        **exact_summary,
        **{k: v for k, v in loss_summary.items() if k not in exact_summary},
    }
