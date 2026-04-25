import json
from pathlib import Path

import torch

from synthetic_data import make_examples, build_batch
from test import exact_match_eval, load_trained_model
from train import train_run


def loss_for_range(model, tokenizer, device, seed, data_mode, start_id, num_facts, batch_size, memory_enabled):
    model.memory.enabled = memory_enabled
    examples = make_examples(num_facts, offset=start_id, seed=seed, mode=data_mode)

    losses = []
    with torch.no_grad():
        for i in range(0, len(examples), batch_size):
            batch_examples = examples[i:i + batch_size]
            batch = build_batch(
                tokenizer=tokenizer,
                examples=batch_examples,
                device=device,
            )
            out = model(**batch)
            losses.append(float(out.loss.detach().cpu()))

    return sum(losses) / max(1, len(losses))


def evaluate_run(run_dir: Path, seed: int, data_mode: str, max_new_tokens: int = 16):
    model, tokenizer, _, device = load_trained_model(run_dir)

    results_dir = run_dir / "test_results"
    results_dir.mkdir(parents=True, exist_ok=True)

    seen_csv = results_dir / "seen_exact_match.csv"
    unseen_csv = results_dir / "unseen_exact_match.csv"

    seen_acc = exact_match_eval(
        model=model,
        tokenizer=tokenizer,
        device=device,
        start_id=0,
        num_facts=50,
        seed=seed,
        data_mode=data_mode,
        max_new_tokens=max_new_tokens,
        save_path=seen_csv,
    )

    unseen_acc = exact_match_eval(
        model=model,
        tokenizer=tokenizer,
        device=device,
        start_id=20_000,
        num_facts=50,
        seed=seed,
        data_mode=data_mode,
        max_new_tokens=max_new_tokens,
        save_path=unseen_csv,
    )

    seen_with_memory = loss_for_range(
        model=model,
        tokenizer=tokenizer,
        device=device,
        seed=seed,
        data_mode=data_mode,
        start_id=0,
        num_facts=128,
        batch_size=8,
        memory_enabled=True,
    )
    seen_without_memory = loss_for_range(
        model=model,
        tokenizer=tokenizer,
        device=device,
        seed=seed,
        data_mode=data_mode,
        start_id=0,
        num_facts=128,
        batch_size=8,
        memory_enabled=False,
    )
    unseen_with_memory = loss_for_range(
        model=model,
        tokenizer=tokenizer,
        device=device,
        seed=seed,
        data_mode=data_mode,
        start_id=20_000,
        num_facts=128,
        batch_size=8,
        memory_enabled=True,
    )
    unseen_without_memory = loss_for_range(
        model=model,
        tokenizer=tokenizer,
        device=device,
        seed=seed,
        data_mode=data_mode,
        start_id=20_000,
        num_facts=128,
        batch_size=8,
        memory_enabled=False,
    )

    model.memory.enabled = True

    exact_summary = {
        "seen_start_id": 0,
        "unseen_start_id": 20_000,
        "num_facts_per_split": 50,
        "seen_accuracy": seen_acc,
        "unseen_accuracy": unseen_acc,
        "max_new_tokens": max_new_tokens,
    }
    (results_dir / "exact_match_summary.json").write_text(
        json.dumps(exact_summary, indent=2),
        encoding="utf-8",
    )

    loss_summary = {
        "num_facts_per_split": 128,
        "batch_size": 8,
        "seen_with_memory": seen_with_memory,
        "seen_without_memory": seen_without_memory,
        "unseen_with_memory": unseen_with_memory,
        "unseen_without_memory": unseen_without_memory,
    }
    (results_dir / "loss_eval_memory_on_off.json").write_text(
        json.dumps(loss_summary, indent=2),
        encoding="utf-8",
    )

    return {
        "run_dir": str(run_dir),
        "seed": seed,
        "data_mode": data_mode,
        "seen_accuracy": seen_acc,
        "unseen_accuracy": unseen_acc,
        "seen_with_memory": seen_with_memory,
        "seen_without_memory": seen_without_memory,
        "unseen_with_memory": unseen_with_memory,
        "unseen_without_memory": unseen_without_memory,
    }


def main():
    experiments = [
        {
            "run_name": "overfit_100_short_code_seed2025",
            "model_name": "Qwen/Qwen2.5-0.5B",
            "insert_layer": 8,
            "num_slots": 1000,
            "key_dim": 128,
            "top_k": 8,
            "steps": 3000,
            "batch_size": 16,
            "train_facts": 100,
            "max_length": 96,
            "lr_dense": 3e-4,
            "lr_sparse": 1e-2,
            "seed": 2025,
            "log_every": 10,
            "data_mode": "short_code",
        },
        {
            "run_name": "overfit_100_short_code_seed777",
            "model_name": "Qwen/Qwen2.5-0.5B",
            "insert_layer": 8,
            "num_slots": 1000,
            "key_dim": 128,
            "top_k": 8,
            "steps": 3000,
            "batch_size": 16,
            "train_facts": 100,
            "max_length": 96,
            "lr_dense": 3e-4,
            "lr_sparse": 1e-2,
            "seed": 777,
            "log_every": 10,
            "data_mode": "short_code",
        },
        {
            "run_name": "overfit_100_full_code_seed1234",
            "model_name": "Qwen/Qwen2.5-0.5B",
            "insert_layer": 8,
            "num_slots": 1000,
            "key_dim": 128,
            "top_k": 8,
            "steps": 5000,
            "batch_size": 16,
            "train_facts": 100,
            "max_length": 96,
            "lr_dense": 3e-4,
            "lr_sparse": 1e-2,
            "seed": 1234,
            "log_every": 10,
            "data_mode": "full_code",
        },
    ]

    all_results = []

    for cfg in experiments:
        print("\n" + "=" * 80)
        print(f"START: {cfg['run_name']}")
        print("=" * 80)

        run_dir = train_run(cfg)
        result = evaluate_run(run_dir=run_dir, seed=cfg["seed"], data_mode=cfg["data_mode"])
        all_results.append(result)

        print("\nRESULT")
        print(json.dumps(result, indent=2))

    output_path = Path("runs") / "followup_experiments_summary.json"
    output_path.write_text(json.dumps(all_results, indent=2), encoding="utf-8")

    print("\n" + "=" * 80)
    print("ALL FOLLOW-UP RUNS COMPLETE")
    print(f"Summary: {output_path}")
    print("=" * 80)


if __name__ == "__main__":
    main()
