"""
Interactive demo: ask the trained model about a specific fact.

Usage:
    python scripts/demo_ask.py --run experiments/overfit_100_short_code_seed1234 --fact_id 42
"""

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lm.utils.paths import ensure_dirs

ensure_dirs()

import json
import torch
from transformers import AutoTokenizer
from memory_lm.model_wrapper import MemoryAugmentedLM
from memory_lm.data.synthetic import make_fact
from memory_lm.evaluation.generate import generate_answer, extract_code
from memory_lm.utils.paths import HF_HUB_CACHE_DIR


def parse_args():
    p = argparse.ArgumentParser(description="Ask the trained memory model a question.")
    p.add_argument("--run",            required=True, type=Path)
    p.add_argument("--fact_id",        type=int, default=0)
    p.add_argument("--max_new_tokens", type=int, default=16)
    return p.parse_args()


def main():
    args = parse_args()

    run_cfg = json.loads((args.run / "config.json").read_text(encoding="utf-8"))
    seed      = int(run_cfg.get("seed", 1234))
    data_mode = run_cfg.get("data_mode", "short_code")

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model = MemoryAugmentedLM.load_from_checkpoint(
        args.run / "checkpoints" / "memory.pt",
        cache_dir=str(HF_HUB_CACHE_DIR),
    )
    model.to(device).eval()

    tokenizer = AutoTokenizer.from_pretrained(
        run_cfg["model_name"], cache_dir=str(HF_HUB_CACHE_DIR)
    )
    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    fact = make_fact(args.fact_id, seed=seed, mode=data_mode)

    print(f"\nFact ID:        {args.fact_id}")
    print(f"Expected code:  {fact['code']}")
    print(f"\nPrompt:\n{fact['prompt']}\n")

    output = generate_answer(model, tokenizer, device, fact["prompt"], args.max_new_tokens)
    predicted = extract_code(output, data_mode)

    print(f"Raw output:     {output!r}")
    print(f"Extracted code: {predicted}")
    print(f"Correct:        {predicted == fact['code']}")


if __name__ == "__main__":
    main()
