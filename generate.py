import argparse
import os
from pathlib import Path

PROJECT_DIR = Path(__file__).resolve().parent
MODELS_DIR = PROJECT_DIR / "models"
HF_HOME_DIR = MODELS_DIR / "hf_home"
HF_HUB_CACHE_DIR = MODELS_DIR

MODELS_DIR.mkdir(parents=True, exist_ok=True)
HF_HOME_DIR.mkdir(parents=True, exist_ok=True)
HF_HUB_CACHE_DIR.mkdir(parents=True, exist_ok=True)

os.environ.setdefault("HF_HOME", str(HF_HOME_DIR))
os.environ.setdefault("HF_HUB_CACHE", str(HF_HUB_CACHE_DIR))

import torch
from transformers import AutoTokenizer

from model_memory import MemoryConfig, MemoryAugmentedLM
from synthetic_data import make_fact


def load_model(memory_path: str, device: str):
    ckpt = torch.load(memory_path, map_location="cpu")

    config = MemoryConfig(**ckpt["config"])

    model = MemoryAugmentedLM(config)
    model.memory.load_state_dict(ckpt["memory_state"])

    model.to(device)
    model.eval()

    return model, config


@torch.no_grad()
def main():
    parser = argparse.ArgumentParser()

    parser.add_argument("--memory_path", type=str, default="checkpoints/memory.pt")
    parser.add_argument("--fact_id", type=int, default=0)
    parser.add_argument("--max_new_tokens", type=int, default=16)
    parser.add_argument("--seed", type=int, default=1234)

    args = parser.parse_args()

    device = "cuda" if torch.cuda.is_available() else "cpu"

    model, config = load_model(args.memory_path, device=device)

    tokenizer = AutoTokenizer.from_pretrained(
        config.model_name,
        cache_dir=str(HF_HUB_CACHE_DIR),
    )

    if tokenizer.pad_token is None:
        tokenizer.pad_token = tokenizer.eos_token

    fact = make_fact(args.fact_id, seed=args.seed)

    print("expected answer:")
    print(fact["code"])
    print()

    print("prompt:")
    print(fact["prompt"])
    print()

    inputs = tokenizer(
        fact["prompt"],
        return_tensors="pt",
    ).to(device)

    generated = model.base.generate(
        **inputs,
        max_new_tokens=args.max_new_tokens,
        do_sample=False,
        use_cache=False,
        pad_token_id=tokenizer.eos_token_id,
    )

    text = tokenizer.decode(generated[0], skip_special_tokens=True)

    print("model output:")
    print(text)


if __name__ == "__main__":
    main()