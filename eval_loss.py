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
from synthetic_data import make_examples, build_batch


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
    parser.add_argument("--start_id", type=int, default=0)
    parser.add_argument("--num_facts", type=int, default=128)
    parser.add_argument("--batch_size", type=int, default=8)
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

    examples = make_examples(
        args.num_facts,
        offset=args.start_id,
        seed=args.seed,
    )

    losses = []

    for i in range(0, len(examples), args.batch_size):
        batch_examples = examples[i:i + args.batch_size]

        batch = build_batch(
            tokenizer=tokenizer,
            examples=batch_examples,
            device=device,
        )

        out = model(**batch)
        losses.append(float(out.loss.detach().cpu()))

    avg_loss = sum(losses) / len(losses)

    print(f"average loss: {avg_loss:.4f}")
    print(f"evaluated facts: {args.num_facts}")
    print(f"start_id: {args.start_id}")


if __name__ == "__main__":
    main()