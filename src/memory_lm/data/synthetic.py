"""
Synthetic access-code dataset.

Each fact is a deterministic mapping:
    ENTITY-{index:06d}  ->  <COLOR>-<number>

Facts are generated from a seeded RNG so the same (index, seed, mode) triple
always yields the same answer.

Split convention used in all experiments:
    seen IDs:   0  ..  train_facts - 1
    unseen IDs: 20000  .. 20000 + n - 1

The unseen IDs are far enough from the training range that no entity
overlaps, making the seen/unseen comparison clean.
"""

import random

import torch


COLORS = [
    "MANGO",
    "VIOLET",
    "EMBER",
    "FROST",
    "ONYX",
    "LIME",
    "RAVEN",
    "SOLAR",
    "COPPER",
    "PEARL",
]

UNSEEN_START_ID = 20_000


def make_code(index: int, seed: int = 1234, mode: str = "short_code") -> str:
    """
    Return the answer code for one entity.

    Modes:
        word:       FROST
        short_code: FROST-32       (2-digit suffix, 00-99)
        full_code:  FROST-3932     (4-digit suffix, 1000-9999)
    """
    rng = random.Random(seed + index)
    word = rng.choice(COLORS)
    number = rng.randint(1000, 9999)

    if mode == "word":
        return word
    if mode == "short_code":
        return f"{word}-{number % 100:02d}"
    if mode == "full_code":
        return f"{word}-{number}"

    raise ValueError(f"Unknown mode={mode!r}. Valid: word, short_code, full_code")


def make_fact(index: int, seed: int = 1234, mode: str = "short_code") -> dict:
    """Return a single fact dict with keys: entity, code, prompt, answer, text, mode."""
    entity = f"ENTITY-{index:06d}"
    code = make_code(index=index, seed=seed, mode=mode)
    prompt = f"Question: What is the access code for {entity}?\nAnswer:"
    answer = f" {code}"
    return {
        "entity": entity,
        "code": code,
        "prompt": prompt,
        "answer": answer,
        "text": prompt + answer,
        "mode": mode,
    }


def make_examples(
    n: int,
    offset: int = 0,
    seed: int = 1234,
    mode: str = "short_code",
) -> list[dict]:
    return [make_fact(offset + i, seed=seed, mode=mode) for i in range(n)]


def build_batch(
    tokenizer,
    examples: list[dict],
    device,
    max_length: int = 96,
) -> dict:
    """
    Tokenise examples and mask prompt labels so loss is computed only on
    answer tokens.
    """
    input_id_rows = []
    label_rows = []

    eos = tokenizer.eos_token or ""

    for ex in examples:
        prompt_ids = tokenizer.encode(ex["prompt"], add_special_tokens=False)
        full_ids = tokenizer.encode(
            ex["prompt"] + ex["answer"] + eos, add_special_tokens=False
        )[:max_length]

        labels = full_ids.copy()
        prompt_len = min(len(prompt_ids), len(labels))
        labels[:prompt_len] = [-100] * prompt_len

        input_id_rows.append(full_ids)
        label_rows.append(labels)

    max_len = max(len(r) for r in input_id_rows)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    padded_ids, padded_labels, masks = [], [], []
    for ids, labs in zip(input_id_rows, label_rows):
        pad = max_len - len(ids)
        padded_ids.append(ids + [pad_id] * pad)
        padded_labels.append(labs + [-100] * pad)
        masks.append([1] * len(ids) + [0] * pad)

    return {
        "input_ids": torch.tensor(padded_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(masks, dtype=torch.long, device=device),
        "labels": torch.tensor(padded_labels, dtype=torch.long, device=device),
    }
