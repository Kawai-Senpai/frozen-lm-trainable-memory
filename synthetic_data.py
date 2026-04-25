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


def make_fact(index: int, seed: int = 1234):
    """
    Deterministic fake fact.

    The base model cannot know these facts unless the memory learns them.
    """

    rng = random.Random(seed + index)

    entity = f"ENTITY-{index:06d}"
    word = rng.choice(COLORS)
    number = rng.randint(1000, 9999)

    code = f"{word}-{number}"

    prompt = (
        f"Question: What is the access code for {entity}?\n"
        f"Answer:"
    )

    answer = f" {code}"

    return {
        "entity": entity,
        "code": code,
        "prompt": prompt,
        "answer": answer,
        "text": prompt + answer,
    }


def make_examples(n: int, offset: int = 0, seed: int = 1234):
    return [make_fact(offset + i, seed=seed) for i in range(n)]


def build_batch(tokenizer, examples, device, max_length: int = 96):
    """
    Labels are masked on the prompt.
    Loss is computed only on the answer tokens.
    """

    input_id_rows = []
    label_rows = []

    eos = tokenizer.eos_token or ""

    for ex in examples:
        prompt = ex["prompt"]
        answer = ex["answer"] + eos
        full_text = prompt + answer

        prompt_ids = tokenizer.encode(prompt, add_special_tokens=False)
        full_ids = tokenizer.encode(full_text, add_special_tokens=False)

        full_ids = full_ids[:max_length]

        labels = full_ids.copy()

        prompt_len = min(len(prompt_ids), len(labels))
        labels[:prompt_len] = [-100] * prompt_len

        input_id_rows.append(full_ids)
        label_rows.append(labels)

    max_len = max(len(row) for row in input_id_rows)

    pad_id = tokenizer.pad_token_id
    if pad_id is None:
        pad_id = tokenizer.eos_token_id

    input_ids = []
    labels = []
    attention_mask = []

    for ids, labs in zip(input_id_rows, label_rows):
        pad_len = max_len - len(ids)

        input_ids.append(ids + [pad_id] * pad_len)
        labels.append(labs + [-100] * pad_len)
        attention_mask.append([1] * len(ids) + [0] * pad_len)

    return {
        "input_ids": torch.tensor(input_ids, dtype=torch.long, device=device),
        "attention_mask": torch.tensor(attention_mask, dtype=torch.long, device=device),
        "labels": torch.tensor(labels, dtype=torch.long, device=device),
    }