import re

import torch


@torch.no_grad()
def generate_answer(
    model,
    tokenizer,
    device: str,
    prompt: str,
    max_new_tokens: int = 16,
) -> str:
    """Greedy decode `prompt` and return only the newly generated text."""
    inputs = tokenizer(prompt, return_tensors="pt").to(device)
    generated = model.base.generate(
        **inputs,
        max_new_tokens=max_new_tokens,
        do_sample=False,
        use_cache=False,
        pad_token_id=tokenizer.eos_token_id,
    )
    input_len = inputs["input_ids"].shape[-1]
    new_ids = generated[0][input_len:]
    return tokenizer.decode(new_ids, skip_special_tokens=True)


def extract_code(text: str, data_mode: str) -> str | None:
    """
    Extract the answer code from generated text using mode-specific regex.

        word:       FROST
        short_code: FROST-32
        full_code:  FROST-3932
    """
    if data_mode == "word":
        m = re.search(r"\b[A-Z]+\b", text)
    elif data_mode == "short_code":
        m = re.search(r"\b[A-Z]+-\d{2}\b", text)
    else:
        m = re.search(r"\b[A-Z]+-\d{4}\b", text)

    return m.group(0).strip() if m else None
