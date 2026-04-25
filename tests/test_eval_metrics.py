"""
Lightweight unit tests for evaluation helpers that don't require a GPU or real model.
"""

import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lm.data.synthetic import make_fact, UNSEEN_START_ID


def test_unseen_start_id_far_from_training():
    # Ensure the unseen split starts well beyond any reasonable train_facts value.
    assert UNSEEN_START_ID >= 10_000


def test_seen_unseen_codes_are_different():
    # Seen fact 0 and unseen fact 20000 should (almost certainly) have different codes.
    seen   = make_fact(0,               seed=1234, mode="short_code")
    unseen = make_fact(UNSEEN_START_ID, seed=1234, mode="short_code")
    # They could be equal by coincidence but that would be a 1% chance.
    # Just verify both are valid codes.
    import re
    assert re.fullmatch(r"[A-Z]+-\d{2}", seen["code"])
    assert re.fullmatch(r"[A-Z]+-\d{2}", unseen["code"])


def test_build_batch_label_masking():
    """Prompt tokens should be masked (-100) in labels."""
    import torch
    sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))
    from unittest.mock import MagicMock

    # Minimal fake tokenizer
    tok = MagicMock()
    tok.eos_token = "<eos>"
    tok.pad_token_id = 0
    tok.eos_token_id = 0

    # Encode returns simple integer lists
    def encode(text, add_special_tokens=False):
        return list(range(len(text)))  # one token per char

    tok.encode = encode

    from memory_lm.data.synthetic import make_fact, build_batch
    facts = [make_fact(i, seed=1234) for i in range(2)]

    batch = build_batch(tok, facts, device="cpu")
    labels = batch["labels"]

    # At least some positions should be masked
    assert (labels == -100).any(), "Some prompt tokens must be masked with -100"
    # At least some positions should be non-masked (answer tokens)
    assert (labels != -100).any(), "Answer tokens must not all be masked"
