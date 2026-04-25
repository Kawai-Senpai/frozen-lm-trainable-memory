import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

import torch
from memory_lm.memory import TrainableMemory


D_MODEL   = 64
NUM_SLOTS = 100
KEY_DIM   = 32
TOP_K     = 4
BATCH     = 2
SEQ       = 8


def _make_memory():
    return TrainableMemory(d_model=D_MODEL, num_slots=NUM_SLOTS, key_dim=KEY_DIM, top_k=TOP_K)


def test_output_shape_matches_input():
    mem = _make_memory()
    h = torch.randn(BATCH, SEQ, D_MODEL)
    delta = mem(h)
    assert delta.shape == h.shape, f"Expected {h.shape}, got {delta.shape}"


def test_output_dtype_matches_input():
    mem = _make_memory()
    h = torch.randn(BATCH, SEQ, D_MODEL)
    delta = mem(h)
    assert delta.dtype == h.dtype


def test_disabled_returns_zeros():
    mem = _make_memory()
    mem.set_enabled(False)
    h = torch.randn(BATCH, SEQ, D_MODEL)
    delta = mem(h)
    assert torch.all(delta == 0), "Disabled memory must return zeros"


def test_enabled_returns_nonzero():
    mem = _make_memory()
    mem.set_enabled(True)
    h = torch.randn(BATCH, SEQ, D_MODEL)
    delta = mem(h)
    assert not torch.all(delta == 0), "Enabled memory should not return all zeros"


def test_last_unique_ids_tracked():
    mem = _make_memory()
    h = torch.randn(BATCH, SEQ, D_MODEL)
    mem(h)
    assert mem.last_unique_ids > 0


def test_last_gate_mean_tracked():
    mem = _make_memory()
    h = torch.randn(BATCH, SEQ, D_MODEL)
    mem(h)
    assert 0.0 <= mem.last_gate_mean <= 1.0
