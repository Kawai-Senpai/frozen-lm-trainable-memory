import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lm.data.synthetic import make_fact, make_code, COLORS


def test_make_fact_deterministic():
    a = make_fact(42, seed=1234, mode="short_code")
    b = make_fact(42, seed=1234, mode="short_code")
    assert a == b, "make_fact must be deterministic"


def test_make_fact_different_seeds():
    a = make_fact(0, seed=1234, mode="short_code")
    b = make_fact(0, seed=9999, mode="short_code")
    assert a["code"] != b["code"], "Different seeds should produce different codes"


def test_make_fact_different_ids():
    a = make_fact(0,  seed=1234, mode="short_code")
    b = make_fact(99, seed=1234, mode="short_code")
    assert a["entity"] != b["entity"]


def test_make_code_word_mode():
    code = make_code(0, seed=1234, mode="word")
    assert code in COLORS


def test_make_code_short_code_format():
    import re
    code = make_code(5, seed=1234, mode="short_code")
    assert re.fullmatch(r"[A-Z]+-\d{2}", code), f"Bad short_code: {code!r}"


def test_make_code_full_code_format():
    import re
    code = make_code(5, seed=1234, mode="full_code")
    assert re.fullmatch(r"[A-Z]+-\d{4}", code), f"Bad full_code: {code!r}"


def test_prompt_structure():
    fact = make_fact(0, seed=1234)
    assert "ENTITY-000000" in fact["prompt"]
    assert "Answer:" in fact["prompt"]
    assert fact["code"] in fact["answer"]
