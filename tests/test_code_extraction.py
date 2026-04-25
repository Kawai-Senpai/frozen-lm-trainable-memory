import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / "src"))

from memory_lm.evaluation.generate import extract_code


def test_extract_short_code():
    result = extract_code(" MANGO-32", "short_code")
    assert result == "MANGO-32"


def test_extract_full_code():
    result = extract_code(" MANGO-3932 is the code", "full_code")
    assert result == "MANGO-3932"


def test_extract_word():
    result = extract_code(" FROST", "word")
    assert result == "FROST"


def test_extract_short_code_rejects_four_digit():
    # 4-digit suffix should not match short_code regex
    result = extract_code("MANGO-3932", "short_code")
    assert result is None


def test_extract_none_on_garbage():
    result = extract_code("no code here", "short_code")
    assert result is None


def test_extract_picks_first_match():
    result = extract_code("MANGO-32 VIOLET-11", "short_code")
    assert result == "MANGO-32"
