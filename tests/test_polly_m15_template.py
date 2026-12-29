"""M-15 template checks: both fictional examples are complete, symmetric and U.

Reads docs/research/polly-m15-source-check-template.md. No real data, no
network, no media. Run: python -m pytest tests/test_polly_m15_template.py
"""

import re
from pathlib import Path

TEMPLATE = Path(__file__).resolve().parent.parent / "docs" / "research" / "polly-m15-source-check-template.md"

REQUIRED_FIELDS = [
    "speaker",
    "claim",
    "utterance_date",
    "primary_source",
    "factcheck_url",
    "search_log",
    "checker_1",
    "checker_2",
    "status",
    "reason",
]

EXAMPLE_IDS = ["M15-F-01", "M15-T-01"]


def _read() -> str:
    return TEMPLATE.read_text(encoding="utf-8")


def _example_block(text: str, example_id: str) -> str:
    start = text.index(f"`{example_id}`")
    # Block runs until the next example heading or the "Почему оба" section.
    end_markers = ["## Пример 2", "## Почему оба"]
    end = len(text)
    for marker in end_markers:
        pos = text.find(marker, start + 1)
        if pos != -1:
            end = min(end, pos)
    return text[start:end]


def test_template_exists_and_names_both_examples():
    text = _read()
    for example_id in EXAMPLE_IDS:
        assert example_id in text, f"missing example {example_id}"
    assert "M-14 (#111)" in text


def test_each_example_has_all_required_fields():
    text = _read()
    for example_id in EXAMPLE_IDS:
        block = _example_block(text, example_id)
        for field in REQUIRED_FIELDS:
            assert f"`{field}`" in block, f"{example_id}: missing field {field}"


def test_both_examples_end_in_U():
    text = _read()
    for example_id in EXAMPLE_IDS:
        block = _example_block(text, example_id)
        match = re.search(r"`status`:\s*\*\*(\w+)\*\*", block)
        assert match is not None, f"{example_id}: no status line"
        assert match.group(1) == "U", f"{example_id}: status is {match.group(1)}, expected U"
        assert "`checker_1`: U" in block, f"{example_id}: checker_1 is not U"
        assert "`checker_2`: U" in block, f"{example_id}: checker_2 is not U"


def test_symmetric_search_budget():
    text = _read()
    for example_id in EXAMPLE_IDS:
        block = _example_block(text, example_id)
        assert "5 запросов" in block, f"{example_id}: search budget not stated"
        assert "30 минут" in block, f"{example_id}: time budget not stated"


def test_no_real_identifiers():
    text = _read()
    urls = re.findall(r"https?://[^\s)\"<>]+", text)
    for url in urls:
        assert "example.invalid" in url, f"non-fictional URL in template: {url}"
    assert not re.search(r"\b[0-9a-f]{64}\b", text), "64-hex hash in template"
    assert "youtube.com" not in text and "youtu.be" not in text
