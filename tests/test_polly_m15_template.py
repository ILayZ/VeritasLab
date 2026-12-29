"""M-15 template checks: both fictional examples are complete, symmetric and U.

Reads docs/research/polly-m15-source-check-template.md. No real data, no
network, no media. Run: python -m unittest discover -s tests
"""

import re
import unittest
from pathlib import Path
from urllib.parse import urlparse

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
    "claim_status",
    "reason",
]

EXAMPLE_IDS = ["M15-EX-01", "M15-EX-02"]

# Heading of the disclosure section; example blocks never extend past it.
DISCLOSURE_HEADING = "## Раскрытие стороны"


def _read() -> str:
    return TEMPLATE.read_text(encoding="utf-8")


def _example_block(text: str, example_id: str) -> str:
    """Block of one example: from its `## Пример` heading to the next `##`."""
    heading = re.search(
        rf"^## Пример \d+ \(`{re.escape(example_id)}`\)\s*$",
        text,
        re.MULTILINE,
    )
    assert heading is not None, f"missing example heading for {example_id}"
    start = heading.start()
    nxt = re.search(r"^## ", text[heading.end():], re.MULTILINE)
    end = heading.end() + nxt.start() if nxt else len(text)
    return text[start:end]


def _check_example_has_fields(text: str, example_id: str) -> None:
    block = _example_block(text, example_id)
    for field in REQUIRED_FIELDS:
        assert f"`{field}`" in block, f"{example_id}: missing field {field}"


def _check_example_status_u(text: str, example_id: str) -> None:
    block = _example_block(text, example_id)
    match = re.search(r"`claim_status`:\s*\*\*(\w+)\*\*", block)
    assert match is not None, f"{example_id}: no claim_status line"
    assert match.group(1) == "U", (
        f"{example_id}: claim_status is {match.group(1)}, expected U"
    )
    assert "`checker_1`: U" in block, f"{example_id}: checker_1 is not U"
    assert "`checker_2`: U" in block, f"{example_id}: checker_2 is not U"


def _check_example_budget(text: str, example_id: str) -> None:
    block = _example_block(text, example_id)
    assert "5 запросов" in block, f"{example_id}: search budget not stated"
    assert "30 минут" in block, f"{example_id}: time budget not stated"


def _check_no_real_identifiers(text: str) -> None:
    urls = re.findall(r"https?://[^\s)\"<>]+", text)
    for url in urls:
        host = urlparse(url).hostname
        assert host == "example.invalid", (
            f"non-fictional URL host in template: {url}"
        )
    assert not re.search(r"\b[0-9a-f]{64}\b", text), "64-hex hash in template"
    assert "youtube.com" not in text and "youtu.be" not in text


def _mutate_example_2(text: str, old: str, new: str) -> str:
    """Replace `old` with `new` inside the Example 2 block only."""
    block = _example_block(text, "M15-EX-02")
    assert old in block, f"mutation anchor not found in example 2: {old!r}"
    start = text.index(block)
    return text[:start] + block.replace(old, new, 1) + text[start + len(block):]


class TestTemplate(unittest.TestCase):
    def test_template_exists_and_names_both_examples(self):
        text = _read()
        for example_id in EXAMPLE_IDS:
            self.assertIn(example_id, text, f"missing example {example_id}")
        self.assertIn("M-14 (#111)", text)

    def test_each_example_has_all_required_fields(self):
        text = _read()
        for example_id in EXAMPLE_IDS:
            _check_example_has_fields(text, example_id)

    def test_both_examples_end_in_U(self):
        text = _read()
        for example_id in EXAMPLE_IDS:
            _check_example_status_u(text, example_id)

    def test_symmetric_search_budget(self):
        text = _read()
        for example_id in EXAMPLE_IDS:
            _check_example_budget(text, example_id)

    def test_no_real_identifiers(self):
        _check_no_real_identifiers(_read())

    def test_example_blocks_are_distinct(self):
        text = _read()
        first, second = (_example_block(text, eid) for eid in EXAMPLE_IDS)
        self.assertNotEqual(first, second)
        self.assertNotIn(EXAMPLE_IDS[1], first)
        self.assertNotIn(EXAMPLE_IDS[0], second)

    def test_disclosure_section_maps_both_sides(self):
        text = _read()
        self.assertIn(DISCLOSURE_HEADING, text)
        section = text[text.index(DISCLOSURE_HEADING):]
        self.assertIn("`M15-EX-01`: `selection_side` F", section)
        self.assertIn("`M15-EX-02`: `selection_side` T", section)

    def test_mutating_example_2_only_is_detected(self):
        text = _read()
        cases = [
            ("status changed", "`claim_status`: **U**", "`claim_status`: **T**",
             _check_example_status_u),
            ("budget changed", "5 запросов за 30 минут",
             "50 запросов за 300 минут", _check_example_budget),
            ("field deleted", "- `reason`: ", "- `REASON-REMOVED`: ",
             _check_example_has_fields),
        ]
        for label, old, new, check in cases:
            mutated = _mutate_example_2(text, old, new)
            with self.assertRaises(AssertionError, msg=label):
                check(mutated, "M15-EX-02")

    def test_deleting_example_2_is_detected(self):
        text = _read()
        block = _example_block(text, "M15-EX-02")
        mutated = text.replace(block, "", 1)
        with self.assertRaises(AssertionError):
            _check_example_has_fields(mutated, "M15-EX-02")

    def test_sneaky_subdomain_url_is_rejected(self):
        text = _read()
        mutated = text.replace(
            "https://example.invalid/factcheck/ex-01",
            "https://example.invalid.real-site.com/ex-01",
        )
        with self.assertRaises(AssertionError):
            _check_no_real_identifiers(mutated)


if __name__ == "__main__":
    unittest.main()
