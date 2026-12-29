"""M-15 template checks: both fictional examples are complete, symmetric and U.

Two-stage rule (C-08, #131): each checker records a verdict before and
after the dataset link; factcheck_url lives only in step 2, with a separate
log and the same budget for both sides. Reads
docs/research/polly-m15-source-check-template.md. No real data, no network,
no media. Run: python -m unittest discover -s tests -v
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
    "search_log",
    "checker_1_before",
    "checker_2_before",
    "factcheck_url",
    "second_step_log",
    "checker_1_after",
    "checker_2_after",
    "claim_status",
    "reason",
]

EXAMPLE_IDS = ["M15-EX-01", "M15-EX-02"]

# Heading of the disclosure section; example blocks never extend past it.
DISCLOSURE_HEADING = "## Раскрытие стороны"

# Exact search budget per step. Digit boundaries matter: "15 запросов за
# 130 минут" contains "5 запросов" and "30 минут" as substrings, so a plain
# substring check would accept it.
BUDGET = re.compile(r"(?<!\d)5 запросов за 30 минут(?!\d)")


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


def _split_steps(block: str) -> tuple[str, str]:
    """(step 1, step 2) parts of one example block, split at `### Шаг 2`."""
    step2 = re.search(r"^### Шаг 2", block, re.MULTILINE)
    assert step2 is not None, "example block has no step 2 heading"
    return block[:step2.start()], block[step2.start():]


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
    for field in ("checker_1_before", "checker_1_after",
                  "checker_2_before", "checker_2_after"):
        assert f"`{field}`: U" in block, f"{example_id}: {field} is not U"


def _check_example_budget(text: str, example_id: str) -> None:
    block = _example_block(text, example_id)
    step1, step2 = _split_steps(block)
    for label, part in (("step 1", step1), ("step 2", step2)):
        assert BUDGET.search(part), (
            f"{example_id}: exact budget '5 запросов за 30 минут' "
            f"missing in {label}"
        )


def _check_factcheck_url_in_step_2(text: str, example_id: str) -> None:
    block = _example_block(text, example_id)
    step1, step2 = _split_steps(block)
    assert "`factcheck_url`" not in step1, (
        f"{example_id}: factcheck_url in step 1 would reveal the side "
        "before the first verdict"
    )
    assert "`factcheck_url`" in step2, (
        f"{example_id}: factcheck_url missing from step 2"
    )


def _check_no_selection_side_in_example(text: str, example_id: str) -> None:
    block = _example_block(text, example_id)
    assert "selection_side" not in block, (
        f"{example_id}: selection_side inside the example unblinds it; "
        "it belongs only in the disclosure section"
    )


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

    def test_each_checker_has_two_verdicts(self):
        text = _read()
        for example_id in EXAMPLE_IDS:
            block = _example_block(text, example_id)
            for field in ("checker_1_before", "checker_1_after",
                          "checker_2_before", "checker_2_after"):
                self.assertIn(f"`{field}`: U", block,
                              f"{example_id}: {field} missing or not U")

    def test_symmetric_search_budget(self):
        text = _read()
        for example_id in EXAMPLE_IDS:
            _check_example_budget(text, example_id)

    def test_factcheck_url_only_in_step_2(self):
        text = _read()
        for example_id in EXAMPLE_IDS:
            _check_factcheck_url_in_step_2(text, example_id)

    def test_no_selection_side_in_examples(self):
        text = _read()
        for example_id in EXAMPLE_IDS:
            _check_no_selection_side_in_example(text, example_id)

    def test_blinding_limited_to_first_verdict(self):
        self.assertIn(
            "Ослепление действует только для первого вердикта", _read()
        )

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
            ("budget 15 requests in 130 minutes", "5 запросов за 30 минут",
             "15 запросов за 130 минут", _check_example_budget),
            ("budget in step 2 changed",
             "шага — 5 запросов за 30 минут, тот же для обеих сторон",
             "шага — 15 запросов за 130 минут, тот же для обеих сторон",
             _check_example_budget),
            ("after-verdict changed", "`checker_1_after`: U",
             "`checker_1_after`: SUPPORTED", _check_example_status_u),
            ("selection_side written into the example",
             "- `claim_status`: **U**",
             "- `selection_side`: T\n- `claim_status`: **U**",
             _check_no_selection_side_in_example),
            ("factcheck_url moved to step 1", "- `search_log`:",
             "- `factcheck_url`: https://example.invalid/factcheck/ex-01\n"
             "- `search_log`:", _check_factcheck_url_in_step_2),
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
