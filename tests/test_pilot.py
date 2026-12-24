import json
import tempfile
import unittest
from pathlib import Path
from unittest.mock import patch

from veritaslab import __main__ as lab


class Pilot(unittest.TestCase):
    def test_inventory(self):
        key = lab.evidence()
        self.assertEqual((len(key), sum(key.values())), (10, 5))
        self.assertEqual(len((lab.DATA / "legacy/comparison.csv").read_text().splitlines()), 14)

    def test_independent_inputs(self):
        with patch.object(lab, "evidence", side_effect=AssertionError):
            for lang in ("en", "ru"):
                rows = list(lab.generate("prepare", lang))
                self.assertEqual(len(rows), 10)
                for row in rows:
                    prompt, data = row["prompt"].rsplit("\n", 1)
                    self.assertIn("p_true", prompt)
                    self.assertEqual(json.loads(data), lab.blind(lang)[row["id"]])

    def test_invalid_probability(self):
        for p in (True, None, "1", -1, 1.1, float("nan"), float("inf")):
            with self.assertRaises(ValueError):
                lab.score({"a": 1}, {"a": {"p_true": p}})

    def test_ids(self):
        for ids in ([], ["b"], ["a", "b"]):
            with self.assertRaises(ValueError):
                lab.score({"a": 0}, dict.fromkeys(ids))

    def test_duplicate(self):
        with tempfile.TemporaryDirectory() as tmp:
            file = Path(tmp) / "p.jsonl"
            file.write_text('{"id":"a"}\n' * 2)
            with self.assertRaises(ValueError):
                lab.read_rows(file)

    def test_baselines(self):
        for mode, brier, correct, abstain in [
            ("constant", 0.25, 0, 10), ("negation", 0.30, 7, 0)
        ]:
            rows = {r["id"]: r for r in lab.generate(mode, "en")}
            actual = lab.score(lab.evidence(), rows)
            self.assertEqual(actual["brier"], brier)
            self.assertEqual(actual["correct"], correct)
            self.assertEqual(actual["abstain"], abstain)

    def test_english_only(self):
        with self.assertRaises(ValueError):
            list(lab.generate("negation", "ru"))

    def test_archive(self):
        for file in (lab.DATA / "legacy").iterdir():
            original = lab.ROOT / "experiments/holmes/Holmes-Blind-4Models" / file.name
            self.assertEqual(file.read_bytes(), original.read_bytes())
