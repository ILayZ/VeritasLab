"""Public-only PAIR-01 receipt and independent-audit policy tests."""
import hashlib
import importlib.util
from pathlib import Path
import unittest

PATH = Path(__file__).resolve().parents[1] / "experiments/i3d/pair-01/audit.py"
SPEC = importlib.util.spec_from_file_location("pair01_audit", PATH)
A = importlib.util.module_from_spec(SPEC)
SPEC.loader.exec_module(A)


class AuditTest(unittest.TestCase):
    def test_public_receipts_match_both_serializations(self):
        report = A.verify_public()
        self.assertEqual(len(A.canonical_bytes(report)), 86092)
        self.assertEqual(A.sha(A.canonical_bytes(report)), A.DIGESTS["canonical"])
        self.assertEqual(sum(m["brier"] < .25 for f in report["folds"].values()
                             for m in f["metrics"].values()), 39)
        self.assertTrue(all(m["brier"] > .25 for arm, m in report["macro"].items()
                            if arm not in {"neutral", "q54/neutral"}))

    def test_reference_support_excludes_held_and_own_question(self):
        # Q1 and Q4 each have two valid responses, Q2 has one, Q3 has none.
        # For outer hold Q4, Q1 must not pass on Q4 or its own two responses.
        row = lambda q, a, b, allowed: {"speaker": "synthetic-person", "split": "fit",
            "question": q, "a_exclusions": [] if a else ["excluded"],
            "b_exclusions": [] if b else ["excluded"], "eligible": a and b,
            "shared_held_questions": allowed}
        manifest = [row(1, True, True, [1, 2, 3]),
                    row(2, True, False, []), row(3, False, False, []),
                    row(4, True, True, [2, 3, 4])]
        self.assertEqual(A.verify_reference_support(manifest), 16)
        manifest[0]["shared_held_questions"].append(4)
        with self.assertRaisesRegex(ValueError, "Held-question reference support"):
            A.verify_reference_support(manifest)

    def test_independent_join_rejects_bad_metadata(self):
        speaker, q = "synthetic-person", 1
        ids = ["synthetic-a", "synthetic-b"]
        pid = hashlib.sha256(f"pair-01-v1|{speaker}|{q}".encode()).hexdigest()
        if int(hashlib.sha256(f"pair-01-order|52|{pid}".encode()).hexdigest(), 16) & 1:
            ids.reverse()
        key = [{"speaker": speaker, "question": q, "side": "A", "label": i, "id": token}
               for i, token in enumerate(ids)]
        manifest = [{"split": "test", "id": pid, "a_case": ids[0], "b_case": ids[1],
                     "speaker": speaker, "question": q, "eligible": True,
                     "shared_held_questions": [q]}]
        self.assertEqual(A.join_test(manifest, key), {pid: (speaker, q, 0, True)})
        key[1]["label"] = 0
        with self.assertRaisesRegex(ValueError, "assigned conditions"):
            A.join_test(manifest, key)
        key[1]["label"] = 1
        manifest[0]["a_case"], manifest[0]["b_case"] = ids[::-1]
        with self.assertRaisesRegex(ValueError, "ID/order"):
            A.join_test(manifest, key)

    def test_independent_credit_and_strict_validation(self):
        self.assertEqual(A.credit(0, .5), .5)
        self.assertEqual(A.credit(1, .5 + 2e-12), 1)
        self.assertEqual(A.credit(0, .7), 0)
        for value in (float("nan"), -1, 2, True):
            with self.assertRaises(ValueError):
                A.credit(1, value)


if __name__ == "__main__":
    unittest.main()
