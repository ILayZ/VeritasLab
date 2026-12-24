"""E1 driver tests: staging isolation, one call per request, honest journals. No model."""
import importlib.util
import json
from pathlib import Path
import tempfile
import unittest
from unittest import mock

from veritaslab import evidence_ranking as e
from veritaslab.runner import Reply

DRIVER = Path(__file__).resolve().parents[1] / "experiments/evidence-v1/driver.py"


def load_driver(path=DRIVER):
    spec = importlib.util.spec_from_file_location("e1_driver", path)
    module = importlib.util.module_from_spec(spec)
    spec.loader.exec_module(module)
    return module


d = load_driver()


def envelope(text, model=None, finish="stop"):
    return Reply("http_ok", json.dumps({"model": model or d.SETTINGS["name"], "choices": [
        {"finish_reason": finish, "message": {"content": text}}]}), 200)


def answer(body):
    schema = body["response_format"]["schema"]["properties"]
    return json.dumps({"id": schema["id"]["const"], "p_true": 0.3, "reason": "fixture",
                       "cited_passages": schema["cited_passages"]["enum"][-1]})


class Driver(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        folder = tempfile.TemporaryDirectory()
        cls.addClassCleanup(folder.cleanup)
        cls.shared = Path(folder.name)
        claims = e.load_claims()[:6]
        cls.sources = cls.shared / "sources.jsonl"
        cls.sources.write_bytes(e._dump(
            {"id": f"S-{c.id}-{n}", "claim_id": c.id, "url": "https://example.org/x", "available_on": "2000-01-01",
             "availability_basis": "archive_capture", "text": "Synthetic record. " + c.text}
            for c in claims for n in range(2)))
        with mock.patch.object(e, "load_claims", return_value=claims):
            cls.manifest = e.write_plan(cls.sources, cls.shared / "plan")
            cls.trials = {t.id: t for t in e._build(cls.sources.read_bytes())[2]}

    def setUp(self):
        folder = tempfile.TemporaryDirectory()
        self.addCleanup(folder.cleanup)
        self.tmp = Path(folder.name)
        self.stage = self.tmp / "stage"
        self.receipt = d.stage(self.shared / "plan", self.stage)

    def collect(self, transport):
        summary = d.collect(d.verify_stage(self.stage), self.tmp / "out", transport, {"fixture": True})
        rows = {name: d.read_rows((self.tmp / "out" / f"{name}.jsonl").read_bytes()) for name in ("journal", "replies")}
        return summary, rows["journal"], rows["replies"]

    def test_stage_has_no_arm_case_or_label_information(self):
        self.assertEqual(self.receipt["planned_calls"], self.manifest["trials"])
        names = {p.relative_to(self.stage).as_posix() for p in self.stage.rglob("*") if p.is_file()}
        self.assertEqual(names, {*d.CODE, *d.INPUTS, d.RECEIPT})
        requests = (self.stage / "requests.jsonl").read_text()
        for trial in self.trials.values():
            self.assertNotIn(trial.claim_id, requests)
            self.assertNotIn(trial.arm.value, requests)

    def test_changed_extra_or_linked_files_are_refused(self):
        original = (self.stage / "requests.jsonl").read_bytes()
        (self.stage / "requests.jsonl").write_bytes(original + b"\n")
        with self.assertRaises(ValueError):
            d.verify_stage(self.stage)
        (self.stage / "requests.jsonl").write_bytes(original)
        d.verify_stage(self.stage)
        (self.stage / "crosswalk.jsonl").write_text("{}\n")
        with self.assertRaises(ValueError):
            d.verify_stage(self.stage)
        (self.stage / "crosswalk.jsonl").unlink()
        (self.stage / "link").symlink_to(self.shared)
        with self.assertRaises(ValueError):
            d.verify_stage(self.stage)

    def test_schema_allows_exactly_what_the_scorer_accepts(self):
        for request_id, body in d.verify_stage(self.stage):
            trial = self.trials[request_id]
            fields = body["response_format"]["schema"]["properties"]
            self.assertEqual(len(fields["cited_passages"]["enum"]), 2 ** len(trial.labels))
            for cited in fields["cited_passages"]["enum"]:
                reply = json.dumps({"id": fields["id"]["const"], "p_true": 1, "reason": "x", "cited_passages": cited})
                self.assertIsNotNone(e.parse_forecast(reply, trial))
            self.assertEqual((min(fields["p_true"]["enum"]), max(fields["p_true"]["enum"])), (0, 1))
            self.assertEqual(body["messages"], [{"role": "user", "content": trial.prompt}])

    def test_each_request_is_sent_once_and_replies_reach_the_scorer(self):
        sent = []
        summary, _, replies = self.collect(lambda body: sent.append(body) or envelope(answer(body)))
        self.assertEqual([r["id"] for r in replies], sorted(self.trials))
        self.assertEqual(len(sent), len(self.trials))
        self.assertEqual(summary["statuses"], {"completed": len(sent)})
        for r in replies:
            self.assertEqual(e.parse_forecast(r["response"], self.trials[r["id"]]).p_true, 0.3)

    def test_failures_are_recorded_as_null_and_never_retried(self):
        bad = [Reply("transport_error", error="TimeoutError"), Reply("http_error", "{}", 400),
               envelope("{}", finish="length"), envelope("{}", model="other"), Reply("http_ok", "[]", 200),
               envelope("bad \ud800"), envelope(None)]
        queue, sent = list(bad), []

        def transport(body):
            sent.append(body)
            return queue.pop(0) if queue else envelope("not json")
        _, journal, replies = self.collect(transport)
        self.assertEqual(len(sent), len(self.trials))
        self.assertEqual([r["status"] for r in journal[:7]],
                         ["transport_error", "http_error", "incomplete_response", "model_mismatch",
                          "invalid_response", "invalid_response", "invalid_response"])
        self.assertEqual([r["response"] for r in replies[:7]], [None] * 7)
        self.assertEqual(journal[2]["raw_body"], bad[2].raw_body)
        # Bad content is stored unrepaired for the scorer to judge.
        self.assertEqual(replies[7]["response"], "not json")

    def test_deadline_stops_calls_but_keeps_every_row(self):
        with mock.patch.dict(d.SETTINGS, run_deadline_seconds=0):
            summary, _, replies = self.collect(lambda body: self.fail("called after the deadline"))
        self.assertEqual(summary["statuses"], {"not_attempted_deadline": len(self.trials)})
        self.assertEqual(len(replies), len(self.trials))

    def test_run_refuses_before_starting_a_server(self):
        weights = self.tmp / "weights.gguf"
        weights.write_bytes(b"wrong")
        count = self.receipt["planned_calls"]
        staged = load_driver(self.stage / "driver.py")
        with mock.patch.object(staged.subprocess, "Popen", side_effect=AssertionError("started")), \
                mock.patch.object(staged.signal, "signal"):
            for driver, output, calls, message in (
                    (d, self.tmp / "out", count, "staged folder"), (staged, self.stage / "out", count, "outside"),
                    (staged, self.tmp / "out", count - 1, "max-calls"), (staged, self.tmp / "out", count, "pinned")):
                with self.assertRaisesRegex(ValueError, message):
                    driver.run(output, weights, weights, calls)
        self.assertFalse((self.tmp / "out").exists())

    def test_an_earlier_run_is_never_overwritten(self):
        self.collect(lambda body: envelope(answer(body)))
        with self.assertRaises(FileExistsError):
            self.collect(lambda body: self.fail("must not call"))


if __name__ == "__main__":
    unittest.main()
