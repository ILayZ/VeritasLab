import builtins
import io
import os
import json
import tempfile
import unittest
from contextlib import ExitStack, contextmanager
from pathlib import Path
from unittest.mock import patch, Mock

from veritaslab import __main__ as lab
from veritaslab import runner


def valid(id_="X"):
    return {"id": id_, "p_true": .5, "directness": "DIRECT",
            "reason": "No basis to choose.", "recognized": False}


def wrap(prediction, finish="stop"):
    return runner.Reply("http_ok", json.dumps({
        "model": "server-alias",
        "choices": [{"finish_reason": finish,
                     "message": {"content": json.dumps(prediction)}}],
    }), 200)


class RunnerTests(unittest.TestCase):
    def setUp(self):
        self.temp = tempfile.TemporaryDirectory()
        self.addCleanup(self.temp.cleanup)
        self.root = Path(self.temp.name)

    def cli(self, name, *args):
        return runner.parser().parse_args(["--output", str(self.root / name), *args])

    def test_exact_frozen_inputs(self):
        with patch.object(lab, "evidence", side_effect=AssertionError):
            for lang in ("en", "ru"):
                rows, _, _ = runner.freeze_inputs(lang)
                self.assertEqual(rows, list(lab.generate("prepare", lang)))

    def test_runner_does_not_open_evidence(self):
        # Exercise the actual file access paths, not just lab.evidence().
        # Also validate the guard itself with an attempted evidence read.
        key_dir = (runner.DATA / "key").resolve()
        original_path_open, original_io_open = Path.open, io.open
        original_builtin_open, original_os_open = builtins.open, os.open

        def guarded(delegate):
            def check(path, *args, **kwargs):
                if not isinstance(path, int):
                    candidate = Path(os.fsdecode(path)).resolve()
                    if candidate.is_relative_to(key_dir):
                        raise AssertionError("Evidence key accessed by runner")
                return delegate(path, *args, **kwargs)
            return check

        with ExitStack() as stack:
            stack.enter_context(patch.object(Path, "open", guarded(original_path_open)))
            stack.enter_context(patch.object(io, "open", guarded(original_io_open)))
            stack.enter_context(patch.object(builtins, "open", guarded(original_builtin_open)))
            stack.enter_context(patch.object(os, "open", guarded(original_os_open)))
            with self.assertRaisesRegex(AssertionError, "Evidence key accessed"):
                (key_dir / "evidence.csv").read_bytes()
            with patch.object(runner, "HttpTransport", side_effect=AssertionError):
                plan = runner.run(self.cli("no-key-plan", "--provider", "fixture"))
                summary = runner.run(self.cli("no-key-fixture", "--provider", "fixture",
                                              "--execute", "--max-calls", "10"))
            self.assertEqual(plan["planned_cases"], 10)
            self.assertEqual(summary["statuses"], {"valid": 10})

    def test_utc_timestamp_independent_of_host_formatting(self):
        with patch.object(runner.time, "time_ns", return_value=1_234_567_890):
            self.assertEqual(runner.utc_now(), "1970-01-01T00:00:01.234567+00:00")

    def test_plan_identity_is_request_hash_not_manifest_hash(self):
        # Both plans freeze identical request bytes despite different clocks.
        with patch.object(runner, "utc_now", side_effect=["2026-01-01T00:00:00.000000+00:00",
                                                          "2026-01-01T00:00:01.000000+00:00"]):
            first = self.cli("identical1", "--provider", "fixture", "--max-calls", "10")
            second = self.cli("identical2", "--provider", "fixture", "--max-calls", "10")
            a, b = runner.run(first), runner.run(second)
        self.assertEqual(a["requests_sha256"], b["requests_sha256"])
        self.assertEqual((first.output / "requests.jsonl").read_bytes(),
                         (second.output / "requests.jsonl").read_bytes())
        self.assertNotEqual((first.output / "manifest.json").read_bytes(),
                            (second.output / "manifest.json").read_bytes())
        a.pop("started_utc")
        b.pop("started_utc")
        self.assertEqual(a, b)

    def test_plan_never_opens_transport(self):
        args = self.cli("plan", "--provider", "openrouter",
                        "--model", "vendor/model-2026-01-01",
                        "--revision", "2026-01-01", "--route", "vendor")
        with patch.object(runner, "HttpTransport", side_effect=AssertionError):
            with patch.object(runner.os.environ, "get", side_effect=AssertionError):
                manifest = runner.run(args)
        self.assertFalse(manifest["execution_requested"])
        self.assertFalse((args.output / "predictions.jsonl").exists())
        self.assertFalse((args.output / "summary.json").exists())
        expected = runner.sha256((args.output / "requests.jsonl").read_bytes())
        self.assertEqual(manifest["requests_sha256"], expected)
        for row in lab.read_rows(args.output / "requests.jsonl").values():
            body = row["body"]
            self.assertEqual(len(body["messages"]), 1)
            self.assertEqual(body["messages"][0]["role"], "user")
            self.assertEqual(body["provider"], {
                "only": ["vendor"], "allow_fallbacks": False,
                "require_parameters": True, "data_collection": "deny"})
            self.assertFalse(body["stream"])

    def test_fixture_reproduces_baseline(self):
        args = self.cli("fixture", "--provider", "fixture", "--execute",
                        "--max-calls", "10")
        with patch.object(runner, "HttpTransport", side_effect=AssertionError):
            summary = runner.run(args)
        journal = lab.read_rows(args.output / "predictions.jsonl")
        baseline = {r["id"]: r["p_true"] for r in lab.generate("constant", "en")}
        self.assertEqual({k: r["p_true"] for k, r in journal.items()}, baseline)
        self.assertEqual(summary["statuses"], {"valid": 10})
        self.assertTrue(summary["synthetic_fixture"])
        for row in journal.values():
            self.assertFalse(row["recognized"])
            self.assertEqual(row["manifest_sha256"],
                             runner.sha256((args.output / "manifest.json").read_bytes()))
        self.assertEqual(summary["predictions_sha256"],
                         runner.sha256((args.output / "predictions.jsonl").read_bytes()))

    def test_invalid_predictions(self):
        cases = [
            valid("Y"),
            {**valid(), "p_true": True},
            {**valid(), "p_true": None},
            {**valid(), "p_true": "0.5"},
            {**valid(), "p_true": -0.01},
            {**valid(), "p_true": 1.01},
            {**valid(), "p_true": float("nan")},
            {**valid(), "p_true": float("inf")},
            {**valid(), "directness": ["DIRECT"]},
            {**valid(), "directness": "MAYBE"},
            {**valid(), "reason": ""},
            {**valid(), "reason": "bad \ud800"},
            {**valid(), "recognized": 0},
            {**valid(), "extra": 1},
        ]
        for result in cases:
            with self.subTest(result=result), self.assertRaises((ValueError, KeyError)):
                runner.validate_prediction(json.dumps(result), "X")
        with self.assertRaises(ValueError):
            runner.validate_prediction(json.dumps(valid())[:-1] + ', "id": "X"}', "X")
        with self.assertRaises(ValueError):
            runner.validate_prediction("Here is JSON: " + json.dumps(valid()), "X")

    def test_preserve_failures_and_exact_case_count(self):
        args = self.cli("error", "--provider", "local", "--port", "9876",
                        "--model", "server-alias", "--revision", "sha256:" + "a"*64,
                        "--execute", "--max-calls", "10")
        calls = []
        def transport(req):
            row = json.loads(req["messages"][0]["content"].rsplit("\n", 1)[1])
            calls.append(row["id"])
            if len(calls) == 1:
                return runner.Reply("http_error", '{"error":"rate limit"}', 429)
            if len(calls) == 2:
                return wrap(valid("wrong-id"))
            if len(calls) == 3:
                return wrap(valid(row["id"]), "length")
            if len(calls) == 4:
                return runner.Reply("transport_error", error="TimeoutError")
            return wrap(valid(row["id"]))
        summary = runner.run(args, transport=transport)
        rows = lab.read_rows(args.output / "predictions.jsonl")
        self.assertEqual(calls, list(rows))
        self.assertEqual(summary["statuses"], {
            "http_error": 1, "invalid_response": 1, "incomplete_response": 1,
            "transport_error": 1, "valid": 6})
        self.assertEqual(rows[calls[0]]["raw_response"], '{"error":"rate limit"}')
        for id_ in calls[:4]:
            self.assertIsNone(rows[id_]["p_true"])
        self.assertEqual(rows[calls[-1]]["response_model"], "server-alias")

    def test_surrogate_responses_persist_and_run_continues(self):
        args = self.cli("surrogates", "--provider", "local", "--port", "9876",
                        "--model", "server-alias", "--revision", "sha256:" + "a"*64,
                        "--execute", "--max-calls", "10")
        replies = []

        def transport(req):
            id_ = json.loads(req["messages"][0]["content"].rsplit("\n", 1)[1])["id"]
            index = len(replies)
            if index == 1:
                reply = wrap({**valid(id_), "reason": "bad \ud800"})
            elif index in (2, 3):
                envelope = json.loads(wrap(valid(id_)).raw_body)
                envelope["model" if index == 2 else "provider"] = "bad \udc00"
                reply = runner.Reply("http_ok", json.dumps(envelope), 200)
            else:
                reply = wrap(valid(id_))
            replies.append((id_, reply.raw_body))
            return reply

        summary = runner.run(args, transport=transport)
        rows = lab.read_rows(args.output / "predictions.jsonl")
        self.assertEqual(len(replies), 10)
        self.assertEqual(summary["statuses"], {"valid": 7, "invalid_response": 3})
        self.assertEqual(list(rows), [id_ for id_, _ in replies])
        for id_, body in replies[1:4]:
            self.assertEqual(rows[id_]["status"], "invalid_response")
            self.assertIsNone(rows[id_]["p_true"])
            self.assertEqual(rows[id_]["raw_response"], body)

    def test_provider_error_preserves_attribution(self):
        data = {"error": "Provider overloaded", "model": "server-alias",
                "provider": "vendor", "id": "request-123", "system_fingerprint": "revision"}
        body = json.dumps(data)
        row = runner.response_record(runner.Reply("http_ok", body, 200), "X", "server-alias")
        self.assertEqual(row["status"], "provider_error")
        self.assertIsNone(row["p_true"])
        self.assertEqual(row["raw_response"], body)
        for key in ("model", "provider", "id", "system_fingerprint"):
            self.assertEqual(row["response_" + key], data[key])

    def test_checked_endpoints_and_call_cap(self):
        self.assertEqual(runner.endpoint("local", 1234),
                         "http://127.0.0.1:1234/v1/chat/completions")
        self.assertEqual(runner.endpoint("openrouter", None), runner.OPENROUTER_URL)
        with self.assertRaises(ValueError):
            runner.endpoint("local", 0)
        for action in ([], ["--execute"]):
            args = self.cli("limited", "--provider", "fixture", "--max-calls", "9", *action)
            with self.assertRaises(ValueError):
                runner.run(args, transport=Mock(side_effect=AssertionError))
            self.assertFalse(args.output.exists())

    def test_http_redacts_secrets_and_blocks_redirects(self):
        secret = "sample-secret-test"
        adapter = runner.HttpTransport("openrouter", None, secret, 7)
        handlers = adapter.opener.handlers
        self.assertTrue(any(type(h) is runner.NoRedirect for h in handlers))
        redirect = runner.NoRedirect()
        self.assertIsNone(redirect.redirect_request(None, None, 302, "", {}, "http://elsewhere"))
        @contextmanager
        def respond(*_args, **_kwargs):
            body = io.BytesIO(('{"x":"' + secret + '"}').encode())
            body.status = 200
            yield body
        adapter.opener.open = Mock(side_effect=respond)
        reply = adapter({"messages": []})
        request = adapter.opener.open.call_args.args[0]
        self.assertEqual(request.full_url, runner.OPENROUTER_URL)
        self.assertEqual(request.get_header("Authorization"), "Bearer " + secret)
        self.assertNotIn(secret, reply.raw_body)
        self.assertIn("[REDACTED]", reply.raw_body)
        self.assertEqual(adapter.opener.open.call_count, 1)

    def test_model_mismatch_not_scored(self):
        row = runner.response_record(wrap(valid()), "X", "different-alias")
        self.assertEqual(row["status"], "model_mismatch")
        self.assertIsNone(row["p_true"])
        self.assertEqual(row["response_model"], "server-alias")

    def test_existing_directory_never_overwritten(self):
        args = self.cli("existing", "--provider", "fixture")
        runner.run(args)
        original = (args.output / "manifest.json").read_bytes()
        args = self.cli("existing", "--provider", "fixture")
        with self.assertRaises(FileExistsError):
            runner.run(args)
        self.assertEqual((args.output / "manifest.json").read_bytes(), original)

    def test_run_requires_explicit_cap(self):
        args = self.cli("no-cap", "--provider", "fixture", "--execute")
        with self.assertRaises(ValueError):
            runner.run(args)
        self.assertFalse(args.output.exists())


if __name__ == "__main__":
    unittest.main()
