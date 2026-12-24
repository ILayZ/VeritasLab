"""Freeze and execute one-exchange claim-factuality runs without reading the key.

No model calls are made unless --execute is explicitly supplied. This module
does not score predictions; run the scoring CLI only after freezing a run.
"""
import argparse
import hashlib
import http.client
import json
import math
import os
import re
import time
import urllib.error
import urllib.request
from dataclasses import dataclass
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/v2"

SCHEMA_VERSION = 1
OPENROUTER_URL = "https://openrouter.ai/api/v1/chat/completions"
MAX_RESPONSE_BYTES = 1 << 20
MAX_PROMPT_BYTES = 32_768
MAX_CALLS = 100
RESPONSE_FIELDS = {"id", "directness", "p_true", "reason", "recognized"}
DIRECTNESS = {"DIRECT", "PARTIAL", "EVASIVE"}


def unique_pairs(items):
    result = {}
    for key, value in items:
        if key in result:
            raise ValueError("Duplicate JSON field")
        result[key] = value
    return result


def invalid_constant(_):
    raise ValueError("Non-finite JSON number")


def strict_json(value):
    return json.loads(value, object_pairs_hook=unique_pairs, parse_constant=invalid_constant)


def canonical(value):
    return (json.dumps(value, ensure_ascii=False, sort_keys=True, allow_nan=False,
                       separators=(",", ":")) + "\n").encode("utf-8")


def sha256(data):
    return hashlib.sha256(data).hexdigest()


def utc_now():
    # Build UTC from the system epoch rather than relying on a host's
    # datetime formatting (some environments localize isoformat()).
    seconds, nanoseconds = divmod(time.time_ns(), 1_000_000_000)
    return time.strftime("%Y-%m-%dT%H:%M:%S", time.gmtime(seconds)) + f".{nanoseconds // 1000:06d}+00:00"


def freeze_inputs(lang):
    """Read only one language's anonymous exchanges and the fixed prompt."""
    if lang not in {"en", "ru"}:
        raise ValueError("Unsupported language")
    prompt_bytes = (ROOT / "prompts/blind-v1.txt").read_bytes()
    blind_bytes = (DATA / f"blind/{lang}.jsonl").read_bytes()
    prompt = prompt_bytes.decode("utf-8").strip()
    if not prompt:
        raise ValueError("Empty prompt")
    exchanges = []
    ids = set()
    for line in blind_bytes.decode("utf-8-sig").splitlines():
        row = strict_json(line)
        if (type(row) is not dict or set(row) != {"id", "question", "answer"}
                or any(type(value) is not str or not value.strip() for value in row.values())
                or row["id"] in ids):
            raise ValueError("Invalid or duplicate blind exchange")
        ids.add(row["id"])
        # Matches 'python -m veritaslab prepare' prompt exactly.
        content = prompt + "\n" + json.dumps(row, ensure_ascii=False)
        if len(content.encode("utf-8")) > MAX_PROMPT_BYTES:
            raise ValueError("An exchange exceeds the prompt byte limit")
        exchanges.append({"id": row["id"], "prompt": content})
    if not exchanges or len(exchanges) > MAX_CALLS:
        raise ValueError("Unsupported dataset size")
    return exchanges, prompt_bytes, blind_bytes


def validate_prediction(text, expected_id):
    """Reject ambiguous/partial/incorrectly typed answers, including JSON ties
    expressed as strings and duplicate keys. A valid 0.5 is an abstention."""
    result = strict_json(text)
    if type(result) is not dict or set(result) != RESPONSE_FIELDS:
        raise ValueError("Unexpected prediction fields")
    if result["id"] != expected_id:
        raise ValueError("Prediction ID mismatch")
    p = result["p_true"]
    if type(p) not in (int, float) or not 0 <= p <= 1 or not math.isfinite(p):
        raise ValueError("Invalid probability")
    if type(result["directness"]) is not str or result["directness"] not in DIRECTNESS:
        raise ValueError("Invalid directness")
    if type(result["reason"]) is not str or not result["reason"].strip():
        raise ValueError("Invalid reason")
    if type(result["recognized"]) is not bool:
        raise ValueError("Invalid recognition flag")
    # JSON permits escaped surrogate code points, but the result artifact is
    # strict UTF-8. Reject them before a malformed answer can reach the journal.
    canonical(result)
    return result


class NoRedirect(urllib.request.HTTPRedirectHandler):
    def redirect_request(self, req, fp, code, msg, headers, newurl):
        return None


@dataclass(frozen=True)
class Reply:
    status: str
    raw_body: str | None = None
    http_status: int | None = None
    error: str | None = None


def endpoint(provider, port):
    if provider == "local":
        if type(port) is not int or not 1 <= port <= 65535:
            raise ValueError("Local provider requires a valid port")
        return f"http://127.0.0.1:{port}/v1/chat/completions"
    if provider == "openrouter":
        return OPENROUTER_URL
    if provider == "fixture":
        return None
    raise ValueError("Unknown provider")


def payload_for(provider, model, route, request, max_tokens, temperature):
    result = {
        "model": model,
        "messages": [{"role": "user", "content": request["prompt"]}],
        "max_tokens": max_tokens,
        "temperature": temperature,
        "stream": False,
    }
    if provider == "openrouter":
        result["provider"] = {"only": [route], "allow_fallbacks": False,
                              "require_parameters": True, "data_collection": "deny"}
    return result


def redact(value, secret):
    return value.replace(secret, "[REDACTED]") if secret else value


def bounded_body(response, secret):
    body = response.read(MAX_RESPONSE_BYTES + 1)
    if len(body) > MAX_RESPONSE_BYTES:
        return None
    return redact(body.decode("utf-8", errors="replace"), secret)


class HttpTransport:
    """Fixed endpoint, no redirects/proxies, one HTTP attempt per exchange."""
    def __init__(self, provider, port, secret, timeout):
        self.url = endpoint(provider, port)
        self.secret = secret
        self.timeout = timeout
        self.opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())

    def __call__(self, request):
        headers = {"Content-Type": "application/json", "Accept": "application/json"}
        if self.secret:
            headers["Authorization"] = "Bearer " + self.secret
        req = urllib.request.Request(self.url, data=canonical(request),
                                     headers=headers, method="POST")
        try:
            with self.opener.open(req, timeout=self.timeout) as response:
                body = bounded_body(response, self.secret)
                if body is None:
                    return Reply("response_too_large", http_status=response.status)
                return Reply("http_ok", body, response.status)
        except urllib.error.HTTPError as error:
            try:
                with error:
                    body = bounded_body(error, self.secret)
            except (OSError, ValueError, http.client.HTTPException):
                body = None
            return Reply("http_error", body, error.code,
                         "body_unavailable_or_too_large" if body is None else None)
        except (OSError, ValueError, http.client.HTTPException) as error:
            # Never include exception text: it can carry a URL, header, or payload.
            return Reply("transport_error", error=type(error).__name__)


def fixture_transport(request):
    """Synthetic neutral fixture, never a real model result."""
    row = strict_json(request["messages"][0]["content"].rsplit("\n", 1)[1])
    response = {
        "model": "fixture-neutral-v1",
        "choices": [{"finish_reason": "stop", "message": {"content": json.dumps({
            "id": row["id"], "directness": "DIRECT", "p_true": 0.5,
            "reason": "Synthetic neutral fixture; not a model result.",
            "recognized": False,
        })}}],
    }
    return Reply("http_ok", canonical(response).decode(), 200)


def response_record(reply, expected_id, expected_model):
    """Preserve raw response and failure even when no probability is available."""
    row = {"id": expected_id, "status": reply.status, "p_true": None,
           "raw_response": reply.raw_body, "http_status": reply.http_status}
    if reply.error is not None:
        row["error"] = reply.error
    if reply.status != "http_ok":
        return row
    try:
        body = strict_json(reply.raw_body)
        if type(body) is not dict:
            raise ValueError("Invalid response envelope")
        # Check UTF-8 serializability before copying any untrusted values.
        # The original escaped response remains in raw_response on failure.
        canonical(body)
        # These fields are claims by the server, not independent revision checks.
        for key in ("model", "provider", "id", "system_fingerprint"):
            value = body.get(key)
            if type(value) is str:
                row["response_" + key] = value
        if "error" in body:
            row["status"] = "provider_error"
            return row
        if row.get("response_model") != expected_model:
            row["status"] = "model_mismatch"
            return row
        choices = body["choices"]
        if type(choices) is not list or len(choices) != 1:
            raise ValueError("Expected one choice")
        choice = choices[0]
        if type(choice) is not dict:
            raise ValueError("Invalid choice")
        finish = choice.get("finish_reason")
        row["finish_reason"] = finish if type(finish) is str else None
        if finish != "stop":
            row["status"] = "incomplete_response"
            return row
        content = choice["message"]["content"]
        if type(content) is not str:
            raise ValueError("Missing completion text")
        row.update(validate_prediction(content, expected_id))
        row["status"] = "valid"
    except (ValueError, KeyError, TypeError, RecursionError, OverflowError):
        row["status"] = "invalid_response"
    return row


def write_exclusive(path, content):
    with path.open("xb") as file:
        file.write(content)


def validate_args(args):
    if args.provider == "fixture":
        if args.model is not None or args.revision is not None or args.route is not None or args.port is not None:
            raise ValueError("Fixture model is fixed and has no route or port")
        args.model, args.revision = "fixture-neutral-v1", "fixture-neutral-v1"
    else:
        if (not args.model or not args.revision or
                len(args.model) > 256 or len(args.revision) > 256 or
                any(ord(c) < 32 for c in args.model + args.revision)):
            raise ValueError("Supply the requested model slug and revision")
        if args.provider == "local":
            if args.route is not None or not re.fullmatch(r"sha256:[0-9a-f]{64}", args.revision):
                raise ValueError("Local runs require an explicit weights SHA-256, with no route")
        if args.provider == "openrouter":
            if args.port is not None or not args.route or not re.fullmatch(r"[a-z0-9][a-z0-9._/-]{0,127}", args.route):
                raise ValueError("OpenRouter requires an explicit provider slug, with no port")
    endpoint(args.provider, args.port)
    if not 1 <= args.max_tokens <= 2048:
        raise ValueError("max-tokens must be 1..2048")
    if not 0 <= args.temperature <= 2 or not math.isfinite(args.temperature):
        raise ValueError("temperature must be finite and 0..2")
    if not 1 <= args.timeout <= 600:
        raise ValueError("timeout must be 1..600 seconds")
    if args.max_calls is not None and not 1 <= args.max_calls <= MAX_CALLS:
        raise ValueError("max-calls must be 1..100")
    if args.execute and args.max_calls is None:
        raise ValueError("--execute requires an explicit --max-calls")


def run(args, transport=None):
    """Freeze exact inputs/payloads, then optionally execute. No key access."""
    validate_args(args)
    requests, prompt_bytes, blind_bytes = freeze_inputs(args.lang)
    if args.max_calls is not None and len(requests) > args.max_calls:
        raise ValueError("The frozen run exceeds the explicit call limit")
    secret = None
    if args.execute and transport is None:
        if args.provider == "openrouter":
            secret = os.environ.get("VERITASLAB_OPENROUTER_API_KEY")
            if not secret or not secret.isascii() or any(not 33 <= ord(c) <= 126 for c in secret):
                raise ValueError("Set VERITASLAB_OPENROUTER_API_KEY privately")
        transport = (fixture_transport if args.provider == "fixture" else
                     HttpTransport(args.provider, args.port, secret, args.timeout))
    payloads = [{"id": req["id"], "body": payload_for(
        args.provider, args.model, args.route, req, args.max_tokens, args.temperature)}
        for req in requests]
    payload_bytes = b"".join(canonical(row) for row in payloads)
    manifest = {
        "schema_version": SCHEMA_VERSION, "language": args.lang,
        "provider": args.provider, "endpoint": endpoint(args.provider, args.port),
        "requested_route": args.route, "requested_model": args.model,
        "declared_revision": args.revision, "revision_independently_verified": False,
        "temperature": args.temperature, "max_tokens": args.max_tokens,
        "stream": False, "timeout_seconds": args.timeout, "max_calls": args.max_calls,
        "planned_cases": len(requests), "ids": [r["id"] for r in requests],
        "prompt_sha256": sha256(prompt_bytes), "blind_sha256": sha256(blind_bytes),
        "requests_sha256": sha256(payload_bytes),
        "runner_sha256": sha256(Path(__file__).read_bytes()),
        "execution_requested": args.execute, "started_utc": utc_now(),
        "synthetic_fixture": args.provider == "fixture",
    }
    manifest_bytes = canonical(manifest)
    output = args.output
    output.mkdir(parents=True, exist_ok=False)
    write_exclusive(output / "prompt.txt", prompt_bytes)
    write_exclusive(output / "blind.jsonl", blind_bytes)
    write_exclusive(output / "requests.jsonl", payload_bytes)
    write_exclusive(output / "manifest.json", manifest_bytes)
    if not args.execute:
        return manifest
    statuses = {}
    # Persist each case independently; interruption leaves an explicitly partial
    # run (no summary.json), not a misleading complete run.
    with (output / "predictions.jsonl").open("xb") as journal:
        for item in payloads:
            start = time.monotonic()
            reply = transport(item["body"])
            row = response_record(reply, item["id"], args.model)
            row["elapsed_ms"] = round((time.monotonic() - start) * 1000)
            row["request_sha256"] = sha256(canonical(item))
            row["manifest_sha256"] = sha256(manifest_bytes)
            statuses[row["status"]] = statuses.get(row["status"], 0) + 1
            journal.write(canonical(row))
            journal.flush()
            os.fsync(journal.fileno())
    summary = {"completed_utc": utc_now(), "manifest_sha256": sha256(manifest_bytes),
               "predictions_sha256": sha256((output / "predictions.jsonl").read_bytes()),
               "recorded_cases": len(payloads), "statuses": statuses,
               "synthetic_fixture": manifest["synthetic_fixture"]}
    write_exclusive(output / "summary.json", canonical(summary))
    return summary


def parser():
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--provider", choices=("fixture", "local", "openrouter"), required=True)
    cli.add_argument("--model")
    cli.add_argument("--revision")
    cli.add_argument("--route", help="Exact OpenRouter provider slug; no fallback")
    cli.add_argument("--port", type=int, help="Local loopback port (local provider only)")
    cli.add_argument("--lang", choices=("en", "ru"), default="en")
    cli.add_argument("--output", required=True, type=Path, help="New run directory")
    cli.add_argument("--max-tokens", default=512, type=int)
    cli.add_argument("--temperature", default=0.0, type=float)
    cli.add_argument("--timeout", default=120, type=int)
    cli.add_argument("--max-calls", type=int)
    cli.add_argument("--execute", action="store_true", help="Explicitly allow all planned requests")
    return cli


def main():
    cli = parser()
    args = cli.parse_args()
    try:
        result = run(args)
    except (OSError, ValueError, UnicodeError) as error:
        # Keep model responses and tokens out of stderr; only application
        # validation messages are safe to display.
        cli.exit(2, f"Run not completed: {type(error).__name__}\n")
    print(json.dumps(result, ensure_ascii=False, sort_keys=True))


if __name__ == "__main__":
    main()
