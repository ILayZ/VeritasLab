"""Run the frozen E1 requests once against the pinned local Qwen3-4B model.

`stage` copies only blind inputs into a new folder. `run` works only from that
folder, so arms, claim IDs and labels are absent while the model is answering.
No provider credentials, no remote inference, no retries.
"""
import argparse
from collections import Counter
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import signal
import socket
import subprocess
import sys
import tarfile
import tempfile
import time
import urllib.request

sys.dont_write_bytecode = True      # keep the staged inventory exact
HERE = Path(__file__).resolve().parent
STAGED = (HERE / "veritaslab").is_dir()
ROOT = HERE if STAGED else HERE.parents[1]
sys.path.insert(0, str(ROOT))
from veritaslab.runner import HttpTransport, NoRedirect, Reply, canonical, sha256, strict_json, utc_now

SETTINGS = strict_json((HERE / "protocol.json").read_text())["model"]
CODE = {"driver.py": HERE / "driver.py", "protocol.json": HERE / "protocol.json",
        "veritaslab/__init__.py": ROOT / "veritaslab/__init__.py",
        "veritaslab/runner.py": ROOT / "veritaslab/runner.py"}
INPUTS = ("requests.jsonl", "plan-manifest.json")
RECEIPT = "stage.json"


def require(condition, message):
    if not condition:       # not an assert: must survive python -O
        raise ValueError(message)


def read_rows(raw):
    return [strict_json(line) for line in raw.decode("utf-8").splitlines()]


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# --- Requests ----------------------------------------------------------------

def reply_schema(request_id, labels):
    """List every allowed citation set and probability.

    The pinned server does not enforce number ranges or unique items. Without
    explicit lists, a slip such as 90 or a repeated label would cost a reply,
    and the arms with passages have more ways to slip.
    """
    citations = [list(c) for n in range(len(labels) + 1) for c in combinations(labels, n)]
    return {"type": "object", "additionalProperties": False,
            "required": ["cited_passages", "id", "p_true", "reason"],
            "properties": {"cited_passages": {"enum": citations}, "id": {"const": request_id},
                           "p_true": {"enum": [n / 100 for n in range(101)]},
                           "reason": {"type": "string", "minLength": 1,
                                      "maxLength": SETTINGS["max_reason_characters"]}}}


def request_body(row):
    require(set(row) == {"id", "prompt"}, "Unexpected request fields")
    data = strict_json(row["prompt"].rsplit("\n", 1)[1])
    require(set(data) == {"id", "claim", "as_of", "passages"} and data["id"] == row["id"],
            "Prompt does not match its blind schema")
    return {"model": SETTINGS["name"], "messages": [{"role": "user", "content": row["prompt"]}],
            "max_tokens": SETTINGS["max_output_tokens"], "temperature": SETTINGS["temperature"],
            "seed": SETTINGS["seed"], "stream": False,
            "response_format": {"type": "json_object",
                                "schema": reply_schema(row["id"], [p["label"] for p in data["passages"]])}}


def load_requests(raw, manifest):
    require(sha256(raw) == manifest["files_sha256"]["blind/requests.jsonl"], "Requests differ from the plan")
    rows = read_rows(raw)
    require(len(rows) == len({r["id"] for r in rows}) == manifest["trials"] > 0, "Unexpected request count")
    return [(row["id"], request_body(row)) for row in rows]


# --- Staging -----------------------------------------------------------------

def stage(plan, output):
    """Copy the blind inputs. The private crosswalk is deliberately left behind."""
    raw, manifest = (plan / "blind/requests.jsonl").read_bytes(), (plan / "manifest.json").read_bytes()
    parsed = strict_json(manifest.decode())
    require(parsed["protocol_sha256"] == digest(HERE / "protocol.json"), "Plan used another protocol")
    count = len(load_requests(raw, parsed))
    files = {name: path.read_bytes() for name, path in CODE.items()}
    files.update(zip(INPUTS, (raw, manifest)))
    receipt = canonical({"files_sha256": {name: sha256(content) for name, content in files.items()}})
    output.mkdir(parents=True)
    for name, content in {**files, RECEIPT: receipt}.items():
        (output / name).parent.mkdir(exist_ok=True)
        (output / name).write_bytes(content)
    return {"planned_calls": count, "stage_sha256": sha256(receipt)}


def verify_stage(folder):
    """Confirm the folder holds exactly the staged files, unchanged."""
    paths = list(folder.rglob("*"))
    require(not any(p.is_symlink() for p in paths), "Staged folder contains a link")
    present = {p.relative_to(folder).as_posix() for p in paths if p.is_file()}
    require(present == {*CODE, *INPUTS, RECEIPT}, "Unexpected staged files (possible leakage)")
    expected = strict_json((folder / RECEIPT).read_text())["files_sha256"]
    require(expected == {n: digest(folder / n) for n in (*CODE, *INPUTS)}, "Staged files changed")
    return load_requests((folder / INPUTS[0]).read_bytes(), strict_json((folder / INPUTS[1]).read_text()))


# --- Execution ---------------------------------------------------------------

def completion_text(reply):
    """Return (status, text). Only a complete reply from the right model has text.

    The answer itself is judged later by the scorer's strict parser.
    """
    if reply.status != "http_ok":
        return reply.status, None
    try:
        body = strict_json(reply.raw_body)
        if body["model"] != SETTINGS["name"]:
            return "model_mismatch", None
        (choice,) = body["choices"]
        if choice["finish_reason"] != "stop":
            return "incomplete_response", None
        text = choice["message"]["content"]
        canonical(text)     # rejects text that cannot be stored as UTF-8
        return ("completed", text) if type(text) is str else ("invalid_response", None)
    except (ValueError, KeyError, TypeError, RecursionError):
        return "invalid_response", None


def collect(requests, output, transport, provenance):
    """Send each request once and journal every outcome before the next call."""
    output.mkdir(parents=True)
    manifest = canonical({**provenance, "planned": len(requests), "started_utc": utc_now()})
    (output / "manifest.json").write_bytes(manifest)
    statuses, started = Counter(), time.monotonic()
    with (output / "journal.jsonl").open("xb") as journal, (output / "replies.jsonl").open("xb") as replies:
        for number, (request_id, body) in enumerate(requests, 1):
            before = time.monotonic()
            reply = (Reply("not_attempted_deadline") if before - started >= SETTINGS["run_deadline_seconds"]
                     else transport(body))
            status, text = completion_text(reply)
            journal.write(canonical({
                "id": request_id, "status": status, "request_sha256": sha256(canonical(body)),
                "http_status": reply.http_status, "error": reply.error, "raw_body": reply.raw_body,
                "elapsed_ms": round((time.monotonic() - before) * 1000)}))
            replies.write(canonical({"id": request_id, "response": text}))
            for file in (journal, replies):
                file.flush()
                os.fsync(file.fileno())
            statuses[status] += 1
            if number % 20 == 0 or number == len(requests):
                print(f"{number}/{len(requests)} {dict(statuses)}", file=sys.stderr, flush=True)
    summary = {"planned": len(requests), "recorded": sum(statuses.values()), "statuses": dict(statuses),
               "manifest_sha256": sha256(manifest), "journal_sha256": digest(output / "journal.jsonl"),
               "replies_sha256": digest(output / "replies.jsonl"), "completed_utc": utc_now()}
    (output / "summary.json").write_bytes(canonical(summary))
    return summary


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


def server_flags(port):
    return ["--alias", SETTINGS["name"], "--host", "127.0.0.1", "--port", str(port),
            "--threads", str(SETTINGS["threads"]), "--threads-batch", str(SETTINGS["threads"]),
            "--ctx-size", str(SETTINGS["context_tokens"]), "--parallel", "1", "--seed", str(SETTINGS["seed"]),
            "--n-gpu-layers", "0", "--no-cache-prompt", "--cache-ram", "0", "--no-webui",
            "--chat-template-kwargs", json.dumps({"enable_thinking": SETTINGS["thinking"]})]


def wait_until_ready(process, port, seconds=180):
    opener = urllib.request.build_opener(urllib.request.ProxyHandler({}), NoRedirect())
    for _ in range(seconds):
        require(process.poll() is None, "Local server exited before it was ready")
        try:
            with opener.open(f"http://127.0.0.1:{port}/health", timeout=2) as response:
                if json.load(response).get("status") == "ok":
                    return
        except (OSError, ValueError):
            pass
        time.sleep(1)
    raise RuntimeError("Local server did not become ready")


def verify_download(path, pinned):
    require(path.is_file() and path.stat().st_size == pinned["size"] and digest(path) == pinned["sha256"],
            f"{path.name} does not match the pinned size and SHA-256")


def run(output, weights, archive, max_calls):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # still stops the server below
    require(STAGED, "Run the driver from its staged folder")
    output = output.resolve()
    require(not output.exists() and not output.is_relative_to(HERE), "Output must be new and outside the stage")
    requests = verify_stage(HERE)
    require(max_calls == len(requests), f"--max-calls must equal the {len(requests)} planned calls")
    verify_download(weights, SETTINGS["weights"])
    verify_download(archive, SETTINGS["runtime"])
    output.parent.mkdir(parents=True, exist_ok=True)
    with tempfile.TemporaryDirectory(prefix="e1-llama-") as folder:
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(folder, filter="data")
        (server,) = [p for p in Path(folder).rglob("llama-server") if p.is_file()]
        env = {"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": str(server.parent), "LANG": "C.UTF-8"}
        port = free_port()
        with output.with_name(output.name + "-server.log").open("xb") as log:
            process = subprocess.Popen([str(server), "--model", str(weights.resolve()), *server_flags(port)],
                                       env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_until_ready(process, port)
                return collect(requests, output, HttpTransport("local", port, None, SETTINGS["request_timeout_seconds"]),
                               {"stage_sha256": digest(HERE / RECEIPT), "server_sha256": digest(server),
                                "weights_sha256": SETTINGS["weights"]["sha256"],
                                "runtime_archive_sha256": SETTINGS["runtime"]["sha256"],
                                "server_flags": server_flags(port)})
            finally:
                process.terminate()
                try:
                    process.wait(10)
                except subprocess.TimeoutExpired:
                    process.kill()
                    process.wait()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    staging = commands.add_parser("stage", help="copy blind inputs to a new folder")
    staging.add_argument("--plan", type=Path, required=True)
    staging.add_argument("--output", type=Path, required=True)
    running = commands.add_parser("run", help="run every request once (from the staged folder)")
    running.add_argument("--weights", type=Path, required=True)
    running.add_argument("--server-archive", type=Path, required=True)
    running.add_argument("--output", type=Path, required=True)
    running.add_argument("--max-calls", type=int, required=True, help="must equal planned_calls from stage")
    args = parser.parse_args()
    if args.command == "stage":
        result = stage(args.plan, args.output)
    else:
        result = run(args.output, args.weights, args.server_archive, args.max_calls)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
