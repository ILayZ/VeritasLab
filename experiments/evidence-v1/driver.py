"""Run the frozen E1 requests once against the pinned local Qwen3-4B model.

`stage` copies only blind inputs into a new folder. `run` works only from that
folder, so arms, claim IDs and labels are absent while the model is answering.
No provider credentials, no remote inference, no retries.
"""
import argparse
from collections import Counter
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
from veritaslab.evidence_run import (INPUTS, RECEIPT, completion_text, digest, load_requests, private_directory,
                                     private_file, provenance, require, server_flags, stage_files, write_private)
from veritaslab.runner import HttpTransport, NoRedirect, Reply, canonical, sha256, strict_json, utc_now

SETTINGS = strict_json((HERE / "protocol.json").read_text())["model"]
CODE = {"driver.py": HERE / "driver.py", "protocol.json": HERE / "protocol.json",
        **{name: ROOT / name for name in
           ("veritaslab/__init__.py", "veritaslab/runner.py", "veritaslab/evidence_run.py")}}


def stage(plan, output):
    files = stage_files(plan, CODE, SETTINGS, digest(HERE / "protocol.json"))
    output = private_directory(output)
    private_directory(output / "veritaslab")
    for name, content in files.items():
        write_private(output / name, content)
    return {"planned_calls": strict_json(files["plan-manifest.json"].decode())["trials"],
            "stage_sha256": sha256(files[RECEIPT])}


def verify_stage(folder, stage_sha256):
    """Confirm the folder is exactly the stage whose hash was registered beforehand."""
    paths = list(folder.rglob("*"))
    require(not any(p.is_symlink() for p in paths), "Staged folder contains a link")
    present = {p.relative_to(folder).as_posix() for p in paths if p.is_file()}
    require(present == {*CODE, *INPUTS, RECEIPT}, "Unexpected staged files (possible leakage)")
    require(digest(folder / RECEIPT) == stage_sha256, "Stage is not the registered one")
    expected = strict_json((folder / RECEIPT).read_text())["files_sha256"]
    require(expected == {n: digest(folder / n) for n in (*CODE, *INPUTS)}, "Staged files changed")
    return load_requests((folder / INPUTS[0]).read_bytes(),
                         strict_json((folder / INPUTS[1]).read_text()), SETTINGS)


def collect(requests, output, transport, origin):
    """Send each request once and journal every outcome before the next call."""
    output = private_directory(output)
    manifest = canonical({**origin, "planned": len(requests), "started_utc": utc_now()})
    write_private(output / "manifest.json", manifest)
    statuses, started = Counter(), time.monotonic()
    with private_file(output / "journal.jsonl") as journal, private_file(output / "replies.jsonl") as replies:
        for number, (request_id, body) in enumerate(requests, 1):
            before = time.monotonic()
            reply = (Reply("not_attempted_deadline") if before - started >= SETTINGS["run_deadline_seconds"]
                     else transport(body))
            status, text = completion_text(reply, SETTINGS)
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
    write_private(output / "summary.json", canonical(summary))
    return summary


def free_port():
    with socket.socket() as sock:
        sock.bind(("127.0.0.1", 0))
        return sock.getsockname()[1]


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


def run(output, weights, archive, max_calls, stage_sha256):
    signal.signal(signal.SIGTERM, lambda *_: sys.exit(143))     # still stops the server below
    require(STAGED, "Run the driver from its staged folder")
    output = output.resolve()
    require(not output.exists() and not output.is_relative_to(HERE), "Output must be new and outside the stage")
    requests = verify_stage(HERE, stage_sha256)
    require(max_calls == len(requests), f"--max-calls must equal the {len(requests)} planned calls")
    verify_download(weights, SETTINGS["weights"])
    verify_download(archive, SETTINGS["runtime"])
    logs = private_directory(output.with_name(output.name + "-server"))
    with tempfile.TemporaryDirectory(prefix="e1-llama-") as folder:
        with tarfile.open(archive, "r:gz") as bundle:
            bundle.extractall(folder, filter="data")
        (server,) = [p for p in Path(folder).rglob("llama-server") if p.is_file()]
        require(digest(server) == SETTINGS["runtime"]["server_sha256"], "Unexpected server executable")
        env = {"PATH": "/usr/bin:/bin", "LD_LIBRARY_PATH": str(server.parent), "LANG": "C.UTF-8"}
        port = free_port()
        with private_file(logs / "server.log") as log:
            process = subprocess.Popen(
                [str(server), "--model", str(weights.resolve()), *server_flags(port, SETTINGS)],
                env=env, stdout=log, stderr=subprocess.STDOUT)
            try:
                wait_until_ready(process, port)
                return collect(requests, output,
                               HttpTransport("local", port, None, SETTINGS["request_timeout_seconds"]),
                               provenance(stage_sha256, port, SETTINGS))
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
    running.add_argument("--stage-sha256", required=True, help="the hash registered after staging")
    args = parser.parse_args()
    if args.command == "stage":
        result = stage(args.plan, args.output)
    else:
        result = run(args.output, args.weights, args.server_archive, args.max_calls, args.stage_sha256)
    print(json.dumps(result, indent=2, sort_keys=True))


if __name__ == "__main__":
    main()
