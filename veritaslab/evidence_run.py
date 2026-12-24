"""E1 run contract shared by the driver and the scorer; no labels, no model calls.

Both sides use one definition of an allowed reply and one definition of a
complete run, so the scorer cannot accept something the driver would not produce.
Local receipts detect mistakes and changed files. They are unsigned, so they do
not prove honesty against someone who fabricates a whole run.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass
import hashlib
from itertools import combinations
import json
import os
from pathlib import Path
import stat

from .runner import Reply, canonical, sha256, strict_json

TEMPLATE_TOKENS = 64         # generous allowance for the chat template
PROBABILITIES = tuple(n / 100 for n in range(101))
INPUTS = ("requests.jsonl", "plan-manifest.json", "support.json")
RECEIPT = "stage.json"
GIT_OVERRIDES = ("GIT_DIR", "GIT_WORK_TREE", "GIT_COMMON_DIR")
RUN_FILES = ("manifest.json", "journal.jsonl", "replies.jsonl", "summary.json")


@dataclass(frozen=True)
class Forecast:
    p_true: float
    cited: tuple[str, ...]


def require(condition, message):
    if not condition:       # not an assert: must survive python -O
        raise ValueError(message)


def read_rows(raw):
    # Not splitlines(): it also breaks on U+2028 and similar, which are legal inside JSON text.
    return [strict_json(line) for line in raw.decode("utf-8").split("\n") if line.strip()]


def digest(path):
    with Path(path).open("rb") as file:
        return hashlib.file_digest(file, "sha256").hexdigest()


# --- Private files -----------------------------------------------------------

def _marks_checkout(marker):
    """True for a real or unreadable .git. Some sandboxes leave empty ones, which mark nothing."""
    if marker.is_symlink():
        return True
    if marker.is_dir():
        return any(marker.iterdir())
    return marker.exists() and marker.stat().st_size > 0


def private_place(path):
    """Resolve a path and refuse one that Git or other users could reach."""
    path = Path(path).absolute()
    real = path.parent.resolve() / path.name
    # These settings can make any folder a checkout without a .git marker.
    require(not any(os.environ.get(name) for name in GIT_OVERRIDES),
            "Unset Git environment overrides before writing private output")
    require(not any(_marks_checkout(p / ".git") for p in (real, *real.parents)),
            "Private output must stay outside a Git repository")
    existing = next(p for p in real.parents if p.exists()).stat().st_mode
    require(not existing & (stat.S_IWGRP | stat.S_IWOTH) or existing & stat.S_ISVTX,
            "Private output cannot go in a folder other users can change")
    return real


def private_directory(path):
    """Create a new owner-only directory outside any Git checkout."""
    real = private_place(path)
    for folder in reversed([p for p in real.parents if not p.exists()]):
        folder.mkdir(mode=0o700)
    real.mkdir(mode=0o700)      # fails if it exists: earlier work is never overwritten
    return real


def existing_private_directory(path):
    """Check a directory made earlier: it may have been moved, copied or opened up since."""
    real = private_place(path)
    for item in (real, *real.rglob("*")):
        info = item.lstat()
        require(stat.S_ISDIR(info.st_mode) or (item != real and stat.S_ISREG(info.st_mode)),
                "Private output must hold only real files and folders, not links")
        require(info.st_uid == os.getuid() and not info.st_mode & 0o077,
                "Private output must belong to you and be closed to other users")
    return real


def private_file(path):
    return open(path, "xb", opener=lambda name, flags: os.open(name, flags, 0o600))


def write_private(path, content):
    with private_file(path) as file:
        file.write(content)


# --- Requests and replies ----------------------------------------------------

def citation_sets(labels):
    return [list(c) for n in range(len(labels) + 1) for c in combinations(labels, n)]


def reply_schema(request_id, labels, settings):
    """List every allowed citation set and probability.

    The pinned server does not enforce number ranges or unique items. Without
    explicit lists, a slip such as 90 or a repeated label would cost a reply,
    and the arms with passages have more ways to slip.
    """
    return {"type": "object", "additionalProperties": False,
            "required": ["cited_passages", "id", "p_true", "reason"],
            "properties": {"cited_passages": {"enum": citation_sets(labels)}, "id": {"const": request_id},
                           "p_true": {"enum": list(PROBABILITIES)},
                           "reason": {"type": "string", "minLength": 1,
                                      "maxLength": settings["max_reason_characters"]}}}


def parse_forecast(raw, request_id, labels, settings):
    """Apply the same rules as `reply_schema`. Return None; never repair a reply."""
    try:
        row = strict_json(raw)
        if set(row) != {"id", "p_true", "cited_passages", "reason"} or row["id"] != request_id:
            return None
        p, cited, reason = row["p_true"], row["cited_passages"], row["reason"]
        if (type(p) not in (int, float) or p not in PROBABILITIES or cited not in citation_sets(labels)
                or type(reason) is not str or not 1 <= len(reason) <= settings["max_reason_characters"]):
            return None
        return Forecast(float(p), tuple(cited))
    except (ValueError, TypeError, AttributeError, RecursionError):
        return None


def prompt_limit(settings):
    """Most prompt tokens, chat template included, that leave room for a full reply."""
    return settings["context_tokens"] - settings["max_output_tokens"]


def request_body(row, settings):
    require(set(row) == {"id", "prompt"}, "Unexpected request fields")
    data = strict_json(row["prompt"].rsplit("\n", 1)[1])
    require(set(data) == {"id", "claim", "as_of", "passages"} and data["id"] == row["id"],
            "Prompt does not match its blind schema")
    # A byte-level tokenizer never makes more tokens than bytes, so this always fits.
    # The driver also checks the real count before the first call.
    available = prompt_limit(settings) - TEMPLATE_TOKENS
    require(len(row["prompt"].encode()) <= available, f"Prompt {row['id']} may not fit in the model context")
    labels = [p["label"] for p in data["passages"]]
    return {"model": settings["name"], "messages": [{"role": "user", "content": row["prompt"]}],
            "max_tokens": settings["max_output_tokens"], "temperature": settings["temperature"],
            "seed": settings["seed"], "stream": False,
            "response_format": {"type": "json_object", "schema": reply_schema(row["id"], labels, settings)}}


def load_requests(raw, manifest, settings):
    require(sha256(raw) == manifest["files_sha256"]["blind/requests.jsonl"], "Requests differ from the plan")
    rows = read_rows(raw)
    require(len(rows) == len({r["id"] for r in rows}) == manifest["trials"] > 0, "Unexpected request count")
    return [(row["id"], request_body(row, settings)) for row in rows]


def completion_text(reply, settings):
    """Return (status, text). Only a complete reply from the right model has text."""
    if reply.status != "http_ok":
        return reply.status, None
    try:
        body = strict_json(reply.raw_body)
        if body["model"] != settings["name"]:
            return "model_mismatch", None
        (choice,) = body["choices"]
        if choice["finish_reason"] != "stop":
            return "incomplete_response", None
        text = choice["message"]["content"]
        canonical(text)     # rejects text that cannot be stored as UTF-8
        return ("completed", text) if type(text) is str else ("invalid_response", None)
    except (ValueError, KeyError, TypeError, RecursionError):
        return "invalid_response", None


# --- Stage and run receipts --------------------------------------------------

def stage_files(plan, code, protocol, protocol_sha256, plan_sha256):
    """The exact staged bytes for a plan. The private crosswalk is left behind."""
    plan = Path(plan)
    raw, manifest, support = (
        (plan / name).read_bytes() for name in ("blind/requests.jsonl", "manifest.json", "private/support.json"))
    require(sha256(manifest) == plan_sha256, "Plan is not the registered one")
    settings, minimum = protocol["model"], protocol["parameters"]["min_cases_per_class"]
    parsed, attested = strict_json(manifest.decode()), strict_json(support.decode())
    require(parsed["protocol_sha256"] == protocol_sha256, "Plan used another protocol")
    cases, trials = parsed["cases"], parsed["trials"]
    require(type(cases) is type(trials) is int and trials == 3 * cases, "Plan needs three requests per case")
    require(cases >= 2 * minimum, "Plan has too few cases for the minimum per class")
    # Compared as bytes, so 1 cannot stand in for true.
    require(canonical(attested) == canonical({"plan_sha256": plan_sha256, "minimum_per_class": minimum,
                                              "sufficient": True}), "Class support is not attested for this plan")
    load_requests(raw, parsed, settings)
    files = {name: Path(path).read_bytes() for name, path in code.items()}
    files.update(zip(INPUTS, (raw, manifest, support)))
    return {**files, RECEIPT: canonical({"files_sha256": {n: sha256(c) for n, c in files.items()}})}


def server_flags(port, settings):
    return ["--alias", settings["name"], "--host", "127.0.0.1", "--port", str(port),
            "--threads", str(settings["threads"]), "--threads-batch", str(settings["threads"]),
            "--ctx-size", str(settings["context_tokens"]), "--parallel", "1", "--seed", str(settings["seed"]),
            "--n-gpu-layers", "0", "--no-cache-prompt", "--cache-ram", "0", "--no-webui",
            "--chat-template-kwargs", json.dumps({"enable_thinking": settings["thinking"]})]


def provenance(stage_sha256, port, settings):
    return {"stage_sha256": stage_sha256, "port": port, "server_flags": server_flags(port, settings),
            "server_sha256": settings["runtime"]["server_sha256"],
            "runtime_archive_sha256": settings["runtime"]["sha256"],
            "weights_sha256": settings["weights"]["sha256"]}


def verify_run(folder, requests, stage_sha256, settings):
    """Return replies and prompt token counts by ID, only for one complete run of these requests."""
    folder = Path(folder)
    require({p.name for p in folder.iterdir()} == set(RUN_FILES), "Run folder is incomplete or has extra files")
    raw = {name: (folder / name).read_bytes() for name in RUN_FILES}
    try:
        manifest, summary = (strict_json(raw[n].decode()) for n in ("manifest.json", "summary.json"))
        journal, replies = read_rows(raw["journal.jsonl"]), read_rows(raw["replies.jsonl"])
        expected = {**provenance(stage_sha256, manifest["port"], settings), "planned": len(requests),
                    "started_utc": manifest["started_utc"]}
        require(manifest == expected, "Run used another stage, model or settings")
        require(len(journal) == len(replies) == len(requests), "Run is incomplete")
        for (request_id, body), entry, reply in zip(requests, journal, replies):
            require(entry["id"] == request_id and entry["request_sha256"] == sha256(canonical(body)),
                    "Journal does not match the frozen requests and order")
            tokens = entry["prompt_tokens"]
            require(type(tokens) is int and 0 < tokens <= prompt_limit(settings), "Invalid prompt token count")
            answered = entry["http_status"] == 200 and entry["raw_body"] is not None
            status, text = completion_text(Reply("http_ok", entry["raw_body"], 200), settings) if answered \
                else (entry["status"], None)
            require(entry["status"] == status and (answered or status in (
                "http_error", "transport_error", "response_too_large", "not_attempted_deadline")),
                "Journal status does not match its recorded response")
            if status == "completed" and (usage := strict_json(entry["raw_body"]).get("usage")):
                require(usage["prompt_tokens"] == tokens, "Prompt token count differs from the model's own")
            require(reply == {"id": request_id, "response": text}, "Reply differs from the journal")
        require(summary == {
            "planned": len(requests), "recorded": len(requests),
            "statuses": dict(Counter(entry["status"] for entry in journal)),
            "manifest_sha256": sha256(raw["manifest.json"]), "journal_sha256": sha256(raw["journal.jsonl"]),
            "replies_sha256": sha256(raw["replies.jsonl"]), "completed_utc": summary["completed_utc"]},
            "Run summary does not match its files")
    except (KeyError, TypeError, AttributeError) as error:
        raise ValueError("Malformed run record") from error
    return {r["id"]: r["response"] for r in replies}, {r["id"]: r["prompt_tokens"] for r in journal}
