"""Curator only: derive the development-only E1 inputs from the public v3 files.

This is the one step that opens files holding verdicts or held-out claims. Its
outputs are committed and pinned, so planning, staging and scoring never need them.
"""
import argparse
from pathlib import Path
import sys

HERE = Path(__file__).resolve().parent
ROOT = HERE.parents[1]
sys.path.insert(0, str(ROOT))
from veritaslab.evidence_ranking import Protocol, is_fact_check_url, url_key
from veritaslab.evidence_run import read_rows, require
from veritaslab.runner import canonical, sha256

ORIGINALS = {
    "datasets/v3.1/blind/en.jsonl": "25d8a4d75394ee404e0ce026ce1879fd04bd821d8ab70447308e419c552d3cd5",
    "datasets/v3.1/split.jsonl": "c3bd711511e2e1e4b0670237bda0d284683b42232e89f60b131b8d7a0fa12dcf",
    "datasets/v3.1/key/evidence.jsonl": "5ff91cb5a5014cd9d3b63b6035e7855cab6946de7c079df4307e5cca6a178679",
    "datasets/v3/source-audit/audit.jsonl": "56f690a23a65563da8ede7bca4006b88eede1e5e2e556fa8dd79e415728dc1db",
}


def usable(url, protocol):
    try:
        url_key(url)
    except ValueError:
        return False
    return not is_fact_check_url(url, protocol)


def curate():
    tables = []
    for name, expected in ORIGINALS.items():
        raw = (ROOT / name).read_bytes()
        require(sha256(raw) == expected, f"{name} changed")
        tables.append({r["id"]: r for r in read_rows(raw)})
    blind, split, key, audit = tables
    development = sorted(i for i, r in split.items() if r["split"] == "development")
    protocol = Protocol.load()
    return {
        "claims.jsonl": [{**blind[i], "group_id": key[i]["group_id"]} for i in development],
        "citations.jsonl": [{"claim_id": i, "url": url} for i in development
                            for url in sorted(set(audit[i]["cited_urls"] or [])) if usable(url, protocol)],
        "key/labels.jsonl": [{"id": i, "true": key[i]["true"]} for i in development]}


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--output", type=Path, required=True)
    output = parser.parse_args().output
    for name, rows in curate().items():
        (output / name).parent.mkdir(parents=True, exist_ok=True)
        (output / name).write_bytes(b"".join(canonical(r) for r in rows))
