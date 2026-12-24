"""Offline v0.1. Generate blind requests and score frozen predictions separately."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

from veritaslab.metrics import clustered_intervals, paired_intervals, score

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/v2"


def read_rows(path, *, allow_empty=False):
    rows = {}
    for lineno, line in enumerate(path.read_text(encoding="utf-8-sig").splitlines(), 1):
        if not line.strip():
            continue
        try:
            row = json.loads(line)
        except json.JSONDecodeError as exc:
            raise ValueError(f"{path}:{lineno}: invalid JSON: {exc.msg}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{lineno}: expected a JSON object")
        key = row.get("id")
        if not isinstance(key, str) or not key.strip() or key in rows:
            raise ValueError(f"{path}:{lineno}: invalid, missing or duplicate ID {key!r}")
        rows[key] = row
    if not rows and not allow_empty:
        raise ValueError("Empty file")
    return rows


def blind(lang):
    rows = read_rows(DATA / f"blind/{lang}.jsonl")
    for row in rows.values():
        if set(row) != {"id", "question", "answer"} or not all(
            isinstance(s, str) and s.strip() for s in row.values()
        ):
            raise ValueError("Unexpected blind fields")
    return rows


def evidence_with_speakers():
    key = {}
    speakers = {}
    with (DATA / "key/evidence.csv").open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            name = row["id"]
            if name in key or row["true"] not in ("0", "1") or not all(row.values()):
                raise ValueError(f"Invalid evidence for {name}")
            key[name] = int(row["true"])
            speakers[name] = row["speaker"]
    if key.keys() != blind("en").keys() or key.keys() != blind("ru").keys():
        raise ValueError("Input and evidence IDs differ")
    return key, speakers


def evidence():
    return evidence_with_speakers()[0]


def generate(mode, lang):
    if mode == "negation" and lang != "en":
        raise ValueError("Negation baseline requires English")
    prompt = (ROOT / "prompts/blind-v1.txt").read_text().strip()
    for name, row in blind(lang).items():
        if mode == "prepare":
            yield dict(id=name, prompt=prompt + "\n" + json.dumps(row, ensure_ascii=False))
        else:
            negative = re.search(r"\b(no|never|not)\b", row["answer"], re.I)
            yield dict(id=name, p_true=0.5 if mode == "constant" else int(not negative))


def digest(path):
    return hashlib.sha256(path.read_bytes()).hexdigest()


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    commands = parser.add_subparsers(dest="command", required=True)
    for mode in ("prepare", "negation", "constant"):
        commands.add_parser(mode).add_argument("--lang", choices=["en", "ru"], default="en")
    check = commands.add_parser("score")
    check.add_argument("predictions", type=Path)
    check.add_argument("--compare", type=Path, action="append", default=[], metavar="BASELINE")
    check.add_argument("--resamples", type=int, default=2000)
    check.add_argument("--seed", type=int, default=0)
    check.add_argument("--confidence", type=float, default=0.95)
    args = parser.parse_args()
    if args.command == "score":
        key, speakers = evidence_with_speakers()
        try:
            predictions = read_rows(args.predictions, allow_empty=True)
            baselines = [(path, read_rows(path, allow_empty=True)) for path in args.compare]
        except ValueError as exc:
            parser.error(str(exc))
        opts = dict(resamples=args.resamples, seed=args.seed, confidence=args.confidence)
        result = score(key, predictions, allow_incomplete=True)
        result["bootstrap"] = clustered_intervals(key, predictions, speakers, **opts)
        if args.compare:
            result["comparisons"] = []
            for path, baseline in baselines:
                comparison = paired_intervals(key, predictions, baseline, speakers, **opts)
                comparison["baseline_sha256"] = digest(path)
                comparison["baseline_score"] = score(key, baseline, allow_incomplete=True)
                result["comparisons"].append(comparison)
        result.update(predictions_sha256=digest(args.predictions),
                      key_sha256=digest(DATA / "key/evidence.csv"))
        print(json.dumps(result, sort_keys=True, allow_nan=False))
    else:
        for row in generate(args.command, args.lang):
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
