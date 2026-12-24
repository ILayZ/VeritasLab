"""Offline v0.1. Generate blind requests and score frozen predictions separately."""
import argparse
import csv
import hashlib
import json
import re
from pathlib import Path

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "datasets/v2"


def read_rows(path):
    rows = {}
    for line in path.read_text(encoding="utf-8-sig").splitlines():
        row = json.loads(line)
        key = row["id"]
        if not isinstance(key, str) or not key or key in rows:
            raise ValueError(f"Invalid or duplicate ID {key}")
        rows[key] = row
    if not rows:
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


def evidence():
    key = {}
    with (DATA / "key/evidence.csv").open(encoding="utf-8-sig") as file:
        for row in csv.DictReader(file):
            name = row["id"]
            if name in key or row["true"] not in ("0", "1") or not all(row.values()):
                raise ValueError(f"Invalid evidence for {name}")
            key[name] = int(row["true"])
    if key.keys() != blind("en").keys() or key.keys() != blind("ru").keys():
        raise ValueError("Input and evidence IDs differ")
    return key


def score(key, predictions):
    if key.keys() != predictions.keys():
        raise ValueError(f"ID mismatch {key.keys() ^ predictions.keys()}")
    correct = abstain = 0
    errors = []
    for name, label in key.items():
        p = predictions[name]["p_true"]
        if type(p) not in (int, float) or not 0 <= p <= 1:
            raise ValueError(f"Invalid probability for {name}")
        errors.append((p - label) ** 2)
        if p == 0.5:
            abstain += 1
        else:
            correct += (p > 0.5) == label
    decided = len(key) - abstain
    return dict(n=len(key), brier=sum(errors) / len(key), correct=correct,
                abstain=abstain, accuracy_decided=correct / decided if decided else None)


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
    args = parser.parse_args()
    if args.command == "score":
        result = score(evidence(), read_rows(args.predictions))
        result.update(predictions_sha256=digest(args.predictions),
                      key_sha256=digest(DATA / "key/evidence.csv"))
        print(json.dumps(result, sort_keys=True))
    else:
        for row in generate(args.command, args.lang):
            print(json.dumps(row, ensure_ascii=False))


if __name__ == "__main__":
    main()
