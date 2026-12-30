"""Local aggregate-only POLLY entry point: python -m veritaslab.polly_timing_csv dataset.csv."""
import csv
import hashlib
import io
import json
import platform
import re
import subprocess
import sys
import warnings
from importlib.metadata import version, PackageNotFoundError
from pathlib import Path
from urllib.parse import urlsplit

from .external_corpus_screen import FIELDS, seconds
from .polly_timing_synth import Blocked, Row, video_key, _calculate

OFFICIAL_SHA256 = "5cb2ea3fc9d47ed4e2d4c1b232ffafd0f75a155866636a78a58d024c1b5cd12c"
PINNED = {"python": "3.12.16", "numpy": "2.3.5", "scipy": "1.17.0", "scikit-learn": "1.8.0"}


def versions():
    try:
        return {k: platform.python_version() if k == "python" else version(k) for k in PINNED}
    except PackageNotFoundError:
        return {}


def revision():
    root = Path(__file__).resolve().parents[1]
    def git(*args):
        return subprocess.check_output(["git", *args], cwd=root, stderr=subprocess.DEVNULL,
                                       text=True).strip()
    sha = git("rev-parse", "HEAD")
    if not re.fullmatch("[0-9a-f]{40}", sha) or git("status", "--porcelain", "--", "veritaslab"):
        raise Blocked("unverified_revision")
    return sha


def clock(value):
    value = value.strip()
    t = seconds(value) if value.isascii() and len(value) <= 64 else None
    return "" if t is None else str(t)


def platform_bucket(url):
    if not url:
        return "missing_url"
    if video_key(url):
        return "youtube_resolved"
    try:
        host = urlsplit(url).hostname or ""
    except ValueError:
        return "malformed_url"
    if any(host == h or host.endswith("." + h)
           for h in ("youtube.com", "youtu.be", "youtube-nocookie.com")):
        return "youtube_unresolved"
    return "other_platform" if host else "malformed_url"


def parse_official_csv(raw):
    digest = hashlib.sha256(raw).hexdigest()
    if digest != OFFICIAL_SHA256:
        raise Blocked("sha256_mismatch")
    rows = []
    audit = dict(missing_url=0, youtube_resolved=0, youtube_unresolved=0,
                 other_platform=0, malformed_url=0, verification_present={"F": 0, "T": 0})
    try:
        reader = csv.reader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
        header = next(reader, [])
        if len(header) != len(FIELDS) or set(header) != FIELDS:
            raise Blocked("invalid_header")
        for number, record in enumerate(reader, 1):
            if len(record) != len(header) or not any(x.strip() for x in record):
                raise Blocked("invalid_record")
            item = dict(zip(header, record))
            label = item["label"]
            if label not in ("F", "T"):
                raise Blocked("invalid_label")
            url = item["video_url"].strip()
            audit[platform_bucket(url)] += 1
            audit["verification_present"][label] += int(bool(item["verification_url"].strip()))
            rows.append(Row(f"{digest}:{number:03d}", item["subject_name"].strip(), url,
                            label, clock(item["clip_start"]), clock(item["clip_end"])))
    except (UnicodeError, csv.Error):
        raise Blocked("invalid_csv") from None
    if len(rows) != 148:
        raise Blocked("invalid_count")
    return rows, audit


def main(args):
    try:
        if len(args) != 1 or Path(args[0]).name != "dataset.csv":
            raise Blocked("invalid_arguments")
        stack = versions()
        if stack != PINNED:
            raise Blocked("version_mismatch")
        sha = revision()
        rows, audit = parse_official_csv(Path(args[0]).read_bytes())
        with warnings.catch_warnings():
            warnings.simplefilter("ignore")
            report = _calculate(rows, "official_metadata")
        if report["status"] != "ok":
            raise Blocked(report["reason"])
        report["receipt"] = dict(versions=stack, commit=sha, sha256=OFFICIAL_SHA256, **audit)
        print(json.dumps(report, sort_keys=True, allow_nan=False))
        return 0
    except Blocked as exc:
        print(str(exc), file=sys.stderr)
    except Exception:
        print("calculation_failed", file=sys.stderr)
    return 1


if __name__ == "__main__":
    sys.exit(main(sys.argv[1:]))
