"""Offline summaries of reviewed, precomputed facial movement tracks.

This adapter does not identify people, decode video, detect cuts, or infer emotion,
intent, dishonesty or factual truth. Cut and target flags must originate in the
reviewed tracking/shot inventory, not be inferred by this module.
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import re
from collections import defaultdict
from pathlib import Path

SHA256 = re.compile(r"[0-9a-f]{64}")
CHANNELS = {
    # These are numerical detector outputs naming observable movements, not labels
    # of mental state. Schema names/ranges are not interchangeable.
    "blendshape_v1": ("eyeBlinkLeft", "eyeBlinkRight", "jawOpen", "browInnerUp",
                      "mouthPucker", "mouthStretchLeft", "mouthStretchRight"),
    "openface_au_v1": ("AU01_r", "AU02_r", "AU04_r", "AU12_r", "AU14_r", "AU17_r",
                      "AU20_r", "AU25_r", "AU26_r", "AU45_r"),
}
MAX_SCORE = {"blendshape_v1": 1.0, "openface_au_v1": 5.0}
WINDOW_FIELDS = {
    "id", "media_sha256", "start_ms", "end_ms", "target_track", "alignment_reviewed",
    "shot_inventory_reviewed", "schema", "tracking_run_sha256",
}
FRAME_FIELDS = {
    "id", "media_sha256", "timestamp_ms", "track_id", "face_count", "target_tracked",
    "tracking_confidence", "cut", "scores",
}
KEY = ("id", "media_sha256", "start_ms", "end_ms")
MIN_CONFIDENCE = 0.8
MIN_WINDOW_MS = 1000
MAX_WINDOW_MS = 120_000
MAX_GAP_MS = 250
EDGE_TOLERANCE_MS = 125
MIN_FRAMES_PER_SEC = 4


def digest(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def read_jsonl(path: Path, *, allow_empty: bool = False) -> list[dict]:
    def pairs(items):
        result = {}
        for k, v in items:
            if k in result:
                raise ValueError(f"duplicate JSON key {k!r}")
            result[k] = v
        return result

    def finite_only(s):
        raise ValueError(f"nonfinite JSON constant {s}")

    rows = []
    for line_no, line in enumerate(path.read_text(encoding="utf-8").splitlines(), 1):
        try:
            row = json.loads(line, object_pairs_hook=pairs, parse_constant=finite_only)
        except ValueError as exc:
            raise ValueError(f"{path}:{line_no}: {exc}") from exc
        if not isinstance(row, dict):
            raise ValueError(f"{path}:{line_no}: expected a JSON object")
        rows.append(row)
    if not rows and not allow_empty:
        raise ValueError(f"{path}: empty input")
    return rows


def canonical(obj) -> str:
    return json.dumps(obj, sort_keys=True, ensure_ascii=True, allow_nan=False, separators=(",", ":"))


def finite_number(x) -> bool:
    return type(x) in (int, float) and not isinstance(x, bool) and -1e12 <= x <= 1e12


def text(x) -> bool:
    return isinstance(x, str) and bool(x.strip()) and len(x) <= 256


def sha(x) -> bool:
    return isinstance(x, str) and SHA256.fullmatch(x) is not None


def valid_key(row: dict) -> bool:
    return (text(row.get("id")) and sha(row.get("media_sha256"))
            and type(row.get("start_ms")) is int and type(row.get("end_ms")) is int
            and 0 <= row["start_ms"] < row["end_ms"])


def validate_window(row: dict) -> None:
    if (set(row) != WINDOW_FIELDS or not valid_key(row) or not text(row["target_track"])
            or not isinstance(row["schema"], str) or row["schema"] not in CHANNELS
            or not sha(row["tracking_run_sha256"])
            or type(row["alignment_reviewed"]) is not bool
            or type(row["shot_inventory_reviewed"]) is not bool):
        raise ValueError("Malformed reviewed window")


def validate_frame(row: dict) -> None:
    if (set(row) != FRAME_FIELDS or not text(row["id"]) or not sha(row["media_sha256"])
            or type(row["timestamp_ms"]) is not int or row["timestamp_ms"] < 0
            or type(row["face_count"]) is not int or row["face_count"] < 0
            or not (row["track_id"] is None or text(row["track_id"]))
            or type(row["target_tracked"]) is not bool or type(row["cut"]) is not bool
            or not finite_number(row["tracking_confidence"])
            or not 0 <= row["tracking_confidence"] <= 1 or not isinstance(row["scores"], dict)):
        raise ValueError("Malformed frame")


def feature_names(schema: str) -> tuple[str, ...]:
    return tuple(f"{name}.{stat}" for name in CHANNELS[schema]
                 for stat in ("mean", "sd", "mean_abs_velocity_per_s"))


def aggregate(window: dict, frames: list[dict]) -> dict:
    validate_window(window)
    for frame in frames:
        validate_frame(frame)
        if frame["id"] != window["id"] or frame["media_sha256"] != window["media_sha256"]:
            raise ValueError("Frame/window id or source digest mismatch")
    t0, t1 = window["start_ms"], window["end_ms"]
    duration = t1 - t0
    stamps = [r["timestamp_ms"] for r in frames]
    # Require the adapter input to preserve order; never sort bad timestamp data
    # into apparent validity.
    reasons = []
    if not window["alignment_reviewed"]:
        reasons.append("alignment_unreviewed")
    if not window["shot_inventory_reviewed"]:
        reasons.append("shot_inventory_unreviewed")
    if duration < MIN_WINDOW_MS:
        reasons.append("window_too_short")
    elif duration > MAX_WINDOW_MS:
        reasons.append("window_too_long")
    if not frames:
        reasons.append("no_frames")
    if any(not t0 <= stamp < t1 for stamp in stamps):
        reasons.append("frame_outside_reviewed_window")
    gaps = [b - a for a, b in zip(stamps, stamps[1:])]
    if any(gap <= 0 for gap in gaps):
        reasons.append("nonmonotonic_timestamps")
    if frames and (stamps[0] - t0 > EDGE_TOLERANCE_MS
                   or t1 - stamps[-1] > EDGE_TOLERANCE_MS
                   or any(gap > MAX_GAP_MS for gap in gaps)
                   or len(frames) * 1000 < duration * MIN_FRAMES_PER_SEC):
        reasons.append("insufficient_temporal_coverage")
    if any(r["cut"] for r in frames):
        reasons.append("cut_in_window")
    if any(r["face_count"] != 1 for r in frames):
        reasons.append("missing_or_multiple_faces")
    if any(not r["target_tracked"] or r["track_id"] != window["target_track"]
           for r in frames):
        reasons.append("target_track_not_continuous")
    if any(r["tracking_confidence"] < MIN_CONFIDENCE for r in frames):
        reasons.append("low_tracking_confidence")
    names = CHANNELS[window["schema"]]
    maximum = MAX_SCORE[window["schema"]]
    if any(set(r["scores"]) != set(names) or any(
            not finite_number(v) or not 0 <= v <= maximum for v in r["scores"].values()
    ) for r in frames):
        reasons.append("missing_or_invalid_movement_scores")
    if len(frames) < 2:
        reasons.append("insufficient_frames")
    quality = {
        "frame_count": len(frames),
        "first_timestamp_ms": stamps[0] if stamps else None,
        "last_timestamp_ms": stamps[-1] if stamps else None,
        "max_gap_ms": max(gaps, default=None),
        "reasons": reasons,
    }
    result = {k: window[k] for k in KEY}
    result.update(schema=window["schema"], tracking_run_sha256=window["tracking_run_sha256"],
                  status="blocked" if reasons else "valid", features=None, quality=quality)
    if reasons:
        return result

    # Time-weighted means and population deviations using piecewise-linear
    # interpolation on complete tracks; no interpolation across gaps/cuts.
    # Endpoint extension is bounded by the edge gate; velocity only observed
    # frame-to-frame, explicitly normalized to seconds.
    features = {}
    weights = [0.0] * len(stamps)
    weights[0] = stamps[0] - t0
    weights[-1] = t1 - stamps[-1]
    for i, dt in enumerate(gaps):
        weights[i] += dt / 2
        weights[i + 1] += dt / 2
    for name in names:
        values = [float(r["scores"][name]) for r in frames]
        mean = math.fsum(w * v for w, v in zip(weights, values)) / duration
        # Exact second centered moment under piecewise-linear interpolation.
        centered = [v - mean for v in values]
        variance_integral = ((stamps[0] - t0) * centered[0]**2
                             + (t1 - stamps[-1]) * centered[-1]**2)
        variance_integral += math.fsum(
            gap * (a*a + a*b + b*b) / 3
            for gap, a, b in zip(gaps, centered, centered[1:])
        )
        velocity = 1000 * math.fsum(abs(b-a) for a, b in zip(values, values[1:])) / sum(gaps)
        features[f"{name}.mean"] = mean
        features[f"{name}.sd"] = math.sqrt(max(0, variance_integral / duration))
        features[f"{name}.mean_abs_velocity_per_s"] = velocity
    result["features"] = features
    return result


def summarize(windows: list[dict], frames: list[dict]) -> list[dict]:
    if not windows:
        raise ValueError("No reviewed windows")
    index = {}
    for window in windows:
        validate_window(window)
        if window["id"] in index:
            raise ValueError("Duplicate reviewed window id")
        index[window["id"]] = window
    grouped = defaultdict(list)
    for frame in frames:
        validate_frame(frame)
        if frame["id"] not in index:
            raise ValueError("Frame without a reviewed window")
        grouped[frame["id"]].append(frame)
    return [aggregate(w, grouped[w["id"]]) for w in windows]


def main() -> None:
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows", type=Path, required=True)
    p.add_argument("--frames", type=Path, required=True)
    p.add_argument("--output", type=Path, required=True)
    args = p.parse_args()
    rows = summarize(read_jsonl(args.windows), read_jsonl(args.frames, allow_empty=True))
    args.output.mkdir(parents=True, exist_ok=False)
    features_path = args.output / "face.jsonl"
    features_path.write_text("".join(canonical(r)+"\n" for r in rows), encoding="utf-8")
    counts = {s: sum(r["status"] == s for r in rows) for s in ("valid", "blocked")}
    report = {"counts": counts, "windows_sha256": digest(args.windows),
              "frames_sha256": digest(args.frames), "face_sha256": digest(features_path),
              "scope": "observable_movement_only_no_mental_state_or_truth_inference"}
    (args.output / "manifest.json").write_text(canonical(report)+"\n", encoding="utf-8")


if __name__ == "__main__":
    main()
