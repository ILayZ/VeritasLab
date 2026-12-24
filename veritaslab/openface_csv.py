"""Offline import of a locally supplied, reviewed OpenFace AU CSV.

No model download, execution, or identification. A reviewed all-face inventory,
time origin and cuts are required; a single-target crop/export must not be used
to assert that only one face existed in the scene.
"""
from __future__ import annotations

import argparse
import csv
from decimal import Decimal, InvalidOperation, ROUND_HALF_UP
from pathlib import Path

from veritaslab.face_features import (
    CHANNELS, canonical, digest, read_jsonl, sha, text, validate_window,
)

AUS = CHANNELS["openface_au_v1"]
REQUIRED = {"frame", "face_id", "timestamp", "confidence", "success", *AUS}
MANIFEST_FIELDS = {
    "media_sha256", "csv_sha256", "source_time_origin_ms", "all_faces_reviewed",
    "shot_inventory_reviewed", "cut_times_ms", "detector_version", "detector_config_sha256",
}


def decimal(s, field):
    try:
        n = Decimal(s)
    except (InvalidOperation, TypeError, ValueError) as exc:
        raise ValueError(f"Invalid {field}") from exc
    if not n.is_finite() or abs(n) > Decimal(10**12):
        raise ValueError(f"Invalid {field}")
    return n


def whole(s, field):
    n = decimal(s, field)
    if n != n.to_integral_value():
        raise ValueError(f"Expected integral {field}")
    return int(n)


def timestamp_ms(s, origin):
    seconds = decimal(s,"timestamp")
    if seconds < 0:
        raise ValueError("Negative timestamp")
    return origin + int((seconds * 1000).to_integral_value(rounding=ROUND_HALF_UP))


def load_manifest(path):
    rows = read_jsonl(path)
    if len(rows) != 1 or set(rows[0]) != MANIFEST_FIELDS:
        raise ValueError("Expected one canonical reviewed OpenFace manifest JSON object")
    m = rows[0]
    if (not all(sha(m[k]) for k in ("media_sha256","csv_sha256","detector_config_sha256"))
            or not text(m["detector_version"])
            or type(m["source_time_origin_ms"]) is not int
            or not 0 <= m["source_time_origin_ms"] <= 10**12
            or m["all_faces_reviewed"] is not True
            or m["shot_inventory_reviewed"] is not True
            or not isinstance(m["cut_times_ms"], list)
            or any(type(t) is not int or t < m["source_time_origin_ms"] for t in m["cut_times_ms"])
            or m["cut_times_ms"] != sorted(set(m["cut_times_ms"]))):
        raise ValueError("Unreviewed or invalid source/track/shot manifest")
    return m


def parse_csv(csv_path: Path, origin: int):
    samples = []
    last_frame = last_stamp = None
    ids = set()
    with csv_path.open(encoding="utf-8-sig",newline="") as file:
        reader = csv.reader(file)
        try:
            headers = [x.strip() for x in next(reader)]
        except StopIteration as exc:
            raise ValueError("Empty detector CSV") from exc
        if not REQUIRED.issubset(headers) or len(headers) != len(set(headers)):
            raise ValueError("OpenFace CSV missing required columns or duplicate headers")
        for line_no, values in enumerate(reader, 2):
            if len(values) != len(headers):
                raise ValueError(f"CSV line {line_no}: incorrect column count")
            r = dict(zip(headers,(v.strip() for v in values),strict=True))
            frame = whole(r["frame"],"frame")
            raw_stamp = decimal(r["timestamp"],"timestamp")
            stamp = timestamp_ms(r["timestamp"],origin)
            track = whole(r["face_id"],"ephemeral face_id")
            ok = whole(r["success"],"success")
            confidence = decimal(r["confidence"],"confidence")
            if frame < 1 or track < 0 or ok not in (0,1) or not 0 <= confidence <= 1:
                raise ValueError(f"CSV line {line_no}: invalid frame/track/success/confidence")
            if last_frame is not None and frame < last_frame:
                raise ValueError("CSV frame order is not monotonic")
            if frame != last_frame:
                if last_frame is not None and frame != last_frame+1:
                    raise ValueError("Missing CSV frame index; expected explicit failure rows")
                if last_stamp is not None and stamp <= last_stamp:
                    raise ValueError("CSV frame timestamps are not strictly monotonic at ms precision")
                ids = set()
                samples.append({"timestamp_ms":stamp,"raw_timestamp":raw_stamp,"tracks":[]})
            elif raw_stamp != samples[-1]["raw_timestamp"] or stamp != last_stamp:
                raise ValueError("Different timestamps for rows in the same frame")
            if track in ids:
                raise ValueError("Duplicate ephemeral track within frame")
            ids.add(track)
            scores = {name:float(decimal(r[name],name)) for name in AUS} if ok else {}
            samples[-1]["tracks"].append({"track_id":str(track),"success":bool(ok),
                                           "confidence":float(confidence),"scores":scores})
            last_frame,last_stamp = frame,stamp
    return samples


def import_frames(windows, csv_path: Path, manifest_path: Path):
    manifest = load_manifest(manifest_path)
    if digest(csv_path) != manifest["csv_sha256"]:
        raise ValueError("CSV SHA-256 mismatch")
    tracking_sha = digest(manifest_path)
    if not windows:
        raise ValueError("No reviewed OpenFace windows")
    ids = set()
    for w in windows:
        validate_window(w)
        if (w["schema"]!="openface_au_v1" or w["media_sha256"]!=manifest["media_sha256"]
                or w["tracking_run_sha256"]!=tracking_sha or w["id"] in ids):
            raise ValueError("Window does not match pinned OpenFace manifest")
        ids.add(w["id"])
    samples = parse_csv(csv_path,manifest["source_time_origin_ms"])
    result = []
    for w in windows:
        selected = [s for s in samples if w["start_ms"]<=s["timestamp_ms"]<w["end_ms"]]
        cut_indices = set()
        for cut in manifest["cut_times_ms"]:
            if selected and w["start_ms"]<=cut<w["end_ms"]:
                cut_indices.add(next((i for i,s in enumerate(selected)
                                      if s["timestamp_ms"]>=cut),len(selected)-1))
        for i,s in enumerate(selected):
            successful = [t for t in s["tracks"] if t["success"]]
            target = next((t for t in successful if t["track_id"]==w["target_track"]),None)
            result.append({
                "id":w["id"],"media_sha256":w["media_sha256"],
                "timestamp_ms":s["timestamp_ms"],
                # Count multiple candidates conservatively, even if one of
                # their tracks reports failure. Zero successes means no face.
                "face_count":len(s["tracks"]) if successful else 0,
                "track_id":target["track_id"] if target else None,
                "target_tracked":target is not None,
                "tracking_confidence":target["confidence"] if target else 0.0,
                "cut":i in cut_indices,
                "scores":target["scores"] if target else {},
            })
    return result


def main():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument("--windows",type=Path,required=True)
    p.add_argument("--csv",type=Path,required=True)
    p.add_argument("--manifest",type=Path,required=True)
    p.add_argument("--output",type=Path,required=True)
    args = p.parse_args()
    frames=import_frames(read_jsonl(args.windows),args.csv,args.manifest)
    args.output.mkdir(parents=True,exist_ok=False)
    path=args.output/"frames.jsonl"
    path.write_text("".join(canonical(r)+"\n" for r in frames),encoding="utf-8")
    (args.output/"import-manifest.json").write_text(canonical({
        "rows":len(frames),"frames_sha256":digest(path),"reviewed_tracking_manifest_sha256":digest(args.manifest),
        "csv_sha256":digest(args.csv),"windows_sha256":digest(args.windows),
        "scope":"imported_local_precomputed_numeric_detector_csv_no_detector_execution",
    })+"\n",encoding="utf-8")


if __name__=="__main__":
    main()
