"""Offline, label-free technical media audit. Never infer identity or truth."""
from __future__ import annotations

import argparse
from array import array
import csv
from decimal import Decimal, InvalidOperation
import hashlib
import io
import json
import math
import operator
import os
from pathlib import Path, PurePosixPath
import platform
import re
import stat
import subprocess
import sys
import tempfile
import zipfile

SCHEMA_VERSION = "1"
MANIFEST_COLUMNS = {"pair", "clip_sha256", "source", "start", "end", "language"}
SHA = re.compile(r"[0-9a-f]{64}")
EXTENSIONS = {".mp4", ".mov", ".mkv", ".webm", ".avi", ".m4v"}
FORMATS = "mov,matroska,avi,webm"
MAX_MEDIA_BYTES = 1024**3
MAX_TOTAL_BYTES = 16 * 1024**3
MAX_MEMBERS = 10000
MAX_MANIFEST_BYTES = 16 * 1024**2
MAX_VIDEO_RAW = 512 * 1024**2
MAX_PCM_RAW = 64 * 1024**2
FRAME_BYTES = 64 * 36 * 3
RATE = 8000
GAP_LIMIT = Decimal("0.25")
DURATION_LIMIT = Decimal("1")
JUMP_THRESHOLD = 0.23
INTEGRITY_FLAGS = {
    "media_hash_missing", "duplicate_media_bytes", "hash_copy_mismatch",
    "probe_failed", "probe_timeout", "probe_invalid",
    "no_moving_video_stream", "no_audio_stream",
    "video_decode_failed", "video_decode_timeout", "video_decode_empty",
    "video_decode_output_limit", "video_decode_frame_count_disagrees", "video_decode_duration_short",
    "audio_decode_failed", "audio_decode_timeout", "audio_decode_empty",
    "audio_decode_output_limit", "audio_decode_duration_mismatch",
}
FIELDS = [
    "schema_version", "qc_code_sha256", "manifest_sha256", "archive_sha256",
    "python_version", "ffmpeg_version", "ffprobe_version", "clip_sha256",
    "measured_sha256", "matching_media_count", "media_bytes", "status", "flags",
    "container_duration_s", "source_span_s", "duration_minus_source_s",
    "video_stream_count", "moving_video_stream_count", "attached_picture_count",
    "audio_stream_count", "primary_video_codec", "primary_audio_codec", "width", "height",
    "video_start_s", "video_duration_s", "audio_start_s", "audio_duration_s",
    "av_start_gap_s", "av_end_gap_s", "video_decode_ok", "audio_decode_ok",
    "reported_primary_video_frames", "decoded_primary_video_frames", "independent_ffprobe_decoded_frames",
    "frame_count_metadata_difference", "frame_count_recheck_status", "decoded_video_timeline_s",
    "high_frame_jump_count", "decoded_audio_s", "rms_dbfs", "quiet_100ms_fraction",
    "near_fullscale_pcm_fraction", "semantic_alignment_verified", "eligibility_assessed",
]


def digest(path: Path) -> str:
    with path.open("rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def finite_decimal(value):
    """None denotes unknown, never zero or an inferred value."""
    if isinstance(value, bool):
        return None
    try:
        d = Decimal(str(value))
    except (InvalidOperation, ValueError):
        return None
    return d if d.is_finite() else None


def source_seconds(value: str):
    """Parse explicit M:SS[.fraction] or H:MM:SS[.fraction], not a guess."""
    if not isinstance(value, str) or not re.fullmatch(r"\d{1,6}:\d{2}(?::\d{2})?(?:\.\d{1,6})?", value.strip()):
        return None
    parts = value.strip().split(":")
    try:
        nums = [Decimal(x) for x in parts]
    except InvalidOperation:
        return None
    if any(v < 0 or v >= 60 for v in nums[1:]):
        return None
    total = Decimal(0)
    for n in nums:
        total = total * 60 + n
    return total


def read_manifest(path: Path):
    if path.stat().st_size > MAX_MANIFEST_BYTES:
        raise ValueError("manifest exceeds size limit")
    raw = path.read_bytes()
    reader = csv.DictReader(io.StringIO(raw.decode("utf-8-sig"), newline=""), strict=True)
    if not reader.fieldnames or len(reader.fieldnames) != len(MANIFEST_COLUMNS) or set(reader.fieldnames) != MANIFEST_COLUMNS:
        raise ValueError("expected exactly label-free pair,clip_sha256,source,start,end,language columns")
    items = {}
    for row in reader:
        if None in row or any(v is None for v in row.values()):
            raise ValueError("malformed manifest row")
        h = row["clip_sha256"]
        if not SHA.fullmatch(h) or h in items:
            raise ValueError("invalid or duplicate manifest SHA-256")
        items[h] = (row["start"], row["end"])
        if len(items) > MAX_MEMBERS:
            raise ValueError("too many manifest rows")
    if not items:
        raise ValueError("empty manifest")
    return items, hashlib.sha256(raw).hexdigest()


def _materialize(src, suffix, tmp: Path, expected, matches):
    """Hash the exact bytes copied for probing; never use archive member paths."""
    h = hashlib.sha256()
    n = 0
    candidate = tmp / "candidate.media"
    with candidate.open("wb") as out:
        while chunk := src.read(1024 * 1024):
            n += len(chunk)
            if n > MAX_MEDIA_BYTES:
                raise ValueError("media member exceeds size limit")
            h.update(chunk)
            out.write(chunk)
    key = h.hexdigest()
    if key in expected:
        if key in matches:
            matches[key][1] += 1
            candidate.unlink()
        else:
            local = tmp / (key + suffix)
            candidate.rename(local)
            matches[key] = [local, 1, n]
    else:
        candidate.unlink()
    return n


def _safe_zip_member(info):
    p = PurePosixPath(info.filename)
    if p.is_absolute() or "\\" in info.filename or ".." in p.parts:
        raise ValueError("unsafe archive media member path")
    kind = stat.S_IFMT(info.external_attr >> 16)
    if kind not in (0, stat.S_IFREG):
        raise ValueError("nonregular archive media member")
    return p.suffix.lower()


def index_media(expected, tmp, *, archive=None, archive_prefix="Video/", media_dir=None):
    if (archive is None) == (media_dir is None):
        raise ValueError("choose exactly one local archive or media directory")
    matches = {}
    total = count = 0
    if archive is not None:
        if not archive_prefix.endswith("/") or PurePosixPath(archive_prefix).is_absolute() or ".." in PurePosixPath(archive_prefix).parts or "\\" in archive_prefix:
            raise ValueError("invalid archive prefix")
        with zipfile.ZipFile(archive) as z:
            seen = set()
            for info in z.infolist():
                if not info.filename.startswith(archive_prefix) or info.is_dir():
                    continue
                suffix = PurePosixPath(info.filename).suffix.lower()
                if suffix not in EXTENSIONS:
                    continue
                _safe_zip_member(info)
                if info.filename in seen:
                    raise ValueError("duplicate archive member name")
                seen.add(info.filename)
                count += 1
                if count > MAX_MEMBERS or info.file_size > MAX_MEDIA_BYTES or total + info.file_size > MAX_TOTAL_BYTES:
                    raise ValueError("archive scan limits exceeded")
                with z.open(info) as src:
                    total += _materialize(src, suffix, tmp, expected, matches)
                    if total > MAX_TOTAL_BYTES:
                        raise ValueError("archive scan limits exceeded")
    else:
        if media_dir.is_symlink() or not media_dir.is_dir():
            raise ValueError("expected regular media directory")
        for path in sorted(media_dir.iterdir()):
            if path.suffix.lower() not in EXTENSIONS:
                continue
            if path.is_symlink() or not path.is_file():
                raise ValueError("nonregular local media input")
            count += 1
            size = path.stat().st_size
            if count > MAX_MEMBERS or size > MAX_MEDIA_BYTES or total + size > MAX_TOTAL_BYTES:
                raise ValueError("media scan limits exceeded")
            with path.open("rb") as src:
                total += _materialize(src, path.suffix.lower(), tmp, expected, matches)
                if total > MAX_TOTAL_BYTES:
                    raise ValueError("media scan limits exceeded")
    return matches


def _version(executable):
    try:
        p = subprocess.run([executable, "-version"], capture_output=True, check=True, timeout=15)
        first = p.stdout.decode("utf-8", errors="replace").splitlines()[0]
        # Include only the executable version line (not platform paths/configuration).
        return first[:250]
    except (OSError, subprocess.SubprocessError, IndexError) as exc:
        raise ValueError("ffmpeg and ffprobe must be installed locally") from exc


def _positive_int(value):
    try:
        n = int(value)
        return n if n > 0 else None
    except (TypeError, ValueError, OverflowError):
        return None


def _stream_fields(stream):
    return finite_decimal(stream.get("start_time")), finite_decimal(stream.get("duration"))


def _good_duration(value):
    return value is not None and value > 0


def _moving_video(stream):
    return stream.get("codec_type") == "video" and stream.get("disposition", {}).get("attached_pic") != 1


def add_interval_flags(row, flags, start, end):
    lo, hi = source_seconds(start), source_seconds(end)
    if lo is None or hi is None or hi <= lo:
        flags.add("source_interval_invalid")
        return
    row["source_span_s"] = hi - lo
    if _good_duration(row.get("container_duration_s")):
        delta = row["container_duration_s"] - row["source_span_s"]
        row["duration_minus_source_s"] = delta
        if abs(delta) > DURATION_LIMIT:
            flags.add("duration_vs_source_span_gt_1s")


def add_stream_gap_flags(row, flags):
    vs, vd = row.get("video_start_s"), row.get("video_duration_s")
    a_s, ad = row.get("audio_start_s"), row.get("audio_duration_s")
    if vs is None or a_s is None:
        flags.add("av_start_unknown")
    else:
        row["av_start_gap_s"] = abs(vs - a_s)
        if row["av_start_gap_s"] > GAP_LIMIT:
            flags.add("av_start_gap_gt_250ms")
    if vs is None or a_s is None or not _good_duration(vd) or not _good_duration(ad):
        flags.add("av_end_unknown")
    else:
        row["av_end_gap_s"] = abs(vs + vd - a_s - ad)
        if row["av_end_gap_s"] > GAP_LIMIT:
            flags.add("av_end_gap_gt_250ms")


def _probe(path, timeout):
    return subprocess.run(
        ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
         "-format_whitelist", FORMATS, "-show_format", "-show_streams", "-of", "json", str(path)],
        capture_output=True, timeout=timeout, check=True,
    )


def _decode(path, index, mode, raw, timeout):
    common = ["ffmpeg", "-nostdin", "-hide_banner", "-v", "error", "-xerror",
              "-err_detect", "explode", "-protocol_whitelist", "file",
              "-format_whitelist", FORMATS, "-threads", "1", "-i", str(path),
              "-map", f"0:{index}", "-threads", "1", "-filter_threads", "1", "-sn", "-dn", "-nostats", "-progress", "pipe:1", "-y"]
    if mode == "video":
        args = ["-an", "-vf", "scale=64:36,format=rgb24", "-fps_mode", "passthrough",
                "-pix_fmt", "rgb24", "-f", "rawvideo", "-fs", str(MAX_VIDEO_RAW)]
    else:
        args = ["-vn", "-ar", str(RATE), "-ac", "1", "-f", "s16le", "-fs", str(MAX_PCM_RAW)]
    return subprocess.run(common + args + [str(raw)], stdout=subprocess.PIPE,
                          stderr=subprocess.DEVNULL, timeout=timeout, check=False)


def _video_metrics(raw, row, flags):
    size = raw.stat().st_size
    if size >= MAX_VIDEO_RAW - FRAME_BYTES:
        flags.add("video_decode_output_limit")
        return
    if size == 0 or size % FRAME_BYTES:
        flags.add("video_decode_empty")
        return
    row["decoded_primary_video_frames"] = size // FRAME_BYTES
    reported = row.get("reported_primary_video_frames")
    if reported is not None:
        row["frame_count_metadata_difference"] = reported - row["decoded_primary_video_frames"]
    jumps = 0
    with raw.open("rb") as f:
        prev = f.read(FRAME_BYTES)
        while frame := f.read(FRAME_BYTES):
            # Exactly the D-02 coarse RGB mean absolute interframe difference.
            delta = sum(map(abs, map(operator.sub, frame, prev))) / (255 * FRAME_BYTES)
            jumps += delta >= JUMP_THRESHOLD
            prev = frame
    row["high_frame_jump_count"] = jumps
    if jumps:
        flags.add("possible_edit_or_camera_motion")
    row["video_decode_ok"] = True


def _count_frames(path, index, timeout):
    # Container nb_frames often counts packets including an edit-list preroll
    # (not displayable frames). Recount actual decoded frames independently.
    command = ["ffprobe", "-v", "error", "-protocol_whitelist", "file",
               "-format_whitelist", FORMATS, "-select_streams", str(index),
               "-count_frames", "-show_entries", "stream=index,nb_read_frames",
               "-of", "json", str(path)]
    proc = subprocess.run(command, capture_output=True, check=True, timeout=timeout)
    if proc.stderr:
        raise ValueError("decoder recheck reported errors")
    streams = json.loads(proc.stdout)["streams"]
    if len(streams) != 1 or streams[0]["index"] != index:
        raise ValueError("decoder recheck stream mismatch")
    count = _positive_int(streams[0].get("nb_read_frames"))
    if count is None:
        raise ValueError("decoder recheck unavailable")
    return count


def _verify_video_count(path, index, timeout, row, flags):
    difference = row.get("frame_count_metadata_difference")
    if difference is None:
        row["frame_count_recheck_status"] = "metadata_unavailable"
        return
    if difference == 0:
        row["frame_count_recheck_status"] = "metadata_equal"
        return
    try:
        count = _count_frames(path, index, timeout)
    except (subprocess.SubprocessError, ValueError, KeyError, TypeError):
        row["frame_count_recheck_status"] = "unavailable"
        flags.add("video_frame_count_recheck_unavailable")
        return
    row["independent_ffprobe_decoded_frames"] = count
    if count != row["decoded_primary_video_frames"]:
        row["frame_count_recheck_status"] = "decoded_counts_disagree"
        flags.add("video_decode_frame_count_disagrees")
        row["video_decode_ok"] = False
    else:
        row["frame_count_recheck_status"] = "decoded_counts_agree_metadata_differs"


def _video_progress_coverage(progress, row, flags):
    """Check declared duration against decoded output timeline when available.

    Video stream duration and raw decoded timeline may differ in origin or
    last-frame conventions; only flag material *shortage*, not excess.
    """
    lines = progress.decode("ascii", errors="replace").splitlines()
    timestamps = [finite_decimal(line.split("=", 1)[1]) for line in lines if line.startswith("out_time_us=")]
    timeline = next((v/1_000_000 for v in reversed(timestamps) if v is not None and v > 0), None)
    if timeline is not None:
        row["decoded_video_timeline_s"] = timeline
    if "progress=end" not in lines or timeline is None or not _good_duration(row.get("video_duration_s")):
        flags.add("video_decode_timeline_unverified")
    elif row["video_duration_s"] - timeline > GAP_LIMIT:
        flags.add("video_decode_duration_short")
        row["video_decode_ok"] = False


def _audio_metrics(raw, row, flags):
    size = raw.stat().st_size
    if size >= MAX_PCM_RAW - 2*RATE:
        flags.add("audio_decode_output_limit")
        return
    if size == 0 or size % 2:
        flags.add("audio_decode_empty")
        return
    n = size // 2
    row["decoded_audio_s"] = Decimal(n) / RATE
    if _good_duration(row.get("audio_duration_s")) and abs(row["decoded_audio_s"] - row["audio_duration_s"]) > GAP_LIMIT:
        flags.add("audio_decode_duration_mismatch")
        return
    energy = clipping = windows = quiet = 0
    with raw.open("rb") as f:
        while block := f.read(RATE // 10 * 2):
            samples = array("h", block)
            if sys.byteorder != "little":
                samples.byteswap()
            sq = sum(x * x for x in samples)
            energy += sq
            clipping += sum(abs(x) >= 32760 for x in samples)
            quiet += sq / len(samples) < (32768 * 10 ** (-45 / 20)) ** 2
            windows += 1
    row["rms_dbfs"] = round(20 * math.log10(max(1e-12, math.sqrt(energy/n)/32768)), 6)
    row["quiet_100ms_fraction"] = round(quiet / windows, 6)
    row["near_fullscale_pcm_fraction"] = round(clipping / n, 8)
    if row["rms_dbfs"] < -45 or quiet/windows > .5:
        flags.add("low_or_mostly_quiet_audio_review")
    if clipping/n > .001:
        flags.add("near_fullscale_samples_review")
    row["audio_decode_ok"] = True


def inspect_media(path, tmp, timeout, row, flags):
    try:
        probe = json.loads(_probe(path, timeout).stdout)
        streams = probe["streams"]
        if not isinstance(streams, list) or not all(isinstance(s, dict) for s in streams):
            raise ValueError("invalid streams")
        row["container_duration_s"] = finite_decimal(probe["format"].get("duration"))
        if not _good_duration(row["container_duration_s"]):
            flags.add("container_duration_unknown")
        idx = [s.get("index") for s in streams]
        if any(type(i) is not int or i < 0 for i in idx) or len(idx) != len(set(idx)):
            raise ValueError("invalid stream indices")
        videos = [s for s in streams if s.get("codec_type") == "video"]
        moving = [s for s in videos if _moving_video(s)]
        audio = [s for s in streams if s.get("codec_type") == "audio"]
    except subprocess.TimeoutExpired:
        flags.add("probe_timeout")
        return
    except subprocess.CalledProcessError:
        flags.add("probe_failed")
        return
    except (ValueError, KeyError, TypeError, AttributeError):
        flags.add("probe_invalid")
        return
    row.update(video_stream_count=len(videos), moving_video_stream_count=len(moving),
               attached_picture_count=len(videos)-len(moving), audio_stream_count=len(audio))
    if not moving:
        flags.add("no_moving_video_stream")
    elif len(moving) > 1:
        flags.add("multiple_moving_video_streams_review")
    if not audio:
        flags.add("no_audio_stream")
    elif len(audio) > 1:
        flags.add("multiple_audio_streams_review")
    if moving:
        v = moving[0]
        row.update(primary_video_codec=v.get("codec_name"), width=_positive_int(v.get("width")),
                   height=_positive_int(v.get("height")), reported_primary_video_frames=_positive_int(v.get("nb_frames")))
        row["video_start_s"], row["video_duration_s"] = _stream_fields(v)
    if audio:
        a = audio[0]
        row["primary_audio_codec"] = a.get("codec_name")
        row["audio_start_s"], row["audio_duration_s"] = _stream_fields(a)
    if moving and audio:
        add_stream_gap_flags(row, flags)
    for mode, media_streams, metrics in (("video", moving, _video_metrics), ("audio", audio, _audio_metrics)):
        row[f"{mode}_decode_ok"] = False
        if not media_streams:
            continue
        raw = tmp / (mode + ".raw")
        try:
            proc = _decode(path, media_streams[0]["index"], mode, raw, timeout)
            if proc.returncode != 0:
                flags.add(f"{mode}_decode_failed")
            elif not raw.is_file():
                flags.add(f"{mode}_decode_empty")
            else:
                metrics(raw, row, flags)
                if mode == "video" and row.get("video_decode_ok"):
                    _video_progress_coverage(proc.stdout, row, flags)
                    _verify_video_count(path, media_streams[0]["index"], timeout, row, flags)
        except subprocess.TimeoutExpired:
            flags.add(f"{mode}_decode_timeout")
        finally:
            raw.unlink(missing_ok=True)


def audit(manifest, output, *, archive=None, archive_prefix="Video/", media_dir=None,
          expected_archive_sha256=None, timeout=180):
    manifest, output = Path(manifest), Path(output)
    if output.exists():
        raise ValueError("refusing to overwrite audit output")
    if not isinstance(timeout, int) or not 1 <= timeout <= 600:
        raise ValueError("timeout must be 1..600 seconds")
    archive = Path(archive) if archive is not None else None
    media_dir = Path(media_dir) if media_dir is not None else None
    if archive is not None and (archive.is_symlink() or not archive.is_file()):
        raise ValueError("expected regular local archive")
    if expected_archive_sha256 is not None and (archive is None or not SHA.fullmatch(expected_archive_sha256)):
        raise ValueError("expected archive SHA requires a valid archive hash")
    expected, manifest_sha = read_manifest(manifest)
    archive_sha = digest(archive) if archive is not None else None
    if expected_archive_sha256 is not None and archive_sha != expected_archive_sha256:
        raise ValueError("archive SHA-256 mismatch")
    versions = dict(schema_version=SCHEMA_VERSION, qc_code_sha256=digest(Path(__file__)),
                    manifest_sha256=manifest_sha, archive_sha256=archive_sha,
                    python_version=platform.python_version(), ffmpeg_version=_version("ffmpeg"),
                    ffprobe_version=_version("ffprobe"))
    rows = []
    with tempfile.TemporaryDirectory(prefix="veritas-media-qc-") as directory:
        tmp = Path(directory)
        matches = index_media(set(expected), tmp, archive=archive,
                              archive_prefix=archive_prefix, media_dir=media_dir)
        if archive is not None and digest(archive) != archive_sha:
            raise ValueError("archive changed during scan")
        for h, interval in sorted(expected.items()):
            row = dict(versions, clip_sha256=h, matching_media_count=0,
                       semantic_alignment_verified=False, eligibility_assessed=False)
            flags = set()
            if h not in matches:
                flags.add("media_hash_missing")
            else:
                path, count, size = matches[h]
                row.update(matching_media_count=count, media_bytes=size, measured_sha256=digest(path))
                if count != 1:
                    flags.add("duplicate_media_bytes")
                if row["measured_sha256"] != h:
                    flags.add("hash_copy_mismatch")
                else:
                    inspect_media(path, tmp, timeout, row, flags)
                path.unlink()
            add_interval_flags(row, flags, *interval)
            row["flags"] = ";".join(sorted(flags))
            row["status"] = "integrity_failed" if flags & INTEGRITY_FLAGS else ("manual_review" if flags else "no_technical_flag")
            rows.append(row)
    # Exclusive create, private mode even with a permissive caller's umask.
    fd = os.open(output, os.O_CREAT | os.O_EXCL | os.O_WRONLY, 0o600)
    with os.fdopen(fd, "w", encoding="utf-8", newline="") as f:
        writer = csv.DictWriter(f, fieldnames=FIELDS)
        writer.writeheader()
        writer.writerows(rows)
    return rows


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--manifest", type=Path, required=True)
    sources = parser.add_mutually_exclusive_group(required=True)
    sources.add_argument("--archive", type=Path)
    sources.add_argument("--media-dir", type=Path)
    parser.add_argument("--archive-prefix", default="Video/")
    parser.add_argument("--expected-archive-sha256")
    parser.add_argument("--output", type=Path, required=True)
    parser.add_argument("--timeout", type=int, default=180)
    args = parser.parse_args(argv)
    try:
        rows = audit(**vars(args))
    except (OSError, ValueError, csv.Error, zipfile.BadZipFile, RuntimeError) as exc:
        # Never echo unknowable identifiers, filenames, URLs, source text or exception payload.
        print("media QC could not complete: invalid/unavailable input or local decoder", file=sys.stderr)
        return 2
    counts = {k: sum(row["status"] == k for row in rows) for k in ("integrity_failed", "manual_review", "no_technical_flag")}
    print(json.dumps({"rows": len(rows), **counts, "semantic_alignment_verified": 0, "eligibility_assessed": 0}, sort_keys=True))
    return 3 if counts["integrity_failed"] else 0


if __name__ == "__main__":
    raise SystemExit(main())
