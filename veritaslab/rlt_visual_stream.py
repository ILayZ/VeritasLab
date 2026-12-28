"""Label-blind bounded-memory adapter for the A-11 visual diagnostic.

This module has no label reader, fitting or real-video CLI. Only an authorized
manifest and independently reviewed selected observations may turn decoded
pixels into primary rows. Decoder/duration policy must be frozen before D-11.
"""
from __future__ import annotations

from collections import Counter
from dataclasses import dataclass, replace
from fractions import Fraction
import hashlib
import json
import os
from pathlib import Path
import queue
import re
import selectors
import shutil
import subprocess
import threading
import time

from . import rlt_visual as visual


@dataclass(frozen=True)
class Decoded:
    at_ms: Fraction | int | None
    width: int
    height: int
    gray: bytes

    def digest(self):
        if (type(self.width) is not int or type(self.height) is not int
                or min(self.width, self.height) <= 0
                or type(self.gray) is not bytes
                or len(self.gray) != self.width * self.height
                or (self.at_ms is not None and type(self.at_ms) not in (int, Fraction))):
            raise ValueError("invalid decoded frame")
        h = hashlib.sha256(f"{self.width}x{self.height}:".encode())
        h.update(self.gray)
        return h.hexdigest()

    def pixels(self):
        return tuple(tuple(self.gray[i:i+self.width])
                     for i in range(0, len(self.gray), self.width))


def file_digest(path):
    with open(path, "rb") as f:
        return hashlib.file_digest(f, "sha256").hexdigest()


def _decoder_path(executable):
    located = shutil.which(executable)
    if located is None:
        raise ValueError("decoder executable not found")
    return str(Path(located).resolve(strict=True))


def decoder_receipt(*, ffmpeg="ffmpeg", ffprobe="ffprobe"):
    """Identify both tools for a separately frozen decoder policy."""
    result = {}
    for name, tool in (("ffmpeg", ffmpeg), ("ffprobe", ffprobe)):
        path = _decoder_path(tool)
        version = subprocess.run([path, "-version"], check=True,
                                 capture_output=True, timeout=30)
        result[name] = {"sha256": file_digest(path),
                        "version": version.stdout.decode("utf-8").strip()}
    return result


def _positive_fraction(value):
    try:
        fraction = Fraction(value)
    except (TypeError, ValueError, ZeroDivisionError):
        return None
    return fraction if fraction > 0 else None


def _stream_end_ms(meta):
    """Use selected stream timestamps, never container length or nb_frames."""
    tb = _positive_fraction(meta.get("time_base"))
    try:
        duration = _positive_fraction(meta.get("duration_ts"))
        if tb is not None and duration is not None:
            start = Fraction(meta["start_pts"])
            return (start + duration)*tb*1000
    except (KeyError, TypeError, ValueError, ZeroDivisionError):
        pass
    return None


def _check_tail(last_pts, last_duration, endpoints, meta):
    if last_pts is None:
        raise ValueError("decoder has no final timestamp")
    # Showinfo's display duration may be absent/zero (e.g. FFV1 in MKV).
    # In that case the positive nominal frame period is used only as a
    # provisional local coverage tolerance, never to reconstruct PTS.
    if last_duration is None or last_duration <= 0:
        rate = _positive_fraction(meta.get("r_frame_rate"))
        if rate is None:
            raise ValueError("decoder final frame duration unavailable")
        last_duration = 1000/rate
    end = last_pts + last_duration
    for expected in endpoints:
        if abs(end-expected) > last_duration:
            raise ValueError("decoded tail does not reach declared stream endpoint")


def decode_gray(path, *, expected_sha, ffmpeg="ffmpeg", ffprobe="ffprobe",
                expected_end_ms=None, expected_decoder=None):
    """Yield original-resolution gray bytes with exact rational display PTS.

    FFmpeg showinfo is before output timestamp rescaling, with copyts and
    passthrough (no frame duplication/drop). No inferred FPS or OpenCV msec.
    This proposed decoder is tested on generated footage only until frozen.
    Abort the whole preparation on decoder/truncation/ambiguous-stream errors.
    An exact independently supplied absolute endpoint is required if the
    selected stream has no duration_ts/start_pts. When supplied in addition
    to stream metadata, both must agree with the decoded tail within one
    final-frame period. The receipt and endpoint provenance must be frozen
    externally for any real-data caller.
    """
    path = Path(path).resolve(strict=True)
    if not path.is_file() or file_digest(path) != expected_sha:
        raise ValueError("video digest mismatch")
    ffmpeg, ffprobe = _decoder_path(ffmpeg), _decoder_path(ffprobe)
    if expected_decoder is not None and decoder_receipt(
            ffmpeg=ffmpeg, ffprobe=ffprobe) != expected_decoder:
        raise ValueError("decoder receipt mismatch")
    probe = subprocess.run([ffprobe, "-v", "error", "-protocol_whitelist", "file,pipe", "-select_streams", "v",
                            "-show_streams", "-of", "json", str(path)],
                           check=True, capture_output=True, timeout=30)
    if probe.stderr.strip():
        raise ValueError("ffprobe reported an error")
    streams = [s for s in json.loads(probe.stdout)["streams"]
               if not s.get("disposition", {}).get("attached_pic", 0)]
    if len(streams) != 1:
        raise ValueError("require exactly one primary video stream")
    meta = streams[0]
    width, height = meta["width"], meta["height"]
    if min(width, height) <= 0:
        raise ValueError("invalid video dimensions")
    endpoints = []
    end = _stream_end_ms(meta)
    if end is not None:
        endpoints.append(end)
    if expected_end_ms is not None:
        if type(expected_end_ms) not in (int, Fraction):
            raise ValueError("expected stream endpoint must be exact rational milliseconds")
        endpoints.append(expected_end_ms)
    if not endpoints:
        raise ValueError("declared stream endpoint unavailable")
    cmd = [ffmpeg, "-nostdin", "-hide_banner", "-loglevel", "level+info", "-xerror",
           "-copyts", "-noautorotate", "-protocol_whitelist", "file,pipe", "-i", str(path), "-map", f"0:{meta['index']}",
           "-an", "-sn", "-dn", "-vf", "format=gray,showinfo",
           "-fps_mode", "passthrough", "-c:v", "rawvideo", "-threads", "1",
           "-pix_fmt", "gray", "-f", "rawvideo", "pipe:1"]
    proc = subprocess.Popen(cmd, stdout=subprocess.PIPE, stderr=subprocess.PIPE, bufsize=0)
    records = queue.Queue(maxsize=2)
    stop = threading.Event()
    marker = re.compile(r"\bn:\s*(\d+)\s+pts:\s*(-?\d+|NOPTS)\b.*?\bs:(\d+)x(\d+)\b")
    time_base = re.compile(r"config in time_base:\s*(\d+/\d+)")
    duration_marker = re.compile(r"\bduration:\s*(\d+|NOPTS)\b")
    # Keep -loglevel level+info above: the severity prefix is required by
    # this guard, including the exit-zero FFmpeg decoder-error case.
    error_marker = re.compile(r"\[(?:error|fatal|panic)\]", re.I)
    corrupt_warning = re.compile(r"\bcorrupt(?:ed|ion)?\b|decoder thread returned error", re.I)

    def send(value):
        while not stop.is_set():
            try:
                records.put(value, timeout=.1)
                return
            except queue.Full:
                continue

    def collect():
        tb = None
        try:
            for raw in proc.stderr:
                line = raw.decode("utf-8", errors="replace")
                # FFmpeg 6.x can log decoder errors yet return zero.
                if error_marker.search(line) or ("[warning]" in line and corrupt_warning.search(line)):
                    raise ValueError("ffmpeg reported a decode error")
                if "showinfo" not in line:
                    continue
                m = time_base.search(line)
                if m:
                    tb = Fraction(m[1])
                n = marker.search(line)
                if n:
                    if tb is None or tb <= 0:
                        raise ValueError("missing decoder time base")
                    pts = None if n[2] == "NOPTS" else int(n[2])*tb*1000
                    duration = duration_marker.search(line)
                    frame_duration = (int(duration[1])*tb*1000 if duration
                                      and duration[1] != "NOPTS" else None)
                    send((int(n[1]), pts, int(n[3]), int(n[4]), frame_duration))
                elif re.search(r"\bn:\s*\d+\s+pts:", line):
                    raise ValueError("unparsed decoder frame metadata")
        except Exception as exc:
            send(exc)
        finally:
            send(None)

    thread = threading.Thread(target=collect, daemon=True)
    thread.start()
    def read_exact(size):
        data = bytearray()
        deadline = time.monotonic() + 60
        with selectors.DefaultSelector() as selector:
            selector.register(proc.stdout, selectors.EVENT_READ)
            while len(data) < size:
                left = deadline - time.monotonic()
                if left <= 0 or not selector.select(left):
                    raise RuntimeError("decoder raw frame timed out")
                part = os.read(proc.stdout.fileno(), min(size-len(data), 1024*1024))
                if not part:
                    break
                data.extend(part)
        return bytes(data)

    try:
        index = 0
        last_pts = last_duration = None
        while True:
            try:
                record = records.get(timeout=60)
            except queue.Empty:
                raise RuntimeError("decoder metadata timed out") from None
            if record is None:
                break
            if isinstance(record, Exception):
                raise record
            n, pts, w, h, frame_duration = record
            if n != index or (w, h) != (width, height):
                raise ValueError("decoder order or dimensions changed")
            raw = read_exact(w*h)
            if len(raw) != w*h:
                raise ValueError("truncated raw frame")
            last_pts, last_duration = pts, frame_duration
            yield Decoded(pts, w, h, raw)
            index += 1
        if read_exact(1) or proc.wait(timeout=30) != 0:
            raise RuntimeError("unmatched output or ffmpeg failure")
        _check_tail(last_pts, last_duration, endpoints, meta)
        if file_digest(path) != expected_sha:
            raise ValueError("video changed during decode")
    finally:
        stop.set()
        if proc.poll() is None:
            proc.kill()
        proc.wait()
        proc.stdout.close()
        proc.stderr.close()
        thread.join(timeout=2)


def _observe(frame, origin):
    return (frame.at_ms-origin if frame.at_ms is not None and origin is not None else frame.at_ms,
            frame.faces, frame.captions, frame.captions_reviewed,
            frame.target_reviewed, frame.mask_reviewed)


def prepare_streams(clips, decode, review, **qc):
    """Prepare a corpus one clip at a time; no labels or raw frames survive.

    clips: metadata-only visual.Clip entries with empty frames.
    decode(clip): one-shot iterator of Decoded in display order.
    review(clip, slot, decoded): returns independently reviewed Frame for
        each selected slot (unreviewed inputs must use False review flags).
    All decoded frames contribute to full-sequence hashes, even nonsampled
    frames, QC exclusions, and duplicate bridges. The callback never receives
    unsampled pixels. Only selected slots of one clip are retained.
    """
    clips = tuple(clips)
    visual.validate_clips(clips)
    if any(c.frames for c in clips):
        raise ValueError("stream manifest must contain metadata only")
    # Validate QC even if every clip has invalid timestamps.
    if not clips:
        raise ValueError("empty manifest")
    visual.prepare((clips[0],), **qc)
    hashes, observations, results = [], [], []
    for c in clips:
        seen, obs, picked = [], [], []
        f = d = None
        origin = last = None
        missing = decreasing = False
        equal = 0
        max_slot = -1
        for d in decode(c):
            seen.append(d.digest())
            at = d.at_ms
            if at is None:
                missing = True
            if at is not None and last is not None:
                decreasing |= at < last
                equal += at == last
            if len(seen) == 1:
                origin = at
            if at is not None:
                last = at
            relative = at-origin if at is not None and origin is not None else at
            # Preserve the reviewed slot observations and every frame's
            # relative timestamp, independent of pixel sequence identity.
            slot = int(relative//200) if relative is not None and origin is not None else -1
            if not missing and not decreasing and 0 <= slot > max_slot and relative < c.duration_ms:
                f = review(c, slot, d)
                visual.validate_frame(f)
                if f.at_ms != at or visual.frame_hash(f) != seen[-1]:
                    raise ValueError("review changed decoded timestamp or pixels")
                picked.append(f)
                obs.append(_observe(f, origin))
                max_slot = slot
            else:
                obs.append((relative, (), (), False, False, False))
        hashes.append(tuple(seen))
        observations.append(tuple(obs))
        reason = ("missing_pts" if missing else "decreasing_pts" if decreasing else
                  "out_of_clip_pts" if origin is not None and last-origin >= c.duration_ms else None)
        if reason:
            results.append((None, reason, {}, (0, 0), None))
        else:
            p = visual.prepare((replace(c, frames=tuple(picked)),), **qc)
            # Original sample_slots length is determined by the last decoded
            # bin: picked contains its first frame unless the stream was bad.
            counts = dict(p.frame_reasons)
            counts["equal_pts_ignored"] = equal
            results.append((p.rows[0] if p.rows else None, p.exclusions.get(0),
                            counts, p.transitions[0], p.background_unavailable.get(0)))
        # Explicitly release the full-resolution selected slots before next clip.
        picked.clear()
        f = d = None
    groups = visual._memberships(clips, hashes)
    duplicates = visual._duplicates(clips, hashes, observations=observations)
    rows, exclusions, counts, transitions, bg_missing = [], {}, Counter(), {}, {}
    for i, (row, reason, frame_counts, coverage, bg_reason) in enumerate(results):
        if i in duplicates:
            exclusions[i] = duplicates[i]
            transitions[i] = (0, 0)
            continue
        if reason:
            exclusions[i] = reason
        if row is not None:
            rows.append(replace(row, index=i))
        counts.update(frame_counts)
        transitions[i] = coverage
        if bg_reason:
            bg_missing[i] = bg_reason
    return visual.Prepared(groups, tuple(rows), exclusions, dict(sorted(counts.items())),
                           tuple(c.digest for c in clips), transitions, bg_missing)
