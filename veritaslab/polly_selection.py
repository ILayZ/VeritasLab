"""Offline synthetic-only skeleton for the preliminary A-13 POLLY selection audit.

This module implements task D-12 strictly on synthetic data. It does NOT treat
the preliminary protocol in PR #107 (docs/research/polly-selection.md at
faebe82f) as finally frozen, and it MUST NOT be used to run D-13 on real or
private POLLY records until A-13 and C-06 are formally frozen, access rights
are verified, and the closed derived table is separately authorized.

Key safety guarantees:
- Pure Python standard library for CI compatibility; optional NumPy PCG64
  binding is never silently replaced by stdlib ``random.Random``.
- Raw ``F``/``T`` selection labels are never substituted with ground-truth
  factuality; ``claim_factuality_status`` remains ``"U"`` (fail closed).
- Primary contrast feature allowlist permits only ``clip_start_seconds``;
  service, identifier, URL, hash, order, language, country, and label fields
  are rejected from features.
- Descriptive point estimate is retained while bootstrap intervals and the
  exact sign test fail closed (``BLOCKED``) whenever independence cannot be
  established (duplicate literal URLs, shared canonical/aliased recording IDs,
  unresolved URL aliases, normalized speaker collisions, or duplicate hashes).
- No media files are opened or downloaded, no external network calls are made,
  and no raw names, URLs, or row-level records appear in aggregate outputs.
"""

from __future__ import annotations

import argparse
from collections import Counter, defaultdict
from dataclasses import dataclass
import hashlib
import importlib.util
import json
import math
import random
import re
from typing import Any, Callable, Iterable, Mapping, Sequence
import unicodedata
from urllib.parse import parse_qs, urlsplit

SCHEMA_VERSION = 2
PROTOCOL_REFERENCE = "PR #107 (faebe82f1418e9208e76665b9052b3daf8148a8d)"
PROTOCOL_STATUS = "PRELIMINARY_SYNTHETIC_ONLY_NOT_FROZEN"
OFFICIAL_POLLY_DATASET_CSV_SHA256 = (
    "5cb2ea3fc9d47ed4e2d4c1b232ffafd0f75a155866636a78a58d024c1b5cd12c"
)

RAW_FIELDS = (
    "subject_name",
    "video_url",
    "clip_start",
    "clip_end",
    "label",
    "verification_url",
    "country",
    "language",
)
RAW_FIELD_SET = frozenset(RAW_FIELDS)
# Ordering/metadata digest omits label and verification_url so pair sorting
# remains invariant to F<->T side swaps and avoids encoding the leakage proxy.
LABEL_BLIND_DIGEST_FIELDS = (
    "subject_name",
    "video_url",
    "clip_start",
    "clip_end",
    "country",
    "language",
)
CLIP_HASH_FIELD = "clip_sha256"
FACTUALITY_STATUS_FIELD = "claim_factuality_status"
FORBIDDEN_GROUND_TRUTH_FIELDS = frozenset(
    {
        "ground_truth",
        "factuality_label",
        "is_true",
        "is_false",
        "verified_label",
        "truth_label",
    }
)
ALLOWED_LABELS = frozenset({"F", "T"})

PRIMARY_FEATURE_FIELDS = frozenset({"clip_start_seconds"})
FORBIDDEN_FEATURE_FIELDS = frozenset(
    {
        "subject_name",
        "speaker",
        "normalized_speaker",
        "video_url",
        "canonical_source_id",
        "source_id",
        "clip_start",
        "clip_end",
        "clip_end_seconds",
        "duration_seconds",
        "label",
        "raw_label",
        "selection_label",
        "verification_url",
        "has_verification_url",
        "country",
        "language",
        "filename",
        "clip_path",
        "clip_sha256",
        "row_digest",
        "row_id",
        "row_index",
        "row_order",
        "claim_factuality_status",
        "transcript",
        "text",
        *FORBIDDEN_GROUND_TRUTH_FIELDS,
    }
)

DEFAULT_BOOTSTRAP_SEED = 20261228
DEFAULT_BOOTSTRAP_RESAMPLES = 10_000
METADATA_DIGEST_DOMAIN = b"veritaslab:polly-selection:metadata-row-v1\n"
PAIR_TIEBREAK_DOMAIN = b"veritaslab:polly-selection:pair-tiebreak-v1\n"
PAIR_ORDER_SEQUENCE_DOMAIN = b"veritaslab:polly-selection:ordered-pair-sequence-v1\n"

UNRESOLVED_PROTOCOL_RULES: tuple[dict[str, str], ...] = (
    {
        "id": "source_alias_policy",
        "status": "OPEN",
        "detail": (
            "Literal trimmed URL equality is used for preliminary within-pair matching "
            "only. Canonical platform IDs, cross-domain/shortener aliases, and grouping "
            "rules for shared recordings across pairs are not formally frozen; unknown "
            "hosts, aliases, and unresolved URLs fail closed and block inference."
        ),
    },
    {
        "id": "clip_hash_vs_row_digest",
        "status": "OPEN",
        "detail": (
            "PR #107 requires clip SHA-256 while restricting input to dataset.csv. "
            "Whether ordering/uniqueness uses a trusted media manifest digest or a "
            "canonical label-blind metadata-only row digest is not frozen. This script "
            "never reads media bytes and never claims media-byte verification."
        ),
    },
    {
        "id": "timestamp_grammar",
        "status": "OPEN",
        "detail": (
            "Exact rules for M:SS vs H:MM:SS (e.g. whether M >= 60 is allowed without H, "
            "edge whitespace, Unicode digits, missing start, and end <= start) are not "
            "frozen. Strict ASCII grammar fails closed and records rejection reasons."
        ),
    },
    {
        "id": "denominators",
        "status": "OPEN",
        "detail": (
            "Primary start-only denominator, valid-end sensitivity denominator, and "
            "non-overlapping half-open [start, end) sensitivity denominator must remain "
            "explicitly separated. Formal reporting thresholds remain unfrozen."
        ),
    },
    {
        "id": "sensitivity_inference_scope",
        "status": "OPEN",
        "detail": (
            "Sensitivity subsets currently have descriptive point contrasts only. "
            "A-13 must freeze whether bootstrap and sign tests also apply to them; "
            "all-ties sign-test and small-sample semantics must be approved."
        ),
    },
    {
        "id": "conservative_independence_scope",
        "status": "OPEN",
        "detail": (
            "Source identity checks cover valid primary pairs; duplicate digest and "
            "normalized subject collision checks conservatively cover all validated rows. "
            "A-13 must freeze whether/how excluded rows can relax these guards."
        ),
    },
    {
        "id": "bootstrap_rng_binding",
        "status": "OPEN",
        "detail": (
            "PR #107 specifies NumPy default_rng(20261228) (PCG64), which is an optional "
            "dependency outside stdlib CI. Stdlib fallback is explicitly labeled "
            "synthetic-only and never claims parity with NumPy PCG64."
        ),
    },
)

D13_BLOCKERS: tuple[str, ...] = (
    "A-13 protocol (PR #107) is preliminary and not formally frozen (resolve clip SHA-256 vs metadata digest, source alias policy, timestamp grammar, and denominators).",
    "C-06 independent pre-result audit by Claude (issue #104) is not complete.",
    "Access rights check and separate authorization for the closed derived table Astra/polly-selection.csv are required.",
    "Manifest/table SHA-256 reconciliation must be verified offline without opening or downloading video/audio.",
    "Optional NumPy (2.3.5) PCG64 parity check is required if D-13 binds bootstrap draws to numpy.random.default_rng(20261228).",
    "Closed final report Dot/selection-report.md is saved to the existing Drive folder only after all blockers clear.",
)

_HEX64_RE = re.compile(r"^[0-9a-f]{64}$")
_STRICT_MSS_RE = re.compile(r"^([0-9]+):([0-5][0-9])$")
_STRICT_HMMSS_RE = re.compile(r"^([0-9]+):([0-5][0-9]):([0-5][0-9])$")
_SYNTHETIC_SUBJECT_RE = re.compile(r"^[Ss][Yy][Nn][Tt][Hh]_[A-Za-z0-9 _-]+$")
_SYNTHETIC_COUNTRY_RE = re.compile(r"^[Ss][Yy][Nn][Tt][Hh](?:_[A-Za-z0-9-]+)?$")
_SYNTHETIC_RESERVED_TLDS = (".invalid", ".test", ".example")
_SYNTHETIC_TRUSTED_CANONICAL_HOST = "synthetic.invalid"
_SYNTHETIC_ALIAS_MARKER_PREFIX = "synth_test_"
_KNOWN_SHORTENERS = frozenset(
    {
        "bit.ly",
        "tinyurl.com",
        "t.co",
        "goo.gl",
        "ow.ly",
        "is.gd",
        "buff.ly",
        "rb.gy",
        "shorturl.at",
    }
)
_TRACKING_OR_SEEK_PARAMS = frozenset(
    {"t", "start", "end", "si", "feature", "list", "index", "ab_channel"}
)
_YOUTUBE_ID_RE = re.compile(r"^[A-Za-z0-9_-]{6,64}$")
_YOUTUBE_STANDARD_HOSTS = frozenset({"youtube.com", "m.youtube.com", "music.youtube.com"})
_YOUTUBE_PRIVACY_HOST = "youtube-nocookie.com"


@dataclass(frozen=True)
class TimestampParse:
    seconds: int | None
    valid: bool
    reason: str | None


@dataclass(frozen=True)
class SourceIdentity:
    literal_trimmed: str | None
    canonical_key: tuple[Any, ...] | None
    status: str  # "canonical", "canonical_synthetic", "unknown_source_unmapped", "unresolved_alias", "invalid"
    reason: str | None


@dataclass(frozen=True)
class PairRecord:
    ordering_key: tuple[str, str, str]
    canonical_source_key: tuple[Any, ...] | None
    literal_source: str
    source_status: str
    start_f: TimestampParse
    end_f: TimestampParse
    start_t: TimestampParse
    end_t: TimestampParse
    f_has_verification_url: bool
    t_has_verification_url: bool


def _clean_zero(value: float) -> float:
    return 0.0 if value == 0.0 else value


def _normalize_speaker_key(value: str) -> str:
    folded = "".join(
        ch
        for ch in unicodedata.normalize("NFKD", value.casefold())
        if not unicodedata.combining(ch)
    )
    return re.sub(r"[^a-z0-9]", "", folded)


def assert_feature_allowlist(feature_names: Iterable[str]) -> tuple[str, ...]:
    """Fail closed unless every requested feature is in the primary allowlist."""
    normalized = tuple(str(name).strip().casefold() for name in feature_names)
    if not normalized:
        raise ValueError("Feature list must be non-empty")
    forbidden = sorted(set(normalized) & FORBIDDEN_FEATURE_FIELDS)
    if forbidden:
        raise ValueError(f"Forbidden service/leakage fields in features: {forbidden}")
    disallowed = sorted(set(normalized) - PRIMARY_FEATURE_FIELDS)
    if disallowed:
        raise ValueError(
            f"Only primary feature {sorted(PRIMARY_FEATURE_FIELDS)} allowed; got {disallowed}"
        )
    return normalized


def build_primary_feature_vector(
    row: Mapping[str, Any],
    *,
    requested_features: Sequence[str] = ("clip_start_seconds",),
) -> dict[str, int]:
    """Return the sole permitted primary feature vector for a validated row."""
    assert_feature_allowlist(requested_features)
    parsed = parse_timestamp_seconds(row.get("clip_start"))
    if not parsed.valid or parsed.seconds is None:
        raise ValueError(f"Invalid clip_start for feature extraction: {parsed.reason}")
    return {"clip_start_seconds": parsed.seconds}


def parse_timestamp_seconds(
    value: Any,
    *,
    allow_minutes_ge_60: bool = False,
    allow_edge_whitespace: bool = False,
) -> TimestampParse:
    """Parse M:SS or H:MM:SS strictly (ASCII digits, fail-closed on ambiguity)."""
    if value is None:
        return TimestampParse(None, False, "missing")
    if not isinstance(value, str):
        return TimestampParse(None, False, "non_string")
    if value == "" or value.strip() == "":
        return TimestampParse(None, False, "empty")
    if value != value.strip():
        if not allow_edge_whitespace:
            return TimestampParse(None, False, "whitespace_padded")
        raw = value.strip()
    else:
        raw = value
    if any(ord(ch) > 127 for ch in raw):
        return TimestampParse(None, False, "non_ascii_characters")
    if raw.startswith("-"):
        return TimestampParse(None, False, "negative")
    parts = raw.split(":")
    if len(parts) not in (2, 3):
        return TimestampParse(None, False, "bad_format")
    if any(not p or not p.isdigit() for p in parts):
        return TimestampParse(None, False, "bad_format")
    if len(parts) == 2:
        m_match = _STRICT_MSS_RE.fullmatch(raw)
        if not m_match:
            sec = int(parts[1])
            if len(parts[1]) == 2 and sec >= 60:
                return TimestampParse(None, False, "out_of_range_seconds")
            return TimestampParse(None, False, "bad_format")
        minutes, seconds = int(m_match.group(1)), int(m_match.group(2))
        if minutes >= 60 and not allow_minutes_ge_60:
            return TimestampParse(None, False, "ambiguous_minutes_ge_60")
        return TimestampParse(minutes * 60 + seconds, True, None)
    h_match = _STRICT_HMMSS_RE.fullmatch(raw)
    if not h_match:
        if len(parts[1]) == 2 and int(parts[1]) >= 60:
            return TimestampParse(None, False, "out_of_range_minutes")
        if len(parts[2]) == 2 and int(parts[2]) >= 60:
            return TimestampParse(None, False, "out_of_range_seconds")
        return TimestampParse(None, False, "bad_format")
    hours, minutes, seconds = (
        int(h_match.group(1)),
        int(h_match.group(2)),
        int(h_match.group(3)),
    )
    return TimestampParse(hours * 3600 + minutes * 60 + seconds, True, None)


def classify_source_identity(url: Any) -> SourceIdentity:
    """Classify literal trimmed URL and label-blind canonical recording identity."""
    if url is None or not isinstance(url, str):
        return SourceIdentity(None, None, "invalid", "missing_url")
    trimmed = url.strip()
    if not trimmed:
        return SourceIdentity(None, None, "invalid", "empty_url")
    try:
        parsed = urlsplit(trimmed)
    except ValueError:
        return SourceIdentity(trimmed, None, "invalid", "malformed_url")
    scheme = parsed.scheme.casefold()
    host = (parsed.hostname or "").casefold().removeprefix("www.")
    if scheme not in ("http", "https") or not host:
        return SourceIdentity(trimmed, None, "invalid", "unsupported_scheme_or_host")
    if parsed.username or parsed.password:
        return SourceIdentity(trimmed, None, "invalid", "credentials_in_url")
    if host in _KNOWN_SHORTENERS:
        return SourceIdentity(
            trimmed, None, "unresolved_alias", "url_shortener_unresolved"
        )
    if host == _YOUTUBE_PRIVACY_HOST:
        # Privacy-enhanced YouTube embeds name the same recording as watch URLs.
        path = parsed.path.rstrip("/")
        if path.startswith("/embed/"):
            vid = path[len("/embed/") :]
            if _YOUTUBE_ID_RE.fullmatch(vid):
                return SourceIdentity(trimmed, ("youtube", vid), "canonical", None)
        return SourceIdentity(trimmed, None, "unresolved_alias", "ambiguous_youtube_privacy_embed")
    if host in _YOUTUBE_STANDARD_HOSTS:
        path = parsed.path.rstrip("/")
        if path == "/watch":
            qs = parse_qs(parsed.query, keep_blank_values=True)
            v_vals = [v.strip() for v in qs.get("v", []) if v.strip()]
            if len(set(v_vals)) != 1 or not _YOUTUBE_ID_RE.fullmatch(v_vals[0]):
                return SourceIdentity(
                    trimmed, None, "unresolved_alias", "ambiguous_youtube_watch_id"
                )
            return SourceIdentity(trimmed, ("youtube", v_vals[0]), "canonical", None)
        for prefix in ("/shorts/", "/live/", "/embed/"):
            if path.startswith(prefix):
                vid = path[len(prefix) :].strip("/")
                if "/" in vid or not _YOUTUBE_ID_RE.fullmatch(vid):
                    return SourceIdentity(
                        trimmed, None, "unresolved_alias", "ambiguous_youtube_path_id"
                    )
                return SourceIdentity(trimmed, ("youtube", vid), "canonical", None)
        return SourceIdentity(
            trimmed, None, "unresolved_alias", "unrecognized_youtube_path"
        )
    if host == "youtu.be":
        vid = parsed.path.strip("/")
        if "/" in vid or not _YOUTUBE_ID_RE.fullmatch(vid):
            return SourceIdentity(
                trimmed, None, "unresolved_alias", "ambiguous_youtu_be_id"
            )
        return SourceIdentity(trimmed, ("youtube", vid), "canonical", None)

    if host == _SYNTHETIC_TRUSTED_CANONICAL_HOST:
        qs = parse_qs(parsed.query, keep_blank_values=True)
        cleaned_query = tuple(
            sorted(
                (k.casefold(), tuple(v))
                for k, v in qs.items()
                if not k.casefold().startswith("utm_")
                and k.casefold() not in _TRACKING_OR_SEEK_PARAMS
            )
        )
        key = (host, parsed.path.rstrip("/"), cleaned_query)
        return SourceIdentity(trimmed, key, "canonical_synthetic", None)

    qs = parse_qs(parsed.query, keep_blank_values=True)
    cleaned_query = tuple(
        sorted(
            (k.casefold(), tuple(v))
            for k, v in qs.items()
            if not k.casefold().startswith("utm_")
            and k.casefold() not in _TRACKING_OR_SEEK_PARAMS
        )
    )
    key = (host, parsed.path.rstrip("/"), cleaned_query)
    return SourceIdentity(
        trimmed, key, "unknown_source_unmapped", "unknown_source_host_unmapped"
    )


def _is_reserved_synthetic_host(host: str) -> bool:
    return any(host.endswith(tld) for tld in _SYNTHETIC_RESERVED_TLDS)


def _is_synthetic_video_url(url: str | None) -> bool:
    if not url or not url.strip():
        return False
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return False
    host = (parsed.hostname or "").casefold().removeprefix("www.")
    if parsed.scheme.casefold() not in ("http", "https") or not host:
        return False
    if _is_reserved_synthetic_host(host):
        return True
    # Allow explicit synthetic alias/shortener test fixtures only with marker prefix.
    if host in _KNOWN_SHORTENERS:
        return parsed.path.strip("/").startswith(_SYNTHETIC_ALIAS_MARKER_PREFIX)
    if host == _YOUTUBE_PRIVACY_HOST:
        path = parsed.path.rstrip("/")
        return path.startswith("/embed/") and path[len("/embed/") :].startswith(
            _SYNTHETIC_ALIAS_MARKER_PREFIX
        )
    if host in _YOUTUBE_STANDARD_HOSTS:
        path = parsed.path.rstrip("/")
        if path == "/watch":
            qs = parse_qs(parsed.query, keep_blank_values=True)
            v_vals = [v.strip() for v in qs.get("v", []) if v.strip()]
            return len(set(v_vals)) == 1 and v_vals[0].startswith(
                _SYNTHETIC_ALIAS_MARKER_PREFIX
            )
        for prefix in ("/shorts/", "/live/", "/embed/"):
            if path.startswith(prefix):
                return path[len(prefix) :].strip("/").startswith(
                    _SYNTHETIC_ALIAS_MARKER_PREFIX
                )
        return False
    if host == "youtu.be":
        return parsed.path.strip("/").startswith(_SYNTHETIC_ALIAS_MARKER_PREFIX)
    return False


def _is_synthetic_verification_url(url: str | None) -> bool:
    if url is None or not url.strip():
        return True
    try:
        parsed = urlsplit(url.strip())
    except ValueError:
        return False
    host = (parsed.hostname or "").casefold().removeprefix("www.")
    return (
        parsed.scheme.casefold() in ("http", "https")
        and bool(host)
        and _is_reserved_synthetic_host(host)
    )


def _assert_synthetic_namespace(rows: Sequence[Mapping[str, Any]]) -> None:
    """Enforce strict synthetic-only namespace at the public D-12 boundary."""
    for idx, row in enumerate(rows):
        subj = row.get("subject_name")
        if not isinstance(subj, str) or not _SYNTHETIC_SUBJECT_RE.fullmatch(subj):
            raise ValueError(
                f"Row {idx} rejected by D-12 synthetic-only gate: "
                "subject_name must match SYNTH_* synthetic namespace"
            )
        country = row.get("country")
        if not isinstance(country, str) or not _SYNTHETIC_COUNTRY_RE.fullmatch(country):
            raise ValueError(
                f"Row {idx} rejected by D-12 synthetic-only gate: "
                "country must match SYNTH* synthetic namespace"
            )
        if not _is_synthetic_video_url(row.get("video_url")):
            raise ValueError(
                f"Row {idx} rejected by D-12 synthetic-only gate: "
                "video_url must use RFC-2606 (.invalid/.test/.example) or synth_test_* alias fixture"
            )
        if not _is_synthetic_verification_url(row.get("verification_url")):
            raise ValueError(
                f"Row {idx} rejected by D-12 synthetic-only gate: "
                "verification_url must be empty or use RFC-2606 (.invalid/.test/.example)"
            )


def row_metadata_digest(row: Mapping[str, Any]) -> str:
    """Domain-separated canonical label-blind SHA-256 of metadata (no label/order)."""
    payload = {field: row[field] for field in LABEL_BLIND_DIGEST_FIELDS}
    encoded = json.dumps(
        payload,
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(METADATA_DIGEST_DOMAIN + encoded).hexdigest()


def _pair_tiebreak_digest(literal_source: str, subject_norm: str) -> str:
    payload = json.dumps(
        {"source": literal_source, "subject_norm": subject_norm},
        ensure_ascii=False,
        separators=(",", ":"),
        sort_keys=True,
    ).encode("utf-8")
    return hashlib.sha256(PAIR_TIEBREAK_DOMAIN + payload).hexdigest()


def _pair_order_sequence_sha256(pairs: Sequence[PairRecord]) -> str:
    """Single domain-separated aggregate commitment over ordered pair keys."""
    encoded = json.dumps(
        [list(p.ordering_key) for p in pairs],
        ensure_ascii=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(PAIR_ORDER_SEQUENCE_DOMAIN + encoded).hexdigest()


def validate_rows(
    rows: Sequence[Mapping[str, Any]],
    *,
    hash_mode: str = "metadata_only_digest",
) -> list[dict[str, Any]]:
    """Validate input rows strictly and forbid substituting F/T with truth labels."""
    if hash_mode not in ("metadata_only_digest", "trusted_manifest_clip_sha256"):
        raise ValueError(f"Unsupported hash_mode: {hash_mode}")
    if not rows:
        raise ValueError("Input table must contain at least one row")
    allowed_keys = set(RAW_FIELDS) | {FACTUALITY_STATUS_FIELD}
    if hash_mode == "trusted_manifest_clip_sha256":
        allowed_keys.add(CLIP_HASH_FIELD)

    validated: list[dict[str, Any]] = []
    for idx, row in enumerate(rows):
        if not isinstance(row, Mapping):
            raise ValueError(f"Row {idx} must be a mapping")
        keys = set(row.keys())
        if None in keys:
            raise ValueError(f"Row {idx} contains unexpected extra CSV column(s)")
        gt_present = sorted(keys & FORBIDDEN_GROUND_TRUTH_FIELDS)
        if gt_present:
            raise ValueError(
                f"Row {idx} contains ground-truth field(s) {gt_present}; "
                "raw F/T selection labels must not be substituted with truth labels"
            )
        missing = sorted(RAW_FIELD_SET - keys)
        if missing:
            raise ValueError(f"Row {idx} missing required field(s): {missing}")
        if hash_mode == "trusted_manifest_clip_sha256" and CLIP_HASH_FIELD not in keys:
            raise ValueError(
                f"Row {idx} missing {CLIP_HASH_FIELD} required for trusted_manifest_clip_sha256 mode"
            )
        extra = sorted(keys - allowed_keys)
        if extra:
            raise ValueError(f"Row {idx} contains unexpected field(s): {extra}")

        clean: dict[str, Any] = {}
        for field in RAW_FIELDS:
            val = row[field]
            if val is not None and not isinstance(val, str):
                raise ValueError(f"Row {idx} field {field!r} must be str or None")
            clean[field] = val

        if clean["label"] not in ALLOWED_LABELS:
            raise ValueError(
                f"Row {idx} has invalid raw label {clean['label']!r}; expected 'F' or 'T'"
            )

        status_val = row.get(FACTUALITY_STATUS_FIELD, "U")
        if status_val != "U":
            raise ValueError(
                f"Row {idx} has {FACTUALITY_STATUS_FIELD}={status_val!r}; "
                "all items must remain 'U' prior to two independent factual reviews"
            )
        clean[FACTUALITY_STATUS_FIELD] = "U"

        if hash_mode == "trusted_manifest_clip_sha256":
            digest = row[CLIP_HASH_FIELD]
            if not isinstance(digest, str) or not _HEX64_RE.fullmatch(digest):
                raise ValueError(
                    f"Row {idx} has invalid {CLIP_HASH_FIELD}; expected 64 lowercase hex chars"
                )
            clean[CLIP_HASH_FIELD] = digest
        validated.append(clean)
    return validated


def exact_two_sided_sign_test(n_pos: int, n_neg: int) -> dict[str, Any]:
    """Exact two-sided binomial sign test excluding ties (pure stdlib, exact int math)."""
    if n_pos < 0 or n_neg < 0:
        raise ValueError("Counts must be non-negative")
    n_nonzero = n_pos + n_neg
    if n_nonzero == 0:
        return {
            "status": "UNDEFINED_ALL_TIES",
            "n_nonzero": 0,
            "n_positive": 0,
            "n_negative": 0,
            "p_value": None,
        }
    k = min(n_pos, n_neg)
    tail = sum(math.comb(n_nonzero, i) for i in range(k + 1))
    # Exact division using integer denominator for moderate n, ldexp for huge n.
    if n_nonzero <= 1000:
        p_val = min(1.0, (2 * tail) / (1 << n_nonzero))
    else:
        p_val = min(1.0, math.ldexp(2.0 * float(tail), -n_nonzero))
    return {
        "status": "OK",
        "n_nonzero": n_nonzero,
        "n_positive": n_pos,
        "n_negative": n_neg,
        "p_value": _clean_zero(p_val),
    }


def _linear_percentile(sorted_values: Sequence[float], q: float) -> float:
    """Linear interpolation percentile matching NumPy method='linear'."""
    if not sorted_values:
        raise ValueError("Cannot compute percentile of empty sequence")
    if len(sorted_values) == 1:
        return sorted_values[0]
    pos = (q / 100.0) * (len(sorted_values) - 1)
    lo = math.floor(pos)
    hi = math.ceil(pos)
    if lo == hi:
        return sorted_values[lo]
    weight = pos - lo
    return sorted_values[lo] * (1.0 - weight) + sorted_values[hi] * weight


def _paired_bootstrap_ci(
    scores: Sequence[float],
    *,
    resamples: int,
    seed: int,
    engine: str,
) -> dict[str, Any]:
    """Paired bootstrap percentile CI (2.5, 97.5) with explicit RNG engine tracking."""
    n = len(scores)
    if n < 2:
        return {
            "status": "BLOCKED",
            "blockers": ["fewer_than_two_primary_valid_pairs"],
            "interval": None,
            "engine": engine,
            "matches_pr107_numpy_pcg64": False,
        }
    if not (20 <= resamples <= 100_000):
        raise ValueError("resamples must be between 20 and 100000")

    centered = [s - 0.5 for s in scores]
    if engine == "numpy":
        if importlib.util.find_spec("numpy") is None:
            return {
                "status": "UNAVAILABLE_OPTIONAL_DEPENDENCY",
                "blockers": ["numpy_not_installed_for_default_rng_pcg64"],
                "interval": None,
                "engine": "numpy_pcg64",
                "matches_pr107_numpy_pcg64": False,
            }
        import numpy as np  # type: ignore[import-not-found]

        rng = np.random.default_rng(seed)
        arr = np.asarray(centered, dtype=np.float64)
        idx = rng.integers(0, n, size=(resamples, n))
        means = arr[idx].mean(axis=1)
        lo, hi = np.percentile(means, [2.5, 97.5], method="linear")
        return {
            "status": "OK",
            "blockers": [],
            "engine": "numpy_pcg64",
            "matches_pr107_numpy_pcg64": True,
            "seed": seed,
            "resamples": resamples,
            "interval": [_clean_zero(float(lo)), _clean_zero(float(hi))],
        }
    if engine == "stdlib":
        rng = random.Random(seed)
        means = sorted(
            sum(centered[rng.randrange(n)] for _ in range(n)) / n
            for _ in range(resamples)
        )
        lo = _linear_percentile(means, 2.5)
        hi = _linear_percentile(means, 97.5)
        return {
            "status": "OK",
            "blockers": [],
            "engine": "stdlib_mersenne_twister_synthetic_only",
            "matches_pr107_numpy_pcg64": False,
            "seed": seed,
            "resamples": resamples,
            "interval": [_clean_zero(lo), _clean_zero(hi)],
        }
    raise ValueError(f"Unsupported bootstrap_engine: {engine!r}")


def _contrast_score(a: int, b: int) -> float:
    if a > b:
        return 1.0
    if a == b:
        return 0.5
    return 0.0


def _half_open_overlap(s1: int, e1: int, s2: int, e2: int) -> bool:
    return not (e1 <= s2 or e2 <= s1)


def _summarize_contrast(
    pairs: Sequence[PairRecord],
    *,
    positive_side: str,
) -> dict[str, Any]:
    scores: list[float] = []
    pos_count = 0
    neg_count = 0
    tie_count = 0
    for pair in pairs:
        assert pair.start_f.seconds is not None and pair.start_t.seconds is not None
        a, b = (
            (pair.start_f.seconds, pair.start_t.seconds)
            if positive_side == "F"
            else (pair.start_t.seconds, pair.start_f.seconds)
        )
        sc = _contrast_score(a, b)
        scores.append(sc)
        if sc == 1.0:
            pos_count += 1
        elif sc == 0.0:
            neg_count += 1
        else:
            tie_count += 1
    n = len(scores)
    estimate = _clean_zero(sum(scores) / n - 0.5) if n else None
    return {
        "n": n,
        "numerator_score_sum": _clean_zero(sum(scores)),
        "positive_later_count": pos_count,
        "negative_later_count": neg_count,
        "tie_count": tie_count,
        "estimate_minus_half": estimate,
        "_scores": scores,
    }


def _verification_table(rows: Sequence[Mapping[str, Any]]) -> dict[str, dict[str, int]]:
    out = {"F": {"present": 0, "absent": 0}, "T": {"present": 0, "absent": 0}}
    for row in rows:
        has_link = bool((row.get("verification_url") or "").strip())
        out[row["label"]]["present" if has_link else "absent"] += 1
    return out


def analyze_polly_selection(
    rows: Sequence[Mapping[str, Any]],
    *,
    synthetic_only: bool = True,
    hash_mode: str = "metadata_only_digest",
    digest_fn: Callable[[Mapping[str, Any]], str] | None = None,
    bootstrap_engine: str = "stdlib",
    bootstrap_resamples: int = DEFAULT_BOOTSTRAP_RESAMPLES,
    bootstrap_seed: int = DEFAULT_BOOTSTRAP_SEED,
    positive_side: str = "F",
    allow_minutes_ge_60: bool = False,
    allow_edge_whitespace_timestamps: bool = False,
) -> dict[str, Any]:
    """Run offline preliminary A-13 selection contrast on synthetic records.

    Aggregate output intentionally omits speaker names, URLs, verification links,
    and per-row details.
    """
    if synthetic_only is not True:
        raise ValueError(
            "D-12 is strictly synthetic-only; synthetic_only=False is disallowed "
            "until D-13 has an independently reviewed entrypoint after A-13/C-06 freeze"
        )
    if positive_side not in ALLOWED_LABELS:
        raise ValueError("positive_side must be 'F' or 'T'")
    # Explicitly assert the sole permitted contrast feature before computation.
    assert_feature_allowlist(PRIMARY_FEATURE_FIELDS)

    validated = validate_rows(rows, hash_mode=hash_mode)
    _assert_synthetic_namespace(validated)

    # Compute row digests (label-blind, order-independent).
    if hash_mode == "trusted_manifest_clip_sha256":
        digests = [r[CLIP_HASH_FIELD] for r in validated]
        hash_source = "caller_supplied_manifest_digest"
    else:
        fn = digest_fn if digest_fn is not None else row_metadata_digest
        digests = [fn(r) for r in validated]
        hash_source = "metadata_only_row_digest"

    digest_counts = Counter(digests)
    duplicate_digest_count = sum(c - 1 for c in digest_counts.values() if c > 1)

    # Group by exact subject_name (preliminary PR #107 rule) and track alias collisions.
    by_subject: dict[str, list[tuple[dict[str, Any], str]]] = defaultdict(list)
    norm_to_raw_subjects: dict[str, set[str]] = defaultdict(set)
    for row, dig in zip(validated, digests):
        subj = row["subject_name"]
        if subj is None or not subj.strip():
            by_subject["__MISSING_SUBJECT__"].append((row, dig))
            continue
        by_subject[subj].append((row, dig))
        norm_to_raw_subjects[_normalize_speaker_key(subj)].add(subj)

    speaker_alias_collision_groups = sum(
        1 for names in norm_to_raw_subjects.values() if len(names) > 1
    )

    # Pairing exclusions are disjoint row counts, not a mixture of rows and subject groups.
    exclusions: Counter[str] = Counter()
    eligible_pairs: list[PairRecord] = []
    for subj, items in sorted(by_subject.items()):
        if subj == "__MISSING_SUBJECT__":
            exclusions["missing_subject_name"] += len(items)
            continue
        if len(items) != 2:
            exclusions["not_two_rows"] += len(items)
            continue
        labels = {item[0]["label"] for item in items}
        if labels != ALLOWED_LABELS:
            exclusions["duplicate_label"] += len(items)
            continue
        f_row, f_dig = next(item for item in items if item[0]["label"] == "F")
        t_row, t_dig = next(item for item in items if item[0]["label"] == "T")

        src_f = classify_source_identity(f_row["video_url"])
        src_t = classify_source_identity(t_row["video_url"])
        if src_f.status == "invalid" or src_t.status == "invalid":
            exclusions["invalid_url"] += len(items)
            continue
        if src_f.literal_trimmed != src_t.literal_trimmed:
            exclusions["mismatched_literal_url"] += len(items)
            continue
        assert src_f.literal_trimmed is not None

        lo_dig, hi_dig = (f_dig, t_dig) if f_dig <= t_dig else (t_dig, f_dig)
        tiebreak = _pair_tiebreak_digest(
            src_f.literal_trimmed, _normalize_speaker_key(subj)
        )
        eligible_pairs.append(
            PairRecord(
                ordering_key=(lo_dig, hi_dig, tiebreak),
                canonical_source_key=src_f.canonical_key,
                literal_source=src_f.literal_trimmed,
                source_status=src_f.status,
                start_f=parse_timestamp_seconds(
                    f_row["clip_start"],
                    allow_minutes_ge_60=allow_minutes_ge_60,
                    allow_edge_whitespace=allow_edge_whitespace_timestamps,
                ),
                end_f=parse_timestamp_seconds(
                    f_row["clip_end"],
                    allow_minutes_ge_60=allow_minutes_ge_60,
                    allow_edge_whitespace=allow_edge_whitespace_timestamps,
                ),
                start_t=parse_timestamp_seconds(
                    t_row["clip_start"],
                    allow_minutes_ge_60=allow_minutes_ge_60,
                    allow_edge_whitespace=allow_edge_whitespace_timestamps,
                ),
                end_t=parse_timestamp_seconds(
                    t_row["clip_end"],
                    allow_minutes_ge_60=allow_minutes_ge_60,
                    allow_edge_whitespace=allow_edge_whitespace_timestamps,
                ),
                f_has_verification_url=bool((f_row["verification_url"] or "").strip()),
                t_has_verification_url=bool((t_row["verification_url"] or "").strip()),
            )
        )

    pairing_excluded_rows = sum(exclusions.values())
    assert len(validated) == 2 * len(eligible_pairs) + pairing_excluded_rows

    # Deterministic, label-blind, row-order-invariant ordering.
    eligible_pairs.sort(key=lambda p: p.ordering_key)

    # Split primary start-valid vs excluded invalid-start.
    primary_pairs: list[PairRecord] = []
    start_exclusion_reasons: Counter[str] = Counter()
    for pair in eligible_pairs:
        if pair.start_f.valid and pair.start_t.valid:
            primary_pairs.append(pair)
        else:
            if not pair.start_f.valid and pair.start_f.reason:
                start_exclusion_reasons[f"F:{pair.start_f.reason}"] += 1
            if not pair.start_t.valid and pair.start_t.reason:
                start_exclusion_reasons[f"T:{pair.start_t.reason}"] += 1

    # Source gates apply to primary pairs. Duplicate digests and normalized
    # subject collisions conservatively cover all validated rows. A-13 must
    # decide whether exclusions can relax those guards before D-13.
    literal_source_counts = Counter(p.literal_source for p in primary_pairs)
    duplicate_literal_sources = sum(
        1 for c in literal_source_counts.values() if c > 1
    )
    canonical_counts = Counter(
        p.canonical_source_key
        for p in primary_pairs
        if p.canonical_source_key is not None
    )
    shared_canonical_sources = sum(1 for c in canonical_counts.values() if c > 1)
    unresolved_alias_pairs = sum(
        1 for p in primary_pairs if p.source_status == "unresolved_alias"
    )
    unmapped_source_pairs = sum(
        1 for p in primary_pairs if p.source_status == "unknown_source_unmapped"
    )
    # Count literal-vs-canonical alias groups (different literal URLs sharing canonical key).
    canonical_to_literals: dict[tuple[Any, ...], set[str]] = defaultdict(set)
    for p in primary_pairs:
        if p.canonical_source_key is not None:
            canonical_to_literals[p.canonical_source_key].add(p.literal_source)
    cross_pair_aliased_sources = sum(
        1 for lits in canonical_to_literals.values() if len(lits) > 1
    )

    inference_blockers: list[str] = []
    if duplicate_digest_count > 0:
        inference_blockers.append("duplicate_row_or_clip_digest")
    if speaker_alias_collision_groups > 0:
        inference_blockers.append("normalized_speaker_alias_collision")
    if duplicate_literal_sources > 0:
        inference_blockers.append("duplicate_literal_source_across_pairs")
    if shared_canonical_sources > 0:
        inference_blockers.append("shared_canonical_source_across_pairs")
    if unresolved_alias_pairs > 0:
        inference_blockers.append("unresolved_source_alias")
    if unmapped_source_pairs > 0:
        inference_blockers.append("unmapped_source_identity_policy_unresolved")
    if len(primary_pairs) == 0:
        inference_blockers.append("no_primary_valid_pairs")

    primary_summary = _summarize_contrast(primary_pairs, positive_side=positive_side)
    primary_scores = primary_summary.pop("_scores")

    # Separate sensitivity denominators (valid-end and non-overlapping half-open [start, end)).
    valid_end_pairs: list[PairRecord] = []
    end_exclusion_reasons: Counter[str] = Counter()
    non_overlap_pairs: list[PairRecord] = []
    overlap_excluded_count = 0
    for pair in primary_pairs:
        assert pair.start_f.seconds is not None and pair.start_t.seconds is not None
        ok_f = pair.end_f.valid and pair.end_f.seconds is not None and pair.end_f.seconds > pair.start_f.seconds
        ok_t = pair.end_t.valid and pair.end_t.seconds is not None and pair.end_t.seconds > pair.start_t.seconds
        if not (ok_f and ok_t):
            if not pair.end_f.valid and pair.end_f.reason:
                end_exclusion_reasons[f"F:{pair.end_f.reason}"] += 1
            elif not ok_f:
                end_exclusion_reasons["F:end_le_start"] += 1
            if not pair.end_t.valid and pair.end_t.reason:
                end_exclusion_reasons[f"T:{pair.end_t.reason}"] += 1
            elif not ok_t:
                end_exclusion_reasons["T:end_le_start"] += 1
            continue
        valid_end_pairs.append(pair)
        assert pair.end_f.seconds is not None and pair.end_t.seconds is not None
        if _half_open_overlap(
            pair.start_f.seconds,
            pair.end_f.seconds,
            pair.start_t.seconds,
            pair.end_t.seconds,
        ):
            overlap_excluded_count += 1
        else:
            non_overlap_pairs.append(pair)

    valid_end_summary = _summarize_contrast(valid_end_pairs, positive_side=positive_side)
    valid_end_summary.pop("_scores")
    non_overlap_summary = _summarize_contrast(
        non_overlap_pairs, positive_side=positive_side
    )
    non_overlap_summary.pop("_scores")

    if inference_blockers:
        bootstrap = {
            "status": "BLOCKED",
            "blockers": inference_blockers,
            "engine": bootstrap_engine,
            "matches_pr107_numpy_pcg64": False,
            "interval": None,
        }
        sign_test = {
            "status": "BLOCKED",
            "blockers": inference_blockers,
            "n_nonzero": None,
            "n_positive": None,
            "n_negative": None,
            "p_value": None,
        }
    else:
        bootstrap = _paired_bootstrap_ci(
            primary_scores,
            resamples=bootstrap_resamples,
            seed=bootstrap_seed,
            engine=bootstrap_engine,
        )
        sign_test = exact_two_sided_sign_test(
            primary_summary["positive_later_count"],
            primary_summary["negative_later_count"],
        )

    paired_verification = {
        "F": {
            "present": sum(p.f_has_verification_url for p in primary_pairs),
            "absent": sum(not p.f_has_verification_url for p in primary_pairs),
        },
        "T": {
            "present": sum(p.t_has_verification_url for p in primary_pairs),
            "absent": sum(not p.t_has_verification_url for p in primary_pairs),
        },
    }

    sequence_commitment = _pair_order_sequence_sha256(primary_pairs)

    return {
        "schema_version": SCHEMA_VERSION,
        "protocol_reference": PROTOCOL_REFERENCE,
        "status": PROTOCOL_STATUS,
        "synthetic_only": synthetic_only,
        "not_a_lie_detector_metric": True,
        "raw_label_is_ground_truth": False,
        "claim_factuality_status_all": "U",
        "positive_side": positive_side,
        "primary_feature_allowlist": sorted(PRIMARY_FEATURE_FIELDS),
        "hash_policy": {
            "hash_mode": hash_mode,
            "hash_source": hash_source,
            "media_bytes_verified_by_this_script": False,
            "duplicate_digest_count": duplicate_digest_count,
        },
        "denominators": {
            "total_rows": len(validated),
            "unique_raw_subjects": len(
                {k for k in by_subject if k != "__MISSING_SUBJECT__"}
            ),
            "eligible_literal_pairs": len(eligible_pairs),
            "pairing_excluded_rows": pairing_excluded_rows,
            "primary_valid_pairs": len(primary_pairs),
            "primary_excluded_invalid_start_pairs": len(eligible_pairs)
            - len(primary_pairs),
            "sensitivity_valid_end_pairs": len(valid_end_pairs),
            "sensitivity_excluded_invalid_end_pairs": len(primary_pairs)
            - len(valid_end_pairs),
            "sensitivity_non_overlap_pairs": len(non_overlap_pairs),
            "sensitivity_excluded_overlap_pairs": overlap_excluded_count,
        },
        "exclusions": {
            "pairing": dict(sorted(exclusions.items())),  # disjoint row counts
            "invalid_start_reasons": dict(sorted(start_exclusion_reasons.items())),
            "invalid_end_reasons": dict(sorted(end_exclusion_reasons.items())),
        },
        "independence_checks": {
            "duplicate_literal_sources": duplicate_literal_sources,
            "shared_canonical_sources": shared_canonical_sources,
            "cross_pair_aliased_sources": cross_pair_aliased_sources,
            "unresolved_alias_pairs": unresolved_alias_pairs,
            "unmapped_source_pairs": unmapped_source_pairs,
            "speaker_alias_collision_groups": speaker_alias_collision_groups,
            "inference_blocked": bool(inference_blockers),
            "inference_blockers": inference_blockers,
        },
        "primary_contrast": primary_summary,
        "sensitivity_valid_end_contrast": valid_end_summary,
        "sensitivity_non_overlap_contrast": non_overlap_summary,
        "inference": {
            "bootstrap_ci_95": bootstrap,
            "exact_two_sided_sign_test": sign_test,
        },
        "leakage_positive_control": {
            "verification_url_presence_all_rows": _verification_table(validated),
            "verification_url_presence_primary_valid_pairs": paired_verification,
        },
        "pair_order_sequence_sha256": sequence_commitment,
        "unresolved_protocol_rules": list(UNRESOLVED_PROTOCOL_RULES),
        "d13_blockers": list(D13_BLOCKERS),
    }


def generate_synthetic_rows(scenario: str = "baseline") -> list[dict[str, str]]:
    """Generate strictly fictional RFC-2606 (.invalid) rows for offline tests/CLI."""
    if scenario == "baseline":
        return [
            # Pair 1: F later (120 > 60) -> 1.0, disjoint half-open
            {
                "subject_name": "SYNTH_S01",
                "video_url": "https://synthetic.invalid/watch?v=synth001",
                "clip_start": "2:00",
                "clip_end": "2:30",
                "label": "F",
                "verification_url": "https://factcheck.invalid/claim-1",
                "country": "SYNTH_A",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_S01",
                "video_url": " https://synthetic.invalid/watch?v=synth001 ",
                "clip_start": "1:00",
                "clip_end": "1:20",
                "label": "T",
                "verification_url": "",
                "country": "SYNTH_A",
                "language": "en",
            },
            # Pair 2: tie (3:00 == 3:00) -> 0.5, overlaps
            {
                "subject_name": "SYNTH_S02",
                "video_url": "https://synthetic.invalid/watch?v=synth002",
                "clip_start": "3:00",
                "clip_end": "3:40",
                "label": "F",
                "verification_url": "https://factcheck.invalid/claim-2",
                "country": "SYNTH_B",
                "language": "es",
            },
            {
                "subject_name": "SYNTH_S02",
                "video_url": "https://synthetic.invalid/watch?v=synth002",
                "clip_start": "3:00",
                "clip_end": "3:20",
                "label": "T",
                "verification_url": "",
                "country": "SYNTH_B",
                "language": "es",
            },
            # Pair 3: T later (1:00 < 5:00) -> 0.0, valid end, disjoint
            {
                "subject_name": "SYNTH_S03",
                "video_url": "https://synthetic.invalid/watch?v=synth003",
                "clip_start": "1:00",
                "clip_end": "1:15",
                "label": "F",
                "verification_url": "https://factcheck.invalid/claim-3",
                "country": "SYNTH_A",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_S03",
                "video_url": "https://synthetic.invalid/watch?v=synth003",
                "clip_start": "5:00",
                "clip_end": "5:25",
                "label": "T",
                "verification_url": "https://factcheck.invalid/claim-3-t",
                "country": "SYNTH_A",
                "language": "en",
            },
            # Pair 4: F later (10:00 > 4:00) -> 1.0, invalid end (end <= start)
            {
                "subject_name": "SYNTH_S04",
                "video_url": "https://synthetic.invalid/watch?v=synth004",
                "clip_start": "10:00",
                "clip_end": "9:50",
                "label": "F",
                "verification_url": "https://factcheck.invalid/claim-4",
                "country": "SYNTH_C",
                "language": "fr",
            },
            {
                "subject_name": "SYNTH_S04",
                "video_url": "https://synthetic.invalid/watch?v=synth004",
                "clip_start": "4:00",
                "clip_end": "4:30",
                "label": "T",
                "verification_url": "",
                "country": "SYNTH_C",
                "language": "fr",
            },
            # Unpaired speaker (excluded from pairing)
            {
                "subject_name": "SYNTH_S05_UNPAIRED",
                "video_url": "https://synthetic.invalid/watch?v=synth005",
                "clip_start": "0:30",
                "clip_end": "0:50",
                "label": "F",
                "verification_url": "",
                "country": "SYNTH_A",
                "language": "en",
            },
        ]
    if scenario == "ties_only":
        return [
            {
                "subject_name": f"SYNTH_T{i}",
                "video_url": f"https://synthetic.invalid/watch?v=tie00{i}",
                "clip_start": "1:30",
                "clip_end": "2:00" if label == "F" else "2:15",
                "label": label,
                "verification_url": "" if label == "T" else "https://factcheck.invalid/t",
                "country": "SYNTH",
                "language": "en",
            }
            for i in (1, 2, 3)
            for label in ("F", "T")
        ]
    if scenario == "aliased_source":
        return [
            {
                "subject_name": "SYNTH_A1",
                "video_url": "https://www.youtube.com/watch?v=synth_test_001",
                "clip_start": "2:00",
                "clip_end": "2:20",
                "label": "F",
                "verification_url": "https://factcheck.invalid/a1",
                "country": "SYNTH",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_A1",
                "video_url": "https://www.youtube.com/watch?v=synth_test_001",
                "clip_start": "1:00",
                "clip_end": "1:20",
                "label": "T",
                "verification_url": "",
                "country": "SYNTH",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_A2",
                "video_url": "https://youtu.be/synth_test_001",
                "clip_start": "4:00",
                "clip_end": "4:20",
                "label": "F",
                "verification_url": "https://factcheck.invalid/a2",
                "country": "SYNTH",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_A2",
                "video_url": "https://youtu.be/synth_test_001",
                "clip_start": "3:00",
                "clip_end": "3:20",
                "label": "T",
                "verification_url": "",
                "country": "SYNTH",
                "language": "en",
            },
        ]
    if scenario == "duplicate_source":
        shared = "https://synthetic.invalid/watch?v=shared001"
        return [
            {
                "subject_name": "SYNTH_D1",
                "video_url": shared,
                "clip_start": "2:00",
                "clip_end": "2:20",
                "label": "F",
                "verification_url": "https://factcheck.invalid/d1",
                "country": "SYNTH",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_D1",
                "video_url": shared,
                "clip_start": "1:00",
                "clip_end": "1:20",
                "label": "T",
                "verification_url": "",
                "country": "SYNTH",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_D2",
                "video_url": shared,
                "clip_start": "5:00",
                "clip_end": "5:20",
                "label": "F",
                "verification_url": "https://factcheck.invalid/d2",
                "country": "SYNTH",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_D2",
                "video_url": shared,
                "clip_start": "4:00",
                "clip_end": "4:20",
                "label": "T",
                "verification_url": "",
                "country": "SYNTH",
                "language": "en",
            },
        ]
    if scenario == "unknown_host_alias":
        return [
            {
                "subject_name": "SYNTH_U1",
                "video_url": "https://mirror-a.example.test/video?id=rec99",
                "clip_start": "2:00",
                "clip_end": "2:20",
                "label": "F",
                "verification_url": "https://factcheck.invalid/u1",
                "country": "SYNTH",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_U1",
                "video_url": "https://mirror-a.example.test/video?id=rec99",
                "clip_start": "1:00",
                "clip_end": "1:20",
                "label": "T",
                "verification_url": "",
                "country": "SYNTH",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_U2",
                "video_url": "https://mirror-b.example.test/watch/rec99",
                "clip_start": "4:00",
                "clip_end": "4:20",
                "label": "F",
                "verification_url": "https://factcheck.invalid/u2",
                "country": "SYNTH",
                "language": "en",
            },
            {
                "subject_name": "SYNTH_U2",
                "video_url": "https://mirror-b.example.test/watch/rec99",
                "clip_start": "3:00",
                "clip_end": "3:20",
                "label": "T",
                "verification_url": "",
                "country": "SYNTH",
                "language": "en",
            },
        ]
    raise ValueError(f"Unknown synthetic scenario: {scenario!r}")


def main(argv: Sequence[str] | None = None) -> int:
    parser = argparse.ArgumentParser(
        description="Offline synthetic-only skeleton for preliminary A-13 POLLY selection audit (D-12)."
    )
    parser.add_argument(
        "--synthetic",
        required=True,
        choices=(
            "baseline",
            "ties_only",
            "aliased_source",
            "duplicate_source",
            "unknown_host_alias",
        ),
        help="Run on built-in synthetic fixture (arbitrary CSV input is disabled in D-12).",
    )
    parser.add_argument(
        "--hash-mode",
        choices=("metadata_only_digest", "trusted_manifest_clip_sha256"),
        default="metadata_only_digest",
    )
    parser.add_argument(
        "--bootstrap-engine",
        choices=("stdlib", "numpy"),
        default="stdlib",
    )
    parser.add_argument("--resamples", type=int, default=DEFAULT_BOOTSTRAP_RESAMPLES)
    parser.add_argument("--seed", type=int, default=DEFAULT_BOOTSTRAP_SEED)
    args = parser.parse_args(argv)

    rows = generate_synthetic_rows(args.synthetic)
    report = analyze_polly_selection(
        rows,
        synthetic_only=True,
        hash_mode=args.hash_mode,
        bootstrap_engine=args.bootstrap_engine,
        bootstrap_resamples=args.resamples,
        bootstrap_seed=args.seed,
    )
    print(json.dumps(report, indent=2, sort_keys=True, allow_nan=False))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
