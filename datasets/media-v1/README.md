# MEDIA-01 — original-recording provenance and alignment inventory (v1)

**Readiness: BLOCKED for actual audio/video analysis; ready for source-file intake and caption candidate matching.** A verified public source pointer is not a verified recording, and a caption time is not a verified utterance boundary. No truth label or intention follows from any media feature.

## Verified audit, 2026-12-24

- Historical sources: the publisher pages for [WSJ live interview](https://www.youtube.com/watch?v=MBs-oj7U-bo) and [CNBC Mad Money interview](https://www.youtube.com/watch?v=rGfaJZAdfNE) match the archive's publisher/title subjects. The prior [WSJ](https://archive.org/details/youtube-MBs-oj7U-bo) and [CNBC](https://archive.org/details/CNBC_20151015_220000_Mad_Money) archive pointers are retained separately; their media bytes were not fetched or verified.
- User-associated Library deliveries `Holmes-Voice-Face-CPU.zip` and `Holmes-Baseline.zip` were materialized and each entry compared byte-for-byte to the Git archive: 15/15 and 3/3 match. Archive SHA-256s are in `manifest.json`. These ZIPs contain CSVs and documentation, not recordings or full caption tracks. This was an author-local audit of the delivered ZIPs: they are not stored in Git, and the offline inventory validator cannot independently reproduce their byte-match counts.
- Historical media checksum manifest contains 13 expected files (two working recordings, one edited montage, and ten CNBC minute clips). Relevant Library filename search, Drive search and the old workspace's available project files yielded no actual authorized recording copies. Actual checks against the materialized Library directory returned 0/13 media files present; no download or bypass attempted. Original recording identity and speech boundaries remain unverified.
- Cross-checked six archived target rows: sliding/nonoverlapping acoustic+face CSVs and caption baseline for each interview. See the table below. This verifies consistency of historical derived artifacts, not media synchronization or a new signal measurement.
- Frozen v3.1 development partition has 120 cases. 25 contain 25 candidate links in the existing source-audit projection. The new `development-candidates.jsonl` is an exact filtered inventory of those IDs and candidate links; it does not mark any URL as licensed, accessible, correct, or aligned. No validation/test cases were inspected for media selection. No source download or LLM calls.
- Coverage: 3 source-origin records confirmed via publisher/government event metadata (two historical interviews and one development government candidate); freshly verified original media 0; exact reviewed speech intervals 0.

## Historical offsets (not new alignments)

| Source | Hash-pinned working file | Historical target start, duration | Earlier publisher-caption target |
| --- | --- | --- | --- |
| WSJ | `wsj.mkv` | 197.6955 s, 5.533 s | [197.48, 203.959) s |
| CNBC | `c.mkv` | 467.698875 s, 4.9 s | [439.84, 447.919) s |

The earlier README's CNBC working clock is an assembled recording from minute 26 of the original broadcast; the nominal broadcast time is about 2027.699 s (add 1560 s). Historical stitch error is up to 0.23 s and a target-video adjustment of −0.16 s was reported. Publisher-edited YouTube caption time is a different coordinate system; do not subtract a presumed constant offset or infer frame-accurate alignment from these numbers. The original WSJ file and CNBC working file are expected to hash as follows:

```text
312fd6cf0b4b4ac93e2d5f05f81221702a2cd4339c43aa3197513ce8c22707c2  wsj.mkv
ef6a9810a738f11273f4973efa5fa77b969ed466e3f30f5f1559c830c2e21573  c.mkv
```

All clip and montage expected digests are retained in [the historical media manifest](../../experiments/holmes/media.sha256). Re-encoding, another cut or a different download of the same program may change the hash: treat it as a new recording, not an exact replay of previous measurements.

## First development acquisition target

Case `V3-bc28e58f4b3cbd99`: March 25, 2014 testimony by Rep. Morgan Griffith about EPA staffing. The [House committee event 101872](https://docs.house.gov/Committee/Calendar/ByEvent.aspx?EventID=101872) and the [Congressional Record](https://www.govinfo.gov/content/pkg/CREC-2014-03-25/pdf/CREC-2014-03-25.pdf#page=89) confirm the event/witness. The representative's [official excerpt](https://www.youtube.com/watch?v=YrYZddvUXUw) and the [official committee full hearing](https://www.youtube.com/watch?v=Ob-BeSgtEFI) match the event metadata. The [PolitiFact source list](https://api.politifact.com/factchecks/2014/apr/14/morgan-griffith/rep-morgan-griffith-says-epa-job-growth-outstips-u/) gives a **rough seek point of 2:35 for the representative's excerpt only**. It is not the start or end of the utterance; it does not apply to the full hearing.

US federal official works may be public domain under [17 USC §105](https://uscode.house.gov/us/usc/t17/s105/), but a specific copy, third-party material, other jurisdictions and the publisher's acquisition terms still need verification. A video URL is not permission to download. No direct permitted local file or timed caption track available in our authorized libraries; playback/caption retrieval via web evidence was not available. No music, protected audiovisual work or media bytes fetched. The exact segment remains null in the manifest.

## Intake runbook (offline, no download)

1. Provide the original authorized files (or licensed/public-domain copies with the source/rights evidence) in a private local directory. Do not put originals, reversible identifiers or access tokens in this public Git repository. The two Holmes working filenames above are sufficient for per-file hash checks; the complete 13-file set is needed to reproduce the original assembly.
2. Run `python -m veritaslab.media_alignment validate` to verify every pinned input digest, exact development-candidate set, historical target row consistency and equality with the committed inventory report.
3. Run `python -m veritaslab.media_alignment verify-historical /path/to/authorized-media`. Every row reports `missing`, `hash_mismatch` or `hash_match`; command exit 2 indicates an incomplete set. A per-file match proves byte identity to the historical manifest only. It does not certify playback, target-speaker visibility or utterance boundaries. If the file differs, freeze its own hash and start a separately versioned alignment.
4. For a new recording, capture an authorized timed-cue file in the recording's own clock, with a reviewer-assigned stable track identifying only the target speaker's visible/audible track (no automatic identity inference). Use UTF-8 JSON, exact keys:

```json
{
  "schema_version": 1,
  "media_sha256": "<64 lowercase hex characters>",
  "cues": [
    {"start_ms": 100, "end_ms": 700, "track": "subject-1", "text": "synthetic example"}
  ]
}
```

Example input is synthetic and describes no real recording. Cue times are integer milliseconds, half-open, non-overlapping and within media duration. Match only a unique contiguous normalized token sequence on the same track; gaps >1 s or another track break matching. Source transcription/caption accuracy and cue timing still need independent human verification.

5. Freeze hashes before inspection and run:

```sh
sha256sum /path/to/authorized-recording.mp4 /path/to/timed-cues.json
python -m veritaslab.media_alignment align-caption \
  --media /path/to/authorized-recording.mp4 --media-sha256 <media-digest> \
  --cues /path/to/timed-cues.json --cues-sha256 <cues-digest> \
  --phrase /path/to/authorized-target-phrase.txt \
  --rights user-authorized --target-track subject-1 > candidate.json
```

Use the correct explicit rights basis (`user-authorized`, `public-domain`, `licensed`). That flag records operator authorization, not independently adjudicated rights. For non-WAV audio/video, install `ffprobe` separately. No network/protocol downloading is performed. Output includes media/cue/phrase digests, status, candidate cue boundaries and always `speech_interval_verified:false`. Ambiguous or missing matches return null boundaries and exit 2. A unique candidate has cue-boundary resolution, not word-accurate start/end. No transcript/phrase text appears in output.

6. A separate human listener/viewer must confirm the actual onset/offset against exactly those media bytes and target track, and document uncertainty/coverage. Only a reviewed record with pinned source SHA-256 and exact `start_ms`/`end_ms`, reviewed track, and evidence of the review may be used for actual acoustic/face analysis; candidate output alone cannot authorize it. Preserve all v3.1 claim data untouched; update this versioned media manifest or add a new one instead. Do not score deception or intent from speech/facial characteristics.

## Reproduce

```sh
python -m veritaslab.media_alignment validate
python -m unittest discover -s tests -p test_media_alignment.py -v
```

Tests use synthetic silence WAV and synthetic caption text only; all six tests run offline. No source-media playback, real audio/video extraction, or ground-truth alignment was made in this implementation.
