# D-06: offline media integrity QC

This is a technical, label-free screen, not an assessment of truth, intent,
identity, voice attribution, facial visibility, speech/claim boundaries, lip
sync, or eligibility. It advances #49. It requires Python 3.11+ and local
FFmpeg/FFprobe, no Python dependencies, network, model, or decoder API.

## Inputs and run

Use an already authorized local recording archive or directory, not a URL.
Prepare a private UTF-8 CSV with exactly these columns:

```csv
pair,clip_sha256,source,start,end,language
```

The SHA-256 must be lowercase hex, unique per row. The original source
interval is `M:SS[.fraction]` or `H:MM:SS[.fraction]` (seconds/minutes below
60 in the trailing fields). Record an absent/unresolved time as empty; it is
flagged rather than silently interpreted. The other three columns establish
the label-free input contract; the program does not interpret, dereference,
or emit pair, source, or language and rejects extra columns (including labels).

```sh
python -m veritaslab.media_qc --manifest /private/queue.csv \
  --archive /private/local-recordings.zip --archive-prefix Video/ \
  --expected-archive-sha256 <64-hex-digits> --output /private/qc.csv

# Alternatively, scan immediate regular video files in a private directory:
python -m veritaslab.media_qc --manifest /private/queue.csv \
  --media-dir /private/recordings --output /private/qc.csv
```

The first command requires replacing the hash placeholder with the known
archive SHA-256. The archive prefix selects only video files; nested
transcripts, evidence, and article archives are neither opened nor read.
There is no archive path extraction: local neutral temporary filenames are
derived from the **actually hashed** bytes, not the original names. Scanning
is bounded at 10,000 media members, 1 GiB per member and 16 GiB total; ZIP
path traversal, duplicate member names, nonregular entries and symlinks are
rejected. Files outside the specified archive prefix or immediate directory
are not read. Protocol and input format lists constrain FFmpeg to local
supported video containers. Audit the trusted local FFmpeg installation;
the tool is not a sandbox for arbitrary malicious media.

Outputs are exclusively created (no overwrite; owner-only on Unix). Every
manifest hash gets a row if the audit can complete, even when it is missing or
duplicated on disk. The archive digest is checked after indexing; a changed
archive aborts rather than producing a misleading audit. Only the matching
video bytes are retained temporarily for probing. FFmpeg subprocesses have
bounded wall time (180 seconds each by default, configurable 1..600) and
raw output size caps. Temporary raw audio/video and decoded copies are
deleted, not returned or published.

Exit status: **0** means the audit completed without integrity failures,
**3** means it completed and wrote the CSV with at least one integrity
failure, **2** means it could not complete (e.g. ambiguous manifest, invalid
archive, missing tools). Review row flags even after exit 0. No result admits
a clip or a pair. Keep the CSV and media private; only aggregate counts and
synthetic tests belong in the repository.

## Checks and semantics

- Verify the archive pin if supplied and SHA-256 on exact copied clip bytes.
  Detect duplicate manifests, duplicate byte-identical media copies and
  absent expected hashes. Record manifest, archive, actual clip, code SHA-256,
  QC schema, Python, FFmpeg and FFprobe versions per result row.
- Probe container and exact stream indices. Distinguish moving video from
  `attached_pic` artwork; a thumbnail is neither moving video nor a second
  speaker. If multiple moving or audio streams exist, decode the first
  moving-video and first audio stream and flag for review. Only these primary
  streams are described as decoded.
- Full primary-stream decode under FFmpeg error/timeout checks; count
  decoded video frames at 64x36 RGB (no frame sampling). If the declared
  metadata count differs, independently recount decoded frames with
  `ffprobe -count_frames`; disagreement between actual decoded counts is an
  integrity failure, unavailability is a review flag, while agreement with
  each other records the metadata discrepancy without falsely failing an
  edit-list/pre-roll/packet-count container. Check decoded timeline for a material
  shortage greater than 250 ms when both durations are available, and check
  actual decoded PCM length against declared audio duration where available.
  Unknown metadata is not inferred. Decoded timeline is relative to the
  container and does not establish original source or speaker boundaries.
- Compare container duration and the supplied original source interval.
  Unparseable/reversed/empty intervals are flagged. Difference **greater
  than** 1 s is flagged; equality is allowed.
- Compare start and end stream timing fields where both are available;
  absolute gap **greater than** 250 ms flags review, not lip-sync failure.
  Equality is allowed; missing fields are explicitly unknown.
- Count coarse visual frame jumps with mean absolute RGB difference ≥0.23
  of full scale (same D-02 heuristic). This can be caused by camera motion,
  editing, graphics, lighting, or other changes; it is not a verified cut.
  No face detection or identification is attempted.
- Measure mono PCM 8 kHz RMS, fraction of 100-ms windows quieter than
  −45 dBFS, and fraction of near-full-scale samples (|sample|≥32760). Overall
  RMS below −45 dBFS, quiet fraction above 0.5, or near-full-scale fraction
  above 0.001 flags manual review; these are technical proxies, not speech
  recognition or quality ratings.

`integrity_failed` identifies byte/hash/probe/decode failures;
`manual_review` identifies other flags; `no_technical_flag` only says that
this predeclared technical screen raised no flag. Each output row explicitly
has `semantic_alignment_verified=False` and `eligibility_assessed=False`.

This is a bounded first automation of the D-02 technical screen. It does
not automate prior human face/speaker review, separate extracted MP3 versus
embedded-audio cross-correlation, transcript content/translation/timecode
review, diarization, factual evidence, or original question/answer/claim
verification. Those require separately bound media/transcript inputs and
independent review. Exact bytes can pass and still depict the wrong person,
an incomplete claim, dubbing, or unusable context.

## Reproduce the synthetic checks

```sh
python -m unittest discover -s tests -p test_media_qc.py -v
```

The tests fabricate tiny geometric video and test tones in temporary
directories, including deliberately truncated MP4, attached artwork,
cover-only media, mismatched audio duration, malformed source intervals and
duplicate byte copies. They assert the CLI uses an exclusive private output
without source URL, pair token or filename. No real clips, labels, identities,
private links, or raw decoded samples are part of the test fixtures.
