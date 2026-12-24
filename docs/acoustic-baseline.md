# AUDIO-01 / BASE-01: measured acoustic observations and speaker references

This offline pipeline measures **observable** properties of reviewed turns,
not stress, intent, emotion, honesty, deception or identity. Do not use a
prosodic outlier as evidence of lying. It does not infer a speaker from audio;
speaker/turn boundaries and source-clock alignment must be independently reviewed
first. The output is a research record, not a population test or clinical tool.

## 1. Prepare authorized source files and review turn boundaries

Keep all original media, temporary WAVs, transcript text and identifying
information out of public Git. Use only material authorized for local processing.
For each source, record SHA-256, exact version and source timeline. Use stable
pseudonymous speaker IDs, separate event/turn-group IDs, and review whether
another speaker's voice overlaps. Do not count automatic caption boundaries as
verified audio timing by default. Overlapping audio or uncertain speaker
identity must be marked unverified, not guessed.

The input JSONL file consists of one row per reviewed interval, for example:

```json
{"id":"D001","speaker":"speaker-A","group_id":"turn-event-001","split":"development","role":"target","media_sha256":"1111111111111111111111111111111111111111111111111111111111111111","start_ms":15000,"end_ms":20500,"recorded_at_utc":null,"speaker_verified":true,"timing_verified":true,"overlap":false,"timed_word_count":null}
```

Use the actual hash of the local source file (the hash above is only a dummy).
Intervals are **half-open [start_ms,end_ms)** on the source's media clock.
A reference turn has `role:"prior"` and `split:"reference"`; a target has
`role:"target"` and one of development, validation or test. `group_id` identifies
an event or related-turn group, and must not cross reference/target roles.
Assign related versions of the same recording consistently; a digest alone
cannot identify remuxed duplicates. Stable IDs and group assignments should
be frozen before target analysis.

`recorded_at_utc` is the reviewed UTC date-time corresponding to **media time
zero**, in exact ISO format (e.g. `2020-01-01T10:00:00Z`) or null if unknown.
For different source files no chronology is inferred when either timestamp is
unknown. Within the same source, relative media offsets establish ordering.
An exact UTC origin and clock correspondence are input assertions, not
identity or timestamp attestations performed by this tool.

Only if the count is obtained from a reviewed time-aligned transcript for
**exactly this interval**, set `timed_word_count`, e.g.:

```json
{"count":17,"start_ms":15000,"end_ms":20500,"method":"reviewed_word_timestamps","transcript_sha256":"2222222222222222222222222222222222222222222222222222222222222222"}
```

The other accepted method is `reviewed_caption_interval`. Use null if no
appropriate timed count exists. The count method, clock and source digest
are recorded, but the transcript isn't sent or loaded by the extractor.
Words per minute uses the **whole turn duration**, including its pauses; it is
not an articulation-rate estimate. If the time or speaker flags are false,
even this feature is blocked. Do not interpolate a count from a longer answer.

## 2. Run offline extraction

Standard-library PCM extraction accepts mono PCM16 WAV at 8 or 16 kHz.
Input media SHA must match *every* annotation. For a local video or other
local audio format, installed ffmpeg can decode the first audio stream to
temporary mono PCM16 at 16 kHz. No external URL, network input, model, GPU or
API call is used. The decoder restricts input protocols to local files and explicitly selects
a supported audio/video demuxer (MKV/WebM, MP4/MOV/M4A, WAV/FLAC/OGG/MP3);
playlists and arbitrary concatenation input formats are not accepted.

```sh
# For an authorized PCM WAV whose clock starts at the source time zero:
python -m veritaslab.audio extract --media /local/clip.wav \
  --turns /local/turns.jsonl --output /local/features.jsonl

# For another authorized local file, after reviewing the audio clock offset:
python -m veritaslab.audio extract --media /local/clip.mkv --decode \
  --audio-offset-ms 0 --turns /local/video-turns.jsonl --output /local/video-features.jsonl
```

In decoder mode, `--audio-offset-ms` is required; **do not assume 0** unless
audio time zero is actually verified to equal media time zero. If the decoded
audio starts 250 ms into the source timeline, use 250. If a complex edit has
discontinuous offsets or variable timing, annotate a correctly aligned source
or explicitly split/decline that recording. The extractor reads the input
only, records both source and decoded PCM SHA-256 and refuses overwrite. It
does not independently validate the audio-versus-video timestamp mapping,
speaker assignment, transcript or group annotation. For a WAV the default
offset is zero; override if a reviewed clip uses another source offset.

Measured features:

- `duration_ms` and sample boundary quantization (at most one sample, 0.125 ms
  at 8 kHz or 0.0625 ms at 16 kHz, **not** annotation/stream alignment error).
- RMS dBFS, clipped sample fraction (absolute sample ≥ 32767/32768), fraction
  of 20 ms frames below −40 dBFS; quiet boundary durations separately; internal
  quiet runs ≥200 ms bounded by active frames are counted, summed and maximized.
  This is an energy-based pause proxy; microphone level/noise and non-speech
  sounds can affect it. No automatic voice activity or diarization claim.
- F0 median and P90−P10 spread from periodic 40 ms frames, 20 ms hop; normalized
  autocorrelation, 80–400 Hz, minimum peak score 0.75. Earliest comparably
  strong peak reduces period doubling. 16 kHz is pair-averaged to 8 kHz for
  pitch calculation only. Minimum 5 periodic frames and 20% valid frame
  fraction; otherwise F0 features are missing. Harmonic ambiguity, background
  music/noise, register and microphone processing are not solved.
- `speaking_rate_wpm` only from the exact reviewed timed count described above.
  The output carries provenance, not transcript text.

The strict output contains `id, speaker, group_id, split, role, media_sha256,
start_ms, end_ms` plus source/timing metadata, numeric nullable `features`,
`status` and explicit `quality_flags`. `valid` means every declared feature
is available; `partial` means pitch or timed word count missing, so do not
silently impute nulls. `blocked` means speaker/timing not verified, overlapping
speech, out-of-bounds or <1 s window, >1% clipping or >80% quiet; all feature
values remain null. These coarse checks do **not** certify good SNR or speaker
purity. A fusion evaluator requiring complete modalities may admit only
fully valid rows. Duration of a turn is bounded to 10 minutes; split longer
turns only according to independently reviewed non-overlapping intervals.

## 3. Speaker-specific reference distribution

Combine independently measured reference/target JSONL rows locally (e.g. concatenate
feature files), then:

```sh
python -m veritaslab.audio baseline --input /local/combined-features.jsonl \
  --output /local/speaker-references.jsonl
```

The acoustic schema is validated again. Duplicate IDs, any overlapping prior
window on a common source or exact decoded PCM (whether with another prior or
a target), overlapping target windows across benchmark partitions (including
remuxed aliases on a matching PCM clock), overlapping reference/target group IDs, groups crossing splits,
and inconsistent UTC origins or PCM provenance within one source fail closed. For each target, only rows of the **same reviewed speaker** and role
`prior` in the distinct reference split are eligible, and each must end no
later than the target starts. Same-source timing is compared by media offsets;
cross-source timing is compared by exact reviewed UTC origins, or rejected
from that reference if unknown. A single extraction rejects cross-partition overlaps before publication; when
combining extractions, the baseline checks again across all sources.
All targets, future records and other speakers
are excluded from normalization. The exact PCM check also catches identical decoded audio rewrapped in another
container, but group assignment across re-encoded/re-edited copies remains
the caller's responsibility. The target's own feature values are
never used to estimate the reference; tests perturb target values and require
the reference to remain unchanged.

For each feature separately, require at least **5 usable windows, 20 seconds
of reviewed-turn coverage and 3 distinct prior groups**. These are engineering
minimums (not statistical sufficiency, independent evidence or 20 seconds
of guaranteed voiced speech); duration counts reviewed non-overlapping
turn windows. Blocked rows never contribute; partial rows contribute only
features actually measured. Estimate the median of group-specific medians
and scaled median absolute deviation (MAD × 1.4826) of those group medians
so one abundant group does not dominate. Report support counts, reference
IDs, median, dispersion and normalized difference. Zero MAD yields null
standardization, not epsilon amplification. Insufficient coverage yields
null reference/score. The baseline uses top-level `blocked` only for an invalid
target, `no_reference` when the target has usable measurements but no applicable
nonconstant reference (including insufficient coverage), `partial` for some
normalized features, and `valid` for all. Each per-feature reference entry
retains its own support and status. The normalized values are descriptive distances,
not p-values or measured deception indicators. Microphone/recording conditions
and speaking context can change the reference; comparable speech and adequate
coverage must be established separately. For other behavioral modalities use
explicit verified feature adapters; this entry point validates acoustic rows
only.

## 4. Verification

```sh
python -m unittest discover -s tests -p test_audio.py -v
python -m veritaslab.audio_archive --output /tmp/holmes-derived-audio-replay.json
cmp /tmp/holmes-derived-audio-replay.json experiments/holmes/audio-archive-replay.json
```

The synthetic, numerical calibration tests verify 200 Hz periodic signal
pitch tolerance, an internal 400 ms quiet run and separate 200 ms leading
and trailing silence at 8/16 kHz, known turn boundaries and timed word
rate, source/offset checks, unverified/overlap/poor recording flags and
reference isolation/coverage and the committed replay bytes. CI requires ffmpeg
and runs an actual local FLAC-to-PCM CLI check, verifying explicit clock offset,
source/decoded SHA-256 and rejection of unsupported playlist extensions. The
ffmpeg test is skipped on local machines without the optional decoder. These
are **not human speech validation**.

The archived pitch/RMS frame records for the two historical interviews are
already present in Git. The derived-frame replay validates their target-window
grid and aggregates against the original archived summaries, not the original
source video or raw PCM:

| historical source | local archive interval | frames | F0 median Hz | quiet % |
|---|---:|---:|---:|---:|
| WSJ | 197.6955–203.2285 s | 553 | 158.05900 | 34.53888 |
| CNBC assembled | 467.698875–472.598875 s | 490 | 161.76469 | 19.18367 |

All six historical aggregate measures (F0, cross-correlation F0, P90−P10,
RMS dBFS, voiced and quiet percentages) reproduced within 0.0001 absolute
units for each clip from the archived rounded numeric CSV. The archived
frame-grid boundary residual was <10 ms; that is **not** raw source alignment
precision. The CNBC assembled audio clock is approximate relative to the
broadcast and original caption timing, and older control windows may contain
brief host interjections. Do not apply a validated speaker reference to these
specific clips from the archived numerical records alone.

See [archive replay](../experiments/holmes/audio-archive-replay.json) for exact
record hashes, source hashes as historically recorded, counts and limitations;
historical source pointers and offsets remain in
[Holmes archive](../experiments/holmes/README.md).
No currently accessible authorized raw media was located. Original source
media hashes, turn identities, stream/timestamp alignment, timed word counts
for these exact audio windows, and real prior-speaker reference coverage
remain unverified. Therefore #10 and #12 should remain open pending actual
clip/access verification and a reviewed prior-speech reference. No new paid
calls or original audio/video retrieval occurred.

