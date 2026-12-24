# FACE-02 · short movement events v1

This implements a strict offline **detector-channel excursion** extractor and
paired event review, not a facial-expression, emotion, factuality, deception, or
person classifier. It extends the precomputed-track contract in #24 and consumes
validated #32 scene annotations. #29's evidence matrix motivates testing
`EK-MICRO` (duration and timing), and separate movement components for
`EK-SAD-BROW`, `EK-FEAR`, `EK-LIP-PRESS`, `EK-SURPRISE`, and
`EK-ANGER-FEAR` where a channel truly exists. Those IDs do not assert
that the movement implies an emotion or falsehood. `EK-NOSTRIL` is excluded
by #29. No unsupported AU is fabricated: the current AU schema lacks AU24,
and no lip-press proxy, compound emotion configuration, or transition
interpretation is inferred. Individual channels and incomplete combinations
remain distinguishable. Head/utterance alignment is #34.

## Versioned input / algorithm

`veritaslab.face_events` reads two JSONL files with exact fields:

- Window: id, media_sha256, schema (existing blendshape_v1 or openface_au_v1),
  tracking_run_sha256, start_us/end_us, target_track, source_kind
  (synthetic or authorized_local), native_width_px/native_height_px,
  inventory_reviewed, physical_timestamps_reviewed, alignment_reviewed.
- Frame: id, media_sha256, frame_index, physical_timestamp_us, track_id,
  face_count, target_tracked, tracking_confidence, native_face_width_px,
  cut, occluded, discontinuity, scores.
  Frame index belongs to the source decoded sequence, not detector rank.
  All-face/shot inventory must include candidate faces and occlusions
  independently of successful detections. Width is in actual effective
  pixels before any detector upscaling. Supply reviewed join/shot boundaries
  and packet/frame timestamp provenance; a generated frame index, rounded
  nominal FPS or inferred constant offset is not physical timing evidence.
  Unknown inventory or unsupported data requires abstention, not a zero.

All times are integer microseconds on the same reviewed physical media clock;
intervals are half-open. Require ordered, contiguous source frame indices,
strictly increasing physical timestamps, correct media digest and reviewed
alignment. Variable frame rate is allowed when all gaps (including window
edges) are at most 40 ms. Any cut, discontinuity, occlusion, multiple or absent
faces, target switch, mismatched digest, missing movement scores, confidence
below 0.8, or native face width below 80 px blocks the window. An invalid
schema/provenance record raises an error rather than appearing as a negative.
A single-target crop or detector success is not an all-face inventory.

Frozen pilot policy (not optimized on Holmes; NOT validated minimums):
normalized channel onset >= .60, offset <= .35, 80–500 ms observed excursion,
at least three active observed samples. The native OpenFace intensity scale
is 0–5, blendshape 0–1; normalize by the declared schema maximum only to
choose thresholds. These scales do not make underlying signals equivalent.
An onset requires a preceding observed inactive state; the first above-onset
sample and first subsequent inactive sample define observed duration. Peak
ties use the earliest observed sample. Amplitude is peak minus the last
preceding observed inactive value on the original channel scale. Output
includes source hashes/schema, confidence/native width minima, active
samples, local crossing brackets and channel. No interpolation, time
sorting, filling missing data or carrying an event over a discontinuity.
Unbounded edge excursions are explicitly censored, not negatives. The
algorithm is not an exhaustive detector of all brief facial motion (small
events, long events, and events between samples are outside its definition).

## Independent event review and matching

`scripted_spans(scenes,catalog_ids,channel,schema)` validates #32's actual
full annotation schema before adapting consensus-reviewed present AU
observations with exact channel mapping. It exports episode-clock spans only,
without narrative labels, peaks or completeness. These spans are **not**
automatically physical packet timestamps. Supply an explicit independently
reviewed clock mapping, peak times and exhaustive per-channel inventory
before scoring. No blendshape mapping from AUs is inferred.

For evaluation each review JSONL record has id, media_sha256,
tracking_run_sha256, schema, source_kind, channel, start_us/end_us,
review_complete, independent_review, reviewer_ids (at least two distinct
for eligibility, each 1–96 ASCII alphanumeric/underscore/hyphen characters,
starting alphanumeric, no whitespace; case-folded duplicates rejected for
identity review), evidence_ref, and ordered nonoverlapping spans
{onset_us, peak_us, offset_us}. Positive spans must belong to the defined
80–500 ms short-event duration class and be inside the exact window. The
review flags are declarations, not proof: use independently timed observable
labels, blind to model output, with original disagreement/consensus records
and actual permissions kept private. The reference label is movement only,
not internal state or story veracity. A complete independently reviewed
empty inventory is a true negative reference; omitted/incomplete review is
not. Frame quality and censored boundary events reduce coverage. Require
peak observation rather than fabricating one from endpoints.

Match one-to-one in chronological order, maximizing matches and then minimizing
total endpoint error; both onset and offset have to lie within 60 ms of the
reference. Do not select tolerance after results. Report absolute onset,
peak and offset timing errors on matches, TP/FP/FN among covered inventories,
coverage of all independent complete reviews, and recall including reference
events in blocked/censored inventories. Report synthetic and authorized-local
domains separately. Do not infer false-positive count from partial annotation,
or accuracy from detector score stability. For real data the CLI requires
`--authorized-local-copy` plus inputs/outputs outside this checkout.

## Reproduce the synthetic run (stdlib)

From repo root:

```sh
python -m unittest discover -s tests -p test_face_events.py -v
python -m veritaslab.face_event_fixture --output /tmp/face-events-fixture
cmp experiments/modalities/face-events-v1/synthetic-report.json /tmp/face-events-fixture/report.json
python -m veritaslab.face_events --windows /tmp/face-events-fixture/windows.jsonl \
  --frames /tmp/face-events-fixture/frames.jsonl --reviews /tmp/face-events-fixture/reviews.jsonl \
  --output /tmp/face-events-replay
cmp /tmp/face-events-fixture/events.jsonl /tmp/face-events-replay/events.jsonl
```

Twenty artificial windows include positive, negative, intentional false/missed
detections, 50/25/12.5 fps, variable frame rate, duplicate timestamp, clock
discontinuity, missing index, second face, target switch, crop-width metadata
80/79/30 px, cut, occlusion, missing face and boundary censor. The synthetic
review identifiers are invented; no independent human review has occurred.
The analytic fixture has 19 exhaustive reference inventories; 7/19 covered,
TP=4 FP=1 FN=1 among covered, covered precision and recall 80%, all-eligible
recall 4/17 (23.5%), blocked/censored positives 12; mean absolute onset,
peak and offset errors 13.75, 10.00, 10.75 ms. The synthetic fixture deliberately
includes failures to test denominator and abstention policy. The synthetic
report hashes all inputs/outputs and can be generated without retaining raw
fixture tracks in Git.

## Historical and fresh resolution/timing diagnostics

[Archived CNBC quality-only audit](synthetic-report.json) reproduces 37
historical numeric rows at the known target from the fixed 280-pixel monitor
crop: median face width 31.2704 px, range 30.596–32.525 px; spacing 133.467 ms.
The old time column and nominal sampling cannot establish physical PTS or
all-face coverage, so this is not event-ready.

[Fresh aggregate detector stress](holmes-resolution.json) uses only exact
user-provided private copies of both original recordings (matching the
historical SHA-256), without audio decode, on short sample windows on actual
video packet PTS (WSJ 198.4–199.6 s, CNBC 471.0–472.2 s). Single screenshot
checks at WSJ 199 s and CNBC 471.2 s show a close-up and a host plus small face
on a studio monitor, respectively. They are **not** exhaustive independent
frame reviews, verified question/answer alignment or ground-truth cue spans.
A new high-resolution copy has not been supplied: official
[CNBC video](https://www.youtube.com/watch?v=rGfaJZAdfNE&t=440s) offers a
1080p playback option (prior visual check), and the [court exhibit
directory](https://files.cand.uscourts.gov/files/18-CR-258%20USA%20v.%20Holmes/Trial%20Exh.%202851/)
has candidate excerpts. Native detail, framing, synchronization and permission
must be checked on an authorized local copy; no external footage was fetched.

PyAV decoded 35 WSJ / 36 CNBC frames, all physical timestamp gaps <=34 ms;
no duplicate timestamps in these two limited samples. Taking every second and
fourth sample raises max gaps to 67 and 134 ms, respectively. Pillow LANCZOS
actual pixel downsampling was applied to the same frames, then MediaPipe
IMAGE mode executed with max four candidate faces (pinned model SHA).
Results are detector counts and effective-width measurements, **not reviewed
tracking identity**; cropped monitor counts cannot see the host.

| Shape / scale divisor | Exactly-one detections | Median effective face px | Mean absolute channel diff vs native, same decoded frames |
|---|---:|---:|---:|
| WSJ native | 35/35 | 182.666 | — |
| WSJ /2 | 35/35 | 91.324 | 0.005693 |
| WSJ /4 | 35/35 | 45.791 | 0.013704 |
| WSJ /8 | 35/35 | 23.444 | 0.040606 |
| CNBC monitor native | 36/36 | 31.522 | — |
| CNBC monitor /2 | 36/36 | 16.036 | 0.063790 |
| CNBC monitor /4 or /8 | 0/36 | — | — |

The full CNBC frame returned zero faces at native resolution in this run,
despite the visually checked frame showing two people; at divisor 4 it
returned one in 8/36 frames, without identity verification. Thus detector
count alone is not reliable as a shot inventory. The monitor crop is below
80 px even at native size; apparent detections at 16 px do not establish
usable motion accuracy. WSJ /4 and /8 produce detections but fail the pilot
80 px gate. This is actual sensitivity to resolution, not validation of a
universal minimum usable face size, sample rate or event accuracy. The
aggregate JSON reproduced byte-for-byte on a second local run. No image,
recording, per-frame private feature, full transcript or model weights were
published in this PR.

For reproduction using authorized local copies and a local pinned model:

```sh
# optional isolated dependencies, exact versions used; no model download by script
python -m pip install mediapipe==0.10.32 av==16.1.0 numpy==2.5.5 Pillow==13.0.0
python experiments/holmes/scripts/face_event_resolution.py \
  --wsj /private/wsj.mkv --cnbc /private/c.mkv \
  --model /private/face_landmarker.task --output /tmp/resolution.json
```

The script validates input hashes before decoding and writes aggregates only.
Model SHA-256
`64184e229b263107bc2b804c6625db1341ff2bb731874b0bcc2fe6544e0bc9ff`
matches the official Face Landmarker float16/1 task asset. Results include
runtime versions; detector outputs may vary on other builds. No audio or
video is saved by the script.

**Remaining gate:** actual minimum size/rate validation, independently
reviewed dense movement events, exhaustive negative windows, verified
speaker/shot identity, question/completed answer and audio/video alignment
are missing. Retrospective Holmes examples are not selection/evaluation
labels. Do not report real event precision/recall, veracity or transfer from
these diagnostics. Re-run on independently annotated authorized footage
and report event coverage/stability across verified copies once available.
