# FACE-01 / FUSION-01: numerical movement tracks and synthetic-only modality plumbing

**Real experiment: BLOCKED.** The current repository's evidence keys have no independently verified synchronized source windows with all three channels. Public fact-check metadata and candidate links are not verified video/audio. No real face/voice inference, video downloads, new model calls, biometric identity matching, or redistribution took place for this implementation.

## Offline face feature adapter

This is an adapter for **precomputed** numeric facial blendshape or action-unit tracks, not a face detector, cut detector, media aligner, or identification system. A separate local detector/reviewer must designate the target track in each segment and inventory shots/cuts (including cuts between sampled frames). Do not use the adapter to guess who a person is. It summarizes observable movements, not emotions, honesty, deception or mental states. Detector coefficients are estimates, not ground-truth physical measurements.

Prepare two JSONL files with the following fields (strict, no duplicates):

- Reviewed window: `id`, lower-case hex `media_sha256` for exactly the recording reviewed, absolute integer `start_ms` and exclusive `end_ms`, ephemeral local `target_track`, booleans `alignment_reviewed` and `shot_inventory_reviewed`, detector `schema`, and `tracking_run_sha256` (digest of the reviewed tracking run manifest). The manifest should record detector implementation, version/checkpoint, frame sampling and timestamp derivation. No identities or ground-truth labels belong in the adapter files.
- Frame: `id`, `media_sha256`, integer absolute `timestamp_ms`, ephemeral `track_id` (null when absent), nonnegative integer `face_count`, boolean `target_tracked`, `tracking_confidence` in [0,1], boolean `cut`, and `scores` with precisely the selected numerical detector channels. Mark a cut occurring between observations on a frame within the reviewed window. An unreviewed shot inventory blocks the whole window. Preserve source order and do not interpolate or pad detections to pass a gate.
- Schemas: `blendshape_v1` (eyeBlinkLeft, eyeBlinkRight, jawOpen, browInnerUp, mouthPucker, mouthStretchLeft, mouthStretchRight; 0–1) or `openface_au_v1` (AU01_r, AU02_r, AU04_r, AU12_r, AU14_r, AU17_r, AU20_r, AU25_r, AU26_r, AU45_r; 0–5). Map detector-native output to these schemas explicitly; never mix detectors/ranges or treat scores as interchangeable. This does not claim that a particular external detector was installed or validated.
- Every valid window produces time-weighted mean, population standard deviation (piecewise-linear between observations) and mean absolute observed change per second for each coefficient. Endpoint extension is bounded; no interpolation across cuts, missing faces, or unacceptably wide gaps. Neither the target track identifier nor per-frame coefficients enter the aggregated fusion feature vector.

Run:

```sh
python -m veritaslab.face_features --windows windows.jsonl --frames frames.jsonl --output face-run
```

Source/id mismatch, unknown IDs, duplicate windows, malformed records or non-JSON values abort the adapter. A missing frame inventory for a known ID remains an explicit blocked row. Windows shorter than 1 s or longer than 120 s also produce an explicit blocked row without aborting other valid rows. Nonpositive or malformed intervals remain structural errors. Window gates: 1–120 s, reviewed alignment and shot inventory, exactly one visible target held continuously, tracking confidence ≥0.8, no reported cuts, expected coefficient names/ranges, strictly increasing timestamps in [start,end), minimum 4 observations per second, at most 250 ms interframe gap, and at most 125 ms to each window edge. Multiple faces, target switches, missing or partial coefficients, cuts, poor tracking or inadequate sampling block the whole window. Output has numeric features only on valid rows, quality reasons, source/window and tracking-manifest provenance, input/output SHA-256s in a separate manifest. Output directory is exclusive. No automatic retry.

The reviewer must verify source-window and actual tracking/cut metadata independently; a boolean in this adapter's input is not proof of true alignment. Upstream audio/video synchronization, original authorized media, detector/cut validation and human target verification are still outstanding for real cases.

## Import a local, pinned OpenFace CSV (optional)

When an authorized researcher already has a reviewed OpenFace export, it can be imported without installing a detector or downloading a model. This adapter does not provide detector execution or validate its accuracy. A raw local MediaPipe/model workflow remains unverified/not provided.

The reviewed tracking manifest is one JSON object on one line:
```text
media_sha256, csv_sha256, source_time_origin_ms, all_faces_reviewed,
shot_inventory_reviewed, cut_times_ms, detector_version, detector_config_sha256
```
Hashes must be lower-case SHA-256 hex; both review flags must be true. `source_time_origin_ms` is the independently verified offset of CSV time zero into the source recording, not an automatically inferred offset. `cut_times_ms` is an explicit ascending unique list of reviewed cuts in absolute source time. Both media and detector configuration digests are researcher-supplied provenance; the importer actually checks the CSV bytes against `csv_sha256` and windows against the manifest file SHA-256 in `tracking_run_sha256`. Use a reviewed all-face inventory, not a single-target crop or export that concealed other faces.

CSV requires the OpenFace columns `frame, face_id, timestamp, confidence, success`, and the selected AU intensity columns. Additional columns (such as landmarks) are ignored. Frame IDs must be integral and contiguous (explicit failure rows represent missing detections), track IDs integral and ephemeral, within-frame timestamps identical, unique track IDs per frame, and frame timestamps strictly increasing at millisecond precision. Decimal seconds are rounded to the closest millisecond (half-up) before adding the reviewed origin; invalid, negative or collapsed times fail closed. Multiple candidate tracks are blocked conservatively even if one of them failed tracking. Mark every cut in the window on the next observation (last observation when the cut occurs after it), so cuts between observations cannot become acceptable.

```sh
python -m veritaslab.openface_csv --windows reviewed-openface-windows.jsonl --csv detector.csv --manifest reviewed-tracking-manifest.jsonl --output imported
python -m veritaslab.face_features --windows reviewed-openface-windows.jsonl --frames imported/frames.jsonl --output face-run
```

The OpenFace importer is tested with mock numerical CSV only: known 3-second origin and coefficient velocity, cut after the last sample, missing face/failure row, multiple candidates, duplicate tracks, skipped frame indexes, input hash mismatch, unreviewed manifest and nonmonotone timestamps. The repository has no pinned raw detector/model or verified authorized recording for a real extraction. Do not equate imported coefficients with verified facial movements until an actual detector and alignment review are executed. **OpenFace AU output is supported by the standalone numerical aggregation adapter only.** The current synthetic seven-arm evaluator requires the fixed `blendshape_v1` schema, and intentionally rejects `openface_au_v1`; these coefficients are not interchangeable.

## Synthetic-only grouped seven-arm diagnostic

The current evaluator intentionally **refuses non-synthetic data** and does not open any real development, validation, or test key. The synthetic rows are deterministic artificial numbers, not recordings, face images, or observations of people. Only the toy text probability includes a designed class signal. Synthetic acoustic and facial values are seeded noise independent of the toy label. Do not rank real channels or make claims about deception from this report.

The fixture uses 52 artificial cases, grouped by source, pseudo-speaker and event group: 24 fit (12 groups), 12 disjoint calibration (6 groups), 16 evaluation (8 groups). Every arm uses identical all-channel-complete fit/calibration IDs; only the fit partition estimates normalization and base logistic weights. Calibration fits a fixed logistic map of the frozen base model logits on the disjoint calibration partition only. No evaluation rows influence either fit, scaling, imputation, model selection, calibration or thresholds. Scaling floor and clipping, regularization, optimizer, iterations and learning rate are fixed in the report. The evaluation label cannot affect fit state (regression test). No cross-split source/speaker/group overlap is accepted.

All seven non-empty subsets (text, voice, face, text+voice, text+face, voice+face, text+voice+face) are scored on the same twelve all-channel-complete evaluation IDs. Also report full evaluation support including deliberately blocked/missing channels, with unavailable cases treated as missing forecasts (no forced probability, no imputation, no fallback). The fixed projected numeric feature names are:
- text: `p_true` (a probability, not a face/voice judgment)
- voice: `f0_median_hz`, `f0_p90_p10_hz`, `internal_pause_total_ms`, `speaking_rate_wpm` (names aligned with acoustic feature schema; explicitly project only these fields after complete quality checks)
- face: all three aggregate statistics for the seven `blendshape_v1` channels.

Per-modality rows join by matching ID, recording SHA-256 and exact start/end. Valid feature rows must have the complete fixed numeric schema; blocked/missing rows cannot be scored for any arm requiring that modality. Source metadata, group/speaker identities, labels, quality flags and availability indicators are not features. The evaluator requires a synthetic-only explicit flag and fixture IDs; it is not a real-data license or evidence validator. A future real-data implementation needs a reviewed, preregistered schema/feature policy with independently adjudicated aligned windows and grouped development-only diagnostic folds; real holdouts remain locked.

Reports contain Brier, coverage, ROC-AUC, precision, recall and false-positive rate; calibration reliability/ECE (five fixed bins), raw/calibrated matched metrics, nine paired nested-arm deltas on matched support, and all-evaluation coverage/missing IDs. They retain model parameters and predictions so the synthetic experiment may be inspected. There is deliberately no best-arm declaration or statistical inference from simulated cases.

## Reproduce the synthetic demonstration

```sh
D=$(mktemp -d)
python -m veritaslab.synthetic_modalities --output "$D/fixture"
python -m veritaslab.face_features --windows "$D/fixture/windows.jsonl" --frames "$D/fixture/frames.jsonl" --output "$D/face"
python -m veritaslab.modality_fusion --synthetic --cases "$D/fixture/cases.jsonl" --text "$D/fixture/text.jsonl" --voice "$D/fixture/voice.jsonl" --face "$D/face/face.jsonl" --output "$D/fusion"
python -m unittest discover -s tests -v
```

Archived [synthetic report](../experiments/modalities/synthetic-v1/report.json) and [face manifest](../experiments/modalities/synthetic-v1/face-manifest.json) were produced on CPython 3.12.16; input hashes and an archive `SHA256SUMS` are retained. The test suite regenerates all five deterministic input fixtures and checks their digests against the committed report and manifest, verifies the archive checksums, and checks byte-identical same-runtime replay and refusal to overwrite, movement arithmetic, quality gates, cross-modal alignment, complete matched support, missing behavior, fail-closed real-case input, and that evaluation values/labels cannot alter fitted/calibrated parameters. Exact floating-point bytes may differ across platforms/interpreter versions.

Synthetic expected coverage: 50/52 movement windows pass. Two fail because one artificial window contains a reported cut and another contains a missing face. Synthetic evaluation has 12/16 complete cases; individual modality evidence coverage is 15/16 text, 15/16 voice, 14/16 face, 12/16 all three. No actual interview is scored. No paid calls or real-world performance conclusions.
