# FACE-03 / #57 — facial landmarks readiness

**BLOCKED for actual I3D face evaluation. Synthetic adapter verified only.**
The endpoint is the author's assigned narrative condition, not factual truth,
intent, identity, emotional state, or a forensic decision system.

## Acquisition and inventory (2026-12-24)

- [v2, Rahayu et al., CC BY 4.0](https://doi.org/10.5281/zenodo.24387696):
  the existing privately acquired release contains seven derived CSVs:
  AudioDataset_Features, TextDataset_English, TextDataset_Indonesian,
  PublicationDataset, NumberFeatures, PauseFeatures and MultimodalDataset_Full.
  None is a frame-level facial landmark track. No facial tracks can be recovered
  from clip aggregate text/voice columns.
- [v1 author release metadata](https://doi.org/10.5281/zenodo.17421590):
  advertises LandmarkDataset.csv, 18.0 GB, 647,871 frames, 1,536 columns,
  478 facial/iris landmarks (including 10 iris) and 33 pose landmarks per frame,
  MD5 `33a6c4796880b95f179af3c524a962e9` (publisher metadata, *not*
  locally verified). Aggregate face/iris detection 90.1%, pose 100% is not
  independent clip-by-clip target tracking quality. Public [NLM dataset
  metadata](https://datasetcatalog.nlm.nih.gov/dataset?q=0003488154) states
  zero triples encode missing observations, and names may contain the class.
  Video capture nominally 60 fps, **not** an established landmark presentation
  timestamp clock or extraction sampling rate. Do not equate frame indices
  with milliseconds or assume equal v1/v2 row orders.
- The full file is not locally available. Its size would nearly exhaust the
  available workspace; temporary storage is substantially smaller. A new
  large download without a compatible, independently reviewed clip join
  and clock would not unblock the evaluation. No download of it was attempted
  for #57. Raw recordings are not part of the public v2 release and require
  an applicable access agreement. One existing author request was checked:
  sent, no response or authorization yet. No additional request or agreement
  was made. No footage or identifying rows were published.
- **Missing:** authorized v1 landmark bytes or suitable subset, explicit
  confirmed v1-v2 pseudonymous clip/speaker/question mapping and identical
  #55 pair universe/fold digests; source media digests, reviewed timestamps
  and frame sampling policy, clip start/end and reliable target track, all-face
  inventory, detector version/config and confidence/missingness, shot/cut
  inventory and isotropic coordinate transform metadata. No verified raw
  landmark tracks, no verified complete three-modality pairs, no expected
  coverage estimate. These are required even if a large file becomes available.

## Implemented offline interface

`python -m veritaslab.i3d_landmarks --cases cases.jsonl --pairs pairs.jsonl \
  --windows windows.jsonl --frames frames.jsonl --output private-synthetic-results`

This is a deliberately **synthetic-only** adapter scaffold; it refuses
non-synthetic case/track IDs. The input pair manifest matches #55's labels-free
fields (`id,speaker,question,split,a_case,b_case,eligible,shared_held_questions,
a_exclusions,b_exclusions`); synthetic IDs stand in for opaque hashes; actual
#55 inputs are not accepted yet. A production converter from the actual
landmark CSV must be independently reviewed after data and reliable joins
exist. The case/track/frame contract is a normalized, reviewed intermediary,
not a guess at v1 input headers. Coordinates must be isotropic image-plane
X/Y, not uncorrected x/y from arbitrarily sized images or XYZ depths. The
adapter owns no detector; external, verified inventory establishes source
and tracking metadata before the synthetic gate could be replaced in a new PR.

The frozen case list supplies the clip/speaker/pair/question/fold and exact
media digest/time interval. The manifest supplies order A/B, original
exclusions and held-question support; the track window verifies these joins,
fixed rational FPS, frame count, target track and reviewed clock/shot/speaker/
coordinate flags, and binds a tracker-run digest. Each frame has the same
clip/speaker/source/track, a clip-relative zero-based consecutive frame index,
source-clock millisecond timestamp with at most 2ms discrepancy from the
reviewed starting timestamp and rational period, one face, visibly tracked
target, confidence ≥0.8, no cut, and a complete fixed landmark point set.
Whole-window duration must match frame count × period within 2ms. Hence
variable FPS or partial windows require a future explicit reviewed adapter,
not guessed timestamps. The accepted fixed-rate envelope is bounded above at
120 fps; this is a conservative fail-closed input guard, not a measured
maximum or a claim that I3D landmarks were extracted at 120 fps. Quality gates reuse #11/#33 face-feature infrastructure
and constants. Missing frames, impossible/missing coordinates, zero pairs,
nonfinite values, cuts, changed targets and duplicate timestamps/indices
block the clip; a failure blocks the *entire* planned pair. No missing track
is imputed as stationary. Degenerate anchor scale blocks the window.

Motion summaries are six numerical values: three relative aperture signals
(lips, left and right eye) normalized by outer eye distance, summarized as
standard deviation and time-weighted mean absolute value of adjacent
velocities. Each aperture ratio must be finite and in [0, 2] inclusive;
the upper limit is a conservative input-envelope guard against malformed or
ill-conditioned normalized distances, not an empirically measured or
physiological maximum. Only differences of distances enter the predictors, never
absolute geometry, coordinate means, frame position, names, demographics,
confidence, quality flags, counts or missingness. This is invariant to
per-frame 2D translation, isotropic scaling and rotation in the fixture test;
it does not establish invariance to yaw/pitch, expression, perspective,
illumination or identity. No physiological state is inferred. No iris, body
pose, face embeddings or absolute geometry are exported. Return only signed
A−B feature vectors in frozen pair order, IDs separated as joins, with a
coverage-only aggregate and SHA-256 digests of all inputs/outputs. Output is
exclusive and private. Reuse #55's four held-question folds with 100 fit,
30 calibration and 66 test speakers; retain identical complete pairs for all
arms. The scaffold's synthetic held-fold coverage audit matches #55's
selection: planned fit/calibration pairs have question != held, planned test
pairs have question == held; actual baseline support in **all** partitions
also requires baseline eligibility and the held question in
`shared_held_questions`. A complete fold pair additionally needs both valid
landmark tracks. Per fold and partition, `planned_pairs` decomposes into
`baseline_excluded_pairs` (source baseline lacked features),
`reference_unsupported_pairs` (baseline eligible but reference gate absent),
`landmark_attrition_pairs` (baseline and reference support present, face
tracks incomplete), and `complete_pairs`. Thus `baseline_pairs`, the denominator
for fold landmark attrition, is `baseline_eligible_pairs` minus
`reference_unsupported_pairs`; an empty denominator is not a measured zero
attrition rate. These counts are independent of outcomes.

The global export remains a label-free join of baseline-eligible pairs with
two valid landmark tracks; global `complete_pairs` is this export's size,
not a fold-scoreable count. Global `blocked_pairs` is the all-planned shortfall
and equals `baseline_excluded_pairs + landmark_attrition_pairs` before
fold-specific reference support. Global `landmark_attrition_pairs` uses
`baseline_eligible_pairs` as denominator. Global `exported_pairs_without_held_fold_support`
counts exports ineligible in every applicable fold; the consuming runner must
join to the frozen #55 manifest and filter by held fold before fitting/scoring.
`quality_reasons` counts clip-level landmark failures across all planned
clips, not additional pair-level attrition. It reads no ground-truth keys
and does not score models.

## Verification / remaining work

```bash
sha256sum -c experiments/i3d/face-03/SHA256SUMS
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -p test_i3d_landmarks.py -v
PYTHONDONTWRITEBYTECODE=1 python -m unittest discover -s tests -v
```

Fourteen synthetic tests cover pair alignment, motion-only features and transform
invariance (including distinct static apertures and different constant aperture
offsets across paired arms), static geometry exclusion, zero/missing/nonfinite data, cuts,
confidence, duplicate/missing/orphan frames and windows, explicit review
flags, source/speaker/time/fold mismatch, cross-fold leakage, base eligibility,
per-fold coverage including an eligible test pair without held-reference support,
separate attrition denominators, no-label exact schema, deterministic CLI replay and input
hashes, the source-file inventory, the fixed-rate and normalized-aperture
envelope guards, and no overwrite. These are synthetic acceptance tests only. Real
data or predictions are not included. The true future comparison must
preregister a compatible mapping before data review, freeze matched identical
paired rows and preserve #55 held-question folds and calibration without using
test labels or outcomes. Compare face-only vs restricted text+voice vs all
three under the same split, model and threshold, coverage loss vs #55,
per-question deltas and paired speaker-cluster intervals. It must report
dataset/clock/quality exclusions before scoring and distinguish within-dataset
assigned-condition association from a generalizing result. No such comparison
was run; no real results, spending, or promotion. Issue #57 remains open.
