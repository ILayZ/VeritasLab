# D-10 · Offline visual pipeline (synthetic only)

Refs #95, draft [A-11 #97](https://github.com/ILayZ/VeritasLab/pull/97) v2 at
`7186d98` and [C-03/04 #98](https://github.com/ILayZ/VeritasLab/pull/98).
No actual RLT media, real labels or scores were read. The diagnostic is **not**
FacialCueNet replication and does not infer deception, intention, identity or
truth from appearance. The eventual RLT endpoint is a judicial proxy.

## Scope of this PR

- Accepts invented, immutable in-memory grayscale frames with exact integer or
  rational millisecond PTS, reviewed rectangles and clip-level grouping metadata.
  There is no path-based video reader, media download, real-media scoring CLI,
  face identity recognition or user-data output. A later authorized local
  decoder/manifest adapter must provide the primary stream and reviewed
  observations. An absent face, >1 face, an unreviewed target or caption,
  caption overlapping face and empty time slots are missing, not imputed.
- 5Hz grid relative to first decoded PTS, first frame inside each half-open
  200ms bin, through last decoded PTS. Keep missing slots in the transition
  denominator; no transition bridges a gap. Equal PTS keeps the first decoded
  observation; missing, decreasing or out-of-clip PTS quarantines the clip.
  Same pixels at different PTS represent legitimate stillness. Whole-file/full
  decoded-sequence duplicates retain minimum file SHA, with conflict quarantine;
  SHA ties use a pre-existing opaque ID and require confirmation before real use.
  Duplicate IDs stop the manifest. A single shared frame is a diagnostic only,
  never automatic deletion. Reviewed source groups encode derivative links;
  a real manifest must review perceptual/re-edited copies and hash original
  decoded pixels rather than rely on synthetic grayscale hashes alone.
  Components include all original rows, even exclusions, and group by speaker,
  case, source and exact duplicate links. Component names use canonical minimum
  clip digest, not transient integer roots.
- Primary feature: crop the single reviewed face, resize 64x64 and calculate
  sixteen 16x16 mean absolute pixel differences between adjacent eligible
  slots; for each block, mean and population SD across transitions (32
  numbers). At least 20 transitions and at least 70% coverage. Timing,
  detection counts, grouping metadata, role and labels do not enter these
  predictors. Synthetic tests demonstrate camera motion and a moving face box
  alone can create apparent motion: this is not a facial-action detector.
- Background: fixed zero-fill temporal union of all reviewed face/caption
  rectangles across the sampled slots; same transition indices. Missing
  mask review, incompatible dimensions or insufficient unmasked pixels
  makes that control unavailable; primary support is unchanged, and the
  run suppresses that control as a whole instead of silently scoring another
  subset. The v2 minimum unmasked fraction is 25%; equality is tested.
- The synthetic numerical path sorts by SHA-256, uses stratified random and
  grouped 8-fold splits, seeds 0–9, one prediction per clip per seed, fixed
  train-only StandardScaler plus L2 LogReg C=1, lbfgs, max_iter=2000, threshold
  >=0.5. Primary component comparison and secondary speaker grouping;
  case-only is testable as a diagnostic partition. Role, speaker and case lookup
  controls use only training-fold class frequencies; unseen keys fall back to
  training majority. Length, normalized bbox-motion (eight features),
  mask-background and coin controls on identical clip support; explicit group
  overlap audit and per-fold size/class counts. Clip-weighted component bootstrap
  (10,000 resamples, NumPy RNG 20261228, linear percentiles) of fixed OOF
  predictions, paired differences, largest-component sensitivity, accuracy and
  balanced accuracy. Explicit A-11 v2 real-support and initial-signal rule helpers
  are tested at boundaries; the toy fixture intentionally fails the real-support
  gate. No fitting or tuning against RLT, no model promotion.
- C-04's nearest-neighbor and best-test-epoch counterexamples use a different
  model and synthetic universe from A-11; they are methodological checks,
  not target numbers to reproduce by tuning this LogReg fixture.

## Run

Core tests (standard library, no media/dependencies):

```sh
python -m unittest discover -s tests -p test_rlt_visual.py -v
```

Numerical synthetic demonstration with the existing experiments extra:

```sh
pip install '.[experiments]'
python -m veritaslab.rlt_visual --synthetic
```

For the exact OpenCV adapter, use a **separate** Python 3.12 environment.
The 4.12.0.88 wheel requires NumPy >=2,<2.3; it cannot be installed alongside
the experiments extra's NumPy 2.3.5. Use the separate A-11 v2 lock from #97 once available on your checkout,
not the historical experiments extra:

```sh
python -m venv .venv
. .venv/bin/activate
pip install --only-binary=:all: -r experiments/visual/requirements.lock
python -m unittest discover -s tests -p test_rlt_visual.py -v
python -m veritaslab.rlt_visual --synthetic --opencv
```

The dependency-free resize fixture is restricted to integer expansion and
is not a general substitute for OpenCV INTER_AREA. The pinned backend test
checks synthetic pixel parity, runs the actual Haar cascade on a blank invented
frame (no detections expected), and records its SHA. Default CI does not
install optional experiments/OpenCV dependencies; those tests skip on that
lane. All output is aggregate invented fixture results, not estimates of
visual deception detection.

## Synthetic execution receipt

Head `282c657` code/tests fetched from GitHub and executed in memory on a
read-only recovered environment: 23 focused tests, 22 passed, 1 optional OpenCV
skip. Numeric smoke: Python 3.12.16, NumPy 2.3.5, SciPy 1.17.0,
scikit-learn 1.8.0; this is **not the locked OpenCV environment**.
Astra independently exercised the initial pinned OpenCV backend at
`4fbe2bd` (19/19); the updated optional backend still needs exact-head
verification with the A-11 lock.

Full ten-seed, eight-fold, 10,000-bootstrap toy CLI: 39/40 eligible invented
clips, 10 components, one face-missing clip; 1,131/1,160 valid/possible
transitions, 320 train-only numeric fits per protocol and exact matched OOF
support. Selected aggregate outputs (all invented):

| Protocol | Train size | Test size | Face accuracy | Background | Role | Case lookup |
|---|---:|---:|---:|---:|---:|---:|
| Random | 34–35 | 4–5 | 47.18% | 60.77% | 100% | 91.54% |
| Speaker | 33–35 | 4–6 | 47.44% | 64.87% | 100% | 91.28% |
| Component | 31–35 | 4–8 | 31.28% | 64.87% | 100% | 48.72% |

Random face CI [33.00%, 61.05%]; face-minus-train-majority CI
[-8.42, 21.32] pp. Random-minus-component face difference 15.90 pp
[3.25, 30.00]; without largest component 15.71 pp. Strict group overlap zero;
speaker-only still shares cases/groups. **Initial signal not established**;
real-support gate false (39<80 clips, 10<24 components, fewer than 20
examples of one class). These toy values validate plumbing only.

Independent C-04 execution at `d2d6649` (200 invented worlds, different
nearest-neighbor method): face 82.1/49.3/48.7%, room 86.4/75.4/49.6%
for clip/person/case splits. Pure noise last epoch 49.9%, best chosen per test
fold 59.5%, best common test epoch 53.5%. Do not tune the current model
to these values. Both examples are synthetic, not evidence about real people.

## D-11 remains blocked

Do not load or fit RLT until final A-11 and independent C-03/C-04 are reconciled,
rights to analyze the recordings are explicitly verified, the exact decoder,
environment, cascade and code hashes are pinned, the private 121-clip manifest
and mask/duplicate/target review attestations are frozen before labels, and
the real-data gate is separately reviewed. The frozen D-11 alternate component
relabel and 200 matched-noise diagnostics, real manifest/decoder adapter,
private post-label duplicate-label conflict audit and real execution receipt
are not implemented here. Published feature-table licenses
do not establish rights for video. This PR deliberately exposes no real-media
execution entry point. E1 and participant recruitment remain paused.
