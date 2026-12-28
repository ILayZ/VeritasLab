# D-10 · Offline visual pipeline (synthetic only)

Refs #95, draft [A-11 #97](https://github.com/ILayZ/VeritasLab/pull/97) at
`0d398e0` and [C-03/04 #98](https://github.com/ILayZ/VeritasLab/pull/98).
No real media, labels or scores were read. The diagnostic is **not**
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
  denominator; no transition bridges a gap. Strictly increasing PTS is required.
  Same pixels at different PTS represent legitimate stillness. Distinct clips
  sharing exact decoded frame hashes are conservatively quarantined; duplicate
  whole-clip hashes/IDs stop the manifest. This cannot detect perceptual
  near-duplicates or edited footage; review/resolve derivative links before
  real splitting. Components include all manifest rows, even exclusions,
  and group by speaker, case, source and exact-frame overlap. Component names
  use canonical minimum clip digest, not row order or transient integer roots.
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
  subset. The tentative minimum unmasked fraction of 30% and exact
  duplicate disposition are **proposals**, pending final A-11; they are
  explicit to avoid adapting them to real outcomes.
- The synthetic numerical path sorts by SHA-256, uses stratified random and
  grouped 8-fold splits, seeds 0–9, one prediction per clip per seed, fixed
  train-only StandardScaler plus L2 LogReg C=1, lbfgs, max_iter=2000, threshold
  >=0.5. Primary component comparison and secondary speaker grouping;
  case-only is testable as a diagnostic partition. Role train-majority by
  role, train majority, length, mask-background and coin controls on identical
  clip support; explicit group overlap audit. Clip-weighted component bootstrap
  (10,000 resamples, NumPy RNG 20261228, linear percentiles) of fixed OOF
  predictions, paired differences, largest-component sensitivity, accuracy and
  balanced accuracy. No fitting or tuning against RLT, no model promotion.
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
the experiments extra's NumPy 2.3.5. The following candidate environment is
for synthetic tests; the final A-11 environment must be separately pinned:

```sh
python -m venv .venv
. .venv/bin/activate
pip install 'numpy==2.2.6' 'scipy==1.17.0' 'scikit-learn==1.8.0' 'opencv-python==4.12.0.88'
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

## D-11 remains blocked

Do not load or fit RLT until final A-11 and independent C-03/C-04 are reconciled,
rights to analyze the recordings are explicitly verified, the exact decoder,
environment, cascade and code hashes are pinned, the private 121-clip manifest
and mask/duplicate/target review attestations are frozen before labels, and
the real-data gate is separately reviewed. Published feature-table licenses
do not establish rights for video. This PR deliberately exposes no real-media
execution entry point. E1 and participant recruitment remain paused.
