# Within-question I3D · #70

**Exploratory result on familiar questions: substantial assigned-condition ranking
on disjoint speakers, but nuisance/length controls are stronger than restricted
features.** This is a follow-up to the already-exposed #53/#54/#62 test set,
not a new blind validation, generalizable deception classification, factuality
assessment, or inference about intent. No face features or raw media were used.
Do not promote any classifier based on this study.

The protocol was frozen before fitting (issue #70 comment
[8042537723](https://github.com/ILayZ/VeritasLab/issues/70#issuecomment-8042537723),
SHA-256 `41a2478d35ead8b07680d7e1b70e5cfee5b02346b610a7940e3814e6da506dd7`).
The executable was frozen at SHA-256 `97d575cda6ac004d8589f41b1b350cb70aa4cfd21706aa15bd022300cdddb0c1`
before inference ([receipt](https://github.com/ILayZ/VeritasLab/issues/70#issuecomment-8042568041)).
Those exact historical executable bytes are retained as `run_frozen.py` for
receipt verification only; the supported reproduction command below is the
output-hardened `run.py`. Its numerical logic and frozen inputs are unchanged.
No new scientific inference or scoring was performed for this safety fix.
Exact parent develop was `b46238218b9ad854f6c63ab1f16c6ce8b28a9896`.

## Design

Fit, calibrate, and evaluate separately for each question using the exact frozen
100 / 30 / 66 speaker-disjoint partitions and exclusions. Select same-question
responses only. Use the inherited gate of at least two eligible response rows
from the same person to other questions, but only their eligibility (not feature
values or labels) is used. Pair endpoint additionally requires both responses
in the fixed #62 signed A/B manifest; no substitutions or order changes.
All new arms and matched held-question arms use exactly the same eligible test
rows within each endpoint and question. Test labels are unavailable until after
the separate inference command has written forecasts.

- Pair: no-intercept C=1 lbfgs logistic regression; train-only uncentered
  scaling, mirrored fit and calibration, negative slope maps to exactly .5.
- Single: #54 intercept-bearing C=1 lbfgs logistic regression; train-only
  standardization and separate logistic calibration on calibration speakers;
  negative slope fallback is calibration prevalence.
- Full text 16, voice 111, fusion 127. Restricted text 5, voice 37, fusion 42
  (same #54/#62 restrictions; ratios and summaries can still encode length).
  Paired feature values are A minus B, with same-speaker side and question
  nuisance indicators cancelling exactly. Explicit seven-feature length/duration
  control and eight-feature #53 nuisance control (side, question, duration,
  quality, SNR), shuffled restricted fusion, neutral .5 and hash-seeded random.
  The shuffled control uses **one fixed label permutation per question, per
  endpoint and per fit/calibration partition**, using that partition's ordered
  eligible rows. A fixed seed does not define the same permutation after ID
  regeneration: changed opaque-ID ordering changes label assignments. Random
  coin scores also depend on opaque IDs. No identifiers as features, no model
  selection or post-hoc inversion.
- Accuracy awards half credit for probability ties within 1e-12; ROC-AUC
  compares positive and negative orientation/condition scores (exact ties half);
  Brier is squared error of calibrated probabilities. For pairs it is the
  within-person rank accuracy, not the ROC-AUC, that directly measures
  whether A or B has assigned condition 1. Conditional-on-valid scoring, planned
  denominator for coverage. One joint seeded 1,000-by-66 speaker-count matrix
  shared across **both** endpoints, all questions and arms; paired deltas on that
  same sample. 95% percentile intervals conditional on the fitted models and
  four known questions; diagnostic, no multiplicity correction. In particular,
  shuffled-control intervals resample participants **conditional on the fixed
  shuffled fit**; they exclude between-permutation variation and are not an
  estimated permutation null or a test of departure from chance.

The historical #54 single-response forecast used NumPy 2.5.5, while #62 and
this experiment use NumPy 2.3.5. We compare exact archived forecasts (not
rerun or selected variants); algorithm, parameters, support and scoring
are fixed as above, but this is not a controlled comparison of numerical
library versions. The single-response accuracy uses the explicit half-tie
convention for both new and archived forecasts.

## Coverage

### Pair endpoint

| Split | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| fit | 63/100 | 84/100 | 98/100 | 76/100 |
| cal | 18/30 | 23/30 | 29/30 | 27/30 |
| test | 42/66 | 44/66 | 64/66 | 42/66 |

65/66 planned evaluation participants have eligible observations.

### Single endpoint

| Split | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| fit | 162/200 | 181/200 | 197/200 | 175/200 |
| cal | 48/60 | 53/60 | 59/60 | 57/60 |
| test | 108/132 | 107/132 | 130/132 | 108/132 |

66/66 planned evaluation participants have eligible observations.

## Complete macro results and per-question accuracy

### Pair endpoint

| Arm | Q1 acc | Q2 acc | Q3 acc | Q4 acc | Macro acc (95% CI) | Macro AUC (95% CI) | Macro Brier (95% CI) |
|---|---:|---:|---:|---:|---|---|---|
| held/length_duration_only | 0.286 | 0.795 | 0.734 | 0.048 | 0.466 [0.417, 0.518] | 0.457 [0.399, 0.521] | 0.407 [0.379, 0.437] |
| held/neutral | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.250 [0.250, 0.250] |
| held/random_coin | 0.405 | 0.614 | 0.531 | 0.452 | 0.501 [0.435, 0.568] | 0.492 [0.429, 0.558] | 0.499 [0.432, 0.565] |
| held/restricted_fusion | 0.500 | 0.659 | 0.641 | 0.262 | 0.515 [0.446, 0.584] | 0.547 [0.465, 0.622] | 0.298 [0.265, 0.335] |
| held/restricted_text | 0.690 | 0.614 | 0.625 | 0.190 | 0.530 [0.467, 0.587] | 0.533 [0.459, 0.605] | 0.291 [0.272, 0.311] |
| held/restricted_voice | 0.548 | 0.614 | 0.578 | 0.381 | 0.530 [0.453, 0.601] | 0.577 [0.500, 0.655] | 0.273 [0.244, 0.304] |
| held/shuffled_fusion | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 [0.462, 0.538] | 0.487 [0.439, 0.533] | 0.262 [0.248, 0.276] |
| length_duration_only | 0.976 | 0.750 | 0.828 | 0.952 | 0.877 [0.827, 0.922] | 0.920 [0.873, 0.966] | 0.093 [0.066, 0.125] |
| neutral | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.250 [0.250, 0.250] |
| nuisance_only | 0.976 | 0.636 | 0.781 | 0.976 | 0.842 [0.791, 0.890] | 0.872 [0.815, 0.926] | 0.114 [0.087, 0.146] |
| random_coin | 0.405 | 0.614 | 0.531 | 0.452 | 0.501 [0.435, 0.568] | 0.492 [0.429, 0.558] | 0.499 [0.432, 0.565] |
| restricted_fusion | 0.905 | 0.682 | 0.688 | 0.857 | 0.783 [0.727, 0.839] | 0.864 [0.801, 0.918] | 0.146 [0.116, 0.179] |
| restricted_text | 0.952 | 0.568 | 0.734 | 0.714 | 0.742 [0.674, 0.805] | 0.775 [0.690, 0.848] | 0.184 [0.158, 0.214] |
| restricted_voice | 0.857 | 0.750 | 0.688 | 0.810 | 0.776 [0.717, 0.834] | 0.866 [0.814, 0.916] | 0.144 [0.115, 0.174] |
| shuffled_fusion | 0.524 | 0.500 | 0.500 | 0.500 | 0.506 [0.470, 0.544] | 0.491 [0.448, 0.538] | 0.250 [0.249, 0.252] |

### Single endpoint

| Arm | Q1 acc | Q2 acc | Q3 acc | Q4 acc | Macro acc (95% CI) | Macro AUC (95% CI) | Macro Brier (95% CI) |
|---|---:|---:|---:|---:|---|---|---|
| full_fusion | 0.880 | 0.626 | 0.600 | 0.778 | 0.721 [0.681, 0.757] | 0.776 [0.729, 0.817] | 0.181 [0.166, 0.200] |
| full_text | 0.898 | 0.664 | 0.708 | 0.815 | 0.771 [0.733, 0.804] | 0.808 [0.762, 0.852] | 0.171 [0.153, 0.194] |
| full_voice | 0.880 | 0.617 | 0.569 | 0.852 | 0.729 [0.692, 0.762] | 0.772 [0.730, 0.810] | 0.181 [0.168, 0.199] |
| held/full_fusion | 0.269 | 0.589 | 0.615 | 0.185 | 0.414 [0.374, 0.453] | 0.388 [0.348, 0.429] | 0.298 [0.288, 0.307] |
| held/neutral | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.250 [0.250, 0.250] |
| held/restricted_fusion | 0.481 | 0.607 | 0.608 | 0.324 | 0.505 [0.450, 0.555] | 0.523 [0.470, 0.572] | 0.282 [0.268, 0.296] |
| held/restricted_text | 0.602 | 0.533 | 0.592 | 0.306 | 0.508 [0.458, 0.557] | 0.539 [0.485, 0.590] | 0.279 [0.267, 0.292] |
| held/restricted_voice | 0.602 | 0.570 | 0.631 | 0.306 | 0.527 [0.482, 0.573] | 0.538 [0.490, 0.588] | 0.266 [0.256, 0.275] |
| length_duration_only | 0.880 | 0.636 | 0.669 | 0.880 | 0.766 [0.723, 0.806] | 0.823 [0.781, 0.865] | 0.154 [0.138, 0.176] |
| neutral | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 [0.500, 0.500] | 0.500 [0.500, 0.500] | 0.250 [0.250, 0.250] |
| nuisance_only | 0.880 | 0.664 | 0.662 | 0.880 | 0.771 [0.728, 0.813] | 0.797 [0.748, 0.843] | 0.165 [0.149, 0.184] |
| random_coin | 0.528 | 0.458 | 0.546 | 0.454 | 0.496 [0.457, 0.537] | 0.501 [0.459, 0.543] | 0.504 [0.463, 0.543] |
| restricted_fusion | 0.833 | 0.607 | 0.669 | 0.694 | 0.701 [0.657, 0.744] | 0.761 [0.720, 0.802] | 0.192 [0.175, 0.212] |
| restricted_text | 0.861 | 0.570 | 0.500 | 0.620 | 0.638 [0.603, 0.670] | 0.716 [0.666, 0.760] | 0.210 [0.195, 0.227] |
| restricted_voice | 0.750 | 0.682 | 0.623 | 0.704 | 0.690 [0.648, 0.732] | 0.729 [0.685, 0.769] | 0.203 [0.189, 0.220] |
| shuffled_fusion | 0.620 | 0.542 | 0.469 | 0.463 | 0.524 [0.492, 0.554] | 0.483 [0.450, 0.521] | 0.252 [0.246, 0.257] |

## Matched within-question minus held-question deltas

### Pair endpoint

| Arm | Δ accuracy (95% CI) | Δ AUC (95% CI) | Δ Brier (95% CI) |
|---|---|---|---|
| length_duration_only | +0.411 [+0.346, +0.470] | +0.463 [+0.391, +0.534] | -0.314 [-0.357, -0.263] |
| neutral | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| random_coin | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| restricted_fusion | +0.267 [+0.184, +0.348] | +0.317 [+0.228, +0.402] | -0.152 [-0.195, -0.108] |
| restricted_text | +0.212 [+0.129, +0.289] | +0.242 [+0.133, +0.347] | -0.107 [-0.142, -0.066] |
| restricted_voice | +0.246 [+0.159, +0.336] | +0.289 [+0.206, +0.371] | -0.129 [-0.166, -0.091] |
| shuffled_fusion | +0.006 [-0.045, +0.057] | +0.005 [-0.056, +0.067] | -0.011 [-0.026, +0.002] |

### Single endpoint

| Arm | Δ accuracy (95% CI) | Δ AUC (95% CI) | Δ Brier (95% CI) |
|---|---|---|---|
| full_fusion | +0.306 [+0.246, +0.365] | +0.387 [+0.322, +0.449] | -0.117 [-0.137, -0.092] |
| neutral | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] | +0.000 [+0.000, +0.000] |
| restricted_fusion | +0.196 [+0.128, +0.266] | +0.238 [+0.172, +0.303] | -0.090 [-0.113, -0.064] |
| restricted_text | +0.130 [+0.069, +0.190] | +0.176 [+0.099, +0.249] | -0.069 [-0.089, -0.046] |
| restricted_voice | +0.163 [+0.107, +0.219] | +0.191 [+0.138, +0.245] | -0.062 [-0.078, -0.046] |


All per-question AUC/Brier/accuracy confidence intervals, within-question vs
neutral and matched held-question deltas, counts and calibration slope
diagnostics are included in the two aggregate report shards, not just
the displayed tables.

## Interpretation

- For within-question pairs, restricted text, voice, and fusion macro accuracy
  intervals are above the fixed neutral 0.5 reference; their matched
  held-question counterparts include 0.5. This is a conditional, descriptive
  comparison, not inference against a permutation null. The difference is
  large for all three and strongest for length/duration.
  Length-only reaches 87.7% (Q4 95.2% vs held-Q4 4.8%); nuisance-only reaches
  84.3%. These controls are stronger than the restricted modality arms. Single
  response length-only AUC 0.823 and nuisance-only 0.797 also exceed restricted
  fusion 0.761. The strong signals are compatible with question-conditioned
  answer structure, recording conditions, or assigned task design.
- Familiar questions differ substantially: restricted pair fusion 90.5% on Q1,
  68.2% Q2, 68.8% Q3, 85.7% Q4. The restricted arm is not demonstrably
  shortcut-free. The published fixed shuffled and random realizations are
  numerically near 0.5 overall, but these single realizations and their
  participant-bootstrap intervals do not establish that a shuffled-label
  control is reliably at chance.
- We cannot interpret these findings as evidence of universal behavioral
  deception signals or real-world truth assessment. Test cases were previously
  exposed, questions are familiar, the endpoint is an author-assigned task
  condition, and independent claim evidence/context balancing and an unseen
  corpus are still absent. Strict #52 media-eligible count stays 0/50. No
  additional held-out experiment or model selection was done. Future validation
  should preregister an independent question/context-balanced cohort.

## Independent review rebuilds (post-hoc sensitivity)

The reviewer [reported two independent rebuilds](https://github.com/ILayZ/VeritasLab/pull/71#issuecomment-8046086372)
from the public Zenodo v2 tables, verifying all seven published MD5 pins, with a
fresh random pseudonym key on each rebuild. Reported support counts matched
every question, split and endpoint. Macro accuracy and Brier matched to four
decimals for all fitted non-shuffled arms, including the held-question
baselines; single-response macro AUC matched to four decimals. Pair AUC varied
by up to about 0.02 because fresh IDs change the A/B orientation manifest.
Changing opaque-ID ordering also changes which speakers receive each seeded
bootstrap weight; the reviewer reports that no real arm's macro-delta interval
changed whether it excluded zero.

The [shuffle review](https://github.com/ILayZ/VeritasLab/pull/71#discussion_r5050121724)
reported the following single-draw results; reproduced control accuracy is
sensitive to pseudonym-dependent row order even when the seed is fixed.

| Endpoint | Frozen macro accuracy (95% participant CI) | Review rebuild 1 | Review rebuild 2 |
|---|---|---|---|
| single | 0.524 [0.492, 0.554] | 0.576 [0.551, 0.605] | 0.548 [0.523, 0.575] |
| pair | 0.506 [0.470, 0.544] | 0.538 [0.479, 0.597] | 0.518 [0.470, 0.572] |

Both single-response rebuild intervals exclude 0.5, unlike the frozen one.
These are review-reported sensitivity checks, not a population of independent
validation experiments, an adequate permutation distribution or evidence that
the control is at chance. The original seed and result remain frozen; no
further shuffle draws or new fits were added in this review round. A future
preregistered repeated-permutation study would be needed to characterize that
variation.

The reviewer used Python 3.12.3 rather than 3.12.16 with the pinned direct
numerical dependencies and replaced only the ID-dependent digest and Python
version pins in a scratch copy. The fresh keys were not the original private
key; consequently this review corroborates aggregate numerical results under
ID changes, not byte identity of the original private forecasts/report.
Original private receipts and reproducibility instructions below remain
unchanged.

## Reproduce privately

Use the original authorized #53 feature-pilot/evidence and #62 paired
diagnostic/key archives, plus the exact #54 question-shift forecast.
Unpack with checksum verification outside Git; do not copy private labels,
case IDs, rows, forecasts or keys into this repository.
Create an owner-controlled private output directory before running either
command. The supported runner rejects existing destinations, symlinks at the
output leaf, paths resolving inside this repository or another Git worktree
(with empty sandbox markers excepted), and nonempty Git configuration/worktree
environment overrides, before fitting or opening the scoring key; the write
boundary rechecks the guard and creates the file exclusively with mode 0600.
Non-POSIX runtimes are refused rather than silently weakening permissions.
This is a path/permissions safeguard, not an operating-system sandbox
or protection against later movement of private outputs. The historical
`run_frozen.py` has no such safeguards: do not execute it for private output.
The aggregate projection preflights every shard and metadata filename before
writing and rolls back its own newly created files if a later exclusive write
fails; existing files are never replaced. It is not crash-atomic.
Python 3.12.16; NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0
(install the pinned experiment extra). Run with single-thread numerical libraries.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python experiments/i3d/within-question/run.py infer \
  /private/i3d-pilot/blind /private/i3d-pair/paired /private/within-predictions.json
python experiments/i3d/within-question/run.py score \
  /private/i3d-pilot/blind /private/i3d-pair/paired \
  /private/i3d-pilot-key/key/test-key.json /private/i3d-pair-key/test-pair-key.json \
  /private/within-predictions.json /private/q54/question-predictions.json \
  /private/i3d-pair/predictions.json /private/within-report.json
# Project only the exact frozen aggregate bytes into a fresh output directory.
python experiments/i3d/within-question/project.py /private/within-report.json /private/public-report
python -m unittest discover -s tests -v
```

Private forecasts hash: `0803605c186fc83c0efb06f0b50197e4be5e9f7dc8220312eb0dc59e6f99137d`.
Canonical aggregate report hash: `546dae21652f4810a0c8727e04f476afa1781c62d2093ded5400f812ee6201fc`.
Public `report.metadata.json` records the shard hashes; `project.reassemble()`
recovers the exact canonical aggregate bytes (not a separate fit). Public CI can
verify these frozen aggregate receipts and synthetic policy regressions; it
cannot redo private scoring without the separately authorized inputs. No
payments, new service calls, recording retrieval or private-data publication.
