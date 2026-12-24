# PAIR-01 · Within-person paired I3D classification (#55)

**Result: same-person pairing does not rescue unseen-question generalization.**
This is an exploratory follow-up to #53 and #54 on the already-exposed
I3D v2 controlled-task dataset, not a fresh blind evaluation, a claim
factuality detector, or an inference about deliberate deception. The unit
is one paired comparison: two responses from the same participant to the
same question, exactly one author-instructed condition 1. This unusually
strong paired setup is not applicable to an isolated real-world answer
without an independently supported comparison response. The strict #52
media-eligible count stays zero.

## Protocol and evidence

- The pinned I3D v2 source SHA-256, frozen #53 split/manifests, separate test
  key, and #54 forecast are verified against `protocol.json`. Both source
  archive hashes and all internal checksums were independently verified.
  Preparation cross-checks all 1,568 source rows' filename, assigned
  condition, question, presentation side, opaque case/person IDs and exact
  original 100/30/66 speaker partitions. Each of 196 participants has
  exactly four two-condition planned comparisons.
- Pair manifest covers all 784 planned pairs, including missing partners.
  Complete pairs have both original eligible responses. No substitutions:
  case IDs and exclusion reasons reside in the private manifest only.
  The common #54 reference-support rule (at least two eligible other-question
  reference rows excluding the current and outer question) is retained
  for every arm, even the length control; it removes two fit Q3 pairs
  in each of outer held Q1 and Q4, no held-test pairs. For each
  participant and outer fold, the pool cannot contain any response to
  the held question or to the pair's own question. This is a gate on
  complete pairs; PAIR-01 models use pair differences rather than the
  reference values. The independent audit reconstructs all 3,136
  pair/fold gate decisions from the private manifest's exclusions.
- Seeded A/B orientation is independent of conditions, using sorted opaque
  case IDs and a SHA-256 coin; the label is 1 iff A is condition 1.
  The test-pair key is separate; inference never opens it. Private manifest
  SHA-256: `da5bba24fe3f847da09737f56aa0deae0d5db87ab3aa4b58e7005f8a3b76b651`.
- Predictors are explicitly whitelisted A-minus-B numeric differences.
  No identifiers, order flags, source filenames or condition fields.
  Restricted 5 text and 37 acoustic/pause columns are identical to #54.
  Ratios and spectral aggregates may still depend on duration; not proof
  of shortcut freedom. Length/duration-only control uses seven explicit
  count/duration features. No face features or paid calls.
- All four outer questions are excluded from both fitting and calibration
  for their respective fold. Fit-only uncentered scaling, no-intercept
  logistic with mirrored training representations and mirrored calibration
  representations. Only one test prediction per planned pair. Model output
  is antisymmetric on swap (maximum observed sum error 2.22e-16);
  negative calibration slopes go exactly neutral (0.5 for every
  supported pair, not a fold's estimated prevalence) rather than invert:
  the no-intercept mirrored calibration sets the slope to zero.
  PAIR-01 reports accuracy/Brier, not a raw-versus-calibrated ROC-AUC
  comparison; that separate diagnostic belongs to #54. Three shuffled
  calibration slopes are negative (Q1–3); no substantive arm clips a slope.
  Shuffle permutes labels independently by fit/cal question with fixed
  seeds, preserving class counts. The seeded random binary and neutral
  0.5 controls are separate.
- Accuracy awards half credit for a probability tie (tolerance 1e-12);
  Brier is mean squared native A probability error. Both are conditional
  on eligible complete pairs; coverage is valid pairs/all planned pairs.
  Joint 1,000-draw speaker-block percentile intervals (seed 52) retain
  within-speaker dependence across questions: one multinomial
  1,000-by-66 participant-count matrix is generated once and reused
  for every question and arm, including paired deltas. Unsupported
  speakers contribute zero rows; we do not redraw by question or arm.
  Macro is equal-weight
  mean of the four question scores, not pooled across rows. The comparison
  with fixed #54 independent scores uses A/B conditional odds and their
  ranking on exactly the same pairs. Probabilities are clipped only for
  numerical odds conversion; preserve raw ranking at extremes.
  These 23 arms are descriptive, not selection evidence; intervals conditional
  on these questions and fits, without multiple-comparison adjustment.

## Coverage by question and original speaker partition

Values are complete / planned, with one and both missing partners in parentheses.

| Split | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| fit | 63/100 (36, 1) | 84/100 (13, 3) | 98/100 (1, 1) | 76/100 (23, 1) |
| cal | 18/30 (12, 0) | 23/30 (7, 0) | 29/30 (1, 0) | 27/30 (3, 0) |
| test | 42/66 (24, 0) | 44/66 (19, 3) | 64/66 (2, 0) | 42/66 (24, 0) |

192/264 held-out planned pairs (72.7%) are jointly valid across all models. 65 of 66 planned test speakers contribute at least one complete pair; one has none. This lower pair coverage is expected; a valid single response does not imply a valid pair. Detailed per-question/split exclusion counts are in the aggregate report.

## All paired results and matched #54 rankings

| Arm | Q1 accuracy | Q2 accuracy | Q3 accuracy | Q4 accuracy | Macro accuracy (95% CI) | Macro Brier (95% CI) | Ties |
|---|---:|---:|---:|---:|---|---|---:|
| length_duration_only | 0.286 | 0.795 | 0.734 | 0.048 | 0.466 [0.417, 0.518] | 0.407 [0.379, 0.437] | 0 |
| neutral | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 [0.500, 0.500] | 0.250 [0.250, 0.250] | 192 |
| q54/catboost/centered_fusion | 0.429 | 0.773 | 0.703 | 0.119 | 0.506 [0.440, 0.569] | 0.327 [0.302, 0.354] | 0 |
| q54/catboost/full_fusion | 0.167 | 0.659 | 0.703 | 0.143 | 0.418 [0.364, 0.476] | 0.412 [0.378, 0.447] | 0 |
| q54/catboost/restricted_fusion | 0.476 | 0.568 | 0.703 | 0.214 | 0.490 [0.424, 0.558] | 0.317 [0.290, 0.347] | 0 |
| q54/catboost/restricted_text | 0.571 | 0.455 | 0.734 | 0.214 | 0.494 [0.416, 0.566] | 0.323 [0.288, 0.357] | 0 |
| q54/catboost/restricted_voice | 0.548 | 0.591 | 0.641 | 0.238 | 0.504 [0.434, 0.569] | 0.278 [0.263, 0.294] | 0 |
| q54/forest/centered_fusion | 0.452 | 0.727 | 0.766 | 0.143 | 0.522 [0.461, 0.587] | 0.316 [0.288, 0.344] | 0 |
| q54/forest/full_fusion | 0.167 | 0.727 | 0.781 | 0.095 | 0.443 [0.388, 0.496] | 0.404 [0.370, 0.437] | 0 |
| q54/forest/restricted_fusion | 0.571 | 0.545 | 0.719 | 0.214 | 0.512 [0.442, 0.589] | 0.298 [0.273, 0.321] | 0 |
| q54/forest/restricted_text | 0.571 | 0.477 | 0.672 | 0.214 | 0.484 [0.412, 0.553] | 0.310 [0.280, 0.339] | 0 |
| q54/forest/restricted_voice | 0.690 | 0.591 | 0.734 | 0.238 | 0.563 [0.491, 0.637] | 0.275 [0.259, 0.291] | 0 |
| q54/logistic/centered_fusion | 0.429 | 0.682 | 0.672 | 0.167 | 0.487 [0.416, 0.556] | 0.315 [0.286, 0.347] | 0 |
| q54/logistic/full_fusion | 0.143 | 0.705 | 0.641 | 0.095 | 0.396 [0.338, 0.443] | 0.340 [0.321, 0.361] | 0 |
| q54/logistic/restricted_fusion | 0.571 | 0.682 | 0.719 | 0.143 | 0.529 [0.452, 0.601] | 0.303 [0.278, 0.329] | 0 |
| q54/logistic/restricted_text | 0.643 | 0.614 | 0.656 | 0.167 | 0.520 [0.453, 0.581] | 0.307 [0.284, 0.330] | 0 |
| q54/logistic/restricted_voice | 0.667 | 0.636 | 0.719 | 0.190 | 0.553 [0.486, 0.618] | 0.268 [0.250, 0.286] | 0 |
| q54/neutral | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 [0.500, 0.500] | 0.250 [0.250, 0.250] | 192 |
| random_coin | 0.405 | 0.614 | 0.531 | 0.452 | 0.501 [0.435, 0.568] | 0.499 [0.432, 0.565] | 0 |
| restricted_fusion | 0.500 | 0.659 | 0.641 | 0.262 | 0.515 [0.446, 0.584] | 0.298 [0.265, 0.335] | 0 |
| restricted_text | 0.690 | 0.614 | 0.625 | 0.190 | 0.530 [0.467, 0.587] | 0.291 [0.272, 0.311] | 0 |
| restricted_voice | 0.548 | 0.614 | 0.578 | 0.381 | 0.530 [0.453, 0.601] | 0.273 [0.244, 0.304] | 0 |
| shuffled_fusion | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 [0.462, 0.538] | 0.262 [0.248, 0.276] | 150 |

**Interpretation.** Neither restricted modality, fusion, length-only, nor the shuffle control has a 95% macro accuracy interval excluding 0.5. All substantive arms have worse **macro** Brier loss than neutral 0.25. Individual question/arm cells can beat 0.25; 39 non-neutral fold-level Brier values do. Restricted voice improves Q4 from the matched #54 logistic rank 0.190 to 0.381, yet remains below 0.5; its paired macro delta confidence interval includes zero. For text and fusion, the paired macro delta against the corresponding #54 logistic ranking also includes zero. Length/duration-only is especially unstable (Q4 0.048); the previous directional reversal remains a plausible confound. The #54 forest restricted voice rank (0.563 macro) is not reliably above chance either. No classifier, feature selection, or promotion was chosen after these scores.

Full per-question accuracy/Brier CIs, paired macro deltas, support and diagnostics are in `metrics.aggregate.csv` and `report.aggregate.json`. A separate implementation audited all 92 fold/arm accuracy and Brier values, all 92 per-question and 23 macro speaker-block intervals to 1e-12 against the original #53 key and frozen pair manifest. The independently implemented `audit.py` reproduces these checks with the private inputs and emits only aggregate verification counts.

## Reproduce privately

Python 3.12.16 / NumPy 2.3.5 / scikit-learn 1.8.0 / SciPy 1.17.0. Use the existing private #53 feature-pilot/evidence archives and #54 diagnostic forecast. The original inputs are pinned to #53 commit [`0165d30c`](https://github.com/ILayZ/VeritasLab/commit/0165d30c0e0d776ed21680f95677572be798658e) and #54 commit [`4f350043`](https://github.com/ILayZ/VeritasLab/commit/4f350043f98813d21c434cc8e8c8611245730eec) in the immutable protocol, not to the evolving branch heads or develop. These commits originally lived on open PRs; neither codebase is an import dependency. Inspect those exact Git objects when auditing public provenance, rather than assuming a later merge preserves their bytes. The original source tables, split hashes, case-key hash and #54 forecast hash in `protocol.json` are enforced by preparation/inference, so source data can be verified without merging those PRs.

From the repository root, with fresh writable output paths:

```bash
export PYTHONPATH=. OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
python experiments/i3d/pair-01/prepare.py /private/source-v2/MultimodalDataset_Full.csv /private/blind /private/key /private/pairs
python experiments/i3d/pair-01/run.py infer /private/pairs /private/q54-predictions.json /private/predictions.json
python experiments/i3d/pair-01/run.py score /private/pairs /private/pairs/test-pair-key.json /private/predictions.json /private/report.json
python -m unittest discover -s tests -v
```

Private preparation, inference and scoring were repeated byte-identically. The hardened scorer also reproduced the exact earlier report after rejecting missing arms/support. Prediction SHA-256 `5e218a12a9960d9a4d64ab9a058f2a8a1bd849fc58967fb032a9e3c498f0cfd3`.

There are **two distinct byte-level aggregate receipts** for the same parsed report, preserved unchanged because downstream archives pin both:

| File/serialization | Bytes | SHA-256 |
|---|---:|---|
| Committed `report.aggregate.json`, minified | 51,977 | `a9c644983be2a40c39a174750b7aabc45851b619f80d3eaec9f00897852b109c` |
| Private scorer output `report.json`, sorted keys, indent=2 and trailing newline | 86,092 | `5574aace1b4fabd25e56e62cb22e5b1651abfb33437728a5bdb3fc25cc931bb9` |

`run.py score` reproduces the second serialization, not the committed file's bytes. To verify both receipts from the public repo and independently check the private forecasts without refitting:

```bash
python experiments/i3d/pair-01/audit.py
# Unpack the original private I3D-v2 evidence-key archive and PAIR-01
# diagnostic archive locally, verifying their SHA256SUMS first.
python experiments/i3d/pair-01/audit.py \
  --original-key /private/key/test-key.json \
  --manifest /private/pair-diagnostic/paired/manifest.json \
  --predictions /private/pair-diagnostic/predictions.json
sha256sum /private/report.json
```

The audit reconstructs A/B ordering and labels by joining the frozen pair
manifest to the **original #53 528-case test key**, not the separate derived
pair scoring key. It checks support, coverage of 65/66 speakers, all 92
question/arm and 23 macro point estimates and bootstrap intervals (including
paired macro deltas) to absolute tolerance 1e-12. Neither command exports
case-level evidence. Reproducing numerical intervals or the independent audit
requires these authorized private inputs and the pinned NumPy version;
the public-only command verifies serialization/provenance, not the underlying
speaker-level computation.

CI tests exercise public and synthetic fixtures, no private inputs. The numerical fit and shuffle test runs locally and is skipped in stdlib-only hosted CI. Case-level predictions, pair IDs, private row data and scoring key are not in GitHub.
