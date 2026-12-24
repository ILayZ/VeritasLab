# EVAL-03 frozen protocol v1 — synthetic diagnostic only

Catalog scope remains 14 hypothesis IDs from 7 of 48 episode commentaries (1 attempted but unavailable; 40 unreviewed), with **zero independently validated deception rules**. The evidence matrix covers all 14 cataloged techniques, not the entire series. Issue #28 remains open for further commentary coverage.

## Scope and dependencies

This version implements the comparison plumbing for #35; the experiment on independently validated real interviews is **blocked**, not completed. No footage requested or committed, no external model calls, no licenses or agreements signed. Do not select or train a real model on the known Holmes targets. No real holdout inference. See [external corpus screening](../external-screen/README.md) for metadata-only quarantine (#3). Existing Holmes common support was 154/156 WSJ and 120/273 CNBC; low resolution, editing and alignment loss motivate reporting both matched and standalone coverage. No historical target was used in this fixture.

The catalog (#28, PR #37 commit `d079b1c5d133c484a2b6f037181e4a413f0a2440`) and evidence matrix (#29, PR #41 commit `5dbc57a911e9a24b68be8ec58042069e9bb2368a`) distinguish movement evidence from emotion or veracity. Only EK-MICRO (short supported movement rate) and EK-HEAD-SPEECH (aligned detector disagreement fraction) operationalized here; no assumed directional effects. The adapter contract is prospective: counts from #33 temporal event extractor and #34 cross-channel detector must pass actual source, speaker, timing, cut and tracking review, preserving the denominator and unresolved windows. **Detector outputs**, not independently reviewed target annotations, enter model features. Held-out labels cannot supply any feature, including the disagreement fraction. Static AU features require a numeric, reviewed AU measurement source (not inferred equivalent to blendshapes). No real AUs extracted here. Unimplemented/excluded cue IDs remain absent, not zero-filled. Dependency evidence reviewed: #33 PR #43 head `cf44c484b4854674f4400ea9ef55e045cef48e20` reports authorized Holmes stress frames (35 WSJ/36 CNBC) and downsampling error only, not event detection accuracy; #34 PR #38 head `f5c02e0cdd812c32b0177a2df851ad48ba4bfba3` reports 67 first-token yes/no candidates, 17 same-speaker head overlaps, 16 within annotated game rounds, and **zero** independently reviewed/synchronized/pre-reveal verified examples. These counts do not enter any score.

#30 MU3D and #31 Box of Lies live intake/labels remain independently gated, and #32 scripted narrative labels cannot be mixed into real trials. #36 can reuse `fit_model`, `predict_model`, `endpoint_score` and `endpoint_paired_intervals` with separately frozen compatible fixtures. These helpers reject non-synthetic IDs. Warm-start transfer must separately freeze real-fit-only scaling, calibration, actual initialization and budget rather than silently pool the domains. This PR does not merge dependencies or require their runtime changes: it defines an explicit numeric adapter contract and tests it on synthetic controls only.

## Design

`protocol.json` freezes the code-specified seven arms, candidate features, fixed optimizer budget, calibration, thresholds, quality availability, and paired contrast; the configuration was specified before running the planted-signal fixture. It is not a timestamped prospective registration on real data. Every learned arm uses the same matched fit IDs and same disjoint calibration IDs per corpus/endpoint, with training-only standardization, 300 fixed optimization steps in each stage, no search or retries, and a disjoint test set. Different arm dimension implies different parameter count, not equal parameter count. A is a deliberately untrained neutral comparator. No quality, source ID, label, clock or coverage flag enters the feature vectors. All motion/voice candidates are numerical observations, not deception rules. Missing required channel means no probability; a measured zero is different from unavailable. A calibrated probability exactly 0.5 abstains. Positive class depends on the named endpoint: unsupported claim, instructed false statement, evasive answer or observable mismatch; no pooling across endpoints. Decision coverage excludes abstention; valid probability coverage includes it. All eligible recall includes abstentions and unavailable predictions in the positive denominator. Matched arm scores use identical test IDs; standalone scores apply the same fitted model to all eligible test IDs where its required features exist. Paired speaker-cluster 95% percentile intervals (500 resamples, seed 35) describe frozen synthetic forecasts; no real inference/generalization.

| Arm | Features |
|---|---|
| A | 0.5 neutral |
| B | Static AU numeric means |
| C | Two show-derived *observable detector* features |
| D | Text, voice and static AU standard features |
| E | D plus C |
| T | Text only |
| T+V | Text + voice |

A numerical input safety ceiling of `abs(value) <= 1e100` is applied before vector construction and channel validation, including the two non-unit features and generic synthetic fit/predict helpers. The event-rate adapter rejects rates outside this ceiling. This is a conservative computational safeguard against aggregate overflow and pre-clipping arithmetic overflow, not a physiological measurement limit or validation of a real detector. Measured values outside the unit interval retain their existing nonnegative constraints (unit features remain in [0,1]). The frozen protocol, fixture and results are unchanged.

## Synthetic run

224 total generated cases, 56 per endpoint, grouped by distinct synthetic speaker/event/source. Per endpoint: 20/24 matched fit, 12/16 calibration, 12/16 test; no cross-group or cross-domain training. Opaque synthetic identifiers use ASCII alphanumeric segments separated by single `_` or `-` after the exact `SYNTHETIC_` prefix; whitespace, controls and casefold aliases are rejected before split grouping. 448 test prediction rows (16 × 7 × 4). Synthetic quality failures create deliberate missing channels. Numeric label-associated signals are planted; values cannot establish real detection or transfer performance.

| Endpoint | Matched D Brier | Matched E Brier | E−D (paired) |
|---|---:|---:|---:|
| Evasion | 0.000020 | 0.000063 | +0.000043 |
| Factual support | 0.001160 | 0.000110 | −0.001050 |
| Instructed deception | 0.000095 | 0.000011 | −0.000084 |
| Observable mismatch | 0.006736 | 0.000297 | −0.006439 |

Matched learned-arm AUCs for D/E all 1.0, due to planted associations. Neutral Brier .25/AUC .5, zero decision coverage/recall, 100% probability validity on all four endpoints. Hybrid standalone valid probability coverage 75% and eligible recall 75%; D 87.5% for both. Thus added channels can hurt coverage even in artificially favorable data; no improvement claim. `results.json` archives metrics, ECE, paired interval summaries and input/forecast hashes. Full generated `report.json` includes matched raw/calibrated scores, per-source/channel/reason exclusion counts, reliability bins, model parameters and support. `predictions.jsonl` is regenerated, not stored; exact SHA in archived aggregate. The synthetic forecast hash reproduced byte-identically on the tested local runtime. Floating math can vary by platform; don't silently replace historical receipt with a new hash. Review correction: endpoint metrics now operate on native positive probabilities rather than their floating-point complements, protecting rank distinctions for tiny probabilities. All frozen inputs and forecast bytes/hashes stayed identical; the corrected aggregate changes 47 Brier-related scalars only (maximum absolute difference 6.94e-18). No model rerun or selection was performed for this numerical correction.

```sh
python -m veritaslab.eval03 --synthetic --output /tmp/eval03-replay
# output directory must not exist
cmp experiments/eval03/v1/protocol.json /tmp/eval03-replay/protocol.json
cmp experiments/eval03/v1/results.json /tmp/eval03-replay/results.json
sha256sum /tmp/eval03-replay/predictions.jsonl
python -m unittest discover -s tests -p test_eval03.py -v
python -m unittest discover -s tests -p test_external_corpus_screen.py -v
```

Important blockers: actual authorized recordings, independently verified complete question/answer and claim evidence, speaker/event/global split audit (not normalized-name screen alone), independently aligned detector features and reference labels, endpoint/corpus-specific frozen real protocol before outcome access, and independent review of candidate-to-feature adapters. Until then, real scoring, promotion, and assertive person-level conclusions remain out of scope.
