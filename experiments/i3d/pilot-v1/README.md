# I3D v2 controlled-task feature pilot: 66 unseen participants
**Exploratory result; strict ACQ-07 (#52) still blocked.** This is an offline speaker-disjoint comparison using author-published derived features and assigned truthful/deceptive narrative conditions. It is not spontaneous factuality, evidence of individual intent, a clinical or screening tool, or independently raw-video-verified deception detection.

Source: Rahayu, Y. D., Fatichah, C., Yuniarti, A., Probowati, Y., & Kusnanti, E. A. (2026), [Indonesian Deception Detection Dataset of Video-Based Testimonial with Personality Assessment Across Six Ethnic Groups, v2](https://doi.org/10.5281/zenodo.24387696), CC BY 4.0. [Author code](https://github.com/yenidwirahayu/Indonesian-Deception-Detection-Dataset). The release description reports 196 participants, eight controlled narratives per person, standardized stimuli, and independent transcript reliability assessment on 10% (not independent deception-label verification). Latest seven-file listing verified in browser; no landmark file is present in v2. The older [v1](https://doi.org/10.5281/zenodo.17421590) advertises 18 GB landmarks and both versions concern the same people; the large download did not complete and was not used. No raw audio/video acquired from this source, and the newer record specifies DUA for access to such recordings. The names of facial regions in author extraction code and alternate-crop normalization would need separate measurement validation before interpreting movement. The dataset contains quasi-identifiers and label-bearing filenames, so raw tables, transcripts, feature rows, predictions, and keys remain private.

## Structural validation and freeze
All seven v2 CSV publisher MD5 values matched; SHA-256 digests in aggregate report. All seven have 1,568 unique clip keys; all participant/side/question/label joins and common selected numeric columns match. 196 distinct participant IDs, no casefold aliases, each eight conditions (4 positive and 4 negative across four questions), all audio SNR >=20 and nonempty transcripts. Author-reported counts and column schema differ slightly from actual; Full is 158 columns (not 151), Audio 111 (not 104), Publication 31 (not 24), Indonesian 23 (not 16), English 18 (not 11), Pause 27 (not 20), Number 17 (not 10), due to extra metadata fields. No identity or demographic attributes in primary features.

Stratified by presentation-side A/B and hashed participant IDs: 100 fit, 30 calibration, 66 test. 169 exact normalized cross-speaker transcript duplicate rows and 14 duplicate selected-feature fingerprints quarantined, with planned rows retained for coverage. Fit 715/800 rows from 99/100 speakers, calibration 217/240 from 30/30, test 453/528 from all 66; Q4 challenge 108/132 from all 66. No shared IDs or speaker IDs by construction. Shared stimuli prevent claims of event-disjoint independence. Identity assignment relies on author IDs; no real person reidentification. Positive = assigned deceptive narrative condition, no inference about personal truth or intent. StandardScaler leaves fit-constant columns at zero rather than explicitly deleting them. Frozen numerical text features, 94 acoustic and 17 pause features, no raw text, label, title, source filename, demographics, identity, side, quality or question in main model. Diagnostic nuisance only uses side, question, audio duration/SNR/quality. Pause durations are explicit speech measures and may still be affected by recording task.

Pre-inference registration [#52 comment](https://github.com/ILayZ/VeritasLab/issues/52#issuecomment-8035142911), [amended duplicate guard and blind/key hashes](https://github.com/ILayZ/VeritasLab/issues/52#issuecomment-8035189356), [prediction freeze](https://github.com/ILayZ/VeritasLab/issues/52#issuecomment-8035202375). Test key separated from blind prediction entry point; no private rows here. Public source means this is held-out for the newly fitted model, not an independently sequestered challenge. No retuning occurred after scores. Fit-only scaler and fixed logistic regression with separate frozen calibration model. Same supported rows for all arms; neutral .5 abstains. Paired 1000 speaker-cluster resamples, 95% intervals. No individual outputs.

## Results

All-question test, n=528 planned, 453 valid (85.8% coverage, all 66 speakers). AUC intervals are paired versus the fixed neutral 0.5 AUC control plus 0.5. Precision conditional on flagged, recall and false-positive rate include all planned labels.

| Arm | AUC (95% speaker CI) | Brier | Precision | Recall | FPR |
|---|---:|---:|---:|---:|---:|
| Neutral | .500 | .250 | undefined | .000 | .000 |
| Text | .632 [.585,.679] | .2397 | .609 | .496 | .318 |
| Voice | .625 [.574,.677] | .2485 | .400 | .008 | .011 |
| Text + voice | .618 [.568,.674] | .2450 | .621 | .205 | .125 |
| Nuisance only | .624 [.592,.661] | .2436 | .403 | .095 | .140 |

Fusion minus text AUC −.0139, 95% interval [−.0559,+.0303]. Fusion minus nuisance AUC −.0065 [−.0607,+.0478]. No demonstrated fusion improvement. Text-alone performs somewhat above neutral on this fixed controlled cohort, but nuisance-only is comparable. Both presentation sides separately show similar ranking (different sample sizes). No claim of useful accuracy.

**Question shift:** fixed question 4 only, fit/calibrate cases from questions 1–3 on disjoint people. 132 planned, 108 supported, 66 speakers. The verified frozen training/calibration support on Q1–Q3 is 540/600 fit rows (99/100 speakers) and 160/180 calibration rows (30/30 speakers). AUC: text .113, voice .137, fusion .120 (95% [.057,.194]), nuisance .085, neutral .500. Fusion Brier .4178 versus neutral .25. No threshold re-selection or reversal attempted. Post-score descriptive diagnostic over the source (not used to fit or select models): median assigned-positive minus assigned-negative Indonesian word count across paired participants by question is −23, −4, −5, +15; duration difference seconds −17.161, −1.825, −2.474, +13.825; pause ratio difference +.220, +.076, +.049, −.112. This is compatible with a task-specific reversal, not evidence that these measurements identify lying. Question holdout is not independently verified event-disjoint. Generalization failure and nuisance confounding argue against advancing to operational use.

## Archive integrity and post-review receipt

The original preregistered runner is preserved byte-for-byte as `run_frozen.py` (SHA-256 `76c2dd64ba7c3313e2c5cf6d6ea03400f86996feea57870b2b1d175ce120b957`) and `report.aggregate.json` remains unchanged (SHA-256 `3c4d7572ddc2acc3ca85a4a5febac2f766c61a8cc531c391aa266612f195ec65`). Do not use the historical runner to prepare new partitions: it created the HMAC key with the process default file permissions, albeit inside a private directory. The current `run.py` creates that key exclusively with owner-only permissions (POSIX mode `0600`), preserves the original model and metric calculation, and now includes metric definitions and fit/calibration support in freshly scored reports.

The supplemental `report.metadata.json` ties the frozen aggregate to byte-verified private prepared partitions and gives the exact planned-label denominators and training/calibration counts. No historical metrics or private rows are changed or exposed. Owners with the original prepared partitions can regenerate the receipt, without running model inference or accessing the test answer key:

```sh
python -m veritaslab.i3d_pilot_receipt experiments/i3d/pilot-v1/report.aggregate.json /private/original-blind > /private/report.metadata.json
cmp experiments/i3d/pilot-v1/report.metadata.json /private/report.metadata.json
```

The public tests pin the historical artifact bytes, protocol constants and aggregate receipt, verify exclusive key creation, reject split leakage and modified prepared inputs, and exercise the planned-label denominator convention. The owner-local numerical replay requires the private artifacts and is not a public CI claim.

## Follow-up calibration-sign audit

A post-review owner-local replay of the exact archived blind partitions under the original pinned Python/numerical dependencies reproduced the historical prediction SHA-256 `7ba0a876f39cea7350533ff1fcf0fc6edab4da5f428db0dcae4bdd73e7506da0` byte-for-byte, both with the original runner and with instrumentation that records only the fitted one-column calibration coefficients. All eight fitted slopes were positive:

| Mode | Text | Voice | Text + voice | Nuisance only |
|---|---:|---:|---:|---:|
| All questions | .639872 | .044266 | .129731 | .430670 |
| Held Q4 | .729173 | .223623 | .239130 | .709563 |

Thus negative calibration slopes cannot explain the original held-Q4 rank reversal; the historical predictions and scores are unchanged. `report.calibration-audit.json` binds the full-precision aggregate coefficients to the original archive, original runner, frozen input and prediction digests and original dependency versions. The audit never receives the test evidence key, and does not change model selection or score the test set. Owners can reproduce it without disclosing any private rows:

```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/i3d/pilot-v1/calibration_audit.py /private/original-blind > /private/report.calibration-audit.json
cmp experiments/i3d/pilot-v1/report.calibration-audit.json /private/report.calibration-audit.json
```

As a prospective safety guard only, the current `run.py` rejects nonfinite calibration coefficients, and if a future fitted slope is negative, emits the protocol's existing neutral probability 0.5 for all otherwise-eligible cases in that arm (abstention, not recalibration to prevalence and not score inversion). Ineligible cases still yield null. A positive or zero slope retains its original Platt probabilities, which cannot reverse ranking. Future inference writes a separate `<predictions filename>.calibration.json` with slope/guard diagnostics and the corresponding blind-input and prediction digests. The guarded runner was also replayed on the exact archived inputs: because there were no negative slopes, it reproduced the original predictions byte-for-byte. This is a retrospective implementation check, not a new experiment or a change to the original preregistration.

## Reproduction
Exact runtime Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0, SciPy 1.17.0; offline CPU; no paid services. Obtain only permitted v2 tables from the DOI and keep outside Git. Run from repository root with these dependencies installed:

```sh
export PYTHONPATH="$PWD" OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1
python experiments/i3d/pilot-v1/run.py prepare /private/v2-tables /private/new-blind /private/new-key
python experiments/i3d/pilot-v1/run.py infer /private/new-blind /private/new-predictions.json
# After freezing the prediction hash, score once:
python experiments/i3d/pilot-v1/run.py score /private/new-blind /private/new-key /private/new-predictions.json /private/new-report.json
```

Preparation uses a fresh random HMAC key but deterministic participant split. Private original prepared partitions are preserved separately from the evidence key, so exact inference replay on those partitions produces byte-identical predictions (SHA-256 7ba0a876f39cea7350533ff1fcf0fc6edab4da5f428db0dcae4bdd73e7506da0). Fresh HMACs change case IDs and ordering, so report hashes and last bits may differ in new preparation. The aggregate report is the actual frozen run, not synthetic. Strict #52 status is still blocked: no independently aligned raw text+voice+face cases, no 50-speaker compatible endpoint with event disjointness. Acquisition continues separately.
