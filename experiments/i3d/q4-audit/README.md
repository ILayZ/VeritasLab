# I3D Q4 reversal audit (SCI-01 / #69)

**Retrospective scientific diagnostic, not a new experiment or a validated detector.** Condition 1/0 means the publisher's assigned deceptive/truthful narrative task, not independently established factuality or intent. We froze the diagnostic [plan before calculating results](https://github.com/ILayZ/VeritasLab/issues/69#issuecomment-8042523984); `protocol.json` SHA-256 `eb161529fe149c363af60394586440d860999f60883736ced53e084678b597e8`. All results from previously exposed test speakers are explicitly descriptive. No predictions inverted, thresholds selected, new models fitted, or test data sent externally.

## Integrity and design

All seven [I3D v2 source tables](https://doi.org/10.5281/zenodo.24387696) match the publisher MD5 values and previously archived SHA-256 values. One-to-one filename join and exact participant/side/question/label fields hold for 1,568 cases across 196 participants, eight cases each, one per assigned condition per question (784 planned pairs). All 127 frozen non-nuisance features have an independent feature-table cross-check against the Full table (numerical tolerance rtol 1e-10 / atol 1e-12); additional shared duration/quality features verified. Across the six genuinely distinct other tables this checks 227,360 numeric values and 37,632 participant/side/question/label values. Source filename prefixes agree exactly with labels (LIE_=1/TRUTH_=0); this confirms source annotation semantics, not whether any person actually lied. HMAC-join all 1,568 exact source rows to private #53 partitions/labels, independently reconstruct the original speaker-side stratified split (100 fit/30 cal/66 test), exact features and eligibility, and independently verify every #62 pair ID/A-B ordering/reference support/key (784 pairs; original #53 test key and #62 scoring key agree on A-condition). All 508 earlier #54 fit-only direction/sign-test cells and 127 consistency/significance flags independently match within 1e-12. Verify earlier original-model calibration receipt: all eight slopes positive. No historical study bytes changed.

The source metadata records 151 side A and 45 side B participants, one side per person, question IDs Q1–Q4, but no recording timestamp/sequence or prompt-text field. The [research team's recruitment recording description](https://sites.google.com/unmuhjember.ac.id/timhd-dataset/pengambilan-gambar) describes a roughly 20-minute procedure involving viewing and recounting a video truthfully and viewing and recounting a video falsely; [team page](https://sites.google.com/unmuhjember.ac.id/timhd-dataset/tim-peneliti) identifies the researchers. That is a general protocol description, not proof of actual individual recording chronology, exact prompt text, clips, counterbalancing adherence, or the semantic distinction between Q4 and the other questions. The publisher describes the A/B presentation-order design, but the raw recordings, exact four prompts/stimulus mapping and chronological log are still unavailable; do not infer them from CSV row order, filenames, or pair A/B randomization (which is an independent analysis construction). See #56/#57 for the still-open design/landmark inquiry.

## What accounts for Q4?

Exact scoring of the frozen #62 pair forecasts against the original evidence join yields:

| Held question | Correct / valid (planned 66 each) | Accuracy | Brier | Calibration slope |
|---|---:|---:|---:|---:|
| Q1 | 12 / 42 | 28.6% | .4048 | +.9487 |
| Q2 | 35 / 44 | 79.5% | .2273 | +.4592 |
| Q3 | 47 / 64 | 73.4% | .2101 | +.8715 |
| Q4 | **2 / 42** | **4.8%** | **.7861** | **+.8867** |

Q4 has 40 incorrect and zero ties; side A 0/32, side B 2/10. Fixed original strict threshold with half credit for ties at tolerance 1e-12. The frozen archive stores calibrated probabilities and calibration diagnostics, not raw pre-Platt length-arm logits/weights; no refit was attempted. Positive calibration slope cannot reverse rank, so this is not a negative-calibration or label-order bug.

Primary fit-only supported pairs (condition 1 minus condition 0):

| Question | Complete fit pairs | Indonesian word-count mean [95% CI] | Word-count median | Raw audio-duration median, seconds |
|---|---:|---:|---:|---:|
| Q1 | 63 | −24.30 [−29.23,−20.03] | −20 | −14.968 |
| Q2 | 84 | −5.19 [−7.38,−2.99] | −4 | −1.668 |
| Q3 | 98 | −5.42 [−7.07,−3.89] | −4 | −2.249 |
| Q4 | 76 | +14.78 [+11.52,+18.11] | +13 | +13.444 |

The exact held-Q4 length-arm fit reference support is 63/84/96 Q1–Q3; their respective word-count medians remain −20/−4/−4, raw audio duration −14.968/−1.668/−2.330s. On exposed test Q4's original 42 pairs those deltas are +15 words and +13.700s (direction fraction .905/.952 respectively). All seven length features' distributions on the actual held-Q4 reference support in fit, calibration and exposed test appear in `aggregate/length-held-q4-support.aggregate.csv`. These reversals are directly compatible with a length-related predictor trained on earlier questions systematically choosing the wrong condition at Q4. The archive alone does not identify a causal contribution of each model coefficient.

The all-source sensitivity **before exclusions** independently shows the same reversal in both A/B strata. Across all participants, median word-count Q1→Q4 shifts −22→+16 (A) and −24→+14 (B); raw duration −16.880→+13.881s (A), −17.804→+13.769s (B). On Q4, positive duration difference fraction including half ties is .977/.933 (A/B). This rules out a reversal caused solely by the frozen complete-case gate or aggregation across those two observed sides; it does not rule out differing stimulus semantics, instructions, memory/cognitive demand, actual order or other unobserved design factors.

## All-feature paired effects and question×condition

For each of 127 selected features, plus the raw duration nuisance measurement (descriptive only), the CSVs report raw mean/median/sample SD, standardized paired mean difference d_z, positive-minus-negative direction probability (positive count plus half ties divided by valid pairs), positive/negative/tie counts and two-sided exact sign p with Bonferroni across 127×4. Each summary has percentile 95% participant-block intervals: one multinomial participant resample with 1,000 draws, fixed seed 69, same weights across all questions/features/support within fit or test. Undefined zero-SD standardized effects and all undefined bootstrap draws remain blank; valid d_z draw counts reported. Point and interval magnitudes in natural feature units and standardized units are separate. The direction consistency file uses strict direction-frequency threshold .5 and separately raw mean sign.

Within-participant interaction diagnostics operate only when **all four questions** have available pairs. For each feature we calculate fixed Q4 minus mean(Q1–Q3) difference-of-differences, its bootstrap intervals, two-sided exact sign test on nonzero contrasts, and tie-corrected Friedman repeated-measures diagnostic comparing the four paired differences. Bonferroni adjusts the two families jointly across 127×2. Friedman p is asymptotic and tests heterogeneity of paired differences (not a causal model). All listed counts use adjusted p < .05; the 128th raw duration feature gets intervals but no multiple-testing significance p. All-source analyses are sensitivity only; test results descriptive, not selection evidence.

| Cohort / support | Per-question complete pairs | 4-question complete participants | Consistent direction across all Q | Q4 reverses direction versus all Q1–3 | Consistent AND significant all Q | Significant Q4 contrast | Significant Friedman |
|---|---|---:|---:|---:|---:|---:|---:|
| **Fit eligible (primary)** | 63/84/98/76 | 47 | 13 | 69 | 0 | 19 | 42 |
| Fit all source (sensitivity) | 100/100/100/100 | 100 | 7 | 81 | 0 | 66 | 84 |
| Exposed test eligible (descriptive) | 42/44/64/42 | 26 | 5 | 73 | 0 | 13 | 21 |
| Exposed test all source (descriptive) | 66/66/66/66 | 66 | 1 | 82 | 0 | 70 | 83 |

Five fit-eligible features show significant sign imbalance across every question, but none retains the same direction. Raw mean signs likewise reverse for 80/127 primary features. Among the 47 four-question-complete primary fit participants, word-count Q4-vs-Q1–3 contrast is +27.383 words [21.715,33.514], d_z 1.281 [1.010,1.730], adjusted sign p = 4.08e-9; pause speech duration +15.502s [12.659,18.762], and raw audio duration +23.489s [19.123,28.356] (descriptive). Before selection, fit all-source word-count contrast is +26.847 words and audio duration +22.162s; exposed-test eligible word-count contrast +39.756 (descriptive, n=26). The consistency/reversal counts describe highly correlated measured features and should not be read as independent predictors or evidence of any universal phenomenon. In all-source sensitivity, retained cross-speaker duplicates can weaken independence beyond participant-block resampling; CIs do not account for shared stimuli/events. Even the eligible cohort may not represent independent real-world encounters. No feature selection or performance prediction follows from these statistics.

## Exclusion and missing-partner asymmetry

Independent reconstruction reproduces all 169 cross-speaker exactly normalized transcript duplicates and 14 duplicate selected-feature fingerprints (183 excluded rows; no overlap or extra qualification reason). These are retrospective eligibility decisions, not proven independent quality failures; all source observations remain planned. In the following table, 'positive only' means condition 1 ineligible while condition 0 eligible, and vice versa.

| Split | Q | Planned pairs | Complete | Positive only missing | Negative only missing | Both missing |
|---|---:|---:|---:|---:|---:|---:|
| Fit | 1 | 100 | 63 | 35 | 1 | 1 |
| Fit | 2 | 100 | 84 | 10 | 3 | 3 |
| Fit | 3 | 100 | 98 | 1 | 0 | 1 |
| Fit | 4 | 100 | 76 | 0 | 23 | 1 |
| Cal | 1 | 30 | 18 | 12 | 0 | 0 |
| Cal | 2 | 30 | 23 | 6 | 1 | 0 |
| Cal | 3 | 30 | 29 | 1 | 0 | 0 |
| Cal | 4 | 30 | 27 | 0 | 3 | 0 |
| Exposed test | 1 | 66 | 42 | 24 | 0 | 0 |
| Exposed test | 2 | 66 | 44 | 15 | 4 | 3 |
| Exposed test | 3 | 66 | 64 | 0 | 2 | 0 |
| Exposed test | 4 | 66 | 42 | 0 | 24 | 0 |

All split/question/side retention counts, reason counts and missingness difference are in `aggregate/report.aggregate.json`. Complete-pair gating changes the primary fit direction sign class in 6/8/5/11 of the 127 features across Q1–Q4 versus all-source; largest absolute direction shift 0.115 on Q4. Exposed-test sign class changes 6/14/3/12, max 0.143 on Q4. Attrition is clearly related to the instructed condition and question despite the label-independent exclusion algorithm; selection bias **cannot** be ruled out. The Q4 reversal predates the complete-case selection gate, including both observed sides. Missingness is not random by virtue of the algorithm; all-source sensitivity uses duplicate-contaminated cases and does not rehabilitate them as evaluation evidence. Side-level length summaries suppress both strata's numeric statistics whenever either has fewer than five observations; planned/support counts remain aggregate. See `aggregate/length-by-side.aggregate.csv`.

## Reproduce

Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0; CPU, no paid calls. Existing privately preserved #53 source and blind partitions, #53 evidence key, #62 pair manifest/key and frozen predictions are required; they must never be copied into GitHub. From repository root with exactly these pinned dependencies, run:

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/i3d/q4-audit/analysis.py /private/source-v2 /private/blind /private/original-key /private/paired /private/pair-predictions.json /private/new-audit
diff -r experiments/i3d/q4-audit/aggregate /private/new-audit
sha256sum -c experiments/i3d/q4-audit/SHA256SUMS
python -m unittest discover -s tests -p test_i3d_q4_audit.py -v
```

All calculations use full floating precision, CSV presentation rounds to 12 significant digits. The report pins the exact inputs, preregistered protocol and aggregate CSV bytes. Public CI checks aggregate provenance/counts and synthetic stdlib logic without private files; numerical fixture tests run locally with NumPy (skipped on dependency-free hosted CI). Reproduction is owner-local, not an independent public inference claim. The audit never creates model predictions or trains models, and no raw rows, transcripts, identities, individual case labels or predictions are in its public outputs. Strict real-media #52 remains 0 eligible and open. No new emails, paid calls or data agreements.

**Conclusion:** the principal supported finding is widespread, systematic, question-dependent reversal of derived indicators under this source's controlled tasks. Label/feature/pair misalignment and inverse calibration are not explanations of the archived failure on the verified metadata. Both side and attrition sensitivity show the reversal exists beyond a single pooled complete-case subset. Its underlying semantic, order or stimulus mechanism remains unresolved without primary prompt and recording evidence. Do not optimize against exposed tests or treat these results as proof of deceptive intent.
