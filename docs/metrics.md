# Claim-level scoring and uncertainty (EVAL-02)

The target is the factual support of a **specific claim**, not intent, deception or a person’s character. `true=0` marks an unsupported/false claim in the evidence key, the positive class for flagging and ROC-AUC; `p_true` predicts claim truth, not honesty. False claims are flagged when `p_true < 0.5`; `p_true > 0.5` is a negative decision, and exactly `0.5` is an abstention.

## Run the offline scorer

From the repository root, after freezing JSONL predictions:

```sh
python -m veritaslab score predictions.jsonl \
  --compare reports/constant.jsonl --compare reports/negation.jsonl \
  --resamples 2000 --seed 0 --confidence 0.95
```

The caller must supply predictions for the same language and case set as the comparators. Negation is the fixed English-only baseline. Scoring never calls models. It reads the evidence key and speakers only at the scoring stage; do not send those fields to the inference backend. Predictions and baseline file hashes and the evidence-key hash are included. Duplicate or unknown IDs fail closed. Whitespace-only lines are ignored, including trailing blank lines; malformed JSON, non-object rows and rows without a valid ID fail closed with file and line information, since they cannot safely be attributed to an evidence case. Missing prediction rows and recorded failure rows (including objects with a known ID but missing/invalid probabilities) lower coverage, rather than disappearing from the denominator. The legacy `score(key, predictions)` Python API remains strict unless `allow_incomplete=True`.

- `n`: full number of evidence cases. `valid`: rows with finite real numeric `p_true` in `[0,1]` (excluding booleans; Python real scalar subclasses are accepted and normalized to native floats) and, if present, `status=valid`. `missing`: expected ID with no row. `invalid`: row present but malformed or failed as a forecast. These sum to `n`.
- `decided`: valid non-ties. `abstain`: valid `p_true=0.5`. `coverage=decided/n`; `valid_coverage=valid/n`. Report both.
- `brier`: mean squared probability error over valid forecasts, including ties. To expose missingness, `brier_bounds_all_cases` gives the best- and worst-case losses over all `n`, assigning each missing/invalid forecast an unknown loss bounded by 0 and 1. A conditional Brier is not sufficient to rank models with different coverage.
- `roc_auc`: probability ordering of false over true claims (equivalently order by `-p_true`), counting ties as half a win over valid forecasts. Undefined with no valid member of either class.
- `precision`: fraction of flags that are false claims, `TP/(TP+FP)`. `recall`: false claims flagged divided by all known false claims. `false_positive_rate`: true claims flagged divided by all known true claims. Ties/missing/invalid are not flags, and remain in recall/FPR denominators. `confusion_decided` only counts definitive binary decisions; its FN/TN omit non-decisions. `accuracy_decided` is conditional on a decision. A denominator of zero produces JSON `null`, never an invented zero.

## Cluster bootstrap

Use the evidence speaker IDs as clusters. Deterministic `random.Random(seed)` draws as many speaker blocks as there are distinct speakers, with replacement. Keep every case in each block (including failed predictions); repeated blocks contribute repeated cases. Report percentile intervals at the requested confidence level (linear interpolation) over defined replicates, with the number of defined replicates for each metric. If fewer than two clusters exist or fewer than two replicates are defined, intervals are `null`; probability-metric intervals are also `null` when fewer than two speakers have eligible forecasts. Point estimates are still reported. Fewer than two clusters, fewer than two clusters with eligible forecasts, or zero common valid forecasts in a paired comparison emit a RuntimeWarning (stderr in the CLI); the machine-readable report on stdout retains the same JSON schema.

For each comparator, use **one shared set of sampled speaker blocks** for both arms. Deltas are model minus baseline; negative Brier/FPR and positive AUC/precision/recall are favorable. Paired Brier/AUC deltas use common valid forecasts within the draw, not disjoint samples, and report common support and `probability_clusters`. Other deltas use the full sampled case universe (coverage, valid coverage, recall and FPR retain every sampled case; precision and decided accuracy retain their conditional denominators). Always inspect support and coverage alongside the deltas. A replicate containing only one valid class has undefined AUC, and a replicate with no flags has undefined precision. Such intervals are conditional on defined replicates, not guaranteed unconditional coverage.

There are only five speakers in the ten-case pilot; repeated speakers and events, public recognition and translated duplicates make this exploratory only. Intervals are not population inference or evidence that a model can detect deception. Do not mix the English and Russian paraphrases as independent examples, tune on this pilot, or claim statistical significance from these intervals.
