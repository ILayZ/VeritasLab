# I3D question-shift follow-up (exploratory)

**Not a fresh blind evaluation, and not a lie detector.** This is an analysis of
the author-assigned task condition using the derived features from the v2
[dataset](https://doi.org/10.5281/zenodo.24387696), not independent factual
verification or assessment of intent. It uses the exposed set of the earlier
pilot (#53) with the exact archived inputs and original subject split
(100 fit, 30 calibration, 66 test). No media, raw labels, identities,
transcripts, paid calls, or face predictors. Strict independent raw-media
eligibility for #52 is still zero.

## Fixed protocol and result

Four outer held questions, five frozen feature arms, three CPU classifiers
(60 fits); no tuning on held scores. The fit and calibration datasets contain
only the other three questions from disjoint speakers. Each outer test uses the
same 66 planned speakers, two planned cases per person. Exclusions inherited
from #53, with a common reference-support gate for all arms. The bound hashes,
fixed parameters, and pre-scoring choices are in `protocol.json`.

- **Full fusion:** prior 16 text + 111 voice features; no side, question ID,
  demographics, quality or SNR predictors.
- **Restricted text:** only lexical diversity (ID/EN), sentiment, subjectivity
  and number-word ratio. Character/word counts, numerical counts, binary
  presence cues and complexity removed. Diversity and ratios can still depend
  on length; restriction does not prove shortcut freedom.
- **Restricted voice:** 36 static MFCC/spectral mean/std summaries and the
  dimensionless pause ratio. No duration, speech/pause counts, rates,
  duration-based thresholds, temporal derivatives, or energy features.
  Static estimates depend on recording/speaker conditions and may depend on
  length; pause ratio itself can reverse direction across questions.
- **Restricted fusion:** the two whitelists combined, 42 features.
- **Centered fusion:** restricted fusion minus same-speaker median from other
  questions' eligible features, **never** their labels, the held question or
  the target row's own question. Fit/cal reference pools use two remaining
  questions; test uses three. This mismatch and the need for batch/unlabeled
  reference answers limit deployment. No claim that normalizing erases all
  participant cues.

Predictors and calibration are trained on the disjoint fit and calibration
participants only. Fit-only scaler; logistic Platt calibration with a
nonnegative-slope policy (if negative, use a constant calibration prevalence).
For raw positive-class probability `p`, the implementation computes
`p_clip = clip(p, 1e-6, 1 - 1e-6)`, then
`z = ln(p_clip / (1 - p_clip))` (range approximately ±13.81551).
The original `protocol.json` prose incorrectly said that log-odds were
clipped; `protocol.errata.json` records the corrected effective wording
and historical protocol hash. The original protocol bytes, predictions
and scores remain unchanged.
No negative slopes actually occurred. Thus raw and calibrated AUC agree in all
60 fits; the protocol does not invert a negative held-out ranking. Neutral
predicts 0.5. Confidence intervals jointly resample the same 66 participant
clusters across questions and compared arms (1,000 draws, seed 52); macro
means equally weight the four questions. Intervals are exploratory,
conditional on these questions, data and fixed fits, not adjusted for
multiple model comparisons. Coverage = decisions / all planned cases,
valid coverage = scored probabilities / all planned cases, recall and FPR
use all planned positive/negative cases including abstentions. Precision is
undefined for neutral. Brier and AUC use identical shared valid rows.

**Result: shortcut restriction reduces anti-learning, but does not restore
reliable prediction.** All twelve restricted/centered variants improve macro
AUC relative to their own full-feature classifier (paired 95% intervals
exclude zero), but each restricted/centered AUC interval includes 0.50 and
each Brier loss is worse than 0.25 (neutral). No promotion is warranted.
Centering does not consistently improve the restricted fusion and does not
replicate an unseen-question gain across models. Full fusion fails badly on
Q1 and Q4 across all three classifiers; logistic full Q4 AUC 0.115 is
consistent with #53 Q4 AUC 0.120, but the follow-up uses an additional
fit/cal reference gate and constrained calibration. No ranking reversal
or model choice was made based on held-test scores.

## Reproduction (private archived inputs only)

Run from the repository root. The prior pilot runner must match the bytes at
commit `0165d30c0e0d776ed21680f95677572be798658e`;
`run.py` checks SHA-256
`76c2dd64ba7c3313e2c5cf6d6ea03400f86996feea57870b2b1d175ce120b957`
before executing the verified source. It prefers the historical `run_frozen.py`
when present, otherwise the original `run.py`; a mismatch fails closed even
if the alternate file matches. No runtime network or Git lookup is needed.
These replay guards do not change the original frozen protocol bytes.
Observed Python 3.12.16, NumPy 2.5.5, scikit-learn 1.8.0, CatBoost 1.2.8,
SciPy 1.17.0, pandas 2.2.3. These exact direct numerical dependencies
are pinned in `requirements.txt`. This is a separate historical profile:
the root `experiments` extra uses NumPy 2.3.5 for the other I3D
experiments and is **not** a byte-identical #54 replay environment.
Resolve the historical profile into its own private environment, e.g.:

```bash
uv venv --python 3.12.16 /private/i3d-question-venv
uv pip install --python /private/i3d-question-venv/bin/python -r experiments/i3d/question-shift/requirements.txt
source /private/i3d-question-venv/bin/activate
```

The direct pins resolve separately from the common lock. Matching them
alone does not assert identical transitive versions, platform, or BLAS
implementation.

```bash
export OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 PYTHONDONTWRITEBYTECODE=1
export PYTHONPATH=.
python experiments/i3d/question-shift/run.py infer /private/feature-pilot/blind /private/predictions.json
python experiments/i3d/question-shift/run.py score /private/feature-pilot/blind /private/evidence-key/key/test-key.json /private/predictions.json /private/report.json
python experiments/i3d/question-shift/fit_direction.py /private/feature-pilot/blind/fit.json /private/fit-direction.json
python experiments/i3d/question-shift/project_report.py /private/report.json > /private/macro-and-coverage.aggregate.json
cmp experiments/i3d/question-shift/macro-and-coverage.aggregate.json /private/macro-and-coverage.aggregate.json
python experiments/i3d/question-shift/modeled_split_audit.py /private/feature-pilot/source-v2/MultimodalDataset_Full.csv > /private/modeled-split.aggregate.json
cmp experiments/i3d/question-shift/modeled-split.aggregate.json /private/modeled-split.aggregate.json
python -m unittest discover -s tests -v
```

Use fresh output paths; commands refuse overwrites. Input and key digests
are verified against the frozen protocol. Inference has no key argument.
The full private inference and scoring runs repeated byte-identically on
the same environment. SHA-256 predictions:
`58bb09c5801d3d4bf7bda39289fb01dfb46e8b493f061a2473255410fd63c13a`;
aggregate private report:
`35d4bdc83a7933210b73c2217f4642a5c12ca1221c5be637474ac3ba78896048`.
The original run passed 214 local tests including five policy tests. Review
follow-up adds eight archive tests (two optional numerical fixtures;
the remaining six are stdlib).
Hosted CI is fixture/policy verification, not access to the private inputs
or real inference. The reviewed aggregate-only projection
`macro-and-coverage.aggregate.json` contains exact macro intervals and support
counts, with source-report SHA verification and byte-identical projection
replay. Full cluster interval recomputation still requires the private
predictions and key; neither is published. SHA-256 projection:
`07b363924fb20ccfed075cbe71266566388fb02494aabd59610011d3b9dc30b0`.

## Feature directions (fit-only descriptive audit)

An independent audit, reproduced by `fit_direction.py`, uses the frozen
715 eligible fit rows (99 participants) and complete within-question
assigned-condition pairs (63/84/98/76). For each of 127 non-nuisance features,
the effect is P(positive > negative) + ½ P(tie); a two-sided paired sign
test excludes ties with Bonferroni alpha 0.05/(127×4).
Only 13/127 feature directions stayed on the same side of 0.5 across all four
questions. **None** was same-direction and significant in all four. Five
features significant in all four nevertheless flipped sign: both languages'
character and word count, and speech duration. Word count in English and
Indonesian, lexical diversity, pause ratio and duration require attention;
the direction reversals make the original answer-length shortcuts plausible.
This is descriptive training-only association, not proof of prediction or a
feature-selection rule. No held-out feature directions are used to choose arms.
The per-feature summary is in `fit-direction.aggregate.csv`.

## Coverage and held-question results

| Held | Fit shared / prior | Cal shared / prior | Test shared / planned | Eligible test speakers |
|---|---:|---:|---:|---:|
| 1 | 549/553 | 169/169 | 108/132 | 66 |
| 2 | 534/534 | 164/164 | 107/132 | 63 |
| 3 | 514/518 | 158/158 | 130/132 | 66 |
| 4 | 536/540 | 160/160 | 108/132 | 66 |

Across questions, 453/528 (85.8%) shared valid test cases, from all 66 planned test speakers. Q2 has 63 eligible speakers; no other fold loses a speaker.

| Model / arm | Q1 AUC | Q2 AUC | Q3 AUC | Q4 AUC | Macro AUC (95% CI) | Macro Brier (95% CI) | Paired Δ AUC vs full (95% CI) | Macro precision | Macro recall | Macro FPR |
|---|---:|---:|---:|---:|---|---|---|---:|---:|---:|
| catboost/centered_fusion | 0.477 | 0.676 | 0.707 | 0.176 | 0.509 [0.461, 0.555] | 0.294 [0.280, 0.308] | 0.116 [0.072, 0.156] | 0.462 | 0.451 | 0.443 |
| catboost/full_fusion | 0.194 | 0.582 | 0.690 | 0.107 | 0.393 [0.346, 0.441] | 0.349 [0.332, 0.366] | 0.000 [0.000, 0.000] | 0.344 | 0.341 | 0.500 |
| catboost/restricted_fusion | 0.478 | 0.550 | 0.708 | 0.199 | 0.484 [0.425, 0.541] | 0.288 [0.273, 0.303] | 0.090 [0.040, 0.141] | 0.434 | 0.390 | 0.439 |
| catboost/restricted_text | 0.565 | 0.434 | 0.704 | 0.312 | 0.504 [0.450, 0.561] | 0.291 [0.273, 0.308] | 0.111 [0.055, 0.163] | 0.503 | 0.519 | 0.481 |
| catboost/restricted_voice | 0.574 | 0.607 | 0.616 | 0.221 | 0.505 [0.455, 0.553] | 0.271 [0.263, 0.279] | 0.111 [0.056, 0.168] | 0.482 | 0.258 | 0.280 |
| forest/centered_fusion | 0.528 | 0.713 | 0.719 | 0.181 | 0.535 [0.486, 0.584] | 0.295 [0.280, 0.310] | 0.110 [0.068, 0.157] | 0.474 | 0.436 | 0.398 |
| forest/full_fusion | 0.204 | 0.650 | 0.727 | 0.121 | 0.426 [0.375, 0.471] | 0.349 [0.333, 0.366] | 0.000 [0.000, 0.000] | 0.383 | 0.330 | 0.409 |
| forest/restricted_fusion | 0.578 | 0.564 | 0.710 | 0.188 | 0.510 [0.454, 0.566] | 0.279 [0.266, 0.292] | 0.084 [0.037, 0.130] | 0.466 | 0.386 | 0.398 |
| forest/restricted_text | 0.595 | 0.408 | 0.707 | 0.295 | 0.501 [0.447, 0.557] | 0.283 [0.267, 0.298] | 0.076 [0.018, 0.135] | 0.482 | 0.492 | 0.481 |
| forest/restricted_voice | 0.626 | 0.623 | 0.656 | 0.187 | 0.523 [0.476, 0.572] | 0.271 [0.264, 0.279] | 0.097 [0.044, 0.147] | 0.499 | 0.223 | 0.227 |
| logistic/centered_fusion | 0.518 | 0.640 | 0.655 | 0.238 | 0.513 [0.457, 0.564] | 0.294 [0.277, 0.310] | 0.125 [0.075, 0.172] | 0.464 | 0.352 | 0.371 |
| logistic/full_fusion | 0.209 | 0.629 | 0.600 | 0.115 | 0.388 [0.348, 0.429] | 0.298 [0.288, 0.307] | 0.000 [0.000, 0.000] | 0.370 | 0.284 | 0.432 |
| logistic/restricted_fusion | 0.576 | 0.630 | 0.666 | 0.220 | 0.523 [0.470, 0.572] | 0.282 [0.268, 0.296] | 0.135 [0.090, 0.180] | 0.493 | 0.443 | 0.443 |
| logistic/restricted_text | 0.661 | 0.590 | 0.655 | 0.251 | 0.539 [0.485, 0.590] | 0.279 [0.267, 0.292] | 0.151 [0.094, 0.205] | 0.482 | 0.458 | 0.455 |
| logistic/restricted_voice | 0.622 | 0.603 | 0.670 | 0.257 | 0.538 [0.490, 0.588] | 0.266 [0.256, 0.275] | 0.150 [0.100, 0.199] | 0.513 | 0.337 | 0.299 |
| neutral | 0.500 | 0.500 | 0.500 | 0.500 | 0.500 [0.500, 0.500] | 0.250 [0.250, 0.250] | — | — | 0.000 | 0.000 |

### Selected fit-only directions (effect, 0.5 neutral)

| Feature | Q1 | Q2 | Q3 | Q4 |
|---|---:|---:|---:|---:|
| word_count_id | 0.016 | 0.262 | 0.219 | 0.842 |
| word_count_en | 0.016 | 0.280 | 0.224 | 0.829 |
| pause_speech_duration | 0.016 | 0.250 | 0.255 | 0.921 |
| pause_pause_ratio | 0.810 | 0.750 | 0.653 | 0.421 |
| lexical_diversity_id | 0.841 | 0.565 | 0.638 | 0.349 |
| delta_mfcc12_std | 0.317 | 0.393 | 0.398 | 0.408 |
| mfcc9_std | 0.349 | 0.321 | 0.357 | 0.421 |
| delta2_mfcc12_std | 0.317 | 0.381 | 0.316 | 0.434 |

These selected examples illustrate both reversals and direction-stable candidates; none of the stable candidates is significant in all four questions after correction. The full CSV avoids selection-based inference. No answer-level scores are published.

## Published-result comparability

The [MSTGNet paper](https://doi.org/10.1016/j.knosys.2026.116398) reports
video-level AUC 0.835. The authors' public
[split function](https://github.com/yenidwirahayu/MSTGNet/blob/e2d2b2272f0ed5b4fe0bb5ce67ed3e329901866f/model_base.py#L518-L584)
and [main CV notebook](https://github.com/yenidwirahayu/MSTGNet/blob/e2d2b2272f0ed5b4fe0bb5ce67ed3e329901866f/03_B1_MSTGNet_S1_MAIN_CV.ipynb)
use a stratified video-ID split (five folds, seed 42, validation 0.28);
the notebook checks video overlap rather than participant overlap. Independently
modeling that routine on the pinned v2 Full CSV (in source order and
filename-sorted sensitivity) yields 314/314/314/313/313 held-out clips and
158/160/164/162/166 held-out participants in source order; 100% of held-out
clips' speakers also occur in fit in every fold. `modeled_split_audit.py`
reproduces both orderings on the digest-pinned v2 Full table using
scikit-learn 1.8.0, with aggregate-only output
`modeled-split.aggregate.json` (SHA-256
`c94b52713f17e4edb6ea14003128cea36723e6b107e140e1ef4324b03678084c`).
This is a modeled overlap
audit on v2, not a reconstruction of actual paper landmark folds (v1 order
and IDs were not verified), and does not establish an error in the paper.
A video-level result is not directly comparable to this speaker-disjoint,
question-disjoint diagnostic.
