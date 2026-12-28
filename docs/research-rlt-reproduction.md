# D-08/09 (#82): synthetic replication of validation, not a result on real people

Checked 2026-12-28 (CET). No actual recordings, source annotations, real feature table,
verdicts, or held-out labels were loaded or scored in this run.

## Primary sources and what was reproduced

* Ali A. Alsaffar, *Confounding Factors in Speech-based Deception Detection:
  Evidence from Real-Life Trial Data*, Sistemasi 15(12), 5222–5233 (2026).
  [Publisher](https://sistemasi.ftik.unisi.ac.id/index.php/stmsi/article/view/7141/0).
* Author's [code and data availability](https://github.com/AliAlsaffarMosulUniversity/rlt-voice-confounds/tree/0527a61769fdaa56b416f59a0b1ccd8bf3041e53),
  specifically [nested validation implementation](https://github.com/AliAlsaffarMosulUniversity/rlt-voice-confounds/blob/0527a61769fdaa56b416f59a0b1ccd8bf3041e53/code/experiments.py)
  and [baseline probes](https://github.com/AliAlsaffarMosulUniversity/rlt-voice-confounds/blob/0527a61769fdaa56b416f59a0b1ccd8bf3041e53/code/baselines.py).
  The source README uses the earlier manuscript title; the journal gives
  the final title. The repository code is MIT; annotations/results are CC BY 4.0
  per README. The source recordings are not included.
* University of Michigan [dataset description](https://public.websites.umich.edu/zmohamed/resources.html):
  labels use verdict/exoneration information, not independently established
  truth of each sentence. This is a courtroom-outcome **proxy**, not a
  claim-factuality or intent endpoint.

The author reports that random clip folds give about 75–76% accuracy, grouped
folds are substantially worse, a role rule without audio scores 77.7%, and after
gender normalization grouped accuracy is about 40.6–52.0%. These are **published
numbers only**, not results we reproduced. The article and repository report
121 clips, 56 individuals and 32 trials. The 2026 paper reports the Michigan
lab confirmed research use for its author; that is not direct confirmation
of the terms governing our project.

The pinned source code selects hyperparameters by accuracy using nested
cross-validation:

| component | pinned author's code | D-08 synthetic harness |
|---|---|---|
| random outer | shuffled StratifiedKFold(10) | same |
| speaker outer | shuffled StratifiedGroupKFold(10) | same |
| trial outer | shuffled StratifiedGroupKFold(8) | same, primary case mapping |
| strict outer | not in source | StratifiedGroupKFold(8), connected components |
| random inner | shuffled StratifiedKFold(5) | same |
| grouped inner | GroupKFold(5), matching outer unit | same, matching outer unit |
| speech LogReg | StandardScaler, F-test SelectKBest(20), logistic C∈{.01,.1,1,10}, max_iter=3000 | same |
| repetitions | seeds 0–9 | one fixed demonstration seed 0, optional seed flag |
| feature source | actual audio features; other representations and classifiers | 47 invented numerical features |
| inference | speaker-level bootstrap and permutations | paired connected-component bootstrap of fixed out-of-fold predictions |
| controls | role, gender, F0, channel, speaker/trial-ID | role rule, length-only fitted within outer train, majority and random on the same support |

We did not reproduce gender normalization, audio extraction, all five classifiers,
permutation tests, published numeric results, or the feature- and speaker-ID
probes. The source baseline probe code also scales the full matrix before
cross-validating separate identity/gender probes; those probes are not our fitted
protocol. For future replication, fit preprocessing inside each fold for **all**
arms. The strict arm is a prospective extension, not a claim that the author
used it.

## Joint isolation and integrity

A split by the primary trial map alone can leak speakers or an alternative trial
mapping. Rather than intersecting grouping keys, form the transitive union of
shared speaker, primary case, alternate case, source and exact clip digest.
Keep the two case-map namespaces separate. Exact duplicate IDs or byte
digests, incomplete grouping identity, invalid fields, non-partitions, one-class
training folds, repeated/missing OOF indices, or forbidden group overlap fail
closed. Do not retain both byte-identical copies; if deduplication is ever
authorized, retain component links first, then adjudicate exclusions. Near
duplicates (audio fingerprints, normalized semantic transcript overlap) and
ambiguous trial provenance still require independent review on real data.

Random and individually grouped arms intentionally allow some cross-unit
overlap and report it, in order to demonstrate the contrast. Only the strict
component arm passes **both** speaker and case mappings plus source and digest
disjointness. Audit every outer and inner fold; inner partitions cover just
outer training rows. Both actual scaler training samples and counts are checked
against the audited training sets, including 20 inner fits per outer fold and
one outer refit. ANOVA selection and classifier are inside the fitted pipeline.
Clip-wise accuracy is not interpreted as speaker-independent truth accuracy.

## Reproducible synthetic experiment

```sh
# Optional experimental dependencies already pinned in pyproject.toml.
python -m pip install '.[experiments]'
python -m unittest tests.test_rlt_replication -v
python -m veritaslab.rlt_replication --seed 0 --bootstrap 2000 > synthetic-result.json
```

CLI has no dataset input. Synthetic-only output contains aggregate results, no
row-level predictions/labels. Python 3.12.16; NumPy 2.3.5; scikit-learn 1.8.0;
SciPy 1.17.0. All 144 invented clips (46 speakers, 24 nominal cases, 20 connected
components) are included for every method. One label per invented case,
randomly drawn style vectors (47 features) with repeated clip/speaker variation,
two deliberately shared speakers, two alternate case-map bridges. Role and
length intentionally correlate with the invented proxy. There is no invariant
speech signal by construction; one realization can yield above- or below-chance
generalization. Do not tune seeds or treat this fixture as a power analysis.

| protocol | speech LogReg accuracy (component 95% interval) | role | length | majority | seeded fair coin |
|---|---:|---:|---:|---:|---:|
| random clips | 100.0 [100.0,100.0] | 75.0 | 66.7 | 48.6 | 52.1 |
| speaker | 83.3 [72.5,92.9] | 75.0 | 66.7 | 43.8 | 52.1 |
| primary trial | 30.6 [13.0,48.7] | 75.0 | 65.3 | 33.3 | 52.1 |
| strict component | 25.7 [9.1,44.4] | 75.0 | 67.4 | 37.5 | 52.1 |

All values percent, rounded. Strict primary comparison, speech minus role:
−49.3 percentage points, paired component 95% interval [−70.5,−27.1];
speech minus length: −41.7 pp [−60.4,−21.5]. No claim about real effect sizes.
Random interval is degenerate because every synthetic OOF prediction was correct,
**not** evidence of universal accuracy. Majority is fitted per outer train,
so class imbalance by grouped fold can produce below-50 accuracy.

Maximum overlap per fold, outer / inner:

| protocol | speaker | case | alternate case | source | component | duplicate digest |
|---|---:|---:|---:|---:|---:|---:|
| random | 14/23 | 13/20 | 13/20 | 13/20 | 13/18 | 0/0 |
| speaker | 0/0 | 6/9 | 6/9 | 6/9 | 5/9 | 0/0 |
| trial | 1/1 | 0/0 | 2/2 | 0/0 | 2/3 | 0/0 |
| strict | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 | 0/0 |

36 outer refits and 720 inner scaler fits audited across all four protocols.
For strict, the fixed-OOF speech interval resampling only primary cases is
[11.1,41.7], and only speakers [13.5,39.5], versus component [9.1,44.4].
Each bootstrap draw resamples complete clusters and shares resampled indices
across the compared methods. These intervals are conditional on fixed OOF
predictions, not a repeated-training uncertainty estimate; neither a speaker
nor a nominal case is necessarily an independent unit. Report actual component
counts and uncertainty, not just clip counts.

## D-09 gate — no real run performed

At the check, the frozen `Shared/replication-plan.md` for A-09 was absent.
No project-specific verified rights for the recording archive were available.
Consequently no real labels, audio, extracted feature table or frozen test were
opened. The public author repository's CC BY 4.0 annotations/results may be
a separate authorized source for a **feature-level** replication, if A-09
explicitly selects it and its license/provenance is verified; that is not
re-extracting audio or a permission grant for the videos.

Before real D-09: freeze primary contrast, endpoint, metric, exclusions,
source hash, seed(s), folds (including connected components of both trial
maps), original/alternate case crosswalk, exact and near duplicate policy,
same-support controls, missingness and replication criteria. Resolve the
rights and conflicting trial groupings. Confirm training group count and
class support before fitting. Speaker/case independently verified identity
is not inferred from face or audio. A role-only proxy result cannot establish
a lie; even agreement with published acoustic numbers would not establish
external factuality. No E1, participant recruitment or additional scoring.
