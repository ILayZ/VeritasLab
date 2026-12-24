# I3D Q4 reversal audit (SCI-01 / #69)

**Retrospective controlled-task audit; this is not a new experiment or a validated detector.** Condition 1/0 is the publisher's assigned deceptive/truthful narrative task, not independently established factuality or intent. We froze the diagnostic [plan before calculating results](https://github.com/ILayZ/VeritasLab/issues/69#issuecomment-8042523984); `protocol.json` is unchanged. All previously exposed test material is descriptive only. No predictions inverted or new models fitted, and no exposed-test model selection.

## Public-output correction and integrity

The output privacy erratum `protocol.erratum.json` supersedes only the original plan's publication instructions, not its analysis or findings. The earlier granular public aggregates used a local small-cell masking rule; overlapping supports, strata, partitions and other outputs could be combined to reconstruct small-group or even individual measurements. We verified these subtraction routes in owner-private memory without emitting granular results. As a result this corrected tree has just **one coarse release** in `aggregate/report.aggregate.json`. All per-feature estimates, confidence intervals, moments, condition-specific exclusions, subgroup/side/partition/support statistics and granular CSVs are now owner-private. This release intentionally does not offer complementary numeric support breakdowns. It is not a formal differential-privacy guarantee.

The publisher-released source features were already available under the source terms; no identity or HMAC-secret disclosure was established by this review. The previous PR artifacts nevertheless added convenient derived measurement reconstructions and violated our stricter aggregate-only release boundary. A normal corrective commit changes the current tree, not prior commit objects, PR diff caches, mirrors or downloads. It does not erase historical exposure; no history rewrite or deletion was performed. Treat prior granular outputs as superseded and do not republish or use them as a public report. Preserve the full audit in the owner's private Library.

## Coarse scientific findings

All seven [I3D v2 source tables](https://doi.org/10.5281/zenodo.24387696) match the pinned publisher checksums and earlier source receipts. Independent one-to-one source and frozen case join validates the entire published corpus: 1,568 cases, 196 participants, 784 pairs; label/participant/question/presentation-side alignment, original A/B ordering, original frozen exclusions and all 127 selected features cross-checked against distinct feature tables. All prior question-shift fit direction/significance checks match. This establishes annotation and feature agreement, not whether anyone actually lied.

The source metadata records the question IDs and presentation-side designation, but not actual recording chronology or exact prompt text. The [research team's recruitment recording description](https://sites.google.com/unmuhjember.ac.id/timhd-dataset/pengambilan-gambar) provides general controlled-task procedure, not proof of actual individual order, exact stimulus/question mapping or counterbalancing adherence; [team page](https://sites.google.com/unmuhjember.ac.id/timhd-dataset/tim-peneliti) identifies the researchers. These missing design facts remain open in #56/#57.

Independent replay of the previously published #62 length-only forecast result confirms the held-Q4 failure. Historical calibration slopes are positive, so inverted calibration is not its explanation. Response-length and duration differences reverse by question, including before the frozen eligibility gate and in both observed presentation sides. This is compatible with a length-related shortcut and rules out a reversal caused solely by the complete-case gate or aggregation across those observed sides; it does not identify a causal stimulus, semantics, order, memory or cognitive-demand mechanism. The primary-fit pooled paired attrition inventory verifies descriptively that the two assigned conditions have unequal missingness rates and their signed difference varies across questions, despite deterministic label-independent exclusions. This check is separate from the observed changes in feature effects between all-source and eligible support. The private counts and rates are not published; neither check establishes statistical significance or causality. Selection bias cannot be ruled out.

Public feature-family counts, primary eligible fit analysis only (not per-person statistics or additive subgroup cells):

| Finding across the 127 selected features | Count |
|---|---:|
| Consistent direction across all four questions | 13 |
| Q4 reverses direction versus all earlier questions | 69 |
| Consistent and significant across all questions | 0 |
| Significant fixed Q4-vs-Q1–3 contrast, multiplicity-adjusted | 19 |
| Significant repeated-measures Friedman diagnostic, multiplicity-adjusted | 42 |

These are counts of correlated features, not independent predictors. The private audit computes within-person condition differences in natural units, standardized paired differences, direction frequency/half ties, 95% participant-block percentile intervals (1,000 draws; same weights within a partition), exact two-sided sign tests with Bonferroni correction across question-by-feature cells, and fixed Q4 contrast/Friedman diagnostics on complete four-question participants. All-source analyses are sensitivity only; duplicate contamination and shared stimuli limit independence. Exposed-test quantities are descriptive regardless of significance; no feature selection or inference of universal deception cues follows. The full detailed report and tables are available privately only.

**Conclusion:** widespread, systematic, question-dependent reversal in this source's controlled conditions. Metadata/pair alignment failure and inverted calibration are not explanations of the archived failure on verified data. Underlying semantics, chronology or stimulus mechanism remains unresolved. The strict independent raw-media gate stays unmet. No new correspondence, paid calls or data agreements.

## Owner-private reproduction and public projection

Python 3.12.16, NumPy 2.3.5, pandas 2.2.3, SciPy 1.17.0; CPU, no paid calls. The already-preserved private source, blind partitions, evidence key, original paired manifest/key and frozen predictions are required. Detailed mode requires an explicit `--private-output` **outside the repository and every marked Git working tree**. The private destination guard also refuses nonempty Git worktree/configuration environment overrides, even when the path has no ancestor marker. Use a private, trusted parent directory; a path check is not an OS sandbox and does not protect against externally configured repositories, a concurrent filesystem adversary, or later file movement. The detailed output directory and exclusively created output files have owner-only permissions (0700/0600, or tighter). Optional `--public-output` generates only the separate coarse allowlisted JSON. Do not copy private output into GitHub.

```sh
export PYTHONPATH="$PWD" PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
python experiments/i3d/q4-audit/analysis.py /private/source-v2 /private/blind /private/original-key /private/paired /private/pair-predictions.json --private-output /private/new-detailed-audit --public-output /private/new-coarse-summary
cmp experiments/i3d/q4-audit/aggregate/report.aggregate.json /private/new-coarse-summary/report.aggregate.json
sha256sum -c experiments/i3d/q4-audit/SHA256SUMS
python -m unittest discover -s tests -p test_i3d_q4_audit.py -v
```

Public CI validates the closed public release schema and aggregate provenance, checks that no detailed file remains under `aggregate/`, tests private destination/override refusal, owner-only file permissions, descriptive attrition evidence (including equal/no missingness negative controls), synthetic non-leakage, and uses no private files. These nonnumerical review corrections do not change the frozen plan or privacy erratum; the exact public projection is unchanged when verified against the preserved owner-private aggregate archive. Numerical fixtures run locally with NumPy (skipped on dependency-free hosted CI). Reproduction is owner-local, not an independent public inference claim.
