# EVAL-04 (#36): transfer from scripted to spontaneous observable behavior

Catalog scope remains 14 hypothesis IDs from 7 of 48 episode commentaries (1 attempted but unavailable; 40 unreviewed), with **zero independently validated deception rules**. The evidence matrix covers all 14 cataloged techniques, not the entire series. Issue #28 remains open for further commentary coverage.

**Status: synthetic diagnostic executable; empirical evaluation blocked.** No recorded people, footage, music/audio, transcript, actual model inference, restricted dataset credentials or signed agreements are present. Do not interpret these numbers as deception detection accuracy or evidence about actual speakers.

## Fixed protocol and target definition

The primary example endpoint is explicitly reviewed **observable speech/gesture disagreement** (`observable_disagreement` / `observable_mismatch` in #35, catalog `EK-HEAD-SPEECH` in #28). A cue mismatch describes an observable relationship, not truthfulness, emotional state, or intent. We first exercise transfer on numeric fixtures generated from an invented distribution. No held-out v3.1 claims or known Holmes targets are used. #32's reviewed `scripted_observation` export is a possible annotation input for a future real implementation; its isolated reviewed spans are **not** an exhaustive per-channel inventory. Before mapping any `EK-HEAD-SPEECH` span to a binary endpoint, independent reviewers must establish the same precise mismatch definition, complete answer and gesture inventory as in #34. No automatic mapping of #32 narrative veracity or generic `present` to mismatch is permitted. #35 supplies endpoint metrics, probability prediction, cluster-bootstrap convention and optimizer hyperparameters; this module adds actual warm-started optimization and a stricter across-domain split policy.

Each generated row is a synthetic measurement case; one label sidecar row contains its binary observable target. Case features are low-level noisy normalized signals (`signed_polarity_discrepancy`, `gesture_stability`, `temporal_coincidence`), **not** the reviewed binary label, narrative label or a derived true/false feature. The fixture generates signals and nuisance correlations using a fixed seed and designed class-dependent means; they were not measured in a real environment. The two domains are simulated scripted and simulated spontaneous, always named as such in reports. Production context flags are deliberately correlated with the label in the former and partly reversed in the latter. Never import these artificial associations into real experiments.

| Arm | Stage 1 | Stage 2 | Calibration |
|---|---|---|---|
| `simulated_real_only` | Simulated spontaneous | Same simulated spontaneous | Disjoint simulated spontaneous |
| `scripted_only` | Simulated scripted | Same simulated scripted | Disjoint simulated scripted |
| `scripted_pretrain_simulated_real_fit` | Simulated scripted | Simulated spontaneous, continuing exact stage-1 weights | Disjoint simulated spontaneous |

Each stage uses 24 cases, 150 full-batch gradient steps, equal class counts, #35 learning rate and ridge; calibration uses 12 cases and 300 steps. Every learned arm has 300 training steps/7200 example-gradient contributions plus equal calibration budget. Same fixed scaling from `[0,1]` to `[-1,1]` in both stages, so warm-start coefficients retain their meaning. No pooling, reset, tuning, retries, or selection on test labels. Store stage source, incoming/outgoing weights, exact fit/calibration ID hashes and model hash in the full report. Tests check that two consecutive identical-data stages equal the single 300-step legacy optimizer and that transfer's first state equals scripted-only's first state and its second training IDs equal real-only's. Test-label changes cannot change models or predictions.

**Unique-fit sensitivity (review addition, post hoc on synthetic data only).** The single-domain arms have 24 unique fit cases each, while the original transfer arm has 48 despite equal gradient steps. The new `transfer_unique_example_matched` arm uses the lexicographically first half of fit speakers in each domain (six of twelve, both labels per speaker); it repeats those 12 cases twice within each stage to preserve 24 row exposures per step, 300 training steps, and the 12-case target calibration. Thus it sees 24 unique cases total, like either single-domain arm. Selection is deterministic and independent of test labels. Unique fit IDs and counts are recorded in the full report, with hashes and counts projected into the compact summary. This matches the unique-case and gradient budgets, not the domain composition or diversity of examples; it is a sensitivity check, not a causal isolation of transfer.

Primary contrast: warm transfer minus simulated real-only, on the **same simulated spontaneous test set** (Brier difference; lower better). Secondary: transfer versus scripted-only. Calibration is learned only on the final fitting domain, so scripted-only does not receive target calibration data. Comparisons are of this entire fixed procedure; they do not isolate calibration as a causal mechanism. All three are evaluated on each held-out simulated domain separately for cross-domain degradation, never pooled. #35 metrics report Brier, ROC-AUC, precision/recall/FPR, coverage, conditional accuracy, reliability bins/ECE and paired speaker-cluster intervals (500 resamples, 95%, seed 35). Recall denominator is every planned positive label, including unavailable cases; matched conditional results are also emitted. Neutral forecast is p=0.5 on matched inputs, abstains from decisions. Missing/cut/alignment/unreviewed quality is withheld rather than imputed. No arm gets extra valid rows based on metadata. Fixed thresholds p=0.5 and quality gates apply to all.

### Group split and shortcut audit

The synthetic generator assigns 12 fit, 6 calibration, 8 test speakers in each domain, two cases per speaker (104 total cases, 52 distinct synthetic speakers). Every speaker, actor, episode, character, event and source-fingerprint is disjoint across the six domain/partition combinations. The validator rejects duplicate IDs, cross-role actor/speaker aliasing, group reuse, unexpected input features, unauthorized/real domains, incompatible endpoint and label sidecar mismatch; no real corpus imports are executable. Raw identities are not features. Actual aliases, alternate edits, related events and near-duplicate footage would require a private cross-source review, including v3.1 holdout quarantine, before a future fit.

The five nuisance bits represent context flags for editing, nearby camera cuts, subtitles, background audio/music, and a synthetic character identity proxy. They are **structured artificial metadata, not media**. A nearby cut flag differs from an actual cut inside the cue span (the latter blocks eligibility). Primary arms never use them. Deliberate diagnostic models (`shortcut_only`, `scripted_with_shortcuts`, `transfer_with_shortcuts`) use an identical budget and holdout support, but learn nuisance-only or augmented features. For each frozen arm, flip each bit individually and then all five jointly, without changing the cue label or measurements; report mean absolute probability change, decision changes and Brier delta. This detects shortcut sensitivity in the plumbing; it cannot measure the causal effect of actual video editing, whose content or alignment might change the endpoint. No actual background music or identity features acquired.

## Synthetic results (not observed performance)

Each domain has 16 test rows, 8 positive/8 negative, 14 supported. One positive missing channel and one negative cut-spanning case per domain were withheld from all arms. Decision coverage = 87.5% for all learned arms. Neutral coverage = 0% and Brier = 0.25 on supported rows. Brier/calibration/AUC below are on valid probabilities; recall/FPR include all planned labels.

| Simulated held-out domain | Arm | Brier ↓ | ROC-AUC ↑ | Precision | Recall | FPR | ECE ↓ |
|---|---|---:|---:|---:|---:|---:|---:|
| Scripted | Simulated real-only | .0182 | 1.0000 | 1.0000 | .8750 | .0000 | .0746 |
| Scripted | Scripted-only | .0059 | 1.0000 | 1.0000 | .8750 | .0000 | .0378 |
| Scripted | Warm transfer | .0091 | 1.0000 | 1.0000 | .8750 | .0000 | .0557 |
| Spontaneous (simulated) | Simulated real-only | .1442 | .8980 | .6667 | .7500 | .3750 | .1768 |
| Spontaneous (simulated) | Scripted-only | .2564 | .6735 | .5556 | .6250 | .5000 | .2221 |
| Spontaneous (simulated) | Warm transfer | .2012 | .7959 | .6000 | .7500 | .5000 | .2122 |

**Warm transfer worsens Brier versus simulated real-only** on the simulated spontaneous holdout by +.0570 (paired 95% interval [.0045,.1038]); it improves versus scripted-only by −.0552 [−.1075,−.0059]. On simulated scripted test, the corresponding differences are −.0091 [−.0338,.0049] and +.0031 [−.0001,.0080]. These intervals resample only eight invented speakers per domain; they quantify simulation arithmetic, not scientific uncertainty about actual people.

| Nuisance model | Scripted Brier | Simulated spontaneous Brier | Simulated spontaneous joint flip mean abs probability change |
|---|---:|---:|---:|
| Shortcut-only | .0474 | .7279 | .8303 |
| Scripted + shortcuts | .0151 | .6853 | .8038 |
| Warm transfer + shortcuts | .4421 | .0769 | .8143 |
| All primary arms | See above | See above | 0.0000 |

The nuisance-augmented transfer arm performs deceptively well on the simulated spontaneous holdout but reverses badly on scripted and is highly nuisance-sensitive. The label-dependent nuisance association was deliberately injected, so this is not evidence that these production flags help identify real behavior. All primary arms are exactly invariant to all five perturbations by design. Full per-bit, per-domain results, raw/calibrated predictions, hashes, calibration bins and interval accounting are generated by the CLI. `summary.synthetic.json` preserves the primary and nuisance metrics, intervals, model/prediction hashes, fixture and implementation hashes and exact local full-report hash (Python 3.12.16 on the development CPU). Floating-point last bits can differ across runtime/platform implementations, so use tolerance for numeric comparisons on another host, not silently overwrite the archived hash.

The unique-example-matched arm gives simulated spontaneous Brier **.1746**, AUC .8367, recall .7500 and 87.5% decision coverage. Its paired Brier delta versus simulated real-only is +.0304 [.0038,.0597], and versus scripted-only −.0818 [−.1398,−.0251]. On simulated scripted test, Brier .0105. The direction of worse Brier versus simulated real-only remains after this sensitivity check. All twelve prior domain/arm model and prediction hashes agree with the original report. These numbers remain entirely synthetic, and a single deterministic subset does not establish empirical transfer benefits.

## Real-corpus intake / external validity (zero eligible actual cases)

As of 2026-12-24, no authorized recordings or compatible independently reviewed feature/label pairs were obtained under this issue. These cohorts must remain **separate**:

| Candidate | Published scope / current status | Endpoint and eligibility gate |
|---|---|---|
| Scripted scenes (#32) | Three synthetic annotation examples only; actual source and rights unresolved. | Observable cue labels from independent reviews. Scripted narrative labels are a different target and never real-world factuality. |
| [MU3D (#30)](https://sc.lib.miamioh.edu/items/79ac38da-cb8e-4eff-be92-ee8765a5c72c) | 320 four-condition videos, 80 participants reported; signed access agreement and authorized copy required. Zero eligible. No agreement signed. | Controlled instructed statement condition; emotional valence distinct from negation. Separate from real-world veracity. Observable cue labels would need independently reviewed windows. |
| [Box of Lies (#31) paper](https://lit.eecs.umich.edu/files/multimodalDialogDeception.pdf) | Game-show descriptions; #31 reports 25 EAF/68 descriptions; zero verified eligible aligned cases. No footage retrieved. | Game-description truth depends on object reveal/round and annotation conventions. Control reveal leakage and recurring hosts; separate game endpoint. Cue transfer needs compatible observed cue annotations. |
| [DECEPTIcON](https://doi.org/10.1109/TAFFC.2025.3591205), [POLLY](https://www.mbolonkin.info/research/polly/), [#3](https://github.com/ILayZ/VeritasLab/issues/3) | Public research reports describe political claim datasets; no aligned independently verified material or actual cross-source dedup completed in this PR. Zero eligible. | Independent statement-level factual support, never intent; polarity/claim-history and complete answer controls. Existing v3.1 holdout remains frozen; audit all source URLs, speakers, claims, events and recording fingerprints before import. |
| [Real-life Trial](https://lit.eecs.umich.edu/deceptiondetection/) | Author site lists 121 short clips plus transcripts and gesture annotations. No clip selected or underlying evidence audited in this PR; 121 advertised, 0 accessed, 0 verified, 0 scored. | Separate trial cohort. Compare only statement-specific independently verified evidence for claim-level scoring. Verdict/exoneration/witness-role proxies are insufficient. Cue transfer needs compatible observed cue labels and independent alignment. |
| [QEvasion (#8)](https://github.com/konstantinosftw/Question-Evasion) | Political Q/A clarity/evasion corpus; no compatible audiovisual cue audit completed. | Observable response clarity/evasion, never factuality. |

### Trial cohort provenance screening

The [follow-up trial paper, §2.1–2.2](https://lit.eecs.umich.edu/files/realDeception_2019_Final_Submission.pdf) describes an original video-level selection with several evidence situations (verdicts, case role, investigative evidence, exoneration) and a later subject-level dataset of 59 with trial outcomes as the label. Some original items might have statement-specific evidence, but case outcomes alone do not establish which individual statement is false or speaker intent; a subject-level outcome measure is not a claim-level factuality label. No conclusion about any individual is made here.

For actual authorized local trial candidates, create a private metadata inventory and independently read underlying evidence for each selected statement. Record an opaque clip ID, source hash, speaker/event aliases, exact statement interval, `label_scope` (`statement_specific`, `case_outcome_proxy`, `unverified`), evidence reference IDs, independent reviewer IDs, rights/alignment/completeness declarations. Maintain actual source/evidence references and adjudication in a private index, not Git. Require independent confirmation of specific statement, complete preceding question, answer/target speaker, aligned source and evidence; where contradictory or incomplete, exclude. Cross-check trial people/events/clips against the other cohorts using private identity linkage and media fingerprints before assignment. For repeated segments, split by connected speaker/event/recording groups. The `screen_trial_provenance` validator exercises declared metadata only, meaning even a fully declared statement-specific record still requires actual independent verification. `case_outcome_proxy` and `unverified` are always excluded; `claim_level_scored` is hard zero. It never imports media or infers veracity. Synthetic negative tests exercise these branches. No trial clip was selected, so there is no completed clip-level evidence audit to claim.

**Real-data gate:** Acquire rights-cleared local sources (no automatic downloads or agreements), independently reviewed identical observable definitions and complete channel inventory, document exclusions and grouping across sources, then freeze an actual independent target set and preregister identical train/calibration budgets before running. Only compare veracity where definitions truly align and report different cohorts separately. Do not use the generated synthetic report to select a real model or claim spontaneous performance. No paid services required by the pipeline.

## Reproduction (free offline CPU)

From repository root, Python 3.11+ (stdlib), stacked on #35. The separately reviewed #28/#32 artifacts are pinned by `dependency-reference.json`; this branch need not duplicate their changes:

```sh
python -m unittest discover -s tests -p test_transfer04.py -v
python datasets/transfer-v1/make_fixture.py /tmp/eval04-fixture
python -m veritaslab.transfer04 --synthetic \
  --catalog-reference datasets/transfer-v1/dependency-reference.json \
  --cases /tmp/eval04-fixture/cases.jsonl --labels /tmp/eval04-fixture/labels.jsonl \
  --output /tmp/eval04-report.json
python datasets/transfer-v1/summarize.py /tmp/eval04-report.json > /tmp/eval04-summary.json
cmp datasets/transfer-v1/summary.synthetic.json /tmp/eval04-summary.json
```

If the exact #28 catalog and #32 fixture/export are available locally, additionally provide `--catalog /path/catalog.json --scripted-fixture /path/annotations.synthetic.jsonl --scripted-export /path/scripted-cues.jsonl`; the CLI verifies their pinned SHA256s, without adding them as fit/test cases. The tiny #32 fixture contains four reviewed observable labels but no independently exhaustive real mismatch annotation. Integration replay verified the actual #28/#32 artifacts against this reference. Use a new empty output directory/file; nothing is overwritten. The CLI will not run without the explicit synthetic flag and rejects actual or incompatible cases. The full report is regenerated, not stored in Git. Its exact hash from the local replay is in the compact summary. Numeric fixture preprocessing, hashes and tests are deterministic on the same environment. No copyrighted footage, transcript, music, actual observations, or dataset agreements in the repository.
