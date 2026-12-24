# EVAL-05: cross-dataset compatibility and external validation gate

**Status: BLOCKED — zero eligible independent transfer directions, zero real external predictions.** This is the Dec 24, 2026 public aggregate inventory for [#59](https://github.com/ILayZ/VeritasLab/issues/59), not a new experiment or a permission grant. It incorporates the separately reviewed acquisition and controlled-task findings (#46–#58). The target is to test generalization across *compatible* endpoints, not to combine differently defined positive labels under “lie detection.” No external target labels were opened by this audit; no model fit, calibration, threshold selection or inference occurred. The current #52 strict 50-speaker gate remains open.

## Compatibility matrix (observed scope, not a pooled denominator)

| Corpus and inventory | Label endpoint / pairing | Language and questions | Available modalities and feature compatibility | Blocking gap |
|---|---|---|---|---|
| I3D v2, **1,568** rows / **196** participants | Assigned narrative condition, paired within participant and exact question ID; not factuality or independently established intent | Indonesian; four IDs, exact prompt wording unverified | Authorized published text and voice feature tables; no raw recordings, no v2 face table; recipe not shared with an external corpus | Exposed test, question shift, no independent external feature contract, no verified raw AV |
| MU3D, reported **320** clips / **80** people | Assigned dishonest/honest relationship description × emotional valence; genuine compatible question pairs not verified | Workbook/question/language unverified | Reported recordings and codebook not acquired; no verified modality extraction | Institutional eligibility + ethics-board approval + signed data-use terms; original mapping and comparable features needed |
| POLLY, **148** metadata rows / **76** speakers | Clip T/F conventions with unverified exact atomized claim support; 72 both-label speakers, 59 same-source candidates; no reviewed same-question pairs | English, Spanish, French, Portuguese, Filipino, Turkish; translations/dubbed clips and mixed speech/question context not reviewed | Automated transcript associations and media ZIP directory only; audio/video not acquired or decoded | Underlying rights, exact claims, independent evidence (especially T), speaker/clock, face visibility, cross-source dedup |
| DECEPTIcON, reported **202** statements / **100** figures | Six editorial PolitiFact categories, no private release manifest; neither guaranteed same-question pairs nor mapped independent claim labels | Reported English; short/long clip variants, exact question and language verification pending | No accessible manifest/text/voice/video/features in project | Author access, statement boundaries/verification, shared PolitiFact overlap, measured features |
| Box of Lies, **68** annotated rounds / **24** caption-derived identities incl. host | Game description true/false convention, object reveal required; recurring host creates one strict connected component; no matched same-question pairs | English game dialogue; no reviewed pre-reveal context | Actual annotation-only transcript and gesture spans; no source media, no verified native face features | Footage permission, reveal timing, object review, host leakage, identity/AV validation |
| Real-life Trial, **121** clip entries / **56** pseudonymous speakers | Original verdict/role/outcome proxy, explicitly excluded for claim factuality; five both-label speakers under source convention, not reviewed pairs | English transcripts; exact target question/speaker unverified | Transcript and gesture annotation inventory only; no authorized decoded recordings | Statement-specific independent evidence, case/trial grouping/proxy exclusion, original permissions and alignment |
| Independent panel (#51/#58), **8** evidence-reviewed candidate factual groups / **4** candidate speakers | Atomic factual support/contradiction groups; mixed claims stay linked; no instructed condition or independently reviewed same-question pairs | English official recordings; exact reviewed Q+A and human lip-sync/semantic dedup outstanding | Four authorized public-domain source recordings (whole/partial); six private Q+A context excerpts, ASR/caption/decoded quality diagnostics; no harmonized feature contract or complete review | Exact reviewed claim/context windows, camera cuts, human phonetic lip-sync, full semantic/event dedup, frozen compatible external cohort |

#58 panel intake ([PR #63](https://github.com/ILayZ/VeritasLab/pull/63), head `a673004628e29818b79f2f1100ba1635109976cb`, public aggregate SHA-256 `3e295fdd107509d1301a22ed4dd8edd891dfbe10a2e87516fe9987b745737eb0`) checked all six authorized private excerpts and evidence hashes; four sources (three full, one partial), four supported and four contradicted groups, four within-source opposite-label candidate groups and two linked mixed contexts, zero distinct-context provisional matches, zero strict eligible. The audited private manifest SHA-256 is `15c70b5bf3cdbe5680df7a43d91c5fedae1fb8481e065bc234f6eaf20ea8edbe` (receipt only; not opened by this audit). Every group retains exact clock/alignment/face/context/split/dedup/claim-only-input/matching-covariate blockers.

Numbers describe different units (reported clips, actual source rows, annotation rounds, candidate claim groups); summing would be meaningless. All seven strict eligible external speaker and pair counts are **zero**. Only the independent panel has actual authorized source recordings; the I3D derived tables are not recordings. I3D received 66 model-held-out speaker IDs for the earlier controlled task, now exposed. This is not evidence that these people meet the 50 genuinely independent raw-media speaker requirement.

### Potential directions, not eligible experiments

There are 42 directed distinct-corpus combinations. Eight are prospectively in a common **broad family**, not approved or proven compatible:

- I3D → MU3D and MU3D → I3D: both controlled condition families, but question/stimulus/valence/task, language and feature definitions differ. The current exposed I3D test cannot serve as a fresh confirmatory target; only a newly independently reserved compatible cohort could. I3D has no matched external question descriptors and its prior test is exposed. MU3D has no authorized workbook/media.
- Any ordered direction between POLLY, DECEPTIcON and the independent panel: claim-support *candidate* family only. POLLY's clip assumptions, DECEPTIcON's editorial categories and independently adjudicated atomic propositions do not yet define the same target. Broad family agreement does not imply label or feature equivalence. There is no eligible external cohort, reviewed pair equivalence, or model trained on compatible source labels.
- Box of Lies game outcome conventions and Real-life Trial outcome proxies are distinct endpoints; the other 34 directed combinations are incompatible on family alone. Do not silently relabel any of them to create training data.

No shared verified extractor contract, speaker/event/clip/claim-family disjointness, source-model freeze or independent target-cohort freeze exists for any direction. The public matrix enumerates all directions and their explicit blockers. Its language intersections are informational, not cross-lingual validation.

## Existing I3D paired diagnostic (not a new blind experiment)

Use #55's frozen manifest SHA-256 `da5bba24fe3f847da09737f56aa0deae0d5db87ab3aa4b58e7005f8a3b76b651` and protocol SHA-256 `7cf6c52203a83d53f06260c3a0803db6f9345740f3b43d9127f2a7db2b8f89b0`. These hashes identify pre-existing private prepared inputs; neither a private key nor individual forecasts are read by this audit. Actual planned/complete pairs: fit **400/321** (63,84,98,76 by Q1–Q4), calibration **120/97** (18,23,29,27), exposed test **264/192** (42,44,64,42). **65 of 66** planned exposed test speakers supply at least one complete pair; the earlier 453/528 clip-level #53 coverage is not pair coverage.

Four held-question fold macro accuracy, with speaker-cluster 95% intervals, from #55's actual exploratory run:

| Arm | Macro pair accuracy | Interval | Brier |
|---|---:|---|---:|
| Restricted text | .5299 | [.4667,.5869] | .2908 |
| Restricted voice | .5301 | [.4532,.6005] | .2731 |
| Fusion | .5154 | [.4463,.5838] | .2980 |
| Length/duration only | .4658 | [.4169,.5180] | .4071 |
| Shuffled labels | .5000 | [.4622,.5378] | .2616 |
| Seeded random | .5005 | [.4351,.5680] | .4995 |

Neutral Brier = .250; Q4 pair accuracy restricted text .1905, voice .3810, fusion .2619 and length/duration .0476. No robust improvement; every reported macro interval includes chance and Brier is worse than neutral. Do not reverse held-question scores or tune on Q4. #56 question-context and #57 face incremental evaluation cannot be treated as performance evidence without verified inputs. No application of these models to independent factual support has been performed or should be made a prerequisite to interpret this report. #55 ships in [PR #62](https://github.com/ILayZ/VeritasLab/pull/62) (head `d736e7a14faf8413dca0b9b89573fbd8cd742374`, exact push/PR matrices green at snapshot); its public aggregate report SHA-256 `a9c644983be2a40c39a174750b7aabc45851b619f80d3eaec9f00897852b109c` was rechecked. The earlier complete private report receipt is distinct (`5574aace1b4fabd25e56e62cb22e5b1651abfb33437728a5bdb3fc25cc931bb9`). #56 [PR #61](https://github.com/ILayZ/VeritasLab/pull/61) has an outcome-independent synthetic interaction interface only, zero real fits, and all four exact prompts still missing. #57 [PR #60](https://github.com/ILayZ/VeritasLab/pull/60) has a synthetic face-motion adapter only, zero real face pairs. The matrix’s `i3d_face_report` receipt is the original [FACE-03 documentation](https://github.com/ILayZ/VeritasLab/blob/49b8f323db6293f002ef9c57a0b7dc6d69193e37/docs/i3d-face-03.md) at the reviewed historical revision, SHA-256 `2376f6d286ede6ba0f049d38c093c516c2936f2d18c4d17b9b848c670c33d295`, not a real-data performance report.

Review correction: `i3d_question_report` now records the exact original #54 private question report SHA-256 `35d4bdc83a7933210b73c2217f4642a5c12ca1221c5be637474ac3ba78896048` (164329 bytes, matching its byte-identical private replay and the [historical #54 README](https://github.com/ILayZ/VeritasLab/blob/4f350043f98813d21c434cc8e8c8611245730eec/experiments/i3d/question-shift/README.md)). The previous `cc2e664952f3e8f74a74d4e0a7b8d9e007f578d35be88f20fa2cd9ac5256fa05` receipt does not identify that report, its checked replay, or any file in the exact private diagnostic ZIP. It is the exact hash of [the #61 synthetic context interface fixture](https://github.com/ILayZ/VeritasLab/blob/fa63b561a6853a9d8d018b8ed811b54192e5a682/experiments/i3d/context-v1/synthetic-interface.json), a distinct artifact that must not be interpreted as a real question-conditioned result. Only that receipt and the derived matrix digest are corrected; no inventory counts, scientific results, blocked directions, or any prior private results have changed. The new aggregate-only #54 macro/coverage projection is separate from the private report; the historical receipt must not be silently replaced by the projection.

### Immutable producing revisions

The following revisions identify the bytes observed at the original research snapshot, **not** the latest review-fix branch heads. Later review patches do not invalidate or regenerate the original artifact receipts.

| Original revision | Exact public artifact or private receipt |
|---|---|
| #53 `0165d30c0e0d776ed21680f95677572be798658e` | [Protocol](https://github.com/ILayZ/VeritasLab/blob/0165d30c0e0d776ed21680f95677572be798658e/experiments/i3d/pilot-v1/protocol.json) and [aggregate](https://github.com/ILayZ/VeritasLab/blob/0165d30c0e0d776ed21680f95677572be798658e/experiments/i3d/pilot-v1/report.aggregate.json), corresponding to `i3d_protocol` and `i3d_pilot_report`. |
| #54 `4f350043f98813d21c434cc8e8c8611245730eec` | Historical README receipt of the private question report, as identified above. |
| #60 `49b8f323db6293f002ef9c57a0b7dc6d69193e37` | Historical FACE-03 documentation, as identified above. |
| #61 `fa63b561a6853a9d8d018b8ed811b54192e5a682` | Synthetic context-interface fixture, as identified above; a documentation reference, not the matrix's question-report receipt. |
| #62 `d736e7a14faf8413dca0b9b89573fbd8cd742374` | [Protocol](https://github.com/ILayZ/VeritasLab/blob/d736e7a14faf8413dca0b9b89573fbd8cd742374/experiments/i3d/pair-01/protocol.json) and [public aggregate](https://github.com/ILayZ/VeritasLab/blob/d736e7a14faf8413dca0b9b89573fbd8cd742374/experiments/i3d/pair-01/report.aggregate.json), plus the separate private report and pair-manifest receipts. |
| #63 `a673004628e29818b79f2f1100ba1635109976cb` | [Public aggregate](https://github.com/ILayZ/VeritasLab/blob/a673004628e29818b79f2f1100ba1635109976cb/experiments/question-panel-v1/aggregate.json) and its private manifest receipt. |

The #53 original row exclusion counts are **nonexclusive reason flags**, not a denominator: a row could be empty-transcript and duplicate-feature simultaneously, but it is masked once and excluded once from the eligible row count. The actual original inventory has 169 cross-speaker exact-text flags and 14 identical-feature flags, no empty-transcript flags, and 183 distinct excluded rows determined independently as planned minus eligible across partitions (85 fit, 23 calibration, 75 test). Because these observed reason counts happen to total 183, there is no overlap in that recorded cohort; do not assume reason counts sum to row counts in another dataset. The #55 counts above are instead unique planned/complete pairs; none of these numbers may inflate external-cohort readiness.


## A separately reviewed freeze is required before any external run

Do not open a new target scoring key to select features, thresholds or test examples. Start a newly versioned private protocol only when the exact source and target both pass these gates:

1. State the single compatible label meaning and positive class; confirm complete, independently reviewed claim evidence if factual support, or original verified assignment and matched condition mapping if instructed condition. Use genuine same-person/same-question pairs only for pair-ranking metrics. For unmatched atomic claims use single-claim scoring; never synthesize partners or assign mixed answer labels.
2. Establish question/context strata and native language; identify reading vs spontaneous, challenge intensity, polarity, duration/word counts, camera cuts, speaker visibility, exact source timebase and audio alignment without consulting held-out outcomes. Disclose mismatched topics/contexts instead of forcing balance.
3. Audit and quarantine **cross-corpus** identity aliases, source/derivative clip fingerprints and intervals, interviewer/events, near-duplicate/paraphrased claim families and repeated/translated text, including all exposed I3D and VeritasLab development and test materials. No zero-match lexical screen is proof of semantic disjointness. Keep groups indivisible and reserve enough independent target speakers for the preregistered endpoint.
4. Publish versioned numerical feature contracts with identical extractor specification, units, preprocessing, quality thresholds and adapter code hashes; establish availability on both datasets without inferring absent channels. Use #57 only with reviewed idiomatic face-motion tracks and matched support. Never substitute blendshapes for AUs or annotation presence for physical measurement.
5. Freeze source-only fit/calibration partitions, preprocessing, missing-feature abstention, model config, arm/feature list, thresholds, tie handling, neutral forecast, shortcut controls (question/length/duration/context only, as appropriately defined), and exclusions. Freeze the target blind manifest and isolated hashed scoring key with independent review. Binding these artifacts precedes inference. No held-out tuning or source/target retraining using target labels. Persist forecasts before opening the target key.
6. On the fixed matched support, report paired accuracy/ties for genuine pairs or single-claim calibration/discrimination, coverage/abstention/attrition, neutral and shortcut comparisons, Brier and speaker-clustered intervals (event clusters where linkage requires grouping). Report per corpus and question stratum, not pooled across endpoints. If any gate fails, no external score or eligibility inflation.

This inventory intentionally has **no freeze execution or model/label-key interface**; a future eligible cohort requires a separately reviewed version and authorized workflow, not an edited readiness switch. There are no external metrics to report, represented by JSON `null`, rather than manufactured zero accuracy.

## Reproduce the blocked inventory

`compatibility.json` pins the five existing public repository documents/inventories by SHA-256, publicly reported input digests from prior audits, and per-corpus evidence links. The external digests are receipts from those earlier public audits; this offline command checks their format, not the underlying private or absent materials. #62 and #63 are referenced by their explicitly pinned historical branch heads above, not by whatever is currently on develop; their owner-local private replays are not executable with this public checkout. This frozen v1 snapshot intentionally requires the version-specific date lock `SNAPSHOT_V1`; a later snapshot needs a separately reviewed version, not a date override. It verifies the five committed evidence digests locally, validates a strict aggregate-only schema, and enumerates all 42 directed decisions. It opens no external network source, private recording, claim text, feature rows, predictions, or target label keys.

From the repository root (Python 3.11+ stdlib):

```sh
python -m veritaslab.eval05 > /tmp/veritas-eval05-report.json
cmp experiments/eval05/v1/report.aggregate.json /tmp/veritas-eval05-report.json
python -m unittest discover -s tests -p test_eval05.py -v
```

The five local evidence files were verified byte-for-byte at the immutable original source commit `d05e8536efe81ccef972afdc891b2a1d183a3ae1` (`EVIDENCE_SOURCE_COMMIT_V1`). Normal checkout replay and CI intentionally fail closed on changed evidence bytes. If subsequent legitimate documentation changes make the current tree differ, reproduce v1 using the original commit's public files rather than editing receipt digests to match the new files. Archive only those existing Git objects into an isolated temporary directory and pass that directory as the evidence root:

```sh
EVIDENCE="$(mktemp -d)"
git archive d05e8536efe81ccef972afdc891b2a1d183a3ae1 \
  experiments/eval03/external-screen/polly-screen.json \
  experiments/box-of-lies/official-v1-inventory.json \
  datasets/mu3d-v1/README.md experiments/eval03/v1/README.md \
  datasets/transfer-v1/README.md | tar -x -C "$EVIDENCE"
python -m veritaslab.eval05 --evidence-root "$EVIDENCE" > /tmp/veritas-eval05-report.json
cmp experiments/eval05/v1/report.aggregate.json /tmp/veritas-eval05-report.json
```

This optional path does not trust a different revision or bypass validation: every pinned SHA-256 must still match exactly, and missing or modified files are rejected. The command needs the historical Git object locally (e.g. a non-shallow clone); the validator itself never fetches it or accesses the network. A substantive new evidence inventory belongs in a separately reviewed version, not an edited v1 receipt. No copies of the five documents are added to the repository.

The two original baseline reports mentioned in the PR verification are `reports/constant.json` and `reports/negation.json` (and their JSONL prediction streams), **not** the #62 paired or #63 panel aggregates. They are public, reproducible by the existing offline CI commands:

```sh
for mode in constant negation; do
    python -m veritaslab "$mode" > "/tmp/$mode.jsonl"
    cmp "reports/$mode.jsonl" "/tmp/$mode.jsonl"
    python -m veritaslab score "/tmp/$mode.jsonl" > "/tmp/$mode.json"
    cmp "reports/$mode.json" "/tmp/$mode.json"
done
```

The acceptance criteria are met for the documented blocker branch of #59 only. Keep real validation and #52 open. No paid resources, new outreach, agreements, private records, footage or per-person outputs in GitHub.
