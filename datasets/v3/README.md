# VeritasLab v3 — 200 public fact-checked claims

This **claim-only** corpus extends the ten-exchange v2 pilot without reusing its examples. It is not 200 verified interview clips, not a population test and not a lie detector. The immediate scientific question is whether a model can assign calibrated probabilities to independent factual propositions from text alone, after removal of the earlier negation/label shortcut. No output should be interpreted as intent, dishonesty, or a judgment of a speaker.

**Historical release.** For future runs use the [v3.1 corrected partition](../v3.1/README.md), which addresses the reviewed Obama employment claim-family overlap. Frozen v3 remains unchanged solely for source reproducibility and archived development pilot replay; v3 validation/test preparation is retired.

## Source and attribution

Rishabh Misra, [PolitiFact Fact-Check Dataset (2022)](https://rishabhmisra.github.io/datasets/politifact-fact-check-dataset/), DOI [10.13140/RG.2.2.29923.22566](https://doi.org/10.13140/RG.2.2.29923.22566), [Kaggle release](https://www.kaggle.com/datasets/rmisra/politifact-fact-check-dataset). The dataset creator identifies its license as [CC BY 4.0](https://creativecommons.org/licenses/by/4.0/). Original claim text and editorial verdicts: PolitiFact/Poynter Institute, attribution retained per row in `key/evidence.jsonl`. The selected excerpts and metadata are adapted by filtering, manually assigning polarity, adding IDs and creating grouped splits; no full articles, transcripts, videos or audio are redistributed. Attribution applies to these dataset files, not a blanket license for the rest of VeritasLab. Source archive SHA-256 `2ab7a2c567892cd2140d8efed46031c591e5b7e9d103cea2a04aae8fdb62f9c8`; extracted `politifact_factcheck_data.json` SHA-256 `0017ff31633ff2d5c03749f284ba68224b417c92446d7954a35badde6155ad44` (21,152 rows; downloaded 2026-12-24 UTC). The full upstream corpus is not stored here.

Labels are **inherited editorial verdicts**, not new independent adjudications. The 200 selected rows have canonical review URLs, speaker, claim date, media category, fact-checker, review date and original verdict. Only exact `true` and `false` were admitted; no conversion of mostly/half/pants-fire labels. The initial local source metadata check verified the Giuliani CNN case quote, speaker, and True ruling and found a source-list transcript link; this is not an independent fact-check or a verified timestamp. The completed bounded source audit checked all 200 published reviews (see below). Original media/time offsets are not established in this source release, so `transcript_url`, `start_ms`, `end_ms` are null and `media_status` is unverified. No invented questions/answers, interview timestamps or original-document URLs.

## Sampling and splits

- Manually inspected candidate statements from news, speech, television, radio and testimony (not anonymous social posts); selected distinct claim URLs and normalized claim texts. Excluded many first-person/vague fragments, incidental negations such as ranking abbreviations, and unclear/nested negation cases. Exacts from the released dataset are preserved except surrounding whitespace. Polarity is an explicit linguistic negation category, not a judgment of factual truth; `negative` includes explicit no/not/never/cannot/n't where relevant to the factual proposition, `affirmative` lacks them. The lexical classifier is reproducible and is **not** a full semantic parser. `selection.json` lists zero-based source row indices, manually curated, with 50 per cell; the archive hash pins the indices.
- 188 unique named speakers, maximum two cases each. Exactly the same medium distribution in each of four cells: 31 news, nine speech, five television, four radio, one testimony. The source's news category does not establish that an interview exists; 36 television/radio claims are possible spoken-media candidates, not verified clips. Most claims are US politics/economics/policy, with some science, sports and culture. This is not a representative population sample. Labels may reflect the fact-checker's contextual judgment, and claims may be recognizable or memorized.
- Groups are connected components of normalized speaker, exact calendar claim date (conservative proxy for shared event), explicit reviewed related-event tags and lexical near-duplicates (Jaccard ≥ 0.65 with ≥5 shared word tokens). `related-events.json` includes deliberately broad policy/entity clusters to reduce obvious leakage. Dates and related-event tags are approximations, not guarantees that every cross-date related event has been identified. Further manual event-adjudication is required before claiming fully independent holdout. 170 components. Fixed seed 20261224; 120/40/40 development/validation/test, exactly 30/10/10 per cell, no component/speaker/date/tag crossing splits. Do not mix v2 pilot results with v3.

| Cell | Development | Validation | Test | Total |
|---|---:|---:|---:|---:|
| True affirmation | 30 | 10 | 10 | 50 |
| True negation | 30 | 10 | 10 | 50 |
| False affirmation | 30 | 10 | 10 | 50 |
| False negation | 30 | 10 | 10 | 50 |

## Neutral and shortcut baseline

The v2 pilot negation heuristic got 7/10 correct. On v3 it is 103/200 (51.5%) and 20/40 (50%) on the test partition. The expanded explicit-negation rule gets exactly 100/200 and 20/40, by construction. Constant 0.5 has Brier 0.25, explicit negation has 0.50, legacy negation Brier 0.485 on all cases and 0.50 on test. This corpus report contains no LLM inference scores. The separate [development-only experiment in PR #21](https://github.com/ILayZ/VeritasLab/pull/21) used a 20-case subset; validation and test were not run. This accomplishes the targeted polarity balancing, not statistically independent real-world validation.

## Reproducible use

```sh
# Offline integrity checks (no provider or key usage)
python -m unittest discover -s tests -v
python -m veritaslab.dataset_v3 validate
# Rebuild from the extracted hash-pinned upstream JSONL; outputs must byte-match.
python -m veritaslab.dataset_v3 build /path/to/politifact_factcheck_data.json --output /tmp/veritas-v3-rebuild
# Isolated text-only preparation; no evidence-key read.
python -m veritaslab.dataset_v3 prepare --data datasets/v3 --split development > development-requests.jsonl
```

`prepare` reads only `blind/en.jsonl`, `split.jsonl` and `prompts/claim-only-v1.txt`. The blind file has ID, claim, and as-of date; it excludes source links, speaker metadata, media labels and verdicts. The date is needed for era-dependent claims. Actual entities and context in the text are retained when necessary for factual meaning; exact full speaker-name absence is validated, but recognition cannot be guaranteed. Never send `key/evidence.jsonl` or the author/source metadata to the model. The answer key is public in this repository; partitioning prevents local training leakage when respected, not pretraining contamination or an adversarial lookup. The previously added v2 exchange runner/metrics do not yet accept the claim-only v3 schema; a separate evaluation entry point must be reviewed before model calls. The new prompt defines `recognized` explicitly and omits directness, which cannot be assessed without the original question.

## Source audit

The opt-in `python -m veritaslab.source_audit_v3` utility reads the published fact-check pages with a minimum 10.1-second interval (honors robots.txt; no redirect/retry, stops on source denial/rate limit). It records a row per ID including missing/unattempted/error states, matching quote/speaker/editorial rating, context, cited source URLs and possible transcript/video links. Its evidence is only source provenance; candidate links are **not** verified clip URLs or timestamps. The [one-shot CI audit](https://github.com/ILayZ/VeritasLab/actions/runs/51477614212) completed on the frozen head `5ed47eb92bf2fed276b7e493d00f78fce7ae10a3` on 2026-12-24 UTC. No secrets, paid models, deployments or repository write permissions were used. Its one-shot trigger was removed after completion, so normal CI does not repeat the audit. DATA-02 remains open for transcript/time alignment and independent scrutiny of the labels; no real-world deception or multimodal performance claim follows from this corpus.

### Archived source audit

- 200/200 reviews checked; all 200 observed editorial ratings match the inherited labels. Quote, speaker and rating all match in 196/200: development 116/120, validation 40/40, test 40/40.
- All four development-only mismatches have now been manually resolved by targeted review-page rechecks, with no change to the inherited claims or verdicts: V3-5eba6ded215c997e, V3-8ca19efdbd8fddcb and V3-a843c424ecb70282 differed only in spaced ASCII double-hyphens vs typographic em dashes and normalized quotes/apostrophes; V3-66580ad45ec229c2 had no speaker anchor in the page header, but the official article heading and text attribute the statement to David Brooks. The original automated audit is immutable. Taken together these checks confirm metadata correspondence for 200/200, including the four manual dispositions, not independent factual truth. See [manual resolutions](source-audit/manual-resolutions.json), including hashes of the observed header quote, exact frozen claim and normalized text, plus the Bachmann article byline-date caveat.
- 43 records contain 46 candidate transcript/video URLs in the original audit. None were fetched or independently validated. Original media alignment is still 0/200.
- [Public metadata projection](source-audit/audit.jsonl) and [provenance and counts](source-audit/summary.json) preserve the verified IDs, statuses and editorial matches. Source links with potentially access-bearing/session/tracking query parameters are omitted from this public projection; the summary records the original artifact and audit hashes as well as the projection hash. Twenty-five cited URLs were omitted in total, including two of the original 46 transcript/video candidates; 44 candidates in 41 cases remain. The original GitHub artifact expires 2026-12-31. The archived public projection remains available after expiry, but reproducing it from raw requires that exact original ZIP. Before expiry the exact projection was reproduced offline with `python -m veritaslab.project_audit_v3 <artifact.zip> --output /tmp/veritas-v3-audit-projection`; both files byte-matched the committed versions. The utility checks the ZIP and original journal hashes and never prints/writes unfiltered URLs.
