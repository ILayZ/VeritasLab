# D-07: label-free pair comparability audit (#58)

This is an offline inventory diagnostic, separate from the frozen
question-panel-v1 eligibility pipeline. It neither admits a speaker nor
checks label correctness, consent, model outcomes, independent reviewer
identity, or cross-pair independence. It does not choose pairs, score models,
train models, or read any dataset by default. Keep all real inputs in private
storage, outside the Git checkout.

## Run

```sh
python -m veritaslab.pair_audit /private/pairs.json > /private/pairs-aggregate.json
python -m unittest discover -s tests -p test_pair_audit.py -v
```

Input JSON has exactly `schema: "veritaslab.pair-audit.v1"` and
`pairs: [[left, right], ...]`. Each side is an object containing only the
fields below. Null or omitted fields mean unknown; malformed values,
duplicate JSON keys, extra fields (including label or transcript text) and
duplicate unordered pairs with known digests are rejected. The CLI emits
only aggregate counters and a generic error on invalid inputs.

| Field | Meaning |
|---|---|
| `clip_sha256` | Lowercase SHA-256 of exact clip bytes. Distinct digests alone do not prove independent content. |
| `source_key` | Lowercase SHA-256 opaque key derived privately from the canonical recording identity. Normalize URL aliases and check actual recording identity **before** marking reviewed; the tool cannot prove canonicalization. |
| `source_span_us` | Full context/clip on the common source clock, half-open integer microseconds [start,end). |
| `clip_duration_us` | Positive integer microseconds of measured container duration, preliminary only. |
| `draft_word_count` | Positive integer word count from a draft/transcript/translation, preliminary only. |
| `language` | Source language token; normalized case/spacing, null or "unknown" if unknown. Use one canonical language coding convention. |
| `target_span_us` | Exact verified atomic answer interval on the source clock, enclosed within that side's source span. |
| `original_word_count` | Positive integer count of words in the original speech within that target, not translation, draft, or full clip. |
| `source_interval_reviewed` | Explicit true only after canonical source and complete context/source clock verification. |
| `target_interval_reviewed` | Explicit true only after exact target has been reviewed. |
| `original_text_reviewed` | Explicit true only after original language, spoken text alignment and original-speech count have been reviewed. |
| `comparability_key` | Opaque SHA-256 of the fixed, canonical *matching stratum*, privately derived from same speaker, event, interviewer, comparable question type, topic, polarity, stakes, delivery, challenge, etc. It is not a question/clip identifier; distinct contexts must still be disjoint. |
| `comparability_reviewed` | Explicit true only after all of those matching covariates are independently checked. |

Use the same time units/clock on both sides. Convert recorded decimal seconds
to integer microseconds without floating-point rounding; if precision is
unknown, keep the field unknown. The two sides can be swapped with identical
results. Exact inclusive caliper is `4 * max <= 5 * min` on integers, so
1.25 passes but any larger rational value fails even at large integer sizes.
Full source spans may touch but must not overlap on a common canonical
recording; different sources block reviewed comparability even if numeric
timestamps happen to match. A known target span outside its context blocks.

Synthetic shape example (not an actual recording):
```json
{"schema":"veritaslab.pair-audit.v1","pairs":[[{"clip_duration_us":4000000,"draft_word_count":20},{"clip_duration_us":5000000,"draft_word_count":25}]]}
```
This gives one preliminary "both" and zero reviewed pairs, since verified
original words, target intervals, canonical source identity, and comparability
reviews are absent.

`preliminary_screen_counts` classifies only the draft duration and word
ratios (both/duration_only/words_only/neither/unknown). It may show "both"
even if a technical or review blocker exists. It is not the final matching
rule. `reviewed_comparability_pairs` requires independently asserted review
flags, known equal source key and matching covariates, disjoint context
spans, distinct clip digests, known same language, and the same exact
caliper on the **reviewed target** duration and original-speech count. A
failed preliminary ratio does not override verified atomic measurements.
No missing value is imputed or passed. `blockers_nonexclusive` counts
per-pair reasons, not disjoint attrition. Reused clip count flags a possible
cross-pair dependency, not an independence guarantee: different clips may
still overlap across pairs or be linked by a speaker/event/source. Before
any actual cohort admission apply A-02, the separate question-panel
protocol, global cross-corpus deduplication, independent evidence and
alignment review, permissions and frozen unseen split. This tool deliberately
sets admission_evaluated, independence_evaluated and scored to false.

Only synthetic fixtures/tests belong in GitHub. Do not copy real IDs,
source URLs, labels, clip hashes, wording, private report links or real input
files into commits, issue comments, PR descriptions, or CI.
