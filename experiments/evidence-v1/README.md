# E1: does relevant evidence improve claim ranking?

**Status: protocol, code and driver only. No sources collected, Qwen3-4B not run, no results.**

Claim-only local models could not rank false claims: on 20 development claims
they flagged 0 of 12. E1 asks whether the missing ingredient is evidence. It
measures agreement with PolitiFact editorial verdicts, not intent or deception.

[`protocol.json`](protocol.json) holds every parameter and pins the inputs by
hash. The domain model is
[`veritaslab/evidence_ranking.py`](../../veritaslab/evidence_ranking.py).

## Design

Each claim is its own control and is sent once per arm, in a fresh context, with
[identical instructions](../../prompts/evidence-claim-v1.txt).

| Arm | Passages | What it isolates |
|---|---|---|
| `claim_only` | none | what the model knows already |
| `irrelevant_evidence` | an unrelated claim's passages, similar length | the effect of merely seeing text |
| `relevant_evidence` | passages from this claim's cited sources | the effect of evidence |
| `date_only` | no model; later claims ranked truer | the known date shortcut |

**This is an upper bound.** A fact-checker chose the cited sources while working
towards a verdict. A real retriever would do worse. If relevant evidence fails
here, retrieval work is hard to justify; if it succeeds, retrieval still has to
be tested.

## Domain model

| Concept | Rule it enforces |
|---|---|
| `Claim` | text, date and opaque related-event group; carries no label |
| `Source` | must say how its date is known |
| `Packet` | passages chosen by BM25, never by a person or a model |
| `Case` | one claim, its own packet and an unrelated donor packet; both predate the claim |
| `Cohort` | admitted cases, plus a recorded reason for every lost source and case |
| `Trial` | one request; its ID reveals neither case nor arm |
| `Forecast` | a strictly valid reply; malformed replies are never repaired |
| `Decision` | the outcome of the predeclared rule |

Labels enter only through `evaluate`, after the replies are fixed.

## Leakage rules

1. Fact-check sites, and any page whose path or text mentions a fact check, are excluded.
2. A source must have been available strictly before the claim date. Prefer an
   archive capture. Use a stated publication date only for fixed documents, such
   as a dated PDF, because live pages can change later.
3. The collector copies the full document text, does not pick excerpts and does
   not consult the verdict.
4. An irrelevant packet comes from a different group, predates the recipient
   claim and matches its wording less well than its own packet. It may still be
   loosely on topic, which would make the test conservative.
5. `groups.jsonl` is a label-free copy of the grouping, so planning never opens
   the evidence key.

## Decision rule

The primary metric is ROC-AUC for ranking false claims, with 95% intervals that
resample related-claim groups. An unusable reply counts as 0.5. Rules apply in order:

| Condition | Decision |
|---|---|
| Fewer than 40 claims in either class, or under 95% usable replies in any arm | Invalid run |
| Relevant beats **both** irrelevant and claim-only (both intervals above 0) | Advance to a new confirmatory set |
| Irrelevant beats claim-only | Stop: the gain comes from presentation |
| Either relevant-evidence gain has an upper bound below 0.10 | Stop: no useful gain |
| Otherwise | Inconclusive |

Requiring both gains needs no multiplicity correction. Reported but not gated:
false-claim recall when only the top 20% are reviewed, Brier score, citation
counts and the comparison with `date_only`.

**Why the date control is not a gate.** Later development claims are more often
true (exploratory AUC 0.63), and that check used these same labels, which favours
the control. All model arms see the same date, so the primary contrast already
holds it constant. Beating the date outright is underpowered here
(`python experiments/evidence-v1/power.py`, 52 claims per class):

| True AUC with relevant evidence | Beats claim-only | Beats irrelevant | Beats date-only |
|---:|---:|---:|---:|
| 0.65 | 71% | 74% | 4% |
| 0.70 | 95% | 97% | 15% |
| 0.80 | 100% | 100% | 71% |

These are approximate and slightly optimistic because they ignore clustering.
The confirmatory set must therefore be balanced by date.

## Limits

- Development data only. Its labels were used for earlier analyses, including the
  date check, so no result here is confirmatory. Validation and test stay unopened.
- 115 of 120 claims have at least one collectable URL (57 false, 58 true). Losing
  more than 17 false or 18 true claims to dead links or late dates makes the run
  invalid. Check attrition before running the model.
- The model may remember these public claims. Memory is shared by all arms, but
  it can hide a benefit from evidence.
- One small model is tested. Failure would not show that larger models fail.

## Model run

[`driver.py`](driver.py) runs Qwen3-4B on the CPU with the settings and download
URLs in `protocol.json`. It needs Linux x64 and Python 3.11.4 or later.

- **Isolation:** the staged folder holds no arm names, claim IDs or labels, and the
  run refuses any extra or changed file. This checks the inventory; it is not an
  operating-system sandbox.
- **Pinned files:** weights and llama.cpp must match their size and SHA-256.
- **One attempt:** failed calls are stored as null and never retried. There is no
  resume: an interrupted run is incomplete and cannot be scored. Report it before
  starting another.
- **Equal chance of a valid reply:** this llama.cpp build ignores numeric ranges in
  a schema, so the allowed probabilities (0.01 steps) and citation sets are listed
  explicitly. Otherwise formatting slips could differ between arms.
- **Time:** up to 360 calls with an 8-hour limit. The earlier claim-only run took
  about 10 seconds per call; prompts with passages will take longer.

## Procedure

```sh
# 1. List what to collect: claim_id, url, needed_before
python -m veritaslab.evidence_ranking worklist > /private/worklist.jsonl
# 2. Save sources privately, one JSON object per line:
#    id, claim_id, url, available_on, availability_basis, text
#    availability_basis is archive_capture or stated_publication
# 3. Freeze the requests and record the manifest hashes before any model call
python -m veritaslab.evidence_ranking plan --sources /private/sources.jsonl --output /private/plan
# 4. Copy the blind inputs to a new folder; prints planned_calls and stage_sha256
python experiments/evidence-v1/driver.py stage --plan /private/plan --output /private/stage
# 5. Run every request once, from the staged copy
python /private/stage/driver.py run --weights /private/Qwen3-4B-Q4_K_M.gguf \
  --server-archive /private/llama-b13678-bin-ubuntu-x64.tar.gz \
  --output /private/run --max-calls <planned_calls>
# 6. Score once
python -m veritaslab.evidence_ranking score --sources /private/sources.jsonl \
  --plan /private/plan --replies /private/run/replies.jsonl
```

Source text may be copyrighted: keep it, the crosswalk and the replies out of
Git, and publish only the manifests and the aggregate report. Any change to `protocol.json`, the prompt
or the module after step 3 is a new version of the experiment.
