# LLM-02: observable text behaviors (development protocol v1)

This separate development benchmark addresses issue #8, not factual truth, deception, intent, personality, or visual/audio cue detection. It does not use any v3/v3.1 holdout or any truth label. No model is asked whether the respondent is lying.

## Corpus and annotations

- 13 legacy anonymized English Q/A cases in `experiments/holmes/pairs.json`, with the complete existing archived question and answer preserved byte-for-byte apart from the `Q: ` and newline-`A: ` delimiters. These are one interviewee and two related interviews; they are not independent events. Existing comparison.csv labels were model outputs, **not gold** and are not used as labels.
- 12 explicitly synthetic development controls: six paired scenarios that contrast consistent/conflicting numeric statements, substitution of counts or entities, one-versus-two answers, source attack, status appeal, direct uncertainty, and same-versus-different time. Their claims are invented for rubric testing, not facts about real people. `prior_statement` is a same-speaker earlier text only where the synthetic scenario includes one; no prior context is fabricated for the historical exchanges.
- `blind.jsonl` contains only case ID, question, answer, prior_statement. `annotations.jsonl` is separate and never read by planning or inference. Historical classifications are provisional **single reviewer** development annotations with explicit answer quotes and rationales (not independently adjudicated). Ambiguous cases remain null. Synthetic labels are by construction. A score measures agreement with those annotations, not human truth. The label-specific exact substrings document observable grounds; they do not prove semantic correctness.
- Directness: 22/25 annotated (11 DIRECT, 7 EVASIVE, 4 PARTIAL); pattern 17/25 (10 NONE, 5 SUBSTITUTION, 1 SOURCE_ATTACK, 1 STATUS_APPEAL); consistency 5/25 (3 CONSISTENT, 2 CONTRADICTORY), all synthetic. A missing annotation is **unscored**, not negative and not silently interpreted as UNKNOWN ground truth. Report how often the model decided or abstained on these missing-label cases separately.

## Four paired strategies

Each arm has its own versioned emphasis file under `prompts/behavior-v1/` and shares one rubric, exact case input and strict response schema. All four arms return all three labels, so differences are paired on the same IDs. Dedicated emphasis does not change the target or output schema. Case order is shuffled with seed 42 and arm order rotated across cases; each call has one fresh user message. The full frozen plan is 25 × 4 = 100 calls; the separately frozen diagnostic subset contains six preselected cases (two historical, four synthetic) = 24 calls. Neither is a held-out test. The pilot cannot support population-accuracy claims or causal claims about prompt strategy; paired data are descriptive.

Observable patterns are narrow textual cues (substitution of the requested proposition; source attack instead of address; status appeal instead of requested evidence), not inferred manipulation. Directness is independent of literal truth. Consistency requires explicitly comparable prior same-respondent text with matching proposition, time and scope; a question's allegation is never a prior claim. No consistency label is assigned to the 13 historical cases and no factuality score is computed anywhere.

## Response, coverage and execution

One JSON object: `id`, `directness`, `pattern`, `consistency`, `directness_quote`, `pattern_quote`, `consistency_prior_quote`, `consistency_answer_quote`. Non-UNKNOWN labels require nonempty exact answer substrings; consistency additionally requires a prior-statement substring. UNKNOWN requires empty associated quotes. Evidence failure invalidates only the affected dimension, while schema/identity/transport failure invalidates the response. A verbatim span check is not semantic entailment; labels can still be wrong. No automatic repair, retries, or dropped failures. The score reports annotated support, explicit unknown abstentions, missing rows, invalid evidence, decision coverage and conditional accuracy over decided annotations; counts on unannotated cases are separate. Combined-vs-each-arm comparisons use common decided support and report both directions of discordance; empty support is null. Historical and synthetic strata have separate outputs. No p-values or bootstrap intervals for the tiny development sample.

Local execution is explicitly opt-in and loopback only, with the reviewed HTTP transport, exact cap, declared Qwen3-4B-Q4_K_M weights SHA-256, seed 42, temperature 0, max 512 tokens, JSON-schema-constrained response. The operator must independently verify weights and server configuration; the server's model alias is not proof of weight identity. Use a fresh single-context local server, no prompt-cache reuse/history, non-thinking mode, no remote endpoint. Plan-only and fixture modes do no model calls. Score replays raw responses and request hashes, supports a partially completed journal, and rejects altered/fabricated predictions that do not match the stored envelope. No key is required. Scoring also requires the recorded `runner_sha256` to equal the SHA-256 of the current `behavior.py` bytes (missing or mismatched hashes fail closed). This is an integrity check, not an attestation of the operator or transport. Older journals must be replayed with their pinned run revision; see the archived diagnostic [replay instructions](../../experiments/llm/20261224-behavior-qwen3-local/RESULTS.md).

## Reproduce

From repository root:

```sh
python -m veritaslab.behavior validate
python -m veritaslab.behavior plan --cohort full --provider local > /tmp/behavior-plan.json
cmp /tmp/behavior-plan.json datasets/behavior-v1/full-plan.json
python -m veritaslab.behavior plan --cohort full --provider fixture > /tmp/behavior-fixture.json
python -m veritaslab.behavior run --cohort full --provider fixture --plan /tmp/behavior-fixture.json \
  --output /tmp/behavior-fixture-run --max-calls 100 --execute
python -m veritaslab.behavior score --plan /tmp/behavior-fixture.json --run /tmp/behavior-fixture-run
```

The all-UNKNOWN fixture is a pipeline verification, not a local LLM result. All 100 fixture records should be structurally valid with zero decisions and null accuracy on every dimension. The fixture never looks at the annotation key.

To execute the 24-call diagnostic **only after reviewing the frozen plan and starting your authorized local server**:

```sh
python -m veritaslab.behavior run --cohort diagnostic --provider local \
  --plan datasets/behavior-v1/diagnostic-plan.json --port 19213 \
  --output /tmp/behavior-diagnostic --max-calls 24 --execute
python -m veritaslab.behavior score --plan datasets/behavior-v1/diagnostic-plan.json --run /tmp/behavior-diagnostic
```

These public annotations and historical inputs may be recognized by models. Before an independent future evaluation, recruit multiple annotators with a frozen rubric, resolve disagreements, use distinct speaker/event groups and new examples, then preregister a separately isolated holdout. Never use these results to label a person as deceitful.
