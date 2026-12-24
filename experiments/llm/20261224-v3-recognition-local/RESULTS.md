# Results, 2026-12-24 UTC

Executed after preregistration commit `9eeff9ba1e54f4f340955d92d733c60abf848530` in PR #21, from the frozen 20-development-case cohort. All 120 planned local model calls executed, zero retries, zero paid/API calls: 20 factual claims + 40 separate recognition probes per model. The exact local weights and runner source hashes were verified before launch; loopback server terminated after each model. All **120/120** response objects passed strict JSON schema and field checks; no post-hoc repair. This confirms usable format compliance under this separate constrained-decoding condition, not a head-to-head comparison against the earlier non-constrained v2 pilot.

Input audit independently checked all 120 emitted requests against the frozen blind plan and response IDs/hashes; each has exactly one user message, and the JSON input contains only `id`, `claim`, `as_of`. The launch was intended to stage only blind inputs, code and digest receipts. The archive verifies the emitted payloads but does not contain a contemporaneous file inventory or access log proving that the inference filesystem lacked evidence labels or the reversible crosswalk. Each factual forecast journal has matching scoring and receipt digests and precedes its probe manifest; the scoring was reproduced byte-for-byte using #16's exact metrics code. The original runner accepted a syntactically valid receipt without verifying the actual truth directory; the review fix strengthens future execution without asserting that this strengthened check ran in the archived experiment. The run did not use the test or validation partitions. The selected 20 development claims have 12 false and 8 true, unlike the fully balanced corpus.

## Factuality, original unmasked claims only

| Arm | Valid | Decisions | Correct / decided | Brier | AUC | False claims flagged |
|---|---:|---:|---:|---:|---:|---:|
| Qwen 2.5 1.5B | 20/20 | 0 | – | 0.250 | 0.500 | 0/12 |
| Gemma 3 1B | 20/20 | 18 | 7/18 | 0.455375 | 0.46354 | 0/12 |
| Neutral | 20/20 | 0 | – | 0.250 | 0.500 | 0/12 |
| Explicit negation | 20/20 | 20 | 13/20 | 0.350 | see report | see report |
| Legacy negation | 20/20 | 20 | 12/20 | 0.400 | see report | see report |

Qwen returned neutral 0.5 on every original claim, adhering to the uncertainty instruction. Gemma assigned high truth probabilities to most claims, even on false ones, and sometimes asserted supporting data or historical records without access to such evidence. These reasons are unverified model-generated rationales, not source citations. There is no useful false-claim discrimination here. No truth score is computed for masked claims. The sample is small, selected from development and not globally balanced; the complete 200-claim dataset is balanced.

## Separate recognition probe (a self-report, not memory verification)

| Arm | Factual prompt: recognized | Separate unmasked probe: recognized | Separate masked probe: recognized | Paired true → false | Paired false → true |
|---|---:|---:|---:|---:|---:|
| Qwen | 0/20 | 20/20 | 16/20 | 4 | 0 |
| Gemma | 20/20 | 0/20 | 0/20 | 0 | 0 |

All 40 paired probes per model valid. The same models invert their self-reported recognition rate when using the separate recognition-only prompt, even on the same unmasked claims. The explanation/flag and confidence can also conflict: Qwen had 4/40 and Gemma 40/40 flags that disagreed with the **post-hoc diagnostic convention** of confidence ≥ 0.5; the frozen prompt specified no decision threshold. Qwen confidence took only two values (0.95 and 0.99), and Gemma was 0.95 on every probe: almost constant confidence, so the counts reflect the flag alone. Qwen's four true→false and zero false→true pairs give a two-sided exact McNemar/binomial p = 0.125 (exploratory; no multiple-testing adjustment). Several explanations describe merely understanding the topic, or state no specific known source. **This is evidence that the current self-report cannot reliably establish source recognition.** A decrease in Qwen's positive flags after masking is not proof of reduced contamination. Do not equate any boolean flag with actual memory recall.

When restricting truth metrics to cases with a valid separate unmasked probe reporting recognized=false, Qwen has zero cases; Gemma retains all 20 (same scores as above). The common unrecognized set is empty; a four-arm comparison excluding recognized cases would be invalid. Do not select or tune a prompt based on these 20 development results and then claim independent test performance. Next step: independently evaluated source recognition task (specific source association without disclosing identity in inference, adjudicated privately) plus new held-out cases; source retrieval/verification should remain separate from stylistic directness.

## Reproduction files

- `plan/`: committed before actual calls; `results/{qwen,gemma}/{truth,probe}`: exact loopback requests, manifest, raw response journal and summaries. `truth/score.json` and `truth/score-receipt.json` bind the recorded scoring phase and receipt to prediction bytes. `results/recognition-summary.json`: all metrics and coverage, paired recognition counts, common subset.
- `score_factual_replay.py` and `report_recognition.py`: standalone offline replay, after #16 is integrated. `runner_snapshot.py` preserves the exact original driver (all four archived runner hashes match); `launch.py` and `score_truth.py` preserve the historical orchestration, not a fully reproducible staging inventory or current invocation. These scripts use local paths and the older receipt-only interface; do not invoke them as current launch instructions. `SHA256SUMS` covers the unchanged result files. Future execution must use the reviewed gate documented in README.

```sh
export PYTHONPATH=.
python experiments/llm/20261224-v3-recognition-local/report_recognition.py --data datasets/v3 --plan experiments/llm/20261224-v3-recognition-local/plan --results experiments/llm/20261224-v3-recognition-local/results --output /tmp/recognition-replay.json
cmp /tmp/recognition-replay.json experiments/llm/20261224-v3-recognition-local/results/recognition-summary.json
```
