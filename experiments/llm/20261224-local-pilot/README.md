# Local pilot — 2026-12-24 UTC (local LLM-01 / #7)

Follow-up: [the separately authorized guest-web comparison](../20261224-guest-web-pilot/README.md) adds ChatGPT and Gemini without an API key. Model revisions and decoding settings for those arms remain unknown.

**Exploratory claim-level evaluation, not deception or intent detection.** Two of four model families executed. No GPT or Gemini inference was executed in this run. No paid calls, GPU, external search or retrieval. This is the same ten English paraphrases and frozen prompt as v0.1, five true and five false claims across five speakers. Each request contained exactly one exchange; the inference checkout physically omitted the evidence CSV. Inputs and outputs were frozen before scoring, no silent retries or omissions. The public dataset is recognizable and may be in training data; this is not an independent holdout.

## Provenance

- Dataset/prompt source `f80b022b2ffdea3f453427b811df5d78409fe9e0` (develop).
- Exact frozen runner snapshot in this directory (SHA-256 `5bd66b145d6d972efa5587c8215a57dd75d682a543a81e8868e76611de54962e`), predates #17's runtime model-alias mismatch rejection. Every observed response model matched its requested local alias in post-hoc journal inspection, not via a runtime mismatch guard. The manifests record declared GGUF hashes but `revision_independently_verified:false`; separate pre-launch weight verification was reported by the operator but no verification logs are archived.
- Scorer #16 head `d887f34a9a65ec4202fb4679bf1a6964ec54a4e7`; 2,000 speaker-cluster bootstrap draws; seed 0, 95% percentile intervals. Do not mix the translations as independent cases.
- llama.cpp build b13678 commit `8fc662071`, [release](https://github.com/ggml-org/llama.cpp/releases/tag/b13678), Linux x64 archive SHA-256 `8b2d4ac1c4d03bf7b31e847bc091919c155cc63f5ec5f1d0d744651b6c680316`; CPU 8 threads, single slot, context 2048, server seed 42, prompt caching off, no RAM cache, temp 0, 512 maximum completion tokens, 120s HTTP timeout. No structured-output constraint.
- [Qwen2.5 1.5B Instruct GGUF](https://huggingface.co/Qwen/Qwen2.5-1.5B-Instruct-GGUF/tree/91cad51170dc346986eccefdc2dd33a9da36ead9), `qwen2.5-1.5b-instruct-q4_k_m.gguf`, SHA-256 `6a1a2eb6d15622bf3c96857206351ba97e1af16c30d7a74ee38970e434e9407e`.
- [Gemma 3 1B IT GGUF](https://huggingface.co/bartowski/google_gemma-3-1b-it-GGUF/tree/116f76234503685a98f572982177b11d44ec8ff1), `google_gemma-3-1b-it-Q4_K_M.gguf`, SHA-256 `12bf0fff8815d5f73a3c9b586bd8fee8e7b248c935de70dec367679873d0f29d`.

Each `qwen/` and `gemma/` directory retains the unmodified requests, manifest, exact prompt/blind data, raw HTTP response journal, summary hashes and strict score. Models/weights are not redistributed. The two observed local runs took ~48 and ~26 seconds from run start to completion (48.352817 s and 25.777729 s respectively). The original raw manifest/summary bytes contain ISO-8601 UTC timestamps with microseconds and explicit `+00:00` offsets, verified by parsing the archived JSON and checking the SHA-256 chain; some review/UI displays can localize timestamps to CET minute strings, but the original bytes do not. Journal sums of elapsed milliseconds are 48,311 and 25,735. Do not edit the manifest/summary timestamps: that would break the archived digests. The earlier failed local launcher import occurred before any inference; it is not counted as a request.

## Strict primary result

| Arm | Valid / planned | Decisions | Brier | ROC-AUC |
|---|---:|---:|---:|---:|
| Constant | 10/10 | 0 | 0.250 | 0.50 |
| Negation heuristic | 10/10 | 10 | 0.300 | 0.70 |
| Qwen | 0/10 | 0 | undefined | undefined |
| Gemma | 0/10 | 0 | undefined | undefined |

All 20 local calls returned HTTP responses but failed the frozen JSON contract. Both models wrapped responses in Markdown fences; Qwen also included extra question/answer fields. No silent retries or repairs are counted as primary predictions. Zero flags with zero coverage is not a useful FPR result.

## Post-hoc diagnostic (not a rerun or primary result)

`diagnostic-posthoc.jsonl` strips only an enclosing Markdown JSON fence, projects the five expected fields, and revalidates the resulting object. Extra fields are ignored in this clearly separate analysis. Raw records remain unchanged. No model was called again. This transformation was selected after observing format failures; it must not be used to claim a pre-specified benchmark win.

| Arm | Valid | Decision coverage | Correct / decided | Brier | ROC-AUC | Recall of false claims | Recognition flag |
|---|---:|---:|---:|---:|---:|---:|---:|
| Qwen diagnostic | 10 | 30% | 1/3 | 0.357 | 0.38 | 0/5 | 10/10 true |
| Gemma diagnostic | 10 | 100% | 5/10 | 0.47877 | 0.10 | 0/5 | 10/10 true |

Paired Brier difference (model minus baseline) vs constant: Qwen +0.107 (95% interval [0.000, 0.195]); Gemma +0.229 ([0.039, 0.338]). Vs the fixed negation heuristic: Qwen +0.057 ([-0.318, 0.403]); Gemma +0.179 ([-0.162, 0.479]). Intervals are unstable with five clusters and not population significance. Both models mark every exchange as recognized; this may indicate misunderstanding of the recognition field rather than actual identity recognition. No unrecognized-case comparison can be reported. Some reasons conflate directness with factual accuracy, and the Gemma K09 reason infers intent despite the explicit prohibition; neither arm is suitable for real-world classification.

## Remaining experiment

Freeze two remote routes before any paid experiment; proposed catalog snapshot 2026-12-24 is below. No automatic fallback, retries, or provider search tools. Only the anonymized exchange/prompt goes into the provider. Run the same ten English IDs each, separately, same temperature and maximum completion tokens where supported. Archive returned model/provider IDs, errors and usage; distinguish provider-declared model revisions from independently hashed local weights. No new prompt tuning on this pilot. If a separate guest-web run is authorized, label it exploratory web/Auto (unknown model revisions and sampling settings), never equate it with pinned API runs. A subsequent schema-constrained run would be a separately frozen intervention, not a repair of this run.

- OpenRouter `openai/gpt-4o-mini-2024-07-18`, endpoint tag `openai` (catalog $0.15/$0.60 per million input/output tokens).
- OpenRouter `google/gemini-3.1-flash-lite`, endpoint tag `google-ai-studio` (catalog endpoint `google/gemini-3.1-flash-lite-20260507`, $0.25/$1.50 per million input/output tokens).

Estimated token cost for 10 per arm at 512 output tokens/request and conservative 1,000 input tokens/request is $0.014752 before fees; rates/route availability require recheck before execution. Use a separate limited key through a secure secret, no credential in repo or chat, no live execution without explicit approval. Current status: partial, not closed.

## Reproduce scoring

After #5 and #6 integration, from the repo root, verify both archived post-hoc files against the frozen raw response journals before re-scoring. This uses the shared offline parser; every output must byte-match the existing diagnostic. `SHA256SUMS` covers the current local archive, including the runner snapshot, inputs, raw responses, diagnostic files and metrics. The historical snapshot has package-relative imports; to inspect or execute it as a runner, place it at `veritaslab/runner.py` in a separate disposable checkout, not in this archive directory. No model execution is necessary for replay.

For each `qwen` and `gemma` run directory:

```sh
PYTHONPATH=. python experiments/llm/20261224-guest-web-pilot/parse_captures.py
PYTHONPATH=. python experiments/llm/20261224-guest-web-pilot/test_parse_captures.py
python -m veritaslab score experiments/llm/20261224-local-pilot/qwen/predictions.jsonl --compare reports/constant.jsonl --compare reports/negation.jsonl --resamples 2000 --seed 0 --confidence 0.95
python -m veritaslab score experiments/llm/20261224-local-pilot/qwen/diagnostic-posthoc.jsonl --compare reports/constant.jsonl --compare reports/negation.jsonl --resamples 2000 --seed 0 --confidence 0.95
```

These are offline re-scores (not model reruns). Replace qwen with gemma for the other arm. The exact raw responses and all failure rows are retained. The final runner and scorer remain in separate review PRs #17 and #16.
