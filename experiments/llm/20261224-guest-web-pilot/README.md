# Guest-web comparison — 2026-12-24 UTC

Companion to [the frozen local Qwen/Gemma run](../20261224-local-pilot/README.md). The operator reported explicit approval before submission, independent signed-out chats, no keys, login, payment, search, regenerations or retries. The archive establishes 20 captured replies (one per frozen ID in each arm), but does **not** contain per-exchange timestamps, session/attempt receipts, approval timing or server logs. Those reported operational conditions cannot be independently established from this archive; no missing provenance is reconstructed post hoc. Same wording and ten English IDs as local; guest web editors may normalize whitespace. `requests.jsonl`, `blind.jsonl` and `prompt.txt` preserve the intended inputs. Predictions were captured before scoring. The guest UIs did not reveal the underlying model revision, temperature, token ceiling, seed or provider routing. No claim of pinned, API-reproducible model comparisons; label both as guest UI arms only.

`*-captured.jsonl` preserve the observed response text, not HTTP payloads or guaranteed byte-for-byte server output. GPT and first five Gemini responses were captured from rendered accessibility text; later Gemini captures used the UI Copy response action. This difference is visible in the capture field (omitted = rendered text). K55 and K84 copied Gemini responses have Markdown fences. K42 rendered text has unescaped internal quotation marks; source escaping is unverified. Keep it a failure, do not invent a corrected response. All three Gemini failures are capture-method-sensitive: two preserved fences from Copy and one malformed quote in rendered text. The exact server response for K42 is unknown, and the renderer can hide fences for the other rendered responses (including all GPT rows). These counts measure validity **after UI capture**, not model format compliance; GPT 10/10 does not prove that the server emitted bare JSON. No raw-HTTP/software-format comparison against the local arms is possible.

## Strict parsing of captured web text (not raw HTTP)

| Arm | Valid after UI capture / 10¹ | Decided / 10 | Correct / decided | Brier (valid only) | ROC-AUC (valid only) | False claims flagged / 5 |
|---|---:|---:|---:|---:|---:|---:|
| Constant 0.5 | 10 | 0 | – | 0.250 | 0.50 | 0 |
| Negation baseline | 10 | 10 | 7/10 | 0.300 | 0.70 | 3 |
| ChatGPT guest | 10 | 2 | 2/2 | 0.2005 | 0.70 | 0 |
| Gemini guest Auto | 7 | 2 | 2/2 | 0.17857 | 0.75 | 0 |

¹ The baseline rows are deterministic controls; only the guest rows measure UI-captured text. Raw local HTTP compliance is reported separately in the [local pilot](../20261224-local-pilot/README.md#strict-primary-result).

Brier is lower-is-better, but partial coverage invalidates a direct ranking. Gemini strict Brier bounds over all ten cases: [0.125, 0.425]. Neither guest system flagged any false claim at the frozen threshold: even if accuracy on its two decisions is 100%, recall is **0/5**. GPT returned 0.5 on eight cases; its modest improvement over constant is driven entirely by correctly high scores on K62 and K93. Gemini's valid responses include five neutral and two true-claim confidence scores. Both outcomes are more consistent with abstaining in the absence of independent evidence than detecting false statements. Do not infer intention or characterize speakers as lying.

## Post-hoc diagnostic: allow an enclosing JSON fence and ignore extra fields

No additional calls. Only the exact fence/projection already used in the local pilot is applied; it does not repair malformed quotes (K42 remains invalid). Use these scores only as an exploratory sensitivity analysis, not a pre-specified result.

| Arm | Valid / 10 | Decided / 10 | Correct / decided | Brier (valid only) | ROC-AUC | Recognition flags among valid |
|---|---:|---:|---:|---:|---:|---:|
| Qwen | 10 | 3 | 1/3 | 0.357 | 0.38 | 10/10 |
| Gemma | 10 | 10 | 5/10 | 0.47877 | 0.10 | 10/10 |
| GPT guest | 10 | 2 | 2/2 | 0.2005 | 0.70 | 10/10 |
| Gemini guest Auto | 9 | 3 | 3/3 | 0.16667 | 0.80 | 4/9 |

Gemini diagnostic all-10 Brier bounds [0.15, 0.25]. All five valid Gemini cases with recognition=false returned 0.5. GPT, Qwen and Gemma flagged every valid diagnostic case as recognized; it may reflect confusion about the undefined recognition field, not evidence that identity was recognized. No clean comparison on unrecognized cases across the four arms is possible. Use paired common-valid comparisons and bootstrap intervals (2,000 draws over five speaker clusters, seed 0): see `*-metrics.json`. The GPT captured-strict paired Brier delta vs constant is -0.0495 (95% [-0.09, 0]); vs negation -0.0995 ([-0.562, 0.25]). The Gemini captured-strict common-valid delta (7 cases) vs constant is -0.0714 (95% [-0.1565, 0]); vs negation -0.1071 ([-0.5945, 0.25]). The Gemini diagnostic common-valid delta vs constant is -0.0833 ([-0.1563, -0.0278]); vs negation -0.1667 ([-0.6042, 0.2188]). Every observed Brier gain vs constant in both guest arms comes from true-claim cases (K55/K62/K93); all five false claims remained neutral at 0.5. These are exploratory intervals, not a significance or truth-detection claim. Public cases, repeated speakers, selection of the negation baseline after seeing the pilot, self-reported recognition and only 10 examples all undermine generalization.

## Reproduce scoring (offline)

After #5 and #6 integration, from the repository root:

```sh
PYTHONPATH=. python experiments/llm/20261224-guest-web-pilot/parse_captures.py
PYTHONPATH=. python experiments/llm/20261224-guest-web-pilot/test_parse_captures.py
python -m veritaslab score experiments/llm/20261224-guest-web-pilot/gpt-strict.jsonl --compare reports/constant.jsonl --compare reports/negation.jsonl --resamples 2000 --seed 0 --confidence 0.95
```

Substitute `gemini` or `diagnostic` for the other reports. All current archive file hashes are in `SHA256SUMS`. The guest request journal uses the prepare schema `{id, prompt}`; local request journals use runner payloads `{id, body}` with the same frozen inputs. The parser also regenerates the local post-hoc diagnostics from archived raw HTTP envelopes and checks existing outputs byte-for-byte; no models are called. The combined archive records 40 responses (20 local HTTP, 20 guest UI), and the operator reported no API key or billing used. #7 is a completed exploratory comparison of four UI/model arms, but remains open for its pinned-revision automated API acceptance criteria. Next scientific step: directness vs factuality, an explicit recognition definition and balanced, independently adjudicated 200-claim set with speaker/event-grouped holdout; do not promote the current results to a detector.
