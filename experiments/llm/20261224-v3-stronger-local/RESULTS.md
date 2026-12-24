# Stronger local model result (historical development slice)

**Outcome: more parameters did not improve factual discrimination on this
protocol.** The 4B model returned 20/20 strict-valid JSON answers, but every
probability was exactly 0.5. This matches the constant baseline and the prior
Qwen2.5 1.5B arm. It did not flag any of the 12 false claims; it did not
falsely flag the eight true claims either, because it never made a decision.
False-claim precision and decided accuracy are undefined (null), not 100%.

| Arm | Valid | Brier ↓ | ROC-AUC ↑ | Correct / decided | False recall | False positive rate |
|---|---:|---:|---:|---:|---:|---:|
| Qwen3 4B Q4_K_M (new) | 20/20 | .250 | .500 | 0/0 | 0/12 | 0/8 |
| Qwen2.5 1.5B Q4_K_M | 20/20 | .250 | .500 | 0/0 | 0/12 | 0/8 |
| Gemma3 1B Q4_K_M | 20/20 | .455375 | .464 | 7/18 | 0/12 | 0/8 |
| Constant 0.5 | 20/20 | .250 | .500 | 0/0 | 0/12 | 0/8 |
| Explicit negation | 20/20 | .350 | .667 | 13/20 | 7/12 | 2/8 |
| Legacy negation | 20/20 | .400 | .646 | 12/20 | 5/12 | 1/8 |

Paired Brier model-minus-comparator (2,000 speaker-cluster draws, 20 distinct
speakers, seed 0, same common-valid support for each comparator):

- Prior Qwen and constant: 0.000, 95% interval [0.000, 0.000].
- Gemma: -0.205375, [-0.371125, -0.0435]. This is a conservative forecast
  outperforming overconfident errors, not evidence that the larger model
  identifies falsehoods.
- Explicit negation: -0.100, [-0.300, 0.100]; paired AUC difference -0.167,
  [-0.357, 0.055]. The skewed selected development sample rewards negation;
  this does not establish a generalizable truth test.
- Legacy negation: -0.150, [-0.350, 0.050].

All 20 answers self-reported recognition=false, like prior Qwen. No separate
recognition probe was executed here; this is only a self-report, not evidence
of absence of memorization. All returned finish_reason=stop; maximum reported
completion length was 81 tokens (cap 256), so the abstentions were not a
consequence of output truncation. The factuality prompt explicitly permits
0.5 when no evidence supports distinguishing truth from falsity. A future
protocol must test whether coverage can increase without degrading calibration
or introducing false positives; changing the prompt, decoding or model is a
new experiment and should be preregistered. The current result does not imply
all 4B models fail, nor does it test any validation/test examples.

## Run evidence

- Preregistration commit
  [29393f2](https://github.com/ILayZ/VeritasLab/commit/29393f2e5edb1e4e4902ff8f9bb3064264cbd7a5)
  and draft PR created 2026-12-24T10:10:32Z before the recorded run start
  2026-12-24T10:10:56.234795Z. Completion 10:14:22.075812Z.
- The model file was downloaded from the frozen official Qwen URL; exact
  size and SHA-256 verified locally before startup. The verified official
  llama.cpp archive was extracted into a disposable directory and the
  binary identified as b13678 commit 8fc662071. No weights/binaries uploaded.
- The frozen plan was staged with the four code files and three plan files
  only; execution validates this exact allowlist/hashes. No evidence key,
  crosswalk, previous results or labels in the inference workspace. The
  runner's own server ran only at 127.0.0.1:19213 and was terminated after
  the run. No remote inference, paid calls, credentials, retries or repairs.
- Independent offline verification reconstructed every request, checked the
  manifest, plan, request and journal hashes and reparsed the stored raw
  responses. Original and current request bodies are byte-equivalent in
  canonical form apart from the requested model alias. The historical
  artifacts and labels were not changed.
- All 20 calls valid; median latency 9,805 ms (range 7,296–15,116 ms;
  total per-request elapsed time 205.719 s). Prior smaller-model medians
  were 3,641.5 and 3,205 ms; different server thread counts and hosts mean
  these are recorded timings, not a controlled throughput benchmark.
- [Complete scores and intervals](results/score.json),
  [manifest](results/manifest.json), [summary](results/summary.json),
  [requests](results/requests.jsonl), [raw responses](results/predictions.jsonl)
  and [SHA-256 inventory](SHA256SUMS).

The checksum inventory covers the frozen plan, raw and scored results, driver,
scorer, experiment documentation, and repository replay test. The inventory is
a post-run archival integrity check (not the preregistration commitment);
`plan-manifest.json` independently binds the inference driver and runner code.
The archived outcome-specific `test_frozen_real_results_replay` was added after
inference as a regression check, not an acceptance criterion frozen before the
run. No plan, request, prediction, or score bytes were modified in this review.

Offline replay from repository root, no network/weights required:
```bash
P=experiments/llm/20261224-v3-stronger-local
(cd "$P" && sha256sum -c SHA256SUMS)
python "$P/score.py" --plan "$P/plan" --result "$P/results" --output /tmp/stronger-score-replay.json
diff "$P/results/score.json" /tmp/stronger-score-replay.json
```
If common runner modules change later, reconstruct their exact bytes from the
preregistration commit referenced above rather than rewriting the archived plan.
