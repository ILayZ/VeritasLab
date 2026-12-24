# Qwen3 4B development-only factuality comparison

Preregistration: compare the official Qwen3 4B Q4_K_M model against the
previous two small local models and constant / negation baselines on exactly
the 20 ordered, unmasked development cases in the archived LLM-03 truth plan.
Use the same factuality prompt, exact one-message schema, temperature 0,
seed 42, 256 output tokens, no retries, one request per ID. The model change
includes architecture, weights and chat template; Qwen3 nonthinking mode is
chosen before execution (server template kwarg, no extra message). This is
not an isolated parameter-count intervention, not untouched held-out accuracy,
and not evidence of deception. Public claims may be memorized. No recognition
probes in this comparison. Historical v3 labels/split are preserved for direct
comparison to #21, not replaced with the prospective v3.1 holdout.

Weights: [Qwen/Qwen3-4B-GGUF](https://huggingface.co/Qwen/Qwen3-4B-GGUF),
Apache-2.0, pinned HF revision
`bc640142c66e1fdd12af0bd68f40445458f3869b`,
`Qwen3-4B-Q4_K_M.gguf`, SHA-256
`7485fe6f11af29433bc51cab58009521f205840f5b4ae3a32fa7f92e8534fdf5`,
size 2,497,280,256 bytes. This is the official ungated Qwen quantization,
not the separately released Instruct-2507 model. Runtime: same
[llama.cpp b13678 release](https://github.com/ggml-org/llama.cpp/releases/tag/b13678)
as historical #21, exact Linux Ubuntu x64 CPU archive SHA-256
`8b2d4ac1c4d03bf7b31e847bc091919c155cc63f5ec5f1d0d744651b6c680316`,
size 24,821,060 bytes. Six CPU threads (rather than eight), 2048 context,
single parallel slot, no prompt cache or tools, loopback only; flags in
frozen plan. No model weights or executables in Git.

## Protocol

1. Generate the frozen plan from the original truth-plan artifact, verify
   input SHA and request inventory, and commit before inference. Freeze exact
   model/weights, request payload and runner/transport hashes.
2. Stage only the allowed inference files: this driver, frozen plan plus
   requests, and `veritaslab/{__init__,runner,recognition_pilot}.py`. The
   run command validates this exact allowlist/hashes. No labels, crosswalk,
   masked plans, or previous prediction data included in the inference
   directory. Weight/executable files remain separately verified.
3. Explicit execution starts a locally owned CPU llama-server from the
   hash-verified release archive, verifies its executable content against the
   archive, and requires readiness on loopback. Run exact 20 cases and
   persist all outcomes, including malformed/failure rows. No retries or
   repairs; failed preflight means no inference. Server terminated afterward.
4. Only after freezing the new result, score offline in the main repository.
   Use coverage-aware Brier, ranked ROC-AUC, decided correctness and false
   claim precision/recall/FPR, speaker-clustered intervals and paired deltas
   versus both previous models and neutral/negation baselines. No
   test/validation queries, no paid calls, no remote inference.

Example commands (from repository root, `P` is this experiment path):
```bash
P=experiments/llm/20261224-v3-stronger-local
python "$P/driver.py" freeze --source experiments/llm/20261224-v3-recognition-local/plan/truth-plan.jsonl --output "$P/plan-check"
diff -r "$P/plan" "$P/plan-check"
python "$P/driver.py" stage --plan "$P/plan" --output /tmp/stronger-inference
# Run only after frozen plan is committed and reviewed.
cd /tmp/stronger-inference
python driver.py run --weights /path/to/verified.gguf --server-archive /path/to/llama.tar.gz --output /tmp/stronger-result --execute --max-calls 20
```

The host may lack CPU/RAM, network access to public weights or a compatible
binary; reported blockers are not model scores. Never substitute another
model after the freeze without a new separately preregistered experiment.
