# Benchmark runner (EVAL-01)

Run from the checkout root with Python 3.11+. The runner does not use or read
the evidence key. Its only inputs are the selected language's anonymous
exchanges and the unchanged `prompts/blind-v1.txt`. A probability estimates
claim factuality, not lying or intent.

## Preview a plan without credentials or network

    python -m veritaslab.runner --provider fixture --lang en --output runs/plan

The output directory must be new. It contains exact blind and prompt bytes,
one independent request body per ID, and a manifest recording hashes, runner
version hash, requested model/revision/route, decoding settings, caps, and
the ordered ID inventory. No predictions are present in a plan-only run.
If `--max-calls` is supplied, even a plan-only run must fit within that cap.

## Reproduce the neutral fixture (no network)

    python -m veritaslab.runner --provider fixture --lang en --output runs/fixture --execute --max-calls 10
    python -m veritaslab score runs/fixture/predictions.jsonl

The fixture is explicitly marked synthetic; its predictions are identical
to the constant 0.5 baseline. Scores should be computed only after the
prediction artifact is frozen. Real/partial runs require the failure-aware
scoring implementation in PR #16 to be integrated first. The same score
command then retains missing and failed cases in coverage and recall/FPR
denominators; valid forecasts alone contribute to conditional metrics, with
all-case Brier loss bounds reported separately. Do not edit/filter the journal
before scoring. See `docs/metrics.md` after #16 is integrated. CI invokes the unit tests for the fixture,
strict validation, isolation, plan reproducibility and failure retention,
alongside the original committed baseline reproduction checks.

## Local model run

Start a local OpenAI-compatible llama.cpp server separately, on loopback,
with no secrets, one fresh conversation per POST, no web or tools. Compute
the SHA-256 of the weights and supply the exact serving alias and digest
(the CLI cannot independently attest the server's actual weights).

    python -m veritaslab.runner --provider local --port 8080 \
      --model YOUR_SERVING_ALIAS --revision sha256:YOUR_WEIGHTS_SHA256 \
      --lang en --output runs/local-en --execute --max-calls 10 \
      --max-tokens 512 --temperature 0 --timeout 600

Only `http://127.0.0.1:PORT/v1/chat/completions` is supported for local
inference. The response's reported model must exactly match
the requested serving alias; a missing or different value is recorded as a
model_mismatch, not scored. Retain the serving executable revision and
configuration separately; neither a hash label nor a response model field
alone proves the provider served those exact weights.

## OpenRouter run (explicit live execution, may cost money)

First plan the run with the provider and revision, with no `--execute`.
Request the operator's authorization before any paid experiment. Use a
dedicated limited-balance API key injected into the environment privately
as `VERITASLAB_OPENROUTER_API_KEY`; never store it in config or pass it as an
argument, and never publish raw logs without reviewing them.

    python -m veritaslab.runner --provider openrouter \
      --model VENDOR/PINNED_MODEL_ID --revision PINNED_MODEL_REVISION \
      --route EXACT_PROVIDER_SLUG --lang en --output runs/openrouter-en \
      --max-calls 10 --max-tokens 512 --temperature 0 --timeout 120

When explicitly authorized, repeat this command with a *new* output
directory and `--execute`. The runner uses only OpenRouter's fixed
`https://openrouter.ai/api/v1/chat/completions` endpoint (no redirects,
proxies, fallback routes, search, or retries). It requests exact provider
routing, no fallback, supported parameters and denied data collection
as described in the [OpenRouter routing documentation](https://openrouter.ai/docs/guides/routing/provider-selection).
Provider availability, price, retention policy, model revision and
parameter enforcement must still be checked for a real experiment. A
requested revision is not independent proof of what weights were used.

The explicit call cap is checked before any request and max output tokens
are bounded. These bounds are not a billing guarantee, and the per-socket
timeout does not impose a total experiment deadline.

## Results and limitations

Every planned case receives one prediction record on a completed run,
including failures. Valid responses contain exactly the requested fields:
`id`, `directness`, `p_true` (finite number 0..1, not a string or boolean),
`reason`, and `recognized` (boolean). A valid 0.5 means abstain, not failure.
Invalid, incomplete, HTTP and transport responses have `p_true: null`
and a non-valid status. Escaped lone surrogates in the response envelope or
answer are invalid, not silently accepted as malformed UTF-8. No silent
retries, imputation or omitted cases.

Records preserve the response body as text (direct API key strings
redacted, bodies larger than 1 MiB rejected explicitly), HTTP or failure
status, reported model and provider when available, finish reason, request
and manifest hashes, and elapsed time. The transport does not log headers.
Raw records are untrusted; inspect them for secrets or identifying data
before committing. `runs/` remains ignored by Git.

A completed run has `summary.json` with count, outcome statuses and exact
artifact hashes; if interrupted, it does not. Per-case JSONL is flushed
after each attempt. Do not retry a partial run in place or silently replace
a failure. Keep the original and preregister a separately named rerun.

The request bodies are byte-reproducible when the prompt, dataset, model,
route and decoding parameters are identical: compare `requests_sha256`.
The manifest is a **run-instance** receipt, not a pure plan identifier:
`started_utc` (UTC ISO 8601 with microseconds) and `execution_requested`
can differ between runs, so `manifest_sha256` can differ even with identical
request bodies. For a full plan comparison also compare the declared revision,
endpoint, timeout, cap and remaining manifest fields except those two
run-instance fields. Actual model outputs may vary even with temperature zero. The public ten-case dataset is an exploratory
pilot, not a population test or proof of blind evaluation. Anonymization
does not prevent recognition. Check proposition scope and recognition
sensitivity manually and report failures and abstentions. Compare the same
IDs and language to both baselines only after freezing predictions.
