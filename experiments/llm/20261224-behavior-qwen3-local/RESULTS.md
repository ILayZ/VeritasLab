# Qwen3-4B local four-prompt diagnostic, 2026-12-24 UTC

Executed the preregistered 24-call diagnostic plan after frozen commit `1c0181d79effee468e32f47da76605ad5bfef800`. Six development cases (two legacy historical Q/A, four synthetic controls), each sent once in each of four prompt strategies, same input and output schema. Local CPU Qwen3-4B-Q4_K_M weights SHA-256 verified before launch, llama.cpp b13678; exact artifact hashes and flags in `runtime.json`. The stage file inventory in `stage-SHA256SUMS` was recorded before launch: only blind inputs, prompt files, plan and runner/transport code were staged; the separate annotation file was not copied into that directory. This is a staged-file inventory, not an OS sandbox attestation. One fresh single-message context per call, no prompt cache, no thinking mode, no retries, no paid requests. Server terminated when the exact cap completed. Scoring then ran offline with the annotation file from the original frozen repository.

All **24/24** replies were structurally valid with expected model alias. **55/72** dimension-level outputs satisfied the frozen evidence/abstention rule and **17/72** failed it (exact quote missing, non-verbatim, or empty for a decided label). A structurally valid model response is not a grounded decision. Median call elapsed time 18.33 s (13.77–25.02 s); run manifest from 10:14:53 to 10:22:20 UTC. All response records and failures are retained unchanged.

## Paired development comparison

Cells give correct / decided, with annotation support following the semicolon. Accuracy is conditional on a decided label with the required verbatim spans; annotation agreement, not truth/intent.

| Prompt emphasis | Directness (support 6) | Observable pattern (support 5) | Consistency (support 2) |
|---|---:|---:|---:|
| Direct | 5/6; 6 | 1/1; 5 | 2/2; 2 |
| Manipulation-pattern | 5/6; 6 | 0/1; 5 | 2/2; 2 |
| Consistency | 4/5; 6 | 0/0 (undefined); 5 | 1/2; 2 |
| Combined | 4/6; 6 | 1/3; 5 | 2/2; 2 |

Coverage respectively for directness is 6/6, 6/6, 5/6, 6/6; for patterns it is 1/5, 1/5, 0/5, 3/5; consistency is 2/2 all arms. The other four cases per arm have no comparable prior statement; all 16 such consistency outputs were valid UNKNOWN (unscored, not a correctness claim). One historical pattern case per arm lacked an explicit reference; these outputs are unscored as well. The report preserves both strata, every denominator and combined-vs-dedicated paired counts on common support.

Concrete diagnostic failures: the consistency-emphasis prompt classified the conflicting synthetic 120 vs 160 March count as CONSISTENT even while extracting both exact numbers. All four arms missed the provisional directness label on H-A3 despite the explicit statement that device D was no longer used. Three arms identified substitution in H-B7 but their corresponding quotes failed the exact-substring rule (capitalization changes or non-contiguous text). All arms failed the synthetic source-attack and status-appeal controls (mislabelled or missing required quotes). No post-hoc quote normalization, repairs, or rescoring were applied.

The direct emphasis gave better observed directness agreement than combined on the six common decided cases (5 vs 4); the combined arm grounded more pattern decisions, but only one of three matched the reference. The consistency-only arm was not superior to the other strategies on the two comparable controls. These tiny selected samples (both real cases from one interviewee, single reviewer labels; four artificial scenarios) give no reliable winning prompt, do not establish fact checking, and must not be used to judge intent/deception. The full 100-call development protocol remains frozen but was not executed. No holdout data used.

## Verify without model calls

From repository root, verify the current index and immutable run artifacts. The review hardened `score()` to reject a runner hash mismatch. Replay this original run with the pinned historical archive revision, not the updated runner. The following commands verify the historical manifest hash against the exact runner bytes before offline scoring; no model is started. Only this reproduction note has been updated after the original run; its raw data, manifest, frozen plan, report and staged inventory are unchanged.

```sh
sha256sum -c datasets/behavior-v1/SHA256SUMS
sha256sum -c experiments/llm/20261224-behavior-qwen3-local/SHA256SUMS
(
  set -eu
  replay=$(mktemp -d)
  trap 'rm -rf -- "$replay"' EXIT
  git archive c2783932bfb41074f6828d9a6652039829f2ad72 | tar -x -C "$replay"
  cd "$replay"
  python -c 'import json, hashlib, pathlib; p=pathlib.Path("experiments/llm/20261224-behavior-qwen3-local/results/manifest.json"); h=json.loads(p.read_bytes())["runner_sha256"]; actual=hashlib.sha256(pathlib.Path("veritaslab/behavior.py").read_bytes()).hexdigest(); raise SystemExit(0 if h == actual else "Runner hash mismatch")'
  sha256sum -c datasets/behavior-v1/SHA256SUMS
  sha256sum -c experiments/llm/20261224-behavior-qwen3-local/SHA256SUMS
  python -O -m veritaslab.behavior score --plan datasets/behavior-v1/diagnostic-plan.json \
    --run experiments/llm/20261224-behavior-qwen3-local/results > behavior-replay.json
  cmp behavior-replay.json experiments/llm/20261224-behavior-qwen3-local/results/report.json
)
```

All file digests and raw-response replay verified. The exact local weights and binary are not redistributed. The complete result report is an exploratory descriptive study only.
