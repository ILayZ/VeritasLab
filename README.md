# VeritasLab

**Project closed on 31 December 2026.** No validated detector. The independent cohort had 0 eligible participants out of 50 required. See the [final report](docs/FINAL_REPORT.md) (Russian). Earlier plans and task lists are historical. No work is queued.

Research on prioritizing claims for review using language, voice and facial movement. A score describes a claim. It cannot establish intent.

- [Ten fact-checked cases](datasets/v2/README.txt) with English and Russian paraphrases of the same exchanges. Keep the [evidence key](datasets/v2/key/evidence.csv) outside inference.
- [Thirteen Holmes exchanges](datasets/v2/legacy/README.txt) from WSJ and CNBC for directness analysis only. The original four-model outputs are preserved.
- [Earlier CPU experiments](experiments/holmes/README.md) and [two Colab notebooks](notebooks). Archived notes retain their original language.


Use develop for integration and main for reviewed releases. See [research design](RESEARCH.md) and [roadmap](ROADMAP.md).

Final sprint: [scientific findings](RESEARCH_FINDINGS.md), [prioritized resumption plan](NEXT_STEPS.md), and [reproducibility checkpoint](RESEARCH_CHECKPOINT.md). The two final study PRs are linked by exact reviewed draft evidence receipts; see the checkpoint for their integration status. No validated detector.

## Run the offline pilot

From the checkout root with Python 3.11+ and no third-party packages, run

    python -m unittest discover -s tests -v
    python -m veritaslab prepare --lang en > requests.jsonl
    python -m veritaslab constant > constant.jsonl
    python -m veritaslab negation > negation.jsonl
    python -m veritaslab score negation.jsonl

Use --lang ru for a separate translation run. Send only the prompt value from one request at a time to an isolated session. Save one JSON object per line with id and numeric p_true in [0,1]. Preserve directness, reason and recognized fields for review. Score the frozen file with the same score command. The CLI works offline and makes no provider calls.

| English pilot | Decisions | Correct | Brier ↓ |
|---|---:|---:|---:|
| Constant 0.5 | 0/10 | N/A | 0.25 |
| Predict false for answers containing no, never or not | 10/10 | 7 | 0.30 |

A tie at 0.5 is an abstention for accuracy. All predictions count for Brier. Confidence on three wrong answers makes the heuristic worse than the neutral forecast by this measure. These are diagnostic baselines. No new model results are included.

## Planned: evidence-conditioned ranking

[E1 protocol](experiments/evidence-v1/README.md) tests whether relevant evidence helps rank false claims for review. No model has been run.

## Optional numerical experiments

The default project has zero third-party Python dependencies and the hosted
unit-test workflow stays on the standard library. The explicit
`experiments` extra pins the numerical stack for the I3D pilot and paired
classification experiments: NumPy 2.3.5, pandas 2.2.3, scikit-learn 1.8.0,
SciPy 1.17.0, CatBoost 1.2.8. Use the checked-in official PyPI lock with
Python 3.12.16 when reproducing those experiments or preparing new ones:

```bash
uv sync --locked --extra experiments --python 3.12.16
uv run --locked --extra experiments python -m unittest discover -s tests -v
```

Without the extra, `uv sync --locked` installs no project dependencies.
The historical [question-shift diagnostic](experiments/i3d/question-shift/README.md)
used **NumPy 2.5.5**, not the common 2.3.5 profile; it has its own direct
dependency pins and must use a separate environment for archived replay.
Numerical environment pins do not authorize any private data access or new
scoring, and are not a guarantee of byte-identical results across hardware,
operating systems, native libraries or Python builds.

## Expanded claim-only corpus (v3.1)

[200 balanced, speaker/event-grouped public claims](datasets/v3.1/README.md) (corrected partition; [historical v3](datasets/v3/README.md) retained for archival replay), separate from the ten-exchange pilot. Reproduce the corpus and baselines without network calls; original media and independent factual adjudication remain pending. Do not treat the corpus as a lie-detection benchmark.
