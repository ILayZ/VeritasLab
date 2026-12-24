# VeritasLab v3.1 — corrected partition

**Use this version for future runs.** The 200 claims, dates, source IDs, inherited
PolitiFact editorial verdicts and overall class/media balance are byte-identical
to v3, which is retained for historical replay. This changes only the partition
and the relevant event-component metadata. Do not mix v3.1 holdout metrics with
v3 historical development-only diagnostics.

A reviewer found a related false, explicitly negative claim family about Obama
business/employment experience crossing the historical split: source rows
6768 and 11332 in test, 14239 in development. Despite differing word overlap
and subjects (the president vs the administration), all three are now tagged
`obama-business-employment` and grouped in development, to be conservative
about the possible policy/talking-point overlap.

Both former test rows move to development; two development false-negative
singletons, not among the 20 already-run experiment IDs or their component
members or manual-audit mismatch rows, move to test. The swap is deterministic
lexicographic ID order among eligible cases and independent of model scores.
This is not a new independent corpus or independent factual adjudication. Every
case remains public, and the moved development examples were available to corpus
designers. None belongs to the already executed 20-case subset. Do not claim a
strictly blinded or contamination-free holdout.

The exact four movements and protected IDs are in
[`report.json`](report.json). Counts remain 120/40/40 stratified across four cells,
50 cases/cell overall and identical overall medium distribution in each cell.
Components decrease from 170 to 169. The legacy negation-only test baseline
remains 20/40 and the explicit-negation baseline 20/40.

## Reproduce

```sh
# Exact offline rebuild from the hash-pinned historical v3 report and inputs.
python -m veritaslab.dataset_v3 revise --output /tmp/veritas-v31-rebuild
python -m veritaslab.dataset_v3 validate-revision --data /tmp/veritas-v31-rebuild
python -m veritaslab.dataset_v3 validate-revision
python -m unittest discover -s tests -v
# Prepare reads only blind text and split assignment; v3.1 is the default.
python -m veritaslab.dataset_v3 prepare --split development > development-requests.jsonl
```

Source provenance, attribution, license, limitations and four resolved metadata
discrepancies remain documented in [v3](../v3/README.md). Their dispositions do
not independently establish the truth of the claims or source-media alignment;
no original video, transcript timestamps or new inference were obtained.
