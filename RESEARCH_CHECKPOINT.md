# Reproducibility checkpoint — VeritasLab final sprint

This checkpoint binds a reviewed research snapshot and aggregate results, not
an operational model or an independent raw-media benchmark. Use
[RESEARCH_FINDINGS.md](RESEARCH_FINDINGS.md) for interpretation and
[NEXT_STEPS.md](NEXT_STEPS.md) for the future acceptance criteria.

## What is actually reproducible

`RESEARCH_CHECKPOINT.json` records the producing revisions, exact evaluated
numerical profiles and the public evidence pointers. `RESEARCH_CHECKPOINT.sha256`
binds the selected public code, protocols, aggregate results, reports and
documentation to the bytes at this checkpoint, including the JSON receipt
itself. The Git commit containing this checkpoint identifies the complete
repository tree; it cannot encode its own commit hash inside itself. The
metadata's integration/evidence-base revision is the preceding exact
develop commit, and original producing commits remain historical pins.
The base is develop commit `b46238218b9ad854f6c63ab1f16c6ce8b28a9896`.
Two final study artifacts are still **draft PRs, unmerged**; only the
documentation checkpoint is presented here. The JSON separately pins all
16 additive public files of exact draft heads #71/#72; these paths are not
included in the base-only hash inventory until actually integrated.
Hash verification does not itself rerun a model, prove the accuracy of human
review, or authenticate unavailable source material.

Publicly committed protocols and aggregate results can be checked without
any authorized private dataset access. Exact original numerical replay of
I3D predictions, the full fresh Holmes comparison, or the private panel
manifest requires the separately saved owner-authorized inputs; no original
media, private rows, masks, identifiers, per-case keys or private predictions
are added by this checkpoint. The report digests for a private object are
receipts, not download links or claims that the public test suite has access.
Public reconstructed claim/fixture archives from earlier PRs remain as
historical artifacts; they are not private I3D/panel inputs.

## Public offline verification

**The inventory is a historical snapshot, not an assertion about a later
`develop` tree.** A later README edit alone changes one inventory hash (for
example, PR #74 adds its own E1 README section). This does not invalidate the
archived research or imply a scientific regression. Never refresh a historical
hash merely to match the current working tree. Verify the exact reviewed
checkpoint commit in a separate archive. A new integrated-release inventory,
if wanted, is a distinct, separately reviewed artifact.

From the root of a full repository clone, set `CHECKPOINT_REV` to the **full
40-character reviewed checkpoint commit SHA** recorded in the corresponding
PR #73 verification comment (not a moving branch, `HEAD`, a tree SHA, or the
earlier evidence-base commit). The revision identifies both the inventory and
its target bytes; it cannot be self-pinned inside its own commit. For example,
the prior follow-up checkpoint is
`e2c5bed1bd30ebf20b651c62728d961579a8cec8`; select that revision to check that
historical version, not the latest one. Obtain the exact reviewed object before
attempting offline verification; no fetch takes place in these commands.
If approved history remediation makes an old object unavailable, verify an
already-authorized safe snapshot instead or report that historical check as
blocked; do not restore superseded private or granular artifacts to GitHub.

Run the following with an existing Python 3.11+ and FFmpeg for the decoder
smoke test; all new dependency installations and source retrieval are separate
actions. No model server, trained numerical model rerun, paid API, provider
account or new media is needed to verify public receipts/baselines and run
existing fixtures. If using the optional numerical profile, activate the
existing pinned virtual environment before this block.

```bash
(
set -euo pipefail
: "${CHECKPOINT_REV:?Set the exact reviewed checkpoint SHA}"
[[ "$CHECKPOINT_REV" =~ ^[0-9a-f]{40}$ ]]
test "$(git rev-parse --verify "$CHECKPOINT_REV^{commit}")" = "$CHECKPOINT_REV"
D="$(mktemp -d)"
trap 'rm -rf -- "$D"' EXIT
mkdir "$D/snapshot"
git archive "$CHECKPOINT_REV" | tar -x -C "$D/snapshot"
cd "$D/snapshot"
export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
sha256sum -c RESEARCH_CHECKPOINT.sha256
python -m unittest discover -s tests -q
for mode in constant negation; do
    python -m veritaslab "$mode" > "$D/$mode.jsonl"
    cmp "reports/$mode.jsonl" "$D/$mode.jsonl"
    python -m veritaslab score "$D/$mode.jsonl" > "$D/$mode.json"
    cmp "reports/$mode.json" "$D/$mode.json"
done
python -m veritaslab.dataset_v3 validate-revision
python -m veritaslab.context_v1 validate
python experiments/i3d/pair-01/audit.py
python -m veritaslab.eval05 > "$D/eval05.json"
cmp experiments/eval05/v1/report.aggregate.json "$D/eval05.json"

# Original public archive-specific checks (paths differ by archive).
sha256sum -c datasets/behavior-v1/SHA256SUMS
sha256sum -c experiments/llm/20261224-behavior-qwen3-local/SHA256SUMS
sha256sum -c experiments/i3d/face-03/SHA256SUMS
for p in experiments/llm/20261224-local-pilot \
         experiments/llm/20261224-guest-web-pilot \
         experiments/llm/20261224-v3-recognition-local \
         experiments/llm/20261224-v3-stronger-local \
         experiments/modalities/synthetic-v1; do
    (cd "$p" && sha256sum -c SHA256SUMS)
done
)
```

The lean default project has zero third-party packages. Hosted PR CI runs
on Python 3.12.16; scheduled/manual compatibility CI uses Python 3.11 and
3.13, not the cited PR runs. Lean tests skip optional numerical fixtures
where the modules are unavailable; to run
the full fixture suite use the common frozen extra with Python 3.12.16.
First resolve/install dependencies from the official package index if not
already present, using a separate exact checkpoint checkout or archive with
that revision's lockfile (not a later integrated checkout):

```bash
uv lock --check
uv sync --locked --extra experiments --python 3.12.16
```

Then run the same offline verification with the selected environment's
Python (for example activate `.venv/bin/activate` using its absolute checkout
path before the archive block). The question-shift historical
run used NumPy 2.5.5, not the common 2.3.5 package: see its separate
[requirements](experiments/i3d/question-shift/requirements.txt) and isolated
environment command in [the original README](experiments/i3d/question-shift/README.md).
The lock and exact direct dependency pins do not promise bit-identical
floating-point output on a different native platform/BLAS/runtime build.

## Public archival replay (no new model calls)

Original artifact README commands document how to check already-captured
response journals and restore exact runner source bytes:

- [v2 local score/reparse](experiments/llm/20261224-local-pilot/README.md)
  and [signed-out web captures](experiments/llm/20261224-guest-web-pilot/README.md).
  The parser compares existing public outputs; don't call guest models to
  reconstruct missing UI data.
- [v3 recognition](experiments/llm/20261224-v3-recognition-local/README.md)
  and [results](experiments/llm/20261224-v3-recognition-local/RESULTS.md);
  archive separate truth/recognition endpoints, no masked truth scores.
- [4B local](experiments/llm/20261224-v3-stronger-local/RESULTS.md) and
  [behavior prompts](experiments/llm/20261224-behavior-qwen3-local/RESULTS.md).
  The behavior score replay requires the exact historical Git object
  `c2783932bfb41074f6828d9a6652039829f2ad72` locally; that object is not in a
  shallow clone. It uses no model inference, but do not replace the pinned
  historical code with changing runner versions.
- Synthetic [face](experiments/modalities/face-events-v1/README.md),
  [cross-alignment](experiments/cross/synthetic-v1/RESULTS.md),
  [EVAL-03](experiments/eval03/v1/README.md), and
  [EVAL-04](datasets/transfer-v1/README.md) commands only regenerate invented
  fixtures. They are not new empirical results. Do not mix synthetic
  forecasts with independent factual evidence.
- The [EVAL-05 compatibility inventory](experiments/eval05/v1/README.md)
  checks its five pinned historical evidence files. If later documentation
  changes, use the exact original evidence commit and the documented
  `--evidence-root` option, not an edited digest. No external scoring.

The historical archive's 358-window `common.csv` and original `run.py` are
included in the public hash inventory. To independently reproduce the older
CNBC rank comparison without raw media, rank C (text) and A (voice)
ascending with average ties as percentiles over the full common support.
Use C percentile for text and mean(A,C) percentiles for text+voice; sort
score descending and source/start ascending, retain rows at least five
seconds apart within each source. A retained CNBC window matches the
archived target with at least half the target's duration in overlap. The
following offline check confirms the 24→4 rank improvement:

```bash
python - <<'PY'
import csv
from pathlib import Path
from collections import defaultdict
with Path("experiments/holmes/Holmes-ABCD/common.csv").open() as source:
    rows = list(csv.DictReader(source))
assert len(rows) == 358
for key in ("A", "C"):
    ties = defaultdict(list)
    for row in rows:
        ties[float(row[key])].append(row)
    rank = 0
    for _, group in sorted(ties.items()):
        percentile = (2 * rank + 1 + len(group)) / (2 * len(rows))
        for row in group:
            row[key + "pct"] = percentile
        rank += len(group)
for score, expected in ((lambda r: r["Cpct"], 24),
                        (lambda r: (r["Apct"] + r["Cpct"]) / 2, 4)):
    selected = []
    for row in sorted(rows, key=lambda r: (-score(r), r["source"], float(r["start"]))):
        start = float(row["start"])
        if all(row["source"] != other["source"] or
               abs(start - float(other["start"])) >= 5 for other in selected):
            selected.append(row)
    hits = []
    for rank, row in enumerate(selected, 1):
        start = float(row["start"])
        overlap = min(467.698875 + 4.9, start + 5) - max(467.698875, start)
        if row["source"] == "CNBC" and overlap >= 4.9 / 2:
            hits.append(rank)
    assert hits == [expected], hits
print("Archived CNBC ranks: text 24, text+voice 4")
PY
```

## Owner-local evidence verification

Only with previously authorized private archives, unpack into separate private
directories, verify their SHA-256 receipts and membership, and keep evidence
keys separate from inference. Re-score existing predictions or reconstruct
aggregate checks using the [pilot](experiments/i3d/pilot-v1/README.md),
[question-shift](experiments/i3d/question-shift/README.md) and
[paired](experiments/i3d/pair-01/README.md) documented entry points.
The paired audit has a public serialization mode above and separately checks
private row joins, 92 fold/arm metrics and intervals and 23 macro intervals.
The public committed pair report is minified and its private score replay
uses indent=2; separate digests identify the same parsed values.
Do not start a new `infer` run on an exposed test simply because a historical
README preserves its original reproduction commands.

For panel eligibility, verify the existing private manifest's exact digest
against its public aggregate receipt, then run
`python -m veritaslab.question_panel /private/manifest.json` and compare
its aggregate output to `experiments/question-panel-v1/aggregate.json`.
This evaluates admission gates, not a model score. A successful replay
does not increase the strict speaker count.

For final studies, the [Q4 audit](https://github.com/ILayZ/VeritasLab/pull/72)
uses existing owner-local source/features/pair receipts and predictions; it
fits no model. Detailed historical replay artifacts and original receipts are
archived privately, and only a sanitized coarse aggregate publication is
pinned here. A normal corrective commit cleans the current tree, not prior
commit objects, PR diff caches, mirrors or downloads. Historical exposure
is not erased. The owner has authorized squash integration of #72 and #73
after review and passing CI, not a normal merge that preserves superseded
histories in develop. This does not authorize history rewrite or purge.
Old GitHub PR refs may remain accessible even after squash integration.
The exact public projection may be verified separately; do not restore
withdrawn detailed outputs to GitHub. The [within-question study](https://github.com/ILayZ/VeritasLab/blob/2c90cf77f3a5eef1e81b73799c00525bb201f915/experiments/i3d/within-question/README.md)
uses the same original exposed partitions, exact matched held forecasts and
original keys. For verification, use its `score` and `project` steps on
existing saved within-question forecasts, not a new inference run. The two
public shards reconstruct the exact canonical report; see the metadata and
section below. Separately, independent public-source rebuilds reported in
[PR #72](https://github.com/ILayZ/VeritasLab/pull/72#issuecomment-8046086680)
and [PR #71](https://github.com/ILayZ/VeritasLab/pull/71#issuecomment-8046086372)
used fresh pseudonym keys and replaced only ID-dependent pins (and the Python
version pin for #71) in scratch, on Python 3.12.3 with pinned direct numerical
dependencies. #72 coarse projection byte-identically reproduced twice; #71
non-shuffled fitted-arm macro accuracy/Brier and single-response AUC matched
to four decimals. Pair AUC, shuffled/random controls and participant-bootstrap
intervals varied with ID allocation/order. The original owner-private key
and forecast/report bytes were not independently verified by those rebuilds.
The one fixed shuffled-label permutation per question, endpoint and
fit/calibration partition is not a permutation null distribution; the reported intervals omit shuffle variation.

For the fresh Holmes ranking, the owner-local archive and its internal
SHA256SUMS, five scoring inputs, comparison script, machine ranking report
and narrative report are pinned in the JSON receipt. With that archive, run
its `sha256sum -c SHA256SUMS` and documented primary `fusion/compare_fresh.py`
command in `REPORT.md`, then compare the result byte-for-byte with
`fusion/physical_fresh.json`. This exact ranking-only replay succeeded during
checkpoint review; no raw extraction or new inference was run.
A [separate owner-authorized Claude Code review](https://github.com/ILayZ/VeritasLab/pull/73#issuecomment-8046309101)
reports independently matching all 33 internal checksums and nine pinned
member hashes; all four ranking outputs were byte-identical. Face windows,
lexical cues and scene gates rebuilt from saved frame measurements and ASR
words also matched byte-for-byte, as did published counts and ranks. The
reviewer had no source recordings, so source-video extraction was not
independently verified.

Public media hash receipts and historic source links appear in the [Holmes
archive](experiments/holmes/README.md); current rights-cleared/authorized
copies stay private. A missing original recording is a blocker, not a
license to fetch another edit or reconstruct omitted content. Do not
silently replace an archived hash.

## Integrated verification at checkpoint

| Snapshot / evidence | Exact status |
|---|---|
| develop evidence base | `b46238218b9ad854f6c63ab1f16c6ce8b28a9896`, historical baseline and archive checks passed |
| #69 audit draft [PR #72](https://github.com/ILayZ/VeritasLab/pull/72) | `396fa089f698ded74f02779e56bf03f451f2630c`, [PR CI](https://github.com/ILayZ/VeritasLab/actions/runs/51672412960) passed, aggregate digest `7154ddbf0099b4a8b8912ddc71a6042c0ad1bf9d1afff84e0b49af132228c7c4` |
| #70 exploratory draft [PR #71](https://github.com/ILayZ/VeritasLab/pull/71) | `2c90cf77f3a5eef1e81b73799c00525bb201f915`, [PR CI](https://github.com/ILayZ/VeritasLab/actions/runs/51672426342) passed, canonical aggregate `546dae21652f4810a0c8727e04f476afa1781c62d2093ded5400f812ee6201fc` |
| Local exact combined base + two draft additions | 322 tests passed with optional numerical dependencies, original four baseline files byte-identical; no remote merge |
| Strict independent panel | Owner-local manifest validation replays exact public aggregate SHA `3e295fdd107509d1301a22ed4dd8edd891dfbe10a2e87516fe9987b745737eb0`; 4 candidate speakers / 6 contexts / 8 groups / 0 eligible of 50 |

Both cited study PRs have hosted PR CI success on Python 3.12.16 only.
Python 3.11/3.13 compatibility was not run on these exact reviewed heads.
The output-safety review fixes do not alter the original scientific protocol,
predictions or aggregate bytes. The exact original within-question executable
is retained as `run_frozen.py`; use the reviewed safety wrapper for ordinary
use. The corrected Q4 coarse projection remains byte-identical.
The exact two patches are add-only and disjoint (7 Q4 paths and nine
within-question paths). No merge of either was part of this verification.
To recreate the combined offline test snapshot using the already-present Git
objects, from the root of a full checkout, use the same exact historical
`CHECKPOINT_REV` chosen above. Extract its receipt from Git rather than copying
a potentially edited working-tree receipt. The base and study SHAs in the
block are for this version of the checkpoint; when verifying a different
historical checkpoint, follow that version's archived instructions.

```bash
(
set -euo pipefail
: "${CHECKPOINT_REV:?Set the exact reviewed checkpoint SHA}"
[[ "$CHECKPOINT_REV" =~ ^[0-9a-f]{40}$ ]]
test "$(git rev-parse --verify "$CHECKPOINT_REV^{commit}")" = "$CHECKPOINT_REV"
D="$(mktemp -d)"
trap 'rm -rf -- "$D"' EXIT
base=b46238218b9ad854f6c63ab1f16c6ce8b28a9896
q4=396fa089f698ded74f02779e56bf03f451f2630c
within=2c90cf77f3a5eef1e81b73799c00525bb201f915
git archive "$base" | tar -x -C "$D"
git archive "$q4" experiments/i3d/q4-audit tests/test_i3d_q4_audit.py | tar -x -C "$D"
git archive "$within" experiments/i3d/within-question tests/test_i3d_within_question.py | tar -x -C "$D"
git show "$CHECKPOINT_REV:RESEARCH_CHECKPOINT.json" > "$D/RESEARCH_CHECKPOINT.json"
(
  cd "$D"
  export PYTHONPATH=. PYTHONDONTWRITEBYTECODE=1 OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1
  python - <<'PY'
import hashlib, importlib.util, json
from pathlib import Path

meta = json.loads(Path("RESEARCH_CHECKPOINT.json").read_text())
for draft in meta["pending_draft_evidence"].values():
    for path, digest in draft["public_artifact_sha256"].items():
        if hashlib.sha256(Path(path).read_bytes()).hexdigest() != digest:
            raise SystemExit("Draft evidence digest mismatch: " + path)
folder = Path("experiments/i3d/within-question")
spec = importlib.util.spec_from_file_location("checkpoint_project", folder / "project.py")
module = importlib.util.module_from_spec(spec)
spec.loader.exec_module(module)
full = module.reassemble(folder)
expected = meta["pending_draft_evidence"]["within_question_exploratory"]["canonical_aggregate_report_sha256"]
if hashlib.sha256(full).hexdigest() != expected:
    raise SystemExit("Within-question canonical report digest mismatch")
print("Draft receipts and canonical aggregate OK")
PY
  sha256sum -c experiments/i3d/q4-audit/SHA256SUMS
  python -m unittest discover -s tests -q
)
)
```

This procedure doesn't fetch objects; obtain the reviewed Git objects normally
before attempting offline reproduction. After both study PRs are separately
reviewed, approved and merged, run the same receipt-check Python snippet and
Q4 checksum command on the integrated checkout (not an archive of the base),
verify exact study artifact hashes, rerun the full integrated suite and both
original baselines, and record new exact-head integration CI. Do not expect the
historical base/checkpoint inventory to match a later integrated README or
other changed files. Use the archived `CHECKPOINT_REV` for historical inventory
verification. Any later review changes require reevaluating/reconciling the
draft receipts in a new reviewed checkpoint revision, not silently replacing
archive digests or repurposing them as current-release hashes. Until that
separate integration, this documentation PR and the two study drafts remain
pending. Blocked scientific issues remain open.
