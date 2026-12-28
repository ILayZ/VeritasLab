# A-11 / D-11 evaluation preflight (invented data only)

Refs #95, #97, #99; independent of the streaming adapter #101. This
implements private fold receipts, alternative group identifiers and the
registered 200-noise-matrix diagnostic using the existing D-10 fit and
QC functions. The CLI has no input argument: it creates only D-10 toy
pixels. No real D-11 execution, fitting or label access was performed.

- The strict support gate stops on fewer than 80 eligible clips, 24
  components or 20 clips per class. It rejects duplicate eligible file
  hashes. Real analysis parameters must equal 10 seeds, 8 folds, 10,000
  component bootstrap draws and 200 noise matrices.
- Freeze a private canonical receipt with all eligible feature rows,
  source digests, groups, labels, exclusions, transitions and fold
  membership before fitting. Only its SHA-256 is reportable. Verify
  both exact receipt hash and regenerated fold membership before fitting;
  no train/test leakage, no repeated OOF forecast. Underlying label-blind
  media manifest and reviewed masks remain separate prerequisites.
- Alternate component IDs are SHA-256 of UTF-8 "alt:" + primary ID.
  Same seeds, fold audit and original component bootstrap. Noise draws
  use one matrix per 20261230+i with identical features for random and
  component folds across all 10 seeds; repeat using the frozen plans.
- Role controls use only canonical witness/defendant categories;
  unknown roles fall back to train majority. Strict evaluation now
  requires an independently approved exact-string mapping receipt
  (raw category to witness, defendant, or explicit unknown) and its
  external hash. Every eligible raw category must be listed; the
  mapping is chosen and frozen by the protocol owner before revealing
  labels. It is not inferred by substring, and the plan binds both raw
  role strings and the mapping hash. Report eligible counts by
  canonical category including unknown. D-09 used a different binary
  role encoding and decision rule; do not compare its 77.69% directly
  to this learned train-role-frequency control. All other arms share primary
  support; unreviewed background unavailable as a whole. Publish only
  aggregate accuracy, balanced accuracy, component CIs, fold sizes,
  maximum group overlaps and control results.

## Reproducible synthetic run

```sh
python -m pip install --only-binary=:all: -r experiments/visual/requirements.lock
python -m unittest discover -s tests -p 'test_rlt_visual_eval.py' -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 MKL_NUM_THREADS=1 \
  python -m veritaslab.rlt_visual_eval
```

Actual run: CPython 3.12.16 and exact lock; 39/40 toy clips, 10
components, 10 seeds, 8 folds, 10,000 bootstrap draws, 200 noise
matrices. Compared the same invented D-10 features.

| Diagnostic | Result |
|---|---:|
| Face, random | 47.18% |
| Face, speaker-disjoint | 47.44% |
| Face, component-disjoint | 31.28% |
| Face, alternate component IDs | 33.08% |
| Primary drop | 15.90 pp [3.25, 30.00] |
| Alternate drop | 14.10 pp [0.26, 29.47] |
| Noise mean drop | 0.22 pp |
| Noise 2.5/97.5 percentiles | [-7.95, 7.69] pp |
| Noise drops >= observed | 0/200 |

The result is still **initial_signal_not_established**, and the real
support gate is false. The apparent drop and absence of an equally
large noise drop cannot override lack of initial signal, and the noise
diagnostic is not a formal p-value. These are invented inputs, not RLT
accuracy or evidence of deception. Fold receipt SHA-256:
`b6dc2ba51126ab3e28e01ac6d535e057c219c44718f40cd15ceb55989177244a`.
Historical CLI aggregate SHA-256 at 2124415 (before role-count field):
`e79d8a19124823177405011f99e43169b522a7af56bfeb7284a39ba332844c6c`.

Remaining gates: rights, fixed decoder/duration/rounding and lock,
independent review, private signed-off label-blind raw manifest and
reviewed frame masks. Real runner remains unimplemented: save the private exact fold receipt
in a separate prefit step, publish its hash, then pass that external
hash to the scoring step (the toy CLI deliberately makes both in
one invocation). Use the separately approved role-map receipt, and
validate the whole raw-role inventory in the blinded manifest, not just
eligible rows. After releasing the frozen label key, call the separate
aggregate-only attrition audit with the complete original label key;
it checks exact original coverage, disjoint exhaustive eligibility and
exclusions, and reports excluded counts per reason by proxy label.
This cannot alter eligibility. No real dataset invocation is provided here. No tuning on RLT or published private records.

## Claude review follow-up

The exact-lock synthetic rerun still has the same fold receipt and
all reported scientific diagnostics above. Added role counts: 19
witness, 20 defendant, 0 unknown. New aggregate SHA-256:
`756e87136d1298f060c0a97f4ce5dd34da5d9b1a5418f7a4172f3926398edd44`.
Four focused tests pass on Python 3.12.16 including role-map receipt
verification, missing mapping rejection, and full attrition accounting.
No real role mapping is approved here. Have A-11 approve the table
using only blinded role metadata and pin its digest before label access.

## Additional independent review follow-up

The toy CLI now rejects unexpected fixture roles using the explicit
`toy_witness` / `toy_other` map before any fitting. Unlike the real path,
its receipt intentionally remains over canonical toy rows, preserving the
published fixture identity; the real path binds the raw strings and an
externally approved mapping digest. The non-strict diagnostic without a
map treats raw categories other than witness/defendant as unknown for
the majority fallback; strict evaluation requires an explicit mapping.
The largest-component sensitivity uses D-10's first-in-digest-order
tie rule. In the toy fixture nine components tie for largest and both
the old and new rules select the same component. Five focused tests
pass, and the complete 200-noise exact-lock rerun reproduces the
`756e87136d1298f060c0a97f4ce5dd34da5d9b1a5418f7a4172f3926398edd44`
aggregate byte-for-byte; the frozen fold receipt is unchanged.
