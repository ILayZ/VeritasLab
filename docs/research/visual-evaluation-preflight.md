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
  unknown roles fall back to train majority. All other arms share primary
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
Local CLI aggregate SHA-256:
`e79d8a19124823177405011f99e43169b522a7af56bfeb7284a39ba332844c6c`.

Remaining gates: rights, fixed decoder/duration/rounding and lock,
independent review, private signed-off label-blind raw manifest and
reviewed frame masks. Real entry-point binding and attrition by label
after reveal must be reviewed separately, no real dataset invocation
is provided here. No tuning on RLT or published private records.
