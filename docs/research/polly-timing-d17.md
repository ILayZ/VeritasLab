# D-17: synthetic timing comparison (A-18 v1.2)

Agent: Dot | Sprint 10 | #129 | Synthetic only.

Protocol: [v1](https://github.com/ILayZ/VeritasLab/issues/129#issuecomment-8202944209), [v1.1](https://github.com/ILayZ/VeritasLab/issues/129#issuecomment-8204276068), [v1.2](https://github.com/ILayZ/VeritasLab/issues/129#issuecomment-8204943609), [C-10 plan acceptance](https://github.com/ILayZ/VeritasLab/issues/129#issuecomment-8208807978). This does **not** admit real data or replace D-13/M-13. No media or external I/O. F/T denote selection codes only, not truthfulness. The in-memory CSV test interface requires a synthetic receipt SHA-256 before parsing and SYNTH row/person identifiers; this is not an official CSV reader and cannot authorize a production adapter. An actual reader and input receipt check remain with Astra after C-10 review.

## Reproduce

Python 3.12.16; NumPy 2.3.5, SciPy 1.17.0, scikit-learn 1.8.0 (existing experiments extra). On a machine with these pinned dependencies:

```sh
python -m pip install '.[experiments]'
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m unittest discover -s tests -p test_polly_timing_synth.py -v
OPENBLAS_NUM_THREADS=1 OMP_NUM_THREADS=1 python -m veritaslab.polly_timing_synth
```

The standard no-dependency CI runs the selection/contract tests and explicitly skips numerical tests if the scientific dependencies are absent. No CI configuration change. Execute the numerical tests separately with pins before acceptance.

## Fixed conventions

- Every row with a known person or source participates in the graph even if excluded. A person key, a stripped full URL key, and a canonical video key occupy separate namespaces. Missing keys never form a shared bucket. Full stripped URL equality is required for pairing. Alias support is local parsing only: HTTP(S), no userinfo or explicit port; exact youtube.com/www.youtube.com/m.youtube.com watch with exactly one v, shorts and embed with no v query, youtu.be single path ID with no v query, and youtube-nocookie.com/www.youtube-nocookie.com embed. The 11-character ID is case-sensitive; malformed/ambiguous representations retain the full URL. The graph's representative is the lexicographically smallest tagged key in the component. The component order is sorted representatives, pair order sorted person key, and side order sorted unique synthetic row key, all independent of F/T and input row order.
- Exclude first missing person (one unit per row), then not exactly one F and one T, source mismatch/missing, invalid time (one unit per remaining person group); report disjoint row counts alongside those units. Exact timestamps are parsed with Decimal and converted to exact rational values before subtracting starts/durations; Fraction prevents context-dependent rounding. Floats are used only for model features. Touching endpoints count as nonoverlap.
- For each held group and all three models, train on all other pairs in both orientations. No centering or intercept. RMS on duplicated train only; default L2 at C=1, lbfgs tol 1e-7, 2000 iterations. Any zero/nonfinite RMS, nonfinite features/margins or convergence failure blocks the *entire* main comparison. Decision is signed margin before sigmoid; exact zero (including -0) scores 0.5. No tolerance.
- Fixed-forecast bootstrap PCG64(181001) draws 10,000 rows of G component indices uniformly with replacement, in one generator call. Each resample sums pair differences with multiplicity and uses the actual number of pairs. Linear .025/.975 quantiles; conditional on fixed OOF forecasts, not training variability.
- Separate PCG64(181002) draws one vector of G independent fair bits per replicate in sorted component order (1,000 replicates), flips targets by component, and fully refits all models. A failed replicate is counted once with the first failing fold/arm diagnostic; continue all draws. If any fail, return no distribution statistics. The diagnostic tests only the complete no-signal exchangeability scenario, not the incremental contribution of duration.
- Report paired both-minus-start percentage points, disagreements including ties vs choices, score wins/equalities, later/longer and sign counts. The nonoverlapping sensitivity separately refits on the nonoverlap subset with original components. Group deletion refits all variants on the remaining groups; any unsupported deletion makes that summary unavailable. These never replace the main comparison.

## Executed synthetic fixture

12 generated rows, six pairs, six components before aliasing, five after. No exclusions. Both 4/6, start (0 correct + five ties) 2.5/6, duration 4.5/6; later 3.5/6 and longer 4.5/6. Main +25 pp; disagreement 6, both wins 4, start wins 2. Conditional fixed-forecast 95% interval [-30, 66.6667] pp; 1,000 component-wide label swaps, zero failed replicates, median -8.3333 pp, central 95% [-41.6667, 66.6667] pp. Five component deletions refit, range [-10, 50] pp. Nonoverlap subset insufficient groups (also separately tested a fully nonoverlapping fixture). All figures are deliberately artificial and say nothing about real POLLY, deception or duration's benefit. Full CLI report is checked in as `polly-timing-d17-synthetic.json`.

SHA-256 of exact aggregate JSON from the pinned local run: `3616e769a50d4880df1f39d8f02710baf7ef02ca7278b11e773ae461a33110f9`.

C-10: independently check the fixture and predictions, component aliases/bridges, exact arithmetic, held-out isolation, paired denominator and swap/refit. No inference from these synthetic numbers.
