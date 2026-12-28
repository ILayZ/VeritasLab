# How much can 50 unseen speakers tell us?

Issue #52 sets an acquisition minimum. Keep that gate unchanged. For a future paired study, 50 speakers would be useful for a feasibility check but would often miss a genuine 60% success rate. At that effect size, plan for 210 evaluable independent speakers if targeting 80% power under the assumptions below. Allow separately for exclusions before enrollment closes.

## Proposed planning scenario

Use one frozen model and one compatible endpoint. Select one matched pair per unseen speaker before scoring, randomize presentation order independently, and resolve ties by a precommitted fair coin. Assume independent speakers with a common probability of ranking the pair correctly. A positive result requires the upper tail of the exact symmetric two-sided 5% binomial test against 50% to be at most 2.5%. At 50 speakers this requires 33 correct rankings (66%). Power here counts only significant results in the intended direction.

| Assumed accuracy | Power at 50 | At 100 | At 200 | First N reaching 80% | From this N through 3,000 all reach 80% |
|---|---:|---:|---:|---:|---:|
| 53% | 4.4% | 6.6% | 11.4% | 2,189 | 2,228 |
| 55% | 7.7% | 13.4% | 26.2% | 786 | 820 |
| 60% | 23.7% | 46.2% | 78.7% | 199 | 210 |
| 65% | 50.6% | 82.8% | 98.8% | 90 | 97 |
| 70% | 78.2% | 97.9% | >99.9% | 49 | 54 |

Integer cutoffs make power dip when the required number of successes increases. Fix sample size before unblinding. The accuracy values are hypothetical. A failed test at 50 speakers would leave considerable uncertainty.

This calculation does not apply directly to the historical I3D macro average across questions. For multiple pairs per speaker, shared events, question weighting or comparisons against a learned baseline, simulate the actual grouped design and analysis before freezing it. Keep all #52 eligibility and separation requirements. Assigned conditions alone cannot establish intent.

## Reproduce with Python, NumPy and SciPy

```python
import numpy as np
from scipy.stats import binom

n = np.arange(1, 3001)
cutoff = binom.isf(0.025, n, 0.5).astype(int) + 1
assert np.all(binom.sf(cutoff - 1, n, 0.5) <= 0.025)
assert np.all(binom.sf(cutoff - 2, n, 0.5) > 0.025)
assert cutoff[49] == 33
for p in (0.53, 0.55, 0.60, 0.65, 0.70):
    power = binom.sf(cutoff - 1, n, p)
    first = n[power >= 0.8][0]
    stable = n[power < 0.8][-1] + 1
    assert stable <= n[-1]
    print(p, *(round(100 * power[i - 1], 1) for i in (50, 100, 200)),
          first, stable)
```
