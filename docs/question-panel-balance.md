# Question panel: length direction and event concentration (#84)

The 1.25 caliper limits how much two matched answers differ in length. It does not
show which label is longer. The speaker floor does not show how many events the
speakers come from. This optional report makes both visible:

```sh
python -m veritaslab.question_panel /private/manifest.json --balance
```

| Field | Meaning |
|---|---|
| `contradicted_longer_share` | How often the contradicted answer is the longer one, for words and duration. This is the paired accuracy of a rule that ignores content. 0.5 is balanced; near 0 or 1, length alone separates the labels. |
| `strict_eligible_events` | Inventory count of distinct events behind the eligible speakers. It is not the number of independent clusters (see below). |
| `max_speakers_in_one_event` | Size of the largest event. |
| `strict_eligible_interviewers` | Number of distinct interviewers. |

**Before splitting or resampling**, join all records connected by a speaker, event,
source or known duplicate, directly or through other records. Use each connected
group as one cluster. A speaker who appears in two events links them, so
bootstrapping event IDs alone would split that speaker. This report does not count
connected groups yet.

- Only strictly eligible pairs count. Each speaker has equal weight, and equal lengths count as half.
- With fewer than 10 eligible speakers the shares are `null`, because a small panel could reveal individual labels.
- The report does not change admission. `benchmark_ready` can still be true for an unbalanced panel. A pass threshold needs a separate decision made before any scoring.
- The default command and the frozen `experiments/question-panel-v1/aggregate.json` format are unchanged.
- A share of 0.5 does not rule out other shortcuts, such as topic, role or recording quality.
