# E1: does relevant evidence improve claim ranking?

**Status: protocol, code and driver only. No sources collected, Qwen3-4B not run, no results.**

Claim-only local models could not rank false claims: on 20 development claims
they flagged 0 of 12. E1 asks whether the missing ingredient is evidence. It
measures agreement with PolitiFact editorial verdicts, not intent or deception.

[`protocol.json`](protocol.json) holds every parameter and pins the inputs by
hash. The domain model is
[`veritaslab/evidence_ranking.py`](../../veritaslab/evidence_ranking.py); the rules
shared by driver and scorer are in
[`veritaslab/evidence_run.py`](../../veritaslab/evidence_run.py).

## Design

Each claim is its own control and is sent once per arm, in a fresh context, with
[identical instructions](../../prompts/evidence-claim-v1.txt).

| Arm | Passages | What it isolates |
|---|---|---|
| `claim_only` | none | what the model knows already |
| `irrelevant_evidence` | an unrelated claim's passages, matched in number and length | the effect of merely seeing text |
| `relevant_evidence` | passages from this claim's cited sources | the effect of evidence |
| `date_only` | no model; later claims ranked truer | the known date shortcut |

**This is an oracle diagnostic, not a retrieval test.** A fact-checker chose the cited
sources while working towards a verdict, so the choice of sources can itself carry
the outcome. E1 asks only whether this model uses such hand-picked evidence better than
matched controls. Success would not show that a retriever works, and failure would not
rule one out. An independent retrieval arm is deferred to a separate preregistered study.

## Domain model

| Concept | Rule it enforces |
|---|---|
| `Claim` | text, date and opaque related-event group; carries no label |
| `Source` | is cited for its claim and has evidence of when its bytes existed |
| `Packet` | passages chosen by BM25, never by a person or a model |
| `Case` | one claim, its own packet and a matched, unrelated donor packet; both predate the claim |
| `Cohort` | admitted cases, plus a recorded reason for every lost source and case |
| `Trial` | one request; its ID reveals neither case nor arm |
| `Forecast` | a strictly valid reply; malformed replies are never repaired |
| `Decision` | the outcome of the predeclared rule |

## Source and leakage rules

1. A source must be one of the URLs listed for its claim in `citations.jsonl`.
   Fact-check sites, and URLs that mention a fact check, are always excluded. A page whose
   text mentions one is excluded unless a person clears it (see below).
2. It must have existed strictly before the claim date, shown in one of two ways:
   - `archive_capture`: a Wayback capture of the cited URL. The code checks that the
     page and the 14-digit timestamp match. Redirects to another URL are refused.
   - `fixed_document`: a dated PDF fetched from the cited URL. The code cannot check
     the printed date, so a second person must confirm it.
3. The retrieved bytes are kept and checked by SHA-256. The collector copies the full
   text without picking excerpts or consulting the verdict. **Code cannot confirm that
   the text was extracted faithfully or that the reviewer was independent.**
   A passage must share at least 2 content words and 30% of them with the claim.
   This is a heuristic, set without labels: it blocked three sample error pages for all 120
   claims and about 96% of unrelated political text. An error page that repeats the claim's
   words could still pass, so only responses with HTTP status 200 are accepted, and the
   audit below looks at the passages themselves.
   **The 30% is provisional** until the audit below. A passage is also capped at 1,200 bytes, and `plan` refuses any prompt that might not
   fit in the model context.
4. A repeated URL, document or text counts once per claim.
5. An irrelevant packet comes from another group, predates the claim, has the same
   number of passages and a word count within a 1.25 ratio, and shares no cited URL
   or document, even one mirrored at another address.
   None of its passages may meet the claim's own match threshold, and it must cover less of
   the claim's wording than the claim's own packet. A claim with
   no such donor is excluded and counted. The plan reports the achieved matching.
6. The committed inputs hold development claims only. `curate.py` is the one step that
   reads the original files containing verdicts and held-out claims.
7. Labels are opened twice: to attest that both classes are large enough, recording only
   yes or no, and to score, after every plan, stage and run receipt has been checked.

## Collecting the sources

[`collect.py`](collect.py) contacts `web.archive.org` only. In a five-URL trial against the
real archive, an earlier version collected three pages; each carried its capture time and
matched the listed digest. Start with `--limit 5` in a new folder and look at the result. It
needs `pdftotext` (poppler-utils), because 121 of the 743 URLs are PDFs.

- **Which capture:** the latest one with HTTP status 200 from before the claim's day. If it
  cannot be used, the next older one is tried, up to five. Nobody chooses captures by hand.
  The archive's search also returns lookalike URLs, so the collector asks for the 100 newest
  results, keeps the exact matches and then takes the newest five.
- **Refused captures:** if the archive refuses one (401, 403 or 451), that URL ends there and
  is listed as blocked. The refusal may be deliberate, so older captures are not tried.
- **Captures that keep failing:** network and server errors do not move the choice to an older
  capture until the same capture has failed in three separate runs at least an hour apart. A
  failure counts only if a capture collected earlier still loads right after it. Newer
  captures passed over are recorded with the reason, and `summary.json` counts these sources.
- **Same page, same capture:** URLs that differ in letter case or query order are treated as
  different pages. The reply must match the listed digest or carry the listed capture time;
  a conflicting time is always refused.
- **What is kept:** the original bytes, and the whole page's text including menus. The listed
  URL, time and digest are in `collection/attempts.jsonl`, with four reply headers: capture
  time, content type, encoding and archive file. Cookies are never stored.
- **Losses:** every URL that yields nothing is listed with a reason, such as no early
  capture, blocked by the archive or an unsupported file type. `only_other_urls_listed` means
  none of the 100 newest results was of the exact cited URL. An older exact capture may still
  exist, so report this count separately from `no_capture_before_claim`. The journal names
  the lookalikes under `other_urls`. Page scripts are not run, so pages that need them may
  have no text.
- **Resuming:** run the same command again after a stop. Untried URLs go first. Network
  faults are retried. `finish` refuses to run while URLs are
  untried or unreachable, unless you accept those losses explicitly. Every command first
  checks that the folder is still private, outside Git and not in use.
- **When the archive objects:** a requested wait of up to 10 minutes is respected in full. A
  longer one stops the run, and `collect` sends nothing until it is over. The run also stops
  when five different sites in a row are refused. Those refusals stay final, and running
  `collect` again goes on with other pages, so find out first why requests were refused. The
  only way to reconsider a refusal is a new collection in a new folder.
- **Speed:** one request every 4 seconds, about 1.5 to 2 hours if few retries are needed.

A PDF without an early capture can still be added by hand to the finished `sources.jsonl` as
a `fixed_document` with a second person's date check, before the next step.

## Human review pages

Both sheets below need **a person**, not an AI assistant: a model may have learned
PolitiFact verdicts in training. [`review.py`](review.py) turns a sheet into `review.html`,
one offline page that the reviewer opens in a browser. It shows one item at a time with the
full extracted text, and hides claim IDs, URLs, match scores and thresholds. The page holds
copyrighted source text, so keep it private.

The reviewer confirms a short statement, marks each item and saves a file. `apply` checks
that file and writes the marks into the sheet. It refuses an already marked sheet, so an
earlier reviewer's marks are never shown or replaced; make a new sheet in a new folder
instead. Every generated page has its own ID, so progress remembered by the browser and
saved files work only for that page. The code cannot verify that the statement is true.

## Pages that mention a fact check, before the audit

A normal article can be flagged only because its site menu says "Fact Checker".
`flag-sheet` lists each such page once, with every mention in context. Someone who has not
seen the verdicts marks `keep`:

- **true** only if every mention is a menu, link or other boilerplate, and the page reports
  no fact-checker's finding. Open the stored document to check.
- **false** otherwise, including whenever it is unclear.

`audit-sheet` refuses to start until every listed page is marked. Decisions are tied to the
exact page text and carried into the audit and the plan, and the numbers kept and dropped are
reported. This step relies on judgement: code cannot confirm that a kept page is clean.

## Threshold audit, before freezing

Paraphrases and numerical tables can be relevant while sharing few words with a claim.
Once sources are collected, compare thresholds of 20%, 30% and 40%:

1. `audit-sheet` lists each admissible source with its closest passage, in random order.
   It hides match scores and thresholds.
2. Someone who has not looked up the verdicts marks `relevant` true or false, opening the
   stored document when the passage alone is unclear. **They must mark all of the first 200
   rows. If fewer than 50 of those are relevant, they mark the whole sheet.** Only these rows
   count, so the reviewer cannot stop early or pick rows. **Relevant** means the source gives
   information that would help someone check whether the claim is correct, whether it
   supports or contradicts it. Sharing a topic, a name or a few words is not enough.
3. `audit` reports, per threshold, the relevant sources rejected, irrelevant ones kept,
   claims with passages, final cases and exclusions. It never opens labels or model output,
   and refuses a sheet whose claims, passages, sources or protocol have changed. It records
   the result once, as `threshold_to_freeze`.

**Rule, fixed before any source was collected:** use 20% if 30% rejects more than 10% of the
relevant sources in the required rows, or leaves fewer than 80 cases, which makes 40 per
class impossible. Otherwise keep 30%. The 40% option is only for comparison. **If
nothing in the required rows was relevant, E1 stops**, whatever threshold is reported.

Run one audit only. Post `sheet_sha256` and `flags_sha256` publicly before anyone starts marking, and
`audit_sha256` as soon as `audit` finishes. The code cannot detect a second audit with
different marks; these public records are what would reveal it.

If the result is 20%, change only `min_claim_coverage` in `protocol.json`. `plan` recomputes
the audit and refuses any other threshold or any other protocol change.

Eighty cases are necessary but not sufficient, so `attest` still checks both classes. **If it
says no, E1 stops.** The threshold is not changed again, because labels must not influence it.

## Decision rule

E1 is an **exploratory screen**: it decides whether a confirmatory study is worth
building. It cannot confirm that evidence helps.

The primary metric is ROC-AUC for ranking false claims, with 95% intervals that
resample related-claim groups. An unusable reply counts as 0.5. The two gains are
relevant minus irrelevant evidence, and relevant evidence minus claim-only. Rules
apply in order:

| Condition | Decision |
|---|---|
| No admitted claims, fewer than 40 in either class, or under 95% usable replies in any arm | Invalid run |
| **Both** gains have intervals above 0 and estimates of at least 0.10 | Advance to a new confirmatory set |
| Either gain has an upper bound below 0.10 | Stop: no useful gain |
| Otherwise | Inconclusive |

If irrelevant evidence beats claim-only, the report says so
(`presentation_effect_observed`). That does not show that the whole gain comes from
presentation, so it does not decide the outcome.

Also reported, but not deciding: exclusions, number of independent groups, matching in
words and in actual prompt tokens (the 1.25 limit applies to words only),
false-claim recall when only the top 20% are reviewed, Brier score, citation counts and
the comparison with `date_only`. Later development claims are more often true
(exploratory AUC 0.63). All model arms see the same date, but this does not remove
date-related differences in which sources were available. Any confirmatory set must be
balanced by date and compared with the date baseline before claims about real triage.

### Chance of each decision

From `python experiments/evidence-v1/power.py`, which runs the real rule on simulated
scores with 52 claims per class and controls at AUC 0.50:

| True AUC gain | Advance, ideal scores | Advance, 1% lost replies | Advance, 3% lost replies |
|---:|---:|---:|---:|
| 0 | <1% | 1% | 1% |
| 0.10 | 26% | 14% | 10% |
| 0.15 | 60% | 38% | 26% |
| 0.20 | 90% | 69% | 46% |
| 0.25 | 99% | 90% | 64% |

The last two columns also use grouped claims, probabilities rounded to 0.1 and 20% neutral
replies. Those are assumptions, not measurements of Qwen3-4B. The gain is the one built into
the simulated scores; rounding and neutral replies shrink the observed gain, for example
from 0.20 to 0.17. **Lost replies matter most:** at 3% lost, 29% of runs fail the 95%
usable-reply rule and are invalid, against under 1% of runs at 1% lost. With 40 claims per
class and 1% lost, a true gain of 0.20 advances 56% of the time. An inconclusive result is
likely unless the effect is large, and it is not evidence that evidence fails to help.

Intervals treat the irrelevant-evidence assignment as fixed. A packet may serve two
claims, so they do not cover uncertainty from choosing different donors.

## Limits

- Development data only. Its labels were used for earlier analyses, including the
  date check, so no result here is confirmatory. Validation and test claims are
  never planned, sent to the model or scored.
- 115 of 120 claims have at least one collectable URL (57 false, 58 true). Losing
  more than 17 false or 18 true claims to missing captures, late dates or a lack of
  matched donors stops the experiment before any model call.
- The model may remember these public claims. Memory is shared by all arms, but
  it can hide a benefit from evidence.
- One small model is tested. Failure would not show that larger models fail.

## Model run

[`driver.py`](driver.py) runs Qwen3-4B on the CPU with the settings and download
URLs in `protocol.json`. It needs Linux x64 and Python 3.11.4 or later.

- **Isolation:** the staged folder holds no arm names, claim IDs or labels, and the
  run refuses any extra or changed file. This checks the inventory; it is not an
  operating-system sandbox.
- **Receipts:** `run` and `score` need the hashes you registered beforehand, for example
  in the GitHub issue. The scorer accepts only a complete run whose requests, order,
  settings and recorded responses all match. The receipts are unsigned: they catch
  mistakes and altered files, not someone fabricating a whole run.
- **Context and memory:** `preflight` counts real tokens for every request, chat template
  included, and refuses more than 7,936 (8,192 minus the 256-token reply). It then sends
  one invented prompt at least as long as the longest planned one, with a full-length reply,
  and records peak memory, swap and time. A machine that is too slow can hit the 300-second
  limit per call or the 8-hour limit per run, and those calls count as lost. It asks nothing about a planned claim. `run` repeats the token check before its
  first call. Run `preflight` on the machine that will do the run.
- **Pinned files:** weights, llama.cpp and its server program must match their SHA-256.
- **Privacy:** outputs are readable only by you, and are refused inside a Git repository
  or a folder other users can change.
- **One attempt:** failed calls are stored as null and never retried. There is no
  resume: an interrupted run is incomplete and cannot be scored. Report it before
  starting another.
- **Equal chance of a valid reply:** this llama.cpp build ignores numeric ranges in
  a schema, so the allowed probabilities (0.01 steps) and citation sets are listed
  explicitly. Otherwise formatting slips could differ between arms.
- **Time:** up to 360 calls with an 8-hour limit. The earlier claim-only run took
  about 10 seconds per call; prompts with passages will take longer.

## Procedure

```sh
# 1. List what to collect: claim_id, url, needed_before
python -m veritaslab.evidence_ranking worklist > /private/worklist.jsonl
# 2. Collect into /private/sources. Repeat `collect` until nothing is pending.
python experiments/evidence-v1/collect.py collect --output /private/sources --collector <name> --limit 5
python experiments/evidence-v1/collect.py collect --output /private/sources --collector <name>
python experiments/evidence-v1/collect.py finish --output /private/sources --collector <name>
#    documents/<sha256> holds each retrieved file, and sources.jsonl has one object per document with these fields:
#    id, claim_id, cited_url, kind, retrieved_url, available_on, date_evidence,
#    document_sha256, text, text_sha256, http_status, collector,
#    reviewer (null for archive captures)
# 3. Judge flagged pages. The reviewer opens /private/flags/review.html and saves the marks.
python -m veritaslab.evidence_ranking flag-sheet --sources /private/sources --output /private/flags
python experiments/evidence-v1/review.py page flags --sources /private/sources --folder /private/flags
python experiments/evidence-v1/review.py apply flags --folder /private/flags --marks e1-flags-marks.json
# 4. Audit the match threshold. Register sheet_sha256 and flags_sha256 before the reviewer
#    opens /private/audit/review.html, and audit_sha256 after `audit`. Update protocol.json
#    only if the audit chose 20%.
python -m veritaslab.evidence_ranking audit-sheet --sources /private/sources \
  --flags /private/flags --output /private/audit
python experiments/evidence-v1/review.py page audit --sources /private/sources --folder /private/audit
python experiments/evidence-v1/review.py apply audit --folder /private/audit --marks e1-audit-marks.json
python -m veritaslab.evidence_ranking audit --sources /private/sources --audit /private/audit
# 5. Freeze the requests. Register the printed plan_sha256.
python -m veritaslab.evidence_ranking plan --sources /private/sources --output /private/plan \
  --audit /private/audit --audit-sha256 <audit_sha256>
# 6. Curator: confirm both classes are large enough; if not, stop
python -m veritaslab.evidence_ranking attest --sources /private/sources --plan /private/plan \
  --plan-sha256 <plan_sha256>
# 7. Copy the blind inputs. Register the printed stage_sha256.
python experiments/evidence-v1/driver.py stage --plan /private/plan \
  --output /private/stage --plan-sha256 <plan_sha256>
# 8. Check token counts and memory, from the staged copy
python /private/stage/driver.py preflight --weights /private/Qwen3-4B-Q4_K_M.gguf \
  --server-archive /private/llama-b13678-bin-ubuntu-x64.tar.gz \
  --output /private/preflight --stage-sha256 <stage_sha256>
# 9. Run every request once, from the staged copy
python /private/stage/driver.py run --weights /private/Qwen3-4B-Q4_K_M.gguf \
  --server-archive /private/llama-b13678-bin-ubuntu-x64.tar.gz \
  --output /private/run --max-calls <planned_calls> --stage-sha256 <stage_sha256>
# 10. Score once, from the same commit
python -m veritaslab.evidence_ranking score --sources /private/sources --plan /private/plan \
  --run /private/run --plan-sha256 <plan_sha256> --stage-sha256 <stage_sha256>
```

Source text may be copyrighted: keep it, the crosswalk and the replies out of
Git, and publish only the plan manifest and the aggregate report. Any change to
`protocol.json`, the prompt or the code after step 5 is a new version of the experiment.
