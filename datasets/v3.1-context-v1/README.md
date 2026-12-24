# v3.1 context supplement v1 — source-backed development pilot

This supplement is restricted to v3.1 development. It preserves the original
v3/v3.1 corpus, inherited editorial verdicts, splits, earlier claims-only runs,
and historical v2 reconstructed exchanges. It restores **observed** predecessor
turns, not plausible invented questions. It is not a new factual adjudication,
a verified video dataset, or a lie detector.

## Coverage and limits

Of 120 development cases, 24 received this targeted review pass (all 20
previously run cases plus four additional cases); 96 are explicitly
`not_reviewed`. Full machine-checkable counts are in [coverage.json](coverage.json).

| Result | Count |
|---|---:|
| Original-publisher transcript, actual preceding question | 2 |
| Original-publisher transcript, statement/interruption (not a question) | 2 |
| Official record confirms unsolicited testimony, not a question | 1 |
| Archival transcript, staged comedy context (excluded) | 1 |
| Secondary excerpt only, original source unverified (excluded) | 4 |
| Original question unavailable/unverified | 8 |
| Reported speech, article, floor debate or press release, no established question | 6 |
| Not yet reviewed | 96 |

Four original-publisher transcript contexts are ready for a **claim-factuality
context diagnostic**, of which two have genuine preceding questions:
John Kelly ([Fox News Sunday](https://www.foxnews.com/transcript/sec-john-kelly-on-manchester-investigation-keeping-america-safe))
and Elizabeth Warren ([PBS NewsHour/POLITICO debate, KQED captions](https://video.kqed.org/video/pbs-newshourpolitico-democratic-debate-higwub/)).
Barack Obama's 2012 CBS exchange ([Campaign 2012](https://www.cbsnews.com/news/campaign-2012-obama-vs-romney/))
is an actual preceding declarative prompt, not a question: the interviewer
discussed debt, while the respondent discussed deficit. Larry Kudlow's
[Face the Nation exchange](https://www.cbsnews.com/news/transcript-larry-kudlow-on-face-the-nation-july-29-2018/)
contains a host interruption, not an actual new question just before the target
claim. Treat those two separately. The official GPO hearing record confirms Tim
Griffin made the statement after recognition by the chair, not in reply to a
question. The Between Two Ferns archival transcript is staged entertainment
and is not in the primary cohort.

Among the original 20 priority cases, only the CBS Obama statement context is
eligible for the primary transcript cohort; no original-source question/answer
pair was verified in that subset. Some secondary reports provide quoted
exchanges, but they are not promoted to original-source evidence. Candidate
URLs do not imply access, verified transcript, or a question. No source was
accessed by bypassing a login, robots refusal, or subscription barrier.

## Source custody and redistribution

`review.jsonl` contains one disposition per development ID, including source
URLs, original reported event, source role, locator (retrieved text line range
or stable turn description), review date, status, and limitations. These
are publicly sourced bibliographic facts; source metadata is withheld during
preparation. Retrieval line numbers may change if pages are reformatted.
Broadcast date and recording date are distinct where known. **No audio/video,
media time offsets, or full copyrighted transcripts are included.** The
original-source metadata reproduction is a manual review of the published
text, not cryptographic attestation of the site's bytes or verification of
original recordings. Media fields are null/false.

`blind/context.jsonl` deliberately contains short exact excerpt(s) and
reviewer paraphrases rather than full turns: at most 25 newly quoted words from
any source, plus independently phrased summary text preserving substantive
content. Exact excerpts are not invented questions. Empty/missing excerpt when
a name would leak is explicit. No directness score is justified by abbreviated
or paraphrased answers, so **directness-ready = 0**. Full question-answer
directness evaluation awaits complete, authorized/licensed transcript turns and
independent annotation. Publisher rights remain with their owners; this
supplement does not purport to license third-party transcripts.

## Offline preparation and validation

The manifest binds the historical v3.1 blind data and split hashes, the
supplement's review and blind hashes, and both prompts. The full validator also
checks historical report and evidence hashes, development-only inclusion,
status/role/IDs, review coverage, the frozen review date, excerpt caps, and no
fabricated media times. The expected review date is centralized in `REVIEW_DATE`
in the validator; a later review pass requires an explicit versioned correction.
Blind preparation rejects HTTP(S) source URLs in every context text field.
Preparation reads only base blind/splits, context manifest/blind, and prompts,
not the review metadata or key. Use matched IDs between both arms:

```sh
python -m veritaslab.context_v1 validate
python -m veritaslab.context_v1 prepare --arm claim-only > /tmp/claim-requests.jsonl
python -m veritaslab.context_v1 prepare --arm context > /tmp/context-requests.jsonl
# Optional, separate exploratory cohort including actual non-question turns:
python -m veritaslab.context_v1 prepare --arm context --cohort all-primary
```

The default matched cohort includes the two actual source questions, not the
two non-question prompts. The comparison uses the unchanged claim-only prompt
and a distinct context prompt disclosing the incomplete context; isolate this
diagnostic from any historical metrics. No inference, paid API calls, or
holdout processing were performed; sample size is very small, nonrepresentative
and selected by transcript availability. No new scores are reported.
