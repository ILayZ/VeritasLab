# DATA-05 → CROSS-01 real annotation inventory

Actual author-provided Box of Lies v1 annotation-only archive, pinned SHA-256
`50072c27a02cdaa962f254edd4bcbbe20318eb59b15010b67d8a028ecbef0bfe`.
Use the private staged files created by DATA-05 (PR #42), following
`docs/box-of-lies.md`. This is a feasibility screen, **not an evaluation**.
No footage was obtained, no utterances or identities are copied to Git,
and neither original game labels nor outcomes are used.

25 recordings / 1,069 nonempty verbal annotations; 1,027 fall within one
annotated round. 1,703 nonempty head annotations include 353 nod/shake
spans. 67 utterance annotations begin with a yes/no-like lexical token
(62 within one round). Of these, 17 share at least 60 ms of annotation-clock
overlap with a same-speaker nod/shake annotation (16 within one round).
Those 16 are candidate review locations, not confirmed semantic matches,
mismatches, pre-reveal observations or independent labels. Some may be
backchannels or quotations; roles, clock offsets and reveal boundaries
require independent media review. Zero scoreable cases.

Reproduce from the staged authorized annotation copy outside Git:

    python -m veritaslab.cross_candidates --private-stage "$PRIVATE/review-draft" > /tmp/box-cross-summary.json
    diff experiments/cross/box-audit-v1/report.json /tmp/box-cross-summary.json

The code only prints aggregates. It never uses the gesture direction
against the lexical token to produce a disagreement label. The source's
annotation-only clock cannot certify synchronization. A verified,
authorized media copy and separate speech/gesture/answer reviews plus
independent mismatch reviewers are still necessary for real evaluation.
