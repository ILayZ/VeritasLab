# CROSS-01: speech / gesture timing diagnostic (v1)

**Status:** offline synthetic verification; independent real-data evaluation blocked.
No footage, transcript, provider calls, or dataset agreements.

The endpoint is disagreement between reviewed explicit clause polarity and a
reviewed nod/shake. Genuine disagreement does not establish a false statement
or intentional deception. Quotations, double-negation, backchannels, unknown
gestures, wrong speakers, and unreliable timestamps abstain rather than being
assigned a polarity. A reviewer labels the clause, gesture, and tracks; this
module does not recognize them from footage. Confidence is a reviewed timing
error bound, not an inferred probability of correctness.

## Frozen synthetic run

21 cases, all invented by the fixture generator, with a separate constructed
oracle. The scripted fixture contains 20 rows, 15 known disagreement labels
and 5 unknown. Six supported cases were decided (6/15 coverage = 40%); all
six agree with the oracle. Precision 2/2; mismatch recall 2/10 includes the
eight missed/abstained positive cases. The separate one-row game-episode
fixture is a plumbing check (1/1). These numbers measure rules against
constructed controls only, not unseen footage or human performance.

The nine-join example uses different synthetic native gaps and monotonic
common-clock anchors; its speech registry maps the event to 9,100 ms.
The drift example uses affine clock anchors and maps the start to 1,003 ms
rather than 1,000 ms. Duplicate and sparse frame PTS, join-spanning windows,
occlusions, competing target faces, and missing evidence are rejected.
A short overlap becomes unsupported under the frozen stress shifts and
abstains. Per-case evidence spans, native and common clocks and sensitivity
results are preserved. No historical timing constants are reused. The legacy
CNBC recording's ~2.936 s initial offset and nine ~22.85 ms joins motivate
these controls; they are not synchronization evidence.

## Reproduce

From repository root:

    python -m unittest discover -s tests -p test_cross_alignment.py -v
    python -m veritaslab.cross_alignment \
      --cases experiments/cross/synthetic-v1/cases.jsonl \
      --key experiments/cross/synthetic-v1/key.jsonl --output /tmp/cross-replay
    diff experiments/cross/synthetic-v1/predictions.jsonl /tmp/cross-replay/predictions.jsonl
    diff experiments/cross/synthetic-v1/report.json /tmp/cross-replay/report.json

## Private authorized intake (DATA-05 #31 / DATA-06 #32)

Use the pseudonymous case, speaker, recording hash, source offsets and question
context from the private reviewed Box of Lies manifest or scripted scene
annotations, not the game reveal, object, narrative truth or outcome. A
reviewed EK-HEAD-SPEECH observation is not automatically a mismatch label.
Export individual reviewed explicit clause and nod/shake spans to this module's
case schema (see synthetic cases). Preserve all independently reviewed native
clock segments, including the first start offset and each discontinuity, and
physical frame PTS in gesture order. Never copy a detector row index or a
container start timestamp in place of lip-sync review. If the gesture isn't a
reviewed head motion, mark it unknown. The FACE-02 AU event extractor can
support timing review but AU events alone do not identify nods or shakes.

Two distinct reviewer IDs plus affirmative checks for speaker, preceding
question, complete answer, shot inventory and audiovisual sync are required.
A separate pair of reviewers supplies the disagreement key; disputed or
unavailable labels are null. Local reviewer IDs and evidence references are
attestations, not proof of actual human independence. Keep reviewed case and
key metadata outside Git, including predictions. Use an authorized local copy
only; pass --authorized-local-copy for real data. Real independently validated
performance is currently **blocked** (zero independently reviewed real mismatch
labels available). Do not combine scripted, game, controlled or interview
metrics. Neither EVAL-03 nor EVAL-04 may treat this observable endpoint as
claim truth.

### DATA-06 contract regression

The PR is stacked on the actual DATA-06 branch (PR #39). The optional paired
`--scripted-scenes PATH --catalog PATH` arguments invoke its strict
annotation validator and independently bind the cross case to scene ID,
actor, recorded media hash, reviewed question and common-clock scene bounds.
For authorized scripted metadata this registry is required; absent entries
abstain. The regression uses the committed three-scene synthetic registry
and confirms that replacing its narrative label with unknown has no effect
on the output. The registry does not certify target head motion: separate
reviewed speech/gesture inputs still supply that evidence.

Review hardening: reviewer IDs are restricted to ASCII opaque tokens
compared case-insensitively; whitespace/case aliases cannot manufacture
independence. Reviewed native-to-common scale must stay within the frozen
0.95–1.05 range and supporting-frame cadence must pass in both clocks
(100 ms maximum gap). These engineering gates are provisional, not
empirically estimated thresholds. Two regression tests exercise aliases,
extreme clock scaling and a 100 ms native gap that grows to 104 ms.

The reusable evaluator rejects a cached prediction if its media SHA-256,
speaker ID, domain or source kind differs from the case, even if the case ID
matches or the prediction abstained. This is a provenance consistency check,
not authentication of the underlying annotations. The frozen synthetic CLI
outputs remain byte-identical.
