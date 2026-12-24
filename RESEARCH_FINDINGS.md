# VeritasLab — research findings through 24 December 2026

**Research checkpoint, not a validated detector.** VeritasLab investigates whether
observable language, voice or face measurements can help prioritize independently
checkable claims for review. It has not established that a person is lying,
intends to mislead, is trustworthy, or experiences a particular emotion. No
operational deployment, person-level score, or use in consequential decisions is
supported by these experiments.

## 1. Endpoints and evidence quality

The experiments measure different things and must not be pooled:

| Endpoint | What is measured | What it does not establish |
|---|---|---|
| Factual support | Independently sourced evidence on a narrow factual proposition; early text corpora inherit editorial fact-check labels | Intent, sincerity, overall answer truth, or independent ground truth merely from an editorial verdict |
| Answer directness / consistency / observable patterns | Agreement with a defined annotation rubric on the question and supplied answer or comparable earlier statement | Falsehood, manipulation as a mental state, or intent |
| Recognition | Model's own reported recognition flag and confidence | Actual memorization or absence of training contamination |
| I3D instructed condition | Which of two author-assigned narrative conditions produced a recording; a controlled-task label | Independent real-world factual support, universal deception, or deliberate intent |
| Speech/gesture disagreement and facial measurements | Reviewed clock-aligned observable movement or model-generated feature summaries | Emotion, microexpressions as deception proof, or truthful/false speech |
| Game, scripted and trial conventions | Task role, scripted narrative or legal outcome/proxy | Independently supported atomic claim truth; not interchangeable with I3D or factual support |

The neutral forecast is probability 0.5. For factual claims, the positive class
in binary false-claim metrics is false; for I3D it is author-assigned
condition 1. Precision is conditional on positive decisions, recall and false
positive rate use **all planned** positives or negatives (including unavailable
or abstained cases) unless explicitly labeled conditional. AUC and Brier use
valid probabilities including ties; report coverage and common support. A model
that never flags a false claim has no useful false-claim recall even if
conditional decided accuracy or Brier seems favorable. Speaker-cluster
intervals account for repeated responses in a cohort; they do not establish
external validity. All reused I3D test material after #53 is exposed.

## 2. Claim text and context

### Public text-only baselines and four-arm pilot (#5–#7; PRs #16–#18)

Ten English paraphrases (five true, five false under the evidence key, five
speakers) form the original v2 pilot; Russian translations share IDs and are
not additional independent samples. Constant 0.5 gives Brier .250, AUC .50;
the hindsight-selected negation-only heuristic gives Brier .300, AUC .70,
7/10 correct and 3/5 false claims flagged. In the actual 40-response experiment
two local CPU GGUF arms and two separately approved guest web UI arms ran the
same ten claims.

| Arm | Strict valid / 10 | Diagnostic valid / 10 | Diagnostic Brier | Diagnostic AUC | False claims flagged / 5 |
|---|---:|---:|---:|---:|---:|
| Qwen2.5 1.5B | 0 | 10 | .357 | .38 | 0 |
| Gemma3 1B | 0 | 10 | .479 | .10 | 0 |
| ChatGPT guest | 10 captured | 10 | .201 | .70 | 0 |
| Gemini guest Auto | 7 captured | 9 | .167 | .80 | 0 |

Diagnostic results strip an enclosing JSON fence and ignore extra fields after
the fact; these are not the frozen strict outcomes and no calls were repeated.
Local failures were observed in raw HTTP; guest validity is only the text
captured via differing UI paths, not model-format compliance. One malformed
Gemini capture remains invalid; guest model versions, routing, sampling, and
session evidence are not established. Both guest arms' Brier gains come from
confidently scoring true claims; every false claim stayed neutral. Small,
public, potentially recognized inputs and coverage differences preclude a
generalizable head-to-head claim or winning model. See [local
archive](experiments/llm/20261224-local-pilot/README.md) and [guest
archive](experiments/llm/20261224-guest-web-pilot/README.md).

### Expanded corpus and recognition (#19–#21)

The [v3.1 text corpus](datasets/v3.1/README.md) retains 200 distinct public
claims from the Rishabh Misra PolitiFact dataset (CC BY 4.0), 188 speakers,
100 true/100 false, 50 in each label×explicit-negation cell, and 120/40/40
development/validation/test assignment across 169 grouped components. All 200
publisher editorial verdicts matched; 196 automatic source metadata matches
and four documented manual resolutions. This is editorial-label verification,
not independent statement adjudication or timestamped original interviews.
The correction groups a related claim family conservatively; the old v3
partition is archival. No validation/test inference was performed. Negation
accuracy is 50% on the balanced corrected test, rather than the 70% ten-case
pilot. A shortcut plausible in the small pilot does not persist in this
balanced test.

A reversible recognition-only masking exercise covered 20 development claims,
50 manually reviewed replacements; no factuality scores on masked examples.
A separately frozen constrained-JSON local run made 120 calls (20 original
truth and 40 recognition probes/model). All returned valid structure.
Truth-scoring support was 12 editorial false and eight true claims; no model
flagged any false claim. Qwen1.5B returned only neutral forecasts (Brier .250,
AUC .500), Gemma1B scored Brier .455375/AUC .464 and 7 correct of 18 decisions.
The actual same-model recognition flags changed drastically with task framing:
Qwen truth 0/20 recognized, separate unmasked 20/20, masked 16/20; Gemma truth
20/20, unmasked and masked both 0/20. Confidence values were almost constant
and conflicted with flags under a post-hoc 0.5 diagnostic threshold; the common
unrecognized set is empty. Source-recognition self-report does not establish
memory or contamination clearance. See [recognition
results](experiments/llm/20261224-v3-recognition-local/RESULTS.md).

### Stronger local model and behavior prompts (#22, #26)

The same 20 development claims scored by a pinned Qwen3 4B Q4_K_M model
(20/20 strict valid) again yielded every probability 0.5, Brier .250,
AUC .500 and 0/12 false flagged. This larger local model did not improve
factual discrimination under the fixed no-evidence prompt; it does not test
all larger models. Its approximately 9.8-second observed median is not a
controlled throughput comparison with smaller models.
[Archive](experiments/llm/20261224-v3-stronger-local/RESULTS.md).

On two historical development Q/A cases from the same interviewee and four
synthetic controls, four prompt strategies made 24 actual Qwen3-4B calls.
All 24 structurally valid replies, only 55/72 grounded or legitimate-unknown
dimension outputs; 17 failed evidence-span requirements. Directness agreement
on decided cases: direct 5/6, pattern 5/6, consistency 4/5, combined 4/6.
Comparable-prior consistency supports only two examples per arm (direct,
pattern, combined 2/2; consistency 1/2), and all 16 outputs without a prior
statement abstained. Observable-pattern coverage was low; the full planned
100-call study was not executed. These selected/single-reviewer cases are not
truth or intent labels and no winning prompt is established.
[Archive](experiments/llm/20261224-behavior-qwen3-local/RESULTS.md).

### Source context, media custody and question completeness (#23, #25)

The [context supplement](datasets/v3.1-context-v1/README.md) reviewed 24 of
120 development claims: two actual original-publisher preceding questions,
two original-publisher non-question turns, one official unsolicited
testimony, one staged comedy excluded, four secondary excerpts excluded,
eight unverified and six non-exchange/unestablished. Only one of the priority
20 cases had a primary non-question context. Four contexts support an
incomplete claim-context diagnostic, but zero complete directness-ready
examples and zero media-ready examples; no inference. The initial
[historical media inventory](datasets/media-v1/README.md) verified 18/18
derived archive members, 13 expected original media hashes, 25 development
candidate links (three source origins confirmed), zero independently approved
media alignment. Original recordings later privately recovered for the Holmes
comparison below, not added to the repository.

## 3. Holmes observations: audiovisual salience, not deception accuracy

The [six historical archives](experiments/holmes/README.md) retain the original
edited-clip pitch/face measurements, two longer-interview baselines, reverse
rankings, ABCD text/voice/face/fusion comparison, and 13 historical
question-answer directness exchanges. Initial edited-clip analysis had no
independent neutral baseline; the longer-interview measures are descriptive
within-recording references, not normal physiology. The ranker used overlapping
five-second windows, hand-selected answer blocks and post-hoc cues.
Historical audio/face salience did not find both preselected target phrases;
text helped flag possible mismatch between question and metric, without
establishing falsehood. Directness probes across web/local models used
nonidentical presentations, unknown guest versions and inconsistent or
missing classifications. No independently labeled accuracy follows.

Fresh owner-local CPU replay of the recovered recordings extracted 429 windows
(156 WSJ, 273 CNBC); physical timestamp and quality checks retained 274 matched
rows (154 WSJ, 120 CNBC). The older 358-window archived common support differs
from the fresh support. In the fresh pooled ranking after nonmaximum
suppression, CNBC's preselected target ranked text 1, voice 23, face 46,
text+voice 4, text+face 26, voice+face 37 and all three 19; WSJ ranked text 35
and no other arm retained a qualifying target window. A dash/miss under
suppression is not a detector false negative. No arm places WSJ in the top ten;
adding channels did not improve the CNBC text rank. The older archive's
358-window retrospective ranking is similarly inconclusive (text+voice CNBC
rank 4; WSJ target not retained in fusion). The private fresh replay and
historical source media were verified locally, but are not downloadable from
this checkout. [Media hash receipts](experiments/holmes/media.sha256) and
[archived ABCD procedure](experiments/holmes/Holmes-ABCD/README.txt) provide
the public historical record, not the newer owner's raw material.

Clock/quality sensitivity matters: the CNBC assembled recording has initial
audio offset near 2.936 s and nine ~22.85 ms joins, tiny guest face on a studio
monitor (~30 px), and cuts; WSJ target close-up is materially larger. Fresh
ASR approximately located both selected phrases but cannot independently
establish phonetic lip-sync, exact speaker-turn boundaries, or human
annotation. The FACE-02 resolution diagnostic on native versus decimated
physical frames found reduced face width/coefficient stability with downsampling,
and CNBC lost detector coverage at stronger decimation. Acoustic archive
replay agrees with previous signal measurements; a speaker-normalized
baseline still requires reviewed prior windows, context, nonoverlap and
independent label support. See [FACE-02](experiments/modalities/face-events-v1/README.md)
and [AUDIO-01](docs/acoustic-baseline.md).
None of these salience or feature-repeatability results measures real-world
lie detection; allegations and evidence must be separately adjudicated.

## 4. Controlled I3D v2 feature experiments (#53–#55)

Actual release [I3D v2](https://doi.org/10.5281/zenodo.24387696) contains seven
checksum-verified published CSVs, 1,568 clip keys, 196 participants, eight
controlled assigned-condition utterances/person (two conditions×four question
IDs). No v2 facial table or raw recordings; v1 advertises a large separate
landmark file not acquired/verified. Author-assigned conditions are not
independently proven factuality or intent. Standardized stimuli prevent
event-independence claims. Exact prompt wording/recording-order semantics remain
uncertain. Private role-bearing filenames, feature rows and keys are not in Git.

### #53: participant-disjoint, all-question vs held Q4

Original 100/30/66 speaker partition; 169 cross-speaker exact-text and 14
duplicate numeric fingerprint flags led to 183 distinct excluded rows;
715/800 fit, 217/240 calibration, 453/528 test valid (66 represented test
speakers). Fit-only preprocessing, separate calibration and neutral control.
Positive slopes in all eight historical calibrations rule out a negative
slope as the cause of the historical Q4 ranking inversion. The prospective
negative-slope guard is neutral abstention, not rank reversal.

| Arm | All-question AUC (95% speaker CI) | All-question Brier | Held-Q4 AUC |
|---|---:|---:|---:|
| Text | .632 [.585,.679] | .2397 | .113 |
| Voice | .625 [.574,.677] | .2485 | .137 |
| Fusion | .618 [.568,.674] | .2450 | .120 |
| Nuisance only | .624 [.592,.661] | .2436 | .085 |
| Neutral | .500 | .250 | .500 |

Fusion minus text AUC −.0139 [−.0559,+.0303]. Q4 test had 108/132 valid,
66 speakers; fusion CI [.057,.194], Brier .4178. Nuisance-only model matched
overall task performance, and every learned ranking reversed on Q4.
The original quantitative results and report are unchanged after review;
see [pilot](experiments/i3d/pilot-v1/README.md), [metric/support
receipt](experiments/i3d/pilot-v1/report.metadata.json), and [positive
calibration slope audit](experiments/i3d/pilot-v1/report.calibration-audit.json).

### #54: leave-one-question-out, restricted and centered features

Sixty fixed model fits (four held questions×five feature arms×three classifiers)
reuse the exposed speaker partitions. 453/528 valid shared test rows across
questions; 108/107/130/108 by held Q1–Q4. Restrictions remove explicit
length/count/duration/rate/energy cues; static spectral features, ratios and
lexical diversity can still depend on duration. Centered fusion subtracts
within-person median of other permitted questions, using label-free reference
answers (batch/transductive; fit/cal and test reference availability differs).

| Model | Full fusion macro AUC | Restricted text | Restricted voice | Restricted fusion | Centered fusion |
|---|---:|---:|---:|---:|---:|
| Logistic | .388 | .539 | .538 | .523 | .513 |
| CatBoost | .393 | .504 | .505 | .484 | .509 |
| Random forest | .426 | .501 | .523 | .510 | .535 |

All 12 restricted or centered variants improve compared to their own
full-feature classifier with paired intervals excluding zero, but **all**
restricted/centered macro AUC intervals include .5. Every macro Brier loss
is worse than .250 neutral. Q4 all 15 learned rankings below chance; best
restricted Q4 AUC .312. Within-fit sign test across 127 features found only
13 retaining direction in all four questions and zero same-direction features
significant in all four after multiplicity correction. Five features
significant in every question (two-language word and character counts and
speech duration) reverse direction. Length/recording task can drive apparent
signal; no reliable cross-question disambiguation after restriction.
The modeled MSTGNet v2 video-level split audit found every test clip's speaker
in fit under both modeled orderings; this does not reconstruct the original
v1 paper folds or demonstrate an error in the paper. Do not compare a
video-level published AUC directly to speaker-disjoint held-question results.
[Full result](experiments/i3d/question-shift/README.md),
[aggregate intervals and coverage](experiments/i3d/question-shift/macro-and-coverage.aggregate.json).

### #55/PR #62: within-person pair classification

Compare genuine opposite-condition responses from the same participant to the
same question. Both sides must be eligible; 321/400 fit and 97/120 calibration
complete pairs; 192/264 test pairs (72.7%, 65/66 planned speakers).
The held question is absent from fit/calibration; label-independent orientation,
signed differences, mirrored fit/cal only, one test forecast/pair and no
score inversion. Macro equal-weights questions; ties get half credit.

| Arm | Q1 | Q2 | Q3 | Q4 | Macro accuracy (95% speaker CI) | Macro Brier |
|---|---:|---:|---:|---:|---:|---:|
| Restricted text | .690 | .614 | .625 | .190 | .530 [.467,.587] | .291 |
| Restricted voice | .548 | .614 | .578 | .381 | .530 [.453,.601] | .273 |
| Restricted fusion | .500 | .659 | .641 | .262 | .515 [.446,.584] | .298 |
| Length/duration | .286 | .795 | .734 | .048 | .466 [.417,.518] | .407 |
| Shuffled labels | .500 | .500 | .500 | .500 | .500 [.462,.538] | .262 |
| Seeded random binary | .405 | .614 | .531 | .452 | .501 [.435,.568] | .499 |
| Neutral | .500 | .500 | .500 | .500 | .500 [.500,.500] | .250 |

Every new learned macro accuracy interval includes .5; all substantive macro
Brier worse than neutral. Matched archived #54 rankers also fail to demonstrate
a reliable gain; some individual fold Brier scores are below .25, not macro
evidence. Q4 length-only 2/42 correct versus Q2 35/44 and Q3 47/64. Do not
invert a model using observed Q4 labels. Same-person pairing did not rescue
unknown-question transfer. [Full report, support, audit](experiments/i3d/pair-01/README.md).

### #69/PR #72: Q4 reversal audit (no refit)

All seven source tables match publisher MD5 and archived SHA-256. Independent
one-to-one checks join all 1,568 source/opaque cases and 784 planned pairs
to their original partition/condition/side/question mappings and scoring keys.
All 127 non-nuisance selected features cross-check against the Full table
(227,360 numeric and 37,632 metadata values across six distinct tables);
all original exclusion masks and #54 fit direction/sign-test cells (508)
and consistency/significance flags (127) reproduce. The metadata agrees
with the assigned label mapping, but this cannot prove the underlying
real-world truth or physical alignment. No recording timestamp/order or
exact prompt-text field exists. The general recruitment description does not
verify individual chronological order, exact stimulus mapping, wording or
counterbalancing adherence; these mechanisms remain unresolved.

Exact existing length-only pair forecast replay reproduces Q1 12/42, Q2
35/44, Q3 47/64, Q4 **2/42**, Q4 Brier .7861, slope +.886687 and zero
ties. Raw pre-Platt logits/weights were not archived; none was refitted.
Positive calibration slope and matching keys rule out inverse calibration or
a source annotation/pair-order mismatch as the explanation on verified
metadata. In fit-eligible pairs, positive-minus-negative word-count medians
Q1–Q4 −20, −4, −4, +13; raw duration medians −14.968, −1.668, −2.249,
+13.444 seconds. On exposed test Q4's 42 eligible pairs, +15 words and
+13.700s. Both presentation-side strata reverse **before exclusions**,
so neither pooled sides nor complete-case selection alone explains reversal.
This is compatible with a length-related predictor learning earlier task
structure and reversing at Q4; it does not identify a causal contribution
of each coefficient or specifically explain Q4 semantics.

127 pre-existing non-nuisance features were audited using paired raw
mean/median/SD, standardized paired mean difference d_z, direction frequency,
1,000-draw participant-block intervals and Bonferroni-controlled sign and
question×condition diagnostics. Raw duration was additionally descriptive.
All-source sensitivity, eligible fit-only primary, and exposed test
descriptives kept separate; no features selected.

| Cohort | Complete all-four participants | Same direction across Q | Q4 reverses all Q1–Q3 | Same direction AND significant all Q | Adjusted Q4 contrast | Adjusted Friedman |
|---|---:|---:|---:|---:|---:|---:|
| Fit eligible | 47 | 13 | 69 | 0 | 19 | 42 |
| Fit all-source sensitivity | 100 | 7 | 81 | 0 | 66 | 84 |
| Exposed test eligible (descriptive) | 26 | 5 | 73 | 0 | 13 | 21 |
| Exposed test all-source (descriptive) | 66 | 1 | 82 | 0 | 70 | 83 |

Among 47 four-question-complete fit participants, paired word-count Q4-minus-
mean(Q1–Q3) contrast +27.383 words [21.715,33.514], standardized d_z 1.281
[1.010,1.730]; raw audio duration +23.489s [19.123,28.356] descriptive.
These are highly correlated measurements, not 127 independent predictors;
Friedman p is an asymptotic heterogeneity diagnostic, not causal inference.
Selection is clearly condition/question-related despite label-independent
eligibility logic: exposed test Q1 had 24 pairs missing only condition 1;
Q4 had 24 missing only condition 0. Fit sign classification changed on
6/8/5/11 features when exclusions were applied, Q4 max direction shift .115.
Missingness is not random; exclusions do not create the reversal but
selection bias cannot be ruled out. All-source sensitivities include
duplicate-contaminated cases and do not rehabilitate them as evaluation
evidence. No new fits or score inversion.
[Exact draft #72 audit, all 15 aggregate files and no-inference replay](https://github.com/ILayZ/VeritasLab/blob/537c74eb55f15dca012041c22554ee9f37fd3b49/experiments/i3d/q4-audit/README.md).


### #70/PR #71: familiar-question, participant-disjoint diagnostic

Actual separately frozen fits/calibration by question, same original exposed
100/30/66 speaker partitions, identical test support to held-question
comparators: 453 eligible single responses from 66 speakers, 192 complete
pairs from 65. Fit/calibration see that question on different speakers, not
evaluation speakers. All endpoint scores share one 1,000-draw speaker-block
bootstrap; pair macro accuracy and single-response macro AUC are distinct
metrics and are compared within endpoint. Fixed logistic models, length and
nuisance controls, shuffled/neutral/random baselines. Restricted cues are not
demonstrably shortcut-free. #54 single-response comparison uses exact old
NumPy 2.5.5 forecasts; #70 and #55 use 2.3.5, not a software-version ablation.

| Arm | Within-Q pair accuracy (95% CI) | Held-Q pair accuracy | Within-Q single AUC (95% CI) | Held-Q single AUC |
|---|---:|---:|---:|---:|
| Length/duration | .877 [.827,.922] | .466 | .823 [.781,.865] | — |
| Nuisance only | .8425 [.791,.890] | — | .797 [.748,.843] | — |
| Restricted text | .742 [.674,.805] | .530 | .716 [.666,.760] | .539 |
| Restricted voice | .776 [.717,.834] | .530 | .729 [.685,.769] | .538 |
| Restricted fusion | .783 [.727,.839] | .515 | .761 [.720,.802] | .523 |
| Shuffled fusion | .506 [.470,.544] | .500 | .483 [.450,.521] | — |
| Neutral | .500 | .500 | .500 | .500 |
| Random binary | .501 [.435,.568] | .501 | .501 [.459,.543] | — |

The exact matched paired difference (restricted fusion) is +.267 accuracy
[+.184,+.348], Brier −.152 [−.195,−.108]. Single fusion AUC increases
+.238 [+.172,+.303], Brier −.090 [−.113,−.064]. Within-question pair
length-only Q4 95.2% vs held-Q4 4.8%; restricted fusion pair accuracy varies
90.5%, 68.2%, 68.8%, 85.7% across Q1–Q4. Familiar-question controls outperform
restricted modalities in both endpoints (length-only macro pair Brier .093,
nuisance .114, fusion .146; single .154, .165, .192). The familiar-task
predictability demonstrates context dependence of this particular dataset
and protocol, not the existence of robust behavioral deception cues.
Shuffled/random remain near chance; no held-out score inversion or tuning.
No new independent speaker cohort, face recordings, verified question wording
or claim evidence in #70. Strict #52 is unchanged. See [full familiar-question
results](https://github.com/ILayZ/VeritasLab/blob/3cb55efce9af9513aff6830a3771e6a0028dd8c5/experiments/i3d/within-question/README.md), including support,
paired deltas and uncertainty by question and endpoint.


## 5. Synthetic fixtures, engineering controls and feasibility screens

These artifacts were run or validated, but do not constitute independent
predictive evidence on actual recordings:

| Artifact | Verified outcome / limitation |
|---|---|
| [Ekman cue catalog/evidence](datasets/ekman/v1/README.md), [evidence review](datasets/ekman/v1/EVIDENCE.md) | 14 operational cue IDs, 7/48 commentaries reviewed, one unavailable, 40 unreviewed; 42 separate endpoint assessments; seven measurement candidates, no validated directional deception rule. |
| [Face/fusion adapter](docs/face-fusion.md) | Synthetic movement windows and seven matched feature arms; 12/16 jointly supported held rows. Actual OpenFace AUs unsupported in fusion; no face performance conclusion. |
| [Face short-event diagnostic](experiments/modalities/face-events-v1/README.md) | Synthetic 20 windows, 7/19 exhaustive reference inventories covered, covered precision .8 and all-eligible recall 4/17; actual Holmes downsampling is a measurement sensitivity check, no real event accuracy. |
| [Cross-modal alignment](experiments/cross/synthetic-v1/RESULTS.md), [Box screen](experiments/cross/box-audit-v1/RESULTS.md) | 21 invented cases, six supported decisions on 15 known disagreement labels, precision 2/2, recall 2/10. Actual annotation-only screen identifies 16 within-round review locations, zero independently adjudicated mismatch/media cases. |
| [Scripted annotation fixture](datasets/scripted-v1/README.md), [MU3D intake](datasets/mu3d-v1/README.md) | Three synthetic scene examples and four reviewed fixture cue labels, zero factuality cases; synthetic 320 rows/80 speakers verify importer mechanics, not actual MU3D access. |
| [EVAL-03](experiments/eval03/v1/README.md) | 224 synthetic cases, 448 constructed forecasts, four disjoint endpoints and deliberate missingness/shortcut controls. External POLLY/DECEPTIcON screen is metadata only; zero admitted real samples. |
| [EVAL-04](datasets/transfer-v1/README.md) | Invented domain shift: simulated spontaneous target-only Brier .1442, scripted-only .2564, warm transfer .2012; transfer minus target-only +.0570 [.0045,.1038]. Unique-fit sensitivity Brier .1746, still worse than target-only by +.0304 [.0038,.0597]. These are synthetic arithmetic and not empirical negative transfer. |
| [CTX-01](experiments/i3d/context-v1/README.md) | Outcome-free synthetic interaction/shuffled/zero-context interface; exact four real prompt descriptors unavailable, zero actual context-conditioned fits. |
| [FACE-03](docs/i3d-face-03.md) | Synthetic landmark motion adapter with clock, track, geometry and support validation; actual pinned face bytes/reviewed joins unavailable, zero real face pairs. |
| [EVAL-05](experiments/eval05/v1/README.md) | Seven corpora, 42 directed cross-corpus combinations, eight possible broad-family directions, zero eligible or executed; external metrics are null, not zero accuracy. |

These engineering gates may reduce foreseeable leakage and false precision;
they do not certify label correctness or actual human review independence.
Scripted and game scenarios can inform annotation design, not serve as
substitutes for real factual claims. No numerical claim about actual people
should be derived from synthetic results.

## 6. Acquisition: 0/50 strict eligible (#46–#52, #58–#59)

The [question panel inventory](experiments/question-panel-v1/README.md)
has four actual authorized source recordings (three full, one partial source),
four distinct candidate speakers, six private Q&A context excerpts and eight
independently evidence-reviewed **atomic/linked proposition groups** (four
supported, four contradicted). Four within-source opposite-label candidate
groups and two linked mixed contexts are not strict matched pairs. There are
zero distinct-context provisional matches and zero strict eligible speakers.
All eight lack some exact human-approved claim/context clock and visibility,
alignment, claim-only input, matching-covariate, semantic/speaker/event/source
dedup or independently frozen split criteria. Several are mixed answers;
do not assign whole-answer binary labels. ASR/automatic media checks are not
human phonetic lip-sync. Preserve clips and evidence separately and privately.

| Source | Observed acquisition status | Gate |
|---|---|---|
| I3D v2 | 1,568 published feature records, 196 participants; no source AV or v2 face table | Exact four prompts and assignment/order semantics, verified large v1 landmark access and review, raw AV DUA |
| MU3D | Reported 320 recordings, 80 people; no authorized media/codebook | Institutional eligibility, ethics approval and signed usage terms; obtain permission personally as required |
| POLLY | 148 metadata rows/76 speakers, transcript ZIP and media central-directory audit; actual MP4 not acquired | Rights and exact canonical clips, independently supported true labels, context/clock/dedup review |
| DECEPTIcON | Published 202 statements/100 figures; no accessible release manifest or recording | Author permission, exact boundaries and labels/evidence; PolitiFact/PoliDB overlap |
| Box of Lies | Actual annotation archive 25 EAFs, 13,863 annotations, 68 rounds; no authorized original footage | Rights, exact pre-reveal object/claim evidence and clock/host grouping (recurring host links cohort) |
| Real-life Trial | 121 clip entries and annotation inventory, independent crosswalk 56 speakers/32 trials; no decoded authorized recordings | Rights, independent atomic claim evidence, trial-grouping and role/outcome proxy exclusion |
| Question panel | Four source recordings, four candidate speakers, six contexts, eight evidence-reviewed groups | Exact reviewed context-balanced pairs, human alignment, independent review and new split |

Six access inquiries were sent with owner approval to the I3D, POLLY,
DECEPTIcON, MU3D, Box of Lies and Real-life Trial research contacts.
At 18:24 UTC on 24 December, the six exact original sent threads contained no
substantive replies or bounces. An away-until-6-January autoresponse was reported
separately but not independently verified in those threads; it changes no
access status. No signed agreement, new email, or paid acquisition in this
sprint. Existing reply monitoring is daily through 13 January 2027, unless
resolved earlier; new external communications/terms need separate approval.
Keep the actual media, identities, exact case key, labels and predictions out
of public GitHub. Corpus counts use different units and must not be added.

**Strict #52: 0/50 genuinely eligible unseen, fully reviewed multimodal
speakers.** The 66 model-held-out I3D feature participants are not this
target population, and are now test-exposed. No real face increment, verified
context-model fit, or cross-dataset performance can be claimed.

## 7. Hypothesis register (scope-limited decisions)

| Hypothesis / question | Current status and evidence |
|---|---|
| No-evidence claim text alone identifies falsity | Not supported under the tested frozen prompts: false recall 0 despite some true-claim confidence; stronger model remained neutral. Other grounded protocols not ruled out. |
| Negation or length is reliable across sources/questions | Rejected as a robust shortcut in the tested protocols: balanced text test becomes chance; I3D effects reverse strongly on Q4. |
| Model recognition flags clear training contamination | Rejected for these prompts: near-constant confidence and drastic flag changes across prompt framing. |
| Behavioral prompt comparisons distinguish truth or intent | Not supported: rubric agreement on tiny/synthetic cases, low grounded pattern coverage and no independent intent labels. |
| Voice/face salience adds reliable benefit to text | Not demonstrated: two Holmes target ranks are exploratory; I3D fusion does not beat text with uncertainty excluded; no real face increment test. |
| Initial I3D all-question AUC generalizes to novel questions | Rejected for the tested held-question protocol: severe systematic reversal, including nuisance controls. |
| Restricting shortcut or centering features restores cross-question prediction | Improvement against failed full-feature baseline supported in #54, but above-chance macro with better calibration not established. |
| Same-person pairing alone restores unknown-question transfer | Not supported by #55 macro intervals and Brier; requires comparable paired responses, not a standalone classifier. |
| Familiar-question assigned-condition prediction exceeds held-question transfer | Supported in #70 on the exposed disjoint-speaker cohort; however explicit shortcut controls outperform restricted features. No universal cue or external validation follows. |
| Exact question/context semantics explain or remove Q4 reversal | Unresolved: #69 verifies metadata/key joins and positive calibration; both sides reverse before exclusions, and attrition is condition-related. Exact wording/order/stimulus mechanism requires primary evidence; #56 remains synthetic only. |
| Independently reviewed real face motion improves signal | Unresolved; no eligible I3D face pairs or independent real panel. |
| Cross-domain supervised transfer is beneficial | Unresolved on real data: synthetic negative transfer and zero eligible external directions. |
| A universal detector is possible or impossible | Neither established. Negative results constrain these datasets, features and evaluation protocols, not all human behavioral mechanisms. |

The most valuable current result is exposing confounds and failure to generalize,
not a new detector. Preserve negative results and stop scaling models on the
exposed cohort. See [NEXT_STEPS.md](NEXT_STEPS.md) and the reproducibility
checkpoint.
