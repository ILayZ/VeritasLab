# CTX-01 (#56): question context

**Real experiment blocked** — checked 2026-12-24. No I3D question has verified
verbatim wording. This patch is a synthetic-only transform fixture, not a model
run or a result on real recordings. It does not close #56.

## Evidence and remaining acquisition

| Prompt | Verified original wording | Verified mapping to pair metadata |
|---|---|---|
| Q1 | Not obtained | No |
| Q2 | Not obtained | No |
| Q3 | Not obtained | No |
| Q4 | Not obtained | No |

- The [author's v1 Zenodo record](https://doi.org/10.5281/zenodo.17421590) and
  [v2 record](https://doi.org/10.5281/zenodo.24387696) describe controlled
  testimonials with CCTV stimuli, not the four original question texts.
  The corresponding catalog metadata
  ([v1](https://datasetcatalog.nlm.nih.gov/dataset?q=0001953837),
  [v2](https://datasetcatalog.nlm.nih.gov/dataset?q=0003488154)) lists feature,
  transcript, documentation and audio assets, not a questionnaire.
  Direct Zenodo API lookup was unavailable from this review environment.
- The [author's code repository](https://github.com/yenidwirahayu/Indonesian-Deception-Detection-Dataset)
  README names a Scientific Data paper, but exact-title Crossref and web
  searches did not locate the corresponding article or supplementary
  questionnaire. The public repository tree was inspected; it has extraction
  code, feature dictionary, quality summaries and supplementary tables of
  features, architectures and hyperparameters, not a question script.
  The metadata dictionary blob `4117f91c0965c6565014427ffb8d58cb555f0826`,
  run manifest blob `b46c28cc0c4950b99c739d4378e92f1327a4eeef`, and
  configuration blob `3fce5017950fe25c6691153d99636f34837aed1a`
  were checked for question/prompt references without finding them.
- [The 2026 ITS thesis record](https://repository.its.ac.id/141414/) confirms
  the reported cohort but the accepted manuscript is restricted to staff.
  Its accessible abstract does not contain the questions. No restricted
  material was retrieved. No held-out answer, outcome, or model error was read
  or used to guess the prompts.
- A prior project inquiry to the corresponding author was sent on December 24,
  2026 at 14:50 UTC, requesting the exact four questions, instructions/order
  and counterbalancing design, label interpretation, a smaller landmark
  feature export, compatible version IDs and permission terms. There was no
  response at the 15:45 UTC check. No new request was sent for #56.

Missing prerequisites: authoritative original question text, the mapping of
each prompt to question indices in the frozen #55 manifest, confirmation of
whether prompts were identical between truth/lie conditions and across sites,
translation provenance, and order/counterbalancing instructions. Do not infer
any of these from answer contents, difficulty, language-model scores, or
observed participant behavior. I3D labels indicate a controlled elicitation
task and do not establish spontaneous intent.

## Proposed experiment once the blocker clears

An outcome-blind reviewer with verified prompt wording will classify prompt
type, recall demand, and expected specificity using a documented rubric,
retain disagreements, and hash the frozen descriptor registry and its source
**before inspecting any model outcomes**. The descriptor vocabulary must be
chosen independently of the real pair responses and their labels. The
fabricated vocabulary and values in this PR are examples of the interface,
not measured or recovered I3D characteristics, and are not binding choices
for future real prompts.

Use the exact frozen #55 pair manifest and original common reference support
for all three arms. #55 plan uses 100 fit / 30 calibration / 66 test speakers
and four outer held-question folds. The pair payload has separate opaque
`id`, `speaker`, `question` (1–4), signed A−B `features` or null and
`shared_held_questions`; labels only in fit/cal, separate private test key.
For each held question h, train/calibrate only on q != h with h in
`shared_held_questions` and test only on q == h, using the exact frozen
manifest, eligibility, weights and preprocessing specified by #55 (not this
synthetic demonstration). Unsupported cases must remain unsupported in all
arms. Reuse #55's model specification, hyperparameters, iterations,
calibration, thresholds and score definitions; do not tune against Q4 or
introduce extra information into unconditioned control.

For each answer difference vector d and question descriptor c, compare:

1. Unconditioned: `[d, d ⊗ 0]` (zero interaction block).
2. Conditioned: `[d, d ⊗ c]`.
3. Shuffled context: `[d, d ⊗ cπ]` using a preregistered descriptor
   derangement across the four question indices, fixed before outcomes,
   rather than shuffling individual answers within a question. Equal width
   and identical model computation budget; no choosing the permutation that
   makes the result look favorable. The synthetic fixture uses rotation
   1→2→3→4→1, a fixed design independent of responses and outcomes.

Question IDs, participant IDs, session/source/demographic/order metadata and
standalone descriptor columns never enter the predictor. Only the interaction
terms permit question context to modulate paired evidence. The inputs satisfy
`x(-d,c)=-x(d,c)`; preserve reversal symmetry with #55's model scoring
convention (e.g. zero-intercept odd scoring or explicit swap-symmetric
reduction). Learn all preprocessing on the fit partition only, preserving
differences/sign symmetry and zero-padded baseline. Match every primary
comparison on identical predictions support, compute paired deltas and
speaker-clustered intervals with #55 metrics and per-question exclusions.
Unique descriptor combinations could still behave as implicit question
identities; four prompts are too few to establish out-of-domain generalization.
A descriptor shuffle can coincide under duplicate descriptor values and that
limitation must be reported, not optimized away.

A real runner is intentionally absent until the verified prompt registry and
exact #55 freeze have been reviewed. The synthetic fixture accepts only
synthetic-prefixed pair and speaker IDs, exact outcome-free row shape and a
synthetic source marker. The freeze checksum binds the supplied fixture plan
digest, descriptors, feature order, arms and shuffle. The caller must verify
its own actual manifest checksum; this helper does not certify external
provenance or train a model.

## Reproduction (free, stdlib-only)

```sh
python -m unittest discover -s tests -p test_i3d_question_context.py -v
python -m veritaslab.i3d_question_context --synthetic
python -m veritaslab.i3d_question_context --synthetic | python -m json.tool --sort-keys --indent 2 \
  > /tmp/ctx01_fixture.json
cmp /tmp/ctx01_fixture.json experiments/i3d/context-v1/synthetic-interface.json
```

The synthetic interface demonstration freezes one invented row and four
invented descriptors; its checks confirm 12 columns per arm (two answer
differences and ten descriptor interactions), zero standalone context
features, sign reversal, and a distinct shuffled representation. These are
structural tests, not predictions. **0 real pairs scored, 0 models fitted.**
No accuracy, AUC, paired performance differences or intervals exist for
CTX-01. No raw media, private labels, identity maps, model scores, or per-person
outputs were deposited. No paid resources used or agreement signed.
