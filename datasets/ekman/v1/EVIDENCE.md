# EKMAN-02 evidence screen v1.0.0

This is a targeted, non-exhaustive literature screen dated 2026-12-24, not a
systematic review, lie detector, or new experiment. It covers the exact v1.0.0
catalog bytes. The JSON matrix preserves source identity (DOI and verified
public locator), review access level, population, task, comparator, sample
units, outcome direction, uncertainty where extracted, methodological
limitations and the distinction between direct and adjacent evidence.
A missing numeric interval means not extracted, not certainty. Values are
published findings, not VeritasLab measurements. Counts are not pooled across
studies because samples, tasks and endpoints differ.

## Inclusion and interpretation

The versioned rubric in [evidence.json](evidence.json) includes peer-reviewed
papers, dataset benchmark reports, meta-analyses and reviews, and explicitly
retains contrary evidence. Search topics and review scope are recorded there.
Qualitative context and adjacent studies are not converted into validation of a
more specific phenomenon. Every technique has **three separate evidence
assessments**: observable measurement, emotion interpretation and veracity
prediction. Non-applicable axes and evidence gaps are documented. "Direct
support" is confined to measurement of behavior, not hidden states.

The review was performed by one research pass. Independent re-screening and
replication remain necessary. None of these published estimates is a model
weight, a threshold for an individual, or proof of a false statement.

| Catalog ID | Motion or observable measurement | Emotion | Veracity | Disposition |
|---|---|---|---|---|
| EK-MICRO | Direct research examples; own detector unvalidated | Context-limited | Mixed duration estimates; null training transfer | Test reviewed movement spans |
| EK-SHRUG | Specific unilateral-label benchmark gap | N/A | Broad frequency effect near zero | Exploratory motion |
| EK-GAZE | Manual coding; domain-specific pose correction needed | N/A | Contrary to general aversion/directional rule | Excluded (quality control only) |
| EK-SAD-BROW | Adjacent AU technique | Context-limited | No direct validation | Test brow movement |
| EK-HEAD-SPEECH | Adjacent pose and dialogue evidence | N/A | Broad inconsistency evidence is not timed mismatch validation | Test reviewed alignment |
| EK-LOW-EXPRESSION | Adjacent AU measurement | Context-limited | Facial expressiveness estimate inconclusive | Excluded (nuisance control) |
| EK-SELF-TOUCH | Contact-annotation gap | N/A | Broader adaptors near zero | Exploratory visible contact |
| EK-FEAR | Adjacent component measurement | Cross-cultural counterexample | No direct validation | Measure component motion only |
| EK-LIP-PRESS | Adjacent AU technique | Context-limited | Small heterogeneous association | Test movement only |
| EK-NOSTRIL | Specific benchmark gap | Context-limited | No direct evidence located | Excluded |
| EK-SURPRISE | Adjacent AU measurement | Context-limited | No direct validation | Test co-occurrence |
| EK-ANGER-FEAR | Adjacent component measurement | Cross-cultural counterexample | No direct validation | Test transition timing only |
| EK-CAUSE-TARGET | Not an observable motion | No direct cause evidence | No direct validation | Excluded |
| EK-NAME-REPAIR | Linguistic rather than motion | N/A | Adjacent broad correction evidence differs | Exploratory text span |

## Substantive findings and safeguards

- [Yan et al. (2014), CASME II](https://doi.org/10.1371/journal.pone.0086041)
  provides a high-speed laboratory measurement benchmark, not continuous
  interview spotting or intent ground truth. Its 247 selected movements from
  26 participants were recorded at 200 fps; the paper reports 63.41% five-class
  classification on those selected events, not deception accuracy.
  [OpenFace 2.0](https://doi.org/10.1109/FG.2018.00019) establishes an available
  measurement approach; not all candidate channels are in the current adapter
  (#24). Missing channels must remain missing rather than become movement zeros.
- [Porter & ten Brinke (2008)](https://pubmed.ncbi.nlm.nih.gov/18466413/)
  found very few brief microexpressions in their emotional-display task.
  [Matsumoto & Hwang (2018)](https://doi.org/10.3389/fpsyg.2018.02545)
  found a negative-expression composite difference at longer duration bins
  in an instructed task (N=77), but the 40–200 ms bin was inconclusive
  (p=.185). The authors report commercial training-product interests and
  call for larger preregistered replication. [Jordan et al. (2019)](https://doi.org/10.1002/jip.1532)
  found no improvement in veracity judgment after microexpression training
  versus sham/no training (N=90); this tests human training transfer rather
  than directly replicating the automated event hypothesis.
- [Sporer & Schwandt (2007), Table 2](https://doi.org/10.1037/1076-8971.13.1.1)
  gives near-zero weighted correlations for gaze aversion and adaptors,
  and a small negative correlation for nod frequency. This does not test
  gesture-to-utterance meaning. [Wiseman et al. (2012)](https://doi.org/10.1371/journal.pone.0040259)
  tested a specific gaze-direction theory and did not substantiate it.
  [McClave (2000)](https://doi.org/10.1016/S0378-2166(99)00079-X) supplies a
  counterexample to treating head movement as a binary yes/no token:
  movements have discourse functions.
- [DePaulo et al. (2003), Tables 3, 4 and 7](https://doi.org/10.1037/0033-2909.129.1.74)
  includes broad visual and verbal correlations, including lip compression,
  shrugs, general expression, broad discrepancy and spontaneous repair.
  Exact sample sizes and intervals are in the matrix; adjacent findings
  are not reassigned to specific name completion, a one-sided shrug or
  timed head-speech conflict. [Luke (2019)](https://pubmed.ncbi.nlm.nih.gov/31173537/)
  documents the risk of inflated correlations through low power and
  selective reporting. No fixed sign is assigned to any feature.
- [Barrett et al. (2019)](https://pubmed.ncbi.nlm.nih.gov/31313636/)
  and [Crivelli et al. (2016)](https://pubmed.ncbi.nlm.nih.gov/27791137/)
  show why label agreement for face configurations does not establish
  felt emotion. In particular, interpretations of gasping configurations
  varied across populations. Label movements, not internal emotions.
- [Reading Lies (2019)](https://pubmed.ncbi.nlm.nih.gov/30609913/)
  places these weak cues in context; [Bond & DePaulo (2006)](https://pubmed.ncbi.nlm.nih.gov/16859438/)
  found 54% mean accuracy on unaided human judgments, not a result of any
  VeritasLab model or proof about a specific cue.

## Interface for downstream issues

`veritaslab.ekman_evidence.load_matrix()` returns the validated full JSON.
`assessments` is a sorted list; index by `technique_id`. Each item records
`movement`, `emotion`, `deception` assessments, `disposition`, candidate
`features`, a measurement `hypothesis`, `controls` and limitations.
Seven `testable_measurement` entries are hypotheses for #33/#34, not
implemented extraction channels. Three `exploratory` entries can be used
only in a separately specified observable-behavior probe or nuisance-control
analysis. Four `excluded` entries must not enter show-derived prediction as
deception cues (one is an additional exclusion relative to #28).

For #35/#36, freeze features and candidate transformations before scoring,
report complete-case and missing-channel support, and compare incremental
value on compatible endpoints only. No known Holmes target is a ground-truth
negative/positive training label. Keep scripted, instructed and verified-claim
domains separate. Independent real-media review, appropriate permission and
calibration are prerequisites to any real performance claim.

## Offline verification

From repo root:

```sh
python -m veritaslab.ekman_evidence validate
python -m veritaslab.ekman_evidence technique EK-MICRO
python -m veritaslab.ekman_evidence coverage > /tmp/evidence-coverage.json
diff -u datasets/ekman/v1/evidence-coverage.json /tmp/evidence-coverage.json
python -m unittest discover -s tests -v
```

Coverage: 14/14 technique IDs; 42 separate endpoint assessments; 14 references.
No public footage, copied transcripts, commercial services, agreements or
dataset access were needed for this literature screen. Zero real samples
evaluated; zero validated veracity rules.
