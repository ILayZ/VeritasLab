# Roadmap

v0.1 ships a reproducible offline text pilot. v0.2 expands to 200 claims and compares four models. v0.3 introduces voice, v0.4 adds facial movement, v0.5 compares modalities, v0.6 provides a review timeline. Reserve v1.0 for independent validation.

## RES-01 · P0 · Freeze the pilot protocol

Document the unit of analysis, evidence hierarchy, split policy and treatment of abstentions. Review the protocol before collecting predictions.

## DATA-01 · P0 · Import the 23 pilot exchanges

Verify archived checksums, reconcile ten bilingual IDs with the evidence key and keep thirteen directness cases separate. Document media offsets.

## DATA-02 · P0 · Build a 200-claim evaluation set

Collect 50 cases per truth × polarity cell. Preserve transcripts, time ranges, source links and adjudications. Group split by speaker and event.

## DATA-03 · P0 · Automate blinded transcript preparation

Replace names, dates and identifying entities consistently. Retain the proposition and negation. Test for residual identifiers and audit a sample manually.

## EVAL-01 · P0 · Build a reproducible benchmark runner

Generate isolated requests, validate predictions, freeze prompt and run metadata and reproduce baseline outputs in CI. Support recording failures without dropping cases.

## EVAL-02 · P0 · Report metrics and uncertainty

Implement Brier, coverage, ROC-AUC, precision, recall and false-positive rate. Test ties and single-class inputs. Add paired bootstrap intervals clustered by speaker.

## LLM-01 · P0 · Compare GPT, Gemini, Qwen and Gemma

Pin model revisions and decoding settings. Run isolated exchanges and retain raw responses, failures and recognition flags. Compare the same IDs to both baselines.

## LLM-02 · P1 · Compare four prompt strategies

Version direct, manipulation, consistency and combined prompts. Freeze the paired evaluation and report all four outcomes on the same split.

## LLM-03 · P0 · Measure recognition and context leakage

Run masked versus paraphrased controls with a separate recognition probe after scoring. Report performance excluding recognized cases and verify no evidence fields enter requests.

## AUDIO-01 · P1 · Extract acoustic features

Align speaker turns, measure pauses, pitch and speaking rate, flag poor recordings and validate timing on the two historical clips.

## FACE-01 · P1 · Extract facial movement features

Track the interviewee, reject cuts and missing faces, record action units or blendshapes with timestamps and verify alignment against reviewed windows.

## BASE-01 · P1 · Build speaker-specific baselines

Estimate robust reference distributions from disjoint prior speech. Document minimum coverage and test that target windows cannot influence normalization.

## FUSION-01 · P2 · Compare seven modality combinations

Use one fixed held-out split for each nonempty subset of text, voice and face. Report incremental value, calibration and missing-channel behavior.

## UI-01 · P2 · Build a claim review timeline

Link evidence and transcript spans to video time. Show ranked review candidates, uncertainty, missing data and abstentions. Verify navigation on both interviews.
