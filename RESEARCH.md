# Protocol v0.1

The primary outcome is mean squared error of the probability of a supported claim (Brier score). Compare with constant 0.5 and a fixed English negation heuristic. The latter is a diagnostic for wording bias and was chosen after seeing the pilot. Evaluate directness independently. Never infer lying from emotion, hesitation or a label alone.

Use one exchange per fresh context, no search or speaker identifiers. Archive prompt and data hashes, model revision, decoding settings, recognition flags, failures and raw responses. Freeze predictions before accessing the key. If a response addresses the wrong proposition, record the mismatch and report sensitivity separately. No silent retries or omissions.

Treat these ten paraphrases as exploratory. Repeated speakers, translated duplicates and six doping examples prevent population inference. For v0.2 group by speaker and related event before splitting, balance response polarity within each class, adjudicate claims independently and reserve an untouched test set. Report uncertainty at speaker level. Use identical held-out examples for all modality comparisons. Evaluate audio and video only when alignment and speaker identity are verified.
