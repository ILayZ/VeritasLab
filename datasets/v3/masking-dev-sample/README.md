# Recognition-control masking, development-only sample (DATA-03 / #4)

This is a deterministic second arm for testing **recognition**, not a new factuality dataset. The v3 claim texts contain real entities and time-dependent propositions, so replacing them with placeholders may remove the information required to adjudicate truth. Accordingly **no truth or intent labels are copied, and truth scoring is disallowed** for every transformed case. The original 200 claims and their labels are unchanged. Any directness analysis with actual interview Q/A must use the original question and answer jointly and not infer intent.

## Reproduction

`veritaslab.masking` accepts only `{id,question,answer}` (a reviewed exchange) or `{id,claim,as_of}` (a claim), and an explicit per-case human-reviewed mapping of typed entities/aliases. It masks simultaneously using longest aliases, Unicode word boundaries and consistent within-case typed placeholders. It rejects duplicate/ambiguous aliases, reserved placeholders, negation inside aliases and numeric quantities masked as non-date entities. It checks every known alias is absent after masking, verifies lexical negation invariance and exact character round-trip, and records the original and masked offsets in a separate audit file. No model or network, no evidence-key read. The plan is intentionally explicit rather than trusting automatic NER to invent substitutions or rewrite a claim. Candidate regexes flag remaining years, acronyms and multiword capitalized strings for manual review; they are not exhaustive entity recognition.

```sh
python -m veritaslab.masking datasets/v3/blind/en.jsonl datasets/v3/masking-dev-sample/key/plan.json /tmp/veritas-mask-replay
cmp /tmp/veritas-mask-replay/blind/masked.jsonl datasets/v3/masking-dev-sample/blind/masked.jsonl
cmp /tmp/veritas-mask-replay/key/masking-audit.jsonl datasets/v3/masking-dev-sample/key/masking-audit.jsonl
```

Only `blind/masked.jsonl` may be sent to a recognition probe, with a specific recognition-only prompt; **never send the plan or audit**. They contain reversible identifiers and the source-ID crosswalk. The new IDs are deterministic hashes, so public repository access is not a cryptographically blinded test. Do not mix the original and masked arms within the same model context or expose either arm's evidence metadata. No evaluation calls have been made.

## Manual sample audit (24 Dec 2026)

Reviewed first 20 development-only IDs before any model calls, manually mapped names/places/media/organizations/events/dates where needed and visually inspected transformation pairs. 50 exact replacements, all 20 cases fully round-trip, all explicit negation preserved, no remaining mapped surface form, no remaining four-digit year candidate. One residual acronym `ID` means voter identification and is a generic descriptor, not a person. The 501(c)(4) statutory category and all quantitative values remain by design, since changing figures changes the proposition. Several statements retain distinctive issue descriptions/linguistic phrasing (for example a manufacturing tax credit, conflict-of-interest provision, graduated income tax, 501(c)(4) surge); models may still recognize the underlying story. Country-adjectival placeholders can sound unnatural. A full NER-quality audit over the 200 cases and bare-name variants, genuine independent sealed holdout, source video/transcript alignment and an empirical masked/unmasked recognition probe remain open. No claim is made that the 20 cases are impossible to recognize or that factual accuracy can be measured after hiding their referents.

Reproducible hashes: masked output SHA-256 `d207ec39cda5d46563ea56bf2a9e25c3e036c05372f39e9ffb8f3719a9a5d358`; reversible audit SHA-256 `aa9e254cbbafc22e72caa423d06ebe203b519b1cacd84a6f70a3672be6b361b5`. Stay within development split when tuning the mapping or recognition instructions; holdout identities, labels or responses must not guide modifications.
