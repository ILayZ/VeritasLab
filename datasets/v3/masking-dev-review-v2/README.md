# Hardened schema-2 masking plan (DATA-03)

This is a review of the **same 20 original development cases** as the frozen
[historical schema-1 sample](../masking-dev-sample/README.md).
The original sample, plans, raw model inputs, outputs, and recorded hashes are
unchanged. No new model calls were made for this review.

For new masking jobs, the default CLI accepts schema version 2 only:

```json
{
  "schema_version": 2,
  "cases": {
    "example-id": {
      "entities": [{"kind": "PERSON", "aliases": ["Ada Lovelace"]}],
      "residual_acknowledgements": {
        "question": {"capitalized_candidates": ["Did"]}
      }
    }
  }
}
```

- Aliases match **exact surface case**, not case-insensitively: a reviewed
  proper name such as `Will` must not rewrite a lowercase common word `will`.
  Explicitly listed case variants of one entity can match independently;
  aliases differing only by case across separate entities remain ambiguous.
- Non-date aliases may not remove digit quantities or recognized English
  number words/ordinals (including hyphenated forms). This conservative
  rule can reject genuine names containing such words; choose narrower
  reviewed aliases rather than silently deleting a figure. The vocabulary
  is a guard, not an exhaustive multilingual numeric parser.
- The date candidate finder includes four-digit 19xx/20xx years and decades,
  plus short apostrophe years/decades. Every claim's entire `as_of` field
  must become one DATE placeholder, regardless of residual acknowledgments.
- Residual candidates include single capitalized words (including
  sentence-initial and Unicode-capitalized names) and acronyms. The CLI
  refuses to write anything if the per-field acknowledged candidate lists
  do not exactly match the actual nonempty lists, including order and
  multiplicity. Omit empty candidate kinds/fields; use an empty object only
  if no candidates remain. Review the error's candidate list manually and
  explicitly acknowledge benign or intentionally retained terms; never
  blindly copy every candidate as an approval. This is not exhaustive NER,
  a guarantee of anonymity, or a hard defense against source lookup.
- The separate audit records the acknowledgments. Truth scoring remains
  disallowed for transformed claims.

## Review and replay

The stricter detector flagged 22 capitalized candidate occurrences across
18 cases. I reviewed them in context: sentence openers, preserved quantities,
generic government-office titles (Administration, President, Sen, Judge),
and the voter-identification abbreviation ID. No date candidates or named
speaker/location residuals were found by this review. Acknowledgments are
recorded in `key/plan.json`; all 50 historical replacements remain exact and
the masked output is byte-identical to the frozen v1 sample. Remaining issue
descriptions can still disclose a story's identity; this does not establish
recognition independence.

```sh
python -m veritaslab.masking datasets/v3/blind/en.jsonl datasets/v3/masking-dev-review-v2/key/plan.json /tmp/veritas-mask-v2
cmp /tmp/veritas-mask-v2/blind/masked.jsonl datasets/v3/masking-dev-sample/blind/masked.jsonl
cmp /tmp/veritas-mask-v2/key/masking-audit.jsonl datasets/v3/masking-dev-review-v2/key/masking-audit.jsonl
```

The shared masked bytes are stored once in the historical sample
(SHA-256 `d207ec39cda5d46563ea56bf2a9e25c3e036c05372f39e9ffb8f3719a9a5d358`).
The new reversible audit SHA-256 is
`067a4e722016193e04b3d051befd98abd6e88bcedc97695b9257ec3174a3d2ca`.
Keep these development-only artifacts separate from any later corrected
partition/version and do not send the plan or audit to a model.
