# D-15 · synthetic logical-record CSV rehearsal

Agent: Dot. Sprint 8 · #120. Next: independent C-08 (#121).

The reference is the exact A-14 revision in #115
`1e78788507928c4e89a12c47a13508ec6af6f70c` and the separate D-14
synthetic gate in #118 `cdf37ca929aed1ec3a60fafbfe24992a9781912c`.
This separate standard-library module does not import, change or weaken D-14
or D-12; no CI configuration changes. Neither PR or this fixture is permission
to run D-13 or M-13. No actual dataset, real hash, record, external source,
media, rights, model or score is used.

## Reproduce the fictional rehearsal

```sh
python -m unittest discover -s tests -p test_polly_d15.py -v
python - <<'PY'
from veritaslab.polly_d15 import synthetic_fixture, synthetic_receipt, validate_synthetic
bundle = synthetic_fixture()
receipt = synthetic_receipt(bundle, scope="D-13")
print(validate_synthetic(bundle, receipt, scope="D-13"))
PY
```

All inputs are built-in, in-memory UTF-8 bytes with an explicit fictional
`SYNTH` marker on every row; source and evidence use only the reserved
`fixture.invalid` domain. No file-path or arbitrary real-input loader exists.
The adapter's schemas are **synthetic schemas**, not claimed to match private
POLLY files. The fake original includes a quoted CRLF, comma and escaped quotes,
so 150 physical lines (including header) yield exactly 148 logical records in
each input. Blank, malformed, missing or extra records are blocked. A missing
or invalid time is retained verbatim for a later contrast adapter; it is not
a corrupt CSV record.

Source keys are assigned **only when reading the verified original's logical
record sequence**: (SHA-256 of exact raw fixture bytes, canonical decimal
logical record 1–148), not physical line number or metadata hash. Derived and
manifest files are indexed by that key, never row position. Both must contain
exactly each of the 148 original keys once. Duplicate or malformed keys, stale
raw SHA, missing/extra records, and key swaps without correct original fields
fail closed. Each derived row must preserve the exact original selection label,
time strings, names, URL and every other fictional raw field (including edge
whitespace); the separate D-14 grouping stage owns its `strip` rule. F/T are
selection labels only and the factuality status is always U. Original order
changes its raw SHA; independently permuted derived and manifest files require
a freshly bound synthetic receipt but preserve key correspondence.

The fictional manifest's clip digest is determined by a synthetic token, not
by reading or hashing media. Global clip digest uniqueness, format, exact
binding and consistency with both derived and manifest rows are checked.
Even a consistent two-file substitution fails against the fixture's declared
original-token mapping. This is a deliberate rehearsal oracle, not the method
for checking real clip bytes or deriving a real trusted manifest.

## Scope and trust boundary

A synthetic receipt binds scope D-13 **or** M-13, synthetic mode and all three
raw byte digests. Two distinct fictional executors, independent reviewer and
written scope reviewer must repeat that binding, known fictional provenance
and scope-specific access decisions, with distinct synthetic names and refs.
A D-13 receipt cannot be used for M-13 or vice versa. Unknown provenance,
access, scope, missing/mismatched receipts, changed bytes (even equivalent
parsed CSV), and changed attestation bindings stop before validation.
The receipt generator and validation rehearse structure and do **not**
authenticate people or consent, establish rights or authorize real access.
The only successful output is an aggregate fictional validation summary
(counts 148/148/148, bijection, U, real_execution_authorized=false); no
individual values, source keys or raw hashes are returned.

Future real work remains separate and blocked: actual file formats must be
reviewed, the original raw bytes and previously trusted derived/manifest
inputs verified by two executors, the real 148-row bijection established,
independence and rights/access independently attested, and C-08/Astra/owner
scope-specific written admission verified. These synthetic tests do not
provide those facts and must never be treated as actual authorization.
