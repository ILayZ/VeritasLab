# D-14 · separate synthetic admission rehearsal

Scope: #112, continuation of #105; **candidate A-14 only**, with no admission
for D-13 or M-13. D-12's module, flags and gate are unchanged. No private inputs,
media, source fetches, model fitting or real outcomes were used. F/T remain
selection labels, and claim factuality remains U.

The exact public #115 candidate revision is
`1e78788507928c4e89a12c47a13508ec6af6f70c`; SHA-256 of
`docs/research/polly-selection.md` at that revision is
`e7c4eac6986003ef913dab25678707706820ebcff4b53fa5b13950585ce732e9`.
An exact snapshot is in `tests/fixtures/polly_d14/a14-candidate.md` for offline
CI and historical reproduction, not as a substitute for the live protocol.
Any new candidate revision **or** digest requires a new review/pin.
The updated pin incorporates Astra's post-C-07 revision on decision rule,
degenerate intervals and exact input schema. The former candidate
`295744a5726646eb5c1d0ca902119643dbe03604` is superseded and rejected by
the current gate. The revised candidate and implementation require fresh
independent C-07 together; neither constitutes genuine admission.


## Reproduce

From this PR checkout:

```sh
python -m pip install numpy==2.3.5
python -m unittest discover -s tests -p test_polly_d14.py -v
python -m veritaslab.polly_d14 --synthetic demo \
  --protocol tests/fixtures/polly_d14/a14-candidate.md \
  --protocol-head 1e78788507928c4e89a12c47a13508ec6af6f70c
```

The CLI has no input CSV, manifest, arbitrary receipt, output path or real-mode
argument. The synthetic Python API requires typed, marked fictional fixtures,
matching synthetic receipts and exact pinned candidate bytes. A synthetic row's video source must be blank, an HTTP(S) URL on a reserved
`.invalid` domain, or a valid A-14 YouTube URL whose canonical ID matches
`SYNTH[0-9]{6}`. The latter is an intentionally fictional fixture marker;
no URL or ID is queried or treated as proof of authenticity. This rehearsal
boundary is stricter than the general A-14 URL parser: only the recognized
YouTube host/path patterns resolve as identities; `.invalid` stays unresolved
and blocks inference in structural pairs. Ordinary IDs are rejected throughout
the full input, even on rows excluded by pairing. Possible aliases are checked
by NFKC, casefold and collapsed whitespace, without auto-merging subjects.

A mandatory
fixture-generated receipt is not a real authorization. It is not authenticated;
a malicious caller can construct fictional attestations, and this code must
never be promoted to accept production data simply by changing these strings.

The example deliberately includes one pair with invalid starts, one tied pair
and one invalid end. It yields 8 rows, 4 structural pairs, N=3 (1 later,
1 earlier, 1 tie), N_end=2, N_sep=1; primary contrast 0, bootstrap
[-0.5, 0.5], exact sign p=1. These are synthetic test values, **not POLLY
results**. Its p=1 means insufficient evidence, not proof of no shift. The sensitivity contrasts are 0.25 and 0.50 respectively. Only the
primary receives inference, and only with independently confirmed person
and recording identity; a repeated or unresolved source anywhere among
structural pairs blocks inference. The only decision is the primary
two-sided exact sign test at p <= 0.05, with direction given by the sign
of the contrast. Above 0.05, report insufficient evidence, never absence;
without a test, report descriptive-only. The bootstrap is descriptive
even if its bounds disagree with the sign test; coincident bounds are flagged
uninformative (including N=1 and all ties). Secondary slices never decide.
The interval carries the explicit caveat that person matching by metadata can
be erroneous. The positive control covers all rows,
including non-pairs. A second fictional, asymmetric 20-pair reference checks
the actual sorted score vector, seed, fixed NumPy version, exact sign test,
bootstrap percentiles and permutation/swap invariance (11 later, 6 earlier,
3 ties, contrast 0.125, interval approximately [-0.075, 0.30]). These are
also fixture values, not POLLY findings. Mutation regressions explicitly guard
pair-sort removal, wrong seed, omitted NumPy version gate, equal end/start
acceptance, and duplicate JSON keys despite a byte-matched receipt.
The report never contains individual rows, row keys,
names, source URLs, clip digests or even ordered hash commitments.

## Receipt rehearsal and outstanding production gate

A real D-13 admission must be independently reviewed after the implementation
and protocol are frozen. The synthetic receipt rehearses binding to protocol
revision/digest, implementation source digest, and exact three input byte
digests, scope D-13, two distinct executors, independent C-07 reviewer,
written admission author, and distinct label-blind independence reviewer.
Each attestation repeats the entire binding and has its own named reference
and decision. Unknown/failed independence allows descriptive aggregates only;
missing/stale/inconsistent/access-unconfirmed admissions stop all calculations.

The rehearsal uses fictional JSON representations of the source rows,
derived rows and trusted clip-hash manifest. It tests full one-to-one
correspondence, unchanged source fields, U, and global hash completeness
and uniqueness **before** filtering. This does not yet parse/verify the actual
private formats, verify 148 real rows, authenticate signatures or establish
whether permission exists. No trusted real manifest has been obtained or
recreated by hashing media.

Production remains **unavailable** pending:
1. C-07 (#114) independently reviews exact protocol and implementation
   revisions (including the implementation source digest and tests).
2. Two executors independently establish the official raw byte SHA-256
   (A-14 pins it), derived-table and trusted-manifest byte hashes, versions,
   identity correspondence, rights, scoped access and provenance. All 148
   source rows must correspond one-to-one with unchanged F/T, time and U.
   Future real source keys must be the official raw byte hash plus the logical
   CSV data-record number 1–148, assigned only when parsing the verified
   original (quoted newlines are not new records). Require exactly 148 valid
   logical rows in each input with a bijection, no missing/extra records or
   renumbering. This adapter does not exist in D-14.
3. Independent label-blind person/source check is documented without visiting URLs.
4. Astra/owner explicitly gives written D-13 admission tied to the exact
   protocol and implementation revisions and the three input hashes.
   M-13 requires its own separate admission.
5. The real input reader/authentication boundary is implemented and reviewed
   with the above exact receipts and actual schemas, before any real execution.
   A synthetic approval must never be accepted as a real authorization.

Keep real receipts and all row-level inputs/reports outside GitHub. No
automated scoring is scheduled by this change.
