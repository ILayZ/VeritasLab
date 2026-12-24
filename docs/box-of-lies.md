# DATA-05: Box of Lies (offline annotation intake)

**Status:** implementation and actual public annotation inventory complete;
authorized recordings, independent per-object label review and audiovisual
alignment are not available. **Zero real scoreable examples.** Do not treat
episode-level game outcomes, opponents' guesses or the original label
convention as objective factuality or use them as model features.

## Access and source verification (2026-12-24)

- [Soldner, Pérez-Rosas & Mihalcea (NAACL 2019)](https://aclanthology.org/N19-1175/),
  §§3–6 ([authors' PDF](https://lit.eecs.umich.edu/files/multimodalDialogDeception.pdf)).
- [Author downloads listing](https://web.eecs.umich.edu/~mihalcea/downloads.html#multimodalDialogDeception)
  lists the annotation dataset and a page-wide GNU GPL notice for data/software.
  It does **not** license NBC footage. The paper's footnote 2 describes its
  authors' fair-use rationale; this is not blanket permission for redistribution.
  No agreement signed, payment, user account, footage retrieval or contact.
- The [official v1 ZIP](https://web.eecs.umich.edu/~mihalcea/downloads/multimodalDialogDeception.zip)
  HEAD returned 200, 409,677 bytes; a ZIP directory range request returned 206.
  Inspection confirmed annotation-only content before downloading. ZIP integrity
  passed; 25 EAFs, 1 README, 2 directories and 1 .DS_Store entry. Archive held
  privately; only code, synthetic tests and aggregate inventory in Git.
- Pin SHA-256 `50072c27a02cdaa962f254edd4bcbbe20318eb59b15010b67d8a028ecbef0bfe`.
  Preserve source archive and pseudonym key privately; do not put original
  annotations, transcripts, filenames containing names, real labels or media in Git.

## Actual annotation results

See [official-v1-inventory.json](../experiments/box-of-lies/official-v1-inventory.json).
The paper describes 25 clips, 26 participants, 68 rounds (29 truthful, 39
deceptive) and 1,049 utterances (187 truthful, 862 deceptive; Table 5 has an
inconsistent total). The v1 release has 25 EAF files and 68 describer spans;
caption metadata lists two recurring guests through multipart recordings,
giving **23 distinct guest captions and 24 participants including host**, not
the paper's 26. This is a conservative grouping from captions, not an
independent identity audit. All episodes share the same host.

| Observed locally (annotation space only) | Count |
|---|---:|
| EAF tier instances (27 per clip) | 675 |
| Positive-duration aligned annotations | 13,863 |
| Verbal spans (empty spans excluded from candidates) | 2,036 / 967 empty |
| Nonempty host / guest utterance candidates | 564 / 505 |
| Source veracity spans (lie / truthful) | 144 / 81 |
| Nonempty face/head annotations | 7,466 |
| Candidate verbal spans fully contained in exactly one describer span | 1,027 |
| Outside or crossing describer spans | 42 |
| Single original veracity label covering >50% of candidate span | 1,064 |
| Ambiguous or unmatched original label | 5 |
| Reviewed media alignment / independently checked object claims | 0 / 0 |

The 1,069 raw nonempty transcriptions are **not** equivalent to the paper's
1,049 classified utterances. No undocumented exclusions were imposed to
force a match. Overlap is diagnostic only; the EAF veracity convention defaults
non-descriptive speech to deceptive, and the original paper's dialogue
features use label counts. Neither is acceptable as blind predictive evidence
here. EAF's time slots are annotation timestamps, not verified media PTS,
lip sync, speaker confirmation or a game reveal boundary.

## Reproduce the inventory and create a private review draft

Use a private working directory **outside every Git checkout**. Commands are
offline after acquisition of permitted annotations. The archive is data,
never executed or extracted into the repository. Example:

```bash
umask 077
PRIVATE="$HOME/private-box-of-lies"
mkdir -p "$PRIVATE"
# Place the official annotation-only ZIP obtained above here.
printf '%s  %s\n' 50072c27a02cdaa962f254edd4bcbbe20318eb59b15010b67d8a028ecbef0bfe \
  "$PRIVATE/official.zip" | sha256sum -c -
# Generate once, only if missing; do not overwrite or share the key.
test -f "$PRIVATE/pseudonym.key" || (umask 077; head -c 32 /dev/urandom > "$PRIVATE/pseudonym.key")
python -m veritaslab.box_of_lies stage-archive \
  --archive "$PRIVATE/official.zip" --pseudonym-key "$PRIVATE/pseudonym.key" \
  --output "$PRIVATE/review-draft"
diff experiments/box-of-lies/official-v1-inventory.json "$PRIVATE/review-draft/report.json"
```

The draft manifest is not a blind request; it has raw transcripts and
source-assumption labels and deliberately has unset access review, cutoffs,
describer IDs and clock offsets. The generated private `review_rounds.jsonl`
contains the source's outcome-sensitive descriptors; `review_orphans.jsonl`
contains turns not wholly within one round. `review_gestures.jsonl` contains
original face/head observation spans with speaker, episode and channel,
**unverified alignment** and no label. It can seed review for CROSS-01 (#34)
but not be scored as an independently labelled mismatch dataset. Do not copy
this draft into a model prompt. `inventory-eaf` also provides a content-free
count of a local EAF's time slots and annotation types.

### Reviewer workflow and normalized manifest v1

Keep the original draft unchanged and work on a private copy. First review
pre-outcome dialogue and observable gesture pairs with outcome material hidden
from the observation reviewer; then separately verify each target description
against the original object. Record disagreements as ambiguous. Never infer
actual objects from the target transcript, other guesses, or round labels.

1. Account for repeated guest aliases, multipart source recordings and
   duplicates; assign stable canonical local speaker IDs and episode IDs.
   Distinct speaker ID spellings that collide after Unicode NFKC normalization
   and case folding block import before any split is exported. Resolve the
   identity ambiguity in the reviewed manifest; the importer never silently
   combines identities. This check is not a comprehensive identity audit.
2. With authorized original media (not downloaded by this code), independently
   verify speaker, source timebase, complete question/answer, offsets and edits.
   Establish each round's actual boundaries and earliest outcome-bearing frame
   or utterance (including audible reveal, visual object, score/laughter
   overlays if they reveal the outcome, and opponent guesses); exclude all
   subsequent or crossing turns. Previous rounds are never used as context.
   Drop ambiguous synchronization; do not guess missing values.
3. For each pre-cutoff descriptive turn use `description` when no question
   precedes it, or `answer` and an explicitly reviewed prior opposite-speaker
   `question_turn_id` from the same round. Non-descriptive turns are
   `other`, `question`, `guess` or `reveal`. Set `object_label` only after
   statement-specific review. A mixed or indeterminate description is
   `ambiguous` (not deceptive by inheritance).
4. Write the private normalized JSON object:
   - top level: schema (`veritaslab.box-of-lies.v1`), corpus
     (`authorized`; `synthetic` only for test material), access_review (local
     review reference, explicit operator assertion, not a license grant),
     episodes.
   - episode: episode_id, source_id (canonical stable recording identity),
     media_file (relative to a private media root, or null), duration_ms (actual
     media duration), clock_offset_ms (annotation→decoded-media signed offset),
     participants (exactly one host and guest, each speaker_id and role), rounds.
   - round: round_id, start_ms, end_ms, cutoff_ms (annotation-clock integer
     milliseconds), describer_id, round_label, actual_object, opponent_guess,
     game_outcome, review_status (verified/unverified/ambiguous), evidence_ref,
     turns. Label choices: truthful/deceptive/unknown/ambiguous. Nullable
     evidence/object/guess/outcome/describer accepted only when consistent with
     review status.
   - turn: turn_id, speaker_id, kind, start_ms, end_ms, text (null if missing),
     question_turn_id (null if genuinely absent), annotation_label (original
     assumption), object_label (separate independently reviewed outcome),
     review_status (reviewed/unreviewed/ambiguous), evidence_ref, alignment_status
     (reviewed/unverified/ambiguous). A reviewed turn needs a reference; an
     ambiguous review, unavailable media, missing referenced question, or
     unverified synchronization cannot yield a scoreable object label.
   - The basic adapter handles a single reviewed constant offset only.
     Piecewise drift, edited sources and uncertain matches require prior
     independent normalization; the importer does not verify physical video
     timestamps or detect edits. Keep original time mapping evidence privately.
5. Run:

```bash
python -m veritaslab.box_of_lies import \
  --manifest "$PRIVATE/reviewed.json" --media-root "$PRIVATE/media" \
  --pseudonym-key "$PRIVATE/pseudonym.key" --output "$PRIVATE/normalized"
python -m unittest discover -s tests -p test_box_of_lies.py -v
```

Outputs are private new 0700 directories, 0600 files. The importer refuses
Git paths, invalid fields, duplicate episode/source identifiers or media
bytes, repeated round/turn IDs, out-of-bounds intervals, same-speaker overlap,
outcome turns before cutoff, media traversal and unreviewed labels.
`blind.jsonl` is only ID + question (nullable) + answer; no speaker identity,
round ID, label, actual object, outcome or source hash is a model input.
`cases.jsonl` is separate private grouping/provenance (not model features);
`key.jsonl` is a private label/evidence table with `true` = 1/0/null.
Unknown targets may be retained for coverage diagnostics but cannot count as
labelled accuracy examples. The output cannot prove reviewer claims or strip
incidental personal names from transcript text; never publish the private
projection. The private key provides HMAC identifiers, not anonymity.

## Grouping and downstream evaluation

Use `cases.jsonl` only to manage split eligibility, not as predictor inputs.
`endpoint=game_object_description` is **not** political claim factuality,
intention, or spontaneous deception. A connected component links all
participants by episode, including listeners. Assign whole components using
seeded deterministic hash ordering without using labels. With one recurring
host across the archive, strict three-way speaker+episode-disjoint split is
impossible: return `unassigned`. Guest-only diagnostic splits group the
recurring guest recordings and exclude host targets, but still share host and
production conditions and are explicitly *not strict*. Do not use the proxy
as confirmatory independent evaluation. Independently validate label balance,
media and shared-event grouping before any fit. #35 and #36 may use verified
compatible object-description labels only in this separately reported
game-show domain; currently there are none. No model was run.
