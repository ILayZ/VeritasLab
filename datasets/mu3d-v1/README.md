# DATA-04 / MU3D private intake v1

**Status: synthetic structural checks only; real-data integration blocked.**
Public repository reviewed 2026-12-24. No MU3D recordings, protected codebook,
annotated texts, agreement copy, signed agreement, access credential or real
participant metadata are in this repository. No paid service, agreement signing,
package download or contact to the authors was performed.

## Source and conditions of access

- [Official repository metadata](https://sc.lib.miamioh.edu/items/79ac38da-cb8e-4eff-be92-ee8765a5c72c/full)
  advertises a password-protected 1.52 GB archive and Excel codebook; it lists an
  Attribution-NonCommercial-NoDerivs 3.0 US rights statement.
- The [public usage agreement](https://sc.lib.miamioh.edu/bitstreams/bb64eb6b-46c7-4cae-a2e6-2adf50bcca79/download)
  was read but not signed or redistributed. It requires formal ethics-board
  preapproval before research using the videos, signed access terms, and author
  approval before redistribution (including across departments/organizations).
  It restricts commercial usage of videos and derived formats, requires
  acknowledgement, prohibits embarrassing or distressing publication/use, and
  requests copies of reports using the videos. It also contains an indemnity
  obligation. The owner must determine eligibility and obtain applicable
  approval before any real-data intake. A private GitHub repo, public link or
  free price does not remove these obligations.
- Lloyd et al., *Behavior Research Methods* **51**, 429–439 (2019),
  [DOI 10.3758/s13428-018-1061-4](https://doi.org/10.3758/s13428-018-1061-4),
  describes 80 participants with one recording in each of four instructed
  conditions. The task is personal relationship description, with instructed
  honest versus dishonest descriptions crossed with positive versus negative
  emotional valence. These are condition labels, **not independently verified
  facts about the world, participant-level deceit judgments, or emotion
  recognition annotations**. Negative valence and grammatical negation are
  different constructs; never derive either from the other.

The original workbook headers, layout, filenames and per-clip contents cannot
be verified without the approved local copy. Do not fetch a mirror to bypass
the agreement. This importer does not guess the original workbook schema:
the explicit normalized export below is the adaptation boundary.

## Local-only procedure, after access and ethics approval

1. Place an authorized copy of the complete original recording set and workbook
   outside Git worktrees on a secure private machine covered by the agreement.
   No transfers to hosted inference, public CI, or a different organization
   without applicable permission. Preserve original bytes. If converting media,
   retain independent source and derivative hashes and verify permissions.
2. Have a qualified authorized reviewer map the Excel codebook to UTF-8 CSV,
   with exactly these four columns. Preserve the original workbook, the
   normalization instructions and its owner-reviewed mapping separately in
   private custody. The source speaker ID is the original codebook's stable
   participant identifier (use consistent ASCII letters/digits/underscore/dot/
   hyphen, at most 128 characters; document any mapping, not a person's name).
   Conflicting case-folded spellings are rejected as `ambiguous_speaker_id`
   (one issue per conflicting identifier group, with two private CSV row
   references, no raw identifiers); a qualified reviewer must reconcile the
   source mapping before retrying. No implicit alias merging or case-folded
   pseudonymization is performed. Non-ASCII identifiers remain invalid.
   One row per clip, condition labels explicitly normalized from the codebook
   rather than filename-derived heuristics. Record only the relative path
   inside the dedicated media root (POSIX separators; no symlinks).

       source_speaker_id,veracity,emotional_valence,relative_path
       synthetic_001,truth,positive,example-1.avi
       synthetic_001,truth,negative,example-2.avi
       synthetic_001,lie,positive,example-3.avi
       synthetic_001,lie,negative,example-4.avi

   These illustrative entries are fabricated, not actual MU3D filenames or data.
   Real CSV contains exactly 320 rows, 80 distinct speaker IDs and four distinct
   conditions each. Extra columns are rejected: no demographics, ratings,
   transcripts or additional restricted metadata are ingested.
3. On the authorized local Linux machine, choose an unused directory outside Git
   and generate a persistent private pseudonym key **once**:

       umask 077
       PRIVATE="$HOME/private-mu3d"
       mkdir -p "$PRIVATE"
       (set -o noclobber; python -c 'import secrets,sys; sys.stdout.buffer.write(secrets.token_bytes(32))' > "$PRIVATE/pseudonym.key")
       chmod 600 "$PRIVATE/pseudonym.key"

   Retain this key in authorized private custody; never print or commit it.
   Reusing the same key and stable source speaker IDs reproduces pseudonyms and
   speaker splits. Changing the key changes IDs and splits. Freeze the key and
   normalized CSV before training or testing; no reseeding based on outcomes.
4. Only when real access **and existing ethics-board approval** have been
   confirmed, run from the VeritasLab source checkout (all data inputs and
   outputs outside Git). These two flags are caller attestations, not an
   agreement signature, permission request or independent proof.

       python -m veritaslab.mu3d \
         --authorized-local-copy --ethics-approved \
         --codebook "$PRIVATE/normalized.csv" \
         --original-codebook "$PRIVATE/original.xlsx" \
         --media-root "$PRIVATE/recordings" \
         --key-file "$PRIVATE/pseudonym.key" \
         --output "$PRIVATE/intake-v1"

   Output must be a new directory. No overwrites. For a structural failure, exit
   code 2 and a private audit only (no benchmark manifests). A malformed input
   schema or filesystem/authorization precondition failure may stop before
   creating an audit; correct the input and start a fresh output directory.
5. The structural report is NOT an authorized real-data audit. Before enabling
   any real evaluation or closing #30, an authorized reviewer must separately
   confirm the institutional/ethics approval and usage scope, original workbook
   mapping, exact media-to-participant/condition alignment, decodability of all
   320 clips, and completeness. Byte hashes detect exact duplicates, not
   perceptual/re-encoded duplicates or near matches. Review near duplicates
   separately and confirm the same people do not cross external cohorts.
   Retain reviewer decisions and evidence privately, pin the audit and output
   hashes, freeze the split, then document aggregate permitted status.
   There is no software path that fabricates an integration-complete verdict.

## Private outputs and evaluation interface

| File | Purpose / schema |
| --- | --- |
| `blind.jsonl` | `{id,speaker,split,domain,label_scope}`; domain `mu3d`, scope `instructed_deception`. Pseudonymous IDs are keyed SHA-256 HMAC (not anonymous). |
| `labels.jsonl` | `{id,instructed_deception,emotional_valence}`; 1 = instructed lie, 0 = instructed truth, valence is positive/negative. Separate evaluator-only key. |
| `media.jsonl` | `{id,relative_path,sha256,bytes}`; local media loader only. Verify against original files before use. |
| `audit.json` | Counts, issues, separate workbook and normalized CSV SHA-256, output hashes, deterministic split sizes and private provenance. Always `integration_complete:false` until an independent audit outside this importer. |

The blind table is a scheduling manifest, not an inference prompt. Only load
the media bytes for the specific ID and permitted question, never pass source
paths, filenames, codebook, media hashes, split, speaker identity, other
recordings from the same participant or labels to the model. The recordings
can themselves reveal identity/condition; pseudonyms do not guarantee
anonymity. Keep all four outputs private (even hashes and pseudonyms). The
permissions guard rejects Git worktrees, traversal and symlink media paths;
it cannot prevent a person from copying generated files into Git elsewhere.

### Frozen split policy

HMAC-SHA256 with domain/version separation ranks the 80 participant IDs
independently of CSV order, condition, valence and path. First 48 speakers are
development, next 16 validation, final 16 test. All four clips from each
participant remain in a single split; each split is balanced in all four
condition cells. Never train against held-out labels. Use participant clusters
for paired intervals (#35); report instructed deception separately from
scripted scenes, factual claims and observational cue labels (#36). No factual
accuracy or person-level detection claim follows from this design.

## Offline verification and experiment record (2026-12-24)

Run:

    python -m unittest discover -s tests -p test_mu3d.py -v
    python -m unittest discover -s tests -v

Synthetic test data are regenerated in temporary directories. The byte stubs
are intentionally not decodable video. The CLI test produces:

| Cohort | Speakers | Clips | Each condition |
| --- | ---: | ---: | ---: |
| Development | 48 | 192 | 48 |
| Validation | 16 | 64 | 16 |
| Test | 16 | 64 | 16 |
| Total | 80 | 320 | 80 |

All 320 stub hashes unique; 0 split speaker overlaps; 320 one-to-one
blind/label/media entries. Reversing the CSV row order preserved byte-identical
blind, labels and media manifests with the frozen key. Mutation tests reject
wrong schema, path escape, symlink, empty/missing clip, repeated condition,
same path, exact duplicate bytes, an incomplete factorial design and
case-variant aliases across otherwise complete participant groups. An alias
conflict emits only `audit.json` and no split, even after input reordering;
consistent uppercase IDs still import. Real-mode
test uses a synthetic workbook stub and verifies that missing ethics
attestation blocks intake and caller attestations still do not imply
independent validation. Ten synthetic tests pass. No real clips opened,
real alignment verified, model training, predictions or deception-accuracy
measurements. The authorized real-data audit remains a blocker.
