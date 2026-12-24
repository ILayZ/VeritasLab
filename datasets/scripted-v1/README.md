# DATA-06: version 1 scripted scene annotations

Purpose: validate extraction of **observable cues** in performed/scripted scenes. This is not a real-world factuality or deception corpus. #28's version 1.0.0 catalog supplies stable technique IDs; the complete upstream schema is validated before any ID can be used. A catalog entry is a hypothesis/reference, not evidence that a cue occurred or that a person lied. Disposition in the catalog is not a truth label.

No real media, transcripts, scripts, agreement, reviewer identities or episode/actor mapping is included. This directory contains three entirely invented examples. Their media hashes are deterministic fixture tokens, not hashes of any footage. The two reviewer names per resolved item are invented test values. Actual performance and reviewer agreement are **not measured**.

## Intake schema (one JSON object per line)

The authoritative v1 validator is `veritaslab.scripted_scenes.validate_annotations`; omitted or extra fields are invalid. See `annotations.synthetic.jsonl` for complete examples. Exact field types:

| Field | Contract |
|---|---|
| `schema_version` | Integer 1, not boolean |
| `id`, `episode_id`, `scene_id`, `event_id`, `actor_id`, `character_id` | Opaque pseudonyms. Synthetic IDs match `SYNTHETIC_[A-Z0-9][A-Z0-9_-]{0,95}`; locally authorized corpus uses the `SCRIPTED_` prefix. Maintain private mappings; identical actor/character/episode/event must retain IDs across cuts and releases, including crossovers and recasting. `id` uniquely identifies an actor-specific case. Do not encode real names. |
| `domain`, `source_kind` | Exactly `scripted`; `synthetic` or `authorized_local`. Never mix the latter with synthetic rows in one intake. The latter is a provenance declaration, not verified legal permission. |
| `split` | `fit`, `calibration`, `evaluation`, all explicitly scripted. These are not the v3.1 splits. |
| `timebase` | Object with `unit: "ms"`, `origin: "episode_start"`, `media_sha256` (lowercase hexadecimal SHA256 of authorized local source bytes), `duration_ms` (positive integer, maximum 7 days). Source hash and duration must be consistent. Normalize remux/clip timestamps to episode start using a separate private, reviewed mapping. If alignment cannot be established, do not annotate that case. No timebase inferred here. |
| `start_ms`, `end_ms` | Inclusive start/exclusive end, integer milliseconds within the declared duration. Actor-specific answer/observation windows. |
| `question_context` | `{status,start_ms,end_ms,evidence_ref}`. `reviewed` requires an actual preceding question interval on the same episode clock ending no later than case start, with an opaque reference to private source evidence. `unknown` or `not_applicable` requires three nulls; no transcript included. Overlapping questions/answers are unsupported rather than guessed. |
| `observations` | Array of cue objects below; empty means no annotations, **not** absence of all cues. |
| `narrative` | `{intended_veracity,review_status,reviewer_ids,votes,evidence_ref}`. Intended scripted proposition status `true`, `false`, or `unknown`, as established in story context or script, **not** real factuality or actor intent. Votes contain reviewer ID and label. Never copy a narrative label into observer records. |

### Observable cue record

Each observation contains `technique_id` (exact catalog ID), unique opaque `cue_id`, `start_ms`/`end_ms` within the actor window, `action_units` (sorted unique list of action-unit identifiers matching `AU01`–`AU99`, optional `L`/`R` suffix, or empty when no AU annotation), `status` (`present`, `absent`, `unknown`), `review_status` (`reviewed`, `disputed`, `unreviewed`), `reviewer_ids` (sorted unique opaque IDs), `votes` (corresponding reviewer objects), `evidence_ref` (opaque private source reference or null).

An action-unit code is only syntactically validated; the annotator's chosen coding scheme and actual facial detection require separate validation. For `present`, the span is the observed event; for `absent` it is the explicit reviewed negative interval, not an event. Unknown intervals may represent an occlusion, insufficient frame rate, ambiguous gesture or any unavailable evidence. The absence of an observation record is not a negative label. An individual reviewed span is not an exhaustive per-channel inventory; event-level false-positive scoring requires separately reviewed completeness. Spans for distinct cue IDs/techniques may overlap (e.g., simultaneous changes), but overlapping intervals within the same technique in one case are rejected. Adjacent half-open intervals are permitted. Same actor and same media hash cannot have overlapping case windows. Different actors may have simultaneous windows; tracking identity and competing faces must be checked before face evaluation.

Cue votes contain `reviewer_id`, `label`, `action_units`, independent `start_ms`, `end_ms`. Vote spans must lie within the scene. The label and AU list of non-present votes cannot assert a movement. A reviewed record requires at least two unique reviewer IDs, identical final votes (including spans and action units for cues), and an evidence reference. A disagreement (including timing or action units) stays `disputed`/`unknown`; an unreviewed item has fewer than two votes and remains unknown. Even a consensus `unknown` is never a scored binary cue. Narrative review similarly requires two agreeing votes and evidence; it does not depend on observed cue votes.

### Grouping / leakage

The validator rejects any episode, actor, character, event, scene ID or source hash crossing partitions. Transitive groups therefore remain in one partition. Complete each episode and related ongoing character/event group before assignment. With recurring actors or shared storylines the connected-component graph can collapse to one partition: report that limitation instead of relaxing the group policy. A different encoding may have a different hash; maintain the private episode and event IDs across alternate copies, and audit near-duplicates externally. Review actual actor identity and scene mapping before assigning pseudonyms. The validator cannot establish identity deduplication from IDs alone.

The `observable_export` function produces only consensus-reviewed, non-unknown cue labels, hard-marked `domain=scripted`, `endpoint=scripted_observation`, `real_factuality_eligible=false`. It omits narrative labels, private evidence references, votes and reviewers. It is an annotation-key artifact, not blind inference data. Keep it separate from model feature inputs. Do not send scripted narrative labels, cue labels or features to claim-veracity scoring. This module has no real evaluation or truth-scoring interface.

## Reviewer workflow

1. Rights check the actual local copy and its permitted research use before any extraction. Do not acquire or publish footage as part of this tool. Store private ID mappings, provenance receipts and raw evidence outside the checkout. The `--authorized-local-copy` flag declares that this check has already happened; it does not grant rights.
2. Define episode-clock mapping, target actor, question/answer boundaries, and source hash. Review completeness separately. Assign pseudonyms once and freeze grouped partitions before inspecting outcomes.
3. Give two observers independent access to permitted material without story outcome/context revealing intended veracity, where feasible. Record independent observable labels and spans. Preserve initial votes privately. If access, cue timing or tracking is insufficient, use unknown. Avoid labeling emotion, dishonesty or intentional concealment from motion alone.
4. Review narrative evidence separately (scene/story proposition and resolution), using different reviewers where feasible. The story may be ambiguous: unknown is allowed. No direct interpretation of facial behavior is sufficient evidence for this label.
5. Compare both sets of independent votes. Retain disagreement as unknown with individual votes. If a third reviewer assists adjudication, retain all initial votes and written decision in private evidence; a new version can contain two independently confirmed final votes and an updated evidence reference. Never manufacture consensus or overwrite the frozen reviewed file. Use a new version/hash and reproduce coverage; record agreement on the independent initial votes rather than inflated post-adjudication votes.
6. Export cue labels only after blind features are frozen. Report coverage by domain, technique, status and partition, and preserve unknown/disputed counts. Distinguish acted demonstration, controlled instructed deception, game dialogue, real interview claims; never pool scripted labels with real-world claim truth.

## Reproduction

From the repository root with Python 3.11+ (stdlib only):

```sh
python -m unittest discover -s tests -p test_scripted_scenes.py -v
python datasets/scripted-v1/make_fixture.py > /tmp/scene-fixture.jsonl
cmp datasets/scripted-v1/annotations.synthetic.jsonl /tmp/scene-fixture.jsonl
python -m veritaslab.scripted_scenes \
  --catalog datasets/ekman/v1/catalog.json \
  --annotations datasets/scripted-v1/annotations.synthetic.jsonl \
  --observable-export /tmp/scripted-cues.jsonl > /tmp/scripted-report.json
cmp datasets/scripted-v1/synthetic-report.json /tmp/scripted-report.json
cmp /tmp/scripted-cues.jsonl.manifest.json /tmp/scripted-report.json
```

Neither the export nor its automatically generated `<export>.manifest.json` sidecar may already exist. Keep the sidecar with the cue export; its full report contains the validated catalog-byte SHA256, annotation SHA256 and export-byte SHA256. The CLI writes the same report to stdout. For actual authorized material, supply **private absolute local paths outside the checkout** for both annotations and export and add `--authorized-local-copy`. No source media is opened, downloaded, or copied by the validator. A private evidence index maps each opaque reference to source, locator, reviewer information and adjudication notes; the public fixture does not include that index. The validator outputs hashes for the catalog, input and optional observable export to make a run reproducible.

## Synthetic verification

Expected fixture: three episode/actor groups, one case per partition, six cue records (two present, two absent consensus-reviewed; one disputed; one unreviewed), four exported observable labels, zero real factuality-eligible cases. Tests cover schema/version, invalid hashes/bounds, duplicate and overlapping intervals, cross-split actor/episode/event/character/scene, unknown or unsupported catalog IDs, reviewer disagreements, inconsistent votes, missing evidence, transcript/path leakage, and explicit local-copy intake declaration. No independent review, source license agreement, real footage or model inference has been completed. Real extraction/transfer remains gated on separate authorized and reviewed material.
