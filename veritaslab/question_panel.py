"""Validate private claim-level acquisition inventories; emit only aggregate counts."""
from __future__ import annotations

import argparse
from collections import Counter, defaultdict
import hashlib
import json
from pathlib import Path
import re

SCHEMA = 'veritaslab.question-panel.v1'
# Frozen #52 protocol floor, not a caller-selectable downgrade.
MINIMUM_UNSEEN_SPEAKERS_V1 = 50
# Below this, per-label length direction could disclose individual labels.
MINIMUM_BALANCE_SPEAKERS = 10
LABELS = {'supported', 'contradicted', 'undetermined'}
STRATA = {
    'question_form': {'open', 'closed', 'mixed', 'unknown'},
    'question_purpose': {'fact_challenge', 'policy_position', 'campaign_strategy', 'regulatory_clarification', 'unknown'},
    'topic': {'election_integrity', 'press_policy', 'employment', 'regulation', 'other', 'unknown'},
    'polarity': {'affirmative', 'negative', 'mixed', 'unknown'},
    'stakes': {'public_accountability', 'regulatory_accountability', 'other', 'unknown'},
    'challenge': {'routine', 'repeated_challenge', 'unknown'},
    'delivery': {'spontaneous_looking', 'notes_visible', 'mixed', 'unknown'},
}
DEDUPE = ('speaker', 'event', 'source', 'claim')


def require(ok: bool, message: str) -> None:
    if not ok:
        raise ValueError(message)


def token(x: object) -> bool:
    return isinstance(x, str) and bool(x.strip())


def digest(x: object) -> bool:
    return isinstance(x, str) and re.fullmatch('[0-9a-f]{64}', x) is not None


def ms(x: object) -> bool:
    return type(x) is int and x >= 0  # bool and floats are not milliseconds


def interval(v: object, limit: int) -> bool:
    return (isinstance(v, list) and len(v) == 2 and all(ms(x) for x in v)
            and 0 <= v[0] < v[1] <= limit)


def indexed(rows: object, label: str) -> dict:
    require(isinstance(rows, list), f'{label} must be a list')
    out = {}
    for r in rows:
        require(isinstance(r, dict) and token(r.get('id')), f'invalid {label} row')
        require(r['id'] not in out, f'duplicate {label} id')
        out[r['id']] = r
    return out


def reviewer_ids(records: object, expected: str) -> set[str]:
    require(isinstance(records, list), 'reviews must be a list')
    seen = set()
    approved = set()
    for r in records:
        require(isinstance(r, dict) and token(r.get('reviewer_id')), 'invalid reviewer')
        require(r['reviewer_id'] not in seen, 'duplicate reviewer identity')
        require(r.get('decision') in {expected, 'disagree', 'uncertain'}, 'invalid review decision')
        seen.add(r['reviewer_id'])
        if r['decision'] == expected:
            approved.add(r['reviewer_id'])
    return approved if len(seen) == len(approved) else set()


def validate(data: dict) -> tuple[dict, dict, dict]:
    require(isinstance(data, dict) and data.get('schema') == SCHEMA, 'wrong schema')
    require(data.get('endpoint') == 'factual_support', 'incompatible endpoint')
    require(data.get('model_predictions_seen') is False, 'matching must precede model outcomes')
    require(type(data.get('minimum_unseen_speakers')) is int and data['minimum_unseen_speakers'] >= MINIMUM_UNSEEN_SPEAKERS_V1, 'invalid minimum')
    sources = indexed(data.get('sources'), 'source')
    contexts = indexed(data.get('contexts'), 'context')
    claims = indexed(data.get('claims'), 'claim')
    require(len({s.get('source_sha256') for s in sources.values()}) == len(sources), 'duplicate source bytes')
    for s in sources.values():
        require(token(s.get('event_id')) and token(s.get('speaker_id')), 'missing identity/event key')
        require(digest(s.get('source_sha256')) and type(s.get('authorized')) is bool, 'invalid source provenance')
        require(s.get('source_hash_scope') in {'full_recording', 'acquired_segments'}, 'missing source hash scope')
        require(ms(s.get('source_clock_start_ms')) and ms(s.get('source_clock_end_ms'))
                and s['source_clock_start_ms'] < s['source_clock_end_ms'], 'invalid source clock')
    # V1 requires one dedicated clip per complete question context.
    # Its local clock starts at the context's source_start_ms.
    media_hashes = set()
    source_intervals = defaultdict(list)
    for c in contexts.values():
        require(c.get('source_id') in sources, 'unknown context source')
        source = sources[c['source_id']]
        start, end = c.get('source_start_ms'), c.get('source_end_ms')
        require(ms(start) and ms(end) and source['source_clock_start_ms'] <= start < end <= source['source_clock_end_ms'], 'context outside source')
        source_intervals[c['source_id']].append((start, end))
        require(ms(c.get('clip_duration_ms')) and abs(c['clip_duration_ms'] - (end-start)) <= 100, 'clip duration mismatch')
        require(digest(c.get('clip_sha256')) and c['clip_sha256'] not in media_hashes, 'invalid/duplicate media digest')
        media_hashes.add(c['clip_sha256'])
        require(token(c.get('question_family')) and token(c.get('interviewer_id')), 'missing question key')
        require(type(c.get('complete_exchange_reviewed')) is bool and type(c.get('mixed_context')) is bool, 'missing context gates')
        for k in ('question_windows_ms', 'answer_windows_ms'):
            ws = c.get(k)
            require(isinstance(ws, list) and bool(ws) and all(interval(w, c['clip_duration_ms']) for w in ws), f'invalid {k}')
    # Distinct output hashes do not imply distinct source content. Within
    # each unique source digest/clock, complete context intervals must be
    # disjoint. Touching half-open intervals are permitted.
    for intervals in source_intervals.values():
        ordered = sorted(intervals)
        require(all(a[1] <= b[0] for a, b in zip(ordered, ordered[1:])),
                'overlapping contexts on one source clock')
    groups = set()
    for row in claims.values():
        require(row.get('context_id') in contexts, 'unknown claim context')
        require(row.get('label') in LABELS and token(row.get('linked_proposition_group_id')), 'invalid claim label/group')
        require(row['linked_proposition_group_id'] not in groups, 'repeated proposition group')
        groups.add(row['linked_proposition_group_id'])
        c = contexts[row['context_id']]
        windows = row.get('target_windows_ms')
        require(isinstance(windows, list) and bool(windows) and all(interval(w, c['clip_duration_ms']) for w in windows), 'invalid claim target interval')
        require(all(a[1] <= b[0] for a, b in zip(windows, windows[1:])), 'overlapping or unordered claim target windows')
        require(all(any(a <= x and y <= b for a,b in c['answer_windows_ms']) for x,y in windows), 'claim target not enclosed by answer window')
        strata = row.get('strata')
        require(isinstance(strata, dict) and set(strata) == set(STRATA) and all(strata[k] in STRATA[k] for k in STRATA), 'invalid stratum')
        require(row.get('word_count') is None or (type(row['word_count']) is int and row['word_count'] > 0), 'invalid word count')
        for k in ('word_count_reviewed', 'precise_target_clock_reviewed', 'visible_target_reviewed', 'unseen_split_frozen'):
            require(type(row.get(k)) is bool, f'missing claim gate {k}')
        require(row.get('split') in {'quarantine', 'fit', 'calibration', 'unseen_test'}, 'invalid split')
        require(type(row.get('exact_claim_only_input_reviewed')) is bool, 'missing leakage gate')
        dedup = row.get('dedup')
        require(isinstance(dedup, dict) and set(dedup) == set(DEDUPE) and all(v in {'cleared', 'partial', 'collision', 'unknown'} for v in dedup.values()), 'invalid dedup status')
        reviewer_ids(row.get('evidence_reviews'), row['label'])
        reviewer_ids(row.get('alignment_reviews'), 'approved')
        require(row.get('label_scope') == 'atomic_linked_proposition', 'whole-answer labels prohibited')
    for context in contexts.values():
        labels = {r['label'] for r in claims.values() if r['context_id'] == context['id']}
        require(not {'supported', 'contradicted'} <= labels or context['mixed_context'], 'mixed context must remain linked')
    return sources, contexts, claims


def blockers(s: dict, c: dict, r: dict) -> set[str]:
    reasons = set()
    checks = {
        'rights_not_verified': s['authorized'],
        'statement_evidence_not_agreed': len(reviewer_ids(r['evidence_reviews'], r['label'])) >= 2,
        'statement_label_undetermined': r['label'] != 'undetermined',
        'complete_exchange_not_independently_reviewed': c['complete_exchange_reviewed'],
        'audiovisual_alignment_not_independently_reviewed': len(reviewer_ids(r['alignment_reviews'], 'approved')) >= 2,
        'exact_target_clock_not_reviewed': r['precise_target_clock_reviewed'],
        'face_visibility_not_verified': r['visible_target_reviewed'],
        'claim_only_input_not_reviewed': r['exact_claim_only_input_reviewed'],
        'dedup_not_complete': all(r['dedup'][k] == 'cleared' for k in DEDUPE),
        'unseen_split_not_frozen': r['split'] == 'unseen_test' and r['unseen_split_frozen'],
        'matching_covariates_not_reviewed': r['word_count_reviewed'] and r['word_count'] is not None and all(v != 'unknown' for v in r['strata'].values()),
    }
    for k, passed in checks.items():
        if not passed:
            reasons.add(k)
    return reasons


def duration(r):
    return sum(b-a for a,b in r['target_windows_ms'])


def key(s, c, r):
    return (s['speaker_id'], s['event_id'], c['source_id'], c['interviewer_id'], c['question_family'], *(r['strata'][k] for k in STRATA))


def caliper(a, b):
    return (a['word_count'] is not None and b['word_count'] is not None
            and max(a['word_count'], b['word_count']) <= 1.25 * min(a['word_count'], b['word_count'])
            and max(duration(a), duration(b)) <= 1.25 * min(duration(a), duration(b)))


def contrast_pairs(rows):
    """Yield opposite-label, distinct-context matches within one fixed stratum."""
    for i, a in enumerate(rows):
        for b in rows[i+1:]:
            if ({a['label'],b['label']} == {'supported','contradicted'}
                and a['context_id'] != b['context_id'] and caliper(a,b)):
                yield (a, b) if a['label'] == 'supported' else (b, a)


def contrast_members(rows):
    """Only distinct-context, opposite-label matches within an already fixed stratum.

    Return membership, not inflated Cartesian pair counts. Mixed-answer components
    in the same context are never independent sample pairs.
    """
    return {r['id'] for pair in contrast_pairs(rows) for r in pair}


def aggregate(data: dict, input_sha256: str) -> dict:
    sources, contexts, claims = validate(data)
    require(digest(input_sha256), 'missing manifest digest')
    by_speaker = defaultdict(set)
    by_context = defaultdict(set)
    by_source = defaultdict(set)
    by_key = defaultdict(list)
    reasons = {}
    for r in claims.values():
        c = contexts[r['context_id']]
        s = sources[c['source_id']]
        by_speaker[s['speaker_id']].add(r['label'])
        by_context[c['id']].add(r['label'])
        by_source[c['source_id']].add(r['label'])
        by_key[key(s,c,r)].append(r)
        reasons[r['id']] = blockers(s,c,r)
    opposite = lambda labels: {'supported','contradicted'} <= labels
    match_members = set()
    eligible = set()
    for rows in by_key.values():
        # Unreviewed matching covariates may suggest a candidate, but cannot admit it.
        match_members.update(contrast_members([r for r in rows if all(v != 'unknown' for v in r['strata'].values())]))
        eligible.update(contrast_members([r for r in rows if not reasons[r['id']]]))
    for rid in claims:
        if rid not in eligible:
            reasons[rid].add('no_strict_distinct_context_match')
    # Separate split-contamination gate: every speaker/event/source sha must stay in one split.
    # Quarantine participates deliberately: a quarantined member keeps its
    # entire linked identity/event/source group out of an otherwise clean split.
    assignments = defaultdict(set)
    for r in claims.values():
        c=contexts[r['context_id']]; s=sources[c['source_id']]
        for group in (('speaker', s['speaker_id']), ('event', s['event_id']), ('source',s['source_sha256'])):
            assignments[group].add(r['split'])
    require(not any(len(splits)>1 for splits in assignments.values()), 'speaker/event/source crosses splits')
    eligible_speakers = {sources[contexts[claims[rid]['context_id']]['source_id']]['speaker_id'] for rid in eligible}
    return {
        'schema': 'veritaslab.question-panel.aggregate.v1',
        'endpoint': data['endpoint'], 'input_manifest_sha256': input_sha256,
        'sources': len(sources), 'full_recordings': sum(s['source_hash_scope']=='full_recording' for s in sources.values()),
        'partial_recordings': sum(s['source_hash_scope']=='acquired_segments' for s in sources.values()),
        'candidate_speakers': len(by_speaker), 'contexts': len(contexts), 'atomic_claim_groups': len(claims),
        'evidence_reviewed_claim_groups': sum('statement_evidence_not_agreed' not in rs for rs in reasons.values()),
        'candidate_label_counts': {x:sum(r['label']==x for r in claims.values()) for x in sorted(LABELS)},
        'speaker_contrasts': {'both_labels':sum(opposite(x) for x in by_speaker.values()), 'single_or_unresolved':sum(not opposite(x) for x in by_speaker.values())},
        'same_source_opposite_label_groups': sum(opposite(x) for x in by_source.values()),
        'linked_mixed_contexts': sum(opposite(x) for x in by_context.values()),
        'distinct_context_matched_candidate_claim_groups': len(match_members),
        'claim_strata_marginal_counts': {dim:{v:sum(r['strata'][dim]==v for r in claims.values()) for v in sorted(values)} for dim,values in STRATA.items()},
        'attrition_reasons_claim_groups_nonexclusive': dict(sorted(Counter(reason for items in reasons.values() for reason in items).items())),
        'strict_eligible_claim_groups': len(eligible), 'strict_eligible_unseen_speakers': len(eligible_speakers),
        'minimum_unseen_speakers': data['minimum_unseen_speakers'], 'remaining_unseen_speakers': max(0,data['minimum_unseen_speakers']-len(eligible_speakers)),
        'benchmark_ready': len(eligible_speakers)>=data['minimum_unseen_speakers'],
        'scored': False,
    }


def longer_side(supported, contradicted):
    """Which label is longer in one matched pair: 1 contradicted, 0 supported, .5 equal."""
    return {m: .5 if a == b else float(b > a) for m, a, b in (
        ('words', supported['word_count'], contradicted['word_count']),
        ('duration', duration(supported), duration(contradicted)))}


def balance(data: dict, input_sha256: str) -> dict:
    """Length direction and event concentration of strictly eligible pairs.

    A separate diagnostic: it never changes admission or the frozen aggregate.
    Every speaker has equal weight however many pairs they contribute. Length
    results stay null below MINIMUM_BALANCE_SPEAKERS, so that a small panel
    cannot reveal an individual's labels.
    """
    summary = aggregate(data, input_sha256)  # validation and split gates
    sources, contexts, claims = validate(data)
    strata = defaultdict(list)
    for r in claims.values():
        c = contexts[r['context_id']]
        s = sources[c['source_id']]
        if not blockers(s, c, r):
            strata[key(s, c, r)].append(r)
    by_speaker = defaultdict(list)
    speakers_by_event = defaultdict(set)
    interviewers = set()
    for (speaker, event, _, interviewer, *_), rows in strata.items():
        for pair in contrast_pairs(rows):
            by_speaker[speaker].append(longer_side(*pair))
            speakers_by_event[event].add(speaker)
            interviewers.add(interviewer)
    enough = len(by_speaker) >= MINIMUM_BALANCE_SPEAKERS
    share = lambda m: sum(sum(p[m] for p in pairs)/len(pairs) for pairs in by_speaker.values())/len(by_speaker)
    return {
        'schema': 'veritaslab.question-panel.balance.v1',
        'input_manifest_sha256': input_sha256,
        'strict_eligible_unseen_speakers': summary['strict_eligible_unseen_speakers'],
        # Inventory counts, not independent clusters: one speaker can link several events.
        'strict_eligible_events': len(speakers_by_event),
        'strict_eligible_interviewers': len(interviewers),
        'max_speakers_in_one_event': max(map(len, speakers_by_event.values()), default=0),
        'minimum_speakers_for_length_report': MINIMUM_BALANCE_SPEAKERS,
        # Paired accuracy of the content-free rule "the longer answer is contradicted".
        # 0.5 is balanced; values near 0 or 1 mean length alone can separate the labels.
        'contradicted_longer_share': {m: share(m) if enough else None for m in ('words', 'duration')},
        'admission_changed': False,
        'scored': False,
    }


def main(argv=None):
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('private_manifest', type=Path)
    p.add_argument('--balance', action='store_true',
                   help='print length direction and event concentration instead of the frozen aggregate')
    args=p.parse_args(argv)
    raw=args.private_manifest.read_bytes()
    # No per-person rows or paths are rendered even on malformed inputs.
    try:
        summary=(balance if args.balance else aggregate)(json.loads(raw),hashlib.sha256(raw).hexdigest())
    except (ValueError,TypeError,KeyError) as exc:
        raise SystemExit('invalid private panel manifest') from None
    print(json.dumps(summary,indent=2,sort_keys=True))


if __name__ == '__main__':
    main()
