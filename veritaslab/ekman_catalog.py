"""Offline schema validation and search for the show-derived hypothesis catalog.

The catalog is not a set of truth labels or a trained decision rule. Attribution
identifies provenance, not validation of the proposed interpretation.
"""
from __future__ import annotations

import argparse
from collections import Counter
import json
from pathlib import Path
import re
import sys


DEFAULT_CATALOG = Path(__file__).resolve().parents[1] / 'datasets/ekman/v1/catalog.json'
EPISODES = tuple(f'S{s:02}E{e:02}' for s, n in ((1, 13), (2, 22), (3, 13)) for e in range(1, n + 1))
ATTRIBUTION = {'ekman_commentary', 'scripted_dramatization', 'project_hypothesis'}
DISPOSITIONS = {'exploratory', 'excluded'}
STATUSES = {'reviewed', 'unavailable', 'unreviewed'}


def _mapping(obj, fields, context):
    if not isinstance(obj, dict) or set(obj) != set(fields):
        raise ValueError(f'{context}: expected exactly {sorted(fields)}')
    return obj


def _text(value, context):
    if not isinstance(value, str) or not value.strip() or value != value.strip():
        raise ValueError(f'{context}: expected non-empty trimmed text')
    return value


def _list(value, context):
    if not isinstance(value, list) or not value:
        raise ValueError(f'{context}: expected non-empty list')
    return value


def _texts(value, context):
    items = [_text(item, context) for item in _list(value, context)]
    if len(set(map(str.casefold, items))) != len(items):
        raise ValueError(f'{context}: duplicate entries')
    return items


def _unique_mapping(pairs):
    obj = {}
    for key, value in pairs:
        if key in obj:
            raise ValueError(f'duplicate JSON key: {key}')
        obj[key] = value
    return obj


def _bad_constant(value):
    raise ValueError(f'non-JSON constant: {value}')


def load_catalog(path=DEFAULT_CATALOG):
    with Path(path).open(encoding='utf-8') as stream:
        catalog = json.load(stream, object_pairs_hook=_unique_mapping, parse_constant=_bad_constant)
    validate_catalog(catalog)
    return catalog


def validate_catalog(catalog):
    _mapping(catalog, ('schema_version', 'catalog_version', 'review_date', 'source_scope', 'episodes', 'techniques'), 'catalog')
    if type(catalog['schema_version']) is not int or catalog['schema_version'] != 1:
        raise ValueError('unsupported schema_version')
    if not re.fullmatch(r'1\.\d+\.\d+', _text(catalog['catalog_version'], 'catalog_version')):
        raise ValueError('unsupported catalog version')
    from datetime import date
    if not re.fullmatch(r'\d{4}-\d{2}-\d{2}', _text(catalog['review_date'], 'review_date')):
        raise ValueError('invalid review_date')
    date.fromisoformat(catalog['review_date'])
    scope = _mapping(catalog['source_scope'], ('project_url', 'project_status', 'commentary_index', 'season_guides', 'notes'), 'source_scope')
    if scope['project_url'] != 'https://www.paulekman.com/projects/lie-to-me/' or scope['commentary_index'] != 'https://lietome.com/the-science-of-lie-to-me/':
        raise ValueError('invalid primary source scope')
    if scope['season_guides'] != [f'https://lietome.com/season-{i}/' for i in range(1, 4)]:
        raise ValueError('invalid season guide scope')
    _text(scope['project_status'], 'project status')
    _text(scope['notes'], 'scope notes')
    episodes = {}
    for row in _list(catalog['episodes'], 'episodes'):
        _mapping(row, ('episode_id', 'status', 'note'), 'episode')
        episode = _text(row['episode_id'], 'episode ID')
        if episode not in EPISODES or episode in episodes:
            raise ValueError(f'invalid or duplicate episode: {episode}')
        if _text(row['status'], 'episode status') not in STATUSES:
            raise ValueError(f'invalid status: {episode}')
        _text(row['note'], 'episode coverage note')
        episodes[episode] = row['status']
    if tuple(episodes) != EPISODES:
        raise ValueError('episode inventory must cover complete ordered numbered scope')

    ids = set()
    observables = set()
    referenced = set()
    for row in _list(catalog['techniques'], 'techniques'):
        _mapping(row, ('technique_id','observable_cue','proposed_interpretation','alternative_explanations','measurable_features','disposition','sources','evidence_gap'), 'technique')
        tid = _text(row['technique_id'], 'technique_id')
        if not re.fullmatch(r'EK-[A-Z][A-Z0-9]*(?:-[A-Z0-9]+)*', tid) or tid in ids:
            raise ValueError(f'invalid or duplicate technique ID: {tid}')
        ids.add(tid)
        cue = ' '.join(_text(row['observable_cue'], tid).casefold().split())
        if cue in observables:
            raise ValueError(f'duplicate observable cue: {tid}')
        observables.add(cue)
        _text(row['proposed_interpretation'], tid)
        _text(row['evidence_gap'], tid)
        if _text(row['disposition'], tid) not in DISPOSITIONS:
            raise ValueError(f'invalid disposition: {tid}')
        _texts(row['alternative_explanations'], tid)
        _texts(row['measurable_features'], tid)
        if len(row['alternative_explanations']) < 2:
            raise ValueError(f'need at least two alternatives: {tid}')
        seen_refs = set()
        for source in _list(row['sources'], tid):
            _mapping(source, ('episode_id','url','locator','attribution','summary'), f'{tid} source')
            ep = _text(source['episode_id'], tid)
            if episodes.get(ep) != 'reviewed':
                raise ValueError(f'{tid}: source episode not reviewed: {ep}')
            expected_url = f'https://lietome.com/season-{int(ep[1:3])}/episode-{ep[4:]}/'
            if source['url'] != expected_url:
                raise ValueError(f'{tid}: incorrect source URL for {ep}')
            kind = _text(source['attribution'], tid)
            if kind not in ATTRIBUTION:
                raise ValueError(f'{tid}: invalid attribution')
            locator = _text(source['locator'], tid)
            _text(source['summary'], tid)
            ref = (ep, locator.casefold(), kind)
            if ref in seen_refs:
                raise ValueError(f'{tid}: duplicate source locator/attribution')
            seen_refs.add(ref)
            if kind == 'ekman_commentary':
                referenced.add(ep)
        if not any(s['attribution'] == 'ekman_commentary' for s in row['sources']):
            raise ValueError(f'{tid}: no attributed commentary')
    if referenced != {ep for ep, state in episodes.items() if state == 'reviewed'}:
        raise ValueError('reviewed episode coverage does not match attributed sources')
    if [r['technique_id'] for r in catalog['techniques']] != sorted(ids):
        raise ValueError('techniques must be sorted by stable ID')
    return catalog


def coverage(catalog):
    validate_catalog(catalog)
    episodes = catalog['episodes']
    techniques = catalog['techniques']
    return {
        'catalog_version': catalog['catalog_version'],
        'review_date': catalog['review_date'],
        'episode_scope_count': len(episodes),
        'episode_status_counts': dict(sorted(Counter(r['status'] for r in episodes).items())),
        'by_season': {f'S{s:02}': dict(sorted(Counter(r['status'] for r in episodes if r['episode_id'].startswith(f'S{s:02}')).items())) for s in (1, 2, 3)},
        'technique_count': len(techniques),
        'disposition_counts': dict(sorted(Counter(r['disposition'] for r in techniques).items())),
        'source_attribution_counts': dict(sorted(Counter(s['attribution'] for r in techniques for s in r['sources']).items())),
        'reviewed_episode_ids': [r['episode_id'] for r in episodes if r['status'] == 'reviewed'],
        'unavailable_episode_ids': [r['episode_id'] for r in episodes if r['status'] == 'unavailable'],
        'unreviewed_episode_ids': [r['episode_id'] for r in episodes if r['status'] == 'unreviewed'],
        'independently_reviewed_footage_examples': 0,
        'independently_validated_deception_rules': 0,
    }


def search(catalog, query='', episode=None, attribution=None, disposition=None):
    validate_catalog(catalog)
    if episode is not None and episode not in EPISODES:
        raise ValueError('unknown episode filter')
    if attribution is not None and attribution not in ATTRIBUTION:
        raise ValueError('unknown attribution filter')
    if disposition is not None and disposition not in DISPOSITIONS:
        raise ValueError('unknown disposition filter')
    hits = []
    for row in catalog['techniques']:
        if disposition is not None and row['disposition'] != disposition:
            continue
        if not any((episode is None or s['episode_id'] == episode) and (attribution is None or s['attribution'] == attribution) for s in row['sources']):
            continue
        if not all(token in json.dumps(row, ensure_ascii=False).casefold() for token in query.casefold().split()):
            continue
        hits.append(row)
    return hits


def main(argv=None):
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--catalog', type=Path, default=DEFAULT_CATALOG)
    sub = parser.add_subparsers(dest='command', required=True)
    sub.add_parser('validate')
    sub.add_parser('coverage')
    p = sub.add_parser('search')
    p.add_argument('query', nargs='?', default='')
    p.add_argument('--episode', choices=EPISODES)
    p.add_argument('--attribution', choices=sorted(ATTRIBUTION))
    p.add_argument('--disposition', choices=sorted(DISPOSITIONS))
    args = parser.parse_args(argv)
    try:
        catalog = load_catalog(args.catalog)
        if args.command == 'validate':
            result = {'valid': True, 'catalog_version': catalog['catalog_version'], 'technique_count': len(catalog['techniques'])}
        elif args.command == 'coverage':
            result = coverage(catalog)
        else:
            result = search(catalog, args.query, args.episode, args.attribution, args.disposition)
    except (OSError, ValueError) as exc:
        print(f'catalog error: {exc}', file=sys.stderr)
        return 2
    print(json.dumps(result, indent=2, ensure_ascii=False))
    return 0


if __name__ == '__main__':
    raise SystemExit(main())
