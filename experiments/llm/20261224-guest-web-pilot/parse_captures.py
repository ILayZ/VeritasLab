"""Offline parsing: retain raw UI capture, never call a model or read the key."""
import hashlib
import json
from pathlib import Path
import re
from veritaslab.runner import strict_json, validate_prediction

ROOT = Path(__file__).parent
FIELDS = ('id', 'directness', 'p_true', 'reason', 'recognized')


def parse_json(raw):
    value = strict_json(raw)
    # Reject overflowed exponents as well as NaN/Infinity literals, even
    # inside fields discarded by projection. Reject unpaired surrogates.
    json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
    return value


def parse(raw, expected, diagnostic=False):
    row = {'id': expected, 'status': 'invalid_response', 'p_true': None}
    try:
        if diagnostic:
            match = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n```\s*', raw, flags=re.I | re.S)
            if match:
                value = parse_json(match[1])
                raw = json.dumps({k: value[k] for k in FIELDS}, allow_nan=False)
        value = validate_prediction(raw, expected)
        json.dumps(value, ensure_ascii=False, allow_nan=False).encode('utf-8')
        row.update(value, status='valid')
    except (ValueError, KeyError, TypeError):
        pass
    return row


def read_rows(path):
    rows = [parse_json(line) for line in path.read_bytes().splitlines()]
    if any(not isinstance(row, dict) or type(row.get('id')) is not str for row in rows):
        raise ValueError(f'Invalid row structure: {path.name}')
    ids = [row['id'] for row in rows]
    if len(set(ids)) != len(ids):
        raise ValueError(f'Duplicate IDs: {path.name}')
    return rows


def verify_ids(rows, ids):
    if [r['id'] for r in rows] != ids:
        raise ValueError('Capture IDs differ from frozen request IDs')


def replay_output(out, rows):
    data = ''.join(json.dumps(row, ensure_ascii=False, sort_keys=True, allow_nan=False) + '\n'
                   for row in rows).encode('utf-8')
    if out.exists():
        if out.read_bytes() != data:
            raise ValueError(f'Existing {out.name} differs from replay')
    else:
        with out.open('xb') as f:
            f.write(data)


def replay_local(root, ids):
    for name in ('qwen', 'gemma'):
        run = root / name
        verify_ids(read_rows(run / 'requests.jsonl'), ids)
        file = run / 'predictions.jsonl'
        rows = read_rows(file)
        verify_ids(rows, ids)
        # Historical post-hoc transform on the archived HTTP content only.
        # Fail closed if a response envelope is missing or malformed.
        derived = []
        for row in rows:
            envelope = parse_json(row['raw_response'])
            if row['http_status'] != 200 or row['finish_reason'] != 'stop':
                raise ValueError('Unexpected HTTP or completion status in frozen archive')
            raw = envelope['choices'][0]['message']['content']
            derived.append(parse(raw, row['id'], diagnostic=True))
        replay_output(run / 'diagnostic-posthoc.jsonl', derived)
        print(name, len(rows), hashlib.sha256(file.read_bytes()).hexdigest())


def main():
    ids = [r['id'] for r in read_rows(ROOT / 'requests.jsonl')]
    for name in ('gpt', 'gemini'):
        file = ROOT / f'{name}-captured.jsonl'
        rows = read_rows(file)
        verify_ids(rows, ids)
        for kind in ('strict', 'diagnostic'):
            out = ROOT / f'{name}-{kind}.jsonl'
            replay_output(out, [parse(r['raw_response'], r['id'], kind == 'diagnostic')
                                for r in rows])
        print(name, len(rows), hashlib.sha256(file.read_bytes()).hexdigest())
    replay_local(ROOT.parent / '20261224-local-pilot', ids)


if __name__ == '__main__':
    main()
