"""Offline parsing: retain raw UI capture, never call a model or read the key."""
import hashlib
import json
from pathlib import Path
import re
from veritaslab.runner import validate_prediction

ROOT = Path(__file__).parent
FIELDS = ('id', 'directness', 'p_true', 'reason', 'recognized')


def parse(raw, expected, diagnostic=False):
    row = {'id': expected, 'status': 'invalid_response', 'p_true': None}
    try:
        if diagnostic:
            match = re.fullmatch(r'\s*```(?:json)?\s*\n(.*?)\n```\s*', raw, flags=re.I | re.S)
            if match:
                value = json.loads(match[1])
                raw = json.dumps({k: value[k] for k in FIELDS})
        value = validate_prediction(raw, expected)
        row.update(value, status='valid')
    except (ValueError, KeyError, TypeError):
        pass
    return row


def main():
    ids = [json.loads(line)['id'] for line in (ROOT / 'requests.jsonl').read_text().splitlines()]
    for name in ('gpt', 'gemini'):
        file = ROOT / f'{name}-captured.jsonl'
        raw = file.read_bytes()
        rows = [json.loads(line) for line in raw.splitlines()]
        if [r['id'] for r in rows] != ids:
            raise ValueError('Capture IDs differ from frozen request IDs')
        for kind in ('strict', 'diagnostic'):
            out = ROOT / f'{name}-{kind}.jsonl'
            data = ''.join(json.dumps(parse(r['raw_response'], r['id'], kind == 'diagnostic'), ensure_ascii=False, sort_keys=True) + '\n' for r in rows).encode()
            if out.exists():
                if out.read_bytes() != data:
                    raise ValueError(f'Existing {out.name} differs from replay')
            else:
                out.write_bytes(data)
        print(name, len(rows), hashlib.sha256(raw).hexdigest())


if __name__ == '__main__':
    main()
