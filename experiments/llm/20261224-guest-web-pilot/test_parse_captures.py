"""Offline regression tests for the historical response archive."""
from datetime import datetime, timedelta
import hashlib
import json
from pathlib import Path
import tempfile
import unittest

from parse_captures import parse, read_rows, replay_output

BASE = Path(__file__).parent.parent / '20261224-local-pilot'
VALID = '{"id":"K09","directness":"DIRECT","p_true":0.5,"reason":"unknown","recognized":false}'


class CaptureTests(unittest.TestCase):
    def test_strict_contract_and_fenced_diagnostic(self):
        fenced = '```json\n' + VALID[:-1] + ',"extra":"ignored"}\n```'
        self.assertEqual(parse(VALID, 'K09')['status'], 'valid')
        self.assertEqual(parse(fenced, 'K09')['status'], 'invalid_response')
        self.assertEqual(parse(fenced, 'K09', True), parse(VALID, 'K09'))

    def test_duplicate_keys_and_nonfinite_never_projected_away(self):
        for suffix in [',"p_true":0.9}', ',"extra":{"x":1,"x":2}}',
                       ',"extra":NaN}', ',"extra":Infinity}', ',"extra":-Infinity}', ',"extra":1e309}']:
            bad = VALID[:-1] + suffix
            self.assertEqual(parse(bad, 'K09')['status'], 'invalid_response')
            self.assertEqual(parse('```json\n'+bad+'\n```', 'K09', True)['status'],
                             'invalid_response')

    def test_invalid_frozen_capture_or_request_rows_rejected(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'capture.jsonl'
            for data in ['{"id":"a","id":"b"}\n', '{"id":"a","value":NaN}\n',
                         '{"id":"a"}\n{"id":"a"}\n', 'null\n', '{}\n']:
                path.write_text(data)
                with self.assertRaises(ValueError):
                    read_rows(path)

    def test_replay_never_overwrites_unequal_output(self):
        with tempfile.TemporaryDirectory() as temp:
            path = Path(temp) / 'output.jsonl'
            path.write_bytes(b'wrong\n')
            with self.assertRaises(ValueError):
                replay_output(path, [parse(VALID, 'K09')])
            self.assertEqual(path.read_bytes(), b'wrong\n')

    def test_local_archive_utc_timestamps_and_hash_chain(self):
        for name in ('qwen', 'gemma'):
            root = BASE / name
            manifest_bytes = (root / 'manifest.json').read_bytes()
            summary = json.loads((root / 'summary.json').read_bytes())
            manifest = json.loads(manifest_bytes)
            start = datetime.fromisoformat(manifest['started_utc'])
            end = datetime.fromisoformat(summary['completed_utc'])
            for timestamp in (start, end):
                self.assertEqual(timestamp.utcoffset(), timedelta(0))
                self.assertGreater(timestamp.microsecond, 0)
            self.assertGreater(end, start)
            digest = hashlib.sha256(manifest_bytes).hexdigest()
            self.assertEqual(summary['manifest_sha256'], digest)
            self.assertEqual(summary['predictions_sha256'],
                             hashlib.sha256((root / 'predictions.jsonl').read_bytes()).hexdigest())
            self.assertEqual(manifest['requests_sha256'],
                             hashlib.sha256((root / 'requests.jsonl').read_bytes()).hexdigest())


if __name__ == '__main__':
    unittest.main()
