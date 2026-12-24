import copy
import json
from pathlib import Path
import subprocess
import sys
import tempfile
import unittest

from veritaslab import ekman_catalog as ec


class EkmanCatalogTests(unittest.TestCase):
    def setUp(self):
        self.catalog = ec.load_catalog()

    def test_pinned_ids_and_coverage(self):
        ids = {x['technique_id'] for x in self.catalog['techniques']}
        self.assertEqual(ids, {'EK-MICRO', 'EK-SHRUG', 'EK-GAZE', 'EK-SAD-BROW', 'EK-HEAD-SPEECH', 'EK-LOW-EXPRESSION', 'EK-SELF-TOUCH', 'EK-FEAR', 'EK-LIP-PRESS', 'EK-NOSTRIL', 'EK-SURPRISE', 'EK-ANGER-FEAR', 'EK-CAUSE-TARGET', 'EK-NAME-REPAIR'})
        expected = json.loads(ec.DEFAULT_CATALOG.with_name('coverage.json').read_text())
        self.assertEqual(ec.coverage(self.catalog), expected)
        self.assertEqual(expected['episode_status_counts'], {'reviewed': 7, 'unavailable': 1, 'unreviewed': 40})
        self.assertEqual(expected['independently_reviewed_footage_examples'], 0)
        self.assertEqual(expected['independently_validated_deception_rules'], 0)

    def test_search_combines_filters(self):
        hits = ec.search(self.catalog, 'head speech', episode='S01E01', attribution='ekman_commentary', disposition='exploratory')
        self.assertEqual([x['technique_id'] for x in hits], ['EK-HEAD-SPEECH'])
        self.assertEqual(ec.search(self.catalog, episode='S02E22'), [])
        hits = ec.search(self.catalog, episode='S01E02', attribution='project_hypothesis')
        # EK-MICRO's hypothesis is linked to S01E01, not S01E02.
        self.assertNotIn('EK-MICRO', {x['technique_id'] for x in hits})
        self.assertEqual(len(ec.search(self.catalog, disposition='excluded')), 3)

    def test_reject_invalid_catalog_mutations(self):
        mutations = [
            lambda c: c.update(schema_version=True),
            lambda c: c.update(review_date='2026-02-31'),
            lambda c: c['episodes'].pop(),
            lambda c: c['episodes'].append(c['episodes'][0]),
            lambda c: c['episodes'][0].update(status='unreviewed'),
            lambda c: c['techniques'].append(c['techniques'][0]),
            lambda c: c['techniques'][1].update(observable_cue=c['techniques'][0]['observable_cue'].upper()),
            lambda c: c['techniques'][0].update(disposition='validated'),
            lambda c: c['techniques'][0].update(alternative_explanations=['same','SAME']),
            lambda c: c['techniques'][0].update(evidence_gap=''),
            lambda c: c['techniques'][0].update(measurable_features=[]),
            lambda c: c['techniques'][0].update(truth_label=1),
            lambda c: c['techniques'][0]['sources'][0].update(episode_id='S02E01'),
            lambda c: c['techniques'][0]['sources'][0].update(url='https://invalid.example/'),
            lambda c: c['techniques'][0]['sources'][0].update(attribution='validated'),
            lambda c: c['techniques'][0]['sources'][0].update(locator=''),
            lambda c: c['techniques'][0]['sources'].append(c['techniques'][0]['sources'][0]),
            lambda c: c['techniques'][0]['sources'][0].update(attribution='project_hypothesis', locator='no attribution'),
        ]
        for mutate in mutations:
            with self.subTest(mutation=mutate):
                invalid = copy.deepcopy(self.catalog)
                mutate(invalid)
                with self.assertRaises(ValueError):
                    ec.validate_catalog(invalid)

    def test_reject_duplicate_json_keys_and_invalid_constant(self):
        for data in ('{"schema_version":1,"schema_version":1}', '{"schema_version":NaN}'):
            with self.subTest(data=data), tempfile.TemporaryDirectory() as directory:
                path = Path(directory) / 'invalid.json'
                path.write_text(data)
                with self.assertRaises(ValueError):
                    ec.load_catalog(path)
                p = subprocess.run([sys.executable, '-m', 'veritaslab.ekman_catalog', '--catalog', str(path), 'validate'], capture_output=True, text=True)
                self.assertEqual(p.returncode, 2)
                self.assertIn('catalog error:', p.stderr)
                self.assertEqual(p.stdout, '')

    def test_cli_coverage_matches_archive(self):
        p = subprocess.run([sys.executable, '-m', 'veritaslab.ekman_catalog', 'coverage'], capture_output=True, text=True, check=True)
        self.assertEqual(p.stdout, ec.DEFAULT_CATALOG.with_name('coverage.json').read_text())


if __name__ == '__main__':
    unittest.main()
