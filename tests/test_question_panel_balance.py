"""Synthetic checks for the question-panel balance diagnostic (#84, R1 and R2)."""
import contextlib
import copy
import io
import json
from pathlib import Path
import tempfile
import unittest

from tests.test_question_panel import DIGEST, fixture
from veritaslab.question_panel import aggregate, balance, main


def panel(speakers, *, contradicted_longer=lambda i: True, events=None):
    """Repeat the reviewed one-speaker fixture; answers differ by exactly 1.25."""
    data = None
    for i in range(speakers):
        d = copy.deepcopy(fixture())
        source = d['sources'][0]
        source.update(id=f's{i}', speaker_id=f'person-{i}', source_sha256=f'{i:064x}',
                      event_id=f'event-{i % (events or speakers)}')
        for side, (c, r) in enumerate(zip(d['contexts'], d['claims'])):
            longer = (r['label'] == 'contradicted') == contradicted_longer(i)
            c.update(id=f'c{i}-{side}', source_id=source['id'], clip_sha256=f'{1000 + 2*i + side:064x}')
            r.update(id=f'r{i}-{side}', context_id=c['id'], linked_proposition_group_id=f'g{i}-{side}',
                     word_count=10 if longer else 8,
                     target_windows_ms=[[1000, 3500 if longer else 3000]])
        if data is None:
            data = d
        else:
            for k in ('sources', 'contexts', 'claims'):
                data[k] += d[k]
    return data


class QuestionPanelBalanceTest(unittest.TestCase):
    def test_reports_length_direction_hidden_by_the_caliper(self):
        for rule, expected in ((lambda i: True, 1.0), (lambda i: False, 0.0), (lambda i: i % 2 == 0, .5)):
            with self.subTest(expected=expected):
                data = panel(50, contradicted_longer=rule)
                self.assertTrue(aggregate(data, DIGEST)['benchmark_ready'])
                self.assertEqual(balance(data, DIGEST)['contradicted_longer_share'],
                                 {'words': expected, 'duration': expected})

    def test_words_and_duration_are_separate_and_ties_count_half(self):
        data = panel(10)
        for r in data['claims']:
            r['word_count'] = 8
        self.assertEqual(balance(data, DIGEST)['contradicted_longer_share'], {'words': .5, 'duration': 1.0})

    def test_reports_event_concentration(self):
        for events, largest in ((1, 50), (10, 5), (50, 1)):
            with self.subTest(events=events):
                report = balance(panel(50, events=events), DIGEST)
                self.assertEqual(report['strict_eligible_unseen_speakers'], 50)
                self.assertEqual(report['strict_eligible_events'], events)
                self.assertEqual(report['max_speakers_in_one_event'], largest)

    def test_extra_pairs_do_not_give_a_speaker_more_weight(self):
        data = panel(10, contradicted_longer=lambda i: i == 0)
        extra_context, extra = copy.deepcopy(data['contexts'][1]), copy.deepcopy(data['claims'][1])
        extra_context.update(id='extra', clip_sha256='f' * 64, source_start_ms=10000, source_end_ms=15000)
        extra.update(id='extra', context_id='extra', linked_proposition_group_id='extra')
        data['contexts'].append(extra_context)
        data['claims'].append(extra)
        self.assertEqual(aggregate(data, DIGEST)['strict_eligible_claim_groups'], 21)
        self.assertAlmostEqual(balance(data, DIGEST)['contradicted_longer_share']['words'], .1)

    def test_small_or_ineligible_panels_do_not_disclose_direction(self):
        hidden = {'words': None, 'duration': None}
        self.assertEqual(balance(panel(9), DIGEST)['contradicted_longer_share'], hidden)
        data = panel(10)
        data['claims'][0]['visible_target_reviewed'] = False
        report = balance(data, DIGEST)
        self.assertEqual(report['strict_eligible_unseen_speakers'], 9)
        self.assertEqual(report['strict_eligible_events'], 9)
        self.assertEqual(report['contradicted_longer_share'], hidden)
        for r in data['claims']:
            r['visible_target_reviewed'] = False
        report = balance(data, DIGEST)
        self.assertEqual((report['strict_eligible_events'], report['max_speakers_in_one_event']), (0, 0))

    def test_invalid_panels_are_still_rejected(self):
        data = panel(10)
        data['claims'][1]['split'] = 'fit'
        with self.assertRaisesRegex(ValueError, 'crosses splits'):
            balance(data, DIGEST)

    def test_cli_default_is_unchanged_and_balance_is_opt_in(self):
        with tempfile.TemporaryDirectory() as folder:
            path = Path(folder) / 'panel.json'
            path.write_text(json.dumps(panel(10)))

            def run(*args):
                out = io.StringIO()
                with contextlib.redirect_stdout(out):
                    main([str(path), *args])
                return out.getvalue()
            default, extra = json.loads(run()), run('--balance')
        frozen = json.loads((Path(__file__).parents[1] / 'experiments/question-panel-v1/aggregate.json').read_text())
        self.assertEqual(set(default), set(frozen))
        self.assertEqual(json.loads(extra)['schema'], 'veritaslab.question-panel.balance.v1')
        for private in ('person-', 'event-', 'SECRET'):
            self.assertNotIn(private, extra)


if __name__ == '__main__':
    unittest.main()
