"""Source identity, conflicting copies, and provenance without real data."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
import json
from pathlib import Path
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch
import sys

from test_preprocessing import main
from test_phh_parser import HUMAN, parse_hand
from pokerbot.data.deduplication import DeduplicationReport, deduplicate_hands
from pokerbot.data.pipeline import iter_hands


class DeduplicationTests(unittest.TestCase):
    def test_identical_source_hand_retains_all_locations_without_mutating_inputs(self):
        first = parse_hand(HUMAN, 'a/one.phh')
        second = parse_hand(HUMAN, 'b/two.phh')
        original = deepcopy([first, second])
        report = DeduplicationReport()
        unique = deduplicate_hands([first, second], report=report)
        self.assertEqual((report.input_hands, report.unique_hands, len(report.duplicates)), (2, 1, 1))
        self.assertEqual([s['source_path'] for s in unique[0]['metadata']['source_copies']],
                         ['a/one.phh', 'b/two.phh'])
        self.assertTrue(unique[0]['metadata']['source_hand_key'].startswith('site:'))
        self.assertEqual([first, second], original)
        reversed_unique = deduplicate_hands([second, first])
        self.assertEqual(unique[0]['metadata']['source_hand_key'],
                         reversed_unique[0]['metadata']['source_hand_key'])

    def test_distinct_site_or_hand_id_remains_distinct(self):
        hands = [parse_hand(text, f'{i}.phh') for i, text in enumerate((
            HUMAN, HUMAN.replace('3018433986', '3018433987'),
            HUMAN.replace('Absolute Poker', 'Another Site'),
        ))]
        self.assertEqual(len(deduplicate_hands(hands)), 3)

    def test_same_identity_with_conflicting_actions_or_reveals_fails(self):
        for other in (HUMAN.replace('p1 cc', 'p1 f'), HUMAN.replace('AsKh', '????')):
            with self.subTest(other=other), self.assertRaisesRegex(ValueError, 'Conflicting copies'):
                deduplicate_hands([parse_hand(HUMAN, 'a.phh'), parse_hand(other, 'b.phh')])

    def test_missing_site_identity_uses_exact_content_not_filename(self):
        text = HUMAN.replace('hand = 3018433986\n', '')
        a, b = parse_hand(text, 'a.phh'), parse_hand(text, 'b.phh')
        unique = deduplicate_hands([a, b])
        self.assertEqual(len(unique), 1)
        self.assertTrue(unique[0]['metadata']['source_hand_key'].startswith('content:'))
        different = parse_hand(text.replace('21.50', '22.50'), 'a.phh')
        self.assertEqual(len(deduplicate_hands([a, different])), 2)

    def test_numeric_formatting_and_action_comments_do_not_make_duplicates_unique(self):
        first = parse_hand(HUMAN, 'a.phh')
        second = deepcopy(first)
        first['starting_stacks'][0] = 100
        second['starting_stacks'][0] = 100.0
        second['actions'][2] = '  p2   cc # same call '
        self.assertEqual(len(deduplicate_hands([first, second])), 1)

    def test_late_conflict_is_detected_before_first_hand_is_emitted(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'batch.phhs'
            path.write_text('[1]\n' + HUMAN + '\n[2]\n' + HUMAN.replace('AsKh', 'QcJc'))
            with self.assertRaisesRegex(ValueError, 'Conflicting copies'):
                next(iter_hands(path))
            self.assertEqual(len(list(iter_hands(path, deduplicate=False))), 2)

    def test_cli_reports_duplicate_counts_and_canonical_configuration(self):
        with TemporaryDirectory() as folder:
            source, report = Path(folder) / 'batch.phhs', Path(folder) / 'report.json'
            source.write_text('[1]\n' + HUMAN + '\n[2]\n' + HUMAN)
            output = StringIO()
            with patch.object(sys, 'argv', ['main.py', str(source), '--report', str(report)]), redirect_stdout(output):
                main()
            result = json.loads(report.read_text())
            self.assertEqual((result['input_hands'], result['unique_hands'], result['encoded_decisions']), (2, 1, 1))
            self.assertEqual(len(result['deduplication']['duplicates']), 1)
            self.assertEqual(result['encoding_config'], {'max_players': 6, 'history_length': 20, 'encoding_version': 2})
            self.assertEqual(result['feature_count'], 544)
            self.assertIn('duplicate copies removed: 1', output.getvalue())


if __name__ == '__main__':
    unittest.main()
