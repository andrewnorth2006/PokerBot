"""In-memory pipeline checks using only synthetic hands and temporary files."""

from contextlib import redirect_stdout
from copy import deepcopy
from io import StringIO
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest
from unittest.mock import patch

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / 'src'))

from main import main
from pokerbot.game.replay import generate_states
from pokerbot.data.pipeline import encode_states, iter_hands
from test_phh_parser import HUMAN
from test_state_pipeline import hand


def six_player_hand(reveals):
    return hand([
        *[f'd dh p{i} ????' for i in range(1, 7)],
        'p3 cbr 300', 'p4 f', 'p5 f', 'p6 f', 'p1 f', 'p2 cc',
        'd db 2c3d4h', 'p2 cc', 'p3 cc', *reveals,
    ], stacks=(1000,) * 6)


class PreprocessingTests(unittest.TestCase):
    def test_one_revealed_player_at_six_player_table(self):
        source = six_player_hand(['p3 sm AsKh'])
        original = deepcopy(source)
        states = generate_states(source)
        self.assertEqual(len(states), 2)
        self.assertEqual({state.player for state in states}, {2})
        self.assertEqual(states[0].hole_cards, ['As', 'Kh'])
        self.assertEqual(states[0].board, [])
        self.assertEqual(len(states[1].action_history), 7)
        examples = encode_states(states)
        self.assertEqual(len(examples), 2)
        self.assertEqual([ex.target.action for ex in examples], [2, 1])
        self.assertEqual(examples[0].target.amount, 3)
        for example in examples:
            self.assertEqual(len(example.state.features), 544)
            self.assertTrue(example.state.legal_action_mask[example.target.action])
        self.assertEqual(source, original)

    def test_unknown_or_partial_holdings_produce_no_examples(self):
        for reveals in ([], ['p3 sm ????'], ['p3 sm As??']):
            with self.subTest(reveals=reveals):
                self.assertEqual(encode_states(generate_states(six_player_hand(reveals))), [])

    def test_second_revealed_player_does_not_change_first_players_inputs(self):
        source = six_player_hand(['p3 sm AsKh'])
        other = six_player_hand(['p3 sm AsKh', 'p2 sm QcJc'])
        before = encode_states(generate_states(source))
        states = generate_states(other)
        self.assertEqual({state.player for state in states}, {1, 2})
        after = encode_states(state for state in states if state.player == 2)
        # Decision indices change as other players become eligible, but inputs
        # and labels for player 3 must be identical.
        self.assertEqual([ex.state.features for ex in before], [ex.state.features for ex in after])
        self.assertEqual([ex.target for ex in before], [ex.target for ex in after])

    def test_encoder_configuration_is_explicit(self):
        states = generate_states(six_player_hand(['p3 sm AsKh']))
        self.assertEqual(len(encode_states(states, max_players=10)[0].state.features), 644)
        self.assertEqual(len(encode_states(states, history_length=0)[0].state.features), 244)
        with self.assertRaises(ValueError):
            encode_states(states, max_players=2)
        for options in ({'max_players': 1}, {'history_length': -1}, {'max_players': True}):
            with self.subTest(options=options), self.assertRaises(ValueError):
                encode_states([], **options)

    def test_directory_reads_raw_files_in_order_without_writing(self):
        with TemporaryDirectory() as folder:
            root = Path(folder)
            (root / 'nested').mkdir()
            (root / 'a.phh').write_text(HUMAN)
            (root / 'nested/b.phhs').write_text('[10]\n' + HUMAN + '\n[2]\n' + HUMAN)
            (root / 'ignored.jsonl').write_text('not an input to directory discovery')
            before = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            hands = list(iter_hands(root, deduplicate=False))
            self.assertEqual([h['metadata']['source_record'] for h in hands], [None, '10', '2'])
            self.assertEqual(sum(len(encode_states(generate_states(h))) for h in hands), 3)
            self.assertEqual(len(list(iter_hands(root / 'a.phh'))), 1)
            unique = list(iter_hands(root))
            self.assertEqual(len(unique), 1)
            self.assertEqual(len(unique[0]['metadata']['source_copies']), 3)
            after = {p.relative_to(root): p.read_bytes() for p in root.rglob('*') if p.is_file()}
            self.assertEqual(before, after)

    def test_empty_directory_fails_explicitly(self):
        with TemporaryDirectory() as folder:
            with self.assertRaisesRegex(ValueError, 'no PHH/PHHS'):
                list(iter_hands(folder))

    def test_cli_passes_over_unknowns_and_rejects_whole_invalid_hands(self):
        with TemporaryDirectory() as folder:
            source = Path(folder) / 'batch.phhs'
            unknown = HUMAN.replace('p2 sm AsKh', 'p2 sm ????').replace('3018433986', '3018433987')
            # This failure happens after the known player's first decision.
            invalid = HUMAN.replace('p1 cc', 'p1 cbr 0.40').replace('3018433986', '3018433988')
            raw = '[1]\n' + HUMAN + '\n[2]\n' + unknown + '\n[3]\n' + invalid
            source.write_text(raw)
            output = StringIO()
            with patch.object(sys, 'argv', ['main.py', folder, '--skip-invalid']), redirect_stdout(output):
                main()
            self.assertIn('Parsed hands: 3', output.getvalue())
            self.assertIn('Encoded decisions: 1', output.getvalue())
            self.assertIn('Hands with examples: 1; without examples: 1; skipped: 1', output.getvalue())
            self.assertEqual(list(Path(folder).iterdir()), [source])
            self.assertEqual(source.read_text(), raw)
            with patch.object(sys, 'argv', ['main.py', str(source)]), redirect_stdout(StringIO()):
                with self.assertRaises(ValueError):
                    main()


if __name__ == '__main__':
    unittest.main()
