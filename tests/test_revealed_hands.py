"""Partial card visibility, offline recovery, persistence, and replay regressions."""

from copy import deepcopy
from dataclasses import asdict
import json
from pathlib import Path
import sys
from tempfile import TemporaryDirectory
import unittest

sys.path.insert(0, str(Path(__file__).resolve().parents[1] / 'src'))

from pokerbot.encoding.encoder import encode_training_example
from pokerbot.game.replay import generate_states
from pokerbot.data.phh import load_hands
from pokerbot.data.cards import prepare_hand, recover_hole_cards, save_prepared_hands, load_prepared_hands
from test_state_pipeline import hand, FULL_HAND


def obfuscated(reveals):
    source = hand([
        'd dh p1 ????', 'd dh p2 ????', 'd dh p3 ????',
        *[a for a in FULL_HAND[3:] if ' sm' not in a], *reveals,
    ])
    return source


class RevealedHandTests(unittest.TestCase):
    def test_one_known_player_keeps_unknown_opponent_history(self):
        source = obfuscated(['p2 sm QcJc', 'p3 sm ????'])
        original = deepcopy(source)
        prepared = prepare_hand(source)
        self.assertEqual(source, original)
        self.assertEqual(prepared['known_hole_cards'], [None, ['Jc', 'Qc'], None])
        states = generate_states(prepared)
        self.assertEqual(len(states), 4)
        self.assertEqual({s.player for s in states}, {1})
        first = states[0]
        self.assertEqual(first.hole_cards, ['Jc', 'Qc'])
        self.assertEqual(first.board, [])
        self.assertEqual(first.pot, 700)  # 300 + 300 + the big blind's 100.
        self.assertEqual(first.stacks, [700, 900, 700])
        self.assertEqual([a.player for a in first.action_history], [2, 0])
        self.assertEqual(first.metadata['action_index'], 5)
        self.assertEqual([s.decision_index for s in states], list(range(4)))

    def test_two_known_players_never_expose_each_others_cards(self):
        source = obfuscated(['p2 sm QcJc', 'p3 sm 9d9h'])
        prepared = prepare_hand(source)
        states = generate_states(prepared)
        self.assertEqual(len(states), 8)
        self.assertEqual({s.player for s in states}, {1, 2})
        self.assertEqual(states[0].board, [])
        for state in states:
            self.assertEqual(state.hole_cards, prepared['known_hole_cards'][state.player])
            self.assertNotIn('known_hole_cards', state.metadata)
            self.assertNotIn('winnings', state.metadata)
            example = encode_training_example(state, big_blind=state.metadata['big_blind'])
            self.assertEqual(len(example.state.features), 544)
            self.assertTrue(example.state.legal_action_mask[example.target.action])
        # Changing only an opponent's offline revealed holding must not change
        # any of hero's numerical inputs or labels.
        other = obfuscated(['p2 sm QcJc', 'p3 sm 8d8h'])
        before = [encode_training_example(s, big_blind=100) for s in states if s.player == 1]
        after = [encode_training_example(s, big_blind=100) for s in generate_states(other) if s.player == 1]
        self.assertEqual(before, after)

    def test_later_board_does_not_change_preflop_features(self):
        source = obfuscated(['p2 sm QcJc'])
        other = deepcopy(source)
        other['actions'] = [a.replace('d db 6c', 'd db 7c') for a in other['actions']]
        first = encode_training_example(generate_states(source)[0], big_blind=100)
        second = encode_training_example(generate_states(other)[0], big_blind=100)
        self.assertEqual(first, second)

    def test_partial_and_repeated_shows_never_erase_known_cards(self):
        source = obfuscated(['p2 sm Jc??', 'p2 sm ????', 'p2 sm ??Qc', 'p2 sm QcJc', 'p2 sm'])
        self.assertEqual(recover_hole_cards(source), [None, ['Jc', 'Qc'], None])
        incomplete = obfuscated(['p2 sm Jc??'])
        self.assertIsNone(prepare_hand(incomplete))
        self.assertEqual(generate_states(incomplete), [])

    def test_no_known_cards_are_excluded(self):
        source = obfuscated(['p2 sm ????', 'p3 sm'])
        self.assertIsNone(prepare_hand(source))
        self.assertEqual(generate_states(source), [])

    def test_non_nt_hands_fail_even_without_known_cards(self):
        for variant in ('FT', None):
            source = obfuscated([])
            if variant is None:
                del source['metadata']['variant']
            else:
                source['metadata']['variant'] = variant
            for operation in (prepare_hand, generate_states):
                with self.subTest(variant=variant, operation=operation.__name__):
                    with self.assertRaisesRegex(ValueError, 'Only no-limit'):
                        operation(source)

    def test_prepared_jsonl_requires_explicit_nt_variant(self):
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'selected.jsonl'
            for variant in ('FT', None):
                prepared = prepare_hand(obfuscated(['p2 sm QcJc']))
                if variant is None:
                    del prepared['metadata']['variant']
                else:
                    prepared['metadata']['variant'] = variant
                path.write_text(json.dumps(prepared) + '\n', encoding='utf-8')
                with self.subTest(variant=variant):
                    with self.assertRaisesRegex(ValueError, r'line 1: Only no-limit'):
                        list(load_prepared_hands(path))

    def test_reveal_without_a_decision_is_saved_without_fabricating_labels(self):
        source = hand([
            'd dh p1 ????', 'd dh p2 ????', 'p2 f', 'p1 sm JdJc',
        ], stacks=(1000, 1000))
        prepared = prepare_hand(source)
        self.assertEqual(prepared['known_hole_cards'], [['Jc', 'Jd'], None])
        self.assertEqual(generate_states(prepared), [])

    def test_conflicting_or_colliding_cards_fail(self):
        cases = [
            ['p2 sm QcJc', 'p2 sm AsKh'],
            ['p2 sm QcJc', 'p3 sm Qc9h'],
            ['p2 sm 2cJc'],  # 2c is already on the board.
            ['p2 sm QcQc'],
            ['p4 sm AsKh'],
        ]
        for reveals in cases:
            with self.subTest(reveals=reveals), self.assertRaises(ValueError):
                prepare_hand(obfuscated(reveals))

    def test_save_reload_filters_hands_and_preserves_raw_actions(self):
        known = obfuscated(['p2 sm QcJc'])
        unknown = obfuscated(['p2 sm ????'])
        invalid = obfuscated(['p2 sm QcQc'])
        with TemporaryDirectory() as folder:
            path = Path(folder) / 'selected.jsonl'
            report = save_prepared_hands([known, unknown, invalid], path)
            self.assertEqual((report['input_hands'], report['saved_hands'], report['no_known_cards']), (3, 1, 1))
            self.assertEqual(len(report['invalid_cards']), 1)
            loaded = list(load_prepared_hands(path))
            self.assertEqual(loaded[0]['actions'], known['actions'])
            self.assertEqual(loaded[0]['known_hole_cards'], [None, ['Jc', 'Qc'], None])
            self.assertEqual(generate_states(loaded[0]), generate_states(known))
            self.assertEqual(json.loads(Path(str(path) + '.report.json').read_text()), report)

    def test_tampered_saved_cards_are_rejected(self):
        prepared = prepare_hand(obfuscated(['p2 sm QcJc']))
        prepared['known_hole_cards'][1] = ['As', 'Kh']
        with self.assertRaisesRegex(ValueError, 'disagree'):
            generate_states(prepared)

    def test_known_cards_do_not_invent_missing_stacks(self):
        source = obfuscated(['p2 sm QcJc'])
        source['starting_stacks'][0] = None
        prepared = prepare_hand(source)
        self.assertIsNotNone(prepared)
        self.assertIsNone(prepared['starting_stacks'][0])
        with self.assertRaisesRegex(ValueError, 'starting_stacks'):
            generate_states(prepared)

    def test_decimal_all_in_has_zero_stack_and_runs_out_board(self):
        source = hand([
            'd dh p1 ????', 'd dh p2 ????', 'd dh p3 ????',
            'p3 cbr 3', 'p1 f', 'p2 cc', 'd db 2c3d4h',
            'p2 cbr 7.63', 'p3 cc', 'd db 5s', 'd db 6c',
            'p2 sm QcJc', 'p3 sm 9d9h',
        ], stacks=(100, 10.63, 100))
        source['metadata']['min_bet'] = .5
        source['blinds_or_straddles'] = [.25, .5, 0]
        states = generate_states(source)
        self.assertEqual(states[-1].stacks[1], 0)
        self.assertEqual(states[-1].to_call, 7.63)
        self.assertAlmostEqual(sum(states[-1].stacks) + states[-1].pot, 210.63)

    def test_decimal_all_in_at_recorded_maximum_is_legal(self):
        source = hand([
            'd dh p1 ????', 'd dh p2 ????', 'd dh p3 ????',
            'p3 cbr 1.75', 'p1 f', 'p2 cc', 'd db Qh5cJc',
            'p2 cc', 'p3 cbr 3.75', 'p2 cc', 'd db 4s',
            'p2 cc', 'p3 cbr 5.50', 'p2 cc', 'd db 3c',
            'p2 cbr 10.40', 'p3 cc', 'p2 sm 9sTd', 'p3 sm QsTs',
        ], stacks=(23.45, 21.4, 35.74))
        source['metadata']['min_bet'] = .5
        source['blinds_or_straddles'] = [.25, .5, 0]
        states = generate_states(source)
        self.assertEqual(states[-2].max_raise_to, 10.4)
        self.assertEqual(states[-1].stacks[1], 0)

    def test_unknown_player_can_fold_with_no_bet(self):
        source = obfuscated(['p3 sm 9d9h'])
        # On the flop p1 folds while no bet is outstanding; still replay it.
        source['actions'] = [
            'd dh p1 ????', 'd dh p2 ????', 'd dh p3 ????',
            'p3 cc', 'p1 cc', 'p2 cc', 'd db 2c3d4h',
            'p1 f', 'p2 cc', 'p3 cc', 'p3 sm 9d9h',
        ]
        states = generate_states(source)
        self.assertEqual(states[-1].active_players, [False, True, True])
        self.assertEqual(states[-1].action_history[-2].action, 'f')

    def test_real_human_first_hand_only_revealed_players(self):
        path = Path(__file__).resolve().parents[1] / 'real_data/phh-dataset/data/human_hands/abs_hand1.phhs'
        if not path.exists():
            self.skipTest('Human sample unavailable')
        source = load_hands(path)[0]
        states = generate_states(prepare_hand(source))
        self.assertEqual(len(states), 8)
        self.assertEqual({s.player for s in states}, {2, 3})
        self.assertEqual(states[0].board, [])
        for state in states:
            json.dumps(asdict(encode_training_example(state, big_blind=.5)), allow_nan=False)


if __name__ == '__main__':
    unittest.main()
