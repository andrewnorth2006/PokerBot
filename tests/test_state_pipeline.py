"""Regression checks for decision-time replay and the existing encoder contract."""

from copy import deepcopy
from dataclasses import FrozenInstanceError, asdict
from pathlib import Path
import json
import sys
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT / "src"))

from pokerbot.encoding.encoder import encode_training_example, state_to_numeric
from pokerbot.game.replay import generate_states, parse_action
from pokerbot.data.phh import parse_hand, validate_hand
from pokerbot.game.state import GameState


def hand(actions=(), stacks=(1000, 1000, 1000)):
    count = len(stacks)
    return {
        "metadata": {"variant": "NT", "hand_id": "fixture", "min_bet": 100},
        "starting_stacks": list(stacks),
        "blinds_or_straddles": [100, 50] if count == 2 else [50, 100] + [0] * (count - 2),
        "antes": [0] * count,
        "players": [f"Player {i}" for i in range(count)],
        "actions": list(actions),
    }


DEALS = ['d dh p1 AsKh', 'd dh p2 QcJc', 'd dh p3 9d9h']
FULL_HAND = DEALS + [
    'p3 cbr 300', 'p1 cc', 'p2 cc', 'd db 2c3d4h',
    'p1 cc', 'p2 cbr 200', 'p3 cc', 'p1 f', 'd db 5s',
    'p2 cc', 'p3 cc', 'd db 6c', 'p2 cc', 'p3 cc',
    'p2 sm QcJc', 'p3 sm',
]


def replay(game, *actions):
    for action in actions:
        game.apply_action(parse_action(action))


class StatePipelineTests(unittest.TestCase):
    def test_action_parsing_and_concrete_defaults(self):
        self.assertEqual(parse_action('p3 cc'), {
            'type': 'p', 'player': 2, 'action': 'cc', 'amount': 0, 'cards': [],
        })
        self.assertEqual(parse_action('d db Ah7c2s')['cards'], ['Ah', '7c', '2s'])
        self.assertEqual(parse_action('d db Kd')['cards'], ['Kd'])
        self.assertEqual(parse_action('p10 cbr 600.5 # raise')['player'], 9)
        self.assertEqual(parse_action('p10 cbr 600.5')['amount'], 600.5)
        self.assertEqual(parse_action('p2 sm')['cards'], [])
        for raw in ('', 'p0 f', 'p1 zz', 'd burn As', 'd db Ah7', 'p1 cbr nan', 'p1 cbr -1'):
            with self.subTest(raw=raw), self.assertRaises(ValueError):
                parse_action(raw)

    def test_full_hand_snapshots_and_unchanged_encoder(self):
        source = hand(FULL_HAND)
        original = deepcopy(source)
        states = generate_states(source)
        self.assertEqual(source, original)
        self.assertEqual(len(states), 11)  # No show/muck labels.
        first = states[0]
        self.assertEqual((first.player, first.hole_cards, first.pot), (2, ['9d', '9h'], 150))
        self.assertEqual(first.stacks, [950, 900, 1000])
        self.assertEqual(first.bets, [50, 100, 0])
        self.assertEqual(first.action_history, [])
        self.assertEqual(first.target.amount, 300)
        flop = states[3]
        self.assertEqual((flop.street, flop.board, flop.pot), ('flop', ['2c', '3d', '4h'], 900))
        self.assertEqual(flop.bets, [0, 0, 0])
        self.assertEqual([a.amount for a in flop.action_history], [300, 250, 200])
        self.assertEqual([a.street for a in flop.action_history], ['preflop'] * 3)
        last = states[-1]
        self.assertEqual((last.street, last.board, last.pot), ('river', ['2c', '3d', '4h', '5s', '6c'], 1300))
        self.assertEqual(last.active_players, [False, True, True])
        for index, state in enumerate(states):
            self.assertEqual(state.decision_index, index)
            self.assertEqual(sum(state.stacks) + state.pot, 3000)
            self.assertTrue(all(stack >= 0 for stack in state.stacks))
            example = encode_training_example(state, big_blind=state.metadata['big_blind'])
            self.assertEqual(len(example.state.features), 544)
            self.assertTrue(example.state.legal_action_mask[example.target.action])
            self.assertEqual(state.metadata['hand_id'], 'fixture')
            self.assertEqual(state.metadata['player'], state.player)
            json.dumps(asdict(example), allow_nan=False)

    def test_snapshot_independence_and_target_separation(self):
        source = hand(FULL_HAND)
        states = generate_states(source)
        states[-1].stacks[0] = 1
        states[-1].board.clear()
        states[-1].metadata['hand_id'] = 'changed'
        self.assertEqual(states[0].stacks, [950, 900, 1000])
        self.assertEqual(states[3].board, ['2c', '3d', '4h'])
        self.assertEqual(states[0].metadata['hand_id'], 'fixture')
        with self.assertRaises(FrozenInstanceError):
            states[1].action_history[0].amount = 0
        features = state_to_numeric(states[0], big_blind=100).features
        states[0].target = None
        self.assertEqual(state_to_numeric(states[0], big_blind=100).features, features)

    def test_revealed_hero_cards_recover_earlier_decisions(self):
        source = hand([
            'd dh p1 AsKh', 'd dh p2 QcJc', 'd dh p3 ????',
            'p3 cbr 300', 'p1 cc', 'p2 f', 'p3 sm 9d9h',
        ])
        states = generate_states(source)
        self.assertEqual([s.player for s in states], [2, 0, 1])
        self.assertEqual(states[0].hole_cards, ['9d', '9h'])
        self.assertEqual(states[1].pot, 450)
        self.assertEqual(states[1].action_history[0].player, 2)
        self.assertEqual(states[1].metadata['action_index'], 4)

    def test_raise_target_is_total_history_is_chips_added(self):
        states = generate_states(hand(DEALS + ['p3 cc', 'p1 cbr 300', 'p2 cc', 'p3 cc']))
        self.assertEqual(states[1].target.amount, 300)
        self.assertEqual(states[2].action_history[-1].amount, 250)
        example = encode_training_example(states[1], big_blind=100)
        self.assertEqual((example.target.action, example.target.amount), (2, 3.0))

    def test_short_call_keeps_all_in_player_active(self):
        game = GameState.from_hand(hand(stacks=(1000, 120, 1000)))
        replay(game, 'p3 cbr 300', 'p1 cc', 'p2 cc')
        self.assertEqual(game.stacks, [700, 0, 700])
        self.assertEqual(game.bets, [300, 120, 300])
        self.assertEqual(game.pot, 720)
        self.assertTrue(game.active_players[1])
        self.assertEqual(game.action_history[-1].amount, 20)
        self.assertEqual(game.legal_actions(1), [])
        replay(game, 'd db 2c3d4h')
        self.assertEqual(game.pot, 720)
        self.assertEqual(game.bets, [0, 0, 0])

    def test_uncalled_excess_returned_before_next_street(self):
        game = GameState.from_hand(hand(stacks=(1000, 120, 500)))
        replay(game, 'p3 cbr 500', 'p1 f', 'p2 cc', 'd db 2c3d4h')
        self.assertEqual(game.stacks, [950, 0, 380])
        self.assertEqual(game.pot, 290)
        self.assertEqual(game.pending_players, set())
        self.assertEqual(sum(game.stacks) + game.pot, 1620)

    def test_short_all_in_does_not_reopen_a_previous_call(self):
        game = GameState.from_hand(hand(stacks=(150, 1000, 1000)))
        replay(game, 'p3 cc')
        self.assertEqual((game.min_raise_to(0), game.max_raise_to(0)), (150, 150))
        replay(game, 'p1 cbr 150', 'p2 cc')
        self.assertEqual(game.legal_actions(2), ['f', 'cc'])
        self.assertIsNone(game.min_raise_to(2))
        with self.assertRaisesRegex(ValueError, 'Illegal betting action'):
            replay(game, 'p3 cbr 300')

    def test_cumulative_short_all_ins_reopen_individually(self):
        game = GameState.from_hand(hand(stacks=(1000, 1000, 1000, 150, 200)))
        replay(game, 'p3 cc', 'p4 cbr 150', 'p5 cbr 200', 'p1 cc', 'p2 cc')
        self.assertIn('cbr', game.legal_actions(2))
        self.assertEqual(game.min_raise_to(2), 300)
        self.assertEqual(game.last_full_raise, 100)

    def test_full_raise_updates_bounds_and_reopens(self):
        game = GameState.from_hand(hand())
        replay(game, 'p3 cbr 300', 'p1 cbr 500', 'p2 cc')
        self.assertIn('cbr', game.legal_actions(2))
        self.assertEqual(game.min_raise_to(2), 700)
        self.assertEqual(game.max_raise_to(2), 1000)
        for amount in (600, 1001):
            with self.assertRaisesRegex(ValueError, 'outside the legal bounds'):
                replay(game, f'p3 cbr {amount}')

    def test_no_raise_against_only_all_in_opponents(self):
        game = GameState.from_hand(hand(stacks=(1000, 300, 300)))
        replay(game, 'p3 cbr 300', 'p1 cc', 'p2 cc')
        self.assertEqual(game.pending_players, set())
        replay(game, 'd db 2c3d4h')
        self.assertEqual(game.legal_actions(0), [])

    def test_short_blind_and_antes_cannot_make_negative_stacks(self):
        source = hand(stacks=(1000, 80, 1000))
        source['antes'] = [10, 10, 10]
        game = GameState.from_hand(source)
        self.assertEqual(game.stacks, [940, 0, 990])
        self.assertEqual(game.bets, [50, 70, 0])
        self.assertEqual((game.pot, game.to_call(2)), (150, 100))
        self.assertEqual(sum(game.stacks) + game.pot, 2080)

    def test_invalid_board_and_duplicate_cards_fail(self):
        game = GameState.from_hand(hand())
        with self.assertRaisesRegex(ValueError, 'before betting finished'):
            replay(game, 'd db 2c3d4h')
        replay(game, 'd dh p1 AsKh')
        with self.assertRaisesRegex(ValueError, 'Duplicate card'):
            replay(game, 'd dh p2 AsQc')

    def test_heads_up_parser_normalizes_forced_chips_and_position(self):
        raw = "\n".join([
            "variant = 'NT'", "ante_trimming_status = true", "antes = [0, 0]",
            "blinds_or_straddles = [50, 100]", "min_bet = 100",
            "starting_stacks = [1000, 1000]",
            "actions = ['d dh p1 AsKh', 'd dh p2 QcJc', 'p2 cc', 'p1 cc']",
            "hand = 0", "players = ['A', 'B']", "finishing_stacks = [1000.5, 999.5]",
        ])
        source = parse_hand(raw, 'fixtures/heads_up.phh')
        self.assertEqual(source['blinds_or_straddles'], [100, 50])
        self.assertEqual(source['finishing_stacks'], [1000.5, 999.5])
        states = generate_states(source)
        self.assertEqual((states[0].player, states[0].position, states[0].offset_from_button), (1, 'BTN/SB', 0))
        self.assertEqual(states[0].stacks, [900, 950])
        self.assertEqual((states[1].position, states[1].to_call), ('BB', 0))
        self.assertEqual(states[0].metadata['source_path'], 'fixtures/heads_up.phh')

    def test_unsupported_setups_fail_explicitly(self):
        for modify in (
            lambda h: h['metadata'].update(variant='FT'),
            lambda h: h['blinds_or_straddles'].__setitem__(2, 200),
            lambda h: h['starting_stacks'].__setitem__(0, -1),
            lambda h: h['metadata'].update(button=0),
        ):
            source = hand()
            modify(source)
            with self.assertRaises(ValueError):
                validate_hand(source)

    def test_real_fixture_encodes_without_adapters(self):
        path = ROOT / 'real_data/phh-dataset/data/pluribus/30/0.phh'
        if not path.exists():
            self.skipTest('Bundled PHH fixture is unavailable')
        states = generate_states(parse_hand(path.read_text(), str(path)))
        self.assertEqual(len(states), 6)
        self.assertEqual(states[0].position, 'UTG')
        self.assertEqual(states[2].position, 'CO')
        for state in states:
            example = encode_training_example(state, big_blind=state.metadata['big_blind'])
            self.assertEqual(len(example.state.features), 544)
            self.assertTrue(example.state.legal_action_mask[example.target.action])


if __name__ == '__main__':
    unittest.main()
