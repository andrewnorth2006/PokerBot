"""Live engine settlement, private observations, and reproducible terminal play."""

from contextlib import redirect_stdout
from io import StringIO
import random
import unittest

from test_state_pipeline import parse_hand, generate_states
try:
    import pokerkit
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('Install requirements-play.txt to run live-game tests')

from pokerbot.encoding.encoder import state_to_numeric
from pokerbot.play.environment import HeadsUpGame, baseline_action, raise_size
from pokerbot.play.terminal import benchmark, human_action, play


class CallingPolicy:
    def predict(self, state):
        return {'f': 0., 'cc': 1., 'cbr': 0.}


class LiveGameTests(unittest.TestCase):
    def test_fold_payout_and_finished_hand_rejects_actions(self):
        game = HeadsUpGame(seed=1)
        self.assertEqual(game.observation().player, 1)
        self.assertEqual(game.observation().position, 'BTN/SB')
        game.step('f')
        self.assertTrue(game.finished)
        self.assertEqual(game.result()['payoffs'], [1, -1])
        self.assertFalse(game.result()['showdown'])
        self.assertIsNone(game.observation())
        with self.assertRaises(ValueError):
            game.step('cc')

    def test_all_in_runout_and_unequal_stacks_conserve_chips(self):
        for seed in range(20):
            game = HeadsUpGame(seed=seed, starting_stacks=(200, 100))
            game.step('cbr', game.observation().max_raise_to)
            game.step('cc')
            self.assertTrue(game.finished)
            result = game.result()
            self.assertEqual(len(result['board']), 5)
            self.assertEqual(sum(result['payoffs']), 0)
            self.assertGreaterEqual(result['stacks'][0], 100)
            self.assertEqual(sum(result['stacks']), 300)

    def test_showdown_ties_and_seed_reproducibility(self):
        # Force a board-only royal flush without conflicting with either holding.
        game = HeadsUpGame(seed=3)
        game.state.hole_cards[0][:] = list(pokerkit.Card.parse('2c3d'))
        game.state.hole_cards[1][:] = list(pokerkit.Card.parse('4c5d'))
        game.initial_cards = [['2c', '3d'], ['4c', '5d']]
        game.deck = list(reversed(['6h', 'Ts', 'Js', 'Qs', '7h', 'Ks', '8h', 'As']))
        while not game.finished:
            game.step('cc')
        self.assertEqual(game.result()['payoffs'], [0, 0])
        a, b = HeadsUpGame(seed=10), HeadsUpGame(seed=10)
        while not a.finished:
            a.step('cc'); b.step('cc')
        self.assertEqual(a.result(), b.result())

    def test_live_features_match_replayed_training_states(self):
        game = HeadsUpGame(seed=12)
        initial = game.observation()
        # Capture live decisions and synthesize equivalent PHH from actual events.
        snapshots = []
        actions = [f'd dh p{i+1} {"".join(cards)}' for i, cards in enumerate(game.initial_cards)]
        board_length = 0
        rng = random.Random(15)
        while not game.finished:
            state = game.observation()
            if len(state.board) > board_length:
                actions.append('d db ' + ''.join(state.board[board_length:]))
                board_length = len(state.board)
            snapshots.append(state)
            action, amount = baseline_action('random', state, rng)
            actions.append(f'p{state.player+1} {action}' + (f' {amount}' if amount is not None else ''))
            game.step(action, amount)
        import json
        raw = ('variant="NT"\nantes=[0,0]\nblinds_or_straddles=[1,2]\nmin_bet=2\n'
               'starting_stacks=[200,200]\nactions=' + json.dumps(actions))
        replayed = generate_states(parse_hand(raw, 'live.phh'))
        self.assertEqual(len(replayed), len(snapshots))
        for live, recorded in zip(snapshots, replayed):
            self.assertEqual(state_to_numeric(live, big_blind=2, max_players=2).features,
                             state_to_numeric(recorded, big_blind=2, max_players=2).features)
        other = game.initial_cards[1 - initial.player]
        self.assertEqual(initial.hole_cards, game.initial_cards[initial.player])
        self.assertFalse(any(c in initial.hole_cards for c in other))
        self.assertEqual(initial.board, [])
        self.assertNotIn('hole_cards', initial.metadata)

    def test_illegal_raises_do_not_mutate_and_history_records_chips_added(self):
        game = HeadsUpGame()
        before = game.observation()
        with self.assertRaises(ValueError):
            game.step('cbr', before.min_raise_to - 1)
        self.assertEqual(game.observation(), before)
        amount = raise_size(before)
        game.step('cbr', amount)
        self.assertEqual(game.history[-1].amount, amount - before.bets[before.player])
        for seed in range(30):
            game = HeadsUpGame(seed=seed)
            rng = random.Random(seed)
            while not game.finished:
                state = game.observation()
                selected = baseline_action('random', state, rng)
                game.step(*selected)
            self.assertEqual(sum(game.result()['payoffs']), 0)

    def test_terminal_input_quit_and_benchmark(self):
        game = HeadsUpGame()
        values = iter(['r 1', 'nonsense', 'c'])
        with redirect_stdout(StringIO()):
            self.assertEqual(human_action(game.observation(), lambda _: next(values)), ('cc', None))
            log = StringIO()
            play(CallingPolicy(), hands=2, log=log, input_fn=lambda _: 'c')
            self.assertEqual(len(log.getvalue().splitlines()), 2)
            play(CallingPolicy(), hands=1, input_fn=lambda _: 'q')
        a = benchmark(CallingPolicy(), hands=20, seed=42)
        b = benchmark(CallingPolicy(), hands=20, seed=42)
        self.assertEqual(a, b)
        self.assertEqual(a['pair_count'], 10)
        self.assertEqual(a['total_bb'], 0)
        with self.assertRaises(ValueError):
            benchmark(CallingPolicy(), hands=3)


if __name__ == '__main__':
    unittest.main()
