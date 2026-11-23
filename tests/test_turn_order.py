"""Strict chronological betting validation, using synthetic hands only."""

from copy import deepcopy
import unittest

from test_state_pipeline import DEALS, hand, replay, GameState, generate_states


class TurnOrderTests(unittest.TestCase):
    def test_preflop_order_and_out_of_turn_rejection_without_mutation(self):
        game = GameState.from_hand(hand(stacks=(1000,) * 6))
        self.assertEqual(game.next_player, 2)
        self.assertEqual(game.legal_actions(0), [])
        before = deepcopy(game)
        with self.assertRaisesRegex(ValueError, 'Out-of-turn.*expected p3'):
            replay(game, 'p1 cc')
        self.assertEqual(game, before)
        replay(game, 'p3 cc', 'p4 f', 'p5 f', 'p6 f', 'p1 cc', 'p2 cc')
        self.assertIsNone(game.next_player)
        game.validate_round_complete()
        replay(game, 'd db 2c3d4h')
        self.assertEqual(game.next_player, 0)

    def test_heads_up_button_first_preflop_big_blind_first_postflop(self):
        game = GameState.from_hand(hand(stacks=(1000, 1000)))
        self.assertEqual(game.next_player, 1)
        with self.assertRaisesRegex(ValueError, 'Out-of-turn'):
            replay(game, 'p1 cc')
        replay(game, 'p2 cc', 'p1 cc', 'd db 2c3d4h')
        self.assertEqual(game.next_player, 0)
        with self.assertRaisesRegex(ValueError, 'Out-of-turn'):
            replay(game, 'p2 cc')
        replay(game, 'p1 cc', 'p2 cc', 'd db 5s')
        self.assertEqual(game.next_player, 0)

    def test_folded_and_all_in_seats_are_skipped_on_later_streets(self):
        game = GameState.from_hand(hand(stacks=(1000, 1000, 300, 1000)))
        replay(game, 'p3 cbr 300', 'p4 f', 'p1 cc', 'p2 cc', 'd db 2c3d4h')
        self.assertEqual(game.next_player, 0)
        replay(game, 'p1 cc', 'p2 cc')
        self.assertIsNone(game.next_player)
        replay(game, 'd db 5s')
        self.assertEqual(game.next_player, 0)

    def test_raise_requires_clockwise_responses_including_original_caller(self):
        game = GameState.from_hand(hand())
        replay(game, 'p3 cc', 'p1 cbr 300')
        with self.assertRaisesRegex(ValueError, 'Out-of-turn.*expected p2'):
            replay(game, 'p3 cc')
        replay(game, 'p2 cc')
        self.assertEqual(game.next_player, 2)
        with self.assertRaisesRegex(ValueError, 'before betting finished'):
            replay(game, 'd db 2c3d4h')
        replay(game, 'p3 cc')
        game.validate_round_complete()

    def test_incomplete_hand_does_not_return_early_examples(self):
        with self.assertRaisesRegex(ValueError, 'end of action log.*Incomplete betting round.*p2'):
            generate_states(hand(DEALS + ['p3 cbr 300', 'p1 cc']))
        with self.assertRaisesRegex(ValueError, 'Incomplete betting round'):
            generate_states(hand(DEALS + ['p3 cbr 300', 'p3 sm 9d9h']))

    def test_all_in_runout_has_no_betting_turns(self):
        game = GameState.from_hand(hand(stacks=(1000, 300, 300)))
        replay(game, 'p3 cbr 300', 'p1 cc', 'p2 cc')
        self.assertIsNone(game.next_player)
        for board in ('2c3d4h', '5s', '6c'):
            replay(game, 'd db ' + board)
            self.assertIsNone(game.next_player)
        game.validate_round_complete()

    def test_fold_win_finishes_hand_without_additional_actions_or_board(self):
        game = GameState.from_hand(hand())
        replay(game, 'p3 f', 'p1 f')
        game.validate_round_complete()
        self.assertIsNone(game.next_player)
        with self.assertRaisesRegex(ValueError, 'Illegal betting action'):
            replay(game, 'p2 cc')
        with self.assertRaisesRegex(ValueError, 'ended by folds'):
            replay(game, 'd db 2c3d4h')

    def test_all_in_blind_is_skipped_without_losing_big_blind_wager(self):
        game = GameState.from_hand(hand(stacks=(1000, 80, 1000)))
        replay(game, 'p3 cc', 'p1 cc')
        self.assertIsNone(game.next_player)
        self.assertEqual(game.bets, [100, 80, 100])


if __name__ == '__main__':
    unittest.main()
