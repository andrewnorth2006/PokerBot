"""Demo web app helpers (app/core.py, app/table.py), independent of Streamlit."""

import os
from pathlib import Path
import random
import sys
from tempfile import TemporaryDirectory
import unittest

ROOT = Path(__file__).resolve().parents[1]
sys.path[:0] = [str(ROOT / 'src'), str(ROOT / 'app')]

try:
    import pokerkit  # noqa: F401
    import torch
except ModuleNotFoundError:
    raise unittest.SkipTest('Install requirements-play.txt to run app tests')

import core
import table
from pokerbot.encoding.config import EncodingConfig
from pokerbot.encoding.encoder import encode_cards
from pokerbot.learning.trainer import MLP, save_checkpoint
from pokerbot.play.environment import HeadsUpGame

SPOT = dict(hole_cards='As Kh', board='2c7dTh', street='flop', hero=2, button=2,
            stacks=[199, 188, 194], bets=[0, 6, 0], active=[False, True, True], pot=19, big_blind=2,
            history='2 cbr 6 preflop\n0 f 0 preflop\n1 cc 4 preflop\n1 cbr 6 flop')


HEADS_UP = EncodingConfig(max_players=2, history_length=20)  # the robot-headsup pilot setup: 444 features
_HU = core.EXAMPLE_SPOTS[2]  # the explorer's default heads-up spot
HU_SPOT = dict(hole_cards='As Kh', board='2c7dTh', street='flop', hero=_HU['hero'], button=_HU['button'],
               stacks=_HU['stack'], bets=_HU['bet'], active=_HU['active'], pot=_HU['pot'], big_blind=2,
               history=_HU['history'])
REAL_CHECKPOINT = os.environ.get('POKERBOT_CHECKPOINT', '')


def random_checkpoint(directory, config=core.DEFAULT_CONFIG, name='random.pt', **extra):
    """A tiny untrained checkpoint written by the trainer's own save_checkpoint."""
    torch.manual_seed(0)
    path = Path(directory) / name
    save_checkpoint(path, MLP(config.feature_count, (8,)), config, **{
        'epoch': 0, 'validation': {}, 'training_options': {}, **extra})
    return path


def play_hands(policy, hands, rng):
    """Full heads-up hands with the app's helpers; the human always checks or calls."""
    results = []
    for hand in range(hands):
        game, human = core.new_hand(hand)
        log = []
        while not game.finished:
            log += core.play_bot(game, human, policy, rng)
            if not game.finished:
                game.step('cc')
        results.append((game, human, log))
    return results


class AppCoreTests(unittest.TestCase):
    def test_default_layout_matches_encoder_width_and_card_order(self):
        segments, labels = core.feature_layout()
        self.assertEqual(core.DEFAULT_CONFIG.feature_count, 644)
        self.assertEqual(len(labels), 644)
        self.assertEqual(segments[-1]['stop'], 644)
        self.assertEqual(encode_cards(['As']).index(1.0), core.CARDS.index('As'))
        for config in (EncodingConfig(max_players=2), EncodingConfig(max_players=3, history_length=0)):
            self.assertEqual(len(core.feature_layout(config)[1]), config.feature_count)

    def test_explain_without_model_labels_the_encoded_spot(self):
        result = core.explain(core.build_state(**SPOT))
        self.assertEqual(len(result['features']), 644)
        self.assertIsNone(result['probabilities'])
        self.assertEqual(result['legal_mask'], {'f': True, 'cc': True, 'cbr': True})
        on = {label for label, value in zip(result['labels'], result['features']) if value}
        self.assertTrue({'hole As', 'hole Kh', 'flop Th', 'street flop', 'offset 0',
                         'bet hero+2', 'h20 action cbr', 'h20 street flop'} <= on)
        self.assertEqual(sum(s['nonzero'] for s in result['segments']), len(on))

    def test_inputs_are_validated(self):
        for change in ({'board': '2c7d'}, {'hole_cards': 'As'}, {'board': '2c7dAs'},
                       {'history': '1 raise 6'}):
            with self.assertRaises(ValueError):
                core.explain(core.build_state(**{**SPOT, **change}))
        state = core.build_state(**{**SPOT, 'bets': [0, 0, 0]})
        self.assertEqual(state.legal_actions, ['cc', 'cbr'])

    def test_loaded_model_gives_masked_probabilities_and_plays(self):
        with TemporaryDirectory() as directory:
            path = random_checkpoint(directory)
            policy, info = core.load_model(str(path))
            same, _ = core.load_model(path.read_bytes())
        self.assertEqual(info['features'], 644)
        self.assertIsNone(info['demo_note'])
        state = core.build_state(**{**SPOT, 'legal_actions': ['cc', 'cbr']})
        probabilities = core.explain(state, policy.config, policy)['probabilities']
        self.assertAlmostEqual(sum(probabilities.values()), 1, places=6)
        self.assertEqual(probabilities['f'], 0)
        self.assertEqual(probabilities, same.predict(state))
        rng = random.Random(1)
        for hand in range(6):
            game, human = core.new_hand(hand)
            while not game.finished:
                core.play_bot(game, human, policy, rng)
                if not game.finished:
                    game.step('cc')
            self.assertEqual(sum(game.result()['payoffs']), 0)

    def test_checkpoint_config_detection_heads_up_vs_ten_seat(self):
        with TemporaryDirectory() as directory:
            validation = {'loss': 0.5, 'accuracy': 0.75, 'decision_count': 10, 'confusion_matrix': [[1]]}
            path = random_checkpoint(directory, HEADS_UP, 'hu.pt', epoch=3, validation=validation,
                                     training_options={'dataset_profile': 'robot-headsup'})
            hu_policy, hu = core.load_model(str(path))
            _, ten = core.load_model(random_checkpoint(directory, core.DEFAULT_CONFIG, 'ten.pt'))
        self.assertEqual(hu_policy.config, HEADS_UP)
        self.assertEqual((hu['heads_up'], hu['max_players'], hu['history_length'], hu['features'],
                          hu['encoding_version'], hu['epoch']), (True, 2, 20, 444, 2, 3))
        self.assertEqual(hu['validation'], {'loss': 0.5, 'accuracy': 0.75, 'decision_count': 10})
        self.assertEqual((ten['heads_up'], ten['max_players'], ten['features']), (False, 10, 644))
        self.assertEqual(core.model_label(hu, 'runs/hu.pt'),
                         'runs/hu.pt: heads-up (2 players), history 20, 444 features, encoding v2, '
                         'profile robot-headsup, best epoch 3, validation loss 0.500, validation accuracy 75.0%')
        self.assertIn('both run with 2 players', core.model_note(hu))
        self.assertIn('up to 10 players, history 20, 644 features', core.model_label(ten, 'ten.pt'))
        self.assertIn('outside most of what this model was trained on', core.model_note(ten))
        self.assertEqual((core.default_seats(HEADS_UP), core.default_seats(core.DEFAULT_CONFIG)), (2, 3))

    def test_label_omits_metadata_the_checkpoint_does_not_have(self):
        with TemporaryDirectory() as directory:
            path = random_checkpoint(directory, HEADS_UP)
            checkpoint = torch.load(path, weights_only=True)
            for key in ('epoch', 'validation', 'training_options'):
                del checkpoint[key]
            torch.save(checkpoint, path)
            _, info = core.load_model(path)
        label = core.model_label(info, 'bare.pt')
        self.assertEqual(label, 'bare.pt: heads-up (2 players), history 20, 444 features, encoding v2')
        self.assertIsNone(info['epoch'])
        self.assertEqual(info['validation'], {})

    def test_unusable_checkpoints_raise_a_load_error_with_a_fallback(self):
        with TemporaryDirectory() as directory:
            mismatched = random_checkpoint(directory, core.DEFAULT_CONFIG)
            checkpoint = torch.load(mismatched, weights_only=True)
            checkpoint['encoding_config'] = HEADS_UP.to_dict()  # 644-wide weights, 444-feature config
            torch.save(checkpoint, mismatched)
            for source, reason in ((Path(directory) / 'missing.pt', 'Checkpoint not found'),
                                   (b'not a checkpoint', 'Unreadable or incompatible checkpoint'),
                                   (mismatched, 'size mismatch')):
                with self.subTest(reason=reason), self.assertRaises(core.ModelLoadError) as caught:
                    core.load_model(source)
                self.assertIn(reason, str(caught.exception))
        message = core.fallback_message(caught.exception)
        self.assertIn('keeps running without a model', message)
        self.assertIn('default 10-seat layout (644 features)', message)

    def test_heads_up_explorer_layout_and_prediction(self):
        state = core.build_state(**HU_SPOT)
        self.assertEqual((state.to_call, state.offset_from_button, state.legal_actions), (6, 0, ['f', 'cc', 'cbr']))
        result = core.explain(state, HEADS_UP)
        self.assertEqual(len(result['features']), 444)
        self.assertEqual(len(result['labels']), 444)
        self.assertEqual(result['segments'][-1], {'segment': 'history (20 slots)', 'start': 224, 'stop': 444,
                                                  'width': 220, 'nonzero': result['segments'][-1]['nonzero']})
        on = {label for label, value in zip(result['labels'], result['features']) if value}
        self.assertTrue({'hole As', 'offset 0', 'present hero', 'present hero+1', 'bet hero+1',
                         'h20 actor hero+1', 'h20 action cbr', 'h18 actor hero'} <= on)
        self.assertFalse(any('hero+2' in label for label in result['labels']))
        rows = core.feature_grid(HEADS_UP)
        self.assertEqual(len(rows), 4 + 1 + 5 + 2 + 20)
        self.assertEqual(sorted(i for row in rows for i in row['indices']), list(range(444)))
        self.assertEqual(len(rows[-1]['indices']), 11)  # 2 actors + 3 actions + 4 streets + chips + present
        drawn = table.table_from_state(state)
        self.assertEqual([seat['name'] for seat in drawn['seats']], ['Hero', 'Seat 0'])
        self.assertEqual((drawn['button'], drawn['seats'][1]['cards'], drawn['seats'][1]['last']),
                         (0, [None, None], 'Bet/raise +6'))
        with TemporaryDirectory() as directory:
            policy, _ = core.load_model(random_checkpoint(directory, HEADS_UP))
        probabilities = core.explain(state, policy.config, policy)['probabilities']
        self.assertAlmostEqual(sum(probabilities.values()), 1, places=6)
        for game, human, log in play_hands(policy, 4, random.Random(2)):
            self.assertEqual(sum(game.result()['payoffs']), 0)
            self.assertEqual(len(table.table_from_game(game, human, 'h')['seats']), 2)

    def test_feature_grid_covers_every_feature_once(self):
        for config in (core.DEFAULT_CONFIG, EncodingConfig(max_players=2, history_length=0)):
            rows = core.feature_grid(config)
            self.assertEqual(sorted(i for row in rows for i in row['indices']), list(range(config.feature_count)))
        rows = core.feature_grid()
        self.assertEqual(len(rows), 4 + 1 + 5 + 2 + 20)
        self.assertEqual(rows[-1]['row'], 'history h20')
        self.assertEqual(len(rows[0]['indices']), 52)


class TableStateTests(unittest.TestCase):
    def test_explorer_table_hides_opponent_cards_and_orders_seats_from_hero(self):
        state = table.table_from_state(core.build_state(**SPOT))
        self.assertEqual(len(state['seats']), 3)
        self.assertEqual((state['pot'], state['board'], state['street']), (19, ['2c', '7d', 'Th'], 'flop'))
        hero, seat0, seat1 = state['seats']  # clockwise from hero seat 2
        self.assertEqual(hero['cards'], ['As', 'Kh'])
        self.assertEqual(seat0['cards'], [], 'seat 0 folded')
        self.assertEqual(seat1['cards'], [None, None], 'seat 1 is live, cards face down')
        self.assertEqual((state['button'], state['actor']), (0, 0))
        self.assertEqual(seat1['last'], 'Bet/raise +6')

    def test_play_table_reveals_the_bot_only_at_showdown(self):
        game, human = core.new_hand(0)
        hidden = game.initial_cards[1 - human]
        steps = 0
        while not game.finished:
            state = table.table_from_game(game, human, 'h')
            self.assertEqual(state['seats'][0]['cards'], game.initial_cards[human])
            self.assertEqual(state['seats'][1]['cards'], [None, None])
            self.assertNotIn(hidden[0], str(state))
            self.assertEqual(state['actor'], [human, 1 - human].index(game.observation().player))
            self.assertEqual(len(state['events']), steps)
            game.step('cc')
            steps += 1
        final = table.table_from_game(game, human, 'h')
        self.assertEqual(final['seats'][1]['cards'], hidden)
        self.assertEqual(len(final['board']), 5)
        self.assertIsNone(final['actor'])
        self.assertTrue(final['result']['showdown'])
        self.assertEqual(sum(final['result']['payoffs']), 0)

    def test_play_table_keeps_folded_cards_hidden(self):
        game = HeadsUpGame(seed=1)
        game.step('f')  # the button folds preflop
        state = table.table_from_game(game, 0, 'h')
        self.assertEqual(state['seats'][1]['cards'], [])
        self.assertEqual(state['events'][0]['text'], 'Fold')
        self.assertEqual(state['result']['winners'], [0])
        self.assertEqual(state['seats'][1]['position'], 'BTN/SB')


if __name__ == '__main__':
    unittest.main()
