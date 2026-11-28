"""Demo web app helpers (app/core.py), independent of Streamlit."""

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
from pokerbot.encoding.config import EncodingConfig
from pokerbot.encoding.encoder import encode_cards
from pokerbot.learning.trainer import MLP, save_checkpoint

SPOT = dict(hole_cards='As Kh', board='2c7dTh', street='flop', hero=2, button=2,
            stacks=[199, 188, 194], bets=[0, 6, 0], active=[False, True, True], pot=19, big_blind=2,
            history='2 cbr 6 preflop\n0 f 0 preflop\n1 cc 4 preflop\n1 cbr 6 flop')


def random_checkpoint(directory, config=core.DEFAULT_CONFIG):
    torch.manual_seed(0)
    path = Path(directory) / 'random.pt'
    save_checkpoint(path, MLP(config.feature_count, (8,)), config, epoch=0, validation={}, training_options={})
    return path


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


if __name__ == '__main__':
    unittest.main()
