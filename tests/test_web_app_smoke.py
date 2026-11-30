"""Plotly figures and a Streamlit AppTest smoke run of app/streamlit_app.py.

Kept in a file that sorts after the other tests: Streamlit (and torch inference with a real
checkpoint) leaves native worker threads behind, which makes later fork()-based tests emit
deadlock warnings.
"""

import os
import random
from tempfile import TemporaryDirectory
import unittest
from unittest import mock

from test_app_core import (HEADS_UP, HU_SPOT, REAL_CHECKPOINT, ROOT, SPOT, Path, core, play_hands,
                           random_checkpoint)

try:
    import charts
except ModuleNotFoundError:
    charts = None


@unittest.skipIf(charts is None, 'Install requirements-app.txt to run the chart tests')
class ChartTests(unittest.TestCase):
    def test_probability_bars_grey_out_illegal_actions(self):
        figure = charts.probability_figure({'f': 0.0, 'cc': .25, 'cbr': .75}, {'f': False, 'cc': True, 'cbr': True})
        self.assertEqual(list(figure.data[1].text), ['illegal', '25.0%', '75.0%'])

    def test_encoding_heatmap_has_a_labelled_cell_per_feature(self):
        result = core.explain(core.build_state(**SPOT))
        rows = core.feature_grid()
        heatmap = charts.encoding_figure(result['features'], result['labels'], rows).data[0]
        cells = [cell for row in heatmap.customdata for cell in row if cell[0] is not None]
        self.assertEqual(len(cells), 644)
        self.assertEqual(cells[51][1], 'hole As')
        self.assertEqual(cells[51][3], 1.0)


class RealCheckpointTests(unittest.TestCase):
    @unittest.skipUnless(REAL_CHECKPOINT and Path(REAL_CHECKPOINT).expanduser().is_file(),
                         'Set POKERBOT_CHECKPOINT to a real best.pt to run this test')
    def test_real_checkpoint_loads_predicts_and_plays(self):
        policy, info = core.load_model(REAL_CHECKPOINT)
        self.assertEqual(info['features'], policy.config.feature_count)
        self.assertIn(f'{info["features"]} features', core.model_label(info, REAL_CHECKPOINT))
        seats = core.default_seats(policy.config)
        spot = HU_SPOT if seats == 2 else SPOT
        probabilities = core.explain(core.build_state(**spot), policy.config, policy)['probabilities']
        self.assertAlmostEqual(sum(probabilities.values()), 1, places=5)
        for game, _, _ in play_hands(policy, 2, random.Random(0)):
            self.assertEqual(sum(game.result()['payoffs']), 0)


class StreamlitSmokeTests(unittest.TestCase):
    def setUp(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ModuleNotFoundError:
            self.skipTest('Install requirements-app.txt to run the Streamlit smoke test')
        self.app = AppTest.from_file(str(ROOT / 'app' / 'streamlit_app.py'), default_timeout=60)
        self.enterContext(mock.patch.dict(os.environ))
        os.environ.pop('POKERBOT_CHECKPOINT', None)  # the sidebar path starts from this variable

    def metrics(self):
        return {m.label: m.value for m in self.app.metric}

    def test_runs_without_a_model(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertIn('644', [m.value for m in self.app.metric])
        self.assertTrue(any('No model loaded' in i.value for i in self.app.info))

    def test_runs_with_a_model_and_plays_a_move(self):
        with TemporaryDirectory() as directory:
            self.app.run()
            self.app.sidebar.text_input[0].set_value(str(random_checkpoint(directory))).run()
            self.assertFalse(self.app.exception)
            self.assertEqual(len(self.app.get('plotly_chart')), 3)  # probabilities, encoding, your spot
            call = next(b for b in self.app.button if b.label in ('Check', 'Call'))
            call.click().run()
            self.assertFalse(self.app.exception)
            self.app.pills[0].set_value([]).run()
            self.assertTrue(any('Select at least one section' in i.value for i in self.app.info))

    def test_heads_up_checkpoint_runs_both_tabs_with_two_players(self):
        with TemporaryDirectory() as directory:
            path = random_checkpoint(directory, HEADS_UP, 'hu.pt', epoch=4, validation={'loss': 0.25})
            self.app.run()
            self.app.sidebar.text_input[0].set_value(str(path)).run()
            self.assertFalse(self.app.exception)
            label = self.app.sidebar.success[0].value
            self.assertIn('hu.pt: heads-up (2 players), history 20, 444 features, encoding v2', label)
            self.assertIn('best epoch 4, validation loss 0.250', label)
            self.assertNotIn('accuracy', label)
            self.assertIn(f'Path: {path}. Heads-up model', self.app.sidebar.caption[0].value)
            self.assertEqual({k: self.metrics()[k] for k in ('Features', 'Seat slots', 'History slots')},
                             {'Features': '444', 'Seat slots': '2', 'History slots': '20'})
            players = next(n for n in self.app.number_input if n.label == 'Players')
            self.assertEqual((players.value, players.disabled), (2, True))
            self.assertEqual(len(self.app.data_editor), 1)
            self.assertEqual(len(self.app.get('plotly_chart')), 3)
            call = next(b for b in self.app.button if b.label in ('Check', 'Call'))
            call.click().run()
            self.assertFalse(self.app.exception)
            self.assertIn('trained heads-up', ' '.join(c.value for c in self.app.caption))

    def test_unusable_checkpoint_falls_back_to_no_model(self):
        with TemporaryDirectory() as directory:
            self.app.run()
            self.app.sidebar.text_input[0].set_value(str(Path(directory) / 'missing.pt')).run()
        self.assertFalse(self.app.exception)
        self.assertIn('Checkpoint not found', self.app.sidebar.error[0].value)
        self.assertIn('keeps running without a model', self.app.sidebar.error[0].value)
        self.assertEqual(self.metrics()['Features'], '644')
        self.assertTrue(any('No model loaded' in i.value for i in self.app.info))

    @unittest.skipUnless(REAL_CHECKPOINT and Path(REAL_CHECKPOINT).expanduser().is_file(),
                         'Set POKERBOT_CHECKPOINT to a real best.pt to run this test')
    def test_real_checkpoint_from_environment(self):
        os.environ['POKERBOT_CHECKPOINT'] = REAL_CHECKPOINT
        self.app.run()
        self.assertFalse(self.app.exception)
        self.assertFalse(self.app.sidebar.error)
        _, info = core.load_model(REAL_CHECKPOINT)
        self.assertEqual(self.metrics()['Features'], str(info['features']))
        self.assertEqual(self.metrics()['Seat slots'], str(info['max_players']))
        self.assertEqual(len(self.app.get('plotly_chart')), 3)


if __name__ == '__main__':
    unittest.main()
