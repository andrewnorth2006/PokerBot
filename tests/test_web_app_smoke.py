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

from test_app_core import (HEADS_UP, HU_SPOT, HUMAN_RUN, REAL_CHECKPOINT, ROBOT_FULL, ROOT, SPOT, Path, core,
                           human_like_run, play_hands, random_checkpoint)
from pokerbot.encoding.config import EncodingConfig  # noqa: E402  (after test_app_core sets sys.path)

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

    def custom_path(self, path):
        """Pick 'Custom path or upload' and type a checkpoint path."""
        self.app.sidebar.radio[0].set_value(core.CUSTOM_CHOICE).run()
        self.app.sidebar.text_input[0].set_value(str(path)).run()

    def metrics(self):
        return {m.label: m.value for m in self.app.metric}

    def test_runs_without_a_model(self):
        self.app.run()
        self.app.sidebar.radio[0].set_value(core.NO_MODEL_CHOICE).run()
        self.assertFalse(self.app.exception)
        self.assertIn('644', [m.value for m in self.app.metric])
        self.assertTrue(any('No model loaded' in i.value for i in self.app.info))

    def test_runs_with_a_model_and_plays_a_move(self):
        with TemporaryDirectory() as directory:
            self.app.run()
            self.custom_path(random_checkpoint(directory))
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
            self.custom_path(path)
            self.assertFalse(self.app.exception)
            label = self.app.sidebar.success[0].value
            self.assertIn('hu.pt: heads-up (2 players), history 20, 444 features, encoding v2', label)
            self.assertIn('best epoch 4, validation loss 0.250', label)
            self.assertNotIn('accuracy', label)
            self.assertTrue(any(f'Path: {path}. Heads-up model' in c.value for c in self.app.sidebar.caption))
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
            self.custom_path(Path(directory) / 'missing.pt')
        self.assertFalse(self.app.exception)
        self.assertIn('Checkpoint not found', self.app.sidebar.error[0].value)
        self.assertIn('keeps running without a model', self.app.sidebar.error[0].value)
        self.assertEqual(self.metrics()['Features'], '644')
        self.assertTrue(any('No model loaded' in i.value for i in self.app.info))

    @unittest.skipUnless(ROBOT_FULL.is_file(), 'The full robot checkpoint is not in this checkout')
    def test_picker_defaults_to_robot_full(self):
        self.app.run()
        self.assertFalse(self.app.exception)
        radio = self.app.sidebar.radio[0]
        self.assertEqual(radio.value, 'Robot full')
        self.assertIn('Robot full (best.pt): heads-up (2 players), history 20, 444 features',
                      self.app.sidebar.success[0].value)
        captions = ' '.join(c.value for c in self.app.sidebar.caption)
        self.assertIn('Test accuracy 73.24% on 80,169,555 decisions (best epoch 20', captions)
        self.assertFalse(self.app.sidebar.warning)
        self.assertEqual(self.metrics()['Seat slots'], '2')
        self.assertEqual(len(self.app.get('plotly_chart')), 3)
        self.assertFalse(self.app.sidebar.text_input)  # the custom path box appears only for a custom choice
        call = next(b for b in self.app.button if b.label in ('Check', 'Call'))
        call.click().run()
        self.assertFalse(self.app.exception)

    def test_missing_known_checkpoints_get_a_note_and_are_not_offered(self):
        with TemporaryDirectory() as directory:
            self.enterContext(mock.patch.object(core, 'REPO_ROOT', Path(directory)))
            self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.sidebar.radio[0].options, [core.CUSTOM_CHOICE, core.NO_MODEL_CHOICE])
        self.assertEqual(self.app.sidebar.radio[0].value, core.NO_MODEL_CHOICE)
        notes = [c.value for c in self.app.sidebar.caption]
        human = next(n for n in notes if n.startswith('Human full ('))
        self.assertIn('best.pt is not in git', human)
        self.assertIn('POKERBOT_CHECKPOINT', human)
        self.assertEqual(sum(n.startswith('Robot ') for n in notes), 2)

    def test_human_entry_reads_its_shape_from_the_checkpoint(self):
        """A best.pt placed at the human run path is offered; seats and width come from its own config."""
        for config, label in ((core.DEFAULT_CONFIG, 'up to 10 players, history 20, 644 features'),
                              (EncodingConfig(max_players=3, history_length=4), 'up to 3 players, history 4, 277 features')):
            with self.subTest(label=label), TemporaryDirectory() as directory:
                root = Path(directory)
                run_dir = root / 'data/training' / HUMAN_RUN
                run_dir.mkdir(parents=True)
                random_checkpoint(run_dir, config, 'best.pt', epoch=19)
                with mock.patch.object(core, 'REPO_ROOT', root):
                    self.app = self.app.__class__.from_file(str(ROOT / 'app' / 'streamlit_app.py'), default_timeout=60)
                    self.app.run()
                    self.assertNotIn('Human full', ' '.join(c.value for c in self.app.sidebar.caption))
                    self.app.sidebar.radio[0].set_value('Human full').run()
                self.assertFalse(self.app.exception)
                self.assertIn(f'Human full (best.pt): {label}', self.app.sidebar.success[0].value)
                self.assertEqual(self.metrics()['Seat slots'], str(config.max_players))
                self.assertEqual(self.metrics()['Features'], str(config.feature_count))

    def test_environment_path_selects_a_known_model(self):
        with TemporaryDirectory() as directory:
            root = Path(directory)
            pilot = root / 'data/training/robot-pilot/best.pt'
            pilot.parent.mkdir(parents=True)
            random_checkpoint(pilot.parent, HEADS_UP, 'best.pt')
            self.enterContext(mock.patch.object(core, 'REPO_ROOT', root))
            os.environ['POKERBOT_CHECKPOINT'] = str(pilot)
            self.app.run()
        self.assertFalse(self.app.exception)
        self.assertEqual(self.app.sidebar.radio[0].value, 'Robot pilot')
        self.assertIn('Robot pilot (best.pt): heads-up', self.app.sidebar.success[0].value)

    def test_human_like_model_warns_about_fold_and_flags_ten_seats(self):
        with TemporaryDirectory() as directory:
            path = human_like_run(directory)
            self.app.run()
            self.custom_path(path)
            self.assertFalse(self.app.exception)
            self.assertIn('up to 10 players, history 20, 644 features', self.app.sidebar.success[0].value)
            warning = self.app.sidebar.warning[0].value
            self.assertIn('never had fold as a training label', warning)
            self.assertIn('train 0, validation 0, test 0', warning)
            captions = ' '.join(c.value for c in self.app.caption)
            self.assertIn(f'Test accuracy 79.19% on 1,672,022 decisions (best epoch 19, from {HUMAN_RUN}',
                          ' '.join(c.value for c in self.app.sidebar.caption))
            self.assertIn('had no fold examples in training, so ignore the fold bar', captions)
            self.assertIn('10-seat model is playing outside most of its training', captions)
            self.assertIn('so ignore its fold probability', captions)
            call = next(b for b in self.app.button if b.label in ('Check', 'Call'))
            call.click().run()
            self.assertFalse(self.app.exception)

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
