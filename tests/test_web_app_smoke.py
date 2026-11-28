"""Plotly figures and a Streamlit AppTest smoke run of app/streamlit_app.py.

Kept in a file that sorts after the other tests: Streamlit leaves native worker
threads behind, which makes later fork()-based tests emit deadlock warnings.
"""

from tempfile import TemporaryDirectory
import unittest

from test_app_core import ROOT, SPOT, core, random_checkpoint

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


class StreamlitSmokeTests(unittest.TestCase):
    def setUp(self):
        try:
            from streamlit.testing.v1 import AppTest
        except ModuleNotFoundError:
            self.skipTest('Install requirements-app.txt to run the Streamlit smoke test')
        self.app = AppTest.from_file(str(ROOT / 'app' / 'streamlit_app.py'), default_timeout=60)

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


if __name__ == '__main__':
    unittest.main()
