"""Streamlit AppTest smoke run of app/streamlit_app.py.

Kept in a file that sorts after the other tests: Streamlit leaves native worker
threads behind, which makes later fork()-based tests emit deadlock warnings.
"""

from tempfile import TemporaryDirectory
import unittest

from test_app_core import ROOT, random_checkpoint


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
        self.assertIn('644 features', ''.join(m.value for m in self.app.markdown))
        self.assertTrue(any('No model loaded' in i.value for i in self.app.info))

    def test_runs_with_a_model_and_plays_a_move(self):
        with TemporaryDirectory() as directory:
            self.app.run()
            self.app.sidebar.text_input[0].set_value(str(random_checkpoint(directory))).run()
            self.assertFalse(self.app.exception)
            self.assertEqual(len(self.app.get('vega_lite_chart')), 2)
            call = next(b for b in self.app.button if b.label in ('Check', 'Call'))
            call.click().run()
            self.assertFalse(self.app.exception)


if __name__ == '__main__':
    unittest.main()
