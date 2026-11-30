import unittest
from pathlib import Path

from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_slider_updates_both_models(self):
        app = Path(__file__).resolve().parents[1] / "app.py"
        page = AppTest.from_file(str(app), default_timeout=45).run()
        self.assertFalse(page.exception)
        self.assertFalse(page.error)
        self.assertEqual(page.slider[0].value, 0.5)
        self.assertEqual(len(page.metric), 4)

        page.slider[0].set_value(0.0).run()
        self.assertFalse(page.exception)
        self.assertEqual([int(m.value) for m in page.metric], [0, 72, 0, 72])

        page.slider[0].set_value(0.7).run()
        self.assertFalse(page.exception)
        self.assertGreater(int(page.metric[0].value), 0)
        self.assertGreater(int(page.metric[2].value), 0)
