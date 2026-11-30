import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest


class DashboardTests(unittest.TestCase):
    def test_slider_updates_both_models(self):
        app = Path(__file__).resolve().parents[1] / "app.py"
        with patch.object(st, "vega_lite_chart", wraps=st.vega_lite_chart) as chart:
            page = AppTest.from_file(str(app), default_timeout=45).run()
        self.assertFalse(page.exception)
        self.assertFalse(page.error)
        self.assertEqual(page.title[0].value, "WDBC Classification Lab")
        chart.assert_called_once()
        measurements, spec = chart.call_args.args
        self.assertEqual(measurements["diagnosis"].value_counts().to_dict(), {
            "Benign (B)": 357, "Malignant (M)": 212,
        })
        self.assertEqual(measurements.set_index("id").loc[842302].tolist(), [17.99, 10.38, "Malignant (M)"])
        self.assertEqual(spec["encoding"]["x"]["field"], "radius_mean")
        self.assertEqual(spec["encoding"]["y"]["field"], "texture_mean")
        self.assertEqual(page.slider[0].value, 0.5)
        self.assertEqual(len(page.metric), 4)

        page.slider[0].set_value(0.0).run()
        self.assertFalse(page.exception)
        self.assertEqual([int(m.value) for m in page.metric], [0, 72, 0, 72])

        page.slider[0].set_value(0.7).run()
        self.assertFalse(page.exception)
        self.assertGreater(int(page.metric[0].value), 0)
        self.assertGreater(int(page.metric[2].value), 0)
