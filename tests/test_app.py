import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from app import feature_definition, feature_full_label


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.app = Path(__file__).resolve().parents[1] / "app.py"

    def test_feature_labels_are_full_and_have_definitions(self):
        self.assertEqual(feature_full_label("radius_mean"), "Radius (Mean)")
        self.assertEqual(feature_full_label("concave_points_worst"), "Concave points (Worst)")
        self.assertEqual(feature_full_label("radius_se"), "Radius (Standard Error)")
        definition = feature_definition("area_se")
        self.assertIn("Area enclosed", definition)
        self.assertIn("standard error", definition)

    def test_feature_selection_retrains_both_models(self):
        page = AppTest.from_file(str(self.app), default_timeout=45).run()
        self.assertFalse(page.exception)
        self.assertEqual(page.table[0].value.shape, (4, 2))

    def test_threshold_updates_scores_and_both_confusion_matrices(self):
        page = AppTest.from_file(str(self.app), default_timeout=45).run()
        initial_scores = page.table[0].value
        self.assertFalse(page.exception)

        page.slider[0].set_value(0.70).run()
        self.assertFalse(page.exception)
        self.assertEqual(page.table[1].value.iloc[1, 0], "1 · FN")
        self.assertEqual(page.table[2].value.iloc[1, 0], "6 · FN")

        page.slider[0].set_value(0.30).run()
        self.assertFalse(page.exception)
        scores = page.table[0].value
        self.assertEqual(scores.at["Sensitivity (M)", "Logistic regression"], "97.6%")
        self.assertEqual(scores.at["Specificity (B)", "Logistic regression"], "95.8% (↓ 4.2 pp)")
        self.assertEqual(scores.at["Specificity (B)", "Random forest"], "91.7% (↓ 5.6 pp)")
        self.assertEqual(scores.at["F1-score (M)", "Random forest"], "0.921 (↑ 0.008)")
        self.assertTrue(scores.loc["ROC-AUC"].equals(initial_scores.loc["ROC-AUC"]))
        self.assertEqual(page.table[1].value.iloc[1, 0], "1 · FN")
        self.assertEqual(page.table[1].value.iloc[0, 1], "3 · FP")
        self.assertEqual(page.table[2].value.iloc[1, 0], "1 · FN")
        self.assertEqual(page.table[2].value.iloc[0, 1], "6 · FP")

        page.slider[0].set_value(0.50).run()
        self.assertFalse(page.exception)
        self.assertTrue(page.table[0].value.equals(initial_scores))

    def test_measurement_scatter_plot_and_threshold_control(self):
        with patch.object(st, "plotly_chart", wraps=st.plotly_chart) as charts:
            page = AppTest.from_file(str(self.app), default_timeout=45).run()

        self.assertFalse(page.exception)
        self.assertFalse(page.error)
        self.assertEqual(page.title[0].value, "WDBC Classification Lab")
        self.assertEqual(page.slider[0].value, 0.5)
        self.assertEqual(charts.call_count, 5)

        for figure in (charts.call_args_list[2].args[0], charts.call_args_list[3].args[0]):
            self.assertEqual(len(figure.data[0].y), 30)
        figure = charts.call_args_list[4].args[0]
        self.assertEqual(figure.layout.xaxis.title.text, "Mean radius")
        self.assertEqual(figure.layout.yaxis.title.text, "Mean texture")
        self.assertEqual(figure.layout.legend.title.text, "Recorded diagnosis")
        self.assertEqual(sum(len(trace.x) for trace in figure.data), 569)
        self.assertEqual(
            {trace.name for trace in figure.data},
            {"Benign (B)", "Malignant (M)"},
        )
        sample_ids = {
            str(row[0])
            for trace in figure.data
            for row in trace.customdata
        }
        self.assertIn("842302", sample_ids)

        self.assertEqual([selectbox.value for selectbox in page.selectbox], ["radius_mean", "texture_mean"])
        with patch.object(st, "plotly_chart", wraps=st.plotly_chart) as updated_charts:
            page.selectbox[1].set_value("area_mean").run()
            page.selectbox[0].set_value("radius_worst").run()
            changed_figure = updated_charts.call_args_list[-1].args[0]
        self.assertFalse(page.exception)
        self.assertEqual(page.selectbox[1].value, "area_mean")
        self.assertEqual(changed_figure.layout.xaxis.title.text, "Worst radius")
        self.assertEqual(changed_figure.layout.yaxis.title.text, "Mean area")

        page.slider[0].set_value(0.0).run()
        self.assertFalse(page.exception)
        self.assertEqual(page.table[1].value.iloc[1, 0], "0 · FN")
        self.assertEqual(page.table[2].value.iloc[1, 0], "0 · FN")

    def test_roc_charts_track_threshold_and_csv_export(self):
        with (
            patch.object(st, "plotly_chart", wraps=st.plotly_chart) as charts,
            patch.object(st, "download_button", wraps=st.download_button) as download,
        ):
            page = AppTest.from_file(str(self.app), default_timeout=45).run()
            initial_csv = download.call_args.kwargs["data"].decode("utf-8")
            page.slider[0].set_value(0.7).run()
            updated_csv = download.call_args.kwargs["data"].decode("utf-8")

        self.assertFalse(page.exception)
        self.assertEqual(charts.call_count, 10)
        for initial, updated in zip(charts.call_args_list[:2], charts.call_args_list[5:7]):
            initial_figure = initial.args[0]
            updated_figure = updated.args[0]
            self.assertEqual(initial_figure.data[0].x.tolist(), updated_figure.data[0].x.tolist())
            self.assertEqual(initial_figure.data[0].y.tolist(), updated_figure.data[0].y.tolist())
            self.assertIn("AUC =", initial_figure.data[0].name)
            self.assertEqual(initial_figure.data[1].name, "Random classifier")
            self.assertEqual(initial_figure.data[1].line.dash, "dash")
            self.assertEqual(initial_figure.layout.paper_bgcolor, "white")
            self.assertEqual(initial_figure.layout.xaxis.title.text, "False-positive rate (1 − specificity)")
            self.assertEqual(initial_figure.layout.xaxis.range, (-0.05, 1.05))
            self.assertEqual(initial_figure.layout.xaxis.autorange, False)
            self.assertEqual(initial_figure.layout.yaxis.range, (-0.05, 1.05))
            self.assertEqual(initial_figure.layout.yaxis.autorange, False)
            self.assertEqual(initial_figure.layout.xaxis.tick0, 0)
            self.assertEqual(initial_figure.layout.yaxis.dtick, 0.2)
            self.assertIsNone(initial_figure.layout.yaxis.scaleanchor)
            self.assertEqual(initial_figure.data[3].customdata[0][0], 0.5)
            self.assertEqual(updated_figure.data[3].customdata[0][0], 0.7)
            self.assertAlmostEqual(initial_figure.data[2].x[-1], initial_figure.data[3].x[0])
            self.assertEqual(initial_figure.data[2].y[-1], initial_figure.data[3].y[0])
            self.assertAlmostEqual(updated_figure.data[2].x[-1], updated_figure.data[3].x[0])
            self.assertEqual(updated_figure.data[2].y[-1], updated_figure.data[3].y[0])
        for initial, updated in zip(charts.call_args_list[2:4], charts.call_args_list[7:9]):
            self.assertEqual(tuple(initial.args[0].data[0].x), tuple(updated.args[0].data[0].x))
            self.assertEqual(initial.args[0].data[0].y, updated.args[0].data[0].y)

        self.assertEqual(download.call_count, 2)
        self.assertEqual(download.call_args.args[0], "Download results as CSV")
        self.assertEqual(download.call_args.kwargs["mime"], "text/csv")
        self.assertIn("Model,Selected features,Threshold,Sensitivity (M),Specificity (B),F1 (M),ROC-AUC,TN,FP,FN,TP", initial_csv)
        self.assertIn("Logistic regression,30,0.5,", initial_csv)
        self.assertIn("Logistic regression,30,0.7,", updated_csv)
