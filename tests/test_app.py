import csv
from io import StringIO
import re
import unittest
from pathlib import Path
from unittest.mock import patch

import streamlit as st
from streamlit.testing.v1 import AppTest

from app import feature_definition, feature_full_label


class DashboardTests(unittest.TestCase):
    def setUp(self):
        self.app = Path(__file__).resolve().parents[1] / "app.py"

    def app_with_all_features(self):
        page = AppTest.from_file(str(self.app), default_timeout=45).run()
        page.button[0].click().run()
        return page

    def test_feature_labels_are_full_and_have_definitions(self):
        self.assertEqual(feature_full_label("radius_mean"), "Radius (Mean)")
        self.assertEqual(feature_full_label("concave_points_worst"), "Concave points (Largest)")
        self.assertEqual(feature_full_label("radius_se"), "Radius (Standard Error)")
        definition = feature_definition("area_se")
        self.assertIn("Area enclosed", definition)
        self.assertIn("standard error", definition)

    def test_feature_selection_retrains_both_models(self):
        page = AppTest.from_file(str(self.app), default_timeout=45).run()
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state["selected_feature_names"], [])
        feature_button = next(
            button for button in page.button
            if button.key == "feature-pill-radius_mean"
        )
        self.assertIn("Radius (Mean)", feature_button.proto.help)
        self.assertIn("Mean distance from the center", feature_button.proto.help)
        del page.session_state["selected_feature_names"]
        feature_button.click().run()
        self.assertFalse(page.exception)
        self.assertEqual(page.session_state["selected_feature_names"], ["radius_mean"])
        self.assertEqual(len(page.metric), 8)

    @staticmethod
    def metric(page, label, model_index=0):
        matching = [metric for metric in page.metric if metric.label == label]
        return matching[model_index]

    @staticmethod
    def confusion_counts(page):
        matrices = [
            element.value
            for element in page.markdown
            if "grid-template-columns:repeat(2,minmax(0,1fr))" in element.value
        ]
        return [
            dict(
                (label, int(count))
                for label, count in re.findall(
                    r"<span[^>]*>(TN|FP|FN|TP)</span>\s*<span[^>]*>(\d+)</span>",
                    matrix,
                )
            )
            for matrix in matrices
        ]

    def test_threshold_updates_scores_and_both_confusion_matrices(self):
        page = self.app_with_all_features()
        self.assertFalse(page.exception)
        initial_auc = self.metric(page, "ROC-AUC").value

        page.slider[0].set_value(0.70).run()
        self.assertFalse(page.exception)
        self.assertEqual(self.confusion_counts(page)[0]["FN"], 1)
        self.assertEqual(self.confusion_counts(page)[1]["FN"], 6)

        page.slider[0].set_value(0.30).run()
        self.assertFalse(page.exception)
        self.assertEqual(self.metric(page, "Sensitivity (M)").value, "97.6%")
        self.assertEqual(self.metric(page, "Specificity (B)").delta, "↓ 4.2 pp")
        self.assertEqual(self.metric(page, "Specificity (B)", 1).delta, "↓ 5.6 pp")
        self.assertEqual(self.metric(page, "F1-score (M)", 1).value, "0.921")
        self.assertEqual(self.metric(page, "F1-score (M)", 1).delta, "↑ 0.008")
        self.assertEqual(self.metric(page, "ROC-AUC").value, initial_auc)
        matrices = self.confusion_counts(page)
        self.assertEqual(matrices[0], {"TN": 69, "FP": 3, "FN": 1, "TP": 41})
        self.assertEqual(matrices[1], {"TN": 66, "FP": 6, "FN": 1, "TP": 41})

        page.slider[0].set_value(0.50).run()
        self.assertFalse(page.exception)
        self.assertEqual(self.metric(page, "ROC-AUC").value, initial_auc)

    def test_metric_delta_arrow_icon_is_disabled(self):
        with patch.object(st, "metric", wraps=st.metric) as metric_calls:
            page = self.app_with_all_features()

        self.assertFalse(page.exception)
        self.assertEqual(metric_calls.call_count, 8)
        self.assertTrue(
            all(call.kwargs["delta_arrow"] == "off" for call in metric_calls.call_args_list)
        )

    def test_measurement_scatter_plot_and_threshold_control(self):
        with patch.object(st, "plotly_chart", wraps=st.plotly_chart) as charts:
            page = self.app_with_all_features()

        self.assertFalse(page.exception)
        self.assertFalse(page.error)
        self.assertEqual(page.title[0].value, "WDBC Classification Lab")
        self.assertEqual(page.slider[0].value, 0.5)
        self.assertEqual(charts.call_count, 5)
        self.assertEqual(page.radio[0].value, "Top 15")
        self.assertTrue(all(call.kwargs["config"] == {"displayModeBar": "hover"} for call in charts.call_args_list))

        for figure in (charts.call_args_list[2].args[0], charts.call_args_list[3].args[0]):
            self.assertEqual(len(figure.data[0].y), 15)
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
        self.assertEqual(changed_figure.layout.xaxis.title.text, "Largest radius")
        self.assertEqual(changed_figure.layout.yaxis.title.text, "Mean area")

        page.slider[0].set_value(0.0).run()
        self.assertFalse(page.exception)
        self.assertEqual(self.confusion_counts(page)[1]["FN"], 0)

    def test_feature_influence_limit_updates_both_charts(self):
        with patch.object(st, "plotly_chart", wraps=st.plotly_chart) as charts:
            page = self.app_with_all_features()
            page.radio[0].set_value("Top 10").run()

        self.assertFalse(page.exception)
        self.assertEqual(len(charts.call_args_list[-3].args[0].data[0].y), 10)
        self.assertEqual(len(charts.call_args_list[-2].args[0].data[0].y), 10)
        self.assertEqual(charts.call_args_list[-3].args[0].data[0].marker.color, "#F97316")
        self.assertEqual(charts.call_args_list[-2].args[0].data[0].marker.color, "#A855F7")
        with patch.object(st, "plotly_chart", wraps=st.plotly_chart) as all_features_charts:
            page.radio[0].set_value("All features").run()
        self.assertFalse(page.exception)
        self.assertEqual(len(all_features_charts.call_args_list[2].args[0].data[0].y), 30)
        self.assertEqual(len(all_features_charts.call_args_list[3].args[0].data[0].y), 30)

    def test_roc_charts_track_threshold_and_csv_export(self):
        with (
            patch.object(st, "plotly_chart", wraps=st.plotly_chart) as charts,
            patch.object(st, "download_button", wraps=st.download_button) as download,
        ):
            page = self.app_with_all_features()
            initial_csv = download.call_args.kwargs["data"].decode("utf-8")
            page.slider[0].set_value(0.7).run()
            updated_csv = download.call_args.kwargs["data"].decode("utf-8")

        self.assertFalse(page.exception)
        self.assertEqual(
            [call.args[0].data[0].line.color for call in charts.call_args_list[:2]],
            ["#7C3AED", "#A855F7"],
        )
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
        self.assertIn("Model,Selected features,Selected feature names,Threshold,Sensitivity (M),Specificity (B),F1 (M),ROC-AUC,TN,FP,FN,TP", initial_csv)
        initial_rows = list(csv.DictReader(StringIO(initial_csv)))
        updated_rows = list(csv.DictReader(StringIO(updated_csv)))
        self.assertEqual(initial_rows[0]["Selected features"], "30")
        self.assertEqual(len(initial_rows[0]["Selected feature names"].split("; ")), 30)
        self.assertEqual(initial_rows[0]["Threshold"], "0.5")
        self.assertEqual(updated_rows[0]["Threshold"], "0.7")

    def test_csv_exports_selected_feature_names(self):
        with patch.object(st, "download_button", wraps=st.download_button) as download:
            page = AppTest.from_file(str(self.app), default_timeout=45).run()
            for feature in ("radius_mean", "texture_mean"):
                feature_button = next(
                    button for button in page.button
                    if button.key == f"feature-pill-{feature}"
                )
                feature_button.click().run()

        self.assertFalse(page.exception)
        exported = list(csv.DictReader(StringIO(download.call_args.kwargs["data"].decode("utf-8"))))
        self.assertEqual(len(exported), 2)
        self.assertEqual(exported[0]["Selected features"], "2")
        self.assertEqual(
            exported[0]["Selected feature names"],
            "Radius (Mean); Texture (Mean)",
        )
