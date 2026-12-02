import unittest

import pandas as pd

from wdbc import evaluate, load_dataset, train_models


class ModelTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.features, cls.target = load_dataset()
        cls.experiment = train_models(cls.features, cls.target)

    def test_source_and_class_mapping(self):
        self.assertEqual(self.features.shape, (569, 30))
        self.assertTrue(self.features.index.is_unique)
        self.assertNotIn("id", self.features.columns)
        self.assertNotIn("diagnosis", self.features.columns)
        self.assertEqual(self.target.value_counts().to_dict(), {0: 357, 1: 212})
        self.assertEqual(self.target.loc[842302], 1)  # First M in the source file.
        self.assertEqual(self.target.loc[8510426], 0)  # First B in the source file.

    def test_models_use_the_same_cases_and_reproduce_predictions(self):
        repeated = train_models(self.features, self.target)
        self.assertEqual(self.experiment.train_size, 455)
        self.assertEqual(self.experiment.truth.value_counts().to_dict(), {0: 72, 1: 42})
        self.assertEqual(len(self.experiment.scores), 2)
        self.assertEqual(set(self.experiment.feature_effects), set(self.experiment.scores))
        logistic_effects = self.experiment.feature_effects["Logistic regression"]
        forest_effects = self.experiment.feature_effects["Random forest"]
        self.assertEqual(len(logistic_effects), 30)
        self.assertEqual(len(forest_effects), 30)
        self.assertAlmostEqual(logistic_effects.abs().sum(), 1.0)
        self.assertAlmostEqual(forest_effects.sum(), 1.0)
        self.assertTrue((forest_effects >= 0).all())
        for name, scores in self.experiment.scores.items():
            self.assertTrue(scores.index.equals(self.experiment.truth.index))
            self.assertTrue(scores.between(0, 1).all())
            pd.testing.assert_series_equal(scores, repeated.scores[name])
            pd.testing.assert_series_equal(
                self.experiment.feature_effects[name],
                repeated.feature_effects[name],
            )

    def test_counts_rates_and_threshold_equality(self):
        truth = pd.Series([0, 0, 1, 1])
        scores = pd.Series([0.2, 0.6, 0.4, 0.5])
        result = evaluate(truth, scores, 0.5)
        self.assertEqual((result.tn, result.fp, result.fn, result.tp), (1, 1, 1, 1))
        self.assertEqual((result.sensitivity, result.specificity, result.f1), (0.5, 0.5, 0.5))
        self.assertEqual(result.auc, 0.5)

    def test_lower_threshold_and_auc(self):
        for scores in self.experiment.scores.values():
            low = evaluate(self.experiment.truth, scores, 0.3)
            high = evaluate(self.experiment.truth, scores, 0.7)
            self.assertLessEqual(low.fn, high.fn)
            self.assertGreaterEqual(low.fp, high.fp)
            self.assertEqual(low.auc, high.auc)
            self.assertEqual(low.tp + low.fn, 42)
            self.assertEqual(low.tn + low.fp, 72)

    def test_endpoints_include_tied_scores(self):
        truth = pd.Series([0, 1, 0, 1])
        scores = pd.Series([0.0, 0.2, 0.9, 1.0])
        low = evaluate(truth, scores, 0.0)
        high = evaluate(truth, scores, 1.0)
        self.assertEqual((low.fn, low.fp), (0, 2))
        self.assertEqual((high.fn, high.tp, high.fp), (1, 1, 0))

    def test_misaligned_rows_and_invalid_threshold_raise(self):
        scores = next(iter(self.experiment.scores.values()))
        with self.assertRaises(ValueError):
            evaluate(self.experiment.truth, scores.iloc[::-1], 0.5)
        with self.assertRaises(ValueError):
            evaluate(self.experiment.truth, scores, 1.1)

    def test_selected_features_retrain_both_models(self):
        selected = ["radius_mean", "texture_mean", "area_worst"]
        experiment = train_models(self.features, self.target, selected)

        self.assertEqual(experiment.train_size, 455)
        self.assertEqual(set(experiment.feature_effects), set(experiment.scores))
        for effects in experiment.feature_effects.values():
            self.assertEqual(list(effects.index), selected)
            self.assertAlmostEqual(effects.abs().sum(), 1.0 if list(effects.index) else 0.0)

    def test_invalid_feature_selection_raises(self):
        with self.assertRaisesRegex(ValueError, "at least one"):
            train_models(self.features, self.target, [])
        with self.assertRaisesRegex(ValueError, "Unknown features"):
            train_models(self.features, self.target, ["radius_mean", "unknown"])
