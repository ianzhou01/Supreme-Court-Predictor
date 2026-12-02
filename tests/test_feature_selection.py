"""Tests for grouped forward and backward wrapper feature selection."""

import unittest

import pandas as pd
from sklearn.ensemble import RandomForestClassifier
from sklearn.linear_model import LogisticRegression
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.tree import DecisionTreeClassifier

from src import config
from src.feature_selection import (
    FEATURE_GROUPS,
    columns_for_groups,
    make_selected_pipeline,
    make_selected_ordinal_preprocessor,
    sequential_wrapper_selection,
    validate_feature_groups,
)
from src.preprocess import make_ordinal_preprocessor


class FeatureGroupTests(unittest.TestCase):
    def test_groups_cover_configured_columns_exactly_once(self) -> None:
        validate_feature_groups()
        columns = columns_for_groups(tuple(FEATURE_GROUPS))
        self.assertEqual(len(FEATURE_GROUPS), 17)
        self.assertCountEqual(columns, config.FEATURE_COLUMNS)
        self.assertEqual(len(columns), len(set(columns)))

    def test_derived_columns_stay_with_their_source_group(self) -> None:
        self.assertEqual(
            FEATURE_GROUPS["petitioner"], ("petitioner", "petitioner_is_us")
        )
        self.assertEqual(
            FEATURE_GROUPS["caseSource"], ("caseSource", "caseSourceCircuit")
        )


class WrapperSelectionTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls) -> None:
        rows = 60
        frame = pd.DataFrame(
            {
                column: [index % 3 for index in range(rows)]
                for column in config.FEATURE_COLUMNS
            }
        )
        frame["term"] = range(rows)
        # Make one conceptual group strongly predictive and the rest noise.
        target = pd.Series([index % 2 for index in range(rows)], dtype=int)
        frame["lcDisagreement"] = target
        cls.X_train, cls.X_val = frame.iloc[:40], frame.iloc[40:]
        cls.y_train, cls.y_val = target.iloc[:40], target.iloc[40:]
        cls.model = LogisticRegression(max_iter=1000, random_state=42)

    def test_forward_selection_finds_predictive_group(self) -> None:
        result = sequential_wrapper_selection(
            self.model,
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            direction="forward",
            max_groups=3,
        )
        self.assertIn("lcDisagreement", result.best_groups)
        self.assertEqual(result.best_score, 1.0)
        self.assertEqual(result.history["n_groups"].tolist(), [1, 2, 3])

    def test_backward_selection_traces_every_subset_size(self) -> None:
        result = sequential_wrapper_selection(
            self.model,
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            direction="backward",
            min_groups=15,
        )
        self.assertIn("lcDisagreement", result.best_groups)
        self.assertEqual(result.history["n_groups"].tolist(), [17, 16, 15])
        pipeline = make_selected_pipeline(self.model, result.best_groups)
        pipeline.fit(self.X_train, self.y_train)
        self.assertEqual(len(pipeline.predict(self.X_val)), len(self.X_val))

    def test_ordinal_preprocessor_supports_tree_models(self) -> None:
        result = sequential_wrapper_selection(
            DecisionTreeClassifier(max_depth=2, random_state=42),
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            direction="backward",
            min_groups=16,
            preprocessor_factory=make_selected_ordinal_preprocessor,
            score_method="predict_proba",
        )
        self.assertEqual(result.history["n_groups"].tolist(), [17, 16])

    def test_wrapper_score_matches_final_tree_pipeline_column_order(self) -> None:
        model = RandomForestClassifier(
            n_estimators=20,
            max_depth=3,
            max_features=0.2,
            random_state=42,
        )
        result = sequential_wrapper_selection(
            model,
            self.X_train,
            self.y_train,
            self.X_val,
            self.y_val,
            direction="backward",
            min_groups=17,
            preprocessor_factory=make_selected_ordinal_preprocessor,
            score_method="predict_proba",
        )
        pipeline = Pipeline(
            [("prep", make_ordinal_preprocessor()), ("model", model)]
        )
        pipeline.fit(self.X_train, self.y_train)
        final_score = roc_auc_score(
            self.y_val,
            pipeline.predict_proba(self.X_val)[:, 1],
        )
        self.assertAlmostEqual(result.best_score, final_score)

    def test_invalid_direction_is_rejected(self) -> None:
        with self.assertRaisesRegex(ValueError, "direction"):
            sequential_wrapper_selection(
                self.model,
                self.X_train,
                self.y_train,
                self.X_val,
                self.y_val,
                direction="sideways",
            )


if __name__ == "__main__":
    unittest.main()
