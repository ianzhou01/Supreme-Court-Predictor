"""Tests for the shared ROC curve and confusion matrix chart."""

import unittest

import matplotlib

matplotlib.use("Agg")  # draw without opening a window

import matplotlib.pyplot as plt  # noqa: E402

from src.plots import plot_roc_and_confusion  # noqa: E402


class PlotTests(unittest.TestCase):
    def tearDown(self) -> None:
        plt.close("all")

    def test_draws_roc_curve_and_confusion_counts(self) -> None:
        y_true = [1, 1, 0, 0, 1]
        y_score = [0.9, 0.7, 0.4, 0.6, 0.2]
        y_pred = [1, 1, 0, 1, 0]

        fig = plot_roc_and_confusion(y_true, y_score, y_pred, "test model")
        roc_ax, matrix_ax = fig.axes[:2]

        self.assertIn("ROC AUC", roc_ax.get_legend().get_texts()[0].get_text())
        # counts in reading order: tn, fp, fn, tp
        self.assertEqual([t.get_text() for t in matrix_ax.texts], ["1", "1", "1", "2"])

    def test_accepts_svm_style_scores(self) -> None:
        # decision_function scores can be negative; the ROC curve only needs their order
        fig = plot_roc_and_confusion([1, 0, 1, 0], [1.5, -0.3, 0.2, -2.0], [1, 0, 1, 0], "svm")
        self.assertEqual(len(fig.axes), 2)


if __name__ == "__main__":
    unittest.main()
