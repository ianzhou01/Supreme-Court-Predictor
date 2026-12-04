"""Charts shared by every model notebook."""

import matplotlib.pyplot as plt
import numpy as np
from sklearn.metrics import confusion_matrix, roc_auc_score, roc_curve

BLUE = "#2a78d6"
MUTED = "#898781"


def plot_roc_and_confusion(y_true, y_score, y_pred, title, scored_on="validation terms 2016–2020"):
    """Draw a model's ROC curve and confusion matrix side by side. Returns the figure.

    y_true: the real outcomes, 0/1 (1 = petitioner wins).
    y_score: a number per case, higher = more likely a petitioner win
        (predict_proba(X)[:, 1], or decision_function(X) for SVMs). Used for the ROC curve.
    y_pred: the 0/1 predictions after the model's cutoff. Used for the confusion matrix.
    title: the model's name, shown above both charts.
    scored_on: which cases were scored, shown in the ROC chart's title.

    Call plt.show() afterwards to display it in a notebook.
    """
    y_true = np.asarray(y_true)
    false_positive_rate, true_positive_rate, _ = roc_curve(y_true, y_score)
    counts = confusion_matrix(y_true, y_pred, labels=[0, 1])

    fig, (roc_ax, matrix_ax) = plt.subplots(1, 2, figsize=(10, 4))
    roc_ax.plot(false_positive_rate, true_positive_rate, color=BLUE,
                label=f"ROC AUC {roc_auc_score(y_true, y_score):.3f}")
    roc_ax.plot([0, 1], [0, 1], color=MUTED, linewidth=1, label="baselines (0.50)")
    roc_ax.set(xlabel="false positive rate (losses called wins)",
               ylabel="true positive rate (wins caught)", title=f"ROC curve, {scored_on}")
    roc_ax.legend(loc="lower right")

    matrix_ax.imshow(counts, cmap="Blues")
    matrix_ax.grid(False)
    for row in range(2):
        for column in range(2):
            matrix_ax.text(column, row, counts[row, column], ha="center", va="center", fontsize=14,
                           color="white" if counts[row, column] > counts.max() / 2 else "black")
    matrix_ax.set(xticks=[0, 1], yticks=[0, 1], xticklabels=["loses", "wins"],
                  yticklabels=["loses", "wins"], xlabel="predicted", ylabel="actual",
                  title="Confusion matrix")

    fig.suptitle(title, x=0.01, ha="left", fontsize=13, fontweight="bold")
    fig.tight_layout()
    return fig
