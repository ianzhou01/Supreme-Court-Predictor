"""Run grouped forward/backward selection for the existing LR and linear SVM."""

import argparse
import sys
from pathlib import Path

import pandas as pd
from sklearn.linear_model import LogisticRegression
from sklearn.svm import LinearSVC


REPO_ROOT = Path(__file__).resolve().parents[2]
sys.path.insert(0, str(REPO_ROOT))

from src import config  # noqa: E402
from src.data import add_circuit_features, handle_missing, load_data  # noqa: E402
from src.evaluate import evaluate  # noqa: E402
from src.feature_selection import (  # noqa: E402
    ModelSpec,
    make_selected_pipeline,
    make_selected_onehot_preprocessor,
    model_scores,
    sequential_wrapper_selection,
)
from src.features import add_features  # noqa: E402
from src.split import split_by_term  # noqa: E402


DATA_PATH = REPO_ROOT / "data" / "SCDB_2026_01_caseCentered_Citation.csv"
OUTPUT_PATH = REPO_ROOT / "notebooks" / "winnie" / "feature_selection_paths.csv"

MODEL_SPECS = {
    "logistic_regression": ModelSpec(
        name="logistic regression",
        estimator=LogisticRegression(
            C=0.001,
            class_weight="balanced",
            max_iter=5000,
            random_state=config.RANDOM_STATE,
        ),
        preprocessor_factory=make_selected_onehot_preprocessor,
        score_method="predict_proba",
        log_params={"C": 0.001, "class_weight": "balanced"},
    ),
    "linear_svm": ModelSpec(
        name="linear svm",
        estimator=LinearSVC(
            C=0.00003,
            class_weight="balanced",
            max_iter=20000,
            random_state=config.RANDOM_STATE,
        ),
        preprocessor_factory=make_selected_onehot_preprocessor,
        score_method="decision_function",
        log_params={"C": 0.00003, "class_weight": "balanced"},
    ),
}


def parse_args() -> argparse.Namespace:
    parser = argparse.ArgumentParser()
    parser.add_argument(
        "--directions",
        nargs="+",
        choices=("forward", "backward"),
        default=("backward", "forward"),
    )
    parser.add_argument(
        "--models", nargs="+", choices=tuple(MODEL_SPECS), default=tuple(MODEL_SPECS)
    )
    parser.add_argument("--output", type=Path, default=OUTPUT_PATH)
    return parser.parse_args()


def load_splits():
    """Load, derive, split, and clean all parts while preserving test isolation."""
    cases = add_circuit_features(add_features(load_data(DATA_PATH)))
    X_train, y_train, X_val, y_val, X_test, y_test = split_by_term(
        cases, config.FEATURE_COLUMNS
    )
    return (
        handle_missing(X_train),
        y_train,
        handle_missing(X_val),
        y_val,
        handle_missing(X_test),
        y_test,
    )


def main() -> None:
    args = parse_args()
    X_train, y_train, X_val, y_val, _X_test, _y_test = load_splits()
    rows = []
    logged_rows = []

    for model_name in args.models:
        spec = MODEL_SPECS[model_name]
        direction_runs = []
        for direction in args.directions:
            print(f"\n{model_name}: {direction} selection", flush=True)
            result = sequential_wrapper_selection(
                spec.estimator,
                X_train,
                y_train,
                X_val,
                y_val,
                direction=direction,
                preprocessor_factory=spec.preprocessor_factory,
                score_method=spec.score_method,
                verbose=True,
            )
            history = result.history.copy()
            history.insert(0, "direction", direction)
            history.insert(0, "model", model_name)
            history["groups"] = history["groups"].map(lambda value: "|".join(value))
            history["is_best"] = history["groups"].eq("|".join(result.best_groups))
            rows.append(history)

            selected_pipeline = make_selected_pipeline(
                spec.estimator,
                result.best_groups,
                spec.preprocessor_factory,
            )
            selected_pipeline.fit(X_train, y_train)
            y_pred = selected_pipeline.predict(X_val)
            y_score = model_scores(
                selected_pipeline.named_steps["model"],
                selected_pipeline.named_steps["prep"].transform(X_val),
                spec.score_method,
            )
            direction_runs.append((result, direction, y_pred, y_score))
            print(
                f"best: {result.best_score:.4f} with {len(result.best_groups)} groups\n"
                f"{list(result.best_groups)}",
                flush=True,
            )

        best_result, best_direction, best_y_pred, best_y_score = max(
            direction_runs,
            key=lambda run: (run[0].best_score, -len(run[0].best_groups)),
        )
        logged_rows.append(
            evaluate(
                f"{spec.name} wrapper",
                {
                    **dict(spec.log_params or {}),
                    "direction": best_direction,
                    "feature_groups": list(best_result.best_groups),
                    "n_groups": len(best_result.best_groups),
                },
                y_val,
                best_y_pred,
                best_y_score,
                owner="winnie",
                split="val",
            )
        )

    output = pd.concat(rows, ignore_index=True)
    args.output.parent.mkdir(parents=True, exist_ok=True)
    output.to_csv(args.output, index=False)
    print(f"\nwrote {len(output)} path rows to {args.output}")
    print(f"logged {len(logged_rows)} best-per-model rows to results/winnie.csv")


if __name__ == "__main__":
    main()
