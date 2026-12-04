"""Grouped forward and backward wrapper feature selection.

The model receives 21 dataframe columns, but those columns represent the 17
agreed conceptual features. Derived U.S.-party flags and circuit codes stay in
the same selection group as the raw feature from which they were derived.
"""

from collections.abc import Callable, Mapping, Sequence
from dataclasses import dataclass
from typing import Literal, TypeAlias

import numpy as np
import pandas as pd
from sklearn.base import BaseEstimator, clone
from sklearn.compose import ColumnTransformer
from sklearn.metrics import roc_auc_score
from sklearn.pipeline import Pipeline
from sklearn.preprocessing import OneHotEncoder, OrdinalEncoder, StandardScaler

from . import config


ScoreMethod: TypeAlias = Literal["auto", "predict_proba", "decision_function"]
PreprocessorFactory: TypeAlias = Callable[[Sequence[str]], ColumnTransformer]


FEATURE_GROUPS: dict[str, tuple[str, ...]] = {
    "term": ("term",),
    "naturalCourt": ("naturalCourt",),
    "petitioner": ("petitioner", "petitioner_is_us"),
    "respondent": ("respondent", "respondent_is_us"),
    "jurisdiction": ("jurisdiction",),
    "adminAction": ("adminAction",),
    "threeJudgeFdc": ("threeJudgeFdc",),
    "caseOrigin": ("caseOrigin", "caseOriginCircuit"),
    "caseSource": ("caseSource", "caseSourceCircuit"),
    "lcDisagreement": ("lcDisagreement",),
    "certReason": ("certReason",),
    "lcDisposition": ("lcDisposition",),
    "lcDispositionDirection": ("lcDispositionDirection",),
    "issue": ("issue",),
    "issueArea": ("issueArea",),
    "dateArgument": ("argument_month",),
    "dateRearg": ("was_reargued",),
}


@dataclass(frozen=True)
class WrapperSelectionResult:
    """Best subset and the chosen subset at every step of a wrapper search."""

    direction: str
    best_groups: tuple[str, ...]
    best_columns: tuple[str, ...]
    best_score: float
    history: pd.DataFrame


def validate_feature_groups(
    feature_groups: Mapping[str, Sequence[str]] = FEATURE_GROUPS,
) -> None:
    """Verify that the groups cover every configured model column exactly once."""
    grouped_columns = [column for columns in feature_groups.values() for column in columns]
    duplicates = sorted(
        {column for column in grouped_columns if grouped_columns.count(column) > 1}
    )
    missing = sorted(set(config.FEATURE_COLUMNS) - set(grouped_columns))
    extra = sorted(set(grouped_columns) - set(config.FEATURE_COLUMNS))
    if len(feature_groups) != 17 or duplicates or missing or extra:
        raise ValueError(
            "Feature groups must contain the 17 agreed features and cover every "
            f"configured column exactly once; duplicates={duplicates}, "
            f"missing={missing}, extra={extra}"
        )


def columns_for_groups(
    groups: Sequence[str],
    feature_groups: Mapping[str, Sequence[str]] = FEATURE_GROUPS,
) -> tuple[str, ...]:
    """Expand conceptual feature-group names into dataframe column names."""
    unknown = sorted(set(groups) - set(feature_groups))
    if unknown:
        raise KeyError(f"Unknown feature groups: {unknown}")
    return tuple(column for group in groups for column in feature_groups[group])


def _selected_feature_types(columns: Sequence[str]) -> tuple[list[str], list[str]]:
    categorical_pool = list(
        config.CATEGORICAL_FEATURES + config.DERIVED_CATEGORICAL_FEATURES
    )
    numeric_pool = list(config.NUMERIC_FEATURES + config.DERIVED_NUMERIC_FEATURES)
    selected = set(columns)
    categorical = [column for column in categorical_pool if column in selected]
    numeric = [column for column in numeric_pool if column in selected]
    unknown = sorted(selected - set(categorical_pool) - set(numeric_pool))
    if unknown:
        raise KeyError(f"Columns are not configured as categorical or numeric: {unknown}")
    if not categorical and not numeric:
        raise ValueError("At least one feature column is required")
    return categorical, numeric


def make_selected_onehot_preprocessor(columns: Sequence[str]) -> ColumnTransformer:
    """Build the project one-hot preprocessor for only ``columns``."""
    categorical, numeric = _selected_feature_types(columns)

    transformers = []
    if categorical:
        transformers.append(
            (
                "categorical",
                OneHotEncoder(
                    handle_unknown="infrequent_if_exist",
                    min_frequency=config.RARE_CATEGORY_THRESHOLD,
                    sparse_output=False,
                ),
                categorical,
            )
        )
    if numeric:
        transformers.append(("numeric", StandardScaler(), numeric))

    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


def make_selected_ordinal_preprocessor(columns: Sequence[str]) -> ColumnTransformer:
    """Build the project ordinal/tree preprocessor for only ``columns``."""
    categorical, numeric = _selected_feature_types(columns)
    transformers = []
    if categorical:
        transformers.append(
            (
                "categorical",
                OrdinalEncoder(
                    handle_unknown="use_encoded_value",
                    unknown_value=-2,
                    min_frequency=config.RARE_CATEGORY_THRESHOLD,
                ),
                categorical,
            )
        )
    if numeric:
        transformers.append(("numeric", "passthrough", numeric))
    return ColumnTransformer(
        transformers=transformers,
        remainder="drop",
        verbose_feature_names_out=True,
    )


# Backward-compatible name for the original one-hot-only implementation.
make_selected_preprocessor = make_selected_onehot_preprocessor


@dataclass(frozen=True)
class ModelSpec:
    """Everything the wrapper needs to add another model family."""

    name: str
    estimator: BaseEstimator
    preprocessor_factory: PreprocessorFactory
    score_method: ScoreMethod = "auto"
    log_params: Mapping[str, object] | None = None
    prediction_threshold: float | None = None


def make_selected_pipeline(
    model: BaseEstimator,
    groups: Sequence[str],
    preprocessor_factory: PreprocessorFactory = make_selected_onehot_preprocessor,
) -> Pipeline:
    """Create an unfitted model pipeline for a selected conceptual subset."""
    columns = columns_for_groups(groups)
    return Pipeline(
        [("prep", preprocessor_factory(columns)), ("model", clone(model))]
    )


def _prepare_column_matrices(
    X_train: pd.DataFrame,
    X_val: pd.DataFrame,
    feature_groups: Mapping[str, Sequence[str]],
    preprocessor_factory: PreprocessorFactory,
) -> tuple[dict[str, np.ndarray], dict[str, np.ndarray]]:
    """Fit each column transform once while preserving final-pipeline column order."""
    required = set(columns_for_groups(tuple(feature_groups), feature_groups))
    missing_train = sorted(required - set(X_train.columns))
    missing_val = sorted(required - set(X_val.columns))
    if missing_train or missing_val:
        raise KeyError(
            f"Missing feature columns; train={missing_train}, validation={missing_val}"
        )

    train_matrices: dict[str, np.ndarray] = {}
    val_matrices: dict[str, np.ndarray] = {}
    for column in columns_for_groups(tuple(feature_groups), feature_groups):
        preprocessor = preprocessor_factory([column])
        train_matrices[column] = np.asarray(preprocessor.fit_transform(X_train))
        val_matrices[column] = np.asarray(preprocessor.transform(X_val))
    return train_matrices, val_matrices


def model_scores(
    model: BaseEstimator,
    X: np.ndarray,
    method: ScoreMethod = "auto",
) -> np.ndarray:
    """Return continuous positive-class scores for ROC AUC."""
    if method in {"auto", "predict_proba"} and hasattr(model, "predict_proba"):
        return model.predict_proba(X)[:, 1]
    if method in {"auto", "decision_function"} and hasattr(model, "decision_function"):
        return model.decision_function(X)
    raise TypeError(
        f"The model does not support score method {method!r}; use predict_proba "
        "or decision_function"
    )


def sequential_wrapper_selection(
    model: BaseEstimator,
    X_train: pd.DataFrame,
    y_train: pd.Series,
    X_val: pd.DataFrame,
    y_val: pd.Series,
    *,
    direction: str,
    feature_groups: Mapping[str, Sequence[str]] = FEATURE_GROUPS,
    preprocessor_factory: PreprocessorFactory = make_selected_onehot_preprocessor,
    score_method: ScoreMethod = "auto",
    min_groups: int = 1,
    max_groups: int | None = None,
    verbose: bool = False,
) -> WrapperSelectionResult:
    """Run a complete greedy forward or backward path using validation ROC AUC.

    Hyperparameters remain fixed while feature subsets are compared. The test
    terms must not be passed to this function. Every step chooses the strongest
    candidate subset of the next size, and the returned best subset is the
    highest-scoring point anywhere on the resulting path.
    """
    if direction not in {"forward", "backward"}:
        raise ValueError("direction must be 'forward' or 'backward'")
    if y_train.nunique() != 2 or y_val.nunique() != 2:
        raise ValueError("Training and validation targets must both contain two classes")

    validate_feature_groups(feature_groups)
    ordered_groups = tuple(feature_groups)
    max_groups = len(ordered_groups) if max_groups is None else max_groups
    if not 1 <= min_groups <= max_groups <= len(ordered_groups):
        raise ValueError("Require 1 <= min_groups <= max_groups <= number of groups")

    train_matrices, val_matrices = _prepare_column_matrices(
        X_train, X_val, feature_groups, preprocessor_factory
    )
    score_cache: dict[tuple[str, ...], float] = {}

    def score(groups: Sequence[str]) -> float:
        key = tuple(group for group in ordered_groups if group in groups)
        if key not in score_cache:
            selected_columns = columns_for_groups(key, feature_groups)
            categorical, numeric = _selected_feature_types(selected_columns)
            transformed_order = categorical + numeric
            train_array = np.hstack(
                [train_matrices[column] for column in transformed_order]
            )
            val_array = np.hstack(
                [val_matrices[column] for column in transformed_order]
            )
            fitted = clone(model).fit(train_array, y_train)
            score_cache[key] = float(
                roc_auc_score(y_val, model_scores(fitted, val_array, score_method))
            )
        return score_cache[key]

    rows: list[dict[str, object]] = []
    if direction == "forward":
        current: tuple[str, ...] = ()
        step = 0
        while len(current) < max_groups:
            candidates = [
                tuple(group for group in ordered_groups if group in (*current, addition))
                for addition in ordered_groups
                if addition not in current
            ]
            chosen = max(candidates, key=lambda groups: (score(groups), groups))
            changed = next(group for group in chosen if group not in current)
            current = chosen
            step += 1
            rows.append(
                {
                    "step": step,
                    "action": "add",
                    "changed_group": changed,
                    "n_groups": len(current),
                    "val_roc_auc": score(current),
                    "groups": current,
                }
            )
            if verbose:
                print(
                    f"forward {step:>2}: add {changed:<23} "
                    f"groups={len(current):>2} val ROC AUC={score(current):.4f}",
                    flush=True,
                )
    else:
        current = ordered_groups
        rows.append(
            {
                "step": 0,
                "action": "start",
                "changed_group": None,
                "n_groups": len(current),
                "val_roc_auc": score(current),
                "groups": current,
            }
        )
        if verbose:
            print(
                f"backward  0: start{'':<22} groups={len(current):>2} "
                f"val ROC AUC={score(current):.4f}",
                flush=True,
            )
        step = 0
        while len(current) > min_groups:
            candidates = [
                tuple(group for group in current if group != removal)
                for removal in current
            ]
            chosen = max(candidates, key=lambda groups: (score(groups), groups))
            changed = next(group for group in current if group not in chosen)
            current = chosen
            step += 1
            rows.append(
                {
                    "step": step,
                    "action": "remove",
                    "changed_group": changed,
                    "n_groups": len(current),
                    "val_roc_auc": score(current),
                    "groups": current,
                }
            )
            if verbose:
                print(
                    f"backward {step:>2}: remove {changed:<20} "
                    f"groups={len(current):>2} val ROC AUC={score(current):.4f}",
                    flush=True,
                )

    history = pd.DataFrame(rows)
    best_row = max(
        rows,
        key=lambda row: (float(row["val_roc_auc"]), -int(row["n_groups"])),
    )
    best_groups = tuple(best_row["groups"])
    return WrapperSelectionResult(
        direction=direction,
        best_groups=best_groups,
        best_columns=columns_for_groups(best_groups, feature_groups),
        best_score=float(best_row["val_roc_auc"]),
        history=history,
    )
