"""Width and depth sweep for the Keras net, repeated over seeds.

Answers two questions the grid in yuwei_keras.ipynb could not:

1. Was 64 units a good width? That grid only ever tried 64 and 128, so "64 was best"
   was never actually shown. Here one hidden layer is swept over 8..256.
2. Does depth hurt, or was it the width? The notebook compared (64,) against (128, 64),
   which changes depth AND first-layer width at once. Here depth is climbed at a fixed
   width -- (64,), (64, 64), (64, 64, 64), (64, 64, 64, 64) -- so depth is the only
   thing moving. The two funnel shapes are kept as a secondary comparison.

Every setting is fit under 5 seeds, because the validation terms are only 305 cases
(AUC standard error about +-0.03) and the notebook's grid used a single fixed seed,
so it could not tell a real gap from an initialisation fluke.

Everything else matches the notebook exactly: same preprocessor, same term split, same
early stopping on validation AUC with best-epoch restore, dropout 0.3 / lr 3e-4 / no L2
(the notebook's winning setting) held fixed. The 3- and 4-layer nets are also refit at
dropout 0.1, so "the deep nets were over-regularised" can be ruled out rather than argued.

The test terms (2021-2025) are never loaded into a variable or scored.

Writes notebooks/yuwei/depth_width_sweep.csv. Nothing in src/ and no results/ row is touched.

    python notebooks/yuwei/run_depth_width_sweep.py            # full sweep, 65 fits
    python notebooks/yuwei/run_depth_width_sweep.py --smoke    # 2 settings x 1 seed, to check it runs

A --smoke run writes depth_width_sweep_smoke.csv, so checking that the script runs can
never overwrite the real sweep results.
"""

import argparse
import os
import sys
import time
from pathlib import Path

os.environ["TF_CPP_MIN_LOG_LEVEL"] = "2"

SCRIPT_DIR = Path(__file__).resolve().parent
REPO_ROOT = next(p for p in [SCRIPT_DIR, *SCRIPT_DIR.parents] if (p / "src").is_dir())
sys.path.insert(0, str(REPO_ROOT))

import keras
import numpy as np
import pandas as pd
from keras import layers, regularizers
from sklearn.metrics import roc_auc_score

from src.config import FEATURE_COLUMNS
from src.data import add_circuit_features, handle_missing, load_data
from src.features import add_features
from src.preprocess import make_onehot_preprocessor
from src.split import split_by_term

DATA_PATH = REPO_ROOT / "data" / "SCDB_2026_01_caseCentered_Citation.csv"
OUT_PATH = SCRIPT_DIR / "depth_width_sweep.csv"
SMOKE_OUT_PATH = SCRIPT_DIR / "depth_width_sweep_smoke.csv"

# the notebook's winning setting, held fixed so width and depth are what move
DROPOUT = 0.3
LEARNING_RATE = 3e-4
L2 = 0.0
SEEDS = [42, 43, 44, 45, 46]

WIDTHS = [8, 16, 32, 64, 128, 256]                     # stage 1: one layer, 64 bracketed both ways
DEPTHS = [(64, 64), (64, 64, 64), (64, 64, 64, 64)]    # stage 2: depth at matched width
FUNNELS = [(128, 64), (128, 64, 32)]                   # conventional shape, incl. the notebook's (128, 64)
DEEP_LOW_DROPOUT = [(64, 64, 64), (64, 64, 64, 64)]    # guard: not just over-regularised


def build_grid():
    """(hidden, dropout) pairs, deduplicated and in reporting order."""
    grid = [((w,), DROPOUT) for w in WIDTHS]
    grid += [(h, DROPOUT) for h in DEPTHS + FUNNELS]
    grid += [(h, 0.1) for h in DEEP_LOW_DROPOUT]
    seen, unique = set(), []
    for item in grid:
        if item not in seen:
            seen.add(item)
            unique.append(item)
    return unique


def load_split():
    """The notebook's cell 6, verbatim: load, derive, split by term, fill missing separately."""
    df = load_data(DATA_PATH)
    df = add_circuit_features(add_features(df))
    X_train, y_train, X_val, y_val, _, _ = split_by_term(df, FEATURE_COLUMNS)
    return handle_missing(X_train), y_train, handle_missing(X_val), y_val


def build_model(n_inputs, hidden, dropout, learning_rate, l2, seed):
    """The notebook's build_model, with the seed lifted out of config so it can vary."""
    keras.utils.set_random_seed(seed)
    model = keras.Sequential([keras.Input(shape=(n_inputs,))])
    for units in hidden:
        model.add(layers.Dense(units, activation="relu",
                               kernel_regularizer=regularizers.l2(l2) if l2 else None))
        model.add(layers.Dropout(dropout))
    model.add(layers.Dense(1, activation="sigmoid"))
    model.compile(
        optimizer=keras.optimizers.Adam(learning_rate),
        loss="binary_crossentropy",
        metrics=[keras.metrics.AUC(name="auc")],
    )
    return model


def main():
    parser = argparse.ArgumentParser()
    parser.add_argument("--smoke", action="store_true", help="2 settings x 1 seed, to check it runs")
    args = parser.parse_args()

    X_train, y_train, X_val, y_val = load_split()
    preprocessor = make_onehot_preprocessor().fit(X_train)
    X_train_t = preprocessor.transform(X_train).astype("float32")
    X_val_t = preprocessor.transform(X_val).astype("float32")
    y_train_a = y_train.to_numpy("float32")
    y_val_a = y_val.to_numpy("float32")
    n_inputs = X_train_t.shape[1]
    print(f"\n{X_train.shape[1]} columns -> {n_inputs} inputs;  "
          f"train {X_train_t.shape[0]:,} rows, val {X_val_t.shape[0]:,} rows")

    grid = build_grid()
    seeds = SEEDS
    out_path = OUT_PATH
    if args.smoke:
        grid, seeds = [((64,), DROPOUT), ((64, 64), DROPOUT)], SEEDS[:1]
        out_path = SMOKE_OUT_PATH  # never overwrite the real sweep with a 2-row check
    print(f"{len(grid)} settings x {len(seeds)} seeds = {len(grid) * len(seeds)} fits\n")

    rows = []
    started = time.time()
    for hidden, dropout in grid:
        label = "x".join(str(u) for u in hidden)
        for seed in seeds:
            model = build_model(n_inputs, hidden, dropout, LEARNING_RATE, L2, seed)
            stopper = keras.callbacks.EarlyStopping(
                monitor="val_auc", mode="max", patience=10, restore_best_weights=True,
            )
            history = model.fit(
                X_train_t, y_train_a,
                validation_data=(X_val_t, y_val_a),
                epochs=80, batch_size=128, callbacks=[stopper], verbose=0,
            )
            val_auc = roc_auc_score(y_val_a, model.predict(X_val_t, verbose=0).ravel())
            train_auc = roc_auc_score(y_train_a, model.predict(X_train_t, verbose=0).ravel())
            rows.append({
                "hidden": label,
                "n_layers": len(hidden),
                "first_width": hidden[0],
                "dropout": dropout,
                "learning_rate": LEARNING_RATE,
                "l2": L2,
                "seed": seed,
                "params": model.count_params(),
                "epochs": len(history.history["loss"]),
                "train_roc_auc": train_auc,
                "val_roc_auc": val_auc,
            })
            print(f"  {label:>12}  drop {dropout}  seed {seed}  ->  "
                  f"val {val_auc:.3f}  (train {train_auc:.3f}, {rows[-1]['epochs']} epochs)",
                  flush=True)
            keras.backend.clear_session()

        done = [r for r in rows if r["hidden"] == label and r["dropout"] == dropout]
        scores = np.array([r["val_roc_auc"] for r in done])
        sd = scores.std(ddof=1) if len(scores) > 1 else 0.0
        print(f"  {label:>12}  drop {dropout}  ->  val AUC mean {scores.mean():.3f} sd {sd:.3f}  "
              f"({done[0]['params']:,} params)\n", flush=True)

    frame = pd.DataFrame(rows)
    frame.to_csv(out_path, index=False)
    print(f"{len(frame)} fits in {(time.time() - started) / 60:.1f} min -> {out_path}")

    summary = (frame.groupby(["hidden", "n_layers", "dropout", "params"])
                    .agg(val_mean=("val_roc_auc", "mean"),
                         val_sd=("val_roc_auc", "std"),
                         train_mean=("train_roc_auc", "mean"),
                         epochs=("epochs", "mean"))
                    .reset_index()
                    .sort_values("val_mean", ascending=False))
    print("\n" + summary.to_string(index=False, float_format=lambda v: f"{v:.3f}"))


if __name__ == "__main__":
    main()
