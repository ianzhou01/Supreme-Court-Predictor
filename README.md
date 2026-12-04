# Supreme Court Outcome Predictor

CIS4930 term project: We predict whether the **petitioner** (the side that brought the case to the
Supreme Court) wins, using only information available before the decision. It is a binary
classification problem: 1 = petitioner wins, 0 = petitioner loses.

**Team:** Ian, Micah, Pamela, Winnie, Yuwei

## Where to start

Every notebook is saved with its outputs, so the results can be read without running anything.

1. **`notebooks/ian/ian_test_run.ipynb`** has the final results: three finalist models scored once on
   the unseen 2021–2025 terms, with 95% bootstrap intervals. Section 9 gives the conclusions.
2. **`notebooks/ian/ian_leaderboard.ipynb`** compares every model on the validation terms and explains
   how the finalists were chosen.
3. **`notebooks/ian/ian_eda.ipynb`** explores the data and gives the reason for every column decision.
4. Each person's model notebooks are in `notebooks/<name>/` (see the table below).

## Results

**Test terms 2021–2025 (295 cases, scored once):**

| Model | Accuracy | Balanced accuracy | ROC AUC (95% interval) |
| --- | --- | --- | --- |
| Keras neural network | 59.0% | 0.579 | 0.604 (0.534–0.672) |
| Random forest | 51.2% | 0.559 | 0.599 (0.529–0.670) |
| Logistic regression | 59.3% | 0.517 | 0.557 (0.484–0.628) |
| Always predict petitioner wins (baseline) | 69.2% | 0.500 | 0.500 |
| Majority of the previous 10 terms (baseline) | 69.2% | 0.500 | 0.500 |

- No model beats the baselines on accuracy. Petitioners won 69.2% of the test cases, which is more
  than in the training terms (62.8%), so a model calling cases at the training win rate loses accuracy.
- The neural network and the random forest rank cases better than chance: their ROC AUC intervals lie
  entirely above 0.5. Logistic regression's interval includes 0.5.
- This is a weak signal, in line with Katz, Bommarito & Blackman (2017), whose random forest also fell
  below the baselines during the Roberts Court years
  ([doi.org/10.1371/journal.pone.0174698](https://doi.org/10.1371/journal.pone.0174698)).

On the validation terms (2016–2020, 305 cases), the eight strongest models scored between 0.602 and
0.623 ROC AUC, so their differences were within the noise. We therefore picked one finalist per model family
instead of by rank. Other findings, each covered in its notebook:

- **Feature selection** improved validation scores but made the models worse on seven older periods,
  so the finalists use all features (`notebooks/winnie/winnie_explore.ipynb`).
- **History features** (recent win rates by court, circuit, issue area and petitioner type) did not
  help consistently (`notebooks/ian/ian_history_comparison.ipynb`).
- **Random seeds** moved the random forest and Keras scores by about as much as the gaps between models.

## Method

- **Data:** Supreme Court Database (SCDB), 2026 Release 01, case-centered data organized by citation
  ([scdb.la.psu.edu](https://scdb.la.psu.edu)). We keep orally argued, formally decided cases with a
  clear winner: 8,211 of 9,409 rows.
- **Features:** 21 columns known before the decision (parties, lower courts, jurisdiction, issue,
  term, and others), plus derived ones: whether the United States is a party, the federal circuit,
  the month of oral argument, and whether the case was reargued. Identifier columns and the 17 columns
  filled in from the decision itself are never used. Every column's decision and reason are in
  `src/config.py`.
- **Split by term, never at random:** training 1946–2015 (7,611 cases), validation 2016–2020 (305),
  test 2021–2025 (295). Encoders and scalers are fit on the training terms only.
- **Tuning:** settings were chosen on the validation terms by ROC AUC. The test terms were used once,
  after the finalists were frozen; the finalists were refit on 1946–2020 for that run.
- **Models:** logistic regression, decision tree, nearest neighbors, random forest, bagging, gradient
  boosting, linear and kernel SVMs, a scikit-learn MLP, and a Keras neural network.

## Repository layout

| Path | Contents |
| --- | --- |
| `src/` | Shared code: column lists (`config.py`), loading (`data.py`), split (`split.py`), features (`features.py`, `history.py`), preprocessors (`preprocess.py`), scoring and baselines (`evaluate.py`), charts (`plots.py`) |
| `tests/` | Unit tests for the shared code |
| `notebooks/ian/` | Data exploration, logistic regression and SVMs, history features, leaderboard, test run |
| `notebooks/micah/` | Baselines, nearest neighbors |
| `notebooks/pamela/` | Decision tree, scikit-learn MLP |
| `notebooks/winnie/` | Random forest and bagging, feature selection |
| `notebooks/yuwei/` | Gradient boosting, Keras neural network, depth and width sweep |
| `results/<name>.csv` | Every logged run, one file per person (`split` column: `val` or `test`) |
| `notebooks/ian/test_predictions.csv` | Each test case's outcome and every finalist's prediction |

## Running it yourself

1. Install **Python 3.13** (TensorFlow has no 3.14 build and doesn't support Intel Macs).
2. Put `SCDB_2026_01_caseCentered_Citation.csv` in `data/`. It is included in this zip; otherwise it
   can be downloaded from the SCDB site above.
3. From the project folder, create the environment:
   - Windows: `powershell -ExecutionPolicy Bypass -File setup.ps1`
   - macOS: `bash setup.sh`

   Both scripts finish by running `check_env.py`, which should print `ALL GOOD`.
4. Open a notebook, choose the `.venv` kernel, and use **Restart and Run All**. The kernel SVM and
   random forest notebooks take a few minutes. Rerunning a model notebook appends a new row to its
   owner's `results/` file.
5. Run the tests with `python -m unittest discover -s tests -t .`

The test run notebook will not score the test terms again: it refuses to run in test mode once test
results exist. To rerun its code, set `MODE = "rehearsal"` in its first code cell, which fits on the
training terms and scores the validation terms instead.
