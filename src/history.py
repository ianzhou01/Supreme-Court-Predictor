"""Rolling petitioner-win-rate features built from earlier terms' outcomes.

For a case heard in term t, every rate uses only the cases from terms
t-10 through t-1. Outcomes from term t itself, or from any later term, are
never used, so a case's own result (and its same-term neighbours') cannot leak
into its features.

Four rates are added (names in config.HISTORY_FEATURES):

    hist_court_win_rate        the whole Court
    hist_circuit_win_rate      cases from the same source circuit (caseSourceCircuit)
    hist_issue_area_win_rate   cases in the same issue area (issueArea)
    hist_petitioner_win_rate   cases with the same petitioner type (petitioner)

A group rate falls back to the whole-Court rate when its group had fewer than
MIN_GROUP_CASES cases in the window, or when the case's own group value is blank.
Terms with no cases at all in the previous ten terms (only 1946 in SCDB) get
NaN in every column; the team drops the 1946 term in runs that use these features.
"""

import pandas as pd

from .config import TARGET_COLUMN

WINDOW_TERMS = 10
MIN_GROUP_CASES = 5

COURT_RATE = "hist_court_win_rate"
# group column -> name of the rate it produces
HISTORY_GROUPS = {
    "caseSourceCircuit": "hist_circuit_win_rate",
    "issueArea": "hist_issue_area_win_rate",
    "petitioner": "hist_petitioner_win_rate",
}


def add_history_features(df, target=TARGET_COLUMN):
    """Return a copy of df with the four rolling win-rate columns added.

    df: the filtered cases for every term (pass the whole filtered frame, not
        one split, so validation and test terms can look back at earlier terms).
        It needs "term", the target and the HISTORY_GROUPS columns, so run
        data.add_circuit_features() first and call this before
        data.handle_missing() drops the target.
    target: the 0/1 outcome column (default "partyWinning").

    The row index and order are kept, and df itself is not modified.
    """
    needed = ["term", target, *HISTORY_GROUPS]
    absent = [name for name in needed if name not in df.columns]
    if absent:
        raise KeyError(
            f"add_history_features() needs {absent}; run add_circuit_features() first "
            f"and call this before handle_missing() drops {target}"
        )
    bad_target = set(df[target].dropna().unique()) - {0, 1}
    if bad_target or df[target].isna().any():
        raise ValueError(f"{target} must be 0 or 1 on every row; filter first")

    out = df.copy()
    terms = out["term"]
    court = pd.Series(float("nan"), index=out.index)
    groups = {name: pd.Series(float("nan"), index=out.index) for name in HISTORY_GROUPS.values()}

    for term in sorted(terms.unique()):
        current = terms == term
        past = out.loc[terms.between(term - WINDOW_TERMS, term - 1)]
        if past.empty:
            continue

        court_rate = past[target].mean()
        court[current] = court_rate

        for column, name in HISTORY_GROUPS.items():
            # groupby drops blank keys, so a blank group value is never pooled
            stats = past.groupby(column)[target].agg(["sum", "count"])
            stats = stats.loc[stats["count"] >= MIN_GROUP_CASES]
            rate = out.loc[current, column].map(stats["sum"] / stats["count"])
            groups[name][current] = rate.fillna(court_rate)

    out[COURT_RATE] = court
    for name, values in groups.items():
        out[name] = values
    return out
