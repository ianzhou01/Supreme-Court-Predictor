"""Tests for the rolling petitioner-win-rate history features (no data needed)."""

import math
import unittest

import pandas as pd

from src.config import HISTORY_FEATURES
from src.history import (
    COURT_RATE,
    HISTORY_GROUPS,
    MIN_GROUP_CASES,
    WINDOW_TERMS,
    add_history_features,
)


def cases(rows):
    """Build a frame from (term, partyWinning, caseSourceCircuit, issueArea, petitioner) tuples."""
    return pd.DataFrame(
        rows,
        columns=["term", "partyWinning", "caseSourceCircuit", "issueArea", "petitioner"],
    )


def term_of(term, wins, losses, circuit=1, issue_area=1.0, petitioner=100.0):
    """`wins` petitioner wins and `losses` petitioner losses in one term, all in one group."""
    return [(term, 1, circuit, issue_area, petitioner)] * wins + [
        (term, 0, circuit, issue_area, petitioner)
    ] * losses


CIRCUIT_RATE, ISSUE_RATE, PETITIONER_RATE = (
    HISTORY_GROUPS["caseSourceCircuit"],
    HISTORY_GROUPS["issueArea"],
    HISTORY_GROUPS["petitioner"],
)


class SettingsTests(unittest.TestCase):
    def test_settings_match_the_team_plan(self) -> None:
        self.assertEqual(WINDOW_TERMS, 10)
        self.assertEqual(MIN_GROUP_CASES, 5)

    def test_config_lists_every_history_feature_once(self) -> None:
        expected = [COURT_RATE, *HISTORY_GROUPS.values()]
        self.assertEqual(sorted(HISTORY_FEATURES), sorted(expected))
        self.assertEqual(len(HISTORY_FEATURES), len(set(HISTORY_FEATURES)))


class WindowTests(unittest.TestCase):
    def test_uses_only_the_ten_terms_before_the_case(self) -> None:
        df = cases(
            term_of(1999, wins=10, losses=0)  # 11 terms before 2010: outside the window
            + term_of(2000, wins=1, losses=1)  # 10 terms before: inside
            + term_of(2009, wins=3, losses=1)  # 1 term before: inside
            + term_of(2010, wins=0, losses=4)  # the case's own term: never used
        )

        out = add_history_features(df)
        rate_2010 = out.loc[out["term"] == 2010, COURT_RATE]

        self.assertTrue((rate_2010 == 4 / 6).all())

    def test_own_term_outcomes_never_change_the_features(self) -> None:
        df = cases(term_of(2000, wins=6, losses=2) + term_of(2001, wins=3, losses=3))
        flipped = df.copy()
        own_term = flipped["term"] == 2001
        flipped.loc[own_term, "partyWinning"] = 1 - flipped.loc[own_term, "partyWinning"]

        original = add_history_features(df).loc[own_term, HISTORY_FEATURES]
        after_flip = add_history_features(flipped).loc[own_term, HISTORY_FEATURES]

        pd.testing.assert_frame_equal(original, after_flip)

    def test_terms_with_no_earlier_cases_get_nan(self) -> None:
        df = cases(term_of(1946, wins=3, losses=3) + term_of(1947, wins=1, losses=0))

        out = add_history_features(df)
        first = out.loc[out["term"] == 1946, HISTORY_FEATURES]

        self.assertTrue(first.isna().all().all())
        self.assertTrue(out.loc[out["term"] == 1947, HISTORY_FEATURES].notna().all().all())

    def test_gap_of_more_than_ten_terms_gives_nan(self) -> None:
        df = cases(term_of(1950, wins=5, losses=0) + term_of(1961, wins=1, losses=0))

        out = add_history_features(df)

        self.assertTrue(out.loc[out["term"] == 1961, COURT_RATE].isna().all())


class GroupRateTests(unittest.TestCase):
    def test_group_with_five_past_cases_uses_its_own_rate(self) -> None:
        df = cases(
            term_of(2000, wins=5, losses=0, circuit=1)
            + term_of(2000, wins=0, losses=5, circuit=2)
            + term_of(2001, wins=1, losses=0, circuit=1)
        )

        out = add_history_features(df)
        row = out.loc[out["term"] == 2001].iloc[0]

        self.assertEqual(row[COURT_RATE], 0.5)
        self.assertEqual(row[CIRCUIT_RATE], 1.0)

    def test_group_with_four_past_cases_falls_back_to_court_rate(self) -> None:
        df = cases(
            term_of(2000, wins=4, losses=0, circuit=1)
            + term_of(2000, wins=0, losses=6, circuit=2)
            + term_of(2001, wins=1, losses=0, circuit=1)
        )

        out = add_history_features(df)
        row = out.loc[out["term"] == 2001].iloc[0]

        self.assertEqual(row[COURT_RATE], 0.4)
        self.assertEqual(row[CIRCUIT_RATE], 0.4)

    def test_group_never_seen_before_falls_back_to_court_rate(self) -> None:
        df = cases(
            term_of(2000, wins=3, losses=3, petitioner=100.0)
            + term_of(2001, wins=1, losses=0, petitioner=999.0)
        )

        out = add_history_features(df)
        row = out.loc[out["term"] == 2001].iloc[0]

        self.assertEqual(row[PETITIONER_RATE], 0.5)

    def test_missing_group_value_falls_back_to_court_rate(self) -> None:
        # Six past cases with a blank issueArea must not be pooled into a "missing" group.
        df = cases(
            term_of(2000, wins=6, losses=0, issue_area=float("nan"))
            + term_of(2000, wins=0, losses=6, issue_area=2.0)
            + term_of(2001, wins=1, losses=0, issue_area=float("nan"))
        )

        out = add_history_features(df)
        row = out.loc[out["term"] == 2001].iloc[0]

        self.assertEqual(row[ISSUE_RATE], 0.5)

    def test_each_grouping_is_computed_separately(self) -> None:
        df = cases(
            [(2000, 1, 1, 1.0, 100.0)] * 5
            + [(2000, 0, 2, 2.0, 100.0)] * 5
            + [(2001, 1, 1, 2.0, 100.0)]
        )

        out = add_history_features(df)
        row = out.loc[out["term"] == 2001].iloc[0]

        self.assertEqual(row[COURT_RATE], 0.5)
        self.assertEqual(row[CIRCUIT_RATE], 1.0)
        self.assertEqual(row[ISSUE_RATE], 0.0)
        self.assertEqual(row[PETITIONER_RATE], 0.5)


class FrameHandlingTests(unittest.TestCase):
    def test_returns_a_copy_with_four_new_columns_and_same_index(self) -> None:
        df = cases(term_of(2000, wins=3, losses=3) + term_of(2001, wins=1, losses=1))
        df.index = [10 * i for i in range(len(df))]
        unchanged = df.copy()

        out = add_history_features(df)

        pd.testing.assert_frame_equal(df, unchanged)
        self.assertEqual(sorted(set(out.columns) - set(df.columns)), sorted(HISTORY_FEATURES))
        self.assertTrue(out.index.equals(df.index))

    def test_row_order_does_not_matter(self) -> None:
        df = cases(
            term_of(2000, wins=4, losses=3, circuit=1)
            + term_of(2001, wins=2, losses=5, circuit=2)
            + term_of(2002, wins=1, losses=1, circuit=1)
        )
        shuffled = df.sample(frac=1, random_state=0)

        in_order = add_history_features(df)
        out_of_order = add_history_features(shuffled).loc[in_order.index]

        pd.testing.assert_frame_equal(in_order, out_of_order)

    def test_needs_target_and_group_columns(self) -> None:
        df = cases(term_of(2000, wins=1, losses=1)).drop(columns=["caseSourceCircuit"])

        with self.assertRaisesRegex(KeyError, "caseSourceCircuit"):
            add_history_features(df)

    def test_rejects_targets_other_than_zero_or_one(self) -> None:
        df = cases(term_of(2000, wins=1, losses=1))
        df.loc[0, "partyWinning"] = 2

        with self.assertRaises(ValueError):
            add_history_features(df)

    def test_rates_are_between_zero_and_one(self) -> None:
        df = cases(
            term_of(2000, wins=7, losses=2, circuit=1)
            + term_of(2001, wins=1, losses=6, circuit=2)
            + term_of(2002, wins=3, losses=3, circuit=1)
        )

        out = add_history_features(df)
        values = out.loc[out["term"] > 2000, HISTORY_FEATURES].to_numpy().ravel()

        self.assertTrue(all(0 <= v <= 1 and not math.isnan(v) for v in values))


if __name__ == "__main__":
    unittest.main()
