"""Monotonic sequence contracts: within each group, ordered by
a stated column, cumulative values never reverse direction,
exact over the rows given, with strictness, largest step, and
order-tie policy stated."""
import unittest
from datetime import datetime, timedelta
from decimal import Decimal
from fractions import Fraction

from holds import (Verdict, check, check_monotonic,
                   monotonic_contract, monotonic_ok,
                   monotonic_stats)

METERS = [
    {"meter": "a", "day": 0, "cumulative_kwh": 1_000,
     "remaining_kwh": 500},
    {"meter": "a", "day": 1, "cumulative_kwh": 1_040,
     "remaining_kwh": 460},
    {"meter": "a", "day": 2, "cumulative_kwh": 1_075,
     "remaining_kwh": 425},
    {"meter": "b", "day": 0, "cumulative_kwh": 200,
     "remaining_kwh": 300},
    {"meter": "b", "day": 1, "cumulative_kwh": 230,
     "remaining_kwh": 270},
]
VALUES = {"cumulative_kwh": "nondecreasing",
          "remaining_kwh": "nonincreasing"}
KW = dict(group_cols="meter", max_step={"cumulative_kwh": 100,
                                        "remaining_kwh": 100})


def changed(row, **updates):
    rows = [dict(r) for r in METERS]
    rows[row].update(updates)
    return rows


class TestMonotonic(unittest.TestCase):
    def test_clean_rows_pass_and_report(self):
        report = check_monotonic(METERS, "day", VALUES, **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 5)
        self.assertTrue(any("groups=2" in note
                            and "comparisons=3" in note
                            for note in report.notes))
        ok, bad = monotonic_ok(METERS, "day", VALUES, **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_counter_reset_names_group_and_both_rows(self):
        ok, bad = monotonic_ok(
            changed(2, cumulative_kwh=40), "day", VALUES, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 2)
        self.assertEqual(bad["other_row"], 1)
        self.assertEqual(bad["group"], {"meter": "'a'"})
        self.assertEqual(bad["column"], "cumulative_kwh")
        self.assertEqual(bad["step"], "-1000")
        self.assertEqual(bad["violations"], 1)

    def test_remaining_quota_refill_reverses(self):
        ok, bad = monotonic_ok(
            changed(2, remaining_kwh=480), "day", VALUES, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "remaining_kwh")
        self.assertEqual(bad["direction"], "nonincreasing")
        self.assertEqual(bad["other_row"], 1)

    def test_same_values_other_group_pass(self):
        rows = [{"g": "a", "t": 0, "v": 10},
                {"g": "b", "t": 0, "v": 5},
                {"g": "b", "t": 1, "v": 6}]
        self.assertTrue(monotonic_ok(
            rows, "t", "v", group_cols="g")[0])
        self.assertFalse(monotonic_ok(rows, "t", "v")[0])

    def test_rows_may_arrive_out_of_order(self):
        rows = [METERS[i] for i in (2, 4, 0, 3, 1)]
        self.assertTrue(
            monotonic_ok(rows, "day", VALUES, **KW)[0])

    def test_partial_recovery_still_reverses(self):
        # The third reading rises from the second but stays
        # below the furthest value reached, so both rows
        # after the peak reverse.
        rows = [{"t": 0, "v": 100}, {"t": 1, "v": 90},
                {"t": 2, "v": 95}]
        ok, bad = monotonic_ok(rows, "t", "v")
        self.assertFalse(ok)
        self.assertEqual(bad["violations"], 2)
        self.assertEqual(bad["other_row"], 0)

    def test_flat_passes_unless_strict(self):
        rows = [{"t": 0, "v": 10}, {"t": 1, "v": 10}]
        self.assertTrue(monotonic_ok(rows, "t", "v")[0])
        ok, bad = monotonic_ok(rows, "t", "v", strict=True)
        self.assertFalse(ok)
        self.assertIn("does not move", bad["reason"])

    def test_step_above_max_step_fails_boundary_passes(self):
        rows = [{"t": 0, "v": 0}, {"t": 1, "v": 100}]
        self.assertTrue(monotonic_ok(
            rows, "t", "v", max_step=100)[0])
        ok, bad = monotonic_ok(
            [{"t": 0, "v": 0}, {"t": 1, "v": 100_000}],
            "t", "v", max_step=100)
        self.assertFalse(ok)
        self.assertIn("max_step", bad["reason"])
        self.assertEqual(bad["stated"]["max_step"], "100")

    def test_max_step_dict_bounds_only_named_columns(self):
        rows = [{"t": 0, "a": 0, "b": 0},
                {"t": 1, "a": 50, "b": 5_000}]
        self.assertTrue(monotonic_ok(
            rows, "t", ["a", "b"], max_step={"a": 100})[0])
        with self.assertRaises(ValueError):
            monotonic_ok(rows, "t", ["a", "b"],
                         max_step={"c": 100})

    def test_nonincreasing_direction_for_whole_statement(self):
        rows = [{"t": 0, "v": 10}, {"t": 1, "v": 10},
                {"t": 2, "v": 4}]
        self.assertTrue(monotonic_ok(
            rows, "t", "v", direction="nonincreasing")[0])
        self.assertFalse(monotonic_ok(rows, "t", "v")[0])

    def test_order_tie_with_different_values_is_ambiguous(self):
        rows = [{"t": 0, "v": 10}, {"t": 0, "v": 12},
                {"t": 1, "v": 15}]
        ok, bad = monotonic_ok(rows, "t", "v")
        self.assertFalse(ok)
        self.assertIn("share an order value", bad["reason"])
        self.assertEqual(bad["violations"], 1)
        self.assertTrue(monotonic_ok(
            rows, "t", "v", allow_order_ties=True)[0])

    def test_order_tie_identical_values_counted_not_failed(self):
        rows = [{"t": 0, "v": 10}, {"t": 0, "v": 10},
                {"t": 1, "v": 15}]
        self.assertTrue(monotonic_ok(rows, "t", "v")[0])
        stats = monotonic_stats(rows, "t", "v")
        self.assertEqual(stats["order_ties"], 1)
        self.assertEqual(stats["violations"], 0)

    def test_group_values_compare_by_repr(self):
        rows = [{"g": 1, "t": 0, "v": 10},
                {"g": True, "t": 0, "v": 5},
                {"g": 1.0, "t": 0, "v": 4},
                {"g": "1", "t": 0, "v": 3},
                {"g": None, "t": 0, "v": 2}]
        stats = monotonic_stats(rows, "t", "v", group_cols="g")
        self.assertEqual(stats["groups"], 5)
        ok, bad = monotonic_ok(
            [{"g": float("nan"), "t": 0, "v": 1}],
            "t", "v", group_cols="g")
        self.assertFalse(ok)
        self.assertIn("NaN", bad["reason"])

    def test_composite_group_columns(self):
        rows = [{"site": "x", "meter": "a", "t": 0, "v": 10},
                {"site": "y", "meter": "a", "t": 1, "v": 5}]
        self.assertTrue(monotonic_ok(
            rows, "t", "v",
            group_cols=["site", "meter"])[0])

    def test_null_bool_string_nan_infinity_fail(self):
        for value in (None, True, "10", float("nan"),
                      float("inf")):
            ok, bad = monotonic_ok(
                [{"t": 0, "v": 1}, {"t": 1, "v": value}],
                "t", "v")
            self.assertFalse(ok, value)
            self.assertEqual(bad["row"], 1)
        ok, bad = monotonic_ok(
            [{"t": None, "v": 1}], "t", "v")
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "t")

    def test_missing_column_and_non_dict_fail(self):
        ok, bad = monotonic_ok([{"t": 0}], "t", "v")
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "missing column")
        ok, bad = monotonic_ok([{"t": 0, "v": 1}, 7], "t", "v")
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "row is not a dict")
        with self.assertRaises(ValueError):
            monotonic_stats([{"t": 0}], "t", "v")

    def test_exact_rational_steps(self):
        rows = [{"t": 0, "v": Decimal("0.1")},
                {"t": 1, "v": Decimal("0.3")}]
        stats = monotonic_stats(rows, "t", "v")
        self.assertEqual(stats["largest_step"],
                         Fraction(1, 5))
        self.assertEqual(stats["smallest_step"],
                         Fraction(1, 5))

    def test_datetime_order_and_watermark_values(self):
        rows = [
            {"t": datetime(2026, 1, 1),
             "watermark": datetime(2026, 1, 1, 6)},
            {"t": datetime(2026, 1, 2),
             "watermark": datetime(2026, 1, 2, 6)},
        ]
        self.assertTrue(monotonic_ok(
            rows, "t", "watermark",
            max_step=timedelta(days=2))[0])
        stats = monotonic_stats(rows, "t", "watermark")
        self.assertEqual(stats["largest_step"],
                         timedelta(days=1))

    def test_mixed_kinds_fail_as_incomparable(self):
        rows = [{"t": 0, "v": 1},
                {"t": 1, "v": datetime(2026, 1, 1)}]
        ok, bad = monotonic_ok(rows, "t", "v")
        self.assertFalse(ok)
        self.assertIn("cannot be compared", bad["reason"])
        rows = [{"t": 0, "v": 1},
                {"t": datetime(2026, 1, 1), "v": 2}]
        ok, bad = monotonic_ok(rows, "t", "v")
        self.assertFalse(ok)
        self.assertIn("cannot be compared", bad["reason"])

    def test_max_step_wrong_units_fail(self):
        rows = [{"t": 0, "v": 0}, {"t": 1, "v": 5}]
        ok, bad = monotonic_ok(
            rows, "t", "v", max_step=timedelta(days=1))
        self.assertFalse(ok)
        self.assertIn("units of the values", bad["reason"])

    def test_empty_fails_unless_stated(self):
        ok, bad = monotonic_ok([], "t", "v")
        self.assertFalse(ok)
        self.assertIn("no rows", bad["reason"])
        self.assertTrue(
            monotonic_ok([], "t", "v", allow_empty=True)[0])

    def test_single_row_group_carries_no_evidence(self):
        report = check_monotonic(
            [{"g": "a", "t": 0, "v": 1},
             {"g": "b", "t": 0, "v": 2}],
            "t", "v", group_cols="g")
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertTrue(any("no successive pair" in note
                            for note in report.notes))

    def test_stats_without_verdict(self):
        stats = monotonic_stats(
            changed(2, cumulative_kwh=40), "day", VALUES, **KW)
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["comparisons"], 3)
        self.assertEqual(stats["value_comparisons"], 6)
        self.assertEqual(stats["reversals"], 1)
        self.assertEqual(stats["smallest_step"],
                         Fraction(-1000))
        self.assertEqual(stats["first_violation_row"], 2)

    def test_bad_statements_raise(self):
        rows = [{"t": 0, "v": 1}]
        for call in (
                lambda: monotonic_ok(rows, "t", "t"),
                lambda: monotonic_ok(rows, "t", []),
                lambda: monotonic_ok(rows, "t", ["v", "v"]),
                lambda: monotonic_ok(rows, "t", "v",
                                     group_cols="v"),
                lambda: monotonic_ok(rows, "t", "v",
                                     group_cols="t"),
                lambda: monotonic_ok(rows, "t", "v",
                                     direction="up"),
                lambda: monotonic_ok(
                    rows, "t", {"v": "sideways"}),
                lambda: monotonic_ok(
                    rows, "t", {"v": "nonincreasing"},
                    direction="nonincreasing"),
                lambda: monotonic_ok(rows, "t", "v",
                                     strict=True, max_step=0),
                lambda: monotonic_ok(rows, "t", "v",
                                     max_step=-1),
                lambda: monotonic_ok(rows, "t", "v",
                                     strict="yes"),
                lambda: monotonic_ok(rows, "", "v"),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_contract_factory_and_snapshot(self):
        values = dict(VALUES)
        contract = monotonic_contract(
            "day", values, group_cols="meter",
            max_step={"cumulative_kwh": 100,
                      "remaining_kwh": 100},
            name="publish_meters")
        values["cumulative_kwh"] = "nonincreasing"
        self.assertTrue(contract.requires(METERS))
        self.assertFalse(contract.requires([{"day": 0}]))
        self.assertTrue(contract.ensures(METERS, METERS))
        self.assertFalse(contract.ensures(
            METERS, changed(2, cumulative_kwh=40)))

        def publish(rows):
            return [dict(r) for r in rows]

        report = check(publish, [lambda rng: [dict(r)
                                              for r in METERS]],
                       cases=20, seed=3, contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_report_note_states_the_limit(self):
        report = check_monotonic(METERS, "day", VALUES, **KW)
        self.assertTrue(any(
            "monotonic is not thereby correct" in note
            for note in report.notes))


if __name__ == "__main__":
    unittest.main()
