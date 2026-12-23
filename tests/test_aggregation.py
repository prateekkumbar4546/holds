import os
import sys
import unittest
from decimal import Decimal
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "examples"))

from holds import (Verdict, aggregation_contract, aggregation_ok,
                   aggregation_stats, check, check_aggregation,
                   check_leakage)
from dataframe_contracts import aggregate_store_day

ROWS = [
    {"store": "a", "day": 1, "amount_cents": 100, "note": "x"},
    {"store": "a", "day": 1, "amount_cents": 50, "note": None},
    {"store": "a", "day": 2, "amount_cents": 30, "note": "y"},
    {"store": "b", "day": 1, "amount_cents": 70, "note": "z"},
]
MEASURES = {"total_cents": ("amount_cents", "sum"),
            "orders": (None, "count"),
            "noted": ("note", "count"),
            "avg_cents": ("amount_cents", "mean"),
            "smallest": ("amount_cents", "min"),
            "largest": ("amount_cents", "max")}
GROUPED = [
    {"store": "a", "day": 1, "total_cents": 150, "orders": 2,
     "noted": 1, "avg_cents": 75.0, "smallest": 50, "largest": 100},
    {"store": "a", "day": 2, "total_cents": 30, "orders": 1,
     "noted": 1, "avg_cents": 30, "smallest": 30, "largest": 30},
    {"store": "b", "day": 1, "total_cents": 70, "orders": 1,
     "noted": 1, "avg_cents": 70, "smallest": 70, "largest": 70},
]


def copy_grouped():
    return [dict(row) for row in GROUPED]


class TestAggregation(unittest.TestCase):
    def test_correct_groupby_passes_in_any_order(self):
        grouped = list(reversed(copy_grouped()))
        report = check_aggregation(ROWS, grouped, ["store", "day"],
                                   MEASURES)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 4)
        self.assertIn("groups=3", report.notes[-1])
        self.assertIn("'total_cents': 250", report.notes[-1])

    def test_wrong_total_names_the_group(self):
        grouped = copy_grouped()
        grouped[0]["total_cents"] = 151
        report = check_aggregation(ROWS, grouped, ["store", "day"],
                                   MEASURES)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["column"],
                         "total_cents")
        self.assertEqual(report.counterexample["expected"], "150")
        self.assertEqual(report.counterexample["group"],
                         {"store": "'a'", "day": "1"})

    def test_dropped_and_invented_groups_caught(self):
        report = check_aggregation(ROWS, copy_grouped()[:2],
                                   ["store", "day"], MEASURES)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertIn("dropped", report.counterexample["reason"])
        grouped = copy_grouped() + [
            {"store": "c", "day": 1, "total_cents": 0, "orders": 0,
             "noted": 0, "avg_cents": 0, "smallest": 0,
             "largest": 0}]
        report = check_aggregation(ROWS, grouped, ["store", "day"],
                                   MEASURES)
        self.assertIn("invented", report.counterexample["reason"])

    def test_duplicate_group_row_caught(self):
        grouped = copy_grouped() + [dict(GROUPED[0])]
        ok, bad = aggregation_ok(ROWS, grouped, ["store", "day"],
                                 MEASURES)
        self.assertFalse(ok)
        self.assertIn("duplicate group", bad["reason"])

    def test_mean_float_tolerance_is_stated_not_silent(self):
        rows = [{"g": "a", "v": 1}, {"g": "a", "v": 2},
                {"g": "a", "v": 2}]
        measures = {"avg": ("v", "mean")}
        # 5/3 has no exact float form; the float closest to it
        # passes under the stated rel_tol, an int 2 never does.
        ok, _ = aggregation_ok(rows, [{"g": "a", "avg": 5 / 3}],
                               "g", measures)
        self.assertTrue(ok)
        ok, bad = aggregation_ok(rows, [{"g": "a", "avg": 2}],
                                 "g", measures)
        self.assertFalse(ok)
        self.assertEqual(bad["expected"], "5/3")
        ok, _ = aggregation_ok(
            rows, [{"g": "a", "avg": Fraction(5, 3)}], "g",
            measures)
        self.assertTrue(ok)
        ok, _ = aggregation_ok(rows, [{"g": "a", "avg": 5 / 3}],
                               "g", measures, rel_tol=0.0)
        self.assertFalse(ok)

    def test_decimal_and_float_inputs_sum_exactly(self):
        rows = [{"g": "a", "v": Decimal("0.10")},
                {"g": "a", "v": Decimal("0.20")}]
        ok, _ = aggregation_ok(rows, [{"g": "a",
                                       "total": Decimal("0.30")}],
                               "g", {"total": ("v", "sum")})
        self.assertTrue(ok)

    def test_none_group_is_a_group(self):
        rows = [{"store": None, "v": 5}, {"store": "a", "v": 7}]
        grouped = [{"store": None, "total": 5},
                   {"store": "a", "total": 7}]
        ok, _ = aggregation_ok(rows, grouped, "store",
                               {"total": ("v", "sum")})
        self.assertTrue(ok)
        ok, bad = aggregation_ok(rows, grouped[1:], "store",
                                 {"total": ("v", "sum")})
        self.assertFalse(ok)
        self.assertIn("dropped", bad["reason"])

    def test_bool_and_1_are_different_groups(self):
        rows = [{"g": 1, "v": 5}, {"g": True, "v": 7}]
        grouped = [{"g": 1, "total": 12}]
        ok, _ = aggregation_ok(rows, grouped, "g",
                               {"total": ("v", "sum")})
        self.assertFalse(ok)

    def test_bad_measure_values_fail_not_skip(self):
        for value in (None, float("nan"), True, "10"):
            rows = [{"g": "a", "v": 10}, {"g": "a", "v": value}]
            ok, bad = aggregation_ok(rows, [{"g": "a", "total": 10}],
                                     "g", {"total": ("v", "sum")})
            self.assertFalse(ok, value)
            self.assertEqual(bad["row"], 1)

    def test_missing_columns_named(self):
        ok, bad = aggregation_ok([{"v": 1}], [], "g",
                                 {"total": ("v", "sum")})
        self.assertEqual(bad["column"], "g")
        ok, bad = aggregation_ok(ROWS, [{"store": "a", "day": 1}],
                                 ["store", "day"], MEASURES)
        self.assertIn("missing measure", bad["reason"])

    def test_empty_input_needs_empty_output(self):
        ok, _ = aggregation_ok([], [], "g", {"n": (None, "count")})
        self.assertTrue(ok)
        ok, _ = aggregation_ok([], [{"g": "a", "n": 0}], "g",
                               {"n": (None, "count")})
        self.assertFalse(ok)

    def test_stats_predict_output_and_totals(self):
        stats = aggregation_stats(ROWS, ["store", "day"], MEASURES)
        self.assertEqual(stats["input_rows"], 4)
        self.assertEqual(stats["groups"], 3)
        self.assertEqual(stats["predicted_output_rows"], 3)
        self.assertEqual(stats["totals"],
                         {"total_cents": 250, "orders": 4,
                          "noted": 3})

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            aggregation_ok(ROWS, [], [], MEASURES)
        with self.assertRaises(ValueError):
            aggregation_ok(ROWS, [], "store", {})
        with self.assertRaises(ValueError):
            aggregation_ok(ROWS, [], "store",
                           {"x": ("amount_cents", "median")})
        with self.assertRaises(ValueError):
            aggregation_ok(ROWS, [], "store", {"x": (None, "sum")})
        with self.assertRaises(ValueError):
            aggregation_ok(ROWS, [], "store",
                           {"store": ("amount_cents", "sum")})
        with self.assertRaises(ValueError):
            aggregation_ok(ROWS, [], "store", MEASURES,
                           rel_tol=-1)

    def test_example_contract_holds_and_filter_bug_caught(self):
        rows = [dict(row) for row in ROWS]
        grouped = aggregate_store_day.__wrapped__(rows)
        report = check_aggregation(
            rows, grouped, ["store", "day"],
            {"total_cents": ("amount_cents", "sum"),
             "orders": (None, "count")})
        self.assertEqual(report.verdict, Verdict.TESTED)

        def drops_small_groups(rows):
            out = aggregate_store_day.__wrapped__(rows)
            return [row for row in out if row["orders"] > 1]

        def gen(rng):
            return [{"store": rng.choice("ab"),
                     "day": rng.randint(1, 2),
                     "amount_cents": rng.randint(0, 500)}
                    for _ in range(rng.randint(0, 12))]

        contract = aggregation_contract(
            ["store", "day"],
            {"total_cents": ("amount_cents", "sum"),
             "orders": (None, "count")},
            name="drops_small_groups")
        report = check(drops_small_groups, [gen], cases=200,
                       seed=3, contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)
        report = check(aggregate_store_day.__wrapped__, [gen],
                       cases=200, seed=3, contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)


class TestTransformedLeakage(unittest.TestCase):
    def rows(self, feature):
        return [{"target": i, "feature": feature(i), "other": i % 3}
                for i in range(30)]

    def test_scaled_and_shifted_copy_caught_when_opted_in(self):
        rows = self.rows(lambda i: 2 * i + 5)
        report = check_leakage(rows, ["feature"], "target",
                               check_transformed=True)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["column"], "feature")
        self.assertEqual(report.counterexample["scale"], "2.0")
        self.assertEqual(report.counterexample["offset"], "5.0")

    def test_negated_copy_caught(self):
        rows = self.rows(lambda i: -i)
        report = check_leakage(rows, ["feature"], "target",
                               check_transformed=True)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_transformed_check_is_opt_in(self):
        # A deterministic relation can be legitimate the other
        # way round (pre-tax subtotal, tax-inclusive target), so
        # the default stays exact-copy only.
        rows = self.rows(lambda i: 2 * i + 5)
        report = check_leakage(rows, ["feature"], "target")
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertIn("check_transformed=True", report.notes[0])

    def test_approximately_affine_not_flagged(self):
        rows = self.rows(lambda i: 2 * i + 5 + (i % 2))
        report = check_leakage(rows, ["feature"], "target",
                               check_transformed=True)
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_binary_target_never_looks_affine(self):
        # Two points always fit a line; a feature that merely
        # separates the classes is a good feature, not a copy.
        rows = [{"target": i % 2, "feature": 10 * (i % 2) + 3}
                for i in range(30)]
        report = check_leakage(rows, ["feature"], "target",
                               check_transformed=True)
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_constant_feature_not_flagged(self):
        rows = self.rows(lambda i: 7)
        report = check_leakage(rows, ["feature"], "target",
                               check_transformed=True)
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_few_rows_not_flagged(self):
        rows = [{"target": i, "feature": 2 * i} for i in range(5)]
        report = check_leakage(rows, ["feature"], "target",
                               check_transformed=True)
        self.assertEqual(report.verdict, Verdict.TESTED)


if __name__ == "__main__":
    unittest.main()
