import copy
import math
import os
import sys
import unittest
from decimal import Decimal
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "examples"))

from holds import (Verdict, check, check_reconciliation,
                   reconciliation_contract, reconciliation_ok,
                   reconciliation_stats)
from dataframe_contracts import LEDGER_ORDERS, load_orders

DETAIL = [{"store": "a", "amount_cents": 100},
          {"store": "a", "amount_cents": 50},
          {"store": "b", "amount_cents": 200}]
CONTROL = [{"store": "a", "total_cents": 150},
           {"store": "b", "total_cents": 200}]
MEASURES = {"amount_cents": "total_cents"}


def reconcile(left=DETAIL, right=CONTROL, **kwargs):
    kwargs.setdefault("measures", MEASURES)
    measures = kwargs.pop("measures")
    return reconciliation_ok(left, right, "store", measures,
                             **kwargs)


class TestReconciliation(unittest.TestCase):
    def test_detail_reconciles_against_control_totals(self):
        report = check_reconciliation(DETAIL, CONTROL, "store",
                                      MEASURES)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 5)
        self.assertIn("matched_keys=2", report.notes[-1])
        self.assertIn("mismatched_keys=0", report.notes[-1])
        self.assertIn("agreement is not correctness",
                      report.notes[0])

    def test_swapped_amounts_fail_though_grand_total_matches(self):
        # The headline case: grand totals agree at 350, both
        # stores are wrong, and the failure names the first one.
        swapped = [{"store": "a", "total_cents": 200},
                   {"store": "b", "total_cents": 150}]
        ok, bad = reconcile(right=swapped)
        self.assertFalse(ok)
        self.assertEqual(bad["key"], {"store": "'a'"})
        self.assertEqual(bad["left_total"], "150")
        self.assertEqual(bad["right_total"], "200")
        self.assertEqual(bad["difference"], "-50")
        self.assertEqual(bad["mismatched_keys"], 2)
        stats = reconciliation_stats(DETAIL, swapped, "store",
                                     MEASURES)
        self.assertEqual(
            stats["totals"]["amount_cents"]["difference"], 0)
        self.assertEqual(
            stats["totals"]["amount_cents"]
            ["max_abs_difference"], 50)

    def test_row_order_does_not_matter(self):
        ok, bad = reconcile(left=list(reversed(DETAIL)),
                            right=list(reversed(CONTROL)))
        self.assertTrue(ok, bad)

    def test_key_only_on_left_fails(self):
        left = DETAIL + [{"store": "c", "amount_cents": 0}]
        ok, bad = reconcile(left=left)
        self.assertFalse(ok)
        self.assertEqual(bad["side"], "left")
        self.assertEqual(bad["key"], {"store": "'c'"})
        self.assertEqual(bad["keys_only_left"], 1)
        self.assertEqual(bad["rows_in_key"], 1)

    def test_key_only_on_right_fails(self):
        right = CONTROL + [{"store": "c", "total_cents": 0}]
        ok, bad = reconcile(right=right)
        self.assertFalse(ok)
        self.assertEqual(bad["side"], "right")
        self.assertEqual(bad["key"], {"store": "'c'"})
        self.assertEqual(bad["keys_only_right"], 1)

    def test_counts_ignored_by_default_and_checked_when_stated(self):
        # Detail against control totals has different counts by
        # construction; stating compare_counts makes it a failure.
        ok, bad = reconcile()
        self.assertTrue(ok, bad)
        ok, bad = reconcile(compare_counts=True)
        self.assertFalse(ok)
        self.assertEqual(bad["key"], {"store": "'a'"})
        self.assertEqual(bad["left_rows_in_key"], 2)
        self.assertEqual(bad["right_rows_in_key"], 1)

    def test_count_only_reconciliation(self):
        left = [{"store": "a"}, {"store": "a"}, {"store": "b"}]
        right = [{"store": "a"}, {"store": "b"}, {"store": "b"}]
        ok, bad = reconciliation_ok(left, right, "store", None,
                                    compare_counts=True)
        self.assertFalse(ok)
        self.assertEqual(bad["left_rows_in_key"], 2)
        self.assertEqual(bad["right_rows_in_key"], 1)
        ok, bad = reconciliation_ok(left, list(left), "store",
                                    None, compare_counts=True)
        self.assertTrue(ok, bad)

    def test_abs_tolerance_boundary_passes_and_beyond_fails(self):
        right = [{"store": "a", "total_cents": 155},
                 {"store": "b", "total_cents": 200}]
        ok, bad = reconcile(right=right, abs_tol=5)
        self.assertTrue(ok, bad)
        ok, bad = reconcile(right=right, abs_tol=4)
        self.assertFalse(ok)
        self.assertEqual(bad["abs_tol"], "4")

    def test_rel_tolerance_scales_with_the_larger_side(self):
        right = [{"store": "a", "total_cents": 165},
                 {"store": "b", "total_cents": 200}]
        # Difference 15 against a larger side of 165: inside 10
        # percent of 165, outside 10 percent of 150.
        ok, bad = reconcile(right=right, rel_tol=0.1)
        self.assertTrue(ok, bad)
        ok, bad = reconcile(right=right, rel_tol=0.09)
        self.assertFalse(ok)

    def test_float_sums_are_exact_at_zero_tolerance(self):
        left = [{"store": "a", "amount_cents": 0.1},
                {"store": "a", "amount_cents": 0.2}]
        right = [{"store": "a", "total_cents": 0.3}]
        ok, bad = reconcile(left=left, right=right)
        self.assertFalse(ok)
        ok, bad = reconcile(left=left, right=right,
                            abs_tol=1e-9)
        self.assertTrue(ok, bad)

    def test_decimal_and_fraction_measures_are_exact(self):
        left = [{"store": "a",
                 "amount_cents": Decimal("0.1")},
                {"store": "a",
                 "amount_cents": Fraction(1, 5)}]
        right = [{"store": "a",
                  "total_cents": Decimal("0.3")}]
        ok, bad = reconcile(left=left, right=right)
        self.assertTrue(ok, bad)

    def test_same_column_names_by_default(self):
        ok, bad = reconciliation_ok(DETAIL, DETAIL, "store",
                                    "amount_cents")
        self.assertTrue(ok, bad)
        ok, bad = reconciliation_ok(DETAIL, DETAIL, "store",
                                    ["amount_cents"])
        self.assertTrue(ok, bad)

    def test_multiple_measures_and_renamed_right_key(self):
        left = [{"store": "a", "amount_cents": 100, "units": 2},
                {"store": "a", "amount_cents": 50, "units": 1}]
        right = [{"shop": "a", "total_cents": 150,
                  "total_units": 4}]
        ok, bad = reconciliation_ok(
            left, right, "store",
            {"amount_cents": "total_cents",
             "units": "total_units"}, right_key="shop")
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "units")
        self.assertEqual(bad["right_column"], "total_units")
        self.assertEqual(bad["difference"], "-1")

    def test_composite_key(self):
        left = [{"store": "a", "day": 1, "amount_cents": 10},
                {"store": "a", "day": 2, "amount_cents": 20}]
        right = [{"store": "a", "day": 1, "total_cents": 10},
                 {"store": "a", "day": 2, "total_cents": 25}]
        ok, bad = reconciliation_ok(left, right,
                                    ["store", "day"], MEASURES)
        self.assertFalse(ok)
        self.assertEqual(bad["key"],
                         {"store": "'a'", "day": "2"})

    def test_none_key_is_a_group_on_both_sides(self):
        left = DETAIL + [{"store": None, "amount_cents": 7}]
        right = CONTROL + [{"store": None, "total_cents": 7}]
        ok, bad = reconcile(left=left, right=right)
        self.assertTrue(ok, bad)
        ok, bad = reconcile(left=left)
        self.assertFalse(ok)
        self.assertEqual(bad["key"], {"store": "None"})

    def test_nan_key_fails_on_either_side(self):
        left = [{"store": math.nan, "amount_cents": 1}]
        ok, bad = reconcile(left=left, right=[])
        self.assertFalse(ok)
        self.assertEqual(bad["side"], "left")
        right = [{"store": math.nan, "total_cents": 1}]
        ok, bad = reconcile(left=[], right=right)
        self.assertFalse(ok)
        self.assertEqual(bad["side"], "right")

    def test_one_true_float_and_string_are_distinct_keys(self):
        left = [{"store": value, "amount_cents": 1}
                for value in (1, True, 1.0, "1")]
        right = [{"store": value, "total_cents": 1}
                 for value in (1, True, 1.0, "1")]
        ok, bad = reconcile(left=left, right=right)
        self.assertTrue(ok, bad)
        stats = reconciliation_stats(left, right, "store",
                                     MEASURES)
        self.assertEqual(stats["matched_keys"], 4)

    def test_bad_measure_values_fail_instead_of_being_skipped(self):
        for value in (None, math.nan, True, "100",
                      math.inf):
            left = [{"store": "a", "amount_cents": value}]
            ok, bad = reconcile(left=left, right=CONTROL[:1])
            self.assertFalse(ok, value)
            self.assertEqual(bad["side"], "left")
            self.assertEqual(bad["column"], "amount_cents")
            self.assertEqual(bad["row"], 0)

    def test_missing_columns_and_non_dict_rows_fail(self):
        ok, bad = reconcile(left=[{"amount_cents": 1}])
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "store")
        ok, bad = reconcile(right=[{"store": "a"}])
        self.assertFalse(ok)
        self.assertEqual(bad["side"], "right")
        self.assertEqual(bad["column"], "total_cents")
        ok, bad = reconcile(left=[("a", 100)])
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "left row is not a dict")

    def test_empty_tables(self):
        ok, bad = reconcile(left=[], right=[])
        self.assertTrue(ok, bad)
        ok, bad = reconcile(left=[], right=CONTROL)
        self.assertFalse(ok)
        self.assertEqual(bad["side"], "right")
        self.assertEqual(bad["keys_only_right"], 2)

    def test_duplicated_control_row_doubles_and_fails(self):
        right = CONTROL + [{"store": "a", "total_cents": 150}]
        ok, bad = reconcile(right=right)
        self.assertFalse(ok)
        self.assertEqual(bad["right_total"], "300")
        # The same total split across two control rows sums to
        # the stated total and reconciles.
        split = [{"store": "a", "total_cents": 100},
                 {"store": "a", "total_cents": 50},
                 {"store": "b", "total_cents": 200}]
        ok, bad = reconcile(right=split)
        self.assertTrue(ok, bad)

    def test_stats_arithmetic(self):
        left = DETAIL + [{"store": "c", "amount_cents": 5}]
        stats = reconciliation_stats(left, CONTROL, "store",
                                     MEASURES)
        self.assertEqual(stats["left_rows"], 4)
        self.assertEqual(stats["right_rows"], 2)
        self.assertEqual(stats["left_keys"], 3)
        self.assertEqual(stats["right_keys"], 2)
        self.assertEqual(stats["matched_keys"], 2)
        self.assertEqual(stats["keys_only_left"],
                         [{"store": "'c'"}])
        self.assertEqual(stats["keys_only_right"], [])
        totals = stats["totals"]["amount_cents"]
        self.assertEqual(totals["left_total"], 355)
        self.assertEqual(totals["right_total"], 350)
        self.assertEqual(totals["difference"], 5)

    def test_stats_raises_on_malformed_rows(self):
        with self.assertRaises(ValueError):
            reconciliation_stats([{"store": "a"}], CONTROL,
                                 "store", MEASURES)

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            reconcile(abs_tol=-1)
        with self.assertRaises(ValueError):
            reconcile(rel_tol=math.inf)
        with self.assertRaises(ValueError):
            reconcile(measures=None)
        with self.assertRaises(ValueError):
            reconcile(measures={"store": "total_cents"})
        with self.assertRaises(ValueError):
            reconciliation_ok(DETAIL, CONTROL, "store",
                              MEASURES, right_key=["store", "day"])
        with self.assertRaises(ValueError):
            reconcile(compare_counts="yes")

    def test_contract_snapshots_the_right_table(self):
        right = copy.deepcopy(CONTROL)
        contract = reconciliation_contract(right, "store",
                                           MEASURES)
        right[0]["total_cents"] = 999
        self.assertTrue(contract.ensures(DETAIL, DETAIL))
        self.assertFalse(contract.requires([{"store": "a"}]))
        self.assertFalse(contract.ensures(DETAIL, "not rows"))

    def test_contract_rejects_a_malformed_right_table(self):
        with self.assertRaises(ValueError):
            reconciliation_contract([{"store": "a"}], "store",
                                    MEASURES)

    def test_contract_search_catches_a_dropping_load(self):
        def dropping_load(rows):
            return [row for row in rows
                    if row["store"] != "b"]

        generator = lambda rng: copy.deepcopy(LEDGER_ORDERS)
        report = check(dropping_load, [generator], cases=20,
                       seed=1,
                       contract=load_orders.__contract__)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_worked_example_load_reconciles(self):
        loaded = load_orders(copy.deepcopy(LEDGER_ORDERS))
        self.assertEqual(
            loaded,
            [{"order_id": 1, "store": "a",
              "amount_cents": 100},
             {"order_id": 2, "store": "a",
              "amount_cents": 50},
             {"order_id": 3, "store": "b",
              "amount_cents": 200},
             {"order_id": 4, "store": "b",
              "amount_cents": 25}])
        report = check_reconciliation(
            loaded, LEDGER_ORDERS, "store", "amount_cents",
            compare_counts=True)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertIn("matched_keys=2", report.notes[-1])


if __name__ == "__main__":
    unittest.main()
