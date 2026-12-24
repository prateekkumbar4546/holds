"""Interval contracts: no two intervals in a group overlap,
coverage gaps stay within a stated bound, exact over the rows
given, with open-ended current rows stated."""
import unittest
from datetime import datetime, timedelta
from fractions import Fraction

from holds import (Verdict, check, check_interval,
                   interval_contract, interval_ok,
                   interval_stats)

PRICES = [
    {"product": "a", "valid_from": 0, "valid_to": 100},
    {"product": "a", "valid_from": 100, "valid_to": 200},
    {"product": "a", "valid_from": 200, "valid_to": None},
    {"product": "b", "valid_from": 0, "valid_to": 50},
    {"product": "b", "valid_from": 50, "valid_to": None},
]
KW = dict(group_cols="product", max_gap=0, allow_open_end=True)


def changed(row, **updates):
    rows = [dict(r) for r in PRICES]
    rows[row].update(updates)
    return rows


class TestInterval(unittest.TestCase):
    def test_clean_rows_pass_and_report(self):
        report = check_interval(PRICES, "valid_from",
                                "valid_to", **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 5)
        self.assertTrue(any("groups=2" in note
                            and "open_ended=2" in note
                            for note in report.notes))
        ok, bad = interval_ok(PRICES, "valid_from",
                              "valid_to", **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_touching_half_open_passes(self):
        rows = [{"s": 0, "e": 10}, {"s": 10, "e": 20}]
        self.assertTrue(interval_ok(rows, "s", "e")[0])

    def test_overlap_names_group_and_both_rows(self):
        ok, bad = interval_ok(changed(0, valid_to=150),
                              "valid_from", "valid_to", **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 1)
        self.assertEqual(bad["other_row"], 0)
        self.assertEqual(bad["group"], {"product": "'a'"})
        self.assertEqual(bad["gap"], "-50")
        self.assertEqual(bad["violations"], 1)

    def test_same_time_other_group_passes(self):
        rows = [{"g": "a", "s": 0, "e": 10},
                {"g": "b", "s": 5, "e": 15}]
        self.assertTrue(
            interval_ok(rows, "s", "e", group_cols="g")[0])
        self.assertFalse(interval_ok(rows, "s", "e")[0])

    def test_rows_may_arrive_out_of_order(self):
        rows = [PRICES[i] for i in (2, 4, 0, 3, 1)]
        self.assertTrue(interval_ok(
            rows, "valid_from", "valid_to", **KW)[0])

    def test_nested_interval_does_not_hide_overlap(self):
        # The short middle interval ends before the third
        # starts, but the long first interval still covers it.
        rows = [{"s": 0, "e": 100}, {"s": 10, "e": 20},
                {"s": 30, "e": 40}]
        ok, bad = interval_ok(rows, "s", "e")
        self.assertFalse(ok)
        self.assertEqual(bad["violations"], 2)
        self.assertEqual(bad["other_row"], 0)

    def test_gap_above_max_gap_fails_boundary_passes(self):
        rows = [{"s": 0, "e": 10}, {"s": 25, "e": 30}]
        ok, bad = interval_ok(rows, "s", "e", max_gap=10)
        self.assertFalse(ok)
        self.assertEqual(bad["gap"], "15")
        self.assertTrue(
            interval_ok(rows, "s", "e", max_gap=15)[0])
        self.assertTrue(interval_ok(rows, "s", "e")[0])

    def test_continuous_coverage_max_gap_zero(self):
        ok, bad = interval_ok(changed(1, valid_from=120),
                              "valid_from", "valid_to", **KW)
        self.assertFalse(ok)
        self.assertIn("gap", bad["reason"])
        self.assertEqual(bad["gap"], "20")

    def test_open_end_overlaps_any_successor(self):
        rows = PRICES + [{"product": "a", "valid_from": 300,
                          "valid_to": None}]
        ok, bad = interval_ok(rows, "valid_from",
                              "valid_to", **KW)
        self.assertFalse(ok)
        self.assertIn("open-ended", bad["reason"])
        self.assertEqual(bad["other_row"], 2)

    def test_null_end_fails_unless_open_stated(self):
        ok, bad = interval_ok(PRICES, "valid_from",
                              "valid_to", group_cols="product")
        self.assertFalse(ok)
        self.assertIn("allow_open_end", bad["reason"])

    def test_end_at_or_before_start_fails(self):
        for end in (10, 5):
            ok, bad = interval_ok([{"s": 10, "e": end}],
                                  "s", "e")
            self.assertFalse(ok)
            self.assertIn("starts", bad["reason"])

    def test_closed_intervals_share_endpoint_is_overlap(self):
        rows = [{"s": 0, "e": 10}, {"s": 10, "e": 20}]
        ok, bad = interval_ok(rows, "s", "e",
                              end_inclusive=True)
        self.assertFalse(ok)
        self.assertIn("share an endpoint", bad["reason"])
        # A single point is a legitimate closed interval.
        self.assertTrue(interval_ok(
            [{"s": 5, "e": 5}], "s", "e",
            end_inclusive=True)[0])
        self.assertTrue(interval_ok(
            [{"s": 0, "e": 10}, {"s": 11, "e": 20}],
            "s", "e", end_inclusive=True, max_gap=1)[0])

    def test_composite_group_and_repr_identity(self):
        rows = [{"g": 1, "h": "x", "s": 0, "e": 10},
                {"g": True, "h": "x", "s": 5, "e": 15},
                {"g": 1, "h": "y", "s": 5, "e": 15}]
        self.assertTrue(interval_ok(
            rows, "s", "e", group_cols=["g", "h"])[0])
        self.assertFalse(interval_ok(
            rows, "s", "e", group_cols="h")[0])

    def test_none_group_is_a_group_nan_group_fails(self):
        rows = [{"g": None, "s": 0, "e": 10},
                {"g": None, "s": 5, "e": 15}]
        self.assertFalse(
            interval_ok(rows, "s", "e", group_cols="g")[0])
        ok, bad = interval_ok(
            [{"g": float("nan"), "s": 0, "e": 10}],
            "s", "e", group_cols="g")
        self.assertFalse(ok)
        self.assertIn("NaN", bad["reason"])

    def test_bad_values_fail_with_row_named(self):
        for value in (None, True, "2026-01-01", float("nan"),
                      float("inf")):
            ok, bad = interval_ok([{"s": value, "e": 10}],
                                  "s", "e")
            self.assertFalse(ok, value)
            self.assertEqual(bad["row"], 0)
        ok, bad = interval_ok([{"s": 0, "e": "later"}],
                              "s", "e")
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "e")

    def test_missing_column_and_non_dict_fail(self):
        ok, bad = interval_ok([{"s": 0}], "s", "e")
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "e")
        ok, bad = interval_ok([("not", "a dict")], "s", "e")
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "row is not a dict")

    def test_empty_batch_is_no_evidence(self):
        ok, bad = interval_ok([], "s", "e")
        self.assertFalse(ok)
        self.assertIn("no rows", bad["reason"])
        self.assertTrue(
            interval_ok([], "s", "e", allow_empty=True)[0])

    def test_datetimes_and_timedelta_max_gap(self):
        base = datetime(2026, 1, 1)
        rows = [
            {"s": base, "e": base + timedelta(days=10)},
            {"s": base + timedelta(days=12),
             "e": base + timedelta(days=20)},
        ]
        self.assertTrue(interval_ok(
            rows, "s", "e",
            max_gap=timedelta(days=2))[0])
        ok, bad = interval_ok(
            rows, "s", "e", max_gap=timedelta(days=1))
        self.assertFalse(ok)
        self.assertEqual(bad["gap"], "datetime.timedelta(days=2)")
        # A numeric max_gap against datetime gaps fails naming
        # the units instead of guessing.
        ok, bad = interval_ok(rows, "s", "e", max_gap=5)
        self.assertFalse(ok)
        self.assertIn("units", bad["reason"])

    def test_mixed_kinds_fail_as_incomparable(self):
        rows = [{"s": 0, "e": 10},
                {"s": datetime(2026, 1, 1),
                 "e": datetime(2026, 1, 2)}]
        ok, bad = interval_ok(rows, "s", "e")
        self.assertFalse(ok)
        self.assertIn("cannot be compared", bad["reason"])
        ok, bad = interval_ok(
            [{"s": 0, "e": datetime(2026, 1, 1)}], "s", "e")
        self.assertFalse(ok)
        self.assertIn("cannot be compared", bad["reason"])

    def test_exact_rational_gap(self):
        rows = [{"s": 0.0, "e": 0.1}, {"s": 0.3, "e": 0.4}]
        stats = interval_stats(rows, "s", "e")
        self.assertEqual(stats["smallest_gap"],
                         Fraction(0.3) - Fraction(0.1))
        self.assertNotEqual(stats["smallest_gap"],
                            Fraction(1, 5))
        self.assertFalse(interval_ok(
            rows, "s", "e",
            max_gap=Fraction(199, 1000))[0])
        self.assertTrue(interval_ok(
            rows, "s", "e",
            max_gap=stats["smallest_gap"])[0])

    def test_stats_without_verdict(self):
        stats = interval_stats(PRICES, "valid_from",
                               "valid_to", **KW)
        self.assertEqual(stats["rows"], 5)
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["intervals"], 5)
        self.assertEqual(stats["comparisons"], 3)
        self.assertEqual(stats["overlaps"], 0)
        self.assertEqual(stats["open_ended"], 2)
        self.assertEqual(stats["smallest_gap"], Fraction(0))
        self.assertEqual(stats["largest_gap"], Fraction(0))
        self.assertIsNone(stats["first_violation_row"])
        bad = interval_stats(changed(0, valid_to=150),
                             "valid_from", "valid_to", **KW)
        self.assertEqual(bad["overlaps"], 1)
        self.assertEqual(bad["first_violation_row"], 1)
        with self.assertRaises(ValueError):
            interval_stats([{"s": 0}], "s", "e")

    def test_bad_statements_raise(self):
        cases = [
            lambda: interval_ok(PRICES, "s", "s"),
            lambda: interval_ok(PRICES, "", "e"),
            lambda: interval_ok(PRICES, "s", "e",
                                group_cols=[]),
            lambda: interval_ok(PRICES, "s", "e",
                                group_cols=["g", "g"]),
            lambda: interval_ok(PRICES, "s", "e",
                                group_cols="s"),
            lambda: interval_ok(PRICES, "s", "e", max_gap=-1),
            lambda: interval_ok(PRICES, "s", "e",
                                max_gap="soon"),
            lambda: interval_ok(PRICES, "s", "e",
                                end_inclusive="yes"),
            lambda: interval_ok(PRICES, "s", "e",
                                end_inclusive=True, max_gap=0),
        ]
        for call in cases:
            with self.assertRaises(ValueError):
                call()

    def test_contract_factory_and_snapshot(self):
        groups = ["product"]
        contract = interval_contract(
            "valid_from", "valid_to", group_cols=groups,
            max_gap=0, allow_open_end=True)
        groups.append("valid_from")
        self.assertTrue(contract.requires(PRICES))
        self.assertFalse(contract.requires([{"product": "a"}]))
        self.assertTrue(contract.ensures(PRICES, PRICES))
        self.assertFalse(contract.ensures(
            PRICES, changed(0, valid_to=150)))

    def test_contract_catches_faulty_publish(self):
        def extend_first(rows):
            out = [dict(r) for r in rows]
            out[0]["valid_to"] = 150
            return out

        contract = interval_contract(
            "valid_from", "valid_to", **KW)
        report = check(
            extend_first,
            [lambda rng: [dict(r) for r in PRICES]],
            cases=5, seed=1, contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_violations_count_whole_batch(self):
        rows = [{"g": "a", "s": 0, "e": 100},
                {"g": "a", "s": 10, "e": 20},
                {"g": "b", "s": 0, "e": 100},
                {"g": "b", "s": 10, "e": 20}]
        ok, bad = interval_ok(rows, "s", "e", group_cols="g")
        self.assertFalse(ok)
        self.assertEqual(bad["violations"], 2)
        self.assertEqual(bad["groups"], 2)

    def test_gap_measured_from_furthest_end(self):
        # Coverage reaches 100 through the long interval, so
        # the next start at 105 leaves a gap of 5, not 85.
        rows = [{"s": 0, "e": 100}, {"s": 10, "e": 20},
                {"s": 105, "e": 110}]
        stats = interval_stats(rows, "s", "e")
        self.assertEqual(stats["largest_gap"], Fraction(5))
        self.assertEqual(stats["overlaps"], 1)


if __name__ == "__main__":
    unittest.main()
