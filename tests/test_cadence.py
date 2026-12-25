"""Cadence contracts: successive events in each group sit
within a stated largest gap and above a stated smallest
gap, with expected groups and a coverage window stated,
exact over the rows given."""
import unittest
from datetime import datetime, timedelta
from decimal import Decimal
from fractions import Fraction

from holds import (Verdict, cadence_contract, cadence_ok,
                   cadence_stats, check, check_cadence)

HEARTBEATS = (
    [{"store": "a", "minute": m}
     for m in (0, 15, 30, 45, 60)]
    + [{"store": "b", "minute": m}
       for m in (0, 15, 30, 45, 60)])
KW = dict(group_cols="store", min_gap=5,
          expected_groups=["a", "b"], window=(0, 60))


def without(store, minute):
    return [r for r in HEARTBEATS
            if not (r["store"] == store
                    and r["minute"] == minute)]


class TestCadence(unittest.TestCase):
    def test_clean_rows_pass_and_report(self):
        report = check_cadence(HEARTBEATS, "minute", 15, **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 10)
        self.assertTrue(any("groups=2" in note
                            and "comparisons=8" in note
                            and "edge_comparisons=4" in note
                            for note in report.notes))
        ok, bad = cadence_ok(HEARTBEATS, "minute", 15, **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_stall_names_group_and_both_rows(self):
        # The latest row is still at minute 60, so freshness
        # passes; the hole in the middle is the failure.
        ok, bad = cadence_ok(without("a", 30), "minute", 15,
                             **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'a'"})
        self.assertEqual(bad["other_time"], "15")
        self.assertEqual(bad["time"], "45")
        self.assertEqual(bad["gap"], "30")
        self.assertEqual(bad["stated"]["max_gap"], "15")
        self.assertEqual(bad["violations"], 1)

    def test_gap_at_max_gap_passes_above_fails(self):
        rows = [{"t": 0}, {"t": 15}]
        self.assertTrue(cadence_ok(rows, "t", 15)[0])
        ok, bad = cadence_ok([{"t": 0}, {"t": 16}], "t", 15)
        self.assertFalse(ok)
        self.assertIn("max_gap", bad["reason"])

    def test_burst_below_min_gap_fails_boundary_passes(self):
        rows = [{"t": 0}, {"t": 5}, {"t": 20}]
        self.assertTrue(
            cadence_ok(rows, "t", 15, min_gap=5)[0])
        ok, bad = cadence_ok(
            HEARTBEATS + [{"store": "a", "minute": 30}],
            "minute", 15, **KW)
        self.assertFalse(ok)
        self.assertIn("min_gap", bad["reason"])
        self.assertEqual(bad["gap"], "0")

    def test_duplicate_times_counted_without_min_gap(self):
        rows = [{"t": 0}, {"t": 0}, {"t": 10}]
        self.assertTrue(cadence_ok(rows, "t", 15)[0])
        stats = cadence_stats(rows, "t", 15)
        self.assertEqual(stats["duplicate_times"], 1)
        self.assertEqual(stats["smallest_gap"], Fraction(0))

    def test_same_times_other_group_pass(self):
        rows = [{"g": "a", "t": 0}, {"g": "a", "t": 10},
                {"g": "b", "t": 0}, {"g": "b", "t": 10}]
        self.assertTrue(cadence_ok(
            rows, "t", 15, group_cols="g", min_gap=5)[0])
        self.assertFalse(cadence_ok(
            rows, "t", 15, min_gap=5)[0])

    def test_rows_may_arrive_out_of_order(self):
        rows = [HEARTBEATS[i]
                for i in (9, 0, 7, 2, 5, 4, 1, 8, 3, 6)]
        self.assertTrue(
            cadence_ok(rows, "minute", 15, **KW)[0])

    def test_expected_group_missing_fails(self):
        rows = [r for r in HEARTBEATS if r["store"] == "a"]
        ok, bad = cadence_ok(rows, "minute", 15, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'b'"})
        self.assertIsNone(bad["row"])
        self.assertIn("expected group has no rows",
                      bad["reason"])
        stats = cadence_stats(rows, "minute", 15, **KW)
        self.assertEqual(stats["missing_groups"],
                         [{"store": "'b'"}])

    def test_extra_group_passes_but_is_judged(self):
        rows = HEARTBEATS + [{"store": "c", "minute": m}
                             for m in (0, 15, 30, 45, 60)]
        self.assertTrue(
            cadence_ok(rows, "minute", 15, **KW)[0])
        rows = HEARTBEATS + [{"store": "c", "minute": 0},
                             {"store": "c", "minute": 60}]
        self.assertFalse(
            cadence_ok(rows, "minute", 15, **KW)[0])

    def test_window_edges_fail_late_start_early_end(self):
        rows = [r for r in HEARTBEATS
                if not (r["store"] == "a"
                        and r["minute"] in (0, 15))]
        ok, bad = cadence_ok(rows, "minute", 15, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["edge"], "window start")
        self.assertEqual(bad["gap"], "30")
        # A first event exactly max_gap after the start is
        # boundary, not a violation, on its own.
        rows = [{"t": 15}, {"t": 30}, {"t": 45}]
        self.assertTrue(cadence_ok(
            rows, "t", 15, window=(0, 60))[0])
        ok, bad = cadence_ok(without("b", 60), "minute", 15,
                             **{**KW, "window": (0, 75)})
        self.assertFalse(ok)
        self.assertIn("window end",
                      bad["reason"] + bad.get("edge", ""))

    def test_event_outside_window_fails(self):
        for minute in (-15, 75):
            rows = HEARTBEATS + [{"store": "a",
                                  "minute": minute}]
            ok, bad = cadence_ok(rows, "minute", 15, **KW)
            self.assertFalse(ok, minute)
            self.assertIn("outside the stated window",
                          bad["reason"])

    def test_no_window_no_edge_statement(self):
        # Without a window, coverage beginning and ending
        # when it should is not stated; only gaps judge.
        rows = [{"t": 1_000}, {"t": 1_010}]
        self.assertTrue(cadence_ok(rows, "t", 15)[0])

    def test_group_values_compare_by_repr(self):
        rows = [{"g": 1, "t": 0}, {"g": True, "t": 0},
                {"g": 1.0, "t": 0}, {"g": "1", "t": 0},
                {"g": None, "t": 0}]
        stats = cadence_stats(rows, "t", 15, group_cols="g")
        self.assertEqual(stats["groups"], 5)
        ok, bad = cadence_ok(
            [{"g": float("nan"), "t": 0}], "t", 15,
            group_cols="g")
        self.assertFalse(ok)
        self.assertIn("NaN", bad["reason"])

    def test_composite_group_columns_and_expected(self):
        rows = [{"site": "x", "dev": "a", "t": 0},
                {"site": "x", "dev": "a", "t": 10},
                {"site": "y", "dev": "a", "t": 0},
                {"site": "y", "dev": "a", "t": 10}]
        self.assertTrue(cadence_ok(
            rows, "t", 15, group_cols=["site", "dev"],
            expected_groups=[("x", "a"),
                             {"site": "y", "dev": "a"}])[0])

    def test_null_bool_string_nan_infinity_fail(self):
        for value in (None, True, "10", float("nan"),
                      float("inf")):
            ok, bad = cadence_ok(
                [{"t": 0}, {"t": value}], "t", 15)
            self.assertFalse(ok, value)
            self.assertEqual(bad["row"], 1)

    def test_missing_column_and_non_dict_fail(self):
        ok, bad = cadence_ok([{"t": 0}], "t", 15,
                             group_cols="g")
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "missing column")
        ok, bad = cadence_ok([{"t": 0}, 7], "t", 15)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "row is not a dict")
        with self.assertRaises(ValueError):
            cadence_stats([{"t": 0}], "t", 15,
                          group_cols="g")

    def test_exact_rational_gaps(self):
        rows = [{"t": Decimal("0.1")},
                {"t": Decimal("0.3")}]
        stats = cadence_stats(rows, "t", Decimal("0.2"))
        self.assertEqual(stats["largest_gap"],
                         Fraction(1, 5))
        self.assertTrue(cadence_ok(
            rows, "t", Decimal("0.2"))[0])

    def test_datetime_times_and_timedelta_bounds(self):
        start = datetime(2026, 1, 1)
        rows = [{"t": start + timedelta(minutes=m)}
                for m in (0, 15, 30)]
        self.assertTrue(cadence_ok(
            rows, "t", timedelta(minutes=15),
            min_gap=timedelta(minutes=5),
            window=(start,
                    start + timedelta(minutes=45)))[0])
        stats = cadence_stats(rows, "t",
                              timedelta(minutes=15))
        self.assertEqual(stats["largest_gap"],
                         timedelta(minutes=15))

    def test_mixed_kinds_fail_as_incomparable(self):
        rows = [{"t": 0},
                {"t": datetime(2026, 1, 1)}]
        ok, bad = cadence_ok(rows, "t", 15)
        self.assertFalse(ok)
        self.assertIn("cannot be compared", bad["reason"])

    def test_bounds_wrong_units_fail(self):
        rows = [{"t": 0}, {"t": 10}]
        ok, bad = cadence_ok(
            rows, "t", timedelta(minutes=15))
        self.assertFalse(ok)
        self.assertIn("units of the times", bad["reason"])
        ok, bad = cadence_ok(
            rows, "t", 15, window=(datetime(2026, 1, 1),
                                   datetime(2026, 1, 2)))
        self.assertFalse(ok)
        self.assertIn("window", bad["reason"])

    def test_empty_fails_unless_stated(self):
        ok, bad = cadence_ok([], "t", 15)
        self.assertFalse(ok)
        self.assertIn("no rows", bad["reason"])
        self.assertTrue(
            cadence_ok([], "t", 15, allow_empty=True)[0])

    def test_single_row_group_carries_no_evidence(self):
        report = check_cadence(
            [{"g": "a", "t": 0}, {"g": "b", "t": 0}],
            "t", 15, group_cols="g")
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertTrue(any("no successive pair" in note
                            for note in report.notes))
        # A window gives even a single row edge evidence.
        report = check_cadence(
            [{"t": 30}], "t", 15, window=(15, 45))
        self.assertFalse(any("no successive pair" in note
                             for note in report.notes))

    def test_stats_without_verdict(self):
        stats = cadence_stats(without("a", 30), "minute",
                              15, **KW)
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["comparisons"], 7)
        self.assertEqual(stats["gap_violations"], 1)
        self.assertEqual(stats["largest_gap"], Fraction(30))
        self.assertEqual(stats["smallest_gap"],
                         Fraction(15))
        self.assertIsNotNone(stats["first_violation_row"])

    def test_bad_statements_raise(self):
        rows = [{"t": 0}]
        for call in (
                lambda: cadence_ok(rows, "", 15),
                lambda: cadence_ok(rows, "t", -1),
                lambda: cadence_ok(rows, "t", None),
                lambda: cadence_ok(rows, "t", 15,
                                   min_gap=20),
                lambda: cadence_ok(
                    rows, "t", 15,
                    min_gap=timedelta(minutes=5)),
                lambda: cadence_ok(rows, "t", 15,
                                   group_cols="t"),
                lambda: cadence_ok(rows, "t", 15,
                                   group_cols=["g", "g"]),
                lambda: cadence_ok(
                    rows, "t", 15,
                    expected_groups=["a"]),
                lambda: cadence_ok(rows, "t", 15,
                                   window=(60, 0)),
                lambda: cadence_ok(rows, "t", 15,
                                   window=(0, 0)),
                lambda: cadence_ok(rows, "t", 15,
                                   window=(0,)),
                lambda: cadence_ok(rows, "t", 15,
                                   window=("0", 60)),
                lambda: cadence_ok(
                    rows, "t", 15, window=(0, 60),
                    allow_empty=True),
                lambda: cadence_ok(rows, "t", 15,
                                   allow_empty="yes"),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_contract_factory_and_snapshot(self):
        expected = ["a", "b"]
        contract = cadence_contract(
            "minute", 15, group_cols="store", min_gap=5,
            expected_groups=expected, window=(0, 60),
            name="publish_heartbeats")
        expected.append("c")
        self.assertTrue(contract.requires(HEARTBEATS))
        self.assertFalse(contract.requires([{"minute": 0}]))
        self.assertTrue(
            contract.ensures(HEARTBEATS, HEARTBEATS))
        self.assertFalse(contract.ensures(
            HEARTBEATS, without("a", 30)))

        def publish(rows):
            return [dict(r) for r in rows]

        report = check(
            publish,
            [lambda rng: [dict(r) for r in HEARTBEATS]],
            cases=20, seed=3, contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_zero_bounds_of_either_kind(self):
        rows = [{"t": 0}, {"t": 10}]
        self.assertTrue(cadence_ok(
            rows, "t", 15, min_gap=timedelta(0))[0])
        with self.assertRaises(ValueError):
            cadence_ok(rows, "t", 0,
                       min_gap=timedelta(minutes=5))

    def test_contract_snapshots_generators(self):
        contract = cadence_contract(
            "minute", 15,
            group_cols=(c for c in ["store"]),
            min_gap=5,
            expected_groups=(g for g in ["a", "b"]),
            window=(b for b in (0, 60)))
        self.assertTrue(
            contract.ensures(HEARTBEATS, HEARTBEATS))
        self.assertTrue(
            contract.ensures(HEARTBEATS, HEARTBEATS))

    def test_report_note_states_the_limit(self):
        report = check_cadence(HEARTBEATS, "minute", 15,
                               **KW)
        self.assertTrue(any(
            "regular is not thereby correct" in note
            for note in report.notes))


if __name__ == "__main__":
    unittest.main()
