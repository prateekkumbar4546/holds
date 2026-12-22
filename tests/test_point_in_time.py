import os
import sys
import unittest
from datetime import datetime, timedelta

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from holds import (Verdict, check, check_point_in_time, ints,
                   point_in_time_contract, point_in_time_ok)

COLS = {"traffic": "traffic_observed_at",
        "weather": "weather_observed_at"}


def row(event=100, traffic_at=90, weather_at=95):
    return {"event_time": event, "traffic": 0.4,
            "traffic_observed_at": traffic_at, "weather": 21.0,
            "weather_observed_at": weather_at}


class TestPointInTime(unittest.TestCase):
    def test_observed_before_event_passes(self):
        report = check_point_in_time([row(), row(200, 150, 199)],
                                     "event_time", COLS)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 2)

    def test_future_feature_caught_and_named(self):
        report = check_point_in_time([row(), row(100, 90, 101)],
                                     "event_time", COLS)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["feature"], "weather")
        self.assertEqual(report.counterexample["row"], 1)
        self.assertIn("future leakage",
                      report.counterexample["reason"])

    def test_observed_exactly_at_event_passes(self):
        ok, _ = point_in_time_ok([row(100, 100, 100)],
                                 "event_time", COLS)
        self.assertTrue(ok)

    def test_lag_moves_the_deadline(self):
        rows = [row(100, 95, 90)]
        ok, _ = point_in_time_ok(rows, "event_time", COLS, lag=5)
        self.assertTrue(ok)
        ok, counterexample = point_in_time_ok(
            rows, "event_time", COLS, lag=6)
        self.assertFalse(ok)
        self.assertEqual(counterexample["feature"], "traffic")

    def test_stale_feature_caught_at_max_age(self):
        rows = [row(100, 70, 95)]
        ok, _ = point_in_time_ok(rows, "event_time", COLS,
                                 max_age=30)
        self.assertTrue(ok)
        ok, counterexample = point_in_time_ok(
            rows, "event_time", COLS, max_age=29)
        self.assertFalse(ok)
        self.assertIn("stale", counterexample["reason"])

    def test_unknown_timing_fails(self):
        for bad in (row(100, None, 90), row(None, 90, 90),
                    row(100, float("nan"), 90)):
            ok, _ = point_in_time_ok([bad], "event_time", COLS)
            self.assertFalse(ok)

    def test_missing_columns_fail(self):
        incomplete = row()
        del incomplete["weather_observed_at"]
        ok, counterexample = point_in_time_ok(
            [incomplete], "event_time", COLS)
        self.assertFalse(ok)
        self.assertEqual(counterexample["column"],
                         "weather_observed_at")
        incomplete = row()
        del incomplete["traffic"]
        ok, _ = point_in_time_ok([incomplete], "event_time", COLS)
        self.assertFalse(ok)

    def test_datetimes_with_timedelta_bounds(self):
        event = datetime(2026, 12, 22, 12, 0)
        rows = [{"event_time": event, "traffic": 0.4,
                 "traffic_observed_at": event - timedelta(minutes=3),
                 "weather": 21.0,
                 "weather_observed_at": event - timedelta(hours=2)}]
        ok, _ = point_in_time_ok(
            rows, "event_time", COLS, lag=timedelta(minutes=3),
            max_age=timedelta(hours=2))
        self.assertTrue(ok)
        ok, counterexample = point_in_time_ok(
            rows, "event_time", COLS, lag=timedelta(minutes=4))
        self.assertFalse(ok)
        self.assertEqual(counterexample["feature"], "traffic")

    def test_incomparable_times_fail_not_crash(self):
        rows = [row(100, "yesterday", 90)]
        ok, counterexample = point_in_time_ok(rows, "event_time",
                                              COLS)
        self.assertFalse(ok)
        self.assertIn("not comparable", counterexample["reason"])

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            point_in_time_ok([row()], "event_time", {})
        with self.assertRaises(ValueError):
            point_in_time_ok([row()], "event_time", COLS, lag=-1)
        with self.assertRaises(ValueError):
            point_in_time_ok([row()], "event_time", COLS,
                             max_age=timedelta(minutes=-1))

    def test_contract_catches_a_future_join(self):
        def build(n):
            # The bug: traffic is joined as of one tick after the
            # event, the classic offline-only feature.
            return [row(100 + i, 101 + i, 90 + i)
                    for i in range(n)]

        contract = point_in_time_contract("event_time", COLS,
                                          name="build")
        report = check(build, [ints(1, 5)], cases=20, seed=1,
                       contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_contract_holds_for_in_time_rows(self):
        def build(n):
            return [row(100 + i, 90 + i, 95 + i)
                    for i in range(n)]

        contract = point_in_time_contract("event_time", COLS,
                                          name="build")
        report = check(build, [ints(0, 5)], cases=20, seed=1,
                       contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)


if __name__ == "__main__":
    unittest.main()
