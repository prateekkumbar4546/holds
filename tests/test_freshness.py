import copy
import math
import os
import sys
import unittest
from datetime import datetime, timedelta, timezone

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "examples"))

from holds import (Verdict, check, check_freshness,
                   freshness_contract, freshness_ok,
                   freshness_stats)
from dataframe_contracts import EVENT_AS_OF, EVENTS, publish_events

ROWS = [{"store": "a", "event_time": 990},
        {"store": "b", "event_time": 975},
        {"store": "a", "event_time": 800}]


def fresh(rows=ROWS, **kwargs):
    kwargs.setdefault("group_cols", "store")
    return freshness_ok(rows, "event_time", 1000, 60, **kwargs)


class TestFreshness(unittest.TestCase):
    def test_fresh_table_passes_with_evidence_in_notes(self):
        report = check_freshness(ROWS, "event_time", 1000, 60,
                                 group_cols="store",
                                 expected_groups=["a", "b"])
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 3)
        self.assertIn("age=10", report.notes[-1])
        self.assertIn("missing_groups=0", report.notes[-1])
        self.assertIn("stalest_age=25", report.notes[-1])
        self.assertIn("whether the timestamps tell the truth",
                      report.notes[0])

    def test_overall_boundary_passes_and_beyond_fails(self):
        ok, bad = freshness_ok([{"t": 940}], "t", 1000, 60)
        self.assertTrue(ok, bad)
        ok, bad = freshness_ok([{"t": 939}], "t", 1000, 60)
        self.assertFalse(ok)
        self.assertEqual(bad["latest"], "939")
        self.assertEqual(bad["age"], "61")
        self.assertEqual(bad["max_age"], "60")
        self.assertEqual(bad["latest_row"], 0)

    def test_empty_table_is_not_fresh(self):
        ok, bad = fresh(rows=[], expected_groups=["a"])
        self.assertFalse(ok)
        self.assertIn("no rows", bad["reason"])
        stats = freshness_stats([], "event_time", 1000,
                                group_cols="store",
                                expected_groups=["a"])
        self.assertIsNone(stats["latest"])
        self.assertIsNone(stats["age"])
        self.assertEqual(stats["missing_groups"],
                         [{"store": "'a'"}])

    def test_stale_group_fails_while_table_looks_fresh(self):
        # The headline case: store a reported 10 minutes ago,
        # store b stopped 200 minutes ago, and the overall
        # latest row hides it. The failure names store b.
        rows = [{"store": "a", "event_time": 990},
                {"store": "b", "event_time": 800}]
        ok, bad = fresh(rows=rows)
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'b'"})
        self.assertEqual(bad["group_age"], "200")
        self.assertEqual(bad["age"], "10")
        self.assertEqual(bad["stale_groups"], 1)

    def test_group_boundary_and_old_rows_do_not_hurt(self):
        rows = [{"store": "a", "event_time": 100},
                {"store": "a", "event_time": 940},
                {"store": "b", "event_time": 1000}]
        ok, bad = fresh(rows=rows)
        self.assertTrue(ok, bad)

    def test_missing_expected_group_fails(self):
        ok, bad = fresh(expected_groups=["a", "b", "c"])
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'c'"})
        self.assertEqual(bad["missing_groups"], 1)
        self.assertEqual(bad["expected_groups"], 3)

    def test_expected_group_present_but_stale_is_stale(self):
        rows = ROWS + [{"store": "c", "event_time": 900}]
        ok, bad = fresh(rows=rows,
                        expected_groups=["a", "b", "c"])
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'c'"})
        self.assertEqual(bad["missing_groups"], 0)
        self.assertIn("older than max_age", bad["reason"])

    def test_extra_groups_pass_unless_stated_otherwise(self):
        rows = ROWS + [{"store": "z", "event_time": 999}]
        ok, bad = fresh(rows=rows, expected_groups=["a", "b"])
        self.assertTrue(ok, bad)
        ok, bad = fresh(rows=rows, expected_groups=["a", "b"],
                        allow_extra_groups=False)
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'z'"})

    def test_future_row_beyond_skew_fails(self):
        rows = [{"store": "a", "event_time": 1006}]
        ok, bad = fresh(rows=rows, max_future_skew=5)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 0)
        self.assertEqual(bad["ahead"], "6")
        self.assertEqual(bad["group"], {"store": "'a'"})
        # Boundary included, and zero skew by default.
        ok, bad = fresh(rows=[{"store": "a",
                               "event_time": 1005}],
                        max_future_skew=5)
        self.assertTrue(ok, bad)
        ok, bad = fresh(rows=[{"store": "a",
                               "event_time": 1001}])
        self.assertFalse(ok)

    def test_future_row_cannot_mask_a_stalled_feed(self):
        rows = [{"store": "a", "event_time": 800},
                {"store": "a", "event_time": 1030}]
        ok, bad = fresh(rows=rows, max_future_skew=5)
        self.assertFalse(ok)
        self.assertIn("ahead of as_of", bad["reason"])
        # Stating no skew bound is the caller's explicit
        # choice; the future row is still reported in stats.
        ok, bad = fresh(rows=rows, max_future_skew=None)
        self.assertTrue(ok, bad)
        stats = freshness_stats(rows, "event_time", 1000,
                                group_cols="store")
        self.assertEqual(stats["future_rows"], 1)
        self.assertEqual(stats["max_future"], 30)

    def test_first_skew_violation_is_named(self):
        rows = [{"t": 1003}, {"t": 1009}, {"t": 1012}]
        ok, bad = freshness_ok(rows, "t", 1000, 60,
                               max_future_skew=5)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 1)
        self.assertEqual(bad["future_rows"], 3)

    def test_datetimes_with_timedelta_bounds(self):
        as_of = datetime(2026, 12, 24, 6, 0)
        rows = [{"store": "a",
                 "t": datetime(2026, 12, 24, 5, 30)},
                {"store": "b",
                 "t": datetime(2026, 12, 24, 4, 0)}]
        ok, bad = freshness_ok(rows, "t", as_of,
                               timedelta(hours=1),
                               group_cols="store")
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'b'"})
        self.assertEqual(bad["group_age"],
                         "datetime.timedelta(seconds=7200)")
        # The default zero skew works for datetime ages, and
        # a stated timedelta skew admits honest clock drift.
        rows[1]["t"] = datetime(2026, 12, 24, 6, 0, 30)
        ok, bad = freshness_ok(rows, "t", as_of,
                               timedelta(hours=1),
                               group_cols="store")
        self.assertFalse(ok)
        ok, bad = freshness_ok(
            rows, "t", as_of, timedelta(hours=1),
            group_cols="store",
            max_future_skew=timedelta(minutes=1))
        self.assertTrue(ok, bad)

    def test_naive_and_aware_times_do_not_compare(self):
        rows = [{"t": datetime(2026, 12, 24, 5, 0)}]
        as_of = datetime(2026, 12, 24, 6, 0,
                         tzinfo=timezone.utc)
        ok, bad = freshness_ok(rows, "t", as_of,
                               timedelta(hours=1))
        self.assertFalse(ok)
        self.assertIn("not comparable", bad["reason"])
        self.assertEqual(bad["row"], 0)

    def test_bad_times_fail_with_the_row_named(self):
        for value in (None, True, math.nan, math.inf,
                      "2026-12-24T05:00:00"):
            rows = [{"store": "a", "event_time": value}]
            ok, bad = fresh(rows=rows)
            self.assertFalse(ok, value)
            self.assertEqual(bad["row"], 0)
            self.assertEqual(bad["column"], "event_time")

    def test_missing_columns_and_non_dict_rows_fail(self):
        ok, bad = fresh(rows=[{"store": "a"}])
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "event_time")
        ok, bad = fresh(rows=[{"event_time": 990}])
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "store")
        ok, bad = fresh(rows=[("a", 990)])
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "row is not a dict")

    def test_none_group_is_a_group_and_nan_group_fails(self):
        rows = ROWS + [{"store": None, "event_time": 995}]
        ok, bad = fresh(rows=rows,
                        expected_groups=["a", "b", None])
        self.assertTrue(ok, bad)
        rows = [{"store": math.nan, "event_time": 995}]
        ok, bad = fresh(rows=rows)
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "store")

    def test_group_values_compare_by_repr(self):
        rows = [{"store": value, "event_time": 990}
                for value in (1, True, 1.0, "1")]
        ok, bad = fresh(rows=rows,
                        expected_groups=[1, True, 1.0, "1"])
        self.assertTrue(ok, bad)
        stats = freshness_stats(rows, "event_time", 1000,
                                group_cols="store")
        self.assertEqual(len(stats["groups"]), 4)
        ok, bad = fresh(rows=rows[:3],
                        expected_groups=[1, True, 1.0, "1"])
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'1'"})

    def test_composite_groups_and_expected_forms(self):
        rows = [{"store": "a", "region": "n",
                 "event_time": 990},
                {"store": "a", "region": "s",
                 "event_time": 800}]
        ok, bad = freshness_ok(
            rows, "event_time", 1000, 60,
            group_cols=["store", "region"],
            expected_groups=[("a", "n"),
                             {"store": "a", "region": "s"}])
        self.assertFalse(ok)
        self.assertEqual(bad["group"],
                         {"store": "'a'", "region": "'s'"})
        ok, bad = freshness_ok(
            rows[:1], "event_time", 1000, 60,
            group_cols=["store", "region"],
            expected_groups=[("a", "n"), ("a", "s")])
        self.assertFalse(ok)
        self.assertIn("no rows", bad["reason"])

    def test_row_order_does_not_change_the_verdict(self):
        rows = [{"store": "b", "event_time": 800},
                {"store": "a", "event_time": 990}]
        ok, bad = fresh(rows=rows)
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'b'"})
        ok, bad = fresh(rows=list(reversed(ROWS)))
        self.assertTrue(ok, bad)

    def test_multiple_stale_groups_are_counted(self):
        rows = [{"store": "a", "event_time": 990},
                {"store": "b", "event_time": 800},
                {"store": "c", "event_time": 700}]
        ok, bad = fresh(rows=rows)
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'b'"})
        self.assertEqual(bad["stale_groups"], 2)

    def test_stats_arithmetic(self):
        rows = ROWS + [{"store": "z", "event_time": 1004}]
        stats = freshness_stats(rows, "event_time", 1000,
                                group_cols="store",
                                expected_groups=["a", "b", "c"])
        self.assertEqual(stats["rows"], 4)
        self.assertEqual(stats["latest"], 1004)
        self.assertEqual(stats["earliest"], 800)
        self.assertEqual(stats["age"], -4)
        self.assertEqual(stats["future_rows"], 1)
        self.assertEqual(stats["max_future"], 4)
        self.assertEqual(stats["expected_groups"], 3)
        self.assertEqual(stats["missing_groups"],
                         [{"store": "'c'"}])
        self.assertEqual(stats["unexpected_groups"],
                         [{"store": "'z'"}])
        self.assertEqual(stats["stalest_group"],
                         {"store": "'b'"})
        self.assertEqual(stats["stalest_age"], 25)
        group_a = stats["groups"][0]
        self.assertEqual(group_a["rows"], 2)
        self.assertEqual(group_a["latest"], 990)
        self.assertEqual(group_a["age"], 10)

    def test_stats_raises_on_malformed_rows(self):
        with self.assertRaises(ValueError):
            freshness_stats([{"store": "a"}], "event_time",
                            1000, group_cols="store")

    def test_bound_kind_mismatch_is_a_counterexample(self):
        ok, bad = freshness_ok([{"t": 990}], "t", 1000,
                               timedelta(hours=1))
        self.assertFalse(ok)
        self.assertIn("max_age is not comparable",
                      bad["reason"])
        ok, bad = freshness_ok(
            [{"t": 1009}], "t", 1000, 60,
            max_future_skew=timedelta(minutes=1))
        self.assertFalse(ok)
        self.assertIn("max_future_skew is not comparable",
                      bad["reason"])

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            freshness_ok(ROWS, "event_time", 1000, -1)
        with self.assertRaises(ValueError):
            freshness_ok(ROWS, "event_time", 1000, None)
        with self.assertRaises(ValueError):
            freshness_ok(ROWS, "event_time", 1000, True)
        with self.assertRaises(ValueError):
            fresh(max_future_skew=-5)
        with self.assertRaises(ValueError):
            freshness_ok(ROWS, "event_time", None, 60)
        with self.assertRaises(ValueError):
            freshness_ok(ROWS, "event_time", "now", 60)
        with self.assertRaises(ValueError):
            freshness_ok(ROWS, "", 1000, 60)
        with self.assertRaises(ValueError):
            fresh(expected_groups=["a", "a"])
        with self.assertRaises(ValueError):
            fresh(expected_groups=[])
        with self.assertRaises(ValueError):
            fresh(expected_groups=[math.nan])
        with self.assertRaises(ValueError):
            freshness_ok(ROWS, "event_time", 1000, 60,
                         expected_groups=["a"])
        with self.assertRaises(ValueError):
            fresh(allow_extra_groups=False)
        with self.assertRaises(ValueError):
            freshness_ok(ROWS, "event_time", 1000, 60,
                         group_cols=["store", "store"])
        with self.assertRaises(ValueError):
            freshness_ok(ROWS, "event_time", 1000, 60,
                         group_cols="event_time")
        with self.assertRaises(ValueError):
            freshness_ok(ROWS, "event_time", 1000, 60,
                         group_cols=["store", "region"],
                         expected_groups=["a"])

    def test_contract_snapshots_expected_groups(self):
        expected = ["a", "b"]
        contract = freshness_contract(
            "event_time", as_of=1000, max_age=60,
            group_cols="store", expected_groups=expected)
        expected.append("c")
        self.assertTrue(contract.ensures(ROWS, ROWS))
        self.assertFalse(contract.requires([{"store": "a"}]))
        self.assertFalse(contract.ensures(ROWS, "not rows"))
        stale = [{"store": "a", "event_time": 990},
                 {"store": "b", "event_time": 800}]
        self.assertFalse(contract.ensures(stale, stale))

    def test_contract_rejects_bad_arguments_at_build(self):
        with self.assertRaises(ValueError):
            freshness_contract("event_time", as_of=1000,
                               max_age=-60)
        with self.assertRaises(ValueError):
            freshness_contract("event_time", as_of=None,
                               max_age=60)

    def test_contract_search_catches_a_quiet_store(self):
        def dropping_store(rows):
            return [row for row in rows
                    if row["store"] != "c"]

        generator = lambda rng: copy.deepcopy(EVENTS)
        report = check(dropping_store, [generator], cases=20,
                       seed=1,
                       contract=publish_events.__contract__)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_worked_example_feed_is_fresh(self):
        published = publish_events(copy.deepcopy(EVENTS))
        self.assertEqual(published, EVENTS)
        report = check_freshness(
            published, "event_time", EVENT_AS_OF, 60,
            group_cols="store",
            expected_groups=["a", "b", "c"],
            max_future_skew=5)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertIn("groups=3", report.notes[-1])
        self.assertIn("stalest_age=25", report.notes[-1])
        # The same rows judged an hour later are stale, which
        # is the point of stating as_of in the contract.
        ok, bad = freshness_ok(
            published, "event_time", EVENT_AS_OF + 61, 60,
            group_cols="store",
            expected_groups=["a", "b", "c"],
            max_future_skew=5)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
