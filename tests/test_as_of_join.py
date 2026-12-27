"""As-of join contracts: each left row matched to the right
row the stated direction picks for its key, inside a stated
tolerance, exact over the rows given."""
import random
import unittest
from datetime import datetime, timedelta
from fractions import Fraction

from holds import (Verdict, as_of_join_contract, as_of_join_ok,
                   as_of_join_stats, check, check_as_of_join)

ORDERS = [
    {"order_id": 1, "product": "a", "day": 100},
    {"order_id": 2, "product": "a", "day": 10},
    {"order_id": 3, "product": "b", "day": 50},
    {"order_id": 4, "product": "c", "day": 5},
]
PRICES = [
    {"product": "a", "effective_day": 0, "price_cents": 500},
    {"product": "a", "effective_day": 90, "price_cents": 700},
    {"product": "a", "effective_day": 120, "price_cents": 900},
    {"product": "b", "effective_day": 40, "price_cents": 300},
]
JOINED = [
    {**ORDERS[0], "effective_day": 90, "price_cents": 700},
    {**ORDERS[1], "effective_day": 0, "price_cents": 500},
    {**ORDERS[2], "effective_day": 40, "price_cents": 300},
    {**ORDERS[3], "effective_day": None, "price_cents": None},
]
KW = dict(value_cols="price_cents", tolerance=30)


def ok(left=ORDERS, right=PRICES, joined=JOINED, **kw):
    return as_of_join_ok(left, right, joined, "product",
                         "day", "effective_day", **{**KW, **kw})


def swapped(index, **changes):
    out = [dict(row) for row in JOINED]
    out[index].update(changes)
    return out


class TestAsOfJoin(unittest.TestCase):
    def test_clean_join_passes_and_reports(self):
        report = check_as_of_join(
            ORDERS, PRICES, JOINED, "product", "day",
            "effective_day", **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 8)
        self.assertTrue(any("matched_rows=3" in note
                            and "unmatched_rows=1" in note
                            for note in report.notes))
        good, bad = ok()
        self.assertTrue(good)
        self.assertIsNone(bad)

    def test_future_match_names_expected_row(self):
        # Point in time on the joined timestamp alone would
        # also fail here; the expected match is the extra
        # evidence this family carries.
        good, bad = ok(joined=swapped(
            0, effective_day=120, price_cents=900))
        self.assertFalse(good)
        self.assertIn("future", bad["reason"])
        self.assertEqual(bad["expected_time"], "90")
        self.assertEqual(bad["expected_right_row"], 1)
        self.assertEqual(bad["actual_time"], "120")
        self.assertEqual(bad["violations"], 1)

    def test_stale_match_while_newer_eligible_exists(self):
        # Day 0 is point in time correct for day 100 and
        # still wrong: day 90 was eligible and newer.
        good, bad = ok(joined=swapped(
            0, effective_day=0, price_cents=500),
            tolerance=None)
        self.assertFalse(good)
        self.assertIn("not the latest eligible", bad["reason"])
        self.assertEqual(bad["expected_time"], "90")

    def test_match_beyond_tolerance_should_be_null(self):
        left = ORDERS + [{"order_id": 5, "product": "a",
                          "day": 200}]
        joined = JOINED + [{**left[-1], "effective_day": 120,
                            "price_cents": 900}]
        good, bad = ok(left=left, joined=joined)
        self.assertFalse(good)
        self.assertIn("beyond the stated tolerance",
                      bad["reason"])
        self.assertIsNone(bad["expected_time"])

    def test_tolerance_boundary_passes(self):
        left = [{"order_id": 1, "product": "a", "day": 120}]
        joined = [{**left[0], "effective_day": 90,
                   "price_cents": 700}]
        right = [PRICES[1]]
        self.assertTrue(ok(left=left, right=right,
                           joined=joined)[0])
        left[0]["day"] = 121
        joined[0]["day"] = 121
        self.assertFalse(ok(left=left, right=right,
                            joined=joined)[0])

    def test_missed_match_fails(self):
        good, bad = ok(joined=swapped(
            0, effective_day=None, price_cents=None))
        self.assertFalse(good)
        self.assertIn("left unmatched although", bad["reason"])
        self.assertEqual(bad["expected_time"], "90")

    def test_match_with_no_eligible_row_fails(self):
        good, bad = ok(joined=swapped(
            3, effective_day=5, price_cents=100))
        self.assertFalse(good)
        self.assertIn("no eligible", bad["reason"])

    def test_unmatched_row_carrying_value_fails(self):
        good, bad = ok(joined=swapped(3, price_cents=100))
        self.assertFalse(good)
        self.assertIn("carries a value", bad["reason"])

    def test_payload_from_another_row_fails(self):
        good, bad = ok(joined=swapped(0, price_cents=500))
        self.assertFalse(good)
        self.assertIn("does not come from the chosen",
                      bad["reason"])
        self.assertEqual(bad["expected_values"],
                         {"price_cents": "700"})

    def test_dropped_left_row_fails_conservation(self):
        good, bad = ok(joined=JOINED[:3])
        self.assertFalse(good)
        self.assertIn("row count differs", bad["reason"])

    def test_duplicated_left_row_fails_conservation(self):
        good, bad = ok(joined=JOINED + [dict(JOINED[0])])
        self.assertFalse(good)
        self.assertIn("row count differs", bad["reason"])

    def test_edited_left_field_fails_conservation(self):
        good, bad = ok(joined=swapped(0, order_id=99))
        self.assertFalse(good)
        self.assertIn("not conserved", bad["reason"])
        self.assertEqual(bad["column"], "order_id")

    def test_reordered_joined_rows_fail(self):
        joined = [JOINED[1], JOINED[0], JOINED[2], JOINED[3]]
        self.assertFalse(ok(joined=joined)[0])

    def test_exact_match_passes_by_default(self):
        left = [{"order_id": 1, "product": "a", "day": 90}]
        joined = [{**left[0], "effective_day": 90,
                   "price_cents": 700}]
        self.assertTrue(ok(left=left, joined=joined)[0])

    def test_exact_match_refused_when_stated(self):
        left = [{"order_id": 1, "product": "a", "day": 90}]
        joined = [{**left[0], "effective_day": 90,
                   "price_cents": 700}]
        good, bad = ok(left=left, joined=joined,
                       allow_exact_matches=False)
        self.assertFalse(good)
        self.assertIn("exact matches are refused",
                      bad["reason"])
        joined[0].update(effective_day=0, price_cents=500)
        self.assertTrue(ok(left=left, joined=joined,
                           allow_exact_matches=False,
                           tolerance=None)[0])

    def test_forward_direction_takes_earliest_at_or_after(self):
        left = [{"order_id": 1, "product": "a", "day": 100}]
        joined = [{**left[0], "effective_day": 120,
                   "price_cents": 900}]
        self.assertTrue(ok(left=left, joined=joined,
                           direction="forward",
                           tolerance=None)[0])
        joined[0].update(effective_day=90, price_cents=700)
        good, bad = ok(left=left, joined=joined,
                       direction="forward", tolerance=None)
        self.assertFalse(good)
        self.assertIn("from the past", bad["reason"])

    def test_nearest_tie_breaks_to_earlier_row(self):
        left = [{"order_id": 1, "product": "a", "day": 105}]
        joined = [{**left[0], "effective_day": 90,
                   "price_cents": 700}]
        self.assertTrue(ok(left=left, joined=joined,
                           direction="nearest",
                           tolerance=None)[0])
        joined[0].update(effective_day=120, price_cents=900)
        good, bad = ok(left=left, joined=joined,
                       direction="nearest", tolerance=None)
        self.assertFalse(good)
        self.assertIn("not the nearest", bad["reason"])
        self.assertEqual(bad["expected_time"], "90")

    def test_nearest_picks_closer_future_row(self):
        left = [{"order_id": 1, "product": "a", "day": 115}]
        joined = [{**left[0], "effective_day": 120,
                   "price_cents": 900}]
        self.assertTrue(ok(left=left, joined=joined,
                           direction="nearest",
                           tolerance=None)[0])

    def test_require_match_fails_unmatched(self):
        good, bad = ok(require_match=True)
        self.assertFalse(good)
        self.assertIn("require_match", bad["reason"])
        self.assertEqual(bad["row"], 3)

    def test_null_key_matches_nothing(self):
        left = [{"order_id": 1, "product": None, "day": 100}]
        right = PRICES + [{"product": None,
                           "effective_day": 90,
                           "price_cents": 1}]
        joined = [{**left[0], "effective_day": None,
                   "price_cents": None}]
        self.assertTrue(ok(left=left, right=right,
                           joined=joined)[0])
        stats = as_of_join_stats(
            left, right, joined, "product", "day",
            "effective_day", **KW)
        self.assertEqual(stats["null_key_left_rows"], 1)
        self.assertEqual(stats["null_key_right_rows"], 1)

    def test_nan_key_fails_either_side(self):
        left = [{"order_id": 1, "product": float("nan"),
                 "day": 100}]
        joined = [{**left[0], "effective_day": None,
                   "price_cents": None}]
        self.assertFalse(ok(left=left, joined=joined)[0])
        right = [{"product": float("nan"),
                  "effective_day": 90, "price_cents": 1}]
        self.assertFalse(ok(right=right)[0])

    def test_key_values_compare_by_repr(self):
        # Product 1 and product "1" are different keys.
        left = [{"order_id": 1, "product": 1, "day": 100}]
        right = [{"product": "1", "effective_day": 90,
                  "price_cents": 700}]
        joined = [{**left[0], "effective_day": None,
                   "price_cents": None}]
        self.assertTrue(ok(left=left, right=right,
                           joined=joined)[0])

    def test_composite_key_and_right_on(self):
        left = [{"store": "a", "product": "x", "day": 10}]
        right = [
            {"store_id": "a", "sku": "x", "since": 5,
             "price_cents": 10},
            {"store_id": "a", "sku": "y", "since": 9,
             "price_cents": 20},
        ]
        joined = [{**left[0], "since": 5, "price_cents": 10}]
        good, bad = as_of_join_ok(
            left, right, joined, ["store", "product"], "day",
            "since", right_on=["store_id", "sku"],
            value_cols="price_cents")
        self.assertTrue(good, bad)

    def test_matched_time_col_under_another_name(self):
        joined = [{**row, "price_day": row["effective_day"]}
                  for row in JOINED]
        for row in joined:
            del row["effective_day"]
        self.assertTrue(ok(joined=joined,
                           matched_time_col="price_day")[0])

    def test_ambiguous_chosen_time_fails(self):
        right = PRICES + [{"product": "a",
                           "effective_day": 90,
                           "price_cents": 701}]
        good, bad = ok(right=right)
        self.assertFalse(good)
        self.assertIn("ambiguous", bad["reason"])
        self.assertEqual(bad["chosen_right_rows"], [1, 4])

    def test_duplicate_chosen_time_same_value_passes(self):
        right = PRICES + [dict(PRICES[1])]
        self.assertTrue(ok(right=right)[0])
        stats = as_of_join_stats(
            ORDERS, right, JOINED, "product", "day",
            "effective_day", **KW)
        self.assertEqual(stats["duplicate_chosen_rows"], 1)

    def test_null_right_time_fails(self):
        right = PRICES + [{"product": "a",
                           "effective_day": None,
                           "price_cents": 1}]
        good, bad = ok(right=right)
        self.assertFalse(good)
        self.assertIn("right time is null", bad["reason"])
        self.assertEqual(bad["side"], "right")

    def test_null_left_time_fails(self):
        left = [dict(ORDERS[0], day=None)]
        joined = [dict(JOINED[0], day=None)]
        good, bad = ok(left=left, joined=joined)
        self.assertFalse(good)
        self.assertIn("left time is null", bad["reason"])

    def test_string_time_fails_not_sorted_as_text(self):
        right = [dict(PRICES[0], effective_day="90")] \
            + PRICES[1:]
        self.assertFalse(ok(right=right)[0])

    def test_bool_time_fails(self):
        left = [dict(ORDERS[0], day=True)]
        joined = [dict(JOINED[0], day=True)]
        self.assertFalse(ok(left=left, joined=joined)[0])

    def test_mixed_time_kinds_fail_incomparable(self):
        right = [dict(PRICES[1],
                      effective_day=datetime(2026, 1, 1))]
        good, bad = ok(right=right)
        self.assertFalse(good)
        self.assertIn("cannot be compared", bad["reason"])

    def test_datetime_times_and_timedelta_tolerance(self):
        left = [{"order_id": 1, "product": "a",
                 "day": datetime(2026, 1, 10)}]
        right = [{"product": "a",
                  "effective_day": datetime(2026, 1, 9),
                  "price_cents": 700}]
        joined = [{**left[0],
                   "effective_day": datetime(2026, 1, 9),
                   "price_cents": 700}]
        self.assertTrue(ok(
            left=left, right=right, joined=joined,
            tolerance=timedelta(days=1))[0])
        self.assertFalse(ok(
            left=left, right=right, joined=joined,
            tolerance=timedelta(hours=1))[0])

    def test_numeric_tolerance_beside_datetimes_fails(self):
        left = [{"order_id": 1, "product": "a",
                 "day": datetime(2026, 1, 10)}]
        right = [{"product": "a",
                  "effective_day": datetime(2026, 1, 9),
                  "price_cents": 700}]
        joined = [{**left[0],
                   "effective_day": datetime(2026, 1, 9),
                   "price_cents": 700}]
        good, bad = ok(left=left, right=right, joined=joined,
                       tolerance=30)
        self.assertFalse(good)
        self.assertIn("tolerance", bad["reason"])

    def test_exact_rational_distances(self):
        stats = as_of_join_stats(
            ORDERS, PRICES, JOINED, "product", "day",
            "effective_day", **KW)
        self.assertEqual(stats["smallest_distance"],
                         Fraction(10))
        self.assertEqual(stats["largest_distance"],
                         Fraction(10))
        self.assertEqual(stats["matched_rows"], 3)
        self.assertEqual(stats["keys"], 3)
        self.assertIsNone(stats["first_violation_row"])

    def test_stats_raise_on_malformed_rows(self):
        with self.assertRaises(ValueError):
            as_of_join_stats(
                [{"product": "a"}], PRICES, JOINED, "product",
                "day", "effective_day", **KW)

    def test_missing_columns_fail_as_malformed(self):
        good, bad = ok(joined=[{k: v for k, v in row.items()
                                if k != "price_cents"}
                               for row in JOINED])
        self.assertFalse(good)
        self.assertEqual(bad["side"], "joined")
        self.assertEqual(bad["column"], "price_cents")

    def test_empty_left_fails_without_allow_empty(self):
        good, bad = ok(left=[], joined=[])
        self.assertFalse(good)
        self.assertIn("no evidence", bad["reason"])
        self.assertTrue(ok(left=[], joined=[],
                           allow_empty=True)[0])

    def test_no_matches_named_as_no_evidence(self):
        left = [ORDERS[3]]
        joined = [JOINED[3]]
        report = check_as_of_join(
            left, PRICES, joined, "product", "day",
            "effective_day", **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertTrue(any("no evidence" in note
                            for note in report.notes))

    def test_bad_statements_raise(self):
        with self.assertRaises(ValueError):
            ok(direction="sideways")
        with self.assertRaises(ValueError):
            ok(tolerance=-1)
        with self.assertRaises(ValueError):
            ok(tolerance=0, allow_exact_matches=False)
        with self.assertRaises(ValueError):
            ok(matched_time_col="day")
        with self.assertRaises(ValueError):
            ok(value_cols="day")
        with self.assertRaises(ValueError):
            as_of_join_ok(ORDERS, PRICES, JOINED,
                          ["product", "product"], "day",
                          "effective_day", **KW)
        with self.assertRaises(ValueError):
            as_of_join_ok(ORDERS, PRICES, JOINED, "product",
                          "day", "effective_day",
                          right_on=["a", "b"], **KW)

    def test_contract_factory_catches_future_pick(self):
        contract = as_of_join_contract(
            "product", "day", "effective_day", **KW)

        def correct(orders, prices):
            out = []
            for order in orders:
                eligible = [
                    row for row in prices
                    if row["product"] == order["product"]
                    and row["effective_day"] <= order["day"]
                    and order["day"]
                    - row["effective_day"] <= 30]
                chosen = max(
                    eligible,
                    key=lambda row: row["effective_day"],
                    default=None)
                out.append({
                    **order,
                    "effective_day": (
                        None if chosen is None
                        else chosen["effective_day"]),
                    "price_cents": (
                        None if chosen is None
                        else chosen["price_cents"])})
            return out

        def future(orders, prices):
            out = correct(orders, prices)
            out[0].update(effective_day=120, price_cents=900)
            return out

        self.assertTrue(contract.ensures(
            ORDERS, PRICES, correct(ORDERS, PRICES)))
        self.assertFalse(contract.ensures(
            ORDERS, PRICES, future(ORDERS, PRICES)))
        self.assertTrue(contract.requires(ORDERS, PRICES))
        self.assertFalse(contract.requires([{"x": 1}], PRICES))

    def test_contract_snapshot_ignores_later_mutation(self):
        values = ["price_cents"]
        contract = as_of_join_contract(
            "product", "day", "effective_day",
            value_cols=values, tolerance=30)
        values.append("day")
        self.assertTrue(contract.ensures(ORDERS, PRICES,
                                         JOINED))

    def test_check_hunts_counterexample(self):
        contract = as_of_join_contract(
            "product", "day", "effective_day", **KW)

        def drops_last(orders, prices):
            return JOINED[:3]

        report = check(
            drops_last,
            [lambda rng: [dict(row) for row in ORDERS],
             lambda rng: [dict(row) for row in PRICES]],
            cases=5, seed=1, contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_seeded_random_joins_clean_and_faulty(self):
        # 300 seeded random table pairs: the correct backward
        # join passes every time, and a forward join (next row
        # instead of latest eligible) is detected every time
        # it produces different output, 242 of the 300.
        rng = random.Random(20261227)
        clean = faulty = detected = 0
        for _ in range(300):
            right = []
            for key in ("a", "b", "c"):
                days = sorted(rng.sample(
                    range(0, 200), rng.randint(0, 6)))
                right += [{"k": key, "eff": day, "v": day * 10}
                          for day in days]
            left = [{"id": i,
                     "k": rng.choice(["a", "b", "c", "z",
                                      None]),
                     "day": rng.randint(0, 220)}
                    for i in range(rng.randint(1, 12))]

            def join(forward):
                out = []
                for row in left:
                    cand = [
                        r for r in right
                        if r["k"] == row["k"]
                        and (r["eff"] >= row["day"] if forward
                             else r["eff"] <= row["day"])
                        and abs(row["day"] - r["eff"]) <= 30]
                    choose = min if forward else max
                    chosen = choose(
                        cand, key=lambda r: r["eff"],
                        default=None)
                    out.append({
                        **row,
                        "eff": (None if chosen is None
                                else chosen["eff"]),
                        "v": (None if chosen is None
                              else chosen["v"])})
                return out

            good, bad_join = join(False), join(True)
            clean += as_of_join_ok(
                left, right, good, "k", "day", "eff",
                value_cols="v", tolerance=30)[0]
            if bad_join != good:
                faulty += 1
                detected += not as_of_join_ok(
                    left, right, bad_join, "k", "day", "eff",
                    value_cols="v", tolerance=30)[0]
        self.assertEqual((clean, faulty, detected),
                         (300, 242, 242))


if __name__ == "__main__":
    unittest.main()
