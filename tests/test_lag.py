"""Lag contracts: an output column is exactly the value
from the stated number of rows earlier in the same group,
warm-up rows null, a null source copied as null, exact
over the rows given."""
import random
import unittest

from holds import (Verdict, check, check_lag, lag_contract,
                   lag_ok, lag_stats)
from dataframe_contracts import SALES_DAYS, add_prev_day_sales

# Two stores interleaved, lag 1: each row carries its own
# store's previous amount, first row per store null.
SALES = [
    {"store": "a", "amount": 10, "prev": None},
    {"store": "b", "amount": 100, "prev": None},
    {"store": "a", "amount": 20, "prev": 10},
    {"store": "b", "amount": 200, "prev": 100},
    {"store": "a", "amount": 30, "prev": 20},
    {"store": "b", "amount": 300, "prev": 200},
]
KW = dict(group_cols="store")


def with_output(index, value, rows=SALES):
    out = [dict(row) for row in rows]
    out[index]["prev"] = value
    return out


class TestLag(unittest.TestCase):
    def test_clean_rows_pass_and_report(self):
        report = check_lag(SALES, "amount", "prev", **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 6)
        self.assertTrue(any("groups=2" in note
                            and "computed_rows=4" in note
                            and "warmup_rows=2" in note
                            for note in report.notes))
        ok, bad = lag_ok(SALES, "amount", "prev", **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_forgotten_shift_copies_current_row_fails(self):
        ok, bad = lag_ok(with_output(2, 20), "amount",
                         "prev", **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 2)
        self.assertEqual(bad["source_row"], 0)
        self.assertEqual(bad["expected"], "10")
        self.assertEqual(bad["actual"], "20")
        self.assertEqual(bad["stated"]["periods"], 1)
        self.assertEqual(bad["violations"], 1)

    def test_lead_copies_future_row_fails(self):
        ok, bad = lag_ok(with_output(2, 30), "amount",
                         "prev", **KW)
        self.assertFalse(ok)
        self.assertIn("future row", bad["reason"])
        self.assertEqual(bad["expected"], "10")

    def test_group_boundary_leakage_fails(self):
        # Store b's first row borrows store a's amount
        # instead of warming up null.
        ok, bad = lag_ok(with_output(1, 10), "amount",
                         "prev", **KW)
        self.assertFalse(ok)
        self.assertIn("warm-up", bad["reason"])
        self.assertIsNone(bad["source_row"])
        # Judged as one group the clean rows fail too, so
        # the grouping is part of the statement.
        self.assertFalse(lag_ok(SALES, "amount", "prev")[0])

    def test_warmup_zero_fill_fails(self):
        ok, bad = lag_ok(with_output(0, 0), "amount",
                         "prev", **KW)
        self.assertFalse(ok)
        self.assertIsNone(bad["expected"])
        stats = lag_stats(with_output(0, 0), "amount",
                          "prev", **KW)
        self.assertEqual(stats["warmup_violations"], 1)

    def test_longer_lag_stated(self):
        rows = [{"amount": v, "prev2": o} for v, o in
                [(10, None), (20, None), (30, 10),
                 (40, 20)]]
        self.assertTrue(lag_ok(rows, "amount", "prev2",
                               periods=2)[0])
        self.assertFalse(lag_ok(rows, "amount", "prev2")[0])
        stats = lag_stats(rows, "amount", "prev2", periods=2)
        self.assertEqual(stats["warmup_rows"], 2)
        self.assertEqual(stats["computed_rows"], 2)

    def test_null_past_warmup_fails(self):
        ok, bad = lag_ok(with_output(4, None), "amount",
                         "prev", **KW)
        self.assertFalse(ok)
        self.assertIn("null where", bad["reason"])
        stats = lag_stats(with_output(4, None), "amount",
                          "prev", **KW)
        self.assertEqual(stats["missing_outputs"], 1)

    def test_null_source_copies_as_null_and_computes(self):
        rows = [{"amount": v, "prev": o} for v, o in
                [(10, None), (None, 10), (30, None),
                 (40, 30)]]
        self.assertTrue(lag_ok(rows, "amount", "prev")[0])
        stats = lag_stats(rows, "amount", "prev")
        self.assertEqual(stats["null_sources"], 1)
        self.assertEqual(stats["computed_rows"], 3)
        self.assertEqual(stats["warmup_rows"], 1)
        # A value where the null source should copy fails.
        rows[2]["prev"] = 0
        self.assertFalse(lag_ok(rows, "amount", "prev")[0])

    def test_copy_is_exact_type_and_value(self):
        rows = [{"amount": v, "prev": o} for v, o in
                [(1, None), (2, 1.0)]]
        self.assertFalse(lag_ok(rows, "amount", "prev")[0])
        rows[1]["prev"] = True
        self.assertFalse(lag_ok(rows, "amount", "prev")[0])
        rows[1]["prev"] = 1
        self.assertTrue(lag_ok(rows, "amount", "prev")[0])
        # Categorical values copy the same way.
        rows = [{"status": v, "prev": o} for v, o in
                [("open", None), ("paid", "open")]]
        self.assertTrue(lag_ok(rows, "status", "prev")[0])

    def test_nan_source_and_group_fail(self):
        rows = [{"amount": float("nan"), "prev": None},
                {"amount": 2, "prev": None}]
        ok, bad = lag_ok(rows, "amount", "prev")
        self.assertFalse(ok)
        self.assertIn("NaN", bad["reason"])
        stats = lag_stats(rows, "amount", "prev")
        self.assertEqual(stats["invalid_values"], 1)
        self.assertEqual(stats["unjudged_rows"], 1)
        rows = [{"store": float("nan"), "amount": 1,
                 "prev": None}]
        self.assertFalse(lag_ok(rows, "amount", "prev",
                                **KW)[0])

    def test_group_values_compare_by_repr(self):
        rows = [
            {"store": 1, "amount": 10, "prev": None},
            {"store": True, "amount": 20, "prev": None},
            {"store": 1, "amount": 30, "prev": 10},
            {"store": None, "amount": 40, "prev": None},
            {"store": None, "amount": 50, "prev": 40},
        ]
        self.assertTrue(lag_ok(rows, "amount", "prev",
                               **KW)[0])
        stats = lag_stats(rows, "amount", "prev", **KW)
        self.assertEqual(stats["groups"], 3)

    def test_composite_group_cols(self):
        rows = [
            {"store": "a", "kind": "x", "amount": 1,
             "prev": None},
            {"store": "a", "kind": "y", "amount": 2,
             "prev": None},
            {"store": "a", "kind": "x", "amount": 3,
             "prev": 1},
        ]
        self.assertTrue(lag_ok(
            rows, "amount", "prev",
            group_cols=["store", "kind"])[0])

    def test_missing_column_and_bad_row_fail(self):
        rows = [{"store": "a", "amount": 1}]
        ok, bad = lag_ok(rows, "amount", "prev", **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "missing column")
        self.assertEqual(bad["column"], "prev")
        ok, bad = lag_ok([("a", 1, None)], "amount", "prev")
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "row is not a dict")
        with self.assertRaises(ValueError):
            lag_stats(rows, "amount", "prev", **KW)

    def test_empty_batch_is_no_evidence(self):
        ok, bad = lag_ok([], "amount", "prev")
        self.assertFalse(ok)
        self.assertIn("no rows", bad["reason"])
        self.assertTrue(lag_ok([], "amount", "prev",
                               allow_empty=True)[0])
        report = check_lag(SALES[:2], "amount", "prev",
                           **KW)
        self.assertTrue(any("no evidence" in note
                            for note in report.notes))

    def test_bad_statement_raises(self):
        for kwargs in (dict(periods=0), dict(periods=-1),
                       dict(periods=True),
                       dict(periods=1.5),
                       dict(group_cols=[]),
                       dict(group_cols=["store", "store"]),
                       dict(group_cols="amount"),
                       dict(allow_empty="yes")):
            with self.assertRaises(ValueError, msg=str(kwargs)):
                lag_ok(SALES, "amount", "prev", **kwargs)
        with self.assertRaises(ValueError):
            lag_ok(SALES, "amount", "amount")
        with self.assertRaises(ValueError):
            lag_contract("amount", "prev", periods=0)

    def test_contract_and_check(self):
        def add_prev(rows):
            history = {}
            out = []
            for row in rows:
                seen = history.setdefault(row["store"], [])
                out.append({**row, "prev": (
                    seen[-1] if seen else None)})
                seen.append(row["amount"])
            return out

        def gen(rng):
            stores = ["a", "b"]
            return [{"store": rng.choice(stores),
                     "amount": rng.randint(0, 99)}
                    for _ in range(rng.randint(1, 12))]

        report = check(add_prev, [gen], cases=200, seed=5,
                       contract=lag_contract(
                           "amount", "prev",
                           group_cols="store"))
        self.assertEqual(report.verdict, Verdict.TESTED)

        def forget_shift(rows):
            return [{**row, "prev": row["amount"]}
                    for row in rows]

        report = check(forget_shift, [gen], cases=200,
                       seed=5,
                       contract=lag_contract(
                           "amount", "prev",
                           group_cols="store"))
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_contract_snapshots_statement(self):
        groups = ["store"]
        contract = lag_contract("amount", "prev",
                                group_cols=groups)
        groups.append("amount")
        rows = [dict(row) for row in SALES]
        self.assertTrue(contract.ensures(rows, rows))

    def test_worked_example(self):
        featured = add_prev_day_sales(
            [dict(row) for row in SALES_DAYS])
        report = check_lag(featured, "amount_cents",
                           "prev_day_cents",
                           group_cols="store")
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(featured[1]["prev_day_cents"], 1000)
        self.assertIsNone(featured[5]["prev_day_cents"])
        self.assertEqual(featured[6]["prev_day_cents"],
                         10000)

    def test_seeded_eval(self):
        rng = random.Random(20261230)
        correct = 0
        detected = 0
        differing = 0
        for _ in range(300):
            rows = []
            history = {}
            for _ in range(rng.randint(2, 20)):
                store = rng.choice("abc")
                amount = rng.choice(
                    [None, rng.randint(0, 999)])
                seen = history.setdefault(store, [])
                rows.append({
                    "store": store, "amount": amount,
                    "prev": seen[-1] if seen else None})
                seen.append(amount)
            if lag_ok(rows, "amount", "prev", **KW)[0]:
                correct += 1
            # Forgotten shift: output copies the current row.
            wrong = [{**row, "prev": row["amount"]}
                     for row in rows]
            if wrong != rows:
                differing += 1
                if not lag_ok(wrong, "amount", "prev",
                              **KW)[0]:
                    detected += 1
        self.assertEqual(correct, 300)
        self.assertEqual(detected, differing)
        self.assertGreater(differing, 250)


if __name__ == "__main__":
    unittest.main()
