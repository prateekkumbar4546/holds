"""Rolling window contracts: an output column is exactly
the stated aggregate over the previous stated number of
rows of its group in row order, the current row included
only when stated, warm-up rows null until the stated
minimum observations exist, and null inputs skipped or
failed as stated, exact over the rows given."""
import random
import unittest
from decimal import Decimal
from fractions import Fraction

from holds import (Verdict, check, check_rolling,
                   rolling_contract, rolling_ok,
                   rolling_stats)
from dataframe_contracts import SALES_DAYS, add_trailing_sales

# Two stores interleaved. Window 2, sum, current row
# excluded: a warm-up is two rows, then 10+20, then 20+30.
SALES = [
    {"store": "a", "amount": 10, "prev2": None},
    {"store": "b", "amount": 100, "prev2": None},
    {"store": "a", "amount": 20, "prev2": None},
    {"store": "b", "amount": 200, "prev2": None},
    {"store": "a", "amount": 30, "prev2": 30},
    {"store": "b", "amount": 300, "prev2": 300},
    {"store": "a", "amount": 40, "prev2": 50},
]
KW = dict(group_cols="store")


def with_output(index, value, rows=SALES):
    out = [dict(row) for row in rows]
    out[index]["prev2"] = value
    return out


def reference(rows, window, op, include_current=False,
              min_periods=None, nulls="skip"):
    """Independent rolling computation over one group, used
    by the seeded eval. Returns the output per row."""
    if min_periods is None:
        min_periods = window
    out = []
    for pos in range(len(rows)):
        end = pos + 1 if include_current else pos
        values = [row["amount"]
                  for row in rows[max(0, end - window):end]
                  if row["amount"] is not None]
        if len(values) < min_periods:
            out.append(None)
        elif op == "sum":
            out.append(sum(values))
        elif op == "count":
            out.append(len(values))
        elif op == "mean":
            out.append(Fraction(sum(values), len(values)))
        elif op == "min":
            out.append(min(values))
        else:
            out.append(max(values))
    return out


class TestRolling(unittest.TestCase):
    def test_clean_rows_pass_and_report(self):
        report = check_rolling(SALES, "amount", "prev2", 2,
                               **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 7)
        self.assertTrue(any("groups=2" in note
                            and "computed_rows=3" in note
                            and "warmup_rows=4" in note
                            for note in report.notes))
        ok, bad = rolling_ok(SALES, "amount", "prev2", 2,
                             **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_lookahead_window_fails_naming_row(self):
        # Row 4 carries 20+30: its own amount folded in,
        # the centered or shifted window a feature pipeline
        # produces when the shift is forgotten.
        ok, bad = rolling_ok(with_output(4, 50), "amount",
                             "prev2", 2, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 4)
        self.assertEqual(bad["group"], {"store": "'a'"})
        self.assertEqual(bad["window_rows"], [0, 2])
        self.assertEqual(bad["expected"], "30")
        self.assertEqual(bad["actual"], "50")
        self.assertEqual(bad["stated"]["window"], 2)
        self.assertEqual(bad["stated"]["include_current"],
                         False)
        self.assertEqual(bad["violations"], 1)

    def test_future_row_in_window_fails(self):
        # Row 4 carries 30+40, the next row instead of the
        # history: pure lookahead.
        ok, bad = rolling_ok(with_output(4, 70), "amount",
                             "prev2", 2, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["expected"], "30")
        self.assertIn("lookahead", bad["reason"])

    def test_include_current_stated_passes_unstated_fails(
            self):
        rows = [{"amount": v, "out": o} for v, o in
                [(10, None), (20, 30), (30, 50), (40, 70)]]
        self.assertTrue(rolling_ok(
            rows, "amount", "out", 2,
            include_current=True)[0])
        ok, bad = rolling_ok(rows, "amount", "out", 2)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 1)

    def test_off_by_one_window_both_ways_fails(self):
        # One row too wide: row 6 carries 10+20+30.
        ok, bad = rolling_ok(with_output(6, 60), "amount",
                             "prev2", 2, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["expected"], "50")
        # One row too narrow: row 6 carries only 30.
        ok, bad = rolling_ok(with_output(6, 30), "amount",
                             "prev2", 2, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["expected"], "50")

    def test_group_boundary_leakage_fails(self):
        # Store b's first computed row carries a history
        # borrowed from store a instead of its own 100+200.
        ok, bad = rolling_ok(with_output(5, 130), "amount",
                             "prev2", 2, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["group"], {"store": "'b'"})
        self.assertEqual(bad["window_rows"], [1, 3])
        self.assertEqual(bad["expected"], "300")
        # The same rows judged as one group fail too, so
        # the grouping is part of the statement.
        self.assertFalse(
            rolling_ok(SALES, "amount", "prev2", 2)[0])

    def test_warmup_zero_fill_and_partial_fail(self):
        ok, bad = rolling_ok(with_output(0, 0), "amount",
                             "prev2", 2, **KW)
        self.assertFalse(ok)
        self.assertIn("warm-up", bad["reason"])
        self.assertIsNone(bad["expected"])
        self.assertEqual(bad["actual"], "0")
        self.assertEqual(bad["observations"], 0)
        # A partial sum on the second row is warm-up too.
        ok, bad = rolling_ok(with_output(2, 10), "amount",
                             "prev2", 2, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["observations"], 1)
        stats = rolling_stats(with_output(0, 0), "amount",
                              "prev2", 2, **KW)
        self.assertEqual(stats["warmup_violations"], 1)

    def test_min_periods_stated_allows_partial(self):
        rows = [{"amount": v, "out": o} for v, o in
                [(10, None), (20, 10), (30, 30), (40, 50)]]
        self.assertTrue(rolling_ok(
            rows, "amount", "out", 2, min_periods=1)[0])
        self.assertFalse(rolling_ok(rows, "amount", "out",
                                    2)[0])
        # Two of three is enough when stated, and the
        # aggregate covers the rows that exist.
        rows = [{"amount": v, "out": o} for v, o in
                [(10, None), (20, None), (30, 30),
                 (40, 60), (50, 90)]]
        self.assertTrue(rolling_ok(
            rows, "amount", "out", 3, min_periods=2)[0])

    def test_null_past_warmup_fails(self):
        ok, bad = rolling_ok(with_output(4, None), "amount",
                             "prev2", 2, **KW)
        self.assertFalse(ok)
        self.assertIn("null where", bad["reason"])
        self.assertEqual(bad["expected"], "30")
        stats = rolling_stats(with_output(4, None),
                              "amount", "prev2", 2, **KW)
        self.assertEqual(stats["missing_outputs"], 1)

    def test_each_aggregate(self):
        amounts = [10, 30, 20, 40]
        expected = {
            "sum": [None, None, 40, 50],
            "count": [None, None, 2, 2],
            "mean": [None, None, 20, 25],
            "min": [None, None, 10, 20],
            "max": [None, None, 30, 30],
        }
        for op, outputs in expected.items():
            rows = [{"amount": v, "out": o}
                    for v, o in zip(amounts, outputs)]
            self.assertTrue(rolling_ok(
                rows, "amount", "out", 2, op=op)[0], op)
            wrong = [dict(row) for row in rows]
            wrong[3]["out"] = outputs[3] + 1
            ok, bad = rolling_ok(wrong, "amount", "out", 2,
                                 op=op)
            self.assertFalse(ok, op)
            self.assertEqual(bad["stated"]["op"], op)

    def test_mean_exact_rational_and_float_tolerance(self):
        rows = [{"amount": v, "out": o} for v, o in
                [(1, None), (2, None), (9, Fraction(3, 2))]]
        self.assertTrue(rolling_ok(
            rows, "amount", "out", 2, op="mean")[0])
        rows[2]["out"] = 1.5
        self.assertTrue(rolling_ok(
            rows, "amount", "out", 2, op="mean")[0])
        # An int output that is not exact is simply wrong.
        rows[2]["out"] = 2
        self.assertFalse(rolling_ok(
            rows, "amount", "out", 2, op="mean")[0])
        # A float mean of 5/3 passes at the stated
        # tolerance and fails at zero tolerance.
        rows = [{"amount": v, "out": o} for v, o in
                [(1, None), (1, None), (3, None),
                 (9, 5 / 3)]]
        self.assertTrue(rolling_ok(
            rows, "amount", "out", 3, op="mean")[0])
        self.assertFalse(rolling_ok(
            rows, "amount", "out", 3, op="mean",
            rel_tol=0)[0])
        # Decimal inputs and outputs stay exact.
        rows = [{"amount": Decimal("0.1"), "out": None},
                {"amount": Decimal("0.2"), "out": None},
                {"amount": Decimal("0.3"),
                 "out": Decimal("0.3")}]
        self.assertTrue(rolling_ok(rows, "amount", "out",
                                   2)[0])

    def test_nulls_skip_occupy_slot_without_contributing(
            self):
        rows = [{"amount": v, "out": o} for v, o in
                [(10, None), (None, None), (20, None),
                 (30, 20), (40, 50)]]
        # Row 2 sees 10 and a null: one observation, still
        # warm-up. Row 3 sees the null and 20: still one
        # observation, so the stated output there is wrong
        # on purpose below; first the honest version.
        honest = [dict(row) for row in rows]
        honest[3]["out"] = None
        honest[4]["out"] = 50
        self.assertTrue(rolling_ok(honest, "amount", "out",
                                   2)[0])
        stats = rolling_stats(honest, "amount", "out", 2)
        self.assertEqual(stats["null_inputs"], 1)
        self.assertEqual(stats["warmup_rows"], 4)
        # min_periods counts contributing observations, so
        # stating 1 lets row 2 compute over the 10 alone.
        partial = [dict(row) for row in honest]
        partial[1]["out"] = 10
        partial[2]["out"] = 10
        partial[3]["out"] = 20
        self.assertTrue(rolling_ok(
            partial, "amount", "out", 2, min_periods=1)[0])
        # Count counts the non-null values in the window.
        counted = [{"amount": v, "out": o} for v, o in
                   [(10, None), (None, 1), (20, 1),
                    (30, 1), (40, 2)]]
        self.assertTrue(rolling_ok(
            counted, "amount", "out", 2, op="count",
            min_periods=1)[0])

    def test_nulls_fail_names_row_and_leaves_unjudged(self):
        rows = [{"amount": v, "out": o} for v, o in
                [(10, None), (None, None), (20, 999),
                 (30, 20), (40, 50)]]
        ok, bad = rolling_ok(rows, "amount", "out", 2,
                             nulls="fail")
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 1)
        self.assertIn("null policy is fail", bad["reason"])
        stats = rolling_stats(rows, "amount", "out", 2,
                              nulls="fail")
        self.assertEqual(stats["null_violations"], 1)
        # Rows whose window holds the null are unjudged,
        # not mismatched against a window nobody stated.
        self.assertEqual(stats["unjudged_rows"], 2)
        self.assertEqual(stats["mismatches"], 0)
        self.assertEqual(stats["violations"], 1)

    def test_invalid_values_fail_under_either_policy(self):
        for value in (True, "10", float("nan"),
                      float("inf")):
            rows = [{"amount": 10, "out": None},
                    {"amount": value, "out": None},
                    {"amount": 20, "out": None}]
            for nulls in ("skip", "fail"):
                ok, bad = rolling_ok(rows, "amount", "out",
                                     2, nulls=nulls)
                self.assertFalse(ok, (value, nulls))
                self.assertEqual(bad["row"], 1)
                self.assertIn("not a finite number",
                              bad["reason"])

    def test_wrong_output_types_fail(self):
        for value in (True, "30", float("nan")):
            ok, _ = rolling_ok(with_output(4, value),
                               "amount", "prev2", 2, **KW)
            self.assertFalse(ok, value)

    def test_group_values_compare_by_repr(self):
        rows = [{"g": g, "amount": 10, "out": None}
                for g in (1, True, 1.0, "1", None)]
        stats = rolling_stats(rows, "amount", "out", 2,
                              group_cols="g")
        self.assertEqual(stats["groups"], 5)
        ok, bad = rolling_ok(
            [{"g": float("nan"), "amount": 10,
              "out": None}],
            "amount", "out", 2, group_cols="g")
        self.assertFalse(ok)
        self.assertIn("NaN", bad["reason"])

    def test_composite_group_columns(self):
        rows = [
            {"site": "x", "dev": "a", "amount": 10,
             "out": None},
            {"site": "y", "dev": "a", "amount": 100,
             "out": None},
            {"site": "x", "dev": "a", "amount": 20,
             "out": None},
            {"site": "x", "dev": "a", "amount": 30,
             "out": 30},
        ]
        self.assertTrue(rolling_ok(
            rows, "amount", "out", 2,
            group_cols=["site", "dev"])[0])

    def test_row_order_is_the_statement(self):
        # The same rows in another order are another
        # history; the check never reorders for you.
        rows = [SALES[i] for i in (6, 0, 1, 2, 3, 4, 5)]
        self.assertFalse(rolling_ok(rows, "amount",
                                    "prev2", 2, **KW)[0])

    def test_window_of_one(self):
        rows = [{"amount": v, "out": o} for v, o in
                [(10, None), (20, 10), (30, 20)]]
        self.assertTrue(rolling_ok(rows, "amount", "out",
                                   1)[0])
        rows = [{"amount": v, "out": v} for v in (10, 20)]
        self.assertTrue(rolling_ok(
            rows, "amount", "out", 1,
            include_current=True)[0])
        self.assertFalse(rolling_ok(rows, "amount", "out",
                                    1)[0])

    def test_missing_column_and_non_dict_fail(self):
        ok, bad = rolling_ok([{"amount": 10}], "amount",
                             "out", 2)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "missing column")
        self.assertEqual(bad["column"], "out")
        ok, bad = rolling_ok([{"amount": 10, "out": None},
                              7], "amount", "out", 2)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "row is not a dict")
        with self.assertRaises(ValueError):
            rolling_stats([{"amount": 10}], "amount",
                          "out", 2)

    def test_empty_fails_unless_stated(self):
        ok, bad = rolling_ok([], "amount", "out", 2)
        self.assertFalse(ok)
        self.assertIn("no rows", bad["reason"])
        self.assertTrue(rolling_ok(
            [], "amount", "out", 2, allow_empty=True)[0])

    def test_all_warmup_carries_no_evidence(self):
        report = check_rolling(SALES[:3], "amount",
                               "prev2", 2, **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertTrue(any("no row holds enough history"
                            in note
                            for note in report.notes))

    def test_stats_without_verdict(self):
        rows = with_output(4, 55)
        rows = with_output(6, 40, rows=rows)
        stats = rolling_stats(rows, "amount", "prev2", 2,
                              **KW)
        self.assertEqual(stats["rows"], 7)
        self.assertEqual(stats["groups"], 2)
        self.assertEqual(stats["computed_rows"], 3)
        self.assertEqual(stats["warmup_rows"], 4)
        self.assertEqual(stats["mismatches"], 2)
        self.assertEqual(stats["largest_abs_difference"],
                         Fraction(25))
        self.assertEqual(stats["first_violation_row"], 4)
        self.assertEqual(stats["violations"], 2)

    def test_bad_statements_raise(self):
        rows = [{"amount": 10, "out": None}]
        for call in (
                lambda: rolling_ok(rows, "", "out", 2),
                lambda: rolling_ok(rows, "amount", "", 2),
                lambda: rolling_ok(rows, "amount",
                                   "amount", 2),
                lambda: rolling_ok(rows, "amount", "out",
                                   2, op="median"),
                lambda: rolling_ok(rows, "amount", "out",
                                   0),
                lambda: rolling_ok(rows, "amount", "out",
                                   -1),
                lambda: rolling_ok(rows, "amount", "out",
                                   2.0),
                lambda: rolling_ok(rows, "amount", "out",
                                   True),
                lambda: rolling_ok(rows, "amount", "out",
                                   2, group_cols="amount"),
                lambda: rolling_ok(rows, "amount", "out",
                                   2, group_cols="out"),
                lambda: rolling_ok(rows, "amount", "out",
                                   2, group_cols=["g", "g"]),
                lambda: rolling_ok(
                    rows, "amount", "out", 2,
                    include_current="yes"),
                lambda: rolling_ok(rows, "amount", "out",
                                   2, min_periods=0),
                lambda: rolling_ok(rows, "amount", "out",
                                   2, min_periods=3),
                lambda: rolling_ok(rows, "amount", "out",
                                   2, min_periods=1.5),
                lambda: rolling_ok(rows, "amount", "out",
                                   2, nulls="zero"),
                lambda: rolling_ok(rows, "amount", "out",
                                   2, rel_tol=-1),
                lambda: rolling_ok(rows, "amount", "out",
                                   2, allow_empty="yes"),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_contract_factory_and_snapshot(self):
        contract = rolling_contract(
            "amount", "prev2", 2,
            group_cols=(c for c in ["store"]),
            name="prev2_feature")
        inputs = [{"store": row["store"],
                   "amount": row["amount"]} for row in SALES]
        self.assertTrue(contract.requires(inputs))
        self.assertFalse(contract.requires([{"amount": 1}]))
        self.assertTrue(contract.ensures(inputs, SALES))
        self.assertTrue(contract.ensures(inputs, SALES))
        self.assertFalse(contract.ensures(
            inputs, with_output(4, 50)))

        def add_prev2(rows):
            history = {}
            out = []
            for row in rows:
                seen = history.setdefault(row["store"], [])
                out.append({**row, "prev2": (
                    sum(seen[-2:]) if len(seen) >= 2
                    else None)})
                seen.append(row["amount"])
            return out

        report = check(
            add_prev2,
            [lambda rng: [dict(row) for row in inputs]],
            cases=20, seed=3, contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_worked_example(self):
        out = add_trailing_sales(
            [dict(row) for row in SALES_DAYS])
        self.assertEqual(
            [row["prev3_cents"] for row in out],
            [None, None, None, 6000, 9000,
             None, None, None, 60000])
        self.assertTrue(rolling_ok(
            out, "amount_cents", "prev3_cents", 3,
            group_cols="store")[0])
        contract = add_trailing_sales.__contract__
        self.assertTrue(contract.ensures(SALES_DAYS, out))
        # Rewriting an amount and summarizing the rewrite
        # breaks conservation even though the window still
        # recomputes from the rewritten values.
        rewritten = [dict(row) for row in out]
        rewritten[0]["amount_cents"] = 9999
        rewritten[3]["prev3_cents"] = 9999 + 2000 + 3000
        self.assertFalse(contract.ensures(SALES_DAYS,
                                          rewritten))

    def test_seeded_random_eval(self):
        # 300 seeded single group tables computed correctly
        # pass 300 of 300, across ops, windows, and stated
        # min_periods, with nulls skipped. A variant that
        # folds the current row in is detected in every
        # case where its output differs from the correct
        # one.
        rng = random.Random(20261228)
        detected = differed = 0
        for _ in range(300):
            n = rng.randint(0, 14)
            amounts = [None if rng.random() < 0.15
                       else rng.randint(-50, 50)
                       for _ in range(n)]
            window = rng.randint(1, 5)
            op = rng.choice(
                ["sum", "count", "mean", "min", "max"])
            min_periods = rng.randint(1, window)
            base = [{"amount": v} for v in amounts]
            correct = reference(base, window, op,
                                min_periods=min_periods)
            rows = [{**row, "out": out}
                    for row, out in zip(base, correct)]
            ok, bad = rolling_ok(
                rows, "amount", "out", window, op=op,
                min_periods=min_periods, allow_empty=True)
            self.assertTrue(ok, bad)
            folded = reference(base, window, op,
                               include_current=True,
                               min_periods=min_periods)
            if folded != correct:
                differed += 1
                rows = [{**row, "out": out}
                        for row, out in zip(base, folded)]
                ok, _ = rolling_ok(
                    rows, "amount", "out", window, op=op,
                    min_periods=min_periods,
                    allow_empty=True)
                detected += not ok
        self.assertGreater(differed, 0)
        self.assertEqual(detected, differed)

    def test_report_note_states_the_limit(self):
        report = check_rolling(SALES, "amount", "prev2", 2,
                               **KW)
        self.assertTrue(any(
            "correct window is not thereby a correct "
            "feature" in note for note in report.notes))


if __name__ == "__main__":
    unittest.main()
