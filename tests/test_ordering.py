"""Ordering contracts: stated column chains in order on every
row, with strictness, null policy, and a largest allowed gap
per chain, exact over the rows given."""
import math
import unittest
from datetime import datetime, timedelta, timezone
from fractions import Fraction

from holds import (Verdict, check, check_ordering,
                   ordering_contract, ordering_ok,
                   ordering_stats)

CHAIN = [{
    "columns": ["created_at", "paid_at", "shipped_at",
                "delivered_at"],
    "allow_null": True,
    "max_gap": 10_080,
}]
ROWS = [
    {"order_id": 1, "created_at": 0, "paid_at": 10,
     "shipped_at": 200, "delivered_at": 1_500},
    {"order_id": 2, "created_at": 30, "paid_at": 45,
     "shipped_at": 300, "delivered_at": 1_800},
    {"order_id": 3, "created_at": 60, "paid_at": 60,
     "shipped_at": 400, "delivered_at": None},
    {"order_id": 4, "created_at": 90, "paid_at": 120,
     "shipped_at": 500, "delivered_at": 2_100},
]


def changed(row, **updates):
    rows = [dict(r) for r in ROWS]
    rows[row].update(updates)
    return rows


class TestOrdering(unittest.TestCase):
    def test_clean_rows_pass_and_report(self):
        report = check_ordering(ROWS, CHAIN)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 4)
        ok, bad = ordering_ok(ROWS, CHAIN)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_equal_neighbours_pass_unless_strict(self):
        # Row 3 was paid the minute it was created.
        self.assertTrue(ordering_ok(ROWS, CHAIN)[0])
        strict = [{"columns": ["start", "end"], "strict": True}]
        self.assertTrue(
            ordering_ok([{"start": 1, "end": 2}], strict)[0])
        ok, bad = ordering_ok([{"start": 2, "end": 2}], strict)
        self.assertFalse(ok)
        self.assertIn("strict", bad["reason"])
        self.assertEqual(bad["gap"], "0")

    def test_out_of_order_names_row_and_stages(self):
        ok, bad = ordering_ok(changed(1, delivered_at=100), CHAIN)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 1)
        self.assertEqual(bad["earlier_column"], "shipped_at")
        self.assertEqual(bad["later_column"], "delivered_at")
        self.assertEqual(bad["earlier_value"], "300")
        self.assertEqual(bad["later_value"], "100")
        self.assertEqual(bad["gap"], "-200")
        self.assertEqual(bad["violations"], 1)

    def test_single_chain_shorthands(self):
        rows = [{"p10": 5, "p50": 9, "p90": 20}]
        self.assertTrue(
            ordering_ok(rows, ["p10", "p50", "p90"])[0])
        self.assertTrue(ordering_ok(
            rows, {"columns": ["p10", "p50", "p90"]})[0])
        self.assertFalse(ordering_ok(
            [{"p10": 5, "p50": 30, "p90": 20}],
            ["p10", "p50", "p90"])[0])

    def test_multiple_chains(self):
        chains = [["p10", "p50", "p90"], ["low", "high"]]
        rows = [{"p10": 1, "p50": 2, "p90": 3,
                 "low": 0, "high": 10}]
        self.assertTrue(ordering_ok(rows, chains)[0])
        rows[0]["high"] = -1
        ok, bad = ordering_ok(rows, chains)
        self.assertFalse(ok)
        self.assertEqual(bad["chain"], ["low", "high"])
        self.assertEqual(bad["chains"], 2)

    def test_null_fails_unless_allowed(self):
        chain = [["created_at", "paid_at"]]
        ok, bad = ordering_ok(
            [{"created_at": 0, "paid_at": None}], chain)
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "paid_at")
        self.assertIn("null", bad["reason"])
        allowed = [{"columns": ["created_at", "paid_at"],
                    "allow_null": True}]
        self.assertTrue(ordering_ok(
            [{"created_at": 0, "paid_at": None}], allowed)[0])

    def test_stages_around_a_null_still_compare(self):
        # Shipped missing does not excuse delivered before
        # created.
        rows = [{"created_at": 100, "paid_at": 110,
                 "shipped_at": None, "delivered_at": 50}]
        ok, bad = ordering_ok(rows, CHAIN)
        self.assertFalse(ok)
        self.assertEqual(bad["earlier_column"], "paid_at")
        self.assertEqual(bad["later_column"], "delivered_at")

    def test_max_gap_boundary_included(self):
        chain = [{"columns": ["start", "end"], "max_gap": 60}]
        self.assertTrue(
            ordering_ok([{"start": 0, "end": 60}], chain)[0])
        ok, bad = ordering_ok([{"start": 0, "end": 61}], chain)
        self.assertFalse(ok)
        self.assertIn("max_gap", bad["reason"])
        self.assertEqual(bad["stated"]["max_gap"], "60")

    def test_max_gap_exact_not_float(self):
        # 0.1 + 0.2 is past the exact binary value of 0.3.
        chain = [{"columns": ["start", "end"], "max_gap": 0.3}]
        self.assertTrue(
            ordering_ok([{"start": 0, "end": 0.3}], chain)[0])
        self.assertFalse(ordering_ok(
            [{"start": 0, "end": 0.1 + 0.2}], chain)[0])

    def test_datetimes_and_timedelta_gap(self):
        chain = [{"columns": ["shipped_at", "delivered_at"],
                  "max_gap": timedelta(days=7)}]
        shipped = datetime(2026, 12, 20, 9, 0)
        rows = [{"shipped_at": shipped,
                 "delivered_at": shipped + timedelta(days=7)}]
        self.assertTrue(ordering_ok(rows, chain)[0])
        rows[0]["delivered_at"] += timedelta(seconds=1)
        ok, bad = ordering_ok(rows, chain)
        self.assertFalse(ok)
        self.assertIn("max_gap", bad["reason"])
        stats = ordering_stats(
            [{"shipped_at": shipped,
              "delivered_at": shipped + timedelta(days=2)}],
            chain)
        self.assertEqual(stats["chains"][0]["largest_gap"],
                         timedelta(days=2))

    def test_max_gap_in_wrong_units_fails_named(self):
        chain = [{"columns": ["start", "end"],
                  "max_gap": timedelta(days=1)}]
        ok, bad = ordering_ok([{"start": 0, "end": 5}], chain)
        self.assertFalse(ok)
        self.assertIn("cannot be compared", bad["reason"])

    def test_non_orderable_values_fail(self):
        chain = [["start", "end"]]
        for value in (True, "5", math.nan, math.inf, -math.inf):
            ok, bad = ordering_ok(
                [{"start": 0, "end": 5},
                 {"start": 0, "end": value}], chain)
            self.assertFalse(ok, value)
            self.assertEqual(bad["row"], 1)
            self.assertEqual(bad["column"], "end")

    def test_mixed_kinds_fail_as_incomparable(self):
        chain = [["start", "end"]]
        ok, bad = ordering_ok(
            [{"start": 0, "end": datetime(2026, 12, 20)}],
            chain)
        self.assertFalse(ok)
        self.assertIn("cannot be compared", bad["reason"])
        aware = datetime(2026, 12, 20, tzinfo=timezone.utc)
        naive = datetime(2026, 12, 21)
        ok, bad = ordering_ok(
            [{"start": aware, "end": naive}], chain)
        self.assertFalse(ok)
        self.assertIn("cannot be compared", bad["reason"])

    def test_missing_column_and_non_dict_fail(self):
        ok, bad = ordering_ok([{"created_at": 0}], CHAIN)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "missing column")
        ok, bad = ordering_ok([ROWS[0], "nope"], CHAIN)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 1)

    def test_malformed_beats_earlier_violation(self):
        rows = changed(0, delivered_at=0)
        del rows[3]["paid_at"]
        ok, bad = ordering_ok(rows, CHAIN)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "missing column")
        self.assertEqual(bad["row"], 3)

    def test_empty_batch_is_no_evidence(self):
        ok, bad = ordering_ok([], CHAIN)
        self.assertFalse(ok)
        self.assertIn("no rows", bad["reason"])
        self.assertTrue(
            ordering_ok([], CHAIN, allow_empty=True)[0])

    def test_first_violation_and_counts(self):
        rows = changed(3, delivered_at=0)
        rows[1]["paid_at"] = 0
        rows[2]["shipped_at"] = 0
        ok, bad = ordering_ok(rows, CHAIN)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 1)
        self.assertEqual(bad["violations"], 3)
        self.assertEqual(bad["chain_violations"], 3)
        self.assertEqual(bad["rows"], 4)

    def test_stats_without_verdict(self):
        stats = ordering_stats(ROWS, CHAIN)
        self.assertEqual(stats["rows"], 4)
        chain = stats["chains"][0]
        self.assertEqual(chain["comparisons"], 11)
        self.assertEqual(chain["nulls"], 1)
        self.assertEqual(chain["violations"], 0)
        self.assertIsNone(chain["first_violation_row"])
        self.assertEqual(chain["smallest_gap"], Fraction(0))
        self.assertEqual(chain["largest_gap"], Fraction(1600))
        self.assertTrue(chain["gaps_comparable"])

    def test_stats_counts_violations(self):
        stats = ordering_stats(changed(0, delivered_at=100),
                               CHAIN)
        chain = stats["chains"][0]
        self.assertEqual(chain["violations"], 1)
        self.assertEqual(chain["first_violation_row"], 0)
        self.assertEqual(chain["smallest_gap"], Fraction(-100))

    def test_stats_raises_on_malformed(self):
        with self.assertRaises(ValueError):
            ordering_stats([{"created_at": 0}], CHAIN)

    def test_bad_chains_raise(self):
        bad_chains = [
            [],
            "created_at",
            [["only"]],
            [["a", "a"]],
            [["a", "b"], ["a", "b"]],
            [["a", 2]],
            [["a", ""]],
            [{"strict": True}],
            [{"columns": ["a", "b"], "stric": True}],
            [{"columns": ["a", "b"], "strict": "yes"}],
            [{"columns": ["a", "b"], "allow_null": 1}],
            [{"columns": ["a", "b"], "max_gap": -1}],
            [{"columns": ["a", "b"], "max_gap": "60"}],
            [{"columns": ["a", "b"], "max_gap": True}],
            [{"columns": ["a", "b"], "max_gap": math.inf}],
            [{"columns": ["a", "b"], "strict": True,
              "max_gap": 0}],
            [{"columns": "ab"}],
            [42],
        ]
        for chains in bad_chains:
            with self.assertRaises(ValueError, msg=repr(chains)):
                ordering_ok(ROWS, chains)
        with self.assertRaises(ValueError):
            ordering_ok(ROWS, CHAIN, allow_empty="yes")

    def test_contract_factory(self):
        contract = ordering_contract(CHAIN)

        def publish(rows):
            return [dict(row) for row in rows]

        report = check(publish,
                       [lambda rng: [dict(r) for r in ROWS]],
                       cases=5, seed=1, contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)

        def delivered_first(rows):
            return [{**row, "delivered_at": 0}
                    if row["delivered_at"] is not None else row
                    for row in rows]

        report = check(delivered_first,
                       [lambda rng: [dict(r) for r in ROWS]],
                       cases=5, seed=1, contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_contract_snapshots_chains(self):
        chains = [{"columns": ["start", "end"], "max_gap": 60}]
        contract = ordering_contract(chains)
        chains[0]["max_gap"] = 10_000
        self.assertTrue(contract.ensures(
            [{"start": 0, "end": 30}], [{"start": 0, "end": 30}]))
        self.assertFalse(contract.ensures(
            [{"start": 0, "end": 30}],
            [{"start": 0, "end": 500}]))

    def test_contract_requires_shape_only(self):
        contract = ordering_contract(CHAIN)
        self.assertTrue(contract.requires(ROWS))
        # Stages out of order still meet the precondition; the
        # ensures side is what judges them.
        self.assertTrue(
            contract.requires(changed(0, delivered_at=0)))
        self.assertFalse(contract.requires([{"created_at": 0}]))
        self.assertFalse(contract.requires("nope"))

    def test_contract_bad_chain_raises_at_build(self):
        with self.assertRaises(ValueError):
            ordering_contract([["a", "a"]])

    def test_check_report_notes(self):
        report = check_ordering(changed(0, delivered_at=100),
                                CHAIN)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertTrue(any("not thereby" in note
                            for note in report.notes))
        self.assertTrue(any("violations=1" in note
                            for note in report.notes))


if __name__ == "__main__":
    unittest.main()
