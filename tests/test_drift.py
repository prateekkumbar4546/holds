import math
import os
import sys
import unittest
from decimal import Decimal
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "examples"))

from holds import (Verdict, check, check_drift, drift_contract,
                   drift_ok, drift_stats)
from dataframe_contracts import REFERENCE_MINUTES, publish_minutes

REFERENCE = [{"minutes": value} for value in range(100)]


def shifted(amount, rows=REFERENCE):
    return [{"minutes": row["minutes"] + amount} for row in rows]


class TestDrift(unittest.TestCase):
    def test_identical_batches_pass_with_zero_psi(self):
        report = check_drift(REFERENCE, list(reversed(REFERENCE)),
                             "minutes")
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 200)
        self.assertIn("minutes psi=0.0", report.notes[-1])
        self.assertIn("not a significance test", report.notes[0])

    def test_same_distribution_at_twice_the_size_passes(self):
        current = REFERENCE + REFERENCE
        ok, bad = drift_ok(REFERENCE, current, "minutes")
        self.assertTrue(ok, bad)

    def test_small_shift_within_stated_bound_passes(self):
        stats = drift_stats(REFERENCE, shifted(1), "minutes")
        psi = stats["per_column"]["minutes"]["psi"]
        self.assertGreater(psi, 0.0)
        self.assertLess(psi, 0.01)
        ok, bad = drift_ok(REFERENCE, shifted(1), "minutes")
        self.assertTrue(ok, bad)

    def test_shifted_batch_fails_naming_column_and_evidence(self):
        report = check_drift(REFERENCE, shifted(30), "minutes")
        self.assertEqual(report.verdict, Verdict.FAILED)
        bad = report.counterexample
        self.assertEqual(bad["column"], "minutes")
        self.assertGreater(float(bad["psi"]), 0.25)
        self.assertEqual(bad["reference_median"], "49.5")
        self.assertEqual(bad["current_median"], "79.5")
        self.assertEqual(bad["quantile_shifts"]["p50"], "30.0")
        self.assertEqual(len(bad["reference_bin_shares"]), 10)
        self.assertEqual(bad["current_bin_shares"][-1], "0.4")

    def test_psi_exactly_at_the_bound_passes(self):
        psi = drift_stats(REFERENCE, shifted(30),
                          "minutes")["per_column"]["minutes"]["psi"]
        ok, bad = drift_ok(REFERENCE, shifted(30), "minutes",
                           max_psi=psi)
        self.assertTrue(ok, bad)
        ok, _ = drift_ok(REFERENCE, shifted(30), "minutes",
                         max_psi=psi / 2)
        self.assertFalse(ok)

    def test_tail_move_psi_misses_quantile_bound_catches(self):
        # The top decile keeps its bin share, so PSI is zero.
        # The stated quantile bound is what catches it, and the
        # counterexample says which quantile moved.
        current = ([{"minutes": value} for value in range(90)]
                   + [{"minutes": 1000}] * 10)
        stats = drift_stats(REFERENCE, current, "minutes")
        column = stats["per_column"]["minutes"]
        self.assertEqual(column["psi"], 0.0)
        self.assertEqual(column["max_quantile_shift_at"], "p90")
        ok, bad = drift_ok(REFERENCE, current, "minutes")
        self.assertTrue(ok, bad)
        ok, bad = drift_ok(
            REFERENCE, current, "minutes",
            max_normalized_quantile_shift=1.0)
        self.assertFalse(ok)
        self.assertEqual(bad["max_quantile_shift_at"], "p90")
        self.assertGreater(
            float(bad["max_normalized_quantile_shift"]), 1.0)

    def test_collapsed_to_constant_fails(self):
        current = [{"minutes": 50}] * 100
        ok, bad = drift_ok(REFERENCE, current, "minutes")
        self.assertFalse(ok)
        self.assertGreater(float(bad["psi"]), 0.25)

    def test_second_column_named_when_first_is_fine(self):
        reference = [{"a": i, "b": i} for i in range(100)]
        current = [{"a": i, "b": i + 50} for i in range(100)]
        ok, bad = drift_ok(reference, current, ["a", "b"])
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "b")

    def test_joint_drift_is_not_checked_and_note_says_so(self):
        # Same marginals, pairing reversed. Univariate drift
        # passes; the report note states the limit.
        reference = [{"a": i, "b": i} for i in range(100)]
        current = [{"a": i, "b": 99 - i} for i in range(100)]
        report = check_drift(reference, current, ["a", "b"])
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertIn("joint drift", report.notes[0])

    def test_constant_reference_same_value_passes(self):
        reference = [{"flag": 7}] * 50
        ok, bad = drift_ok(reference, [{"flag": 7}] * 40, "flag")
        self.assertTrue(ok, bad)
        stats = drift_stats(reference, [{"flag": 7}] * 40, "flag")
        self.assertEqual(
            stats["per_column"]["flag"]["psi"], 0.0)

    def test_constant_reference_shifted_fails_without_psi(self):
        reference = [{"flag": 7}] * 50
        current = [{"flag": 7}] * 40 + [{"flag": 8}] * 10
        ok, bad = drift_ok(reference, current, "flag")
        self.assertFalse(ok)
        self.assertIn("constant reference", bad["reason"])
        self.assertEqual(bad["reference_constant"], "7.0")
        self.assertEqual(bad["current_different_fraction"], "0.2")
        stats = drift_stats(reference, current, "flag")
        self.assertIsNone(stats["per_column"]["flag"]["psi"])

    def test_empty_and_small_batches_fail_as_insufficient(self):
        for reference, current in (([], REFERENCE),
                                   (REFERENCE, []),
                                   (REFERENCE[:19], REFERENCE),
                                   (REFERENCE, REFERENCE[:19])):
            ok, bad = drift_ok(reference, current, "minutes")
            self.assertFalse(ok)
            self.assertIn("insufficient rows", bad["reason"])
            self.assertEqual(bad["min_rows"], 20)

    def test_small_batch_passes_only_with_stated_lower_floor(self):
        small = REFERENCE[:5]
        ok, bad = drift_ok(small, small, "minutes", min_rows=5)
        self.assertTrue(ok, bad)

    def test_bad_values_fail_named_not_skipped(self):
        for value in (None, float("nan"), float("inf"), True, "30"):
            current = [dict(row) for row in REFERENCE]
            current[3]["minutes"] = value
            ok, bad = drift_ok(REFERENCE, current, "minutes")
            self.assertFalse(ok, value)
            self.assertEqual(bad["row"], 3)
            self.assertEqual(bad["column"], "minutes")
            self.assertIn("current value", bad["reason"])

    def test_missing_column_and_non_dict_row_fail(self):
        current = [dict(row) for row in REFERENCE]
        del current[0]["minutes"]
        ok, bad = drift_ok(REFERENCE, current, "minutes")
        self.assertFalse(ok)
        self.assertIn("missing column", bad["reason"])
        ok, bad = drift_ok(REFERENCE, [42] * 30, "minutes")
        self.assertFalse(ok)
        self.assertIn("not a dict", bad["reason"])
        ok, bad = drift_ok([{"other": 1}] * 30, REFERENCE,
                           "minutes")
        self.assertFalse(ok)
        self.assertIn("reference row missing", bad["reason"])

    def test_decimal_and_fraction_values_accepted(self):
        reference = [{"x": Decimal(i)} for i in range(100)]
        current = [{"x": Fraction(i)} for i in range(100)]
        ok, bad = drift_ok(reference, current, "x")
        self.assertTrue(ok, bad)

    def test_repeated_values_give_fewer_effective_bins(self):
        reference = [{"flag": i % 2} for i in range(100)]
        current = [{"flag": 0}] * 90 + [{"flag": 1}] * 10
        stats = drift_stats(reference, current, "flag")
        column = stats["per_column"]["flag"]
        self.assertLess(column["effective_bins"], 10)
        self.assertAlmostEqual(
            sum(column["reference_bin_shares"]), 1.0)
        self.assertAlmostEqual(
            sum(column["current_bin_shares"]), 1.0)
        ok, _ = drift_ok(reference, current, "flag")
        self.assertFalse(ok)

    def test_stats_shape_and_quantiles(self):
        stats = drift_stats(REFERENCE, shifted(10), "minutes",
                            bins=5)
        self.assertEqual(stats["reference_rows"], 100)
        self.assertEqual(stats["current_rows"], 100)
        column = stats["per_column"]["minutes"]
        self.assertEqual(column["effective_bins"], 5)
        self.assertEqual(len(column["bin_edges"]), 4)
        self.assertEqual(column["reference_quantiles"]["p50"], 49.5)
        self.assertEqual(column["current_quantiles"]["p50"], 59.5)
        self.assertEqual(column["quantile_shifts"]["p50"], 10.0)
        self.assertNotIn("_normalized_exact", column)

    def test_stats_raises_on_malformed_or_empty(self):
        with self.assertRaises(ValueError):
            drift_stats([], REFERENCE, "minutes")
        with self.assertRaises(ValueError):
            drift_stats(REFERENCE, [{"minutes": None}] * 30,
                        "minutes")

    def test_bad_arguments_raise(self):
        for kwargs in ({"columns": []},
                       {"columns": ["a", "a"]},
                       {"columns": "minutes", "bins": 1},
                       {"columns": "minutes", "bins": True},
                       {"columns": "minutes", "max_psi": -1},
                       {"columns": "minutes",
                        "max_psi": float("nan")},
                       {"columns": "minutes",
                        "max_normalized_quantile_shift": -0.5},
                       {"columns": "minutes", "min_rows": 0}):
            columns = kwargs.pop("columns")
            with self.assertRaises(ValueError, msg=str(kwargs)):
                drift_ok(REFERENCE, REFERENCE, columns, **kwargs)

    def test_contract_example_passes_and_shift_fails(self):
        rows = [dict(row) for row in REFERENCE_MINUTES]
        self.assertEqual(publish_minutes(rows), rows)
        with self.assertRaises(Exception):
            publish_minutes(shifted(30))

    def test_contract_check_search(self):
        def batch(rng):
            return [dict(row) for row in REFERENCE]

        report = check(publish_minutes, [batch], cases=5, seed=1)
        self.assertEqual(report.verdict, Verdict.TESTED)

        def shift_all(rows):
            return shifted(30, rows)

        report = check(shift_all, [batch], cases=5, seed=1,
                       contract=publish_minutes.__contract__)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_contract_snapshots_reference(self):
        reference = [dict(row) for row in REFERENCE]
        contract = drift_contract(reference, "minutes")
        for row in reference:
            row["minutes"] += 1000
        ok = contract.ensures(
            REFERENCE, [dict(row) for row in REFERENCE])
        self.assertTrue(ok)

    def test_contract_factory_rejects_bad_reference(self):
        with self.assertRaises(ValueError):
            drift_contract(REFERENCE[:10], "minutes")
        with self.assertRaises(ValueError):
            drift_contract([{"minutes": None}] * 30, "minutes")

    def test_zero_spread_reference_quantile_bound(self):
        # Interquartile range and p90 to p10 are both zero, so
        # the normalized shift falls back to the full range
        # instead of dividing by zero.
        reference = [{"x": 0}] * 95 + [{"x": 100}] * 5
        current = [{"x": 0}] * 95 + [{"x": 200}] * 5
        stats = drift_stats(reference, current, "x")
        column = stats["per_column"]["x"]
        self.assertTrue(math.isfinite(
            column["max_normalized_quantile_shift"]))


if __name__ == "__main__":
    unittest.main()
