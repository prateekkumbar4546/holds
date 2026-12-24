"""Value domain contracts: allowed values, numeric ranges,
string patterns, and null policy per column, exact over the
rows given."""
import math
import unittest
from fractions import Fraction

from holds import (Verdict, check, check_domain, domain_contract,
                   domain_ok, domain_stats)

SPEC = {
    "temp_c": {"min": -40, "max": 60},
    "status": {"allowed": ["ok", "degraded", "offline"]},
    "battery_pct": {"min": 0, "max": 100, "allow_null": True,
                    "max_null_fraction": 0.25},
    "sensor": {"pattern": r"[a-z]+-[0-9]+"},
}
ROWS = [
    {"sensor": "roof-1", "temp_c": 31.5, "status": "ok",
     "battery_pct": 87},
    {"sensor": "roof-2", "temp_c": 33.0, "status": "ok",
     "battery_pct": 64},
    {"sensor": "yard-1", "temp_c": 29.5, "status": "degraded",
     "battery_pct": None},
    {"sensor": "yard-2", "temp_c": 30.0, "status": "ok",
     "battery_pct": 92},
]


def changed(row, **updates):
    rows = [dict(r) for r in ROWS]
    rows[row].update(updates)
    return rows


class TestDomain(unittest.TestCase):
    def test_clean_rows_pass_and_report(self):
        report = check_domain(ROWS, SPEC)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 4)
        ok, bad = domain_ok(ROWS, SPEC)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_range_bounds_included_by_default(self):
        spec = {"x": {"min": 0, "max": 100}}
        self.assertTrue(domain_ok([{"x": 0}, {"x": 100}], spec)[0])
        ok, bad = domain_ok([{"x": 100.5}], spec)
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "x")
        self.assertEqual(bad["row"], 0)
        self.assertIn("maximum", bad["reason"])

    def test_exclusive_bounds(self):
        spec = {"x": {"min": 0, "max": 1, "min_exclusive": True,
                      "max_exclusive": True}}
        self.assertTrue(domain_ok([{"x": 0.5}], spec)[0])
        self.assertFalse(domain_ok([{"x": 0}], spec)[0])
        self.assertFalse(domain_ok([{"x": 1}], spec)[0])

    def test_range_arithmetic_is_exact(self):
        # 0.1 + 0.2 is past the exact binary value of 0.3.
        spec = {"x": {"max": 0.3}}
        self.assertTrue(domain_ok([{"x": 0.3}], spec)[0])
        self.assertFalse(domain_ok([{"x": 0.1 + 0.2}], spec)[0])

    def test_non_numbers_in_ranged_column_fail(self):
        spec = {"x": {"min": 0, "max": 10}}
        for value in (True, "5", math.nan, math.inf, -math.inf):
            ok, bad = domain_ok([{"x": 5}, {"x": value}], spec)
            self.assertFalse(ok, value)
            self.assertEqual(bad["row"], 1)

    def test_allowed_values_compare_by_repr(self):
        spec = {"x": {"allowed": [1, "ok"]}}
        self.assertTrue(domain_ok([{"x": 1}], spec)[0])
        for value in (True, 1.0, "1", "OK"):
            self.assertFalse(domain_ok([{"x": value}], spec)[0],
                             value)

    def test_unknown_status_names_row_and_stated(self):
        ok, bad = domain_ok(changed(2, status="unknown"), SPEC)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 2)
        self.assertEqual(bad["column"], "status")
        self.assertEqual(bad["stated"]["allowed"],
                         ["'ok'", "'degraded'", "'offline'"])

    def test_pattern_must_match_whole_value(self):
        spec = {"code": {"pattern": r"[A-Z]{3}"}}
        self.assertTrue(domain_ok([{"code": "USD"}], spec)[0])
        for value in ("US", "USDX", "xUSD", "usd", 123):
            self.assertFalse(
                domain_ok([{"code": value}], spec)[0], value)

    def test_null_fails_unless_allowed(self):
        ok, bad = domain_ok(changed(0, temp_c=None), SPEC)
        self.assertFalse(ok)
        self.assertIn("null", bad["reason"])
        spec = {"x": {"min": 0, "allow_null": True}}
        self.assertTrue(domain_ok([{"x": None}], spec)[0])

    def test_null_fraction_boundary_included(self):
        # One null in four rows is exactly the stated quarter.
        self.assertTrue(domain_ok(ROWS, SPEC)[0])
        rows = changed(0, battery_pct=None)
        ok, bad = domain_ok(rows, SPEC)
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "battery_pct")
        self.assertEqual(bad["nulls"], 2)
        self.assertIn("null fraction", bad["reason"])

    def test_null_fraction_exact_not_float(self):
        spec = {"x": {"min": 0, "allow_null": True,
                      "max_null_fraction": Fraction(1, 3)}}
        rows = [{"x": None}, {"x": 1}, {"x": 2}]
        self.assertTrue(domain_ok(rows, spec)[0])
        rows[1]["x"] = None
        self.assertFalse(domain_ok(rows, spec)[0])

    def test_missing_column_and_non_dict_fail(self):
        ok, bad = domain_ok([{"temp_c": 20}], SPEC)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "missing column")
        ok, bad = domain_ok([ROWS[0], "nope"], SPEC)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 1)

    def test_malformed_beats_earlier_violation(self):
        rows = changed(0, temp_c=999)
        del rows[3]["status"]
        ok, bad = domain_ok(rows, SPEC)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "missing column")
        self.assertEqual(bad["row"], 3)

    def test_empty_batch_is_no_evidence(self):
        ok, bad = domain_ok([], SPEC)
        self.assertFalse(ok)
        self.assertIn("no rows", bad["reason"])
        self.assertTrue(domain_ok([], SPEC, allow_empty=True)[0])

    def test_first_violation_and_counts(self):
        rows = changed(3, temp_c=999)
        rows[1]["status"] = "unknown"
        rows[2]["temp_c"] = -999
        ok, bad = domain_ok(rows, SPEC)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 1)
        self.assertEqual(bad["violations"], 3)
        self.assertEqual(bad["rows"], 4)

    def test_combined_allowed_and_range(self):
        spec = {"x": {"allowed": [0, 5, 10], "min": 0, "max": 10}}
        self.assertTrue(domain_ok([{"x": 5}], spec)[0])
        self.assertFalse(domain_ok([{"x": 7}], spec)[0])

    def test_stats_without_verdict(self):
        stats = domain_stats(ROWS, SPEC)
        self.assertEqual(stats["rows"], 4)
        battery = stats["columns"]["battery_pct"]
        self.assertEqual(battery["nulls"], 1)
        self.assertEqual(battery["null_fraction"], Fraction(1, 4))
        self.assertEqual(battery["distinct"], 3)
        self.assertEqual(battery["min"], Fraction(64))
        self.assertEqual(battery["max"], Fraction(92))
        temp = stats["columns"]["temp_c"]
        self.assertEqual(temp["violations"], 0)
        self.assertIsNone(temp["first_violation_row"])

    def test_stats_counts_violations(self):
        stats = domain_stats(changed(0, temp_c=999), SPEC)
        temp = stats["columns"]["temp_c"]
        self.assertEqual(temp["violations"], 1)
        self.assertEqual(temp["first_violation_row"], 0)
        self.assertEqual(temp["max"], Fraction(999))

    def test_stats_raises_on_malformed(self):
        with self.assertRaises(ValueError):
            domain_stats([{"temp_c": 20}], SPEC)

    def test_bad_specs_raise(self):
        bad_specs = [
            {},
            {"x": {}},
            {"x": {"minimum": 0}},
            {"x": {"min": 10, "max": 0}},
            {"x": {"min": 5, "max": 5, "max_exclusive": True}},
            {"x": {"min": True}},
            {"x": {"min": "0"}},
            {"x": {"min": math.inf}},
            {"x": {"min_exclusive": True}},
            {"x": {"allowed": []}},
            {"x": {"allowed": "ok"}},
            {"x": {"allowed": [None]}},
            {"x": {"allowed": [math.nan]}},
            {"x": {"allowed": ["ok", "ok"]}},
            {"x": {"pattern": "[unclosed"}},
            {"x": {"pattern": ""}},
            {"x": {"pattern": "[a-z]+", "min": 0}},
            {"x": {"allow_null": True}},
            {"x": {"min": 0, "max_null_fraction": 0.5}},
            {"x": {"min": 0, "allow_null": True,
                   "max_null_fraction": 1.5}},
            {"x": {"min": 0, "allow_null": "yes"}},
            {"": {"min": 0}},
        ]
        for spec in bad_specs:
            with self.assertRaises(ValueError, msg=repr(spec)):
                domain_ok(ROWS, spec)

    def test_allowed_breaking_own_rule_raises(self):
        with self.assertRaises(ValueError):
            domain_ok(ROWS, {"x": {"allowed": [0, 200],
                                   "max": 100}})
        with self.assertRaises(ValueError):
            domain_ok(ROWS, {"x": {"allowed": ["USD", "usd"],
                                   "pattern": r"[A-Z]{3}"}})

    def test_contract_factory(self):
        contract = domain_contract(SPEC)

        def publish(rows):
            return [dict(row) for row in rows]

        report = check(publish, [lambda rng: [dict(r) for r in ROWS]],
                       cases=5, seed=1, contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)

        def fahrenheit(rows):
            return [{**row, "temp_c": row["temp_c"] * 9 / 5 + 32}
                    for row in rows]

        report = check(fahrenheit,
                       [lambda rng: [dict(r) for r in ROWS]],
                       cases=5, seed=1, contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_contract_snapshots_spec(self):
        spec = {"x": {"max": 10}}
        contract = domain_contract(spec)
        spec["x"]["max"] = 1000
        self.assertTrue(contract.ensures([{"x": 5}], [{"x": 5}]))
        self.assertFalse(contract.ensures([{"x": 5}], [{"x": 50}]))

    def test_contract_requires_shape_only(self):
        contract = domain_contract(SPEC)
        self.assertTrue(contract.requires(ROWS))
        # Values out of domain still meet the precondition; the
        # ensures side is what judges them.
        self.assertTrue(contract.requires(changed(0, temp_c=999)))
        self.assertFalse(contract.requires([{"temp_c": 20}]))
        self.assertFalse(contract.requires("nope"))

    def test_contract_bad_spec_raises_at_build(self):
        with self.assertRaises(ValueError):
            domain_contract({"x": {"min": 10, "max": 0}})

    def test_check_report_notes(self):
        report = check_domain(changed(0, battery_pct=None), SPEC)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertTrue(any("not thereby correct" in note
                            for note in report.notes))
        self.assertTrue(any("battery_pct: violations=0 nulls=2"
                            in note for note in report.notes))


if __name__ == "__main__":
    unittest.main()
