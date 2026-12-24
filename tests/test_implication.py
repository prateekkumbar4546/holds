"""Cross-field implication contracts: when stated columns look
one way, stated other columns must look another, exact over
the rows given, with untriggered rules named as no evidence."""
import math
import unittest
from fractions import Fraction

from holds import (Verdict, check, check_implication,
                   implication_contract, implication_ok,
                   implication_stats)

RULES = [
    {"name": "delivered-has-times",
     "when": {"status": {"equals": "delivered"}},
     "then": {"shipped_at": {"is_null": False},
              "delivered_at": {"is_null": False}}},
    {"name": "refund-is-a-refund",
     "when": {"refund_cents": {"min": 1}},
     "then": {"status": {"in": ["refunded",
                                "partially_refunded"]},
              "refund_cents": {"lte_column": "paid_cents"}}},
    {"name": "discount-names-coupon",
     "when": {"discount_pct": {"min": 1}},
     "then": {"coupon_code": {"is_null": False}}},
    {"name": "cancelled-never-shipped",
     "when": {"status": {"equals": "cancelled"}},
     "then": {"shipped_at": {"is_null": True},
              "delivered_at": {"is_null": True}}},
]
ROWS = [
    {"order_id": 1, "status": "delivered", "paid_cents": 5_000,
     "refund_cents": 0, "discount_pct": 10,
     "coupon_code": "SAVE10", "shipped_at": 200,
     "delivered_at": 1_500},
    {"order_id": 2, "status": "partially_refunded",
     "paid_cents": 8_000, "refund_cents": 2_000,
     "discount_pct": 0, "coupon_code": None,
     "shipped_at": 300, "delivered_at": 1_800},
    {"order_id": 3, "status": "paid", "paid_cents": 3_000,
     "refund_cents": 0, "discount_pct": 0,
     "coupon_code": None, "shipped_at": None,
     "delivered_at": None},
    {"order_id": 4, "status": "cancelled", "paid_cents": 4_000,
     "refund_cents": 0, "discount_pct": 0,
     "coupon_code": None, "shipped_at": None,
     "delivered_at": None},
]


def changed(row, **updates):
    rows = [dict(r) for r in ROWS]
    rows[row].update(updates)
    return rows


class TestImplication(unittest.TestCase):
    def test_clean_rows_pass_and_report(self):
        report = check_implication(ROWS, RULES)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 4)
        ok, bad = implication_ok(ROWS, RULES)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_delivered_without_time_names_rule_and_row(self):
        ok, bad = implication_ok(
            changed(0, delivered_at=None), RULES)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 0)
        self.assertEqual(bad["rule"], "delivered-has-times")
        self.assertEqual(bad["when"], {"status": "'delivered'"})
        self.assertEqual(bad["failed"][0]["column"],
                         "delivered_at")
        self.assertEqual(bad["failed"][0]["value"], "None")
        self.assertEqual(bad["violations"], 1)

    def test_refund_above_paid_names_both_columns(self):
        ok, bad = implication_ok(
            changed(1, refund_cents=8_001), RULES)
        self.assertFalse(ok)
        self.assertEqual(bad["rule"], "refund-is-a-refund")
        failed = bad["failed"][0]
        self.assertEqual(failed["column"], "refund_cents")
        self.assertEqual(failed["other_column"], "paid_cents")
        self.assertEqual(failed["other_value"], "8000")

    def test_refund_equal_to_paid_passes(self):
        self.assertTrue(implication_ok(
            changed(1, refund_cents=8_000), RULES)[0])

    def test_refund_without_refunded_status_fails(self):
        ok, bad = implication_ok(
            changed(2, refund_cents=100), RULES)
        self.assertFalse(ok)
        self.assertEqual(bad["failed"][0]["column"], "status")

    def test_discount_without_coupon_fails(self):
        ok, bad = implication_ok(
            changed(0, coupon_code=None), RULES)
        self.assertFalse(ok)
        self.assertEqual(bad["rule"], "discount-names-coupon")

    def test_cancelled_that_shipped_fails(self):
        ok, bad = implication_ok(
            changed(3, shipped_at=100), RULES)
        self.assertFalse(ok)
        self.assertEqual(bad["rule"],
                         "cancelled-never-shipped")

    def test_converse_is_not_checked(self):
        # A delivery time present does not make a row
        # delivered; no rule states that direction.
        rows = changed(2, shipped_at=100, delivered_at=900)
        self.assertTrue(implication_ok(rows, RULES)[0])

    def test_single_rule_shorthand(self):
        rule = RULES[0]
        self.assertTrue(implication_ok(ROWS, rule)[0])
        self.assertFalse(implication_ok(
            changed(0, shipped_at=None), rule)[0])

    def test_untriggered_rule_passes_but_is_named(self):
        rows = [dict(ROWS[2])]
        report = check_implication(rows, RULES)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertTrue(any("never triggered" in note
                            for note in report.notes))
        stats = implication_stats(rows, RULES)
        self.assertTrue(all(entry["triggered"] == 0
                            for entry in stats["rules"]))

    def test_stats_counts_and_fraction(self):
        stats = implication_stats(ROWS, RULES)
        self.assertEqual(stats["rows"], 4)
        by_name = {entry["name"]: entry
                   for entry in stats["rules"]}
        self.assertEqual(
            by_name["delivered-has-times"]["triggered"], 1)
        self.assertEqual(
            by_name["refund-is-a-refund"]["satisfied"], 1)
        self.assertEqual(
            by_name["discount-names-coupon"]
            ["trigger_fraction"], Fraction(1, 4))
        bad = implication_stats(
            changed(0, delivered_at=None), RULES)
        entry = bad["rules"][0]
        self.assertEqual(entry["violations"], 1)
        self.assertEqual(entry["first_violation_row"], 0)

    def test_equals_compares_by_repr(self):
        rule = {"when": {"flag": {"equals": 1}},
                "then": {"note": {"is_null": False}}}
        self.assertTrue(implication_ok(
            [{"flag": True, "note": None}], rule)[0])
        self.assertFalse(implication_ok(
            [{"flag": 1, "note": None}], rule)[0])
        self.assertTrue(implication_ok(
            [{"flag": 1.0, "note": None}], rule)[0])

    def test_bounds_exact_and_exclusive(self):
        rule = {"when": {"pct": {"min": 0, "max": 100,
                                 "max_exclusive": True}},
                "then": {"band": {"equals": "in"}}}
        self.assertTrue(implication_ok(
            [{"pct": 99.5, "band": "in"}], rule)[0])
        # 100 does not trigger, so any band passes.
        self.assertTrue(implication_ok(
            [{"pct": 100, "band": "out"}], rule)[0])
        self.assertFalse(implication_ok(
            [{"pct": 0.1 + 0.2, "band": "out"}],
            {"when": {"pct": {"min": 0.3,
                              "min_exclusive": True}},
             "then": {"band": {"equals": "in"}}})[0])

    def test_non_numbers_do_not_hold_bounds(self):
        rule = {"when": {"amount": {"min": 1}},
                "then": {"status": {"equals": "paid"}}}
        for value in (None, True, "5", math.nan, math.inf):
            self.assertTrue(
                implication_ok(
                    [{"amount": value, "status": "open"}],
                    rule)[0], msg=repr(value))
        then_rule = {"when": {"status": {"equals": "paid"}},
                     "then": {"amount": {"min": 1}}}
        for value in (None, True, "5", math.nan):
            self.assertFalse(
                implication_ok(
                    [{"status": "paid", "amount": value}],
                    then_rule)[0], msg=repr(value))

    def test_pattern_and_not_in(self):
        rule = {"when": {"country": {"not_in": ["US", "CA"]}},
                "then": {"code": {"pattern": r"[A-Z]{2}[0-9]+"}}}
        self.assertTrue(implication_ok(
            [{"country": "DE", "code": "DE42"}], rule)[0])
        self.assertFalse(implication_ok(
            [{"country": "DE", "code": "de42"}], rule)[0])
        self.assertTrue(implication_ok(
            [{"country": "US", "code": "anything"}], rule)[0])

    def test_column_comparisons(self):
        rule = {"when": {"kind": {"equals": "range"}},
                "then": {"low": {"lt_column": "high"},
                         "label": {"not_equals_column": "kind"}}}
        self.assertTrue(implication_ok(
            [{"kind": "range", "low": 1, "high": 2,
              "label": "x"}], rule)[0])
        self.assertFalse(implication_ok(
            [{"kind": "range", "low": 2, "high": 2,
              "label": "x"}], rule)[0])
        self.assertFalse(implication_ok(
            [{"kind": "range", "low": None, "high": 2,
              "label": "x"}], rule)[0])

    def test_missing_column_is_malformed_first(self):
        rows = changed(0, delivered_at=None)
        del rows[3]["coupon_code"]
        ok, bad = implication_ok(rows, RULES)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "missing column")
        self.assertEqual(bad["row"], 3)

    def test_empty_batch_is_no_evidence(self):
        ok, bad = implication_ok([], RULES)
        self.assertFalse(ok)
        self.assertIn("no rows", bad["reason"])
        self.assertTrue(
            implication_ok([], RULES, allow_empty=True)[0])

    def test_whole_batch_violation_count(self):
        rows = changed(0, delivered_at=None, coupon_code=None)
        rows[3]["shipped_at"] = 100
        ok, bad = implication_ok(rows, RULES)
        self.assertFalse(ok)
        self.assertEqual(bad["violations"], 3)
        self.assertEqual(bad["row"], 0)

    def test_bad_rules_raise(self):
        bad_rules = [
            [],
            "nope",
            [42],
            [{"when": {"a": {"equals": 1}}}],
            [{"then": {"b": {"equals": 2}}}],
            [{"when": {}, "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {}}, "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"eq": 1}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"equals": 1}}, "then": {"b": {}},
              "extra": True}],
            [{"name": "", "when": {"a": {"equals": 1}},
              "then": {"b": {"equals": 2}}}],
            [{"name": "x", "when": {"a": {"equals": 1}},
              "then": {"b": {"equals": 2}}},
             {"name": "x", "when": {"a": {"equals": 3}},
              "then": {"b": {"equals": 4}}}],
            [{"when": {"a": {"equals": 1}},
              "then": {"b": {"equals": 2}}}] * 2,
            # Then only restates when: implies nothing.
            [{"when": {"a": {"equals": 1}},
              "then": {"a": {"equals": 1}}}],
            [{"when": {"a": {"min": 10, "max": 5}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"min": 5, "max": 5,
                             "max_exclusive": True}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"equals": 1, "min": 5}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"in": [1, 2], "equals": 3}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"in": []}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"in": "ab"}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"in": [1, 1]}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"in": [1], "not_in": [1]}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"is_null": True, "min": 1}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"is_null": "yes"}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"pattern": "["}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"pattern": "x+", "min": 1}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"min": True}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"min": math.inf}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"min_exclusive": True}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"lte_column": "a"}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"a": {"lte_column": ""}},
              "then": {"b": {"equals": 2}}}],
            [{"when": {"": {"equals": 1}},
              "then": {"b": {"equals": 2}}}],
        ]
        for rules in bad_rules:
            with self.assertRaises(ValueError, msg=repr(rules)):
                implication_ok(ROWS, rules)
        with self.assertRaises(ValueError):
            implication_ok(ROWS, RULES, allow_empty="yes")

    def test_contract_factory(self):
        contract = implication_contract(RULES)

        def publish(rows):
            return [dict(row) for row in rows]

        report = check(publish,
                       [lambda rng: [dict(r) for r in ROWS]],
                       cases=5, seed=1, contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)

        def blank_delivery(rows):
            return [{**row, "delivered_at": None}
                    if row["status"] == "delivered" else row
                    for row in rows]

        report = check(blank_delivery,
                       [lambda rng: [dict(r) for r in ROWS]],
                       cases=5, seed=1, contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_contract_snapshots_rules(self):
        rules = [{"when": {"status": {"equals": "delivered"}},
                  "then": {"delivered_at": {"is_null": False}}}]
        contract = implication_contract(rules)
        rules[0]["then"]["delivered_at"] = {"is_null": True}
        rows = [{"status": "delivered", "delivered_at": 10}]
        self.assertTrue(contract.ensures(rows, rows))
        bad = [{"status": "delivered", "delivered_at": None}]
        self.assertFalse(contract.ensures(rows, bad))

    def test_contract_requires_shape_only(self):
        contract = implication_contract(RULES)
        self.assertTrue(contract.requires(ROWS))
        # A violating row still meets the precondition; the
        # ensures side is what judges it.
        self.assertTrue(
            contract.requires(changed(0, delivered_at=None)))
        self.assertFalse(contract.requires([{"status": "paid"}]))
        self.assertFalse(contract.requires("nope"))

    def test_contract_bad_rule_raises_at_build(self):
        with self.assertRaises(ValueError):
            implication_contract(
                [{"when": {"a": {"equals": 1}},
                  "then": {"a": {"equals": 1}}}])

    def test_check_report_notes(self):
        report = check_implication(
            changed(0, delivered_at=None), RULES)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertTrue(any("converse" in note
                            for note in report.notes))
        self.assertTrue(any("violations=1" in note
                            for note in report.notes))


if __name__ == "__main__":
    unittest.main()
