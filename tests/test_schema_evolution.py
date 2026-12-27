"""Schema evolution contracts: a new schema version checked
against the old for backward compatibility (new readers read
old data), forward compatibility (old readers read new data),
or both, with every breaking change named by field."""
import unittest
from datetime import date, datetime
from decimal import Decimal

from holds import (Verdict, check, check_schema_evolution,
                   schema_evolution_contract,
                   schema_evolution_ok,
                   schema_evolution_stats)
from dataframe_contracts import (ORDER_SCHEMA_V1,
                                 ORDER_SCHEMA_V2,
                                 publish_order_schema)

OLD = {
    "order_id": int,
    "amount_cents": int,
    "status": str,
    "discount_pct": {"type": float, "required": False,
                     "nullable": True},
    "legacy_note": {"type": str, "required": False,
                    "nullable": True},
}


def changed(**overrides):
    schema = dict(OLD)
    for field, spec in overrides.items():
        if spec is None:
            schema.pop(field, None)
        else:
            schema[field] = spec
    return schema


def breaking(old, new, **kwargs):
    ok, bad = schema_evolution_ok(old, new, **kwargs)
    assert not ok, "expected a breaking change"
    return bad


class TestSchemaEvolution(unittest.TestCase):
    def test_identical_schemas_pass_and_report(self):
        report = check_schema_evolution(OLD, dict(OLD))
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 5)
        self.assertTrue(any("changes=0" in note
                            and "backward_breaking=0" in note
                            for note in report.notes))
        ok, bad = schema_evolution_ok(OLD, dict(OLD))
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_added_optional_field_is_compatible(self):
        new = changed(coupon_code={"type": str,
                                   "required": False,
                                   "nullable": True})
        self.assertTrue(schema_evolution_ok(OLD, new)[0])
        stats = schema_evolution_stats(OLD, new)
        self.assertEqual(stats["added"], 1)
        self.assertEqual(stats["changes"][0]["kind"],
                         "field_added")
        self.assertFalse(
            stats["changes"][0]["breaks_backward"])
        self.assertFalse(
            stats["changes"][0]["breaks_forward"])

    def test_added_required_field_breaks_backward_only(self):
        new = changed(currency=str)
        bad = breaking(OLD, new)
        self.assertEqual(bad["field"], "currency")
        self.assertEqual(len(bad["breaking_changes"]), 1)
        change = bad["breaking_changes"][0]
        self.assertEqual(change["kind"], "field_added")
        self.assertTrue(change["breaks_backward"])
        self.assertFalse(change["breaks_forward"])
        self.assertFalse(bad["backward_compatible"])
        self.assertTrue(bad["forward_compatible"])
        # The direction is part of the statement: the same
        # pair passes forward and fails backward.
        self.assertTrue(schema_evolution_ok(
            OLD, new, compatibility="forward")[0])
        self.assertFalse(schema_evolution_ok(
            OLD, new, compatibility="backward")[0])

    def test_added_required_with_default_is_compatible(self):
        new = changed(currency={"type": str,
                                "default": "USD"})
        self.assertTrue(schema_evolution_ok(OLD, new)[0])
        stats = schema_evolution_stats(OLD, new)
        self.assertTrue(
            stats["changes"][0]["new"]["has_default"])

    def test_removed_required_field_breaks_forward_only(self):
        bad = breaking(OLD, changed(status=None))
        change = bad["breaking_changes"][0]
        self.assertEqual(change["field"], "status")
        self.assertEqual(change["kind"], "field_removed")
        self.assertFalse(change["breaks_backward"])
        self.assertTrue(change["breaks_forward"])
        self.assertTrue(schema_evolution_ok(
            OLD, changed(status=None),
            compatibility="backward")[0])

    def test_removed_optional_field_is_compatible(self):
        self.assertTrue(schema_evolution_ok(
            OLD, changed(legacy_note=None))[0])

    def test_removed_required_with_old_default_passes(self):
        old = changed(currency={"type": str,
                                "default": "USD"})
        self.assertTrue(
            schema_evolution_ok(old, OLD)[0])

    def test_rename_is_removal_plus_addition_no_alias(self):
        new = changed(status=None, order_status=str)
        bad = breaking(OLD, new)
        named = [(c["field"], c["kind"])
                 for c in bad["breaking_changes"]]
        self.assertEqual(
            named, [("status", "field_removed"),
                    ("order_status", "field_added")])
        self.assertFalse(bad["backward_compatible"])
        self.assertFalse(bad["forward_compatible"])
        self.assertTrue(all(
            "no alias is guessed" in c["reason"]
            for c in bad["breaking_changes"]))

    def test_rename_of_optional_field_is_named_not_silent(self):
        # Values under the old name are no longer read, but no
        # reader breaks, so the change list names the removal
        # and the addition while the verdict passes.
        new = changed(legacy_note=None,
                      note={"type": str, "required": False,
                            "nullable": True})
        self.assertTrue(schema_evolution_ok(OLD, new)[0])
        stats = schema_evolution_stats(OLD, new)
        self.assertEqual(
            [(c["field"], c["kind"])
             for c in stats["changes"]],
            [("legacy_note", "field_removed"),
             ("note", "field_added")])

    def test_presence_tightening_and_loosening(self):
        tightened = changed(discount_pct={
            "type": float, "nullable": True})
        bad = breaking(OLD, tightened)
        change = bad["breaking_changes"][0]
        self.assertEqual(change["kind"], "presence_tightened")
        self.assertTrue(change["breaks_backward"])
        self.assertFalse(change["breaks_forward"])
        loosened = changed(status={"type": str,
                                   "required": False})
        bad = breaking(OLD, loosened)
        change = bad["breaking_changes"][0]
        self.assertEqual(change["kind"], "presence_loosened")
        self.assertFalse(change["breaks_backward"])
        self.assertTrue(change["breaks_forward"])

    def test_presence_changes_rescued_by_defaults(self):
        tightened = changed(discount_pct={
            "type": float, "nullable": True, "default": 0.0})
        self.assertTrue(
            schema_evolution_ok(OLD, tightened)[0])
        old = changed(status={"type": str,
                              "default": "created"})
        loosened = changed(status={"type": str,
                                   "required": False})
        self.assertTrue(
            schema_evolution_ok(old, loosened)[0])

    def test_nullable_tightening_breaks_backward(self):
        new = changed(discount_pct={"type": float,
                                    "required": False})
        bad = breaking(OLD, new)
        change = bad["breaking_changes"][0]
        self.assertEqual(change["kind"], "nullable_tightened")
        self.assertTrue(change["breaks_backward"])
        self.assertFalse(change["breaks_forward"])

    def test_nullable_loosening_breaks_forward(self):
        new = changed(status={"type": str, "nullable": True})
        bad = breaking(OLD, new)
        change = bad["breaking_changes"][0]
        self.assertEqual(change["kind"], "nullable_loosened")
        self.assertFalse(change["breaks_backward"])
        self.assertTrue(change["breaks_forward"])

    def test_optional_and_nullable_are_different_statements(self):
        # Absent is not null: making a required nullable field
        # optional and non-nullable breaks both directions,
        # one change each.
        old = {"note": {"type": str, "nullable": True}}
        new = {"note": {"type": str, "required": False}}
        bad = breaking(old, new)
        self.assertEqual(
            [c["kind"] for c in bad["breaking_changes"]],
            ["presence_loosened", "nullable_tightened"])

    def test_type_widening_breaks_forward_only(self):
        for old_type, new_type in ((int, float),
                                   (int, Decimal),
                                   (int, (int, str)),
                                   (str, object)):
            with self.subTest(old=old_type, new=new_type):
                bad = breaking({"v": old_type},
                               {"v": new_type})
                change = bad["breaking_changes"][0]
                self.assertEqual(change["kind"],
                                 "type_widened")
                self.assertFalse(change["breaks_backward"])
                self.assertTrue(change["breaks_forward"])
                self.assertTrue(schema_evolution_ok(
                    {"v": old_type}, {"v": new_type},
                    compatibility="backward")[0])

    def test_type_narrowing_breaks_backward_only(self):
        for old_type, new_type in ((float, int),
                                   (Decimal, int),
                                   ((int, str), int),
                                   (object, str)):
            with self.subTest(old=old_type, new=new_type):
                bad = breaking({"v": old_type},
                               {"v": new_type})
                change = bad["breaking_changes"][0]
                self.assertEqual(change["kind"],
                                 "type_narrowed")
                self.assertTrue(change["breaks_backward"])
                self.assertFalse(change["breaks_forward"])
                self.assertTrue(schema_evolution_ok(
                    {"v": old_type}, {"v": new_type},
                    compatibility="forward")[0])

    def test_incomparable_types_break_both_directions(self):
        # The lattice is closed: a bool is not an int, float
        # and decimal accept neither values of the other, a
        # date is not a datetime, str is not bytes.
        for old_type, new_type in ((int, str), (bool, int),
                                   (int, bool),
                                   (float, Decimal),
                                   (Decimal, float),
                                   (date, datetime),
                                   (datetime, date),
                                   (str, bytes)):
            with self.subTest(old=old_type, new=new_type):
                bad = breaking({"v": old_type},
                               {"v": new_type})
                change = bad["breaking_changes"][0]
                self.assertEqual(change["kind"],
                                 "type_changed")
                self.assertEqual(change["relation"],
                                 "incomparable")
                self.assertTrue(change["breaks_backward"])
                self.assertTrue(change["breaks_forward"])

    def test_equivalent_type_change_breaks_neither(self):
        # A union of int and float accepts the same values as
        # float under the stated rules, since int widens to
        # float.
        old, new = {"v": (int, float)}, {"v": float}
        self.assertTrue(schema_evolution_ok(old, new)[0])
        stats = schema_evolution_stats(old, new)
        self.assertEqual(stats["changes"][0]["relation"],
                         "equivalent")

    def test_null_type_shorthand_states_nullable(self):
        old = {"v": (int, type(None))}
        self.assertTrue(schema_evolution_ok(
            old, {"v": {"type": int, "nullable": True}})[0])
        bad = breaking(old, {"v": int})
        self.assertEqual(bad["breaking_changes"][0]["kind"],
                         "nullable_tightened")
        # A null-only field widening to a nullable int breaks
        # forward: new data may carry an int old readers
        # reject.
        bad = breaking({"v": type(None)},
                       {"v": {"type": int, "nullable": True}})
        kinds = [c["kind"] for c in bad["breaking_changes"]]
        self.assertEqual(kinds, ["type_widened"])

    def test_type_names_match_type_objects(self):
        old = {"a": "int", "b": ["str", "null"]}
        new = {"a": int,
               "b": {"type": str, "nullable": True}}
        self.assertTrue(schema_evolution_ok(old, new)[0])
        stats = schema_evolution_stats(old, new)
        self.assertEqual(stats["change_count"], 0)

    def test_default_change_is_named_not_silent(self):
        old = {"currency": {"type": str, "default": "USD"}}
        new = {"currency": {"type": str, "default": "EUR"}}
        self.assertTrue(schema_evolution_ok(old, new)[0])
        stats = schema_evolution_stats(old, new)
        self.assertEqual(stats["changes"][0]["kind"],
                         "default_changed")
        self.assertFalse(
            stats["changes"][0]["breaks_backward"])
        self.assertFalse(
            stats["changes"][0]["breaks_forward"])
        # 1 and True are different defaults, by repr.
        stats = schema_evolution_stats(
            {"v": {"type": "any", "default": 1}},
            {"v": {"type": "any", "default": True}})
        self.assertEqual(stats["change_count"], 1)

    def test_unknown_fields_reject_breaks_both_ways(self):
        added = changed(coupon_code={"type": str,
                                     "required": False})
        bad = breaking(OLD, added, unknown_fields="reject")
        change = bad["breaking_changes"][0]
        self.assertEqual(change["field"], "coupon_code")
        self.assertFalse(change["breaks_backward"])
        self.assertTrue(change["breaks_forward"])
        removed = changed(legacy_note=None)
        bad = breaking(OLD, removed, unknown_fields="reject")
        change = bad["breaking_changes"][0]
        self.assertEqual(change["field"], "legacy_note")
        self.assertTrue(change["breaks_backward"])
        self.assertFalse(change["breaks_forward"])

    def test_every_breaking_change_is_named(self):
        new = changed(status=None, currency=str,
                      amount_cents=str)
        bad = breaking(OLD, new)
        self.assertEqual(
            [(c["field"], c["kind"])
             for c in bad["breaking_changes"]],
            [("amount_cents", "type_changed"),
             ("status", "field_removed"),
             ("currency", "field_added")])
        self.assertIn("3 change(s)", bad["reason"])
        for field in ("amount_cents", "status", "currency"):
            self.assertIn(field, bad["reason"])
        stats = schema_evolution_stats(OLD, new)
        self.assertEqual(stats["backward_breaking"], 2)
        self.assertEqual(stats["forward_breaking"], 2)
        self.assertEqual(stats["changed_fields"], 3)

    def test_stated_direction_does_not_hide_the_other(self):
        new = changed(amount_cents=float)
        self.assertTrue(schema_evolution_ok(
            OLD, new, compatibility="backward")[0])
        stats = schema_evolution_stats(
            OLD, new, compatibility="backward")
        self.assertTrue(stats["compatible"])
        self.assertTrue(stats["backward_compatible"])
        self.assertFalse(stats["forward_compatible"])
        self.assertEqual(stats["forward_breaking"], 1)

    def test_stats_counts_without_a_verdict(self):
        stats = schema_evolution_stats(OLD, ORDER_SCHEMA_V2)
        self.assertEqual(stats["fields_old"], 5)
        self.assertEqual(stats["fields_new"], 6)
        self.assertEqual(stats["fields_compared"], 7)
        self.assertEqual(stats["added"], 2)
        self.assertEqual(stats["removed"], 1)
        self.assertEqual(stats["change_count"], 3)
        self.assertTrue(stats["compatible"])

    def test_bad_statements_raise(self):
        for call in (
                lambda: schema_evolution_ok(
                    OLD, OLD, compatibility="both"),
                lambda: schema_evolution_ok(
                    OLD, OLD, unknown_fields="shrug"),
                lambda: schema_evolution_ok([], OLD),
                lambda: schema_evolution_ok(OLD, "schema"),
                lambda: schema_evolution_ok({"": int}, OLD),
                lambda: schema_evolution_ok({1: int}, OLD),
                lambda: schema_evolution_ok(
                    {"v": {"type": int, "requried": True}},
                    OLD),
                lambda: schema_evolution_ok(
                    {"v": {"required": True}}, OLD),
                lambda: schema_evolution_ok(
                    {"v": "integer"}, OLD),
                lambda: schema_evolution_ok(
                    {"v": list}, OLD),
                lambda: schema_evolution_ok({"v": ()}, OLD),
                lambda: schema_evolution_ok(
                    {"v": {"type": int, "required": "yes"}},
                    OLD),
                lambda: schema_evolution_ok(
                    {"v": {"type": int, "nullable": 1}}, OLD),
                lambda: schema_evolution_ok(
                    {"v": {"type": (int, type(None)),
                           "nullable": False}}, OLD),
                lambda: schema_evolution_ok(
                    {"v": {"type": int, "default": "0"}}, OLD),
                lambda: schema_evolution_ok(
                    {"v": {"type": int, "default": True}},
                    OLD),
                lambda: schema_evolution_ok(
                    {"v": {"type": int, "default": None}},
                    OLD),
                lambda: schema_evolution_ok(
                    {"v": {"type": float,
                           "default": float("nan")}}, OLD),
        ):
            with self.assertRaises(ValueError):
                call()

    def test_defaults_that_fill_are_accepted(self):
        # An int default fills a float field; a None default
        # fills a nullable field; a date does not fill a
        # datetime field.
        new = changed(
            discount_pct={"type": float, "required": False,
                          "nullable": True, "default": 0},
            coupon_code={"type": str, "required": False,
                         "nullable": True, "default": None})
        self.assertTrue(schema_evolution_ok(OLD, new)[0])
        with self.assertRaises(ValueError):
            schema_evolution_ok(
                {"v": {"type": datetime,
                       "default": date(2026, 12, 26)}}, OLD)

    def test_empty_schemas_carry_no_evidence(self):
        report = check_schema_evolution({}, {})
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 0)
        self.assertTrue(any("no evidence" in note
                            for note in report.notes))
        bad = breaking({}, {"currency": str})
        self.assertEqual(bad["field"], "currency")

    def test_contract_factory_and_snapshot(self):
        old = dict(OLD)
        contract = schema_evolution_contract(
            old, name="publish_order_schema")
        old["currency"] = str
        self.assertTrue(contract.requires(OLD))
        self.assertFalse(contract.requires("schema"))
        self.assertTrue(contract.ensures(OLD, ORDER_SCHEMA_V2))
        self.assertFalse(contract.ensures(
            OLD, changed(currency=str)))
        self.assertFalse(contract.ensures(OLD, "schema"))
        self.assertFalse(contract.ensures(
            OLD, {"v": {"type": "integer"}}))

        report = check(
            publish_order_schema,
            [lambda rng: dict(ORDER_SCHEMA_V1)],
            cases=20, seed=3,
            contract=publish_order_schema.__contract__)
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_example_migration_is_fully_compatible(self):
        published = publish_order_schema(ORDER_SCHEMA_V1)
        self.assertEqual(published, ORDER_SCHEMA_V2)
        report = check_schema_evolution(
            ORDER_SCHEMA_V1, published)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 7)

    def test_report_note_states_the_limit(self):
        report = check_schema_evolution(OLD, dict(OLD))
        self.assertTrue(any(
            "compatible is not thereby correct" in note
            for note in report.notes))


if __name__ == "__main__":
    unittest.main()
