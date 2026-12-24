import os
import sys
import unittest
from fractions import Fraction

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "examples"))

from holds import (Verdict, check, check_foreign_key,
                   foreign_key_contract, foreign_key_ok,
                   foreign_key_stats)
from dataframe_contracts import CUSTOMERS, ORDERS, publish_orders

PARENT = [{"id": 10}, {"id": 20}, {"id": 30}]
CHILD = [{"customer_id": 10}, {"customer_id": 20},
         {"customer_id": 10}]


def fk(child=CHILD, parent=PARENT, **kwargs):
    kwargs.setdefault("parent_key", "id")
    return foreign_key_ok(child, parent, "customer_id", **kwargs)


class TestForeignKey(unittest.TestCase):
    def test_all_references_resolve(self):
        report = check_foreign_key(CHILD, PARENT, "customer_id",
                                   parent_key="id")
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 6)
        self.assertIn("matched=3", report.notes[-1])
        self.assertIn("orphans=0", report.notes[-1])
        self.assertIn("parent table is complete",
                      report.notes[0])

    def test_orphan_fails_naming_row_and_key(self):
        child = CHILD + [{"customer_id": 99},
                         {"customer_id": 98},
                         {"customer_id": 99}]
        ok, bad = fk(child)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 3)
        self.assertEqual(bad["key"], {"customer_id": "99"})
        self.assertEqual(bad["orphan_rows"], 3)
        self.assertEqual(bad["distinct_orphan_keys"], 2)
        self.assertEqual(bad["matched_rows"], 3)
        self.assertEqual(bad["orphan_fraction"], "0.5")

    def test_same_column_names_by_default(self):
        ok, bad = foreign_key_ok([{"id": 1}, {"id": 2}],
                                 [{"id": 1}, {"id": 2}, {"id": 3}],
                                 "id")
        self.assertTrue(ok, bad)

    def test_string_cast_id_is_an_orphan_not_a_match(self):
        ok, bad = fk([{"customer_id": "10"}])
        self.assertFalse(ok)
        self.assertEqual(bad["key"], {"customer_id": "'10'"})

    def test_one_true_float_and_string_are_distinct_keys(self):
        parent = [{"id": 1}, {"id": True}, {"id": 1.0},
                   {"id": "1"}]
        child = [{"customer_id": value}
                 for value in (1, True, 1.0, "1")]
        ok, bad = fk(child, parent)
        self.assertTrue(ok, bad)
        stats = foreign_key_stats(child, parent, "customer_id",
                                  parent_key="id")
        self.assertEqual(stats["distinct_parent_keys"], 4)
        self.assertEqual(stats["duplicate_parent_keys"], 0)

    def test_null_child_key_allowed_by_default(self):
        child = CHILD + [{"customer_id": None}]
        ok, bad = fk(child)
        self.assertTrue(ok, bad)
        stats = foreign_key_stats(child, PARENT, "customer_id",
                                  parent_key="id")
        self.assertEqual(stats["child_null_key_rows"], 1)
        self.assertEqual(stats["referencing_rows"], 3)
        self.assertEqual(stats["orphan_fraction"], 0.0)

    def test_null_child_key_fails_when_not_allowed(self):
        child = [{"customer_id": 10}, {"customer_id": None},
                 {"customer_id": None}]
        ok, bad = fk(child, allow_null=False)
        self.assertFalse(ok)
        self.assertEqual(bad["row"], 1)
        self.assertEqual(bad["child_null_key_rows"], 2)
        self.assertIn("allow_null is False", bad["reason"])

    def test_null_parent_key_always_fails(self):
        parent = PARENT + [{"id": None}]
        for kwargs in ({}, {"allow_null": False},
                       {"require_parent_unique": False}):
            ok, bad = fk(CHILD, parent, **kwargs)
            self.assertFalse(ok, kwargs)
            self.assertEqual(bad["side"], "parent")
            self.assertEqual(bad["row"], 3)
            self.assertEqual(bad["parent_null_key_rows"], 1)

    def test_duplicate_parent_key_fails_by_default(self):
        parent = [{"id": 10}, {"id": 20}, {"id": 10}]
        ok, bad = fk(CHILD, parent)
        self.assertFalse(ok)
        self.assertEqual(bad["key"], {"id": "10"})
        self.assertEqual(bad["rows"], [0, 2])
        self.assertEqual(bad["duplicate_parent_keys"], 1)

    def test_duplicate_parent_allowed_when_not_required(self):
        parent = [{"id": 10}, {"id": 20}, {"id": 10}]
        ok, bad = fk(CHILD, parent, require_parent_unique=False)
        self.assertTrue(ok, bad)
        stats = foreign_key_stats(CHILD, parent, "customer_id",
                                  parent_key="id")
        self.assertEqual(stats["duplicate_parent_keys"], 1)
        self.assertEqual(stats["distinct_parent_keys"], 2)

    def test_orphan_fraction_bound_boundary_passes(self):
        child = ([{"customer_id": 10}] * 9
                 + [{"customer_id": 99}])
        ok, bad = fk(child, max_orphan_fraction=0.1)
        self.assertTrue(ok, bad)
        ok, bad = fk(child,
                     max_orphan_fraction=Fraction(1, 10))
        self.assertTrue(ok, bad)
        ok, bad = fk(child, max_orphan_fraction=0.09)
        self.assertFalse(ok)
        self.assertEqual(bad["orphan_fraction"], "0.1")
        self.assertEqual(bad["max_orphan_fraction"], "0.09")

    def test_orphan_fraction_excludes_null_child_rows(self):
        # One orphan among two referencing rows is a fraction
        # of one half, however many null rows pad the table.
        child = [{"customer_id": 10}, {"customer_id": 99},
                 {"customer_id": None}] * 4
        ok, bad = fk(child, max_orphan_fraction=0.4)
        self.assertFalse(ok)
        self.assertEqual(bad["orphan_fraction"], "0.5")

    def test_composite_key(self):
        parent = [{"store": "a", "day": 1},
                  {"store": "a", "day": 2},
                  {"store": "b", "day": 1}]
        child = [{"store_id": "a", "day_id": 2},
                 {"store_id": "b", "day_id": 1}]
        ok, bad = foreign_key_ok(
            child, parent, ["store_id", "day_id"],
            parent_key=["store", "day"])
        self.assertTrue(ok, bad)
        # Half a composite key matching is still an orphan.
        ok, bad = foreign_key_ok(
            [{"store_id": "b", "day_id": 2}], parent,
            ["store_id", "day_id"], parent_key=["store", "day"])
        self.assertFalse(ok)
        self.assertEqual(bad["key"], {"store_id": "'b'",
                                      "day_id": "2"})

    def test_composite_partial_null_references_nothing(self):
        parent = [{"store": "a", "day": 1}]
        child = [{"store": "a", "day": None}]
        ok, bad = foreign_key_ok(child, parent, ["store", "day"])
        self.assertTrue(ok, bad)
        ok, bad = foreign_key_ok(child, parent, ["store", "day"],
                                 allow_null=False)
        self.assertFalse(ok)

    def test_nan_key_fails_on_either_side(self):
        ok, bad = fk([{"customer_id": float("nan")}])
        self.assertFalse(ok)
        self.assertIn("NaN in child key", bad["reason"])
        ok, bad = fk(CHILD, [{"id": float("nan")}])
        self.assertFalse(ok)
        self.assertIn("NaN in parent key", bad["reason"])

    def test_missing_key_column_and_non_dict_rows_fail(self):
        ok, bad = fk([{"customer": 10}])
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "customer_id")
        ok, bad = fk(CHILD, [{"customer_id": 10}])
        self.assertFalse(ok)
        self.assertEqual(bad["reason"],
                         "parent row missing key column")
        ok, bad = fk([10])
        self.assertFalse(ok)
        self.assertEqual(bad["reason"], "child row is not a dict")

    def test_empty_tables(self):
        ok, bad = fk([], PARENT)
        self.assertTrue(ok, bad)
        ok, bad = fk([], [])
        self.assertTrue(ok, bad)
        ok, bad = fk(CHILD, [])
        self.assertFalse(ok)
        self.assertEqual(bad["orphan_rows"], 3)
        self.assertEqual(bad["orphan_fraction"], "1.0")

    def test_stats_exact_counts(self):
        child = [{"customer_id": 10}, {"customer_id": 10},
                 {"customer_id": 99}, {"customer_id": None},
                 {"customer_id": 98}, {"customer_id": 99}]
        stats = foreign_key_stats(child, PARENT, "customer_id",
                                  parent_key="id")
        self.assertEqual(stats["child_rows"], 6)
        self.assertEqual(stats["parent_rows"], 3)
        self.assertEqual(stats["distinct_parent_keys"], 3)
        self.assertEqual(stats["referencing_rows"], 5)
        self.assertEqual(stats["matched_rows"], 2)
        self.assertEqual(stats["orphan_rows"], 3)
        self.assertEqual(stats["distinct_orphan_keys"], 2)
        self.assertEqual(stats["orphan_keys"],
                         [{"customer_id": "99"},
                          {"customer_id": "98"}])
        self.assertEqual(stats["orphan_fraction"], 0.6)
        self.assertEqual(stats["unreferenced_parent_keys"], 2)
        self.assertEqual(stats["max_children_per_parent"], 2)

    def test_stats_raises_on_malformed_rows(self):
        with self.assertRaises(ValueError):
            foreign_key_stats([{"customer": 10}], PARENT,
                              "customer_id", parent_key="id")
        with self.assertRaises(ValueError):
            foreign_key_stats(CHILD, [{"x": 1}], "customer_id",
                              parent_key="id")
        with self.assertRaises(ValueError):
            foreign_key_stats([{"customer_id": float("nan")}],
                              PARENT, "customer_id",
                              parent_key="id")

    def test_bad_arguments_raise(self):
        cases = [
            ({"child_key": []}, {}),
            ({"child_key": ["a", "a"]}, {}),
            ({"child_key": "customer_id"},
             {"parent_key": ["id", "day"]}),
            ({"child_key": "customer_id"},
             {"allow_null": "yes"}),
            ({"child_key": "customer_id"},
             {"require_parent_unique": 1}),
            ({"child_key": "customer_id"},
             {"max_orphan_fraction": -0.1}),
            ({"child_key": "customer_id"},
             {"max_orphan_fraction": 1.5}),
            ({"child_key": "customer_id"},
             {"max_orphan_fraction": True}),
            ({"child_key": "customer_id"},
             {"max_orphan_fraction": float("nan")}),
            ({"child_key": "customer_id"},
             {"max_orphan_fraction": "0.1"}),
        ]
        for keys, kwargs in cases:
            kwargs.setdefault("parent_key", "id")
            with self.assertRaises(ValueError,
                                   msg=str((keys, kwargs))):
                foreign_key_ok(CHILD, PARENT,
                               keys["child_key"], **kwargs)

    def test_contract_example_passes_and_orphan_fails(self):
        self.assertEqual(publish_orders(ORDERS), ORDERS)
        orphan = ORDERS + [{"order_id": 5, "customer_id": 99}]
        with self.assertRaises(Exception):
            publish_orders(orphan)
        blank = [dict(row) for row in ORDERS]
        blank[0]["customer_id"] = None
        with self.assertRaises(Exception):
            publish_orders(blank)

    def test_contract_check_search(self):
        def batch(rng):
            return [dict(row) for row in ORDERS]

        report = check(publish_orders, [batch], cases=5, seed=1)
        self.assertEqual(report.verdict, Verdict.TESTED)

        def shift_ids(rows):
            return [{**row,
                     "customer_id": row["customer_id"] + 1000}
                    for row in rows]

        report = check(shift_ids, [batch], cases=5, seed=1,
                       contract=publish_orders.__contract__)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_contract_snapshots_parent(self):
        parent = [dict(row) for row in CUSTOMERS]
        contract = foreign_key_contract(
            parent, "customer_id", parent_key="id",
            allow_null=False)
        for row in parent:
            row["id"] += 1000
        self.assertTrue(contract.ensures(ORDERS, list(ORDERS)))

    def test_contract_factory_rejects_bad_parent(self):
        with self.assertRaises(ValueError):
            foreign_key_contract([{"id": 10}, {"id": 10}],
                                 "customer_id", parent_key="id")
        with self.assertRaises(ValueError):
            foreign_key_contract([{"id": None}], "customer_id",
                                 parent_key="id")
        with self.assertRaises(ValueError):
            foreign_key_contract([{"x": 1}], "customer_id",
                                 parent_key="id")
        # The same duplicated parent is fine when uniqueness is
        # explicitly not required.
        contract = foreign_key_contract(
            [{"id": 10}, {"id": 10}], "customer_id",
            parent_key="id", require_parent_unique=False)
        self.assertTrue(contract.ensures(
            [], [{"customer_id": 10}]))

    def test_unhashable_key_values_work_by_repr(self):
        parent = [{"id": [1, 2]}]
        ok, bad = fk([{"customer_id": [1, 2]}], parent)
        self.assertTrue(ok, bad)
        ok, bad = fk([{"customer_id": [2, 1]}], parent)
        self.assertFalse(ok)


if __name__ == "__main__":
    unittest.main()
