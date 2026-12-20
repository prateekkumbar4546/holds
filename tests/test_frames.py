import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "examples"))

from holds import (Verdict, check, check_leakage, check_schema,
                   check_separation, ints, leakage_contract,
                   schema_contract, separation_contract)
from dataframe_contracts import (select_features, split_by_group,
                                 split_by_time)


def make_rows(n=30):
    return [{"id": i, "group": i % 5, "time": i, "target": i % 2,
             "feature": i * 3} for i in range(n)]


class TestSeparation(unittest.TestCase):
    def test_group_leakage_caught(self):
        train = [{"id": 1, "group": "a"}, {"id": 2, "group": "b"}]
        test = [{"id": 3, "group": "a"}]
        report = check_separation(train, test, group_col="group")
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertIn("group", report.counterexample["reason"])

    def test_shared_id_caught(self):
        report = check_separation([{"id": 1}], [{"id": 1}])
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_time_overlap_caught(self):
        train = [{"id": 1, "time": 10}]
        test = [{"id": 2, "time": 10}]
        report = check_separation(train, test, time_col="time")
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_clean_split_passes(self):
        train, test = split_by_group.__wrapped__(make_rows(), 3_000)
        report = check_separation(train, test, group_col="group")
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 30)

    def test_group_split_contract_holds_under_search(self):
        def rows(rng):
            return [{"id": i, "group": rng.randint(0, 4),
                     "time": rng.randint(0, 99)}
                    for i in range(rng.randint(0, 14))]
        report = check(split_by_group, [rows, ints(0, 10_000)],
                       cases=300, seed=4)
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_rowwise_split_caught_by_contract(self):
        def rowwise(rows, test_bps):
            return rows[::2], rows[1::2]

        def rows(rng):
            return [{"id": i, "group": rng.randint(0, 2)}
                    for i in range(rng.randint(0, 12))]
        report = check(rowwise, [rows, ints(0, 10_000)], cases=300,
                       seed=4,
                       contract=separation_contract(group_col="group",
                                                    name="rowwise"))
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_time_split_boundary(self):
        rows = make_rows(10)
        train, test = split_by_time.__wrapped__(rows, 5)
        self.assertEqual([r["time"] for r in train], [0, 1, 2, 3, 4])
        self.assertEqual(test[0]["time"], 5)


class TestSchema(unittest.TestCase):
    spec = {"id": int, "score": (float, type(None))}

    def test_good_rows_pass(self):
        rows = [{"id": 1, "score": 0.5}, {"id": 2, "score": None}]
        self.assertEqual(check_schema(rows, self.spec).verdict,
                         Verdict.TESTED)

    def test_bool_is_not_an_int(self):
        rows = [{"id": True, "score": 0.5}]
        report = check_schema(rows, self.spec)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["column"], "id")

    def test_missing_and_extra_columns(self):
        self.assertEqual(
            check_schema([{"id": 1}], self.spec).verdict,
            Verdict.FAILED)
        rows = [{"id": 1, "score": 0.5, "surprise": 1}]
        self.assertEqual(check_schema(rows, self.spec).verdict,
                         Verdict.FAILED)
        self.assertEqual(
            check_schema(rows, self.spec, allow_extra=True).verdict,
            Verdict.TESTED)

    def test_schema_contract_on_function(self):
        def clean(n):
            return [{"id": i, "score": None} for i in range(n)]

        def dirty(n):
            return [{"id": str(i), "score": None} for i in range(n)]

        contract = schema_contract(self.spec, name="clean")
        self.assertEqual(
            check(clean, [ints(0, 5)], cases=50, seed=1,
                  contract=contract).verdict, Verdict.TESTED)
        self.assertEqual(
            check(dirty, [ints(0, 5)], cases=50, seed=1,
                  contract=contract).verdict, Verdict.FAILED)


class TestLeakage(unittest.TestCase):
    def test_target_as_feature_caught(self):
        report = check_leakage(make_rows(), ["feature", "target"],
                               "target")
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_forbidden_column_caught(self):
        report = check_leakage(make_rows(), ["feature", "id"],
                               "target", forbidden=("id",))
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_copied_target_caught_with_enough_rows(self):
        rows = make_rows(30)
        for row in rows:
            row["target_copy"] = row["target"]
        report = check_leakage(rows, ["feature", "target_copy"],
                               "target")
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["column"],
                         "target_copy")

    def test_copy_not_flagged_on_few_rows(self):
        rows = [{"target": 0, "feature": 0},
                {"target": 1, "feature": 1}]
        report = check_leakage(rows, ["feature"], "target")
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_select_features_contract(self):
        rows = make_rows(5)
        self.assertEqual(
            select_features.__wrapped__(rows, "target", ("id",)),
            ["group", "time", "feature"])

    def test_leakage_contract_on_function(self):
        def pick(rows):
            return ["feature", "target"]

        def rows(rng):
            return make_rows(rng.randint(1, 5))

        report = check(pick, [rows], cases=20, seed=1,
                       contract=leakage_contract("target",
                                                 name="pick"))
        self.assertEqual(report.verdict, Verdict.FAILED)


if __name__ == "__main__":
    unittest.main()
