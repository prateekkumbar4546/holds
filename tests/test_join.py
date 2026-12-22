import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from holds import (Verdict, check, check_join, join_cardinality,
                   join_contract, join_stats)


def orders():
    return [{"order_id": 1, "customer_id": 10, "cents": 500},
            {"order_id": 2, "customer_id": 10, "cents": 700},
            {"order_id": 3, "customer_id": 20, "cents": 900},
            {"order_id": 4, "customer_id": 99, "cents": 100}]


def customers():
    return [{"customer_id": 10, "tier": "gold"},
            {"customer_id": 20, "tier": "silver"},
            {"customer_id": 30, "tier": "bronze"}]


def left_join(left, right):
    """A correct left join on customer_id, written plainly."""
    out = []
    for row in left:
        partners = [r for r in right
                    if r["customer_id"] == row["customer_id"]
                    and row["customer_id"] is not None]
        if partners:
            for partner in partners:
                out.append({**row, "tier": partner["tier"]})
        else:
            out.append({**row, "tier": None})
    return out


class TestJoinStats(unittest.TestCase):
    def test_predicted_rows_per_how(self):
        # 3 matched pairs, 1 unmatched left (99), 1 unmatched
        # right (30).
        expected = {"inner": 3, "left": 4, "right": 4, "full": 5}
        for how, rows in expected.items():
            stats = join_stats(orders(), customers(), "customer_id",
                               how=how)
            self.assertEqual(stats["predicted_output_rows"], rows,
                             how)
            self.assertEqual(stats["relationship"], "many_to_one")

    def test_fanout_is_multiplicative_and_named(self):
        left = [{"k": 1}, {"k": 1}]
        right = [{"k": 1}, {"k": 1}, {"k": 1}]
        stats = join_stats(left, right, "k")
        self.assertEqual(stats["predicted_output_rows"], 6)
        self.assertEqual(stats["max_fanout_left"], 3)
        self.assertEqual(stats["max_fanout_right"], 2)
        self.assertEqual(stats["relationship"], "many_to_many")
        self.assertEqual(stats["duplicate_left_keys"], 1)
        self.assertEqual(stats["duplicate_right_keys"], 1)

    def test_outer_join_fanout_counts_preserved_rows(self):
        # Fanout is output rows per input row. An unmatched row
        # preserved by an outer join produces exactly one output
        # row, so the worst fanout on that side is at least 1,
        # never 0. The dropped side of an outer join, and both
        # sides of an inner join with no matches, produce 0.
        left = [{"k": 1}, {"k": 2}]
        right = [{"k": 9}]
        stats = join_stats(left, right, "k", how="left")
        self.assertEqual(stats["max_fanout_left"], 1)
        self.assertEqual(stats["max_fanout_right"], 0)
        stats = join_stats(left, right, "k", how="right")
        self.assertEqual(stats["max_fanout_left"], 0)
        self.assertEqual(stats["max_fanout_right"], 1)
        stats = join_stats(left, right, "k", how="full")
        self.assertEqual(stats["max_fanout_left"], 1)
        self.assertEqual(stats["max_fanout_right"], 1)
        stats = join_stats(left, right, "k", how="inner")
        self.assertEqual(stats["max_fanout_left"], 0)
        self.assertEqual(stats["max_fanout_right"], 0)
        # A preserved unmatched row does not lower a real fanout.
        stats = join_stats([{"k": 1}, {"k": 2}],
                           [{"k": 1}, {"k": 1}, {"k": 1}], "k",
                           how="left")
        self.assertEqual(stats["max_fanout_left"], 3)
        # An empty preserved side has no rows, so fanout stays 0.
        stats = join_stats([], right, "k", how="left")
        self.assertEqual(stats["max_fanout_left"], 0)
        self.assertEqual(stats["max_fanout_right"], 0)

    def test_null_keys_never_match(self):
        left = [{"k": None}, {"k": 1}]
        right = [{"k": None}, {"k": 1}]
        stats = join_stats(left, right, "k", how="full")
        self.assertEqual(stats["matched_pairs"], 1)
        self.assertEqual(stats["predicted_output_rows"], 3)
        self.assertEqual(stats["null_key_left_rows"], 1)
        self.assertEqual(stats["null_key_right_rows"], 1)
        # Duplicated nulls are not a cardinality violation: they
        # match nothing, so they cannot fan out.
        ok, _ = join_cardinality([{"k": None}, {"k": None}],
                                 [{"k": 1}], "k",
                                 expect="one_to_one")
        self.assertTrue(ok)

    def test_composite_keys_and_type_strictness(self):
        left = [{"a": 1, "b": "x"}, {"a": 1, "b": "y"},
                {"a": True, "b": "x"}]
        right = [{"a": 1, "b": "x"}, {"a": 1.0, "b": "x"}]
        stats = join_stats(left, right, ["a", "b"])
        # Only (1, "x") matches: True and 1.0 are different keys.
        self.assertEqual(stats["matched_pairs"], 1)
        self.assertEqual(stats["unmatched_left_rows"], 2)

    def test_empty_sides(self):
        self.assertEqual(
            join_stats([], customers(), "customer_id",
                       how="right")["predicted_output_rows"], 3)
        self.assertEqual(
            join_stats(orders(), [], "customer_id",
                       how="left")["predicted_output_rows"], 4)
        self.assertEqual(
            join_stats([], [], "customer_id")["relationship"],
            "one_to_one")

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            join_stats(orders(), customers(), "customer_id",
                       how="cross")
        with self.assertRaises(ValueError):
            join_cardinality(orders(), customers(), "customer_id",
                             expect="few_to_one")
        with self.assertRaises(ValueError):
            join_stats([{"nope": 1}], customers(), "customer_id")
        with self.assertRaises(ValueError):
            join_stats(orders(), customers(), [])


class TestJoinCardinality(unittest.TestCase):
    def test_many_to_one_holds(self):
        report = check_join(orders(), customers(), "customer_id",
                            how="left", expect="many_to_one")
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertIn("predicted_output_rows=4", report.notes[1])

    def test_duplicated_dimension_key_named(self):
        dup = customers() + [{"customer_id": 10, "tier": "gold-2"}]
        report = check_join(orders(), dup, "customer_id", how="left",
                            expect="many_to_one")
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["side"], "right")
        self.assertEqual(report.counterexample["key"],
                         {"customer_id": "10"})
        self.assertEqual(report.counterexample["rows"], [0, 3])
        # The fanout the duplicate would cause is in the report:
        # two orders for customer 10 now match twice each.
        self.assertEqual(
            report.counterexample["predicted_output_rows"], 6)

    def test_each_expectation_constrains_the_right_side(self):
        dup_left = [{"k": 1}, {"k": 1}]
        dup_right = [{"k": 1}, {"k": 1}]
        unique = [{"k": 1}, {"k": 2}]
        cases = [
            (dup_left, unique, "one_to_many", False),
            (dup_left, unique, "many_to_one", True),
            (unique, dup_right, "many_to_one", False),
            (unique, dup_right, "one_to_many", True),
            (dup_left, dup_right, "one_to_one", False),
            (dup_left, dup_right, "many_to_many", True),
            (unique, unique, "one_to_one", True),
        ]
        for left, right, expect, want in cases:
            ok, _ = join_cardinality(left, right, "k", expect=expect)
            self.assertEqual(ok, want, expect)

    def test_malformed_rows_are_failed_not_raised(self):
        report = check_join([{"customer_id": 1}, {"other": 2}],
                            customers(), "customer_id")
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["row"], 1)


class TestJoinedResult(unittest.TestCase):
    def test_correct_joined_result_passes(self):
        joined = left_join(orders(), customers())
        report = check_join(orders(), customers(), "customer_id",
                            how="left", expect="many_to_one",
                            joined=joined)
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_dropped_unmatched_row_caught(self):
        # An inner join wearing a left join's clothes.
        joined = [r for r in left_join(orders(), customers())
                  if r["tier"] is not None]
        report = check_join(orders(), customers(), "customer_id",
                            how="left", joined=joined)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(
            report.counterexample["expected_output_rows"], 4)
        self.assertEqual(
            report.counterexample["actual_output_rows"], 3)
        self.assertEqual(
            report.counterexample["key"], {"customer_id": "99"})

    def test_same_count_wrong_keys_caught(self):
        joined = left_join(orders(), customers())
        joined[-1] = {**joined[-1], "customer_id": 10}
        report = check_join(orders(), customers(), "customer_id",
                            how="left", joined=joined)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(
            report.counterexample["expected_output_rows"],
            report.counterexample["actual_output_rows"])

    def test_invented_key_caught(self):
        joined = left_join(orders(), customers())
        joined.append({"order_id": 5, "customer_id": 12345,
                       "cents": 1, "tier": "gold"})
        report = check_join(orders(), customers(), "customer_id",
                            how="left", joined=joined)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(
            report.counterexample["expected_rows_for_key"], 0)


class TestJoinContract(unittest.TestCase):
    def _generators(self):
        def left(rng):
            return [{"customer_id": rng.choice([10, 20, 30, None]),
                     "cents": rng.randint(0, 1000)}
                    for _ in range(rng.randint(0, 8))]

        def right(rng):
            # Unique keys, so many_to_one can hold.
            return [{"customer_id": k, "tier": "t"}
                    for k in rng.sample([10, 20, 30],
                                        rng.randint(0, 3))]
        return [left, right]

    def test_correct_join_holds_under_search(self):
        report = check(left_join, self._generators(), cases=300,
                       seed=5,
                       contract=join_contract(
                           "customer_id", how="left",
                           expect="many_to_one", name="left_join"))
        self.assertEqual(report.verdict, Verdict.TESTED)

    def test_deduping_join_caught(self):
        # Keeps one row per customer: silently drops orders.
        def dedupe_join(left, right):
            seen, out = set(), []
            for row in left_join(left, right):
                if row["customer_id"] not in seen:
                    seen.add(row["customer_id"])
                    out.append(row)
            return out

        report = check(dedupe_join, self._generators(), cases=300,
                       seed=5,
                       contract=join_contract(
                           "customer_id", how="left",
                           expect="many_to_one", name="dedupe_join"))
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_contract_rejects_duplicated_dimension(self):
        def right_with_dupes(rng):
            return [{"customer_id": rng.choice([10, 20]),
                     "tier": "t"}
                    for _ in range(rng.randint(0, 5))]

        left_gen, _ = self._generators()
        report = check(left_join, [left_gen, right_with_dupes],
                       cases=300, seed=5,
                       contract=join_contract(
                           "customer_id", how="left",
                           expect="many_to_one", name="left_join"))
        self.assertEqual(report.verdict, Verdict.FAILED)


if __name__ == "__main__":
    unittest.main()
