import copy
import os
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))

from holds import (Verdict, check, check_dedupe, check_idempotent,
                   dedupe_contract, dedupe_ok, dedupe_stats,
                   idempotency_contract, idempotent_ok)

ROWS = [
    {"event_id": 1, "amount": 10},
    {"event_id": 2, "amount": 20},
    {"event_id": 1, "amount": 10},   # retry of the first event
    {"event_id": 3, "amount": 30},
    {"event_id": 2, "amount": 99},   # same id, different payload
]


def dedupe_first(rows):
    seen = set()
    out = []
    for row in rows:
        if row["event_id"] not in seen:
            seen.add(row["event_id"])
            out.append(row)
    return out


class TestDedupe(unittest.TestCase):
    def test_first_occurrence_conserved(self):
        report = check_dedupe(ROWS, dedupe_first(ROWS), "event_id")
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 5)
        self.assertTrue(any("duplicate_rows=2" in note
                            for note in report.notes))

    def test_stats_predict_output_rows(self):
        stats = dedupe_stats(ROWS, "event_id")
        self.assertEqual(stats["input_rows"], 5)
        self.assertEqual(stats["distinct_keys"], 3)
        self.assertEqual(stats["duplicate_rows"], 2)
        self.assertEqual(stats["predicted_output_rows"], 3)

    def test_keep_last_payload_caught_when_first_stated(self):
        out = [ROWS[2], ROWS[4], ROWS[3]]
        ok, counterexample = dedupe_ok(ROWS, out, "event_id")
        self.assertFalse(ok)
        self.assertEqual(counterexample["key"], {"event_id": "2"})
        self.assertIn("first occurrence",
                      counterexample["reason"])

    def test_keep_last_passes_when_last_stated(self):
        out = [ROWS[2], ROWS[3], ROWS[4]]
        ok, _ = dedupe_ok(ROWS, out, "event_id", keep="last")
        self.assertTrue(ok)

    def test_dropped_distinct_row_caught(self):
        ok, counterexample = dedupe_ok(
            ROWS, [ROWS[0], ROWS[1]], "event_id")
        self.assertFalse(ok)
        self.assertEqual(counterexample["key"], {"event_id": "3"})
        self.assertIn("dropped", counterexample["reason"])

    def test_invented_row_caught(self):
        out = dedupe_first(ROWS) + [{"event_id": 9, "amount": 1}]
        ok, counterexample = dedupe_ok(ROWS, out, "event_id")
        self.assertFalse(ok)
        self.assertEqual(counterexample["key"], {"event_id": "9"})
        self.assertIn("invented", counterexample["reason"])

    def test_duplicate_left_in_output_caught(self):
        out = dedupe_first(ROWS) + [ROWS[0]]
        ok, counterexample = dedupe_ok(ROWS, out, "event_id")
        self.assertFalse(ok)
        self.assertIn("duplicate key", counterexample["reason"])
        self.assertEqual(counterexample["rows"], [0, 3])

    def test_reordered_output_caught(self):
        out = [ROWS[1], ROWS[0], ROWS[3]]
        ok, counterexample = dedupe_ok(ROWS, out, "event_id")
        self.assertFalse(ok)
        self.assertIn("order", counterexample["reason"])

    def test_modified_payload_caught(self):
        out = [dict(ROWS[0], amount=11), ROWS[1], ROWS[3]]
        ok, counterexample = dedupe_ok(ROWS, out, "event_id")
        self.assertFalse(ok)
        self.assertIn("first occurrence",
                      counterexample["reason"])

    def test_none_keys_dedupe_together(self):
        rows = [{"event_id": None, "amount": 1},
                {"event_id": None, "amount": 2},
                {"event_id": 1, "amount": 3}]
        ok, _ = dedupe_ok(rows, [rows[0], rows[2]], "event_id")
        self.assertTrue(ok)
        ok, _ = dedupe_ok(rows, rows, "event_id")
        self.assertFalse(ok)

    def test_bool_int_and_float_keys_stay_distinct(self):
        rows = [{"event_id": 1}, {"event_id": True},
                {"event_id": 1.0}, {"event_id": 1}]
        ok, _ = dedupe_ok(rows, rows[:3], "event_id")
        self.assertTrue(ok)
        self.assertEqual(
            dedupe_stats(rows, "event_id")["distinct_keys"], 3)

    def test_nan_keys_dedupe_together(self):
        rows = [{"event_id": float("nan")},
                {"event_id": float("nan")}]
        ok, _ = dedupe_ok(rows, rows[:1], "event_id")
        self.assertTrue(ok)

    def test_composite_and_unhashable_keys(self):
        rows = [{"store": ["a"], "event_id": 1, "amount": 5},
                {"store": ["a"], "event_id": 1, "amount": 6},
                {"store": ["a"], "event_id": 2, "amount": 7}]
        ok, _ = dedupe_ok(rows, [rows[0], rows[2]],
                          ["store", "event_id"])
        self.assertTrue(ok)

    def test_empty_input_and_output_pass(self):
        ok, _ = dedupe_ok([], [], "event_id")
        self.assertTrue(ok)
        report = check_dedupe([], [], "event_id")
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 0)

    def test_malformed_rows_fail_not_crash(self):
        ok, counterexample = dedupe_ok(
            [{"amount": 1}], [], "event_id")
        self.assertFalse(ok)
        self.assertIn("missing key", counterexample["reason"])
        ok, _ = dedupe_ok(ROWS, "not rows", "event_id")
        self.assertFalse(ok)
        ok, _ = dedupe_ok(ROWS, [ROWS[0], "x", ROWS[3]],
                          "event_id")
        self.assertFalse(ok)

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            dedupe_ok(ROWS, [], "event_id", keep="middle")
        with self.assertRaises(ValueError):
            dedupe_ok(ROWS, [], [])
        with self.assertRaises(ValueError):
            dedupe_stats([{"amount": 1}], "event_id")

    def test_contract_catches_keep_last_bug(self):
        def buggy(rows):
            by_id = {}
            for row in rows:
                by_id[row["event_id"]] = row
            return list(by_id.values())

        def gen(rng):
            return [{"event_id": i % 3, "amount": i}
                    for i in range(rng.randint(4, 9))]

        report = check(buggy, [gen], cases=20, seed=1,
                       contract=dedupe_contract("event_id"))
        self.assertEqual(report.verdict, Verdict.FAILED)


class TestIdempotent(unittest.TestCase):
    def test_dedupe_transform_is_idempotent(self):
        report = check_idempotent(dedupe_first, ROWS)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 5)

    def test_retry_that_appends_is_caught(self):
        def append_run_marker(rows):
            return rows + [{"event_id": 0, "amount": 0}]

        report = check_idempotent(append_run_marker, ROWS)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertIn("twice", report.counterexample["reason"])
        self.assertEqual(
            report.counterexample["first_output_rows"], 6)
        self.assertEqual(
            report.counterexample["second_output_rows"], 7)

    def test_incrementing_transform_is_caught_and_named(self):
        def bump_version(rows):
            return [dict(row, amount=row["amount"] + 1)
                    for row in rows]

        ok, counterexample = idempotent_ok(bump_version, ROWS)
        self.assertFalse(ok)
        self.assertEqual(counterexample["row"], 0)

    def test_input_rows_are_not_mutated(self):
        rows = copy.deepcopy(ROWS)

        def mutating(rows):
            for row in rows:
                row["amount"] += 1
            return rows

        idempotent_ok(mutating, rows)
        self.assertEqual(rows, ROWS)

    def test_bool_payload_change_is_not_equal(self):
        state = {"calls": 0}

        def flip(rows):
            state["calls"] += 1
            return [{"event_id": 1,
                     "flag": 1 if state["calls"] == 1 else True}]

        ok, _ = idempotent_ok(flip, ROWS)
        self.assertFalse(ok)

    def test_transform_errors_fail_not_crash(self):
        def boom(rows):
            raise RuntimeError("nope")

        ok, counterexample = idempotent_ok(boom, ROWS)
        self.assertFalse(ok)
        self.assertIn("RuntimeError", counterexample["reason"])
        ok, _ = idempotent_ok(lambda rows: None, ROWS)
        self.assertFalse(ok)

    def test_contract_catches_non_idempotent_transform(self):
        def append_run_marker(rows):
            return rows + [{"event_id": 0}]

        def gen(rng):
            return [{"event_id": i}
                    for i in range(rng.randint(0, 4))]

        report = check(
            append_run_marker, [gen], cases=20, seed=1,
            contract=idempotency_contract(append_run_marker))
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_contract_holds_for_dedupe_transform(self):
        def gen(rng):
            return [{"event_id": rng.randint(0, 2)}
                    for _ in range(rng.randint(0, 6))]

        report = check(
            dedupe_first, [gen], cases=50, seed=1,
            contract=idempotency_contract(dedupe_first))
        self.assertEqual(report.verdict, Verdict.TESTED)


if __name__ == "__main__":
    unittest.main()
