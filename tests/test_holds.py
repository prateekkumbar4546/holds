import os
import random
import sys
import unittest

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "examples"))

from holds import (Contract, ContractViolation, Verdict, check,
                   bools, contract, floats, ints, prove_bounded, strings)
from case_studies import (cap_value_cents, chunk_rows,
                          csv_round_trip, repair_quantiles)


class TestEnforcement(unittest.TestCase):
    def test_requires_enforced(self):
        with self.assertRaises(ContractViolation):
            cap_value_cents(-1, 100)

    def test_ensures_enforced(self):
        @contract(ensures=lambda x, r: r > x)
        def bad(x):
            return x
        with self.assertRaises(ContractViolation):
            bad(1)

    def test_good_call_passes(self):
        self.assertEqual(cap_value_cents(10_000, 2_500), 2_500)


class TestBoundedProof(unittest.TestCase):
    def test_cap_proved_bounded(self):
        report = prove_bounded(
            cap_value_cents,
            [range(0, 2_000), range(0, 10_001, 13)])
        self.assertEqual(report.verdict, Verdict.PROVED_BOUNDED)
        self.assertGreater(report.cases_run, 100_000)
        self.assertIsNotNone(report.domain_size)

    def test_quantiles_proved_bounded(self):
        report = prove_bounded(repair_quantiles,
                               [range(-10, 121, 2)] * 3)
        self.assertEqual(report.verdict, Verdict.PROVED_BOUNDED)

    def test_domain_too_large_refused(self):
        with self.assertRaises(ValueError):
            prove_bounded(cap_value_cents,
                          [range(10**6), range(10**6)])


class TestCounterexampleSearch(unittest.TestCase):
    def test_buggy_cap_caught_and_shrunk(self):
        def rounds_up(equity, bps):
            return -(-equity * bps // 10_000)
        report = check(rounds_up, [ints(0, 100_000),
                                   ints(0, 10_000)],
                       cases=500, seed=1,
                       contract=cap_value_cents.__contract__)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertIsNotNone(report.counterexample)

    def test_chunk_conservation_tested(self):
        report = check(
            chunk_rows,
            [lambda rng: [[rng.randint(0, 9), rng.randint(0, 9)]
                          for _ in range(rng.randint(0, 12))],
             ints(1, 5)],
            cases=1000, seed=42)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.seed, 42)

    def test_csv_round_trip(self):
        import random
        import string
        alphabet = string.ascii_letters + ',"\r\n '
        report = check(
            csv_round_trip,
            [lambda rng: "".join(rng.choice(alphabet)
                                 for _ in range(rng.randint(0, 12)))],
            cases=2000, seed=5)
        self.assertEqual(report.verdict, Verdict.TESTED)


class TestNoneResults(unittest.TestCase):
    """A None result is a result. When it breaks ensures it is a
    counterexample like any other, not a pass."""

    def _sometimes_none(self):
        @contract(requires=lambda x: x >= 1,
                  ensures=lambda x, r: r is not None and r > 0)
        def lookup(x):
            return None if x >= 3 else x
        return lookup

    def test_none_counterexample_caught_by_check_and_shrunk(self):
        report = check(self._sometimes_none(), [ints(3, 100)],
                       cases=50, seed=0)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["result"], "None")
        self.assertEqual(report.counterexample["args"], "(3,)")

    def test_none_counterexample_caught_by_bounded_proof(self):
        report = prove_bounded(self._sometimes_none(),
                               [range(1, 6)])
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["args"], "(3,)")
        self.assertEqual(report.counterexample["result"], "None")

    def test_valid_none_result_still_passes(self):
        @contract(ensures=lambda x, r: r is None)
        def clear(x):
            return None
        report = check(clear, [ints(0, 10)], cases=20, seed=0)
        self.assertEqual(report.verdict, Verdict.TESTED)


class TestVacuity(unittest.TestCase):
    def test_vacuous_contract_flagged(self):
        @contract(ensures=lambda x, r: True)
        def anything(x):
            return x + 1
        report = check(anything, [ints(0, 100)], cases=100, seed=0)
        self.assertEqual(report.verdict, Verdict.VACUOUS)

    def test_real_contract_not_vacuous(self):
        report = prove_bounded(cap_value_cents,
                               [range(0, 100), range(0, 10_001, 101)])
        self.assertEqual(report.verdict, Verdict.PROVED_BOUNDED)
        self.assertLess(
            report.vacuity["perturbations_accepted"],
            report.vacuity["perturbations_tried"])


class TestReport(unittest.TestCase):
    def test_json_round_trip(self):
        import json
        report = prove_bounded(cap_value_cents,
                               [range(0, 10), range(0, 10_001, 1000)])
        data = json.loads(report.to_json())
        self.assertEqual(data["verdict"], "PROVED_BOUNDED")
        self.assertIn("domain_size", data)


class TestTextAndFlagGenerators(unittest.TestCase):
    def test_bools_are_booleans_and_seeded(self):
        gen = bools()
        first, second = random.Random(42), random.Random(42)
        values = [gen(first) for _ in range(100)]
        self.assertTrue(all(type(value) is bool for value in values))
        self.assertEqual(set(values), {False, True})
        self.assertEqual(values, [gen(second) for _ in range(100)])

    def test_strings_respect_length_and_alphabet(self):
        for max_len, alphabet in ((1, "ab"), (8, "xyz"), (5, "é猫")):
            with self.subTest(max_len=max_len, alphabet=alphabet):
                gen = strings(max_len, alphabet)
                first, second = random.Random(42), random.Random(42)
                values = [gen(first) for _ in range(500)]
                self.assertTrue(all(type(value) is str for value in values))
                self.assertTrue(all(len(value) <= max_len and
                                    set(value) <= set(alphabet)
                                    for value in values))
                self.assertIn("", values)
                self.assertTrue(any(len(value) == max_len
                                    for value in values))
                self.assertEqual(values, [gen(second) for _ in range(500)])

    def test_default_strings_and_short_length_bias(self):
        gen = strings()
        rng = random.Random(17)
        values = [gen(rng) for _ in range(2000)]
        self.assertTrue(all(len(value) <= 8 and
                            set(value) <= set("abcdefghijklmnopqrstuvwxyz")
                            for value in values))
        # Seeded draws favor very short lengths over uniform 0..8.
        self.assertGreater(sum(len(value) <= 2 for value in values), 800)

    def test_empty_and_negative_bounds(self):
        rng = random.Random(0)
        self.assertEqual(strings(max_len=0)(rng), "")
        self.assertEqual(strings(alphabet="")(rng), "")
        with self.assertRaises(ValueError):
            strings(max_len=-1)

    def test_generated_string_counterexample_shrinks(self):
        @contract(ensures=lambda s, r: r == s)
        def truncate(s):
            return s[:2]

        gen = strings(max_len=8, alphabet="a")
        self.assertGreater(len(gen(random.Random(0))), 3)
        report = check(truncate, [gen], cases=50, seed=0)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.seed, 0)
        self.assertEqual(report.counterexample["args"], "('aaa',)")
        self.assertEqual(report.counterexample["result"], "'aa'")


class TestFloatsRange(unittest.TestCase):
    # Seeded random draws: seed 0, 2000 cases per range.
    SEED = 0
    CASES = 2000

    def _draws(self, lo, hi):
        import random
        gen = floats(lo, hi)
        rng = random.Random(self.SEED)
        return [gen(rng) for _ in range(self.CASES)]

    def test_range_excluding_zero_stays_in_range(self):
        vals = self._draws(5.0, 10.0)
        self.assertTrue(all(5.0 <= v <= 10.0 for v in vals),
                        min(vals))

    def test_range_including_zero_stays_in_range(self):
        vals = self._draws(-3.0, 4.0)
        self.assertTrue(all(-3.0 <= v <= 4.0 for v in vals))
        self.assertIn(0.0, vals)


if __name__ == "__main__":
    unittest.main()
