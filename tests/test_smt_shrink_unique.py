import unittest

from holds import Verdict, check, check_unique, contract, unique_keys

try:
    import z3
    from holds.smt import prove_smt
    HAVE_Z3 = True
except ImportError:
    HAVE_Z3 = False


@unittest.skipUnless(HAVE_Z3, "z3-solver not installed")
class TestProveSmt(unittest.TestCase):
    def cap(self, impl):
        return prove_smt(
            "cap_value_cents",
            variables=["equity_cents", "cap_bps"],
            impl=impl,
            requires=lambda v: z3.And(v["equity_cents"] >= 0,
                                      v["cap_bps"] >= 0,
                                      v["cap_bps"] <= 10_000),
            ensures=lambda v, r: z3.And(
                r >= 0,
                r * 10_000 <= v["equity_cents"] * v["cap_bps"],
                (r + 1) * 10_000
                > v["equity_cents"] * v["cap_bps"]))

    def test_floor_division_proved_unbounded(self):
        report = self.cap(
            lambda v: v["equity_cents"] * v["cap_bps"] / 10_000)
        self.assertEqual(report.verdict, Verdict.PROVED_SMT)

    def test_rounding_up_fails_with_model(self):
        report = self.cap(
            lambda v: (v["equity_cents"] * v["cap_bps"] + 9_999)
            / 10_000)
        self.assertEqual(report.verdict, Verdict.FAILED)
        args = {k: int(x) for k, x in
                report.counterexample["args"].items()}
        # The model values reproduce in plain Python.
        r = -(-args["equity_cents"] * args["cap_bps"] // 10_000)
        self.assertGreater(r * 10_000,
                           args["equity_cents"] * args["cap_bps"])

    def test_unsatisfiable_requires_is_vacuous(self):
        report = prove_smt(
            "never", variables=["x"], impl=lambda v: v["x"],
            requires=lambda v: z3.And(v["x"] > 0, v["x"] < 0),
            ensures=lambda v, r: r > 100)
        self.assertEqual(report.verdict, Verdict.VACUOUS)

    def test_duplicate_variables_rejected(self):
        with self.assertRaises(ValueError):
            prove_smt("x", variables=["a", "a"],
                      impl=lambda v: v["a"],
                      ensures=lambda v, r: r == v["a"])


class TestShrinking(unittest.TestCase):
    def test_string_counterexample_shrinks(self):
        @contract(requires=lambda s: True,
                  ensures=lambda s, r: "z" not in r)
        def echo(s):
            return s

        report = check(echo, [lambda rng: "hello z world"],
                       cases=5, seed=0)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["args"], "('z',)")

    def test_dict_counterexample_shrinks(self):
        @contract(requires=lambda d: True,
                  ensures=lambda d, r: r.get("n", 0) <= 10)
        def ident(d):
            return d

        report = check(
            ident,
            [lambda rng: {"n": 500, "junk": "abcdef", "m": 9}],
            cases=5, seed=0)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertIn("'n': 11", report.counterexample["args"])
        self.assertNotIn("junk", report.counterexample["args"])


class TestUniqueKeys(unittest.TestCase):
    def test_unique_passes(self):
        rows = [{"id": 1, "day": "a"}, {"id": 1, "day": "b"},
                {"id": 2, "day": "a"}]
        ok, _ = unique_keys(rows, ["id", "day"])
        self.assertTrue(ok)
        self.assertEqual(check_unique(rows, ["id", "day"]).verdict,
                         Verdict.TESTED)

    def test_duplicate_named(self):
        rows = [{"id": 1}, {"id": 2}, {"id": 1}]
        report = check_unique(rows, ["id"])
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["rows"], [0, 2])

    def test_bool_and_int_are_distinct_keys(self):
        ok, _ = unique_keys([{"id": 1}, {"id": True}], ["id"])
        self.assertTrue(ok)

    def test_missing_key_column_fails(self):
        ok, counter = unique_keys([{"id": 1}, {"x": 2}], ["id"])
        self.assertFalse(ok)
        self.assertEqual(counter["column"], "id")


if __name__ == "__main__":
    unittest.main()
