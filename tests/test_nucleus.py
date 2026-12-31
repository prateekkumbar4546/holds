"""Nucleus (top-p) truncation contracts: the kept
candidates are the smallest set of highest probability
candidates reaching the stated top_p, renormalized to sum
to 1, exact over the candidate rows given."""
import math
import random
import unittest

from holds import (ContractViolation, Verdict, check,
                   check_nucleus, nucleus_contract,
                   nucleus_ok, nucleus_stats)
from dataframe_contracts import (NEXT_TOKEN_CANDIDATES,
                                 truncate_nucleus)


def rows(probs, kept, renorm=None):
    out = []
    for i, (prob, flag) in enumerate(zip(probs, kept)):
        row = {"token": f"t{i}", "prob": prob,
               "kept": flag}
        if renorm is not None:
            row["renorm"] = renorm[i]
        out.append(row)
    return out


# Mass 0.5 + 0.3 + 0.12 = 0.92 reaches top_p 0.9; the
# last candidate is the dropped tail.
PROBS = [0.5, 0.3, 0.12, 0.08]
KEPT = [True, True, True, False]
RENORM = [0.5 / 0.92, 0.3 / 0.92, 0.12 / 0.92, 0.0]
KW = dict(renormalized_col="renorm", top_p=0.9)


class TestNucleus(unittest.TestCase):
    def test_correct_truncation_passes_and_reports(self):
        report = check_nucleus(rows(PROBS, KEPT, RENORM),
                               **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 4)
        self.assertTrue(any("kept=3" in note
                            for note in report.notes))
        ok, bad = nucleus_ok(rows(PROBS, KEPT, RENORM),
                             **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_crossing_candidate_dropped(self):
        # Keeping only 0.8 of the mass at top_p 0.9: the
        # candidate that crosses the threshold is gone.
        kept = [True, True, False, False]
        renorm = [0.5 / 0.8, 0.3 / 0.8, 0.0, 0.0]
        ok, bad = nucleus_ok(rows(PROBS, kept, renorm),
                             **KW)
        self.assertFalse(ok)
        self.assertIn("kept mass below top_p",
                      bad["reason"])
        self.assertEqual(bad["kept_mass"], "0.8")
        self.assertEqual(
            bad["most_probable_dropped_row"], 2)

    def test_one_candidate_too_many(self):
        # Every candidate kept and renormalized correctly,
        # so only minimality can name it.
        ok, bad = nucleus_ok(
            rows(PROBS, [True] * 4, list(PROBS)), **KW)
        self.assertFalse(ok)
        self.assertIn("not minimal", bad["reason"])
        self.assertEqual(bad["least_probable_kept_row"], 3)

    def test_low_probability_kept_over_higher(self):
        # Kept mass 0.5 + 0.3 + 0.08 = 0.88 at top_p 0.85
        # reaches the threshold, but the 0.12 candidate was
        # dropped for the 0.08 one.
        kept = [True, True, False, True]
        renorm = [0.5 / 0.88, 0.3 / 0.88, 0.0, 0.08 / 0.88]
        ok, bad = nucleus_ok(rows(PROBS, kept, renorm),
                             renormalized_col="renorm",
                             top_p=0.85)
        self.assertFalse(ok)
        self.assertIn("more probable than a kept",
                      bad["reason"])
        self.assertEqual(bad["dropped_row"], 2)
        self.assertEqual(bad["least_probable_kept_row"], 3)

    def test_forgotten_renormalization(self):
        # Kept values still sum to the kept mass 0.92.
        renorm = [0.5, 0.3, 0.12, 0.0]
        ok, bad = nucleus_ok(rows(PROBS, KEPT, renorm),
                             **KW)
        self.assertFalse(ok)
        self.assertIn("renormalized", bad["reason"])
        self.assertEqual(bad["row"], 0)

    def test_dropped_candidate_carrying_mass(self):
        renorm = list(RENORM)
        renorm[3] = 0.08
        ok, bad = nucleus_ok(rows(PROBS, KEPT, renorm),
                             **KW)
        self.assertFalse(ok)
        self.assertIn("renormalized", bad["reason"])
        self.assertEqual(bad["row"], 3)
        self.assertEqual(bad["expected_renormalized"],
                         "0.0")

    def test_logits_are_not_probabilities(self):
        ok, bad = nucleus_ok(
            rows([2.0, 1.0, 0.5], [True, False, False]),
            top_p=0.9)
        self.assertFalse(ok)
        self.assertIn("between 0 and 1", bad["reason"])
        # Scores inside 0 to 1 that never summed to 1 fail
        # on the mass instead.
        ok, bad = nucleus_ok(
            rows([0.5, 0.3, 0.1], [True, True, False]),
            top_p=0.7)
        self.assertFalse(ok)
        self.assertIn("do not sum to 1", bad["reason"])
        self.assertEqual(bad["total_mass"], "0.9")

    def test_boundary_tie_passes_either_way(self):
        # Two candidates tied at the boundary: keeping
        # either one reaches top_p 0.8 with mass 0.8.
        probs = [0.6, 0.2, 0.2]
        for kept in ([True, True, False],
                     [True, False, True]):
            self.assertTrue(nucleus_ok(
                rows(probs, kept), top_p=0.8)[0],
                msg=repr(kept))
        # Keeping both tied candidates is not minimal.
        ok, bad = nucleus_ok(rows(probs, [True] * 3),
                             top_p=0.8)
        self.assertFalse(ok)
        self.assertIn("not minimal", bad["reason"])

    def test_top_p_one_keeps_every_positive(self):
        self.assertTrue(nucleus_ok(
            rows(PROBS, [True] * 4), top_p=1.0)[0])
        ok, bad = nucleus_ok(rows(PROBS, KEPT), top_p=1.0)
        self.assertFalse(ok)
        self.assertIn("kept mass below top_p",
                      bad["reason"])
        # A zero probability candidate is not required,
        # and keeping it is not minimal.
        probs = [0.7, 0.3, 0.0]
        self.assertTrue(nucleus_ok(
            rows(probs, [True, True, False]),
            top_p=1.0)[0])
        ok, bad = nucleus_ok(rows(probs, [True] * 3),
                             top_p=1.0)
        self.assertFalse(ok)
        self.assertIn("not minimal", bad["reason"])

    def test_single_candidate_and_small_top_p(self):
        self.assertTrue(nucleus_ok(
            rows([1.0], [True], [1.0]), **KW)[0])
        # The top candidate alone reaches a small top_p.
        self.assertTrue(nucleus_ok(
            rows(PROBS, [True, False, False, False],
                 [1.0, 0.0, 0.0, 0.0]),
            renormalized_col="renorm", top_p=0.5)[0])

    def test_groups_judged_separately(self):
        grouped = []
        for prompt, probs in (("p1", PROBS),
                              ("p2", [0.45, 0.45, 0.10])):
            kept_mass = 0.0
            flags = []
            for prob in sorted(probs, reverse=True):
                flags.append(kept_mass < 0.9)
                kept_mass += prob if flags[-1] else 0.0
            order = sorted(range(len(probs)),
                           key=lambda i: -probs[i])
            kept = [False] * len(probs)
            for index, flag in zip(order, flags):
                kept[index] = flag
            mass = sum(p for p, k in zip(probs, kept) if k)
            for i, (prob, flag) in enumerate(
                    zip(probs, kept)):
                grouped.append({
                    "prompt": prompt, "token": f"t{i}",
                    "prob": prob, "kept": flag,
                    "renorm": prob / mass if flag else 0.0})
        self.assertTrue(nucleus_ok(
            grouped, renormalized_col="renorm",
            group_col="prompt", top_p=0.9)[0])
        # Break only the second prompt: the counterexample
        # names that group.
        grouped[-1]["kept"] = True
        grouped[-1]["renorm"] = 0.10
        ok, bad = nucleus_ok(
            grouped, renormalized_col="renorm",
            group_col="prompt", top_p=0.9)
        self.assertFalse(ok)
        self.assertEqual(bad["group"], "'p2'")

    def test_rounded_probabilities_need_stated_tolerance(
            self):
        # Thirds rounded to seven places sum to 0.9999999.
        probs = [0.3333333, 0.3333333, 0.3333333]
        kept = [True, True, False]
        self.assertFalse(nucleus_ok(
            rows(probs, kept), top_p=0.6)[0])
        self.assertTrue(nucleus_ok(
            rows(probs, kept), top_p=0.6,
            tolerance=1e-6)[0])

    def test_malformed_rows_fail_named(self):
        cases = [
            ([], "no candidate rows"),
            ([{"prob": 1.0}], "missing column"),
            (rows([True, 0.0], [True, False], [1.0, 0.0]),
             "between 0 and 1"),
            (rows([float("nan"), 1.0], [False, True],
                  [0.0, 1.0]),
             "between 0 and 1"),
            (rows([0.5, 0.5], [1, True], [0.5, 0.5]),
             "kept flag is not a bool"),
            (rows(PROBS, KEPT, [None] + RENORM[1:]),
             "renormalized probability"),
        ]
        for bad_rows, fragment in cases:
            ok, bad = nucleus_ok(bad_rows, **KW)
            self.assertFalse(ok, msg=repr(bad_rows))
            self.assertIn(fragment, bad["reason"],
                          msg=repr(bad_rows))

    def test_bad_arguments_raise(self):
        good = rows(PROBS, KEPT, RENORM)
        for kwargs in (dict(top_p=0), dict(top_p=1.5),
                       dict(top_p=float("nan")),
                       dict(tolerance=-1e-9),
                       dict(tolerance=1),
                       dict(prob_col="kept"),
                       dict(prob_col=""),
                       dict(group_col="prob")):
            with self.assertRaises(ValueError,
                                   msg=repr(kwargs)):
                nucleus_ok(good, **dict(KW, **kwargs))
        with self.assertRaises(ValueError):
            nucleus_stats([], **KW)

    def test_stats_without_verdict(self):
        stats = nucleus_stats(rows(PROBS, KEPT, RENORM),
                              **KW)
        self.assertEqual(stats["rows"], 4)
        self.assertEqual(stats["groups"], 1)
        group = stats["per_group"][None]
        self.assertEqual(group["kept"], 3)
        self.assertAlmostEqual(group["kept_mass"], 0.92)
        self.assertAlmostEqual(group["dropped_mass"],
                               0.08)
        self.assertAlmostEqual(group["threshold_prob"],
                               0.12)
        self.assertAlmostEqual(group["max_dropped_prob"],
                               0.08)
        self.assertAlmostEqual(
            group["renormalized_mass"], 1.0)

    def test_contract_and_check(self):
        contract = nucleus_contract(
            renormalized_col="renorm", top_p=0.9)

        def gen(rng):
            weights = [rng.random() + 0.01
                       for _ in range(rng.randint(3, 8))]
            total = sum(weights)
            return [{"token": f"t{i}",
                     "prob": w / total}
                    for i, w in enumerate(weights)]

        def truncate(candidates):
            order = sorted(
                range(len(candidates)),
                key=lambda i: -candidates[i]["prob"])
            kept, mass = set(), 0.0
            for i in order:
                if mass >= 0.9:
                    break
                kept.add(i)
                mass += candidates[i]["prob"]
            return [{**row, "kept": i in kept,
                     "renorm": (row["prob"] / mass
                                if i in kept else 0.0)}
                    for i, row in enumerate(candidates)]

        report = check(truncate, [gen], cases=50, seed=5,
                       contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)

        def forget_renorm(candidates):
            return [{**row,
                     "renorm": (row["prob"]
                                if row["kept"] else 0.0)}
                    for row in truncate(candidates)]

        report = check(forget_renorm, [gen], cases=50,
                       seed=5, contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertFalse(contract.requires([]))
        self.assertFalse(contract.requires([{"token": 1}]))

    def test_worked_example(self):
        candidates = [dict(row)
                      for row in NEXT_TOKEN_CANDIDATES]
        truncated = truncate_nucleus(candidates)
        report = check_nucleus(
            truncated, renormalized_col="renorm",
            group_col="prompt", top_p=0.9)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 7)
        # The same candidates with the crossing candidate
        # of prompt-1 dropped by hand.
        broken = [dict(row) for row in truncated]
        broken[2]["kept"] = False
        broken[2]["renorm"] = 0.0
        report = check_nucleus(
            broken, renormalized_col="renorm",
            group_col="prompt", top_p=0.9)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(report.counterexample["group"],
                         "'prompt-1'")
        # Rewriting a probability before truncating breaks
        # the example contract conservation half.
        rewritten = [dict(row) for row in candidates]
        rewritten[0]["prob"] = 0.9
        rewritten[1]["prob"] = 0.0
        with self.assertRaises(ContractViolation):
            truncate_nucleus(rewritten)

    def test_seeded_eval(self):
        # 300 seeded distributions over 3 to 12 candidates
        # with a stated top_p between 0.5 and 0.99. The
        # correct truncation passes every time. Three
        # seeded faults: dropping the crossing candidate,
        # keeping one dropped candidate too many with the
        # renormalization redone, and forgetting to
        # renormalize. Each fault is counted only where
        # its output differs from the correct one.
        rng = random.Random(20261231)
        correct = 0
        detected = {"crossing": 0, "extra": 0,
                    "renorm": 0}
        differing = {"crossing": 0, "extra": 0,
                     "renorm": 0}
        for _ in range(300):
            n = rng.randint(3, 12)
            weights = [math.exp(rng.uniform(-3, 1))
                       for _ in range(n)]
            total = sum(weights)
            probs = [w / total for w in weights]
            top_p = rng.uniform(0.5, 0.99)
            order = sorted(range(n),
                           key=lambda i: -probs[i])
            kept, mass = set(), 0.0
            for i in order:
                if mass >= top_p:
                    break
                kept.add(i)
                mass += probs[i]
            clean = rows(
                probs, [i in kept for i in range(n)],
                [probs[i] / mass if i in kept else 0.0
                 for i in range(n)])
            if nucleus_ok(clean,
                          renormalized_col="renorm",
                          top_p=top_p)[0]:
                correct += 1
            crossing = max(kept, key=lambda i: -probs[i])
            faults = {}
            dropped_crossing = [dict(r) for r in clean]
            dropped_crossing[crossing]["kept"] = False
            dropped_crossing[crossing]["renorm"] = 0.0
            faults["crossing"] = dropped_crossing
            rest = [i for i in range(n) if i not in kept]
            if rest:
                extra = [dict(r) for r in clean]
                extra[rest[0]]["kept"] = True
                new_mass = mass + probs[rest[0]]
                for i in kept | {rest[0]}:
                    extra[i]["renorm"] = \
                        probs[i] / new_mass
                faults["extra"] = extra
            faults["renorm"] = [
                {**r, "renorm": (r["prob"] if r["kept"]
                                 else 0.0)}
                for r in clean]
            for name, faulty in faults.items():
                # Differing means differing beyond the
                # stated tolerance: a forgotten
                # renormalization over a kept mass within
                # tolerance of 1 is the same distribution
                # the contract states.
                differs = any(
                    f["kept"] != c["kept"]
                    or abs(f["renorm"] - c["renorm"]) > 1e-9
                    for f, c in zip(faulty, clean))
                if differs:
                    differing[name] += 1
                    if not nucleus_ok(
                            faulty,
                            renormalized_col="renorm",
                            top_p=top_p)[0]:
                        detected[name] += 1
        self.assertEqual(correct, 300)
        for name in detected:
            self.assertEqual(detected[name],
                             differing[name], msg=name)
        self.assertEqual(differing["crossing"], 300)
        self.assertGreater(differing["extra"], 150)
        self.assertGreater(differing["renorm"], 150)


if __name__ == "__main__":
    unittest.main()
