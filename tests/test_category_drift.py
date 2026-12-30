"""Categorical drift contracts: unseen categories, vanished
categories, and total variation distance between the mixes
of two batches, exact over the batches given."""
import random
import unittest

from holds import (ContractViolation, Verdict,
                   category_drift_contract,
                   category_drift_ok, category_drift_stats,
                   check, check_category_drift)
from dataframe_contracts import (REFERENCE_PAYMENTS,
                                 publish_payments)


def batch(counts, column="pay"):
    return [{column: value}
            for value, n in counts for _ in range(n)]


# Reference mix: card half, cash 30, wallet 20.
REFERENCE = batch([("card", 50), ("cash", 30),
                   ("wallet", 20)])
KW = dict(max_unseen_fraction=0.0,
          max_vanished_fraction=0.05,
          max_total_variation=0.25)


class TestCategoryDrift(unittest.TestCase):
    def test_same_mix_passes_and_reports(self):
        current = [dict(row) for row in REFERENCE]
        random.Random(7).shuffle(current)
        report = check_category_drift(REFERENCE, current,
                                      "pay", **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 200)
        self.assertTrue(any("unseen=0.0" in note
                            and "total_variation=0.0" in note
                            for note in report.notes))
        ok, bad = category_drift_ok(REFERENCE, current,
                                    "pay", **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_renamed_category_is_unseen(self):
        # wallet renamed upstream: every value is a plausible
        # string, the schema passes, and no encoder fitted on
        # the reference has a column for it.
        current = batch([("card", 50), ("cash", 30),
                         ("WALLET", 20)])
        ok, bad = category_drift_ok(REFERENCE, current,
                                    "pay", **KW)
        self.assertFalse(ok)
        self.assertIn("unseen", bad["reason"])
        self.assertEqual(bad["column"], "pay")
        self.assertEqual(bad["unseen_fraction"], "0.2")
        self.assertEqual(bad["unseen_categories"], [{
            "category": "'WALLET'", "current_count": 20,
            "current_share": 0.2, "first_row": 80}])

    def test_one_unseen_row_fails_at_zero_bound(self):
        current = [dict(row) for row in REFERENCE]
        current[0] = {"pay": "crypto"}
        ok, bad = category_drift_ok(REFERENCE, current,
                                    "pay", **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["unseen_fraction"], "0.01")
        # The same batch passes a stated tolerance for it,
        # exactly at the bound.
        self.assertTrue(category_drift_ok(
            REFERENCE, current, "pay",
            max_unseen_fraction=0.01,
            max_total_variation=0.25)[0])

    def test_vanished_category_fails_when_bound_stated(self):
        # A filter drops wallet; the survivors keep plausible
        # shares, so only the vanished bound names it.
        current = batch([("card", 50), ("cash", 30)])
        ok, bad = category_drift_ok(REFERENCE, current,
                                    "pay", **KW)
        self.assertFalse(ok)
        self.assertIn("vanished", bad["reason"])
        self.assertEqual(bad["vanished_fraction"], "0.2")
        self.assertEqual(
            bad["vanished_categories"][0]["category"],
            "'wallet'")
        # Without a stated vanished bound the same batch is
        # judged on unseen share and mix distance alone, and
        # its total variation is 0.2, inside 0.25: a rare
        # category missing can be ordinary sampling, so the
        # bound is opt-in and the stats still report it.
        self.assertTrue(category_drift_ok(
            REFERENCE, current, "pay")[0])
        stats = category_drift_stats(REFERENCE, current,
                                     "pay")
        self.assertEqual(
            stats["per_column"]["pay"]["vanished_fraction"],
            0.2)

    def test_mix_shift_without_new_or_missing_labels(self):
        # No label is new and none is missing; half the batch
        # changed category anyway.
        current = batch([("card", 90), ("cash", 5),
                         ("wallet", 5)])
        ok, bad = category_drift_ok(REFERENCE, current,
                                    "pay", **KW)
        self.assertFalse(ok)
        self.assertIn("total variation", bad["reason"])
        self.assertEqual(bad["total_variation"], "0.4")
        self.assertEqual(bad["max_share_shift_category"],
                         "'card'")
        self.assertEqual(bad["max_share_shift"], "0.4")

    def test_exactly_at_bounds_passes(self):
        # Unseen 0.1, vanished 0.1, total variation 0.1,
        # each exactly at its stated bound.
        reference = batch([("a", 50), ("b", 50)])
        current = batch([("a", 50), ("b", 40), ("c", 10)])
        self.assertTrue(category_drift_ok(
            reference, current, "pay",
            max_unseen_fraction=0.1,
            max_vanished_fraction=0.1,
            max_total_variation=0.1)[0])
        # One row further and the unseen bound trips first.
        current = batch([("a", 50), ("b", 39), ("c", 11)])
        ok, bad = category_drift_ok(
            reference, current, "pay",
            max_unseen_fraction=0.1,
            max_vanished_fraction=0.1,
            max_total_variation=0.1)
        self.assertFalse(ok)
        self.assertIn("unseen", bad["reason"])

    def test_stats_arithmetic(self):
        current = batch([("card", 60), ("cash", 30),
                         ("wallet", 10)])
        stats = category_drift_stats(REFERENCE, current,
                                     "pay")
        self.assertEqual(stats["reference_rows"], 100)
        self.assertEqual(stats["current_rows"], 100)
        column = stats["per_column"]["pay"]
        self.assertEqual(column["reference_categories"], 3)
        self.assertEqual(column["current_categories"], 3)
        self.assertEqual(column["unseen_categories"], [])
        self.assertEqual(column["vanished_categories"], [])
        self.assertEqual(column["total_variation"], 0.1)
        self.assertEqual(column["max_share_shift"], 0.1)
        card = column["per_category"]["'card'"]
        self.assertEqual(card["reference_share"], 0.5)
        self.assertEqual(card["current_share"], 0.6)
        self.assertAlmostEqual(card["share_shift"], 0.1)

    def test_categories_compare_by_repr(self):
        # An upstream cast is a rename: 1, True, 1.0, and
        # "1" are four categories, not one.
        reference = batch([(1, 25), (True, 25), (1.0, 25),
                           ("1", 25)])
        self.assertTrue(category_drift_ok(
            reference, [dict(r) for r in reference],
            "pay", **KW)[0])
        current = batch([(1, 100)])
        ok, bad = category_drift_ok(reference, current,
                                    "pay", **KW)
        self.assertFalse(ok)
        self.assertIn("vanished", bad["reason"])
        stats = category_drift_stats(reference, current,
                                     "pay")
        self.assertEqual(
            stats["per_column"]["pay"]
            ["reference_categories"], 4)

    def test_null_is_a_category_not_skipped(self):
        reference = batch([("card", 60), ("cash", 30),
                           (None, 10)])
        current = batch([("card", 30), ("cash", 20),
                         (None, 50)])
        ok, bad = category_drift_ok(reference, current,
                                    "pay", **KW)
        self.assertFalse(ok)
        self.assertIn("total variation", bad["reason"])
        self.assertEqual(bad["max_share_shift_category"],
                         "None")
        # Nulls appearing where the reference had none are
        # unseen, not ignored.
        current = batch([("card", 90), (None, 10)])
        ok, bad = category_drift_ok(
            batch([("card", 100)]), current, "pay", **KW)
        self.assertFalse(ok)
        self.assertIn("unseen", bad["reason"])

    def test_nan_and_container_values_fail(self):
        for value in (float("nan"), float("inf"), ["card"],
                      {"pay": "card"}):
            current = [dict(row) for row in REFERENCE]
            current[3] = {"pay": value}
            ok, bad = category_drift_ok(REFERENCE, current,
                                        "pay", **KW)
            self.assertFalse(ok, repr(value))
            self.assertEqual(bad["row"], 3)
            self.assertEqual(bad["column"], "pay")
            with self.assertRaises(ValueError):
                category_drift_stats(REFERENCE, current,
                                     "pay")

    def test_missing_column_and_bad_row_fail(self):
        current = [dict(row) for row in REFERENCE]
        current[5] = {"method": "card"}
        ok, bad = category_drift_ok(REFERENCE, current,
                                    "pay", **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"],
                         "current row missing column")
        self.assertEqual(bad["row"], 5)
        ok, bad = category_drift_ok(
            REFERENCE, [("card",)] * 100, "pay", **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"],
                         "current row is not a dict")
        # A malformed reference fails the same way, named
        # as the reference side.
        ok, bad = category_drift_ok(
            [{"method": "card"}] * 100, REFERENCE, "pay",
            **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["reason"],
                         "reference row missing column")

    def test_small_batches_are_insufficient_evidence(self):
        small = batch([("card", 10), ("cash", 9)])
        ok, bad = category_drift_ok(REFERENCE, small, "pay",
                                    **KW)
        self.assertFalse(ok)
        self.assertIn("insufficient rows", bad["reason"])
        self.assertEqual(bad["current_rows"], 19)
        # min_rows is part of the statement: state a smaller
        # floor and the same batch is judged on its mix.
        ok, bad = category_drift_ok(
            REFERENCE, batch([("card", 10), ("cash", 6),
                              ("wallet", 4)]), "pay",
            min_rows=20, **KW)
        self.assertTrue(ok)
        with self.assertRaises(ValueError):
            category_drift_stats([], REFERENCE, "pay")

    def test_multiple_columns_first_failure_named(self):
        reference = [{"pay": r["pay"], "channel": "web"}
                     for r in REFERENCE]
        current = [{"pay": r["pay"],
                    "channel": "web" if i < 50 else "app"}
                   for i, r in enumerate(REFERENCE)]
        # pay is clean; channel invents "app" on half the
        # batch and fails naming channel.
        ok, bad = category_drift_ok(
            reference, current, ["pay", "channel"], **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["column"], "channel")
        stats = category_drift_stats(
            reference, current, ["pay", "channel"])
        self.assertEqual(
            stats["per_column"]["pay"]["total_variation"],
            0.0)

    def test_bad_statement_raises(self):
        for kwargs in (
                dict(max_unseen_fraction=-0.1),
                dict(max_unseen_fraction=1.5),
                dict(max_unseen_fraction=True),
                dict(max_unseen_fraction="0"),
                dict(max_vanished_fraction=2),
                dict(max_total_variation=float("nan")),
                dict(min_rows=0),
                dict(min_rows=2.5)):
            with self.assertRaises(ValueError,
                                   msg=str(kwargs)):
                category_drift_ok(REFERENCE, REFERENCE,
                                  "pay", **kwargs)
        for columns in ([], ["pay", "pay"], [""], 3):
            with self.assertRaises(ValueError,
                                   msg=repr(columns)):
                category_drift_ok(REFERENCE, REFERENCE,
                                  columns, **KW)
        with self.assertRaises(ValueError):
            category_drift_contract(REFERENCE[:10], "pay")
        with self.assertRaises(ValueError):
            category_drift_contract(
                [{"method": "card"}] * 100, "pay")

    def test_contract_and_check(self):
        contract = category_drift_contract(
            REFERENCE, "pay", **KW)

        def gen(rng):
            return [{"pay": rng.choice(
                ["card"] * 5 + ["cash"] * 3
                + ["wallet"] * 2)} for _ in range(100)]

        def publish(rows):
            return [dict(row) for row in rows]

        report = check(publish, [gen], cases=50, seed=5,
                       contract=contract)
        # Generated mixes stay near the reference mix, so
        # the contract holds on these seeds; the point here
        # is the factory wiring, not a sampling claim.
        self.assertEqual(report.verdict, Verdict.TESTED)

        def rename_wallet(rows):
            return [{"pay": "WALLET"
                     if row["pay"] == "wallet"
                     else row["pay"]} for row in rows]

        report = check(rename_wallet, [gen], cases=50,
                       seed=5, contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)

    def test_contract_snapshots_reference(self):
        reference = [dict(row) for row in REFERENCE]
        contract = category_drift_contract(
            reference, "pay", **KW)
        for row in reference:
            row["pay"] = "crypto"
        rows = [dict(row) for row in REFERENCE]
        self.assertTrue(contract.ensures(rows, rows))
        self.assertTrue(contract.requires(rows))
        self.assertFalse(contract.requires(rows[:5]))

    def test_worked_example(self):
        rows = [dict(row) for row in REFERENCE_PAYMENTS]
        published = publish_payments(rows)
        report = check_category_drift(
            REFERENCE_PAYMENTS, published, "pay", **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        renamed = [{"pay": "WALLET"
                    if row["pay"] == "wallet"
                    else row["pay"]} for row in rows]
        with self.assertRaises(ContractViolation):
            publish_payments(renamed)
        report = check_category_drift(
            REFERENCE_PAYMENTS, renamed, "pay", **KW)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertIn("unseen",
                      report.counterexample["reason"])

    def test_seeded_eval(self):
        # 300 seeded reference batches over 3 to 6 labels.
        # A current batch with the same category counts in
        # shuffled order passes every time. Two seeded
        # faults: renaming one label upstream (unseen) and
        # moving half of every other label into the first
        # label (mix shift, nothing new or missing). Each
        # fault is counted only where its output differs
        # from the clean batch.
        rng = random.Random(20261230)
        bounds = dict(KW, max_total_variation=0.1)
        correct = 0
        rename_detected = rename_differing = 0
        shift_detected = shift_differing = 0
        for _ in range(300):
            labels = [f"label_{i}"
                      for i in range(rng.randint(3, 6))]
            counts = [rng.randint(10, 60) for _ in labels]
            reference = batch(list(zip(labels, counts)))
            current = [dict(row) for row in reference]
            rng.shuffle(current)
            if category_drift_ok(reference, current, "pay",
                                 **bounds)[0]:
                correct += 1
            renamed = [{"pay": row["pay"].upper()
                        if row["pay"] == labels[-1]
                        else row["pay"]} for row in current]
            if renamed != current:
                rename_differing += 1
                if not category_drift_ok(
                        reference, renamed, "pay", **bounds)[0]:
                    rename_detected += 1
            seen = {label: 0 for label in labels}
            shifted = []
            for row in current:
                seen[row["pay"]] += 1
                if row["pay"] != labels[0] \
                        and seen[row["pay"]] % 2 == 0:
                    shifted.append({"pay": labels[0]})
                else:
                    shifted.append(dict(row))
            if shifted != current:
                shift_differing += 1
                if not category_drift_ok(
                        reference, shifted, "pay", **bounds)[0]:
                    shift_detected += 1
        self.assertEqual(correct, 300)
        self.assertEqual(rename_detected, rename_differing)
        self.assertEqual(rename_differing, 300)
        self.assertEqual(shift_detected, shift_differing)
        self.assertGreater(shift_differing, 250)


if __name__ == "__main__":
    unittest.main()
