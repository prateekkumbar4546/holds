"""Gradient accumulation window contracts: microbatch
weights recompute under the stated token mean or
microbatch mean normalization over the window that ran,
a partial final window scales by itself, gradients zero
before each window, clipping runs once on the
accumulated gradient, the optimizer steps once per
window at the warmup schedule rate, and thin evidence
is unknown, not a pass."""
import copy
import random
import unittest

from holds import (Verdict, check_gradient_accumulation,
                   gradient_accumulation_contract,
                   gradient_accumulation_ok,
                   gradient_accumulation_stats,
                   verify_gradient_accumulation)
from dataframe_contracts import (
    GRADIENT_ACCUMULATION_SPEC,
    build_gradient_accumulation)

KW = {field: GRADIENT_ACCUMULATION_SPEC[field]
      for field in ("model_revision",
                    "tokenizer_revision",
                    "normalization",
                    "accumulation_steps",
                    "sequences_per_microbatch",
                    "max_sequence_length",
                    "base_learning_rate",
                    "warmup_steps", "max_grad_norm",
                    "initial_optimizer_step")}


def record():
    return build_gradient_accumulation(
        copy.deepcopy(GRADIENT_ACCUMULATION_SPEC))


def spec_for(**changes):
    spec = copy.deepcopy(GRADIENT_ACCUMULATION_SPEC)
    spec.update(changes)
    return spec


def kw_for(spec):
    return {field: spec[field] for field in KW}


def kinds(result):
    return [v["kind"] for v in result["violations"]]


class TestGradientAccumulation(unittest.TestCase):
    def test_clean_record_passes_and_reports(self):
        result = verify_gradient_accumulation(
            record(), **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["violations"], [])
        self.assertEqual(result["missing_evidence"], [])
        stats = result["stats"]
        self.assertEqual(stats["windows"], 4)
        self.assertEqual(stats["microbatches"], 14)
        self.assertEqual(stats["optimizer_steps"], 4)
        self.assertEqual(stats["total_valid_tokens"],
                         42567)
        self.assertEqual(stats["total_sequences"], 112)
        self.assertEqual(stats["partial_windows"], 1)
        self.assertAlmostEqual(stats["mean_loss"],
                               2.1985742476566354)
        self.assertEqual(stats["final_optimizer_step"],
                         44)
        self.assertEqual(
            stats["effective_batch_sequences"], 32)
        self.assertEqual(stats["clipped_windows"], 2)
        self.assertEqual(
            stats["max_grad_norm_before_clip"], 2.5)
        report = check_gradient_accumulation(
            record(), **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 14)
        self.assertTrue(any("windows=4" in note
                            for note in report.notes))
        ok, bad = gradient_accumulation_ok(record(), **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_contract_factory(self):
        contract = gradient_accumulation_contract(**KW)
        self.assertTrue(contract.requires(
            GRADIENT_ACCUMULATION_SPEC))
        self.assertFalse(contract.requires(
            {"accumulation_steps": 1,
             "sequences_per_microbatch": 8}))
        self.assertTrue(contract.ensures(
            GRADIENT_ACCUMULATION_SPEC, record()))
        broken = record()
        broken["windows"][0]["microbatches"][0][
            "optimizer_stepped"] = True
        self.assertFalse(contract.ensures(
            GRADIENT_ACCUMULATION_SPEC, broken))
        self.assertFalse(contract.ensures(
            GRADIENT_ACCUMULATION_SPEC, "not a record"))

    def test_microbatch_mean_mode_clean(self):
        spec = spec_for(normalization="microbatch_mean")
        rec = build_gradient_accumulation(
            copy.deepcopy(spec))
        result = verify_gradient_accumulation(
            rec, **kw_for(spec))
        self.assertEqual(result["verdict"], "pass")
        weights = [entry["weight"] for entry in
                   rec["windows"][-1]["microbatches"]]
        self.assertEqual(weights, [0.5, 0.5])

    def test_token_mean_weights_follow_tokens(self):
        rec = record()
        window = rec["windows"][0]
        for entry in window["microbatches"]:
            self.assertAlmostEqual(
                entry["weight"],
                entry["valid_tokens"]
                / window["valid_tokens"])
        self.assertAlmostEqual(
            sum(entry["weight"] for entry in
                window["microbatches"]), 1.0)

    def test_partial_window_scales_by_itself(self):
        # The clean partial window of two microbatches
        # weights sum to one, not to two over four.
        rec = record()
        partial = rec["windows"][-1]
        self.assertTrue(partial["partial"])
        self.assertAlmostEqual(
            sum(entry["weight"] for entry in
                partial["microbatches"]), 1.0)

    def test_partial_scaled_by_full_count_fails(self):
        rec = record()
        for entry in rec["windows"][-1]["microbatches"]:
            entry["weight"] *= 0.5
            entry["scaled_loss"] *= 0.5
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("microbatch_weight_mismatch",
                      kinds(result))
        self.assertIn("weight_sum_mismatch",
                      kinds(result))

    def test_equal_weights_in_token_mode_fail(self):
        rec = record()
        for entry in rec["windows"][0]["microbatches"]:
            entry["weight"] = 0.25
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("microbatch_weight_mismatch",
                      kinds(result))

    def test_dropped_microbatch_mid_run_fails(self):
        rec = record()
        del rec["windows"][1]["microbatches"][-1]
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("window_size_mismatch",
                      kinds(result))

    def test_oversized_window_fails(self):
        rec = record()
        entry = copy.deepcopy(
            rec["windows"][0]["microbatches"][-1])
        rec["windows"][0]["microbatches"].append(entry)
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("window_size_mismatch",
                      kinds(result))

    def test_partial_flag_mismatch_fails(self):
        rec = record()
        rec["windows"][-1]["partial"] = False
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("partial_flag_mismatch",
                      kinds(result))

    def test_premature_optimizer_step_fails(self):
        rec = record()
        rec["windows"][0]["microbatches"][1][
            "optimizer_stepped"] = True
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(kinds(result),
                         ["premature_optimizer_step"])

    def test_optimizer_not_stepped_fails(self):
        rec = record()
        rec["windows"][2]["optimizer_stepped"] = False
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("optimizer_not_stepped",
                      kinds(result))

    def test_optimizer_step_early_fails(self):
        rec = record()
        window = rec["windows"][1]
        window["optimizer_step_at"] = \
            window["microbatches"][-1]["finished_at"] \
            - 0.5
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("optimizer_step_early",
                      kinds(result))

    def test_optimizer_step_sequence_fails(self):
        rec = record()
        rec["windows"][1]["optimizer_step"] += 1
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("optimizer_step_mismatch",
                      kinds(result))

    def test_gradients_not_zeroed_fails(self):
        rec = record()
        rec["windows"][1]["gradient_zeroed_before"] = \
            False
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(kinds(result),
                         ["gradients_not_zeroed"])

    def test_zeroed_after_first_microbatch_fails(self):
        rec = record()
        window = rec["windows"][1]
        window["gradient_zeroed_at"] = \
            window["microbatches"][0]["started_at"] + 0.5
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("gradients_not_zeroed",
                      kinds(result))

    def test_clipping_skipped_fails(self):
        rec = record()
        window = rec["windows"][0]
        window["clip_coefficient"] = 1.0
        window["grad_norm_after_clip"] = \
            window["grad_norm_before_clip"]
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("clip_coefficient_mismatch",
                      kinds(result))
        self.assertIn("grad_norm_after_clip_mismatch",
                      kinds(result))

    def test_clipping_per_microbatch_fails(self):
        rec = record()
        rec["windows"][1]["microbatches"][0][
            "clipped"] = True
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(kinds(result),
                         ["microbatch_clipped"])

    def test_clip_before_last_microbatch_fails(self):
        rec = record()
        window = rec["windows"][0]
        window["clipped_at"] = \
            window["microbatches"][-1]["started_at"]
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("clip_time_out_of_order",
                      kinds(result))

    def test_norm_exactly_at_bound_passes(self):
        # Near miss: a norm equal to the bound needs no
        # clipping, coefficient one is exact.
        rec = record()
        rec["windows"][1].update(
            grad_norm_before_clip=1.0,
            clip_coefficient=1.0,
            grad_norm_after_clip=1.0)
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(result["verdict"], "pass")

    def test_learning_rate_per_microbatch_fails(self):
        rec = record()
        # Schedule advanced by four microbatches
        # instead of one optimizer step.
        rec["windows"][1]["learning_rate"] = \
            0.002 * 45 / 50
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(kinds(result),
                         ["learning_rate_mismatch"])

    def test_no_warmup_and_warmup_done_pass(self):
        for warmup in (0, 10):
            spec = spec_for(warmup_steps=warmup)
            rec = build_gradient_accumulation(
                copy.deepcopy(spec))
            result = verify_gradient_accumulation(
                rec, **kw_for(spec))
            self.assertEqual(result["verdict"], "pass")
            self.assertAlmostEqual(
                rec["windows"][-1]["learning_rate"],
                0.002)

    def test_loss_mean_mismatch_fails(self):
        rec = record()
        rec["windows"][0]["microbatches"][0][
            "loss_mean"] *= 1.1
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("loss_mean_mismatch",
                      kinds(result))

    def test_scaled_loss_mismatch_fails(self):
        rec = record()
        rec["windows"][0]["microbatches"][0][
            "scaled_loss"] *= 0.5
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("scaled_loss_mismatch",
                      kinds(result))

    def test_weighted_loss_mismatch_fails(self):
        rec = record()
        rec["windows"][0]["weighted_loss"] *= 0.9
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("weighted_loss_mismatch",
                      kinds(result))

    def test_valid_tokens_out_of_range_fails(self):
        rec = record()
        rec["windows"][0]["microbatches"][0][
            "valid_tokens"] = 8 * 512 + 1
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("valid_tokens_out_of_range",
                      kinds(result))

    def test_sequences_mismatch_fails(self):
        rec = record()
        rec["windows"][0]["microbatches"][0][
            "sequences"] = 7
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("sequences_mismatch",
                      kinds(result))

    def test_microbatch_overlap_fails(self):
        rec = record()
        entry = rec["windows"][0]["microbatches"][1]
        entry["started_at"] = \
            rec["windows"][0]["microbatches"][0][
                "started_at"]
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("microbatch_time_overlap",
                      kinds(result))

    def test_duplicate_microbatch_id_fails(self):
        rec = record()
        rec["windows"][1]["microbatches"][0][
            "microbatch_id"] = 0
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("microbatch_id_mismatch",
                      kinds(result))

    def test_summary_mismatches_fail(self):
        for field, value in (
                ("window_count", 5),
                ("microbatch_count", 13),
                ("optimizer_steps", 14),
                ("total_valid_tokens", 40000),
                ("total_sequences", 100),
                ("partial_windows", 0),
                ("final_optimizer_step", 45),
                ("effective_batch_sequences", 8)):
            rec = record()
            rec[field] = value
            result = verify_gradient_accumulation(
                rec, **KW)
            self.assertIn("summary_mismatch",
                          kinds(result), field)
        rec = record()
        rec["mean_loss"] *= 0.9
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("summary_mismatch", kinds(result))

    def test_revision_mismatch_fails(self):
        rec = record()
        rec["model_revision"] = "model-v6"
        result = verify_gradient_accumulation(rec, **KW)
        self.assertIn("model_revision_mismatch",
                      kinds(result))

    def test_thin_evidence_is_unknown(self):
        for field in ("model_revision", "normalization",
                      "accumulation_steps", "windows",
                      "mean_loss",
                      "effective_batch_sequences"):
            rec = record()
            del rec[field]
            result = verify_gradient_accumulation(
                rec, **KW)
            self.assertEqual(result["verdict"],
                             "unknown", field)
            self.assertEqual(result["violations"], [])
            self.assertTrue(result["missing_evidence"])
        report = check_gradient_accumulation({}, **KW)
        self.assertEqual(report.verdict, Verdict.UNKNOWN)
        ok, bad = gradient_accumulation_ok({}, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["kind"],
                         "insufficient_evidence")

    def test_thin_nested_evidence_is_unknown(self):
        rec = record()
        del rec["windows"][0]["learning_rate"]
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        rec = record()
        del rec["windows"][1]["microbatches"][0][
            "weight"]
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_empty_windows_unknown(self):
        rec = record()
        rec["windows"] = []
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_non_dict_record_fails(self):
        result = verify_gradient_accumulation(
            [1, 2], **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("malformed_record", kinds(result))

    def test_bad_arguments_raise(self):
        for changes in (
                {"normalization": "sequence_mean"},
                {"accumulation_steps": 1},
                {"accumulation_steps": True},
                {"sequences_per_microbatch": 0},
                {"base_learning_rate": 0},
                {"warmup_steps": -1},
                {"max_grad_norm": -1.0},
                {"initial_optimizer_step": -1},
                {"model_revision": ""}):
            kw = dict(KW)
            kw.update(changes)
            with self.assertRaises(ValueError):
                verify_gradient_accumulation(
                    record(), **kw)

    def test_tolerance_allows_small_weight_shift(self):
        rec = record()
        rec["windows"][0]["microbatches"][0][
            "weight"] += 5e-7
        result = verify_gradient_accumulation(rec, **KW)
        self.assertEqual(result["verdict"], "pass")

    def test_stats_without_verdict_counts_violations(
            self):
        rec = record()
        rec["windows"][0]["microbatches"][0][
            "optimizer_stepped"] = True
        stats = gradient_accumulation_stats(rec, **KW)
        self.assertEqual(stats["violations"], 1)
        self.assertEqual(stats["windows"], 4)

    def test_report_names_every_violation(self):
        rec = record()
        rec["windows"][0]["microbatches"][0][
            "optimizer_stepped"] = True
        rec["windows"][1]["gradient_zeroed_before"] = \
            False
        report = check_gradient_accumulation(rec, **KW)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(
            report.counterexample["violation_count"], 2)

    def test_single_partial_window_passes(self):
        spec = spec_for(window_sizes=[2])
        rec = build_gradient_accumulation(
            copy.deepcopy(spec))
        result = verify_gradient_accumulation(
            rec, **kw_for(spec))
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(
            result["stats"]["partial_windows"], 1)

    def test_seeded_fault_eval(self):
        # 300 seeded synthetic runs: 2 to 6 accumulation
        # steps, 2 to 16 sequences per microbatch,
        # either stated normalization, warmup from none
        # to past the run, 1 to 4 full windows plus a
        # partial final window in half the runs, built
        # by the example builder. Clean records and a
        # norm exactly at the clip bound must pass 300
        # of 300; each seeded fault must be detected
        # 300 of 300 with its named kind. The losses,
        # norms, and times are synthetic, with no real
        # model, no real optimizer, and no GPU.
        rng = random.Random(20270102)
        clean = 0
        near_miss = 0
        detected = {"partial_scaled_by_full": 0,
                    "premature_step": 0,
                    "clipping_skipped": 0,
                    "not_zeroed": 0,
                    "rate_ahead": 0,
                    "mean_understated": 0,
                    "revision_mismatch": 0}
        for _ in range(300):
            steps = rng.randint(2, 6)
            sizes = [steps] * rng.randint(1, 4)
            if rng.random() < 0.5:
                sizes.append(rng.randint(1, steps - 1))
            spec = spec_for(
                normalization=rng.choice(
                    ["token_mean", "microbatch_mean"]),
                accumulation_steps=steps,
                sequences_per_microbatch=
                rng.randint(2, 16),
                max_sequence_length=rng.choice(
                    [128, 256, 512, 1024]),
                base_learning_rate=rng.choice(
                    [0.0005, 0.001, 0.002]),
                warmup_steps=rng.choice(
                    [0, 10, 50, 200]),
                max_grad_norm=rng.choice(
                    [0.5, 1.0, 2.0]),
                initial_optimizer_step=
                rng.randint(0, 100),
                window_sizes=sizes)
            kw = kw_for(spec)
            base = build_gradient_accumulation(
                copy.deepcopy(spec))
            if verify_gradient_accumulation(
                    base, **kw)["verdict"] == "pass":
                clean += 1

            def fault(mutate):
                rec = copy.deepcopy(base)
                mutate(rec)
                result = verify_gradient_accumulation(
                    rec, **kw)
                return result["verdict"] == "fail", \
                    kinds(result)

            def at_bound(rec):
                window = rec["windows"][-1]
                window.update(
                    grad_norm_before_clip=
                    spec["max_grad_norm"],
                    clip_coefficient=1.0,
                    grad_norm_after_clip=
                    spec["max_grad_norm"])

            rec = copy.deepcopy(base)
            at_bound(rec)
            if verify_gradient_accumulation(
                    rec, **kw)["verdict"] == "pass":
                near_miss += 1

            def partial_scaled_by_full(rec):
                window = rec["windows"][-1]
                factor = len(window["microbatches"]) \
                    / spec["accumulation_steps"]
                if factor == 1.0:
                    factor = (spec["accumulation_steps"]
                              - 1) \
                        / spec["accumulation_steps"]
                for entry in window["microbatches"]:
                    entry["weight"] *= factor
                    entry["scaled_loss"] *= factor

            def premature_step(rec):
                rec["windows"][0]["microbatches"][0][
                    "optimizer_stepped"] = True

            def clipping_skipped(rec):
                window = rec["windows"][0]
                window["grad_norm_before_clip"] = \
                    spec["max_grad_norm"] * 2
                window["clip_coefficient"] = 1.0
                window["grad_norm_after_clip"] = \
                    spec["max_grad_norm"] * 2

            def not_zeroed(rec):
                rec["windows"][-1][
                    "gradient_zeroed_before"] = False

            def rate_ahead(rec):
                rec["windows"][-1]["learning_rate"] *= 1.5

            def mean_understated(rec):
                rec["mean_loss"] *= 0.9

            def revision_mismatch(rec):
                rec["model_revision"] += "-other"

            for name, mutate, kind in (
                    ("partial_scaled_by_full",
                     partial_scaled_by_full,
                     "microbatch_weight_mismatch"),
                    ("premature_step", premature_step,
                     "premature_optimizer_step"),
                    ("clipping_skipped",
                     clipping_skipped,
                     "clip_coefficient_mismatch"),
                    ("not_zeroed", not_zeroed,
                     "gradients_not_zeroed"),
                    ("rate_ahead", rate_ahead,
                     "learning_rate_mismatch"),
                    ("mean_understated",
                     mean_understated,
                     "summary_mismatch"),
                    ("revision_mismatch",
                     revision_mismatch,
                     "model_revision_mismatch")):
                failed, found = fault(mutate)
                if failed and kind in found:
                    detected[name] += 1
        self.assertEqual(clean, 300)
        self.assertEqual(near_miss, 300)
        self.assertEqual(detected,
                         {name: 300 for name in detected})


if __name__ == "__main__":
    unittest.main()
