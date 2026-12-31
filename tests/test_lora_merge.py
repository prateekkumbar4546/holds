"""LoRA adapter merge contracts: the merged weight is
base plus alpha over rank times B at A, pinned to the
stated base model and tokenizer revisions, rank, alpha,
scaling, target modules, dtype, and device, unmerging
restores the base, the adapter is not still active after
the merge, and thin evidence is unknown, not a pass."""
import copy
import random
import unittest

from holds import (ContractViolation, Verdict, check,
                   check_lora_merge, lora_merge_contract,
                   lora_merge_ok, lora_merge_stats,
                   verify_lora_merge)
from dataframe_contracts import (LORA_ALPHA,
                                 LORA_BASE_REVISION,
                                 LORA_DEVICE, LORA_DTYPE,
                                 LORA_RANK, LORA_SPEC,
                                 LORA_TARGET_MODULES,
                                 LORA_TOKENIZER_REVISION,
                                 merge_lora_adapter)

KW = dict(base_model_revision=LORA_BASE_REVISION,
          tokenizer_revision=LORA_TOKENIZER_REVISION,
          rank=LORA_RANK, alpha=LORA_ALPHA,
          target_modules=LORA_TARGET_MODULES,
          dtype=LORA_DTYPE, device=LORA_DEVICE)


def record():
    return merge_lora_adapter(copy.deepcopy(LORA_SPEC))


def kinds(result):
    return [v["kind"] for v in result["violations"]]


class TestLoraMerge(unittest.TestCase):
    def test_clean_merge_passes_and_reports(self):
        result = verify_lora_merge(record(), **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["violations"], [])
        self.assertEqual(result["missing_evidence"], [])
        report = check_lora_merge(record(), **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 2)
        self.assertTrue(any("scaling=2.0" in note
                            for note in report.notes))
        ok, bad = lora_merge_ok(record(), **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_wrong_scaling_fails(self):
        # Merging with alpha instead of alpha over rank
        # doubles the update at rank 2.
        rec = record()
        for entry in rec["modules"]:
            for i, row in enumerate(entry["merged"]):
                for j in range(len(row)):
                    update = row[j] - entry["base"][i][j]
                    row[j] = entry["base"][i][j] \
                        + 2 * update
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(kinds(result),
                         ["merged_weight_mismatch",
                          "merged_weight_mismatch"])
        named = result["violations"][0]
        self.assertEqual(named["module"], "q_proj")
        self.assertGreater(named["error"], 1e-6)
        # Stating the wrong scaling fails on its own,
        # even with the weights merged correctly.
        rec = record()
        rec["scaling"] = 4.0
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(kinds(result),
                         ["scaling_mismatch"])
        self.assertEqual(
            result["violations"][0]["expected_scaling"],
            2.0)

    def test_merged_weight_within_tolerance_passes(self):
        rec = record()
        rec["modules"][0]["merged"][0][0] += 5e-7
        self.assertEqual(
            verify_lora_merge(rec, **KW)["verdict"],
            "pass")
        rec["modules"][0]["merged"][0][0] += 1e-3
        self.assertEqual(
            verify_lora_merge(rec, **KW)["verdict"],
            "fail")

    def test_revision_pinning(self):
        rec = record()
        rec["base_model_revision"] = "base-v8"
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(kinds(result),
                         ["base_revision_mismatch"])
        rec = record()
        rec["tokenizer_revision"] = "tok-v2"
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(kinds(result),
                         ["tokenizer_revision_mismatch"])

    def test_rank_alpha_and_target_modules_stated(self):
        rec = record()
        rec["rank"] = 4
        self.assertIn("rank_mismatch",
                      kinds(verify_lora_merge(rec, **KW)))
        rec = record()
        rec["alpha"] = 8
        self.assertIn("alpha_mismatch",
                      kinds(verify_lora_merge(rec, **KW)))
        rec = record()
        rec["target_modules"] = ["q_proj"]
        self.assertIn(
            "target_modules_mismatch",
            kinds(verify_lora_merge(rec, **KW)))

    def test_adapter_shapes_carry_the_rank(self):
        rec = record()
        rec["modules"][0]["lora_a"] = \
            rec["modules"][0]["lora_a"][:1]
        result = verify_lora_merge(rec, **KW)
        self.assertIn("rank_mismatch", kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"] == "rank_mismatch"][0]
        self.assertEqual(named["module"], "q_proj")
        self.assertEqual(named["lora_a_shape"], "1x2")

    def test_missing_and_unexpected_modules(self):
        rec = record()
        rec["modules"] = rec["modules"][:1]
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(kinds(result),
                         ["missing_target_module"])
        self.assertEqual(result["violations"][0]
                         ["module"], "v_proj")
        rec = record()
        extra = copy.deepcopy(rec["modules"][0])
        extra["name"] = "o_proj"
        rec["modules"].append(extra)
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(kinds(result),
                         ["unexpected_module"])
        rec = record()
        rec["modules"].append(
            copy.deepcopy(rec["modules"][0]))
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(kinds(result),
                         ["duplicate_module"])

    def test_unmerge_restores_base(self):
        rec = record()
        rec["modules"][1]["unmerged"] = copy.deepcopy(
            rec["modules"][1]["merged"])
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(kinds(result),
                         ["unmerge_mismatch"])
        self.assertEqual(result["violations"][0]
                         ["module"], "v_proj")

    def test_adapter_still_active_double_counts(self):
        rec = record()
        rec["adapter_active"] = True
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(kinds(result),
                         ["adapter_still_active"])
        rec = record()
        rec["merged"] = False
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(kinds(result), ["not_merged"])

    def test_dtype_and_device_stated(self):
        rec = record()
        rec["dtype"] = "bfloat16"
        self.assertEqual(
            kinds(verify_lora_merge(rec, **KW)),
            ["dtype_mismatch"])
        rec = record()
        rec["device"] = "cuda:0"
        self.assertEqual(
            kinds(verify_lora_merge(rec, **KW)),
            ["device_mismatch"])
        rec = record()
        rec["modules"][0]["dtype"] = "float16"
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(kinds(result),
                         ["dtype_mismatch"])
        self.assertEqual(result["violations"][0]
                         ["module"], "q_proj")

    def test_thin_evidence_is_unknown_not_pass(self):
        cases = []
        for field in ("base_model_revision",
                      "tokenizer_revision", "rank",
                      "alpha", "scaling",
                      "target_modules", "dtype",
                      "device", "merged",
                      "adapter_active", "modules"):
            rec = record()
            del rec[field]
            cases.append(rec)
        rec = record()
        rec["modules"] = []
        cases.append(rec)
        rec = record()
        del rec["modules"][0]["unmerged"]
        cases.append(rec)
        rec = record()
        del rec["modules"][0]["merged"]
        cases.append(rec)
        for thin in cases:
            result = verify_lora_merge(thin, **KW)
            self.assertEqual(result["verdict"],
                             "unknown", msg=repr(thin))
            self.assertTrue(result["missing_evidence"])
            self.assertEqual(result["violations"], [])
            report = check_lora_merge(thin, **KW)
            self.assertEqual(report.verdict,
                             Verdict.UNKNOWN)
            ok, bad = lora_merge_ok(thin, **KW)
            self.assertFalse(ok)
            self.assertEqual(bad["kind"],
                             "insufficient_evidence")

    def test_every_violation_is_named(self):
        rec = record()
        rec["base_model_revision"] = "base-v8"
        rec["adapter_active"] = True
        rec["modules"][0]["unmerged"][0][0] += 1.0
        result = verify_lora_merge(rec, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(
            sorted(kinds(result)),
            ["adapter_still_active",
             "base_revision_mismatch",
             "unmerge_mismatch"])
        ok, bad = lora_merge_ok(rec, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["violation_count"], 3)
        self.assertEqual(len(bad["violations"]), 3)

    def test_malformed_records_fail_named(self):
        cases = [
            ([], "malformed_record"),
            ({"modules": "q_proj"}, "malformed_record"),
        ]
        for bad_rec, kind in cases:
            result = verify_lora_merge(bad_rec, **KW)
            self.assertEqual(result["verdict"], "fail",
                             msg=repr(bad_rec))
            self.assertIn(kind, kinds(result))
        for mutate in (
                lambda rec: rec["modules"][0].update(
                    base=[[1.0, True], [0.0, 2.0]]),
                lambda rec: rec["modules"][0].update(
                    merged=[[1.0], [0.0, 2.0]]),
                lambda rec: rec["modules"][0].update(
                    lora_b=[[float("nan"), 0.0],
                            [0.5, -1.0]]),
                lambda rec: rec["modules"][0].update(
                    name=None)):
            rec = record()
            mutate(rec)
            result = verify_lora_merge(rec, **KW)
            self.assertEqual(result["verdict"], "fail")
            self.assertTrue(
                any(kind.startswith("malformed")
                    for kind in kinds(result)),
                msg=repr(result["violations"]))

    def test_shape_mismatch_fails_named(self):
        rec = record()
        rec["modules"][0]["merged"] = \
            rec["modules"][0]["merged"][:1]
        result = verify_lora_merge(rec, **KW)
        self.assertIn("shape_mismatch", kinds(result))

    def test_bad_arguments_raise(self):
        good = record()
        for overrides in (
                dict(base_model_revision=""),
                dict(tokenizer_revision=None),
                dict(rank=0),
                dict(rank=True),
                dict(rank=2.5),
                dict(alpha=0),
                dict(alpha=float("inf")),
                dict(target_modules=[]),
                dict(target_modules=["q_proj", "q_proj"]),
                dict(target_modules="q_proj"),
                dict(dtype=""),
                dict(device=None),
                dict(tolerance=-1e-9),
                dict(tolerance=float("nan"))):
            call = dict(KW)
            call.update(overrides)
            with self.assertRaises(ValueError,
                                   msg=repr(overrides)):
                verify_lora_merge(good, **call)

    def test_stats_without_verdict(self):
        stats = lora_merge_stats(record(), **KW)
        self.assertNotIn("verdict", stats)
        self.assertEqual(stats["modules"], 2)
        self.assertEqual(stats["target_modules"], 2)
        self.assertEqual(stats["rank"], 2)
        self.assertEqual(stats["scaling"], 2.0)
        self.assertEqual(stats["base_parameters"], 8)
        self.assertEqual(stats["adapter_parameters"], 16)
        self.assertEqual(stats["merged_parameters"], 8)
        self.assertEqual(stats["max_merge_error"], 0.0)
        self.assertEqual(stats["max_unmerge_error"], 0.0)
        self.assertEqual(stats["violations"], 0)

    def test_contract_and_check(self):
        contract = lora_merge_contract(
            LORA_BASE_REVISION, LORA_TOKENIZER_REVISION,
            LORA_RANK, LORA_ALPHA, LORA_TARGET_MODULES,
            LORA_DTYPE, LORA_DEVICE)

        def gen(rng):
            return copy.deepcopy(LORA_SPEC)

        report = check(merge_lora_adapter, [gen],
                       cases=20, seed=5,
                       contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)

        def still_active(spec):
            out = merge_lora_adapter(spec)
            out["adapter_active"] = True
            return out

        report = check(still_active, [gen], cases=20,
                       seed=5, contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertFalse(contract.requires({}))
        self.assertFalse(contract.requires(
            {"modules": []}))
        # Rewriting a base weight before merging breaks
        # the example conservation half.
        rewritten = copy.deepcopy(LORA_SPEC)
        rewritten["modules"][0]["base"][0][0] = 9.0
        # The merge itself is consistent with the
        # rewritten base, so only a spec whose stated
        # metadata disagrees with the contract fails.
        rewritten["base_model_revision"] = "base-v8"
        with self.assertRaises(ContractViolation):
            merge_lora_adapter(rewritten)

    def test_seeded_eval(self):
        # 300 seeded synthetic adapters: random small
        # matrices, no real model and no GPU. Clean
        # merges pass with near misses mixed in (merged
        # weights rounded inside the tolerance, alpha
        # equal to rank so scaling is 1, rank 1). Six
        # planted faults are each counted only where
        # the faulty record differs from the clean one.
        rng = random.Random(20261231)
        clean_pass = 0
        detected = {"wrong_scaling": 0,
                    "adapter_still_active": 0,
                    "unmerge_mismatch": 0,
                    "revision_mismatch": 0,
                    "merged_weight_perturbed": 0,
                    "dtype_mismatch": 0}
        differing = dict.fromkeys(detected, 0)
        for _ in range(300):
            rank = rng.randint(1, 4)
            alpha = rng.choice([1, 2, 4, 8, 16, rank])
            scaling = alpha / rank
            names = rng.sample(
                ["q_proj", "v_proj", "k_proj", "o_proj",
                 "gate_proj", "up_proj"],
                rng.randint(1, 3))
            modules = []
            for name in names:
                rows = rng.randint(1, 4)
                cols = rng.randint(1, 4)

                def matrix(r, c):
                    return [[round(rng.uniform(-1, 1), 4)
                             for _ in range(c)]
                            for _ in range(r)]

                base = matrix(rows, cols)
                lora_a = matrix(rank, cols)
                lora_b = matrix(rows, rank)
                merged = [
                    [base[i][j] + scaling * sum(
                        lora_b[i][k] * lora_a[k][j]
                        for k in range(rank))
                     for j in range(cols)]
                    for i in range(rows)]
                if rng.random() < 0.5:
                    merged = [[round(cell, 6)
                               for cell in row]
                              for row in merged]
                modules.append({
                    "name": name, "base": base,
                    "lora_a": lora_a, "lora_b": lora_b,
                    "merged": merged,
                    "unmerged": copy.deepcopy(base)})
            dtype = rng.choice(["float32", "bfloat16"])
            device = rng.choice(["cpu", "cuda:0"])
            rec = {
                "base_model_revision": "base-v7",
                "tokenizer_revision": "tok-v3",
                "rank": rank, "alpha": alpha,
                "scaling": scaling,
                "target_modules": list(names),
                "dtype": dtype, "device": device,
                "merged": True, "adapter_active": False,
                "modules": modules}
            call = dict(
                base_model_revision="base-v7",
                tokenizer_revision="tok-v3", rank=rank,
                alpha=alpha, target_modules=names,
                dtype=dtype, device=device,
                tolerance=1e-5)
            clean = verify_lora_merge(rec, **call)
            if clean["verdict"] == "pass":
                clean_pass += 1

            faults = {}
            bad = copy.deepcopy(rec)
            for entry in bad["modules"]:
                for i, row in enumerate(entry["merged"]):
                    for j in range(len(row)):
                        update = row[j] \
                            - entry["base"][i][j]
                        row[j] = entry["base"][i][j] \
                            + 2 * update
            faults["wrong_scaling"] = bad
            bad = copy.deepcopy(rec)
            bad["adapter_active"] = True
            faults["adapter_still_active"] = bad
            bad = copy.deepcopy(rec)
            bad["modules"][0]["unmerged"] = \
                copy.deepcopy(bad["modules"][0]
                              ["merged"])
            faults["unmerge_mismatch"] = bad
            bad = copy.deepcopy(rec)
            bad["base_model_revision"] = "base-v8"
            faults["revision_mismatch"] = bad
            bad = copy.deepcopy(rec)
            bad["modules"][0]["merged"][0][0] += 0.01
            faults["merged_weight_perturbed"] = bad
            bad = copy.deepcopy(rec)
            bad["dtype"] = "float16" \
                if dtype != "float16" else "float32"
            faults["dtype_mismatch"] = bad
            for name, bad in faults.items():
                if bad != rec:
                    differing[name] += 1
                    result = verify_lora_merge(
                        bad, **call)
                    if result["verdict"] == "fail":
                        detected[name] += 1
        self.assertEqual(clean_pass, 300)
        for name in detected:
            self.assertEqual(detected[name],
                             differing[name], msg=name)
            self.assertEqual(differing[name], 300,
                             msg=name)


if __name__ == "__main__":
    unittest.main()
