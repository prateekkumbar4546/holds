"""Mixture of experts routing contracts: assignments are
the top k experts by router probability, gate weights
renormalize the selected mass to 1, capacity per expert
recomputes from the capacity factor, admission runs in
token order until each expert buffer fills, expert loads
and the auxiliary load balancing loss recompute from the
assignments, and thin evidence is unknown, not a pass."""
import copy
import random
import unittest

from holds import (Verdict, check_moe_routing,
                   moe_routing_contract, moe_routing_ok,
                   moe_routing_stats, verify_moe_routing)
from dataframe_contracts import (MOE_CAPACITY_FACTOR,
                                 MOE_MODEL_REVISION,
                                 MOE_NUM_EXPERTS, MOE_SPEC,
                                 MOE_TOKENIZER_REVISION,
                                 MOE_TOP_K, route_moe_tokens)

KW = dict(model_revision=MOE_MODEL_REVISION,
          tokenizer_revision=MOE_TOKENIZER_REVISION,
          num_experts=MOE_NUM_EXPERTS,
          top_k=MOE_TOP_K,
          capacity_factor=MOE_CAPACITY_FACTOR)


def record():
    return route_moe_tokens(copy.deepcopy(MOE_SPEC))


def kinds(result):
    return [v["kind"] for v in result["violations"]]


class TestMoeRouting(unittest.TestCase):
    def test_clean_batch_passes_and_reports(self):
        result = verify_moe_routing(record(), **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["violations"], [])
        self.assertEqual(result["missing_evidence"], [])
        stats = result["stats"]
        self.assertEqual(stats["tokens"], 8)
        self.assertEqual(stats["capacity_per_expert"], 4)
        self.assertEqual(stats["assignments"], 16)
        self.assertEqual(stats["admitted_assignments"], 14)
        self.assertEqual(stats["dropped_assignments"], 2)
        self.assertEqual(stats["drop_rate"], 0.125)
        self.assertEqual(stats["expert_loads"], [4, 4, 4, 2])
        self.assertEqual(stats["assigned_counts"],
                         [5, 5, 4, 2])
        self.assertEqual(stats["max_load"], 4)
        self.assertEqual(stats["mean_load"], 3.5)
        self.assertAlmostEqual(stats["load_imbalance"],
                               4 / 3.5)
        self.assertEqual(stats["utilization"], 0.875)
        self.assertAlmostEqual(stats["aux_loss"],
                               1.0309375)
        report = check_moe_routing(record(), **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 8)
        self.assertTrue(any("drop_rate=0.125" in note
                            for note in report.notes))
        ok, bad = moe_routing_ok(record(), **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_contract_factory(self):
        contract = moe_routing_contract(**KW)
        self.assertTrue(contract.requires(MOE_SPEC))
        self.assertFalse(contract.requires({"tokens": []}))
        self.assertTrue(contract.ensures(MOE_SPEC,
                                         record()))
        broken = record()
        broken["expert_loads"][0] = 5
        self.assertFalse(contract.ensures(MOE_SPEC,
                                          broken))

    def test_routing_outside_top_k_fails(self):
        rec = record()
        # Expert 3 carries 0.08 for tok-0, below the
        # selected expert 1 at 0.25.
        rec["tokens"][0]["assignments"][1]["expert"] = 3
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("not_top_k", kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"] == "not_top_k"][0]
        self.assertEqual(named["best_unselected_expert"], 1)
        self.assertEqual(named["worst_selected_expert"], 3)

    def test_tie_at_boundary_passes_either_way(self):
        rec = record()
        # tok-3 ties experts 1 and 2 at 0.15 for the
        # second slot; selecting expert 2 instead still
        # states a top two. Slots, the dropped assignment,
        # and the auxiliary loss are restated to match:
        # expert 1 now admits tok-5, and expert 2 fills
        # before tok-7.
        rec["tokens"][3]["assignments"][1] = {
            "expert": 2, "weight": 0.2,
            "admitted": True, "slot": 1}
        rec["tokens"][5]["assignments"] = [
            {"expert": 2,
             "weight": rec["tokens"][5]
             ["assignments"][0]["weight"],
             "admitted": True, "slot": 2},
            {"expert": 1,
             "weight": rec["tokens"][5]
             ["assignments"][1]["weight"],
             "admitted": True, "slot": 3}]
        rec["tokens"][4]["assignments"][1]["slot"] = 2
        rec["tokens"][6]["assignments"][1]["slot"] = 3
        rec["tokens"][7]["assignments"][1]["admitted"] = \
            False
        rec["tokens"][7]["assignments"][1]["slot"] = None
        rec["aux_loss"] = 1.0346875
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["stats"]["assigned_counts"],
                         [5, 4, 5, 2])

    def test_assignment_order_mismatch_fails(self):
        rec = record()
        assignments = rec["tokens"][0]["assignments"]
        assignments.reverse()
        result = verify_moe_routing(rec, **KW)
        self.assertIn("assignment_order_mismatch",
                      kinds(result))

    def test_unrenormalized_gate_weights_fail(self):
        rec = record()
        for token in rec["tokens"]:
            for assignment in token["assignments"]:
                assignment["weight"] = token[
                    "router_probs"][assignment["expert"]]
        result = verify_moe_routing(rec, **KW)
        self.assertIn("gate_weight_mismatch",
                      kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"] == "gate_weight_mismatch"]
        self.assertEqual(len(named), 16)

    def test_gate_weight_perturbed_fails(self):
        rec = record()
        rec["tokens"][0]["assignments"][0]["weight"] += 0.01
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["gate_weight_mismatch"])
        self.assertAlmostEqual(
            result["violations"][0]["expected_weight"],
            0.6875)

    def test_admitting_past_capacity_fails(self):
        rec = record()
        # tok-4 to expert 0 is the fifth assignment to a
        # buffer of four.
        assignment = rec["tokens"][4]["assignments"][0]
        assignment["admitted"] = True
        assignment["slot"] = 4
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["capacity_admission_mismatch"])
        named = result["violations"][0]
        self.assertEqual(named["expert"], 0)
        self.assertEqual(named["admitted_before"], 4)
        self.assertEqual(named["capacity_per_expert"], 4)

    def test_dropping_with_room_fails(self):
        rec = record()
        assignment = rec["tokens"][6]["assignments"][0]
        assignment["admitted"] = False
        assignment["slot"] = None
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["capacity_admission_mismatch"])
        self.assertTrue(
            result["violations"][0]["expected_admitted"])

    def test_slot_mismatch_fails(self):
        rec = record()
        rec["tokens"][1]["assignments"][0]["slot"] = 3
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result), ["slot_mismatch"])
        self.assertEqual(
            result["violations"][0]["expected_slot"], 1)

    def test_dropped_assignment_with_slot_fails(self):
        rec = record()
        rec["tokens"][4]["assignments"][0]["slot"] = 4
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["dropped_assignment_has_slot"])

    def test_capacity_mismatch_fails(self):
        rec = record()
        rec["capacity_per_expert"] = 5
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["capacity_mismatch"])
        self.assertEqual(
            result["violations"][0]["expected_capacity"],
            4)

    def test_capacity_factor_rounds_up(self):
        # 1.25 times 8 tokens times top 2 over 4 experts
        # is exactly 5; 1.1 gives 4.4, rounded up to 5.
        for factor in (1.25, 1.1):
            spec = copy.deepcopy(MOE_SPEC)
            spec["capacity_factor"] = factor
            rec = route_moe_tokens(spec)
            self.assertEqual(rec["capacity_per_expert"], 5)
            result = verify_moe_routing(
                rec, **{**KW, "capacity_factor": factor})
            self.assertEqual(result["verdict"], "pass")
            self.assertEqual(
                result["stats"]["dropped_assignments"], 0)

    def test_expert_load_mismatch_fails(self):
        rec = record()
        rec["expert_loads"] = [5, 4, 4, 2]
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["expert_load_mismatch"])
        self.assertEqual(
            result["violations"][0]
            ["expected_expert_loads"], [4, 4, 4, 2])

    def test_admitted_count_mismatch_fails(self):
        rec = record()
        rec["admitted_assignments"] = 16
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(
            kinds(result),
            ["admitted_assignment_count_mismatch"])

    def test_dropped_count_mismatch_fails(self):
        rec = record()
        rec["dropped_assignments"] = 0
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(
            kinds(result),
            ["dropped_assignment_count_mismatch"])

    def test_aux_loss_mismatch_fails(self):
        rec = record()
        rec["aux_loss"] = 1.0
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["aux_loss_mismatch"])
        self.assertAlmostEqual(
            result["violations"][0]["expected_aux_loss"],
            1.0309375)

    def test_model_revision_mismatch_fails(self):
        rec = record()
        rec["model_revision"] = "model-v8"
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["model_revision_mismatch"])

    def test_tokenizer_revision_mismatch_fails(self):
        rec = record()
        rec["tokenizer_revision"] = "tok-v4"
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["tokenizer_revision_mismatch"])

    def test_num_experts_mismatch_fails(self):
        rec = record()
        rec["num_experts"] = 8
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["num_experts_mismatch"])

    def test_top_k_mismatch_fails(self):
        rec = record()
        rec["top_k"] = 1
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["top_k_mismatch"])

    def test_capacity_factor_mismatch_fails(self):
        rec = record()
        rec["capacity_factor"] = 1.25
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["capacity_factor_mismatch"])

    def test_router_probs_not_normalized_fails(self):
        rec = record()
        rec["tokens"][0]["router_probs"] = \
            [0.55, 0.25, 0.12, 0.18]
        result = verify_moe_routing(rec, **KW)
        self.assertIn("router_probs_not_normalized",
                      kinds(result))

    def test_router_probs_wrong_length_fails(self):
        rec = record()
        rec["tokens"][0]["router_probs"] = [0.6, 0.4]
        result = verify_moe_routing(rec, **KW)
        self.assertIn("malformed_router_probs",
                      kinds(result))

    def test_bool_router_prob_fails(self):
        rec = record()
        rec["tokens"][0]["router_probs"][0] = True
        result = verify_moe_routing(rec, **KW)
        self.assertIn("malformed_router_probs",
                      kinds(result))

    def test_negative_router_prob_fails(self):
        rec = record()
        rec["tokens"][0]["router_probs"] = \
            [0.65, 0.25, 0.12, -0.02]
        result = verify_moe_routing(rec, **KW)
        self.assertIn("malformed_router_probs",
                      kinds(result))

    def test_assignment_count_mismatch_fails(self):
        rec = record()
        rec["tokens"][0]["assignments"] = \
            rec["tokens"][0]["assignments"][:1]
        result = verify_moe_routing(rec, **KW)
        self.assertIn("assignment_count_mismatch",
                      kinds(result))

    def test_duplicate_expert_assignment_fails(self):
        rec = record()
        rec["tokens"][0]["assignments"][1]["expert"] = 0
        result = verify_moe_routing(rec, **KW)
        self.assertIn("duplicate_expert_assignment",
                      kinds(result))

    def test_expert_out_of_range_fails(self):
        rec = record()
        rec["tokens"][0]["assignments"][1]["expert"] = 4
        result = verify_moe_routing(rec, **KW)
        self.assertIn("expert_out_of_range", kinds(result))

    def test_bool_expert_fails(self):
        rec = record()
        rec["tokens"][0]["assignments"][1]["expert"] = True
        result = verify_moe_routing(rec, **KW)
        self.assertIn("malformed_assignment", kinds(result))

    def test_duplicate_token_id_fails(self):
        rec = record()
        rec["tokens"][1]["token_id"] = "tok-0"
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(kinds(result),
                         ["duplicate_token_id"])

    def test_int_token_ids_pass(self):
        spec = copy.deepcopy(MOE_SPEC)
        for index, token in enumerate(spec["tokens"]):
            token["token_id"] = index
        rec = route_moe_tokens(spec)
        self.assertEqual(
            verify_moe_routing(rec, **KW)["verdict"],
            "pass")

    def test_top_one_routing_passes(self):
        spec = copy.deepcopy(MOE_SPEC)
        spec["top_k"] = 1
        rec = route_moe_tokens(spec)
        result = verify_moe_routing(
            rec, **{**KW, "top_k": 1})
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(
            result["stats"]["capacity_per_expert"], 2)
        for token in rec["tokens"]:
            self.assertEqual(
                token["assignments"][0]["weight"], 1.0)

    def test_missing_model_revision_unknown(self):
        rec = record()
        del rec["model_revision"]
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        self.assertTrue(any("model_revision" in item
                            for item in
                            result["missing_evidence"]))

    def test_missing_capacity_unknown(self):
        rec = record()
        del rec["capacity_per_expert"]
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_expert_loads_unknown(self):
        rec = record()
        del rec["expert_loads"]
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_aux_loss_unknown(self):
        rec = record()
        del rec["aux_loss"]
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_router_probs_unknown(self):
        rec = record()
        del rec["tokens"][0]["router_probs"]
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_assignments_unknown(self):
        rec = record()
        del rec["tokens"][0]["assignments"]
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_weight_unknown(self):
        rec = record()
        del rec["tokens"][0]["assignments"][0]["weight"]
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        self.assertEqual(result["violations"], [])

    def test_missing_admitted_flag_unknown(self):
        rec = record()
        del rec["tokens"][0]["assignments"][0]["admitted"]
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_slot_unknown(self):
        rec = record()
        del rec["tokens"][4]["assignments"][0]["slot"]
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_empty_record_unknown_not_pass(self):
        rec = {"model_revision": MOE_MODEL_REVISION,
               "tokenizer_revision":
                   MOE_TOKENIZER_REVISION,
               "num_experts": MOE_NUM_EXPERTS,
               "top_k": MOE_TOP_K,
               "capacity_factor": MOE_CAPACITY_FACTOR}
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        ok, bad = moe_routing_ok(rec, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["kind"],
                         "insufficient_evidence")
        report = check_moe_routing(rec, **KW)
        self.assertEqual(report.verdict, Verdict.UNKNOWN)

    def test_empty_tokens_unknown_not_pass(self):
        rec = record()
        rec["tokens"] = []
        result = verify_moe_routing(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_non_dict_record_fails(self):
        result = verify_moe_routing([1, 2], **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(kinds(result),
                         ["malformed_record"])

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            verify_moe_routing(record(),
                               **{**KW, "num_experts": 1})
        with self.assertRaises(ValueError):
            verify_moe_routing(record(),
                               **{**KW, "top_k": 5})
        with self.assertRaises(ValueError):
            verify_moe_routing(record(),
                               **{**KW, "top_k": 0})
        with self.assertRaises(ValueError):
            verify_moe_routing(
                record(), **{**KW, "capacity_factor": 0})
        with self.assertRaises(ValueError):
            verify_moe_routing(
                record(), **{**KW, "model_revision": ""})
        with self.assertRaises(ValueError):
            moe_routing_contract(
                **{**KW, "capacity_factor": True})

    def test_stats_without_verdict_counts_violations(self):
        rec = record()
        rec["expert_loads"][0] = 9
        stats = moe_routing_stats(rec, **KW)
        self.assertEqual(stats["violations"], 1)
        self.assertEqual(stats["tokens"], 8)
        self.assertEqual(stats["expert_loads"],
                         [4, 4, 4, 2])

    def test_report_names_every_violation(self):
        rec = record()
        rec["expert_loads"][0] = 9
        rec["model_revision"] = "model-v8"
        report = check_moe_routing(rec, **KW)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(
            report.counterexample["violation_count"], 2)
        self.assertEqual(
            len(report.counterexample["violations"]), 2)
        self.assertTrue(any("actually produced" in note
                            for note in report.notes))

    def test_seeded_fault_eval(self):
        # 300 seeded synthetic batches: random router
        # probabilities over 4 or 8 experts, top 1 or 2,
        # routed by the example router. Clean batches must
        # pass 300 of 300; each seeded fault must be
        # detected 300 of 300. The probabilities are
        # synthetic, with no real model and no GPU.
        rng = random.Random(20270101)
        clean = 0
        detected = {"weight_perturbed": 0,
                    "wrong_expert": 0,
                    "load_drift": 0,
                    "capacity_overstated": 0,
                    "aux_loss_wrong": 0,
                    "revision_mismatch": 0}
        for _ in range(300):
            num_experts = rng.choice([4, 8])
            top_k = rng.choice([1, 2])
            capacity_factor = rng.choice([0.75, 1.0, 1.25])
            tokens = []
            for index in range(rng.randint(4, 24)):
                weights = [rng.random() + 0.01
                           for _ in range(num_experts)]
                total = sum(weights)
                tokens.append({
                    "token_id": f"tok-{index}",
                    "router_probs": [weight / total
                                     for weight
                                     in weights]})
            spec = {
                "model_revision": MOE_MODEL_REVISION,
                "tokenizer_revision":
                    MOE_TOKENIZER_REVISION,
                "num_experts": num_experts,
                "top_k": top_k,
                "capacity_factor": capacity_factor,
                "tokens": tokens,
            }
            kw = dict(KW, num_experts=num_experts,
                      top_k=top_k,
                      capacity_factor=capacity_factor)
            base = route_moe_tokens(copy.deepcopy(spec))
            if verify_moe_routing(base, **kw)["verdict"] \
                    == "pass":
                clean += 1

            def fault(mutate):
                rec = copy.deepcopy(base)
                mutate(rec)
                return verify_moe_routing(
                    rec, **kw)["verdict"] == "fail"

            def weight_perturbed(rec):
                first = rec["tokens"][0]["assignments"][0]
                first["weight"] = min(
                    1.0, first["weight"] + 0.01) \
                    if first["weight"] < 0.99 \
                    else first["weight"] - 0.01

            def wrong_expert(rec):
                token = rec["tokens"][0]
                selected = {item["expert"] for item
                            in token["assignments"]}
                unselected = [expert for expert
                              in range(num_experts)
                              if expert not in selected]
                token["assignments"][-1]["expert"] = min(
                    unselected,
                    key=lambda expert:
                    token["router_probs"][expert])

            def load_drift(rec):
                rec["expert_loads"][0] += 1

            def capacity_overstated(rec):
                rec["capacity_per_expert"] += 1

            def aux_loss_wrong(rec):
                rec["aux_loss"] += 0.05

            def revision_mismatch(rec):
                rec["model_revision"] += "-other"

            for name, mutate in (
                    ("weight_perturbed",
                     weight_perturbed),
                    ("wrong_expert", wrong_expert),
                    ("load_drift", load_drift),
                    ("capacity_overstated",
                     capacity_overstated),
                    ("aux_loss_wrong", aux_loss_wrong),
                    ("revision_mismatch",
                     revision_mismatch)):
                if fault(mutate):
                    detected[name] += 1
        self.assertEqual(clean, 300)
        self.assertEqual(detected,
                         {name: 300 for name in detected})


if __name__ == "__main__":
    unittest.main()
