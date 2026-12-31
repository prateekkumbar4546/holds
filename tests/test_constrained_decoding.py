"""Constrained decoding (grammar mask) contracts: the
mask runs before sampling, temperature and top-p after
the mask, the mask version is pinned to the schema
version, the mask is recomputed per state, no reachable
state dead-ends or traps generation away from EOS inside
the token budget, forced tokens are counted honestly,
and thin evidence is unknown, not a pass."""
import copy
import math
import random
import unittest

from holds import (ContractViolation, Verdict, check,
                   check_constrained_decoding,
                   constrained_decoding_contract,
                   constrained_decoding_ok,
                   constrained_decoding_stats,
                   verify_constrained_decoding)
from dataframe_contracts import (JSON_MAX_TOKENS,
                                 JSON_SCHEMA_VERSION,
                                 JSON_STEPS,
                                 JSON_TRANSITIONS,
                                 apply_grammar_mask)

KW = dict(transitions=JSON_TRANSITIONS)


def trace():
    return apply_grammar_mask(
        [dict(row) for row in JSON_STEPS])


def kinds(result):
    return [v["kind"] for v in result["violations"]]


class TestConstrainedDecoding(unittest.TestCase):
    def test_clean_trace_passes_and_reports(self):
        result = verify_constrained_decoding(
            trace(), JSON_SCHEMA_VERSION,
            JSON_MAX_TOKENS, **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["violations"], [])
        self.assertEqual(result["missing_evidence"], [])
        report = check_constrained_decoding(
            trace(), JSON_SCHEMA_VERSION,
            JSON_MAX_TOKENS, **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 6)
        self.assertTrue(any("forced_steps=3" in note
                            for note in report.notes))
        ok, bad = constrained_decoding_ok(
            trace(), JSON_SCHEMA_VERSION,
            JSON_MAX_TOKENS, **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_mask_after_sampling(self):
        rows = trace()
        rows[1]["order"] = ["temperature", "sample",
                            "mask"]
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("mask_after_sampling",
                      kinds(result))
        self.assertIn("transform_before_mask",
                      kinds(result))

    def test_temperature_and_top_p_before_mask(self):
        for transform in ("temperature", "top_p"):
            rows = trace()
            rows[3]["order"] = [transform, "mask",
                                "sample"]
            result = verify_constrained_decoding(
                rows, JSON_SCHEMA_VERSION,
                JSON_MAX_TOKENS, **KW)
            self.assertEqual(result["verdict"], "fail",
                             msg=transform)
            self.assertIn("transform_before_mask",
                          kinds(result), msg=transform)
            named = [v for v in result["violations"]
                     if v["kind"]
                     == "transform_before_mask"]
            self.assertEqual(named[0]["transform"],
                             transform)

    def test_stale_mask(self):
        rows = trace()
        rows[3]["mask_state"] = rows[2]["state"]
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("stale_mask", kinds(result))
        stale = [v for v in result["violations"]
                 if v["kind"] == "stale_mask"][0]
        self.assertEqual(stale["step"], 3)
        # Same allowed set as the previous step is fine
        # when the mask state is fresh: identity of the
        # set is not staleness.
        rows = trace()
        rows[4]["allowed"] = list(rows[4]["allowed"])
        self.assertEqual(verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)["verdict"], "pass")

    def test_empty_mask_dead_end(self):
        rows = trace()
        rows[3]["allowed"] = []
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("empty_mask_dead_end",
                      kinds(result))

    def test_dead_end_and_eos_trap_states(self):
        # A reachable state with no continuation, and a
        # reachable state that loops forever without EOS,
        # fail even though the visited trace is clean.
        transitions = copy.deepcopy(JSON_TRANSITIONS)
        transitions["key_or_end"]["["] = "stuck"
        transitions["stuck"] = {}
        transitions["comma_or_end"][";"] = "loop"
        transitions["loop"] = {";": "loop"}
        result = verify_constrained_decoding(
            trace(), JSON_SCHEMA_VERSION,
            JSON_MAX_TOKENS, transitions=transitions)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("dead_end_state", kinds(result))
        self.assertIn("eos_unreachable_from_state",
                      kinds(result))

    def test_unreachable_eos(self):
        transitions = copy.deepcopy(JSON_TRANSITIONS)
        transitions["end"] = {"}": "end"}
        result = verify_constrained_decoding(
            trace(), JSON_SCHEMA_VERSION,
            JSON_MAX_TOKENS, transitions=transitions)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("eos_unreachable", kinds(result))

    def test_eos_outside_token_budget(self):
        # Shortest EOS path is 3 tokens; a budget of 2
        # cannot finish, and the trace itself overruns.
        result = verify_constrained_decoding(
            trace(), JSON_SCHEMA_VERSION, 2, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn(
            "eos_not_reachable_within_max_tokens",
            kinds(result))
        self.assertIn("exceeds_max_tokens",
                      kinds(result))
        # EOS exactly at the budget passes: six steps,
        # budget six.
        self.assertEqual(verify_constrained_decoding(
            trace(), JSON_SCHEMA_VERSION, 6,
            **KW)["verdict"], "pass")

    def test_version_drift(self):
        rows = trace()
        rows[2]["mask_version"] = "json-v0"
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertEqual(result["verdict"], "fail")
        drift = [v for v in result["violations"]
                 if v["kind"] == "version_drift"][0]
        self.assertEqual(drift["step"], 2)
        self.assertEqual(drift["mask_version"],
                         "'json-v0'")

    def test_masked_token_sampled(self):
        rows = trace()
        rows[1]["sampled"] = ":"
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("masked_token_sampled",
                      kinds(result))

    def test_masked_token_carrying_mass(self):
        rows = trace()
        rows[1]["probs"][":"] = 0.25
        rows[1]["probs"]['"name"'] -= 0.25
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertIn("masked_token_probability",
                      kinds(result))
        # The logit form of the same fault, and the
        # clean near misses: -inf and a large negative
        # bias both count as masked out.
        rows = trace()
        for row in rows:
            row["logits"] = {
                token: (math.log(prob) if prob > 0
                        else -math.inf)
                for token, prob in row["probs"].items()}
            del row["probs"]
            del row["logprob"]
            if row["forced"]:
                row["forced_flagged"] = True
        self.assertEqual(verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)["verdict"], "pass")
        rows[1]["logits"][":"] = -100.0
        self.assertEqual(verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)["verdict"], "pass")
        rows[1]["logits"][":"] = 5.0
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertIn("masked_token_logit",
                      kinds(result))

    def test_forced_token_logprob_accounting(self):
        rows = trace()
        rows[0]["logprob"] = -2.3
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertIn("forced_token_logprob",
                      kinds(result))
        # Flagged as forced, the model logprob may be
        # recorded without pricing a choice the mask
        # never offered.
        rows[0]["forced_flagged"] = True
        self.assertEqual(verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)["verdict"], "pass")
        # A non-forced logprob that disagrees with the
        # stated probabilities fails too.
        rows = trace()
        rows[3]["logprob"] = -0.01
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertIn("logprob_mismatch", kinds(result))

    def test_thin_evidence_is_unknown_not_pass(self):
        cases = []
        rows = trace()
        for row in rows:
            del row["order"]
        cases.append(rows)
        rows = trace()
        for row in rows:
            del row["mask_version"]
        cases.append(rows)
        rows = trace()
        for row in rows:
            del row["mask_state"]
        cases.append(rows)
        rows = trace()
        for row in rows:
            del row["probs"]
        cases.append(rows)
        cases.append(trace()[:3])
        cases.append([])
        for thin in cases:
            result = verify_constrained_decoding(
                thin, JSON_SCHEMA_VERSION,
                JSON_MAX_TOKENS, **KW)
            self.assertEqual(result["verdict"],
                             "unknown", msg=repr(thin[:1]))
            self.assertTrue(result["missing_evidence"])
            self.assertEqual(result["violations"], [])
            report = check_constrained_decoding(
                thin, JSON_SCHEMA_VERSION,
                JSON_MAX_TOKENS, **KW)
            self.assertEqual(report.verdict,
                             Verdict.UNKNOWN)
            ok, bad = constrained_decoding_ok(
                thin, JSON_SCHEMA_VERSION,
                JSON_MAX_TOKENS, **KW)
            self.assertFalse(ok)
            self.assertEqual(bad["kind"],
                             "insufficient_evidence")
        # No transitions: unvisited states cannot be
        # judged, so a clean trace is still unknown.
        result = verify_constrained_decoding(
            trace(), JSON_SCHEMA_VERSION,
            JSON_MAX_TOKENS)
        self.assertEqual(result["verdict"], "unknown")
        self.assertTrue(any("transitions" in item
                            for item in
                            result["missing_evidence"]))

    def test_every_violation_is_named(self):
        rows = trace()
        rows[1]["mask_version"] = "json-v0"
        rows[3]["mask_state"] = "start"
        rows[4]["order"] = ["sample", "mask"]
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(
            sorted(kinds(result)),
            ["mask_after_sampling", "stale_mask",
             "version_drift"])
        ok, bad = constrained_decoding_ok(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["violation_count"], 3)
        self.assertEqual(len(bad["violations"]), 3)

    def test_malformed_steps_fail_named(self):
        cases = [
            ([{"state": "start"}], "malformed_step"),
            ([{"state": "start", "allowed": "{",
               "sampled": "{"}], "malformed_step"),
            ([{"state": "start", "allowed": ["{"],
               "sampled": True}], "malformed_step"),
        ]
        for bad_rows, kind in cases:
            result = verify_constrained_decoding(
                bad_rows, JSON_SCHEMA_VERSION,
                JSON_MAX_TOKENS, **KW)
            self.assertEqual(result["verdict"], "fail",
                             msg=repr(bad_rows))
            self.assertIn(kind, kinds(result))
        rows = trace()
        rows[1]["probs"]['"name"'] = float("nan")
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertIn("invalid_probability",
                      kinds(result))
        rows = trace()
        rows[1]["probs"]['"name"'] = True
        result = verify_constrained_decoding(
            rows, JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            **KW)
        self.assertIn("invalid_probability",
                      kinds(result))

    def test_bad_arguments_raise(self):
        good = trace()
        for kwargs in (dict(schema_version=""),
                       dict(schema_version=None),
                       dict(max_tokens=0),
                       dict(max_tokens=True),
                       dict(max_tokens=2.5),
                       dict(eos_token=""),
                       dict(tolerance=-1e-9),
                       dict(tolerance=1),
                       dict(transitions={}),
                       dict(transitions={"s": {"a": None}}),
                       dict(accept_states=[None])):
            call = dict(schema_version=JSON_SCHEMA_VERSION,
                        max_tokens=JSON_MAX_TOKENS)
            call.update(kwargs)
            with self.assertRaises(ValueError,
                                   msg=repr(kwargs)):
                verify_constrained_decoding(good, **call)

    def test_stats_without_verdict(self):
        stats = constrained_decoding_stats(
            trace(), JSON_SCHEMA_VERSION,
            JSON_MAX_TOKENS, **KW)
        self.assertEqual(stats["steps"], 6)
        self.assertEqual(stats["states_visited"], 6)
        self.assertEqual(stats["reachable_states"], 9)
        self.assertEqual(stats["forced_steps"], 3)
        self.assertEqual(stats["min_allowed"], 1)
        self.assertEqual(stats["max_allowed"], 3)
        self.assertEqual(stats["eos_step"], 5)
        self.assertEqual(stats["shortest_eos_path"], 3)
        self.assertEqual(stats["violations"], 0)

    def test_contract_and_check(self):
        contract = constrained_decoding_contract(
            JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
            transitions=JSON_TRANSITIONS)

        def gen(rng):
            return [dict(row) for row in JSON_STEPS]

        report = check(apply_grammar_mask, [gen],
                       cases=20, seed=5,
                       contract=contract)
        self.assertEqual(report.verdict, Verdict.TESTED)

        def stale(rows):
            out = apply_grammar_mask(rows)
            out[3]["mask_state"] = out[2]["state"]
            return out

        report = check(stale, [gen], cases=20, seed=5,
                       contract=contract)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertFalse(contract.requires([]))
        self.assertFalse(contract.requires(
            [{"state": "start"}]))
        # Rewriting a sampled token before masking
        # breaks the example conservation half.
        rewritten = [dict(row) for row in JSON_STEPS]
        rewritten[1]["sampled"] = '"age"'
        with self.assertRaises(ContractViolation):
            apply_grammar_mask(rewritten)

    def test_seeded_eval(self):
        # 300 seeded simulated grammars: layered states
        # where every token advances one layer and EOS
        # closes the last layer, so every reachable state
        # can finish inside the budget. Clean traces pass
        # with near misses mixed in (masked tokens at
        # zero probability and -inf logit, temperature
        # and top-p after the mask, forced tokens at
        # logprob zero or flagged, EOS inside the
        # budget). Six planted faults are each counted
        # only where the faulty trace differs from the
        # clean one.
        rng = random.Random(20261231)
        clean_pass = 0
        detected = {"mask_after_sampling": 0,
                    "stale_mask": 0,
                    "empty_mask": 0,
                    "unreachable_eos": 0,
                    "version_drift": 0,
                    "masked_token_sampled": 0}
        differing = dict.fromkeys(detected, 0)
        for _ in range(300):
            layers = rng.randint(3, 6)
            transitions = {}
            for layer in range(layers):
                for side in ("a", "b"):
                    state = f"s{layer}{side}"
                    if layer == layers - 1:
                        transitions[state] = {
                            "<eos>": "done"}
                    else:
                        count = rng.randint(1, 4)
                        transitions[state] = {
                            f"t{layer}_{j}":
                                f"s{layer + 1}"
                                f"{rng.choice('ab')}"
                            for j in range(count)}
            transitions["done"] = {}
            max_tokens = layers + rng.randint(0, 3)
            steps = []
            state = "s0a"
            while True:
                allowed = sorted(transitions[state])
                weights = [rng.random() + 0.01
                           for _ in allowed]
                total = sum(weights)
                probs = {token: weight / total
                         for token, weight in
                         zip(allowed, weights)}
                for masked in ("masked_x", "masked_y"):
                    probs[masked] = 0.0
                sampled = rng.choice(allowed)
                order = rng.choice([
                    ["mask", "sample"],
                    ["mask", "temperature", "sample"],
                    ["mask", "temperature", "top_p",
                     "sample"],
                    ["logits", "grammar_mask", "top-p",
                     "sampling"],
                ])
                forced = len(allowed) == 1
                step = {
                    "state": state,
                    "allowed": list(allowed),
                    "sampled": sampled,
                    "order": list(order),
                    "mask_version": "schema-v3",
                    "mask_state": state,
                    "probs": probs,
                    "forced": forced,
                    "next_state":
                        transitions[state][sampled],
                }
                if forced and rng.random() < 0.5:
                    step["forced_flagged"] = True
                    step["logprob"] = -rng.uniform(0, 3)
                else:
                    step["logprob"] = math.log(
                        probs[sampled])
                steps.append(step)
                if sampled == "<eos>":
                    break
                state = transitions[state][sampled]
            clean = verify_constrained_decoding(
                steps, "schema-v3", max_tokens,
                transitions=transitions)
            if clean["verdict"] == "pass":
                clean_pass += 1

            faults = {}
            rows = copy.deepcopy(steps)
            rows[0]["order"] = ["sample", "mask"]
            faults["mask_after_sampling"] = (
                rows, transitions)
            rows = copy.deepcopy(steps)
            rows[1]["mask_state"] = rows[0]["state"]
            faults["stale_mask"] = (rows, transitions)
            rows = copy.deepcopy(steps)
            rows[0]["allowed"] = []
            faults["empty_mask"] = (rows, transitions)
            broken = copy.deepcopy(transitions)
            for layer_state in (
                    f"s{layers - 1}a",
                    f"s{layers - 1}b"):
                broken[layer_state] = {
                    "again": layer_state}
            faults["unreachable_eos"] = (steps, broken)
            rows = copy.deepcopy(steps)
            rows[0]["mask_version"] = "schema-v2"
            faults["version_drift"] = (rows, transitions)
            rows = copy.deepcopy(steps)
            rows[0]["sampled"] = "masked_x"
            faults["masked_token_sampled"] = (
                rows, transitions)
            for name, (rows, graph) in faults.items():
                differs = rows != steps \
                    or graph != transitions
                if differs:
                    differing[name] += 1
                    result = verify_constrained_decoding(
                        rows, "schema-v3", max_tokens,
                        transitions=graph)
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
