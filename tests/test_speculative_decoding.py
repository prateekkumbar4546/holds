"""Speculative decoding contracts: a draft token is
accepted exactly when its uniform draw sits below
min(1, p over q), a rejection is resampled from the
residual norm(max(0, p minus q)) with later draft tokens
discarded, an all accepted round adds a bonus token from
the target, emitted tokens are the accepted prefix plus
one, positions run consecutively across rounds, the trace
is pinned to the stated draft, target, and tokenizer
revisions, and thin evidence is unknown, not a pass."""
import copy
import random
import unittest

from holds import (Verdict, check_speculative_decoding,
                   speculative_decoding_contract,
                   speculative_decoding_ok,
                   speculative_decoding_stats,
                   verify_speculative_decoding)
from dataframe_contracts import (SPEC_DRAFT_REVISION,
                                 SPEC_GAMMA, SPEC_SPEC,
                                 SPEC_TARGET_REVISION,
                                 SPEC_TOKENIZER_REVISION,
                                 run_speculative_decoding)

KW = dict(draft_model_revision=SPEC_DRAFT_REVISION,
          target_model_revision=SPEC_TARGET_REVISION,
          tokenizer_revision=SPEC_TOKENIZER_REVISION,
          gamma=SPEC_GAMMA)


def record():
    return run_speculative_decoding(copy.deepcopy(SPEC_SPEC))


def kinds(result):
    return [v["kind"] for v in result["violations"]]


class TestSpeculativeDecoding(unittest.TestCase):
    def test_clean_trace_passes_and_reports(self):
        result = verify_speculative_decoding(record(), **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["violations"], [])
        self.assertEqual(result["missing_evidence"], [])
        stats = result["stats"]
        self.assertEqual(stats["rounds"], 2)
        self.assertEqual(stats["examined_tokens"], 5)
        self.assertEqual(stats["accepted_tokens"], 4)
        self.assertEqual(stats["acceptance_rate"], 0.8)
        self.assertEqual(stats["emitted_tokens"], 6)
        self.assertEqual(stats["tokens_per_round"], 3.0)
        report = check_speculative_decoding(record(), **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 2)
        self.assertTrue(any("acceptance_rate=0.8" in note
                            for note in report.notes))
        ok, bad = speculative_decoding_ok(record(), **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)
        self.assertEqual(
            speculative_decoding_stats(record(), **KW),
            stats)

    def test_accepting_a_rejection_fails(self):
        # Round one step two: p over q is 0.25 and the
        # uniform draw is 0.5, so the token was rejected.
        # Accepting it anyway serves the draft distribution
        # at that position.
        rec = record()
        rec["rounds"][0]["steps"][1]["accepted"] = True
        result = verify_speculative_decoding(rec, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("acceptance_mismatch", kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"] == "acceptance_mismatch"][0]
        self.assertEqual(named["round"], 0)
        self.assertEqual(named["step"], 1)
        self.assertEqual(named["threshold"], 0.25)
        self.assertFalse(named["expected_accepted"])

    def test_rejecting_a_certain_accept_fails(self):
        # Where p is at or above q the threshold is 1 and
        # every uniform draw in [0, 1) accepts.
        rec = record()
        rec["rounds"][0]["steps"][0]["accepted"] = False
        result = verify_speculative_decoding(rec, **KW)
        self.assertIn("acceptance_mismatch", kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"] == "acceptance_mismatch"][0]
        self.assertEqual(named["threshold"], 1.0)
        self.assertTrue(named["expected_accepted"])

    def test_resampled_outside_residual_fails(self):
        # The rejected token itself carries residual
        # probability zero, since q exceeds p for it.
        # Resampling it is drawing from the target or the
        # draft, not from the residual.
        rec = record()
        rec["rounds"][0]["resampled_token"] = 12
        rec["rounds"][0]["emitted_tokens"] = [11, 12]
        result = verify_speculative_decoding(rec, **KW)
        self.assertEqual(kinds(result),
                         ["resampled_outside_residual"])

    def test_stated_residual_must_recompute(self):
        rec = record()
        rec["rounds"][0]["residual_dist"] = {14: 0.5,
                                             15: 0.5}
        result = verify_speculative_decoding(rec, **KW)
        self.assertIn("residual_mismatch", kinds(result))

    def test_emitting_discarded_token_fails(self):
        # Token 13 was proposed after the rejected token,
        # so it was conditioned on a prefix that never
        # happened.
        rec = record()
        rec["rounds"][0]["emitted_tokens"] = [11, 14, 13]
        result = verify_speculative_decoding(rec, **KW)
        # The extra emitted token also shifts where the
        # next round should start, so a position gap is
        # named next to the emitted mismatch.
        self.assertIn("emitted_mismatch", kinds(result))

    def test_step_after_rejection_fails(self):
        rec = record()
        extra = copy.deepcopy(
            rec["rounds"][0]["steps"][1])
        extra["position"] = 12
        extra["draft_token"] = 13
        rec["rounds"][0]["steps"].append(extra)
        result = verify_speculative_decoding(rec, **KW)
        self.assertIn("step_after_rejection",
                      kinds(result))

    def test_bonus_token_rules(self):
        rec = record()
        del rec["rounds"][1]["bonus_token"]
        result = verify_speculative_decoding(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        self.assertTrue(any("bonus_token" in item
                            for item in
                            result["missing_evidence"]))
        rec = record()
        rec["rounds"][1]["bonus_token"] = 99
        rec["rounds"][1]["emitted_tokens"] = [15, 16, 17,
                                              99]
        result = verify_speculative_decoding(rec, **KW)
        self.assertEqual(kinds(result),
                         ["bonus_outside_target"])
        rec = record()
        rec["rounds"][0]["bonus_token"] = 18
        result = verify_speculative_decoding(rec, **KW)
        self.assertIn("bonus_after_rejection",
                      kinds(result))

    def test_position_continuity_across_rounds(self):
        rec = record()
        rec["rounds"][1]["start_position"] = 13
        for step in rec["rounds"][1]["steps"]:
            step["position"] += 1
        result = verify_speculative_decoding(rec, **KW)
        self.assertEqual(kinds(result), ["position_gap"])
        named = result["violations"][0]
        self.assertEqual(named["expected_start_position"],
                         12)

    def test_revision_mode_and_gamma_pinning(self):
        rec = record()
        rec["draft_model_revision"] = "draft-v3"
        self.assertIn(
            "draft_revision_mismatch",
            kinds(verify_speculative_decoding(rec, **KW)))
        rec = record()
        rec["target_model_revision"] = "target-v6"
        self.assertIn(
            "target_revision_mismatch",
            kinds(verify_speculative_decoding(rec, **KW)))
        rec = record()
        rec["tokenizer_revision"] = "tok-v4"
        self.assertIn(
            "tokenizer_revision_mismatch",
            kinds(verify_speculative_decoding(rec, **KW)))
        rec = record()
        rec["mode"] = "greedy"
        self.assertIn(
            "mode_mismatch",
            kinds(verify_speculative_decoding(rec, **KW)))
        rec = record()
        rec["gamma"] = 4
        self.assertIn(
            "gamma_mismatch",
            kinds(verify_speculative_decoding(rec, **KW)))

    def test_draft_length_and_zero_probability(self):
        rec = record()
        rec["rounds"][0]["draft_tokens"] = [11, 12]
        self.assertIn(
            "draft_length_mismatch",
            kinds(verify_speculative_decoding(rec, **KW)))
        rec = record()
        step = rec["rounds"][0]["steps"][0]
        step["draft_dist"] = {12: 1.0}
        result = verify_speculative_decoding(rec, **KW)
        self.assertIn("draft_token_zero_probability",
                      kinds(result))

    def test_malformed_distribution_and_uniform(self):
        rec = record()
        rec["rounds"][0]["steps"][0]["target_dist"] = \
            {11: 0.6, 12: 0.6}
        result = verify_speculative_decoding(rec, **KW)
        self.assertIn("malformed_distribution",
                      kinds(result))
        rec = record()
        rec["rounds"][0]["steps"][0]["uniform"] = 1.0
        result = verify_speculative_decoding(rec, **KW)
        self.assertIn("malformed_step", kinds(result))

    def test_thin_evidence_is_unknown(self):
        rec = record()
        del rec["rounds"][0]["steps"][1]["uniform"]
        result = verify_speculative_decoding(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        self.assertTrue(any("uniform" in item for item in
                            result["missing_evidence"]))
        ok, bad = speculative_decoding_ok(rec, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["kind"],
                         "insufficient_evidence")
        report = check_speculative_decoding(rec, **KW)
        self.assertEqual(report.verdict, Verdict.UNKNOWN)
        rec = record()
        del rec["rounds"]
        self.assertEqual(
            verify_speculative_decoding(rec, **KW)
            ["verdict"], "unknown")

    def test_tokens_after_eos_fail(self):
        rec = record()
        rec["rounds"][0]["emitted_tokens"] = [11, 14]
        result = verify_speculative_decoding(
            rec, eos_token=14, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("rounds_after_eos", kinds(result))

    def test_contract_form(self):
        contract = speculative_decoding_contract(**KW)
        self.assertTrue(contract.requires(SPEC_SPEC))
        self.assertFalse(contract.requires({}))
        self.assertTrue(
            contract.ensures(SPEC_SPEC, record()))
        rec = record()
        rec["rounds"][0]["steps"][1]["accepted"] = True
        self.assertFalse(contract.ensures(SPEC_SPEC, rec))

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            verify_speculative_decoding(
                record(), gamma=0,
                draft_model_revision=SPEC_DRAFT_REVISION,
                target_model_revision=SPEC_TARGET_REVISION,
                tokenizer_revision=SPEC_TOKENIZER_REVISION)
        with self.assertRaises(ValueError):
            verify_speculative_decoding(
                record(), eos_token=True, **KW)
        with self.assertRaises(ValueError):
            speculative_decoding_contract(
                SPEC_DRAFT_REVISION, SPEC_TARGET_REVISION,
                SPEC_TOKENIZER_REVISION, SPEC_GAMMA,
                tolerance=-1)

    def test_seeded_eval(self):
        # 300 seeded synthetic traces over a small token
        # set, no real model and no GPU. Each trace has a
        # rejection round and an all accepted round with a
        # bonus token. Six planted faults are each counted
        # only where the faulty record differs from the
        # clean one.
        rng = random.Random(20261231)

        def dist(tokens):
            weights = [rng.randint(1, 9) for _ in tokens]
            total = sum(weights)
            return {token: weight / total
                    for token, weight
                    in zip(tokens, weights)}

        def pick(prob_dist, uniform):
            cumulative = 0.0
            chosen = None
            for token in sorted(prob_dist, key=repr):
                chosen = token
                cumulative += prob_dist[token]
                if uniform < cumulative:
                    return token
            return chosen

        clean_pass = 0
        detected = {"acceptance_flip": 0,
                    "resampled_outside_residual": 0,
                    "emitted_discarded": 0,
                    "bonus_outside_target": 0,
                    "position_gap": 0,
                    "revision_mismatch": 0}
        differing = dict.fromkeys(detected, 0)
        for _ in range(300):
            gamma = rng.randint(2, 4)
            vocab = list(range(20))
            # Round one rejects at the first step: the
            # draft puts most mass on the proposed token,
            # the target puts little, and the uniform draw
            # sits above the threshold.
            draft_tokens = rng.sample(vocab, gamma)
            first = draft_tokens[0]
            other = rng.choice(
                [t for t in vocab if t != first])
            q_first = rng.uniform(0.6, 0.9)
            p_first = rng.uniform(0.05, 0.3)
            draft_dist = {first: q_first,
                          other: 1.0 - q_first}
            target_dist = {first: p_first,
                           other: 1.0 - p_first}
            threshold = p_first / q_first
            uniform = rng.uniform(threshold + 0.01, 0.99)
            residual_mass = (1.0 - p_first) \
                - (1.0 - q_first)
            residual = {other: 1.0} \
                if residual_mass > 0 else {}
            round_one = {
                "start_position": 0,
                "draft_tokens": list(draft_tokens),
                "steps": [{
                    "position": 0,
                    "draft_token": first,
                    "draft_dist": draft_dist,
                    "target_dist": target_dist,
                    "uniform": uniform,
                    "accepted": False}],
                "residual_dist": residual,
                "resampled_token": other,
                "emitted_tokens": [other],
            }
            # Round two accepts every draft token: uniform
            # draws of zero accept at any positive
            # threshold, and the bonus token is picked
            # from its stated distribution.
            draft_two = rng.sample(vocab, gamma)
            steps = []
            for index, token in enumerate(draft_two):
                support = rng.sample(vocab, 3)
                if token not in support:
                    support[0] = token
                steps.append({
                    "position": 1 + index,
                    "draft_token": token,
                    "draft_dist": dist(support),
                    "target_dist": dist(support),
                    "uniform": 0.0,
                    "accepted": True})
            bonus_dist = dist(rng.sample(vocab, 3))
            bonus = pick(bonus_dist, rng.random())
            round_two = {
                "start_position": 1,
                "draft_tokens": list(draft_two),
                "steps": steps,
                "bonus_target_dist": bonus_dist,
                "bonus_token": bonus,
                "emitted_tokens": list(draft_two)
                + [bonus],
            }
            rec = {
                "draft_model_revision": "draft-v2",
                "target_model_revision": "target-v5",
                "tokenizer_revision": "tok-v3",
                "mode": "sampling",
                "gamma": gamma,
                "rounds": [round_one, round_two],
            }
            call = dict(
                draft_model_revision="draft-v2",
                target_model_revision="target-v5",
                tokenizer_revision="tok-v3",
                gamma=gamma)
            if verify_speculative_decoding(
                    rec, **call)["verdict"] == "pass":
                clean_pass += 1

            faults = {}
            bad = copy.deepcopy(rec)
            bad["rounds"][0]["steps"][0]["accepted"] = True
            faults["acceptance_flip"] = bad
            bad = copy.deepcopy(rec)
            bad["rounds"][0]["resampled_token"] = first
            bad["rounds"][0]["emitted_tokens"] = [first]
            faults["resampled_outside_residual"] = bad
            bad = copy.deepcopy(rec)
            bad["rounds"][0]["emitted_tokens"] = [
                other, draft_tokens[1]]
            faults["emitted_discarded"] = bad
            bad = copy.deepcopy(rec)
            bad["rounds"][1]["bonus_token"] = 99
            bad["rounds"][1]["emitted_tokens"][-1] = 99
            faults["bonus_outside_target"] = bad
            bad = copy.deepcopy(rec)
            bad["rounds"][1]["start_position"] += 1
            for step in bad["rounds"][1]["steps"]:
                step["position"] += 1
            faults["position_gap"] = bad
            bad = copy.deepcopy(rec)
            bad["target_model_revision"] = "target-v6"
            faults["revision_mismatch"] = bad
            for name, bad in faults.items():
                if bad != rec:
                    differing[name] += 1
                    result = verify_speculative_decoding(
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
