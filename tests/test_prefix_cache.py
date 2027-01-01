"""Prefix (KV) cache contracts: block tokens equal the
request tokens at that position, the same prefix lives in
one physical block under a consistent hash chain, reference
counts recompute from the live requests, hits form a
leading prefix of full blocks with cached tokens
recomputing from them, only unreferenced blocks are
evicted, and thin evidence is unknown, not a pass."""
import copy
import random
import unittest

from holds import (Verdict, check_prefix_cache,
                   prefix_cache_contract, prefix_cache_ok,
                   prefix_cache_stats, verify_prefix_cache)
from dataframe_contracts import (PREFIX_BLOCK_SIZE,
                                 PREFIX_CAPACITY_BLOCKS,
                                 PREFIX_MODEL_REVISION,
                                 PREFIX_SPEC,
                                 PREFIX_TOKENIZER_REVISION,
                                 build_prefix_cache)

KW = dict(model_revision=PREFIX_MODEL_REVISION,
          tokenizer_revision=PREFIX_TOKENIZER_REVISION,
          block_size=PREFIX_BLOCK_SIZE,
          capacity_blocks=PREFIX_CAPACITY_BLOCKS)


def record():
    return build_prefix_cache(copy.deepcopy(PREFIX_SPEC))


def kinds(result):
    return [v["kind"] for v in result["violations"]]


class TestPrefixCache(unittest.TestCase):
    def test_clean_snapshot_passes_and_reports(self):
        result = verify_prefix_cache(record(), **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["violations"], [])
        self.assertEqual(result["missing_evidence"], [])
        stats = result["stats"]
        self.assertEqual(stats["blocks"], 5)
        self.assertEqual(stats["requests"], 3)
        self.assertEqual(stats["request_tokens"], 27)
        self.assertEqual(stats["cached_tokens"], 12)
        self.assertEqual(stats["computed_tokens"], 15)
        self.assertAlmostEqual(stats["cache_hit_rate"],
                               12 / 27)
        self.assertEqual(stats["block_references"], 8)
        self.assertEqual(stats["shared_blocks"], 2)
        self.assertEqual(stats["idle_blocks"], 0)
        self.assertEqual(stats["utilization"], 5 / 16)
        report = check_prefix_cache(record(), **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 3)
        self.assertTrue(any("cache_hit_rate=0.444" in note
                            for note in report.notes))
        ok, bad = prefix_cache_ok(record(), **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_contract_factory(self):
        contract = prefix_cache_contract(**KW)
        self.assertTrue(contract.requires(PREFIX_SPEC))
        self.assertFalse(contract.requires({"requests": []}))
        self.assertTrue(contract.ensures(PREFIX_SPEC,
                                         record()))
        broken = record()
        broken["blocks"][0]["ref_count"] = 9
        self.assertFalse(contract.ensures(PREFIX_SPEC,
                                          broken))

    def test_wrong_prefix_block_reused_fails(self):
        rec = record()
        rec["blocks"][0]["token_ids"][0] = 99
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("block_token_mismatch", kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"] == "block_token_mismatch"]
        self.assertEqual(len(named), 3)
        self.assertEqual(named[0]["expected_tokens"],
                         [10, 11, 12, 13])

    def test_duplicate_prefix_block_fails(self):
        rec = record()
        copy_block = copy.deepcopy(rec["blocks"][0])
        copy_block["block_id"] = 99
        copy_block["ref_count"] = 0
        rec["blocks"].append(copy_block)
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("duplicate_prefix_block",
                      kinds(result))
        self.assertNotIn("prefix_hash_collision",
                         kinds(result))

    def test_prefix_hash_collision_fails(self):
        rec = record()
        other = copy.deepcopy(rec["blocks"][0])
        other["block_id"] = 99
        other["ref_count"] = 0
        other["token_ids"] = [70, 71, 72, 73]
        rec["blocks"].append(other)
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("prefix_hash_collision",
                      kinds(result))

    def test_prefix_hash_inconsistent_fails(self):
        rec = record()
        other = copy.deepcopy(rec["blocks"][0])
        other["block_id"] = 99
        other["ref_count"] = 0
        other["prefix_hash"] = "some-other-hash"
        rec["blocks"].append(other)
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("prefix_hash_inconsistent",
                      kinds(result))
        self.assertNotIn("duplicate_prefix_block",
                         kinds(result))

    def test_ref_count_too_high_fails(self):
        rec = record()
        rec["blocks"][0]["ref_count"] = 4
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("ref_count_mismatch", kinds(result))
        named = result["violations"][0]
        self.assertEqual(named["ref_count"], 4)
        self.assertEqual(named["references"], 3)

    def test_ref_count_zero_while_referenced_fails(self):
        rec = record()
        rec["blocks"][1]["ref_count"] = 0
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("ref_count_mismatch", kinds(result))

    def test_evicting_in_use_block_fails(self):
        rec = record()
        rec["evictions"] = [{"block_id": 0, "ref_count": 0}]
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("evicting_in_use_block",
                      kinds(result))

    def test_evicting_referenced_block_fails(self):
        rec = record()
        rec["evictions"] = [{"block_id": 99, "ref_count": 2}]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["evicting_referenced_block"])

    def test_evicted_block_still_present_fails(self):
        rec = record()
        idle = {"block_id": 99, "token_ids": [70, 71, 72, 73],
                "ref_count": 0, "prefix_hash": "idle-hash",
                "parent_hash": None, "writable": False}
        rec["blocks"].append(idle)
        rec["evictions"] = [{"block_id": 99, "ref_count": 0}]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["evicted_block_present"])

    def test_clean_eviction_passes(self):
        rec = record()
        rec["evictions"] = [{"block_id": 99, "ref_count": 0}]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["stats"]["evictions"], 1)

    def test_duplicate_eviction_fails(self):
        rec = record()
        rec["evictions"] = [{"block_id": 99, "ref_count": 0},
                            {"block_id": 99, "ref_count": 0}]
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("duplicate_eviction", kinds(result))

    def test_hit_after_miss_fails(self):
        rec = record()
        rec["requests"][0]["blocks"][1]["cache_hit"] = True
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result), ["hit_after_miss"])

    def test_cached_tokens_overstated_fails(self):
        rec = record()
        rec["requests"][1]["cached_tokens"] = 9
        rec["requests"][1]["computed_tokens"] = 2
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["cached_tokens_mismatch"])
        self.assertEqual(
            result["violations"][0]
            ["expected_cached_tokens"], 8)

    def test_cached_tokens_unaligned_fails(self):
        rec = record()
        rec["requests"][2]["cached_tokens"] = 6
        rec["requests"][2]["computed_tokens"] = 0
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("cached_tokens_mismatch",
                      kinds(result))

    def test_computed_tokens_mismatch_fails(self):
        rec = record()
        rec["requests"][1]["computed_tokens"] = 11
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["computed_tokens_mismatch"])

    def test_cached_exceeds_request_fails(self):
        rec = record()
        rec["requests"][2]["cached_tokens"] = 99
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("cached_exceeds_request",
                      kinds(result))

    def test_partial_cache_hit_fails(self):
        rec = record()
        rec["requests"][2]["blocks"][1]["cache_hit"] = True
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("partial_cache_hit", kinds(result))

    def test_shared_partial_block_fails(self):
        rec = record()
        rec["requests"].append({
            "request_id": "req-4",
            "token_ids": [10, 11, 12, 13, 20, 21, 22, 23,
                          30, 31],
            "blocks": [{"block_id": 0, "cache_hit": True},
                       {"block_id": 1, "cache_hit": True},
                       {"block_id": 2, "cache_hit": False}],
            "cached_tokens": 8,
            "computed_tokens": 2,
        })
        rec["blocks"][0]["ref_count"] = 4
        rec["blocks"][1]["ref_count"] = 3
        rec["blocks"][2]["ref_count"] = 2
        rec["blocks"][2]["writable"] = False
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["shared_partial_block"])

    def test_shared_block_writable_fails(self):
        rec = record()
        rec["blocks"][0]["writable"] = True
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["shared_block_writable"])

    def test_partial_cached_block_fails(self):
        rec = record()
        rec["blocks"].append({
            "block_id": 99, "token_ids": [70, 71],
            "ref_count": 0, "prefix_hash": "idle-partial",
            "parent_hash": None, "writable": True})
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["partial_cached_block"])

    def test_idle_full_block_passes(self):
        rec = record()
        rec["blocks"].append({
            "block_id": 99, "token_ids": [70, 71, 72, 73],
            "ref_count": 0, "prefix_hash": "idle-hash",
            "parent_hash": None, "writable": False})
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["stats"]["idle_blocks"], 1)

    def test_full_prompt_hit_passes(self):
        rec = record()
        rec["requests"].append({
            "request_id": "req-4",
            "token_ids": [10, 11, 12, 13, 20, 21, 22, 23],
            "blocks": [{"block_id": 0, "cache_hit": True},
                       {"block_id": 1, "cache_hit": True}],
            "cached_tokens": 8,
            "computed_tokens": 0,
        })
        rec["blocks"][0]["ref_count"] = 4
        rec["blocks"][1]["ref_count"] = 3
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "pass")

    def test_capacity_exceeded_fails(self):
        rec = record()
        rec["capacity_blocks"] = 4
        result = verify_prefix_cache(
            rec, **{**KW, "capacity_blocks": 4})
        self.assertEqual(kinds(result),
                         ["capacity_exceeded"])

    def test_model_revision_mismatch_fails(self):
        rec = record()
        rec["model_revision"] = "model-v8"
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["model_revision_mismatch"])

    def test_tokenizer_revision_mismatch_fails(self):
        rec = record()
        rec["tokenizer_revision"] = "tok-v4"
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["tokenizer_revision_mismatch"])

    def test_block_size_mismatch_fails(self):
        rec = record()
        rec["block_size"] = 8
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("block_size_mismatch", kinds(result))

    def test_capacity_field_mismatch_fails(self):
        rec = record()
        rec["capacity_blocks"] = 8
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["capacity_mismatch"])

    def test_parent_hash_mismatch_fails(self):
        rec = record()
        rec["blocks"][1]["parent_hash"] = 12345
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("parent_hash_mismatch",
                      kinds(result))

    def test_first_block_parent_must_be_none(self):
        rec = record()
        rec["blocks"][0]["parent_hash"] = 7
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("parent_hash_mismatch",
                      kinds(result))

    def test_unknown_block_fails(self):
        rec = record()
        rec["requests"][2]["blocks"][1]["block_id"] = 99
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("unknown_block", kinds(result))

    def test_block_reused_in_request_fails(self):
        rec = record()
        rec["requests"][2]["blocks"][1]["block_id"] = 0
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("block_reused_in_request",
                      kinds(result))

    def test_duplicate_block_id_fails(self):
        rec = record()
        rec["blocks"].append(
            copy.deepcopy(rec["blocks"][4]))
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("duplicate_block_id", kinds(result))

    def test_duplicate_request_id_fails(self):
        rec = record()
        rec["requests"][1]["request_id"] = "req-1"
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(kinds(result),
                         ["duplicate_request_id"])

    def test_block_count_mismatch_fails(self):
        rec = record()
        rec["requests"][2]["blocks"] = \
            rec["requests"][2]["blocks"][:1]
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("block_count_mismatch",
                      kinds(result))

    def test_block_too_long_fails(self):
        rec = record()
        rec["blocks"][4]["token_ids"] = [50, 51, 52, 53, 54]
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("block_too_long", kinds(result))

    def test_bool_token_fails(self):
        rec = record()
        rec["blocks"][4]["token_ids"] = [50, True]
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("malformed_block", kinds(result))

    def test_negative_request_token_fails(self):
        rec = record()
        rec["requests"][2]["token_ids"][5] = -1
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("malformed_request", kinds(result))

    def test_bool_ref_count_fails(self):
        rec = record()
        rec["blocks"][4]["ref_count"] = True
        result = verify_prefix_cache(rec, **KW)
        self.assertIn("malformed_block", kinds(result))

    def test_string_ids_and_hashes_pass(self):
        rec = record()
        for block in rec["blocks"]:
            block["block_id"] = f"b{block['block_id']}"
            block["prefix_hash"] = \
                f"h{block['prefix_hash']}"
            if block["parent_hash"] is not None:
                block["parent_hash"] = \
                    f"h{block['parent_hash']}"
        for request in rec["requests"]:
            for entry in request["blocks"]:
                entry["block_id"] = f"b{entry['block_id']}"
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "pass")

    def test_missing_model_revision_unknown(self):
        rec = record()
        del rec["model_revision"]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        self.assertTrue(any("model_revision" in item
                            for item in
                            result["missing_evidence"]))

    def test_missing_evictions_unknown(self):
        rec = record()
        del rec["evictions"]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_ref_count_unknown(self):
        rec = record()
        del rec["blocks"][0]["ref_count"]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_prefix_hash_unknown(self):
        rec = record()
        del rec["blocks"][0]["prefix_hash"]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_parent_hash_unknown(self):
        rec = record()
        del rec["blocks"][1]["parent_hash"]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_cached_tokens_unknown(self):
        rec = record()
        del rec["requests"][1]["cached_tokens"]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_cache_hit_flag_unknown(self):
        rec = record()
        del rec["requests"][1]["blocks"][0]["cache_hit"]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        self.assertEqual(result["violations"], [])

    def test_missing_request_tokens_unknown(self):
        rec = record()
        del rec["requests"][2]["token_ids"]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_eviction_ref_count_unknown(self):
        rec = record()
        rec["evictions"] = [{"block_id": 99}]
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_empty_record_unknown_not_pass(self):
        rec = {"model_revision": PREFIX_MODEL_REVISION,
               "tokenizer_revision":
                   PREFIX_TOKENIZER_REVISION,
               "block_size": PREFIX_BLOCK_SIZE,
               "capacity_blocks": PREFIX_CAPACITY_BLOCKS}
        result = verify_prefix_cache(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        ok, bad = prefix_cache_ok(rec, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["kind"],
                         "insufficient_evidence")
        report = check_prefix_cache(rec, **KW)
        self.assertEqual(report.verdict, Verdict.UNKNOWN)

    def test_non_dict_record_fails(self):
        result = verify_prefix_cache([1, 2], **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(kinds(result),
                         ["malformed_record"])

    def test_bad_arguments_raise(self):
        with self.assertRaises(ValueError):
            verify_prefix_cache(record(),
                                **{**KW, "block_size": 0})
        with self.assertRaises(ValueError):
            verify_prefix_cache(
                record(), **{**KW, "capacity_blocks": -1})
        with self.assertRaises(ValueError):
            verify_prefix_cache(
                record(), **{**KW, "model_revision": ""})
        with self.assertRaises(ValueError):
            prefix_cache_contract(
                **{**KW, "block_size": True})

    def test_stats_without_verdict_counts_violations(self):
        rec = record()
        rec["blocks"][0]["ref_count"] = 9
        stats = prefix_cache_stats(rec, **KW)
        self.assertEqual(stats["violations"], 1)
        self.assertEqual(stats["blocks"], 5)

    def test_report_names_every_violation(self):
        rec = record()
        rec["blocks"][0]["ref_count"] = 9
        rec["model_revision"] = "model-v8"
        report = check_prefix_cache(rec, **KW)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(
            report.counterexample["violation_count"], 2)
        self.assertEqual(
            len(report.counterexample["violations"]), 2)
        self.assertTrue(any("actually computed" in note
                            for note in report.notes))

    def test_seeded_fault_eval(self):
        # 300 seeded synthetic snapshots: requests sharing
        # a random common prefix, built by the example
        # allocator. Clean snapshots must pass 300 of 300;
        # each seeded fault must be detected 300 of 300.
        # The tokens are synthetic, with no real model, no
        # GPU, and no real KV tensors.
        rng = random.Random(20261231)
        clean = 0
        detected = {"token_flip": 0, "duplicate_prefix": 0,
                    "ref_count_drift": 0,
                    "evict_in_use": 0,
                    "cached_overstated": 0,
                    "revision_mismatch": 0}
        for _ in range(300):
            shared_blocks = rng.randint(1, 3)
            prefix = [rng.randint(0, 999)
                      for _ in range(
                          shared_blocks
                          * PREFIX_BLOCK_SIZE)]
            requests = []
            for index in range(rng.randint(2, 4)):
                keep = rng.randint(
                    1, shared_blocks) * PREFIX_BLOCK_SIZE
                tail = [rng.randint(0, 999)
                        for _ in range(rng.randint(1, 9))]
                requests.append({
                    "request_id": f"req-{index}",
                    "token_ids": prefix[:keep] + tail})
            spec = {
                "model_revision": PREFIX_MODEL_REVISION,
                "tokenizer_revision":
                    PREFIX_TOKENIZER_REVISION,
                "block_size": PREFIX_BLOCK_SIZE,
                "capacity_blocks": PREFIX_CAPACITY_BLOCKS,
                "requests": requests,
                "evictions": [],
            }
            kw = KW
            base = build_prefix_cache(copy.deepcopy(spec))
            if verify_prefix_cache(base, **kw)["verdict"] \
                    == "pass":
                clean += 1

            def fault(mutate):
                rec = copy.deepcopy(base)
                mutate(rec)
                return verify_prefix_cache(
                    rec, **kw)["verdict"] == "fail"

            def token_flip(rec):
                rec["blocks"][0]["token_ids"][0] += 1

            def duplicate_prefix(rec):
                extra = copy.deepcopy(rec["blocks"][0])
                extra["block_id"] = 10_000
                extra["ref_count"] = 0
                rec["blocks"].append(extra)

            def ref_count_drift(rec):
                rec["blocks"][0]["ref_count"] += 1

            def evict_in_use(rec):
                rec["evictions"] = [
                    {"block_id": 0, "ref_count": 0}]

            def cached_overstated(rec):
                first = rec["requests"][0]
                first["cached_tokens"] += PREFIX_BLOCK_SIZE
                first["computed_tokens"] -= \
                    PREFIX_BLOCK_SIZE

            def revision_mismatch(rec):
                rec["model_revision"] += "-other"

            for name, mutate in (
                    ("token_flip", token_flip),
                    ("duplicate_prefix", duplicate_prefix),
                    ("ref_count_drift", ref_count_drift),
                    ("evict_in_use", evict_in_use),
                    ("cached_overstated",
                     cached_overstated),
                    ("revision_mismatch",
                     revision_mismatch)):
                if fault(mutate):
                    detected[name] += 1
        self.assertEqual(clean, 300)
        self.assertEqual(detected,
                         {name: 300 for name in detected})


if __name__ == "__main__":
    unittest.main()
