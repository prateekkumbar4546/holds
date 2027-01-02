"""Rollout weight sync contracts: syncs chain from the
initial version to strictly newer versions, every
rollout worker receives every weight shard with the
trainer checksum and applies only after its last shard
arrived, a trajectory states the policy version its
worker had applied when it started, admission matches
the stated staleness bound exactly, and thin evidence
is unknown, not a pass."""
import copy
import random
import unittest

from holds import (Verdict, check_rollout_weight_sync,
                   rollout_weight_sync_contract,
                   rollout_weight_sync_ok,
                   rollout_weight_sync_stats,
                   verify_rollout_weight_sync)
from dataframe_contracts import (
    ROLLOUT_WEIGHT_SYNC_SPEC, build_rollout_weight_sync)

KW = {field: ROLLOUT_WEIGHT_SYNC_SPEC[field]
      for field in ("model_revision",
                    "tokenizer_revision", "sync_mode",
                    "num_rollout_workers", "num_shards",
                    "weight_bytes", "max_staleness",
                    "initial_version")}


def record():
    return build_rollout_weight_sync(
        copy.deepcopy(ROLLOUT_WEIGHT_SYNC_SPEC))


def spec_for(**changes):
    spec = copy.deepcopy(ROLLOUT_WEIGHT_SYNC_SPEC)
    spec.update(changes)
    return spec


def kw_for(spec):
    return {field: spec[field] for field in KW}


def kinds(result):
    return [v["kind"] for v in result["violations"]]


class TestRolloutWeightSync(unittest.TestCase):
    def test_clean_record_passes_and_reports(self):
        result = verify_rollout_weight_sync(record(), **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["violations"], [])
        self.assertEqual(result["missing_evidence"], [])
        stats = result["stats"]
        self.assertEqual(stats["syncs"], 2)
        self.assertEqual(stats["shard_records"], 24)
        self.assertEqual(stats["trajectories"], 21)
        self.assertEqual(stats["admitted_trajectories"],
                         20)
        self.assertEqual(stats["dropped_trajectories"], 1)
        self.assertEqual(stats["final_worker_versions"],
                         [15, 15, 15])
        self.assertEqual(stats["final_version"], 15)
        self.assertEqual(stats["max_observed_staleness"],
                         2)
        self.assertAlmostEqual(
            stats["mean_admitted_staleness"], 1.55)
        self.assertEqual(stats["total_bytes_transferred"],
                         48000000)
        report = check_rollout_weight_sync(record(), **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 45)
        self.assertTrue(any("final_version=15" in note
                            for note in report.notes))
        ok, bad = rollout_weight_sync_ok(record(), **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_contract_factory(self):
        contract = rollout_weight_sync_contract(**KW)
        self.assertTrue(contract.requires(
            ROLLOUT_WEIGHT_SYNC_SPEC))
        self.assertFalse(contract.requires(
            {"num_rollout_workers": 0, "num_shards": 4}))
        self.assertTrue(contract.ensures(
            ROLLOUT_WEIGHT_SYNC_SPEC, record()))
        broken = record()
        broken["syncs"][0]["workers"][2][
            "applied_version"] = 10
        self.assertFalse(contract.ensures(
            ROLLOUT_WEIGHT_SYNC_SPEC, broken))

    def test_barrier_mode_clean(self):
        spec = spec_for(sync_mode="barrier")
        rec = build_rollout_weight_sync(
            copy.deepcopy(spec))
        result = verify_rollout_weight_sync(
            rec, **kw_for(spec))
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["stats"]["trajectories"],
                         19)

    def test_spanning_trajectory_fails_barrier(self):
        # The async record states trajectories spanning
        # each sync, pinned to the old version. Naming
        # the barrier policy over the same record fails.
        result = verify_rollout_weight_sync(
            record(), **{**KW, "sync_mode": "barrier"})
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("generation_during_sync",
                      kinds(result))
        self.assertIn("sync_mode_mismatch",
                      kinds(result))

    def test_partial_apply_names_worker(self):
        rec = record()
        rec["syncs"][1]["workers"][2][
            "applied_version"] = 12
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertEqual(result["verdict"], "fail")
        partial = [v for v in result["violations"]
                   if v["kind"] == "partial_apply"]
        self.assertEqual(len(partial), 1)
        self.assertEqual(partial[0]["worker"], 2)
        self.assertEqual(partial[0]["expected"], 15)
        self.assertEqual(partial[0]["actual"], 12)
        # The summary still claims the fleet moved.
        self.assertIn("final_versions_mismatch",
                      kinds(result))

    def test_apply_before_last_shard_fails(self):
        rec = record()
        worker = rec["syncs"][0]["workers"][0]
        worker["applied_at"] = \
            rec["syncs"][0]["started_at"] + 0.5
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("apply_before_shards_complete",
                      kinds(result))

    def test_missing_shard_fails(self):
        rec = record()
        rec["syncs"][0]["shards"] = [
            entry for entry in rec["syncs"][0]["shards"]
            if not (entry["worker"] == 1
                    and entry["shard"] == 3)]
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("missing_shard", kinds(result))

    def test_duplicate_shard_fails(self):
        rec = record()
        rec["syncs"][0]["shards"].append(
            dict(rec["syncs"][0]["shards"][0]))
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("duplicate_shard", kinds(result))

    def test_shard_checksum_mismatch_fails(self):
        rec = record()
        rec["syncs"][0]["shards"][0]["checksum"] = \
            "v10-shard0"
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("shard_checksum_mismatch",
                      kinds(result))

    def test_worker_checksum_mismatch_fails(self):
        rec = record()
        rec["syncs"][0]["workers"][0]["checksum"] = \
            "v10-full"
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("worker_checksum_mismatch",
                      kinds(result))

    def test_shard_bytes_sum_mismatch_fails(self):
        rec = record()
        for entry in rec["syncs"][0]["shards"]:
            if entry["worker"] == 0:
                entry["bytes"] //= 2
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("shard_bytes_mismatch",
                      kinds(result))
        self.assertIn("shard_bytes_inconsistent",
                      kinds(result))

    def test_missing_worker_fails(self):
        rec = record()
        rec["syncs"][0]["workers"] = [
            entry for entry in rec["syncs"][0]["workers"]
            if entry["worker"] != 2]
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("missing_worker", kinds(result))

    def test_completed_at_mismatch_fails(self):
        rec = record()
        rec["syncs"][0]["completed_at"] += 1.0
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("completed_at_mismatch",
                      kinds(result))

    def test_version_chain_break_fails(self):
        rec = record()
        rec["syncs"][1]["from_version"] = 11
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("version_chain_break",
                      kinds(result))

    def test_first_sync_must_start_at_initial(self):
        rec = record()
        rec["syncs"][0]["from_version"] = 9
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("version_chain_break",
                      kinds(result))

    def test_version_not_increasing_fails(self):
        rec = record()
        rec["syncs"][1]["to_version"] = 12
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("version_not_increasing",
                      kinds(result))

    def test_overlapping_syncs_fail(self):
        rec = record()
        rec["syncs"][1]["started_at"] = \
            rec["syncs"][0]["completed_at"] - 0.5
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("sync_overlap", kinds(result))

    def test_admitted_stale_fails(self):
        rec = record()
        dropped = [entry for entry in rec["trajectories"]
                   if not entry["admitted"]][0]
        dropped["admitted"] = True
        result = verify_rollout_weight_sync(rec, **KW)
        stale = [v for v in result["violations"]
                 if v["kind"] == "admitted_stale"]
        self.assertEqual(len(stale), 1)
        self.assertEqual(stale[0]["staleness"], 3)
        self.assertEqual(stale[0]["max_staleness"], 2)

    def test_dropped_fresh_fails(self):
        rec = record()
        rec["trajectories"][0]["admitted"] = False
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("dropped_fresh", kinds(result))

    def test_future_policy_fails(self):
        rec = record()
        entry = rec["trajectories"][0]
        entry["trainer_step_at_admission"] = \
            entry["policy_version"] - 1
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("future_policy", kinds(result))

    def test_early_version_claim_fails(self):
        # A trajectory that started before the first
        # sync claims the new version its worker had not
        # applied yet.
        rec = record()
        spanning = [entry for entry in rec["trajectories"]
                    if entry["policy_version"] == 10
                    and entry["started_at"] == 3.0][0]
        spanning["policy_version"] = 12
        result = verify_rollout_weight_sync(rec, **KW)
        claim = [v for v in result["violations"]
                 if v["kind"]
                 == "policy_version_not_active"]
        self.assertEqual(len(claim), 1)
        self.assertEqual(claim[0]["expected"], 10)
        self.assertEqual(claim[0]["actual"], 12)

    def test_late_old_version_claim_fails(self):
        # A trajectory starting after the last sync
        # still states the previous version.
        rec = record()
        latest = [entry for entry in rec["trajectories"]
                  if entry["policy_version"] == 15][0]
        latest["policy_version"] = 12
        latest["trainer_step_at_admission"] = 14
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("policy_version_not_active",
                      kinds(result))

    def test_duplicate_trajectory_fails(self):
        rec = record()
        rec["trajectories"].append(
            dict(rec["trajectories"][0]))
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("duplicate_trajectory",
                      kinds(result))

    def test_trajectory_worker_out_of_range_fails(self):
        rec = record()
        rec["trajectories"][0]["worker"] = 3
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("extra_worker", kinds(result))

    def test_trajectory_ending_before_start_fails(self):
        rec = record()
        entry = rec["trajectories"][0]
        entry["finished_at"] = entry["started_at"] - 1.0
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("malformed_trajectory",
                      kinds(result))

    def test_summary_mismatches_fail(self):
        for field, value, kind in (
                ("sync_count", 1, "sync_count_mismatch"),
                ("admitted_trajectories", 21,
                 "admitted_count_mismatch"),
                ("dropped_trajectories", 0,
                 "dropped_count_mismatch"),
                ("max_observed_staleness", 0,
                 "max_staleness_mismatch"),
                ("mean_admitted_staleness", 0.0,
                 "mean_staleness_mismatch"),
                ("total_bytes_transferred", 24000000,
                 "total_bytes_mismatch"),
                ("final_worker_versions", [15, 15, 12],
                 "final_versions_mismatch")):
            rec = record()
            rec[field] = value
            result = verify_rollout_weight_sync(rec, **KW)
            self.assertEqual(result["verdict"], "fail",
                             msg=field)
            self.assertIn(kind, kinds(result), msg=field)

    def test_revision_mismatch_fails(self):
        rec = record()
        rec["model_revision"] = "model-v8"
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertIn("model_revision_mismatch",
                      kinds(result))

    def test_thin_evidence_is_unknown(self):
        for field in ("model_revision", "sync_mode",
                      "num_shards", "weight_bytes",
                      "max_staleness", "initial_version",
                      "syncs", "trajectories",
                      "sync_count",
                      "final_worker_versions",
                      "admitted_trajectories",
                      "total_bytes_transferred"):
            rec = record()
            del rec[field]
            result = verify_rollout_weight_sync(rec, **KW)
            self.assertEqual(result["verdict"],
                             "unknown", msg=field)
            self.assertTrue(result["missing_evidence"],
                            msg=field)
            report = check_rollout_weight_sync(rec, **KW)
            self.assertEqual(report.verdict,
                             Verdict.UNKNOWN, msg=field)

    def test_thin_nested_evidence_is_unknown(self):
        rec = record()
        del rec["syncs"][0]["shards"][0]["checksum"]
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

        rec = record()
        del rec["syncs"][0]["workers"][0]["applied_at"]
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

        rec = record()
        del rec["trajectories"][0]["policy_version"]
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

        rec = record()
        del rec["syncs"][0]["trainer_shard_checksums"]
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_empty_syncs_and_trajectories_unknown(self):
        rec = record()
        rec["syncs"] = []
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        rec = record()
        rec["trajectories"] = []
        result = verify_rollout_weight_sync(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_non_dict_record_fails(self):
        result = verify_rollout_weight_sync([1, 2], **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(kinds(result),
                         ["malformed_record"])

    def test_bad_arguments_raise(self):
        for changes in ({"sync_mode": "delta"},
                        {"num_rollout_workers": 0},
                        {"num_shards": 0},
                        {"weight_bytes": 0},
                        {"max_staleness": -1},
                        {"initial_version": -1},
                        {"model_revision": ""}):
            with self.assertRaises(ValueError,
                                   msg=changes):
                verify_rollout_weight_sync(
                    record(), **{**KW, **changes})
        with self.assertRaises(ValueError):
            rollout_weight_sync_contract(
                **KW, tolerance=-1.0)

    def test_tolerance_allows_small_mean_shift(self):
        rec = record()
        rec["mean_admitted_staleness"] += 0.001
        result = verify_rollout_weight_sync(
            rec, **KW, tolerance=0.01)
        self.assertEqual(result["verdict"], "pass")
        strict = verify_rollout_weight_sync(rec, **KW)
        self.assertEqual(strict["verdict"], "fail")

    def test_stats_without_verdict_counts_violations(self):
        rec = record()
        rec["total_bytes_transferred"] = 0
        stats = rollout_weight_sync_stats(rec, **KW)
        self.assertEqual(stats["violations"], 1)
        self.assertEqual(stats["total_bytes_transferred"],
                         48000000)

    def test_report_names_every_violation(self):
        rec = record()
        rec["total_bytes_transferred"] = 0
        rec["model_revision"] = "model-v8"
        report = check_rollout_weight_sync(rec, **KW)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(
            report.counterexample["violation_count"], 2)
        self.assertTrue(any("really moved" in note
                            for note in report.notes))

    def test_zero_staleness_bound(self):
        spec = spec_for(max_staleness=0)
        rec = build_rollout_weight_sync(
            copy.deepcopy(spec))
        result = verify_rollout_weight_sync(
            rec, **kw_for(spec))
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(
            result["stats"]["max_observed_staleness"], 0)

    def test_seeded_fault_eval(self):
        # 300 seeded synthetic fleets: 1 to 4 workers,
        # 1 to 6 shards, either stated sync mode,
        # staleness bounds 0 to 3, 1 to 3 syncs, built
        # by the example builder. Clean records must
        # pass 300 of 300; each seeded fault must be
        # detected 300 of 300. The versions, checksums,
        # and times are synthetic, with no real trainer,
        # no real rollout workers, and no GPU.
        rng = random.Random(20270101)
        clean = 0
        detected = {"partial_apply": 0,
                    "stale_admitted": 0,
                    "version_claim": 0,
                    "shard_checksum": 0,
                    "bytes_understated": 0,
                    "revision_mismatch": 0}
        for _ in range(300):
            num_shards = rng.randint(1, 6)
            initial = rng.randint(0, 20)
            versions = []
            version = initial
            for _sync in range(rng.randint(1, 3)):
                version += rng.randint(1, 4)
                versions.append(version)
            spec = spec_for(
                sync_mode=rng.choice(
                    ["barrier", "async_pinned"]),
                num_rollout_workers=rng.randint(1, 4),
                num_shards=num_shards,
                weight_bytes=num_shards
                * rng.choice([1024, 4096, 1048576]),
                max_staleness=rng.randint(0, 3),
                initial_version=initial,
                sync_versions=versions)
            kw = kw_for(spec)
            base = build_rollout_weight_sync(
                copy.deepcopy(spec))
            if verify_rollout_weight_sync(
                    base, **kw)["verdict"] == "pass":
                clean += 1

            def fault(mutate):
                rec = copy.deepcopy(base)
                mutate(rec)
                return verify_rollout_weight_sync(
                    rec, **kw)["verdict"] == "fail"

            def partial_apply(rec):
                sync = rec["syncs"][-1]
                sync["workers"][-1]["applied_version"] = \
                    sync["from_version"]

            def stale_admitted(rec):
                for entry in rec["trajectories"]:
                    if not entry["admitted"]:
                        entry["admitted"] = True
                        return

            def version_claim(rec):
                rec["trajectories"][0][
                    "policy_version"] += 1

            def shard_checksum(rec):
                rec["syncs"][0]["shards"][0][
                    "checksum"] += "-other"

            def bytes_understated(rec):
                rec["total_bytes_transferred"] //= 2

            def revision_mismatch(rec):
                rec["model_revision"] += "-other"

            for name, mutate in (
                    ("partial_apply", partial_apply),
                    ("stale_admitted", stale_admitted),
                    ("version_claim", version_claim),
                    ("shard_checksum", shard_checksum),
                    ("bytes_understated",
                     bytes_understated),
                    ("revision_mismatch",
                     revision_mismatch)):
                if fault(mutate):
                    detected[name] += 1
        self.assertEqual(clean, 300)
        self.assertEqual(detected,
                         {name: 300 for name in detected})


if __name__ == "__main__":
    unittest.main()
