"""Pipeline parallel schedule contracts: a GPipe or 1F1B
trace follows the stated phase order on every stage,
every event starts at the earliest time its stage and
its activation or gradient dependencies allow, and the
makespan, idle time, bubble fraction, peak in flight
microbatches, and peak activation bytes recompute from
the stated stage times, and thin evidence is unknown,
not a pass."""
import copy
import random
import unittest

from holds import (Verdict, check_pipeline_parallel,
                   pipeline_parallel_contract,
                   pipeline_parallel_ok,
                   pipeline_parallel_stats,
                   verify_pipeline_parallel)
from dataframe_contracts import (PIPELINE_SPEC,
                                 build_pipeline_schedule)

KW = {field: PIPELINE_SPEC[field] for field in (
    "model_revision", "tokenizer_revision", "schedule",
    "num_stages", "num_microbatches", "comm_time",
    "forward_times", "backward_times",
    "activation_bytes")}


def record():
    return build_pipeline_schedule(
        copy.deepcopy(PIPELINE_SPEC))


def spec_for(**changes):
    spec = copy.deepcopy(PIPELINE_SPEC)
    spec.update(changes)
    return spec


def kw_for(spec):
    return {field: spec[field] for field in KW}


def kinds(result):
    return [v["kind"] for v in result["violations"]]


def find_event(rec, stage, phase, microbatch):
    for event in rec["events"]:
        if event["stage"] == stage \
                and event["phase"] == phase \
                and event["microbatch"] == microbatch:
            return event
    raise AssertionError("event not found")


class TestPipelineParallel(unittest.TestCase):
    def test_clean_trace_passes_and_reports(self):
        result = verify_pipeline_parallel(record(), **KW)
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["violations"], [])
        self.assertEqual(result["missing_evidence"], [])
        stats = result["stats"]
        self.assertEqual(stats["events"], 64)
        self.assertEqual(stats["stated_events"], 64)
        self.assertEqual(stats["makespan"], 56.0)
        self.assertEqual(stats["busy_times"],
                         [40.0, 32.0, 40.0, 24.0])
        self.assertEqual(stats["stage_idle_times"],
                         [16.0, 24.0, 16.0, 32.0])
        self.assertAlmostEqual(stats["bubble_fraction"],
                               88.0 / 224.0)
        self.assertEqual(stats["peak_inflight"],
                         [4, 3, 2, 1])
        self.assertEqual(
            stats["peak_activation_bytes"],
            [4194304, 6291456, 4194304, 1048576])
        self.assertEqual(
            stats["sum_stage_peak_activation_bytes"],
            15728640)
        self.assertEqual(stats["warmup_forwards"],
                         [4, 3, 2, 1])
        self.assertEqual(stats["gradient_scale"], 0.125)
        self.assertEqual(stats["optimizer_step_time"],
                         56.0)
        report = check_pipeline_parallel(record(), **KW)
        self.assertEqual(report.verdict, Verdict.TESTED)
        self.assertEqual(report.cases_run, 64)
        self.assertTrue(any("bubble_fraction=" in note
                            for note in report.notes))
        ok, bad = pipeline_parallel_ok(record(), **KW)
        self.assertTrue(ok)
        self.assertIsNone(bad)

    def test_contract_factory(self):
        contract = pipeline_parallel_contract(**KW)
        self.assertTrue(contract.requires(PIPELINE_SPEC))
        self.assertFalse(contract.requires(
            {"num_stages": 1, "num_microbatches": 8}))
        self.assertTrue(contract.ensures(PIPELINE_SPEC,
                                         record()))
        broken = record()
        broken["bubble_fraction"] = 0.0
        self.assertFalse(contract.ensures(PIPELINE_SPEC,
                                          broken))

    def test_equal_times_bubble_formula_both_schedules(self):
        # Unit forward and backward times, no
        # communication, 4 stages, 8 microbatches: the
        # makespan is 2 * (8 + 4 - 1) and the bubble
        # fraction is (4 - 1) / (8 + 4 - 1) under either
        # stated policy. The policies differ in the
        # activations held, not in this bubble.
        for schedule in ("gpipe", "1f1b"):
            spec = spec_for(schedule=schedule,
                            comm_time=0.0,
                            forward_times=[1.0] * 4,
                            backward_times=[1.0] * 4)
            rec = build_pipeline_schedule(
                copy.deepcopy(spec))
            result = verify_pipeline_parallel(
                rec, **kw_for(spec))
            self.assertEqual(result["verdict"], "pass",
                             schedule)
            self.assertEqual(result["stats"]["makespan"],
                             22.0)
            self.assertAlmostEqual(
                result["stats"]["bubble_fraction"], 3 / 11)
            self.assertEqual(
                result["stats"]["stage_idle_times"],
                [6.0] * 4)

    def test_gpipe_holds_every_activation(self):
        spec = spec_for(schedule="gpipe", comm_time=0.0,
                        forward_times=[1.0] * 4,
                        backward_times=[1.0] * 4)
        rec = build_pipeline_schedule(copy.deepcopy(spec))
        stats = pipeline_parallel_stats(rec, **kw_for(spec))
        self.assertEqual(stats["peak_inflight"],
                         [8, 8, 8, 8])
        self.assertEqual(stats["warmup_forwards"],
                         [8, 8, 8, 8])
        self.assertEqual(stats["cooldown_backwards"],
                         [8, 8, 8, 8])

    def test_1f1b_bounds_held_activations(self):
        spec = spec_for(comm_time=0.0,
                        forward_times=[1.0] * 4,
                        backward_times=[1.0] * 4)
        rec = build_pipeline_schedule(copy.deepcopy(spec))
        stats = pipeline_parallel_stats(rec, **kw_for(spec))
        self.assertEqual(stats["peak_inflight"],
                         [4, 3, 2, 1])
        self.assertEqual(stats["warmup_forwards"],
                         [4, 3, 2, 1])

    def test_communication_time_enters_dependencies(self):
        # Two stages, two microbatches, unit times, one
        # unit of communication each way: the last
        # backward on stage 0 ends at 8 and half the
        # stage time is idle.
        spec = spec_for(num_stages=2, num_microbatches=2,
                        comm_time=1.0,
                        forward_times=[1.0, 1.0],
                        backward_times=[1.0, 1.0],
                        activation_bytes=[10, 20])
        rec = build_pipeline_schedule(copy.deepcopy(spec))
        result = verify_pipeline_parallel(rec,
                                          **kw_for(spec))
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["stats"]["makespan"], 8.0)
        self.assertEqual(result["stats"]["bubble_fraction"],
                         0.5)
        self.assertEqual(result["stats"]["peak_inflight"],
                         [2, 1])

    def test_single_microbatch_passes(self):
        spec = spec_for(num_microbatches=1)
        rec = build_pipeline_schedule(copy.deepcopy(spec))
        result = verify_pipeline_parallel(rec,
                                          **kw_for(spec))
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["stats"]["peak_inflight"],
                         [1, 1, 1, 1])
        self.assertEqual(result["stats"]["events"], 8)

    def test_fewer_microbatches_than_stages_passes(self):
        # Warmup is capped at the microbatch count, so a
        # short batch under 1F1B states the flush order it
        # actually runs.
        spec = spec_for(num_microbatches=2)
        rec = build_pipeline_schedule(copy.deepcopy(spec))
        result = verify_pipeline_parallel(rec,
                                          **kw_for(spec))
        self.assertEqual(result["verdict"], "pass")
        self.assertEqual(result["stats"]["warmup_forwards"],
                         [2, 2, 2, 1])

    def test_geometry_sweep_both_schedules(self):
        for schedule in ("gpipe", "1f1b"):
            for stages in range(2, 7):
                for microbatches in range(1, 13):
                    spec = spec_for(
                        schedule=schedule,
                        num_stages=stages,
                        num_microbatches=microbatches,
                        comm_time=0.25,
                        forward_times=[1.0 + 0.1 * stage
                                       for stage
                                       in range(stages)],
                        backward_times=[1.5] * stages,
                        activation_bytes=[1024] * stages)
                    rec = build_pipeline_schedule(
                        copy.deepcopy(spec))
                    result = verify_pipeline_parallel(
                        rec, **kw_for(spec))
                    self.assertEqual(
                        result["verdict"], "pass",
                        (schedule, stages, microbatches))

    def test_gpipe_trace_labelled_1f1b_fails(self):
        spec = spec_for(schedule="gpipe")
        rec = build_pipeline_schedule(copy.deepcopy(spec))
        rec["schedule"] = "1f1b"
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("phase_sequence_mismatch",
                      kinds(result))
        self.assertIn("inflight_bound_exceeded",
                      kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"]
                 == "inflight_bound_exceeded"][0]
        self.assertEqual(named["stage"], 0)
        self.assertEqual(named["peak_inflight"], 8)
        self.assertEqual(named["bound"], 4)

    def test_bubble_understated_fails(self):
        rec = record()
        rec["bubble_fraction"] = 0.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(kinds(result),
                         ["bubble_fraction_mismatch"])
        self.assertAlmostEqual(
            result["violations"][0]["expected"],
            88.0 / 224.0)

    def test_idle_time_understated_fails(self):
        rec = record()
        rec["stage_idle_times"][3] = 0.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(kinds(result),
                         ["idle_time_mismatch"])
        self.assertEqual(result["violations"][0]["stage"],
                         3)
        self.assertEqual(
            result["violations"][0]["expected"], 32.0)

    def test_makespan_understated_fails(self):
        rec = record()
        rec["makespan"] -= 4.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(kinds(result),
                         ["makespan_mismatch"])
        self.assertEqual(
            result["violations"][0]["expected"], 56.0)

    def test_utilization_overstated_fails(self):
        rec = record()
        rec["stage_utilizations"][3] = 1.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(kinds(result),
                         ["utilization_mismatch"])
        self.assertAlmostEqual(
            result["violations"][0]["expected"], 24.0 / 56.0)

    def test_peak_inflight_understated_fails(self):
        rec = record()
        rec["peak_inflight"][0] = 2
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(kinds(result),
                         ["peak_inflight_mismatch"])
        self.assertEqual(
            result["violations"][0]["expected"], 4)

    def test_peak_activation_bytes_understated_fails(self):
        rec = record()
        rec["peak_activation_bytes"][1] //= 2
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(
            kinds(result),
            ["peak_activation_bytes_mismatch"])
        self.assertEqual(
            result["violations"][0]["expected"], 6291456)

    def test_warmup_mismatch_fails(self):
        rec = record()
        rec["warmup_forwards"] = [3, 2, 1, 0]
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(kinds(result),
                         ["warmup_mismatch"] * 4)

    def test_cooldown_mismatch_fails(self):
        rec = record()
        rec["cooldown_backwards"][0] = 0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(kinds(result),
                         ["cooldown_mismatch"])

    def test_gradient_scale_wrong_fails(self):
        # Averaging over stages instead of microbatches
        # rescales the effective learning rate.
        rec = record()
        rec["gradient_scale"] = 1.0 / 4
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(kinds(result),
                         ["gradient_scale_mismatch"])
        self.assertEqual(
            result["violations"][0]["expected"], 0.125)

    def test_optimizer_step_early_fails(self):
        rec = record()
        rec["optimizer_step_time"] = 50.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(kinds(result),
                         ["optimizer_step_mismatch"])
        self.assertEqual(
            result["violations"][0]["expected"], 56.0)

    def test_delayed_event_fails(self):
        rec = record()
        event = find_event(rec, 0, "forward", 0)
        event["start"] += 1.0
        event["end"] += 1.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("event_time_mismatch", kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"] == "event_time_mismatch"][0]
        self.assertEqual(named["expected_start"], 0.0)

    def test_duration_mismatch_fails(self):
        rec = record()
        event = find_event(rec, 3, "forward", 0)
        event["end"] += 1.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("duration_mismatch", kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"] == "duration_mismatch"][0]
        self.assertEqual(named["expected_duration"], 1.0)

    def test_backward_before_gradient_fails(self):
        rec = record()
        event = find_event(rec, 0, "backward", 0)
        event["start"] -= 1.0
        event["end"] -= 1.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("dependency_violation",
                      kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"] == "dependency_violation"]
        self.assertTrue(any(v["dependency_stage"] == 1
                            for v in named))

    def test_forward_before_activation_fails(self):
        rec = record()
        event = find_event(rec, 1, "forward", 0)
        event["start"] = 0.0
        event["end"] = 2.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("dependency_violation",
                      kinds(result))
        named = [v for v in result["violations"]
                 if v["kind"] == "dependency_violation"
                 and v["stage"] == 1][0]
        self.assertEqual(named["ready_at"], 3.5)

    def test_stage_overlap_fails(self):
        rec = record()
        event = find_event(rec, 0, "forward", 1)
        event["start"] = 1.0
        event["end"] = 4.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("stage_overlap", kinds(result))

    def test_duplicate_event_fails(self):
        rec = record()
        rec["events"].append(dict(rec["events"][0]))
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("duplicate_event", kinds(result))

    def test_missing_event_fails(self):
        rec = record()
        rec["events"] = rec["events"][:-1]
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertIn("missing_event", kinds(result))

    def test_extra_event_fails(self):
        rec = record()
        rec["events"].append(
            {"stage": 4, "microbatch": 0,
             "phase": "forward", "start": 0.0, "end": 1.0})
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("extra_event", kinds(result))

    def test_invalid_phase_fails(self):
        rec = record()
        rec["events"][0]["phase"] = "sideways"
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("malformed_event", kinds(result))

    def test_bool_time_fails(self):
        rec = record()
        rec["events"][0]["start"] = True
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("malformed_event", kinds(result))

    def test_negative_start_fails(self):
        rec = record()
        event = find_event(rec, 0, "forward", 0)
        event["start"] = -3.0
        event["end"] = 0.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("malformed_event", kinds(result))

    def test_end_not_after_start_fails(self):
        rec = record()
        event = find_event(rec, 0, "forward", 0)
        event["end"] = event["start"]
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("malformed_event", kinds(result))

    def test_revision_mismatch_fails(self):
        rec = record()
        rec["model_revision"] = "model-v8"
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(kinds(result),
                         ["model_revision_mismatch"])

    def test_schedule_mismatch_fails(self):
        rec = record()
        rec["schedule"] = "gpipe"
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("schedule_mismatch", kinds(result))

    def test_forward_times_mismatch_fails(self):
        rec = record()
        rec["forward_times"] = [1.0, 1.0, 1.0, 1.0]
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("forward_times_mismatch",
                      kinds(result))

    def test_comm_time_mismatch_fails(self):
        rec = record()
        rec["comm_time"] = 0.0
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("comm_time_mismatch", kinds(result))

    def test_activation_bytes_mismatch_fails(self):
        rec = record()
        rec["activation_bytes"][0] = 1
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("activation_bytes_mismatch",
                      kinds(result))

    def test_summary_wrong_length_fails(self):
        rec = record()
        rec["peak_inflight"] = [4, 3]
        result = verify_pipeline_parallel(rec, **KW)
        self.assertIn("peak_inflight_mismatch",
                      kinds(result))

    def test_missing_summary_unknown_not_pass(self):
        rec = record()
        del rec["bubble_fraction"]
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        ok, bad = pipeline_parallel_ok(rec, **KW)
        self.assertFalse(ok)
        self.assertEqual(bad["kind"],
                         "insufficient_evidence")
        report = check_pipeline_parallel(rec, **KW)
        self.assertEqual(report.verdict, Verdict.UNKNOWN)

    def test_missing_event_field_unknown_not_pass(self):
        rec = record()
        del rec["events"][0]["start"]
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")
        self.assertTrue(any("does not state start" in text
                            for text
                            in result["missing_evidence"]))

    def test_empty_events_unknown_not_pass(self):
        rec = record()
        rec["events"] = []
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_missing_revision_unknown_not_pass(self):
        rec = record()
        del rec["tokenizer_revision"]
        result = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(result["verdict"], "unknown")

    def test_non_dict_record_fails(self):
        result = verify_pipeline_parallel([1, 2], **KW)
        self.assertEqual(result["verdict"], "fail")
        self.assertEqual(kinds(result),
                         ["malformed_record"])

    def test_bad_arguments_raise(self):
        for changes in ({"num_stages": 1},
                        {"num_microbatches": 0},
                        {"schedule": "interleaved"},
                        {"comm_time": -0.5},
                        {"forward_times": [1.0, 2.0]},
                        {"backward_times": [2.0, 0.0, 3.0,
                                            2.0]},
                        {"activation_bytes": [1, 2, 3,
                                              True]},
                        {"model_revision": ""}):
            with self.assertRaises(ValueError, msg=changes):
                verify_pipeline_parallel(
                    record(), **{**KW, **changes})
        with self.assertRaises(ValueError):
            pipeline_parallel_contract(
                **KW, tolerance=-1.0)

    def test_tolerance_allows_small_shift(self):
        rec = record()
        event = find_event(rec, 3, "backward", 7)
        event["start"] += 0.001
        event["end"] += 0.001
        result = verify_pipeline_parallel(
            rec, **KW, tolerance=0.01)
        self.assertEqual(result["verdict"], "pass")
        strict = verify_pipeline_parallel(rec, **KW)
        self.assertEqual(strict["verdict"], "fail")

    def test_stats_without_verdict_counts_violations(self):
        rec = record()
        rec["bubble_fraction"] = 0.0
        stats = pipeline_parallel_stats(rec, **KW)
        self.assertEqual(stats["violations"], 1)
        self.assertAlmostEqual(stats["bubble_fraction"],
                               88.0 / 224.0)

    def test_report_names_every_violation(self):
        rec = record()
        rec["bubble_fraction"] = 0.0
        rec["model_revision"] = "model-v8"
        report = check_pipeline_parallel(rec, **KW)
        self.assertEqual(report.verdict, Verdict.FAILED)
        self.assertEqual(
            report.counterexample["violation_count"], 2)
        self.assertTrue(any("hardware really" in note
                            for note in report.notes))

    def test_seeded_fault_eval(self):
        # 300 seeded synthetic geometries: 2 to 5 stages,
        # 2 to 16 microbatches, either stated schedule,
        # stage times and communication drawn from small
        # sets, built by the example builder. Clean traces
        # must pass 300 of 300; each seeded fault must be
        # detected 300 of 300. The times are synthetic,
        # with no real model and no GPU.
        rng = random.Random(20270101)
        clean = 0
        detected = {"bubble_understated": 0,
                    "peak_understated": 0,
                    "event_delayed": 0,
                    "backward_early": 0,
                    "makespan_understated": 0,
                    "revision_mismatch": 0}
        for _ in range(300):
            stages = rng.randint(2, 5)
            spec = spec_for(
                schedule=rng.choice(["gpipe", "1f1b"]),
                num_stages=stages,
                num_microbatches=rng.randint(2, 16),
                comm_time=rng.choice([0.0, 0.25, 0.5]),
                forward_times=[
                    rng.choice([0.5, 1.0, 1.5, 2.0])
                    for _stage in range(stages)],
                backward_times=[
                    rng.choice([0.5, 1.0, 1.5, 2.0, 3.0])
                    for _stage in range(stages)],
                activation_bytes=[
                    rng.choice([1024, 4096, 1048576])
                    for _stage in range(stages)])
            kw = kw_for(spec)
            base = build_pipeline_schedule(
                copy.deepcopy(spec))
            if verify_pipeline_parallel(
                    base, **kw)["verdict"] == "pass":
                clean += 1

            def fault(mutate):
                rec = copy.deepcopy(base)
                mutate(rec)
                return verify_pipeline_parallel(
                    rec, **kw)["verdict"] == "fail"

            def bubble_understated(rec):
                rec["bubble_fraction"] = 0.0

            def peak_understated(rec):
                rec["peak_inflight"][0] -= 1

            def event_delayed(rec):
                event = find_event(rec, 0, "forward", 0)
                event["start"] += 0.25
                event["end"] += 0.25

            def backward_early(rec):
                event = find_event(rec, 0, "backward", 0)
                event["start"] -= 0.25
                event["end"] -= 0.25

            def makespan_understated(rec):
                rec["makespan"] -= 0.25

            def revision_mismatch(rec):
                rec["model_revision"] += "-other"

            for name, mutate in (
                    ("bubble_understated",
                     bubble_understated),
                    ("peak_understated", peak_understated),
                    ("event_delayed", event_delayed),
                    ("backward_early", backward_early),
                    ("makespan_understated",
                     makespan_understated),
                    ("revision_mismatch",
                     revision_mismatch)):
                if fault(mutate):
                    detected[name] += 1
        self.assertEqual(clean, 300)
        self.assertEqual(detected,
                         {name: 300 for name in detected})


if __name__ == "__main__":
    unittest.main()
