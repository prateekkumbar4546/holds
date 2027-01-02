"""Contracts for Python data code: prove within bounds, or find the
counterexample.

The idea is simple. A function carries a short contract: what it
requires of its inputs and what it ensures about its output. Review
the contract, not the implementation. Then this library either

- proves the contract by exhaustive search over a stated bounded
  domain (verdict PROVED_BOUNDED, with the domain size in the report),
- tests it with seeded random search plus shrinking
  (verdict TESTED, with the case count and seed),
- finds a concrete counterexample (verdict FAILED), or
- shows the contract is vacuous, meaning it accepts perturbed wrong
  outputs and therefore proves nothing (verdict VACUOUS).

No verdict overstates the evidence. A bounded proof is a proof over
that domain only. Random testing is testing, not proof. The report
says which one you got, every time.

Dataframe shaped data gets its own contracts in holds.frames:
train/test separation with no shared id, group, or time overlap,
schema, target leakage, point-in-time correctness, join
cardinality with exact output row prediction, deduplication
and idempotency, aggregation conservation, distribution drift against a
reference batch, referential integrity between a child
table and its parent, reconciliation between two
independently produced tables, freshness of the latest
row overall and per expected group as of a stated time, and
value domains (allowed values, numeric ranges, string
patterns, and null policy) per column, ordering of
stated column chains within each row (created, paid,
shipped, delivered; p10, p50, p90), and cross-field
implications within each row (delivered implies a delivery
time, a refund no larger than the amount paid), intervals
that never overlap within a group and never break coverage by
more than a stated gap, monotonic sequences within each
group (a cumulative counter never resets, a remaining quota
never refills), and cadence within each group (successive
events never sit more than a stated gap apart, so a feed
that stalled and recovered cannot hide the hole behind a
fresh latest row), over plain dict rows, and schema
evolution between two stated schema versions (backward,
forward, or full compatibility, with every breaking change
named by field and a rename reported as the removal and
addition it is), as-of joins (each left row matched to the
right row the stated direction picks for its key, so a
future row, a stale pick, and a match past its tolerance
fail naming the left row), and rolling windows (an output
column is exactly the stated aggregate over the previous
stated number of rows of its group, the current row
included only when stated and warm-up rows null until
enough history exists, so a centered or lookahead window,
an off by one window, and history leaking across a group
boundary fail naming the row), and lag features (an output
column is exactly the value from the stated number of rows
earlier in the same group, warm-up rows null, so a forgotten
shift copying the current row, a shift the wrong way copying
a future row, and history leaking across a group boundary
fail naming the source row), and categorical drift (a
category column stays within stated bounds of a reference
batch: unseen categories as a share of the current batch,
vanished categories as a share of the reference when stated,
and total variation distance between the two mixes, so an
upstream rename, a retired segment, and a mix that walked
with no label new or missing fail naming the column), and nucleus truncation (the kept
candidates of a sampling distribution are the smallest set
of highest probability candidates reaching a stated top_p,
renormalized to sum to 1, so dropping the crossing
candidate, keeping one too many, keeping a low probability
candidate over a higher one, and forgetting to renormalize
fail naming the group and the masses), and constrained
decoding (a grammar mask applied before sampling, with
temperature and top-p after the mask, the mask version
pinned to the schema version, the mask recomputed per
state, no reachable dead end or EOS trap inside the token
budget, and forced tokens counted honestly, so a mask
after sampling, a stale mask, version drift, an empty
mask, unreachable EOS, and a masked token sampled fail
naming each violation, and thin evidence is unknown), and LoRA
adapter merge (a merged weight equals base plus alpha over
rank times B at A, recomputed cell by cell, pinned to the
stated base model and tokenizer revisions, rank, alpha,
scaling, target modules, dtype, and device, unmerging
restores the base, and the adapter is not still active
after the merge, so serving cannot apply the update twice,
and thin evidence is unknown), and speculative decoding
(a draft token accepted exactly when its uniform draw sits
below min(1, p over q), a rejection resampled from the
residual norm(max(0, p minus q)) with later draft tokens
discarded, a bonus token from the target when every draft
token is accepted, emitted tokens equal to the accepted
prefix plus one, positions consecutive across rounds, and
thin evidence is unknown), and prefix cache (a paged KV
cache snapshot where block tokens equal the request tokens
at that position, the same prefix lives in one physical
block under a consistent hash chain, reference counts
recompute from the live requests, hits form a leading
prefix of full blocks with cached tokens recomputing from
them, only unreferenced blocks are evicted, and thin
evidence is unknown), and mixture of experts routing
(assignments are the top k experts by router probability,
gate weights renormalize the selected mass to 1, capacity
per expert recomputes from the capacity factor, admission
runs in token order until each expert buffer fills with
the rest dropped, expert loads and the auxiliary load
balancing loss recompute from the assignments, and thin
evidence is unknown), and pipeline parallel schedules (a
GPipe or 1F1B trace follows the stated phase order on
every stage, every event starts at the earliest time its
stage and its activation or gradient dependencies allow,
and the makespan, idle time, bubble fraction, peak in
flight microbatches, and peak activation bytes recompute
from the stated stage times, and thin evidence is
unknown), and rollout weight sync for reinforcement
learning post-training (syncs chain from the initial
version to strictly newer versions, every rollout worker
receives every weight shard with the trainer checksum
and applies only after its last shard arrived, a
trajectory states the policy version its worker had
applied when it started, admission matches the stated
staleness bound exactly, and thin evidence is unknown),
and gradient accumulation windows (microbatch weights
recompute under the stated token mean or microbatch
mean normalization over the window that ran, a partial
final window scales by itself, gradients are zeroed
before each window, clipping runs once on the
accumulated gradient, and the optimizer steps once per
window at the warmup schedule rate, and thin evidence
is unknown).

Standard library only. Runs on a laptop.
"""
from .core import (
    Contract,
    ContractViolation,
    Verdict,
    Report,
    contract,
    check,
    prove_bounded,
    ints,
    floats,
    lists_of_ints,
)
from .frames import (
    aggregation_contract,
    aggregation_ok,
    aggregation_stats,
    check_aggregation,
    check_drift,
    check_dedupe,
    check_idempotent,
    check_join,
    check_leakage,
    check_point_in_time,
    check_unique,
    dedupe_contract,
    dedupe_ok,
    dedupe_stats,
    drift_contract,
    drift_ok,
    drift_stats,
    check_foreign_key,
    foreign_key_contract,
    foreign_key_ok,
    foreign_key_stats,
    check_reconciliation,
    reconciliation_contract,
    reconciliation_ok,
    reconciliation_stats,
    check_domain,
    domain_contract,
    domain_ok,
    domain_stats,
    check_freshness,
    check_implication,
    check_ordering,
    freshness_contract,
    freshness_ok,
    freshness_stats,
    idempotency_contract,
    idempotent_ok,
    implication_contract,
    implication_ok,
    implication_stats,
    check_interval,
    interval_contract,
    interval_ok,
    interval_stats,
    check_monotonic,
    monotonic_contract,
    monotonic_ok,
    monotonic_stats,
    cadence_contract,
    cadence_ok,
    cadence_stats,
    check_cadence,
    check_schema_evolution,
    as_of_join_contract,
    as_of_join_ok,
    as_of_join_stats,
    check_as_of_join,
    rolling_contract,
    rolling_ok,
    rolling_stats,
    check_rolling,
    lag_contract,
    lag_ok,
    lag_stats,
    check_lag,
    category_drift_contract,
    category_drift_ok,
    category_drift_stats,
    check_category_drift,
    nucleus_contract,
    nucleus_ok,
    nucleus_stats,
    check_nucleus,
    constrained_decoding_contract,
    constrained_decoding_ok,
    constrained_decoding_stats,
    check_constrained_decoding,
    verify_constrained_decoding,
    lora_merge_contract,
    lora_merge_ok,
    speculative_decoding_contract,
    speculative_decoding_ok,
    speculative_decoding_stats,
    check_speculative_decoding,
    verify_speculative_decoding,
    prefix_cache_contract,
    prefix_cache_ok,
    prefix_cache_stats,
    check_prefix_cache,
    verify_prefix_cache,
    moe_routing_contract,
    moe_routing_ok,
    moe_routing_stats,
    check_moe_routing,
    verify_moe_routing,
    pipeline_parallel_contract,
    pipeline_parallel_ok,
    pipeline_parallel_stats,
    check_pipeline_parallel,
    verify_pipeline_parallel,
    rollout_weight_sync_contract,
    rollout_weight_sync_ok,
    rollout_weight_sync_stats,
    check_rollout_weight_sync,
    verify_rollout_weight_sync,
    gradient_accumulation_contract,
    gradient_accumulation_ok,
    gradient_accumulation_stats,
    check_gradient_accumulation,
    verify_gradient_accumulation,
    lora_merge_stats,
    check_lora_merge,
    verify_lora_merge,
    schema_evolution_contract,
    schema_evolution_ok,
    schema_evolution_stats,
    ordering_contract,
    ordering_ok,
    ordering_stats,
    join_cardinality,
    join_contract,
    join_stats,
    unique_contract,
    unique_keys,
    check_schema,
    check_separation,
    is_separated,
    leakage_contract,
    leakage_free,
    point_in_time_contract,
    point_in_time_ok,
    schema_contract,
    schema_holds,
    separation_contract,
)

__version__ = "0.31.0"
__all__ = [
    "Contract",
    "ContractViolation",
    "Verdict",
    "Report",
    "contract",
    "check",
    "prove_bounded",
    "ints",
    "floats",
    "lists_of_ints",
    "is_separated",
    "schema_holds",
    "leakage_free",
    "separation_contract",
    "schema_contract",
    "leakage_contract",
    "check_separation",
    "check_schema",
    "check_leakage",
    "point_in_time_ok",
    "point_in_time_contract",
    "check_point_in_time",
    "unique_keys",
    "unique_contract",
    "check_unique",
    "dedupe_stats",
    "dedupe_ok",
    "dedupe_contract",
    "check_dedupe",
    "idempotent_ok",
    "idempotency_contract",
    "check_idempotent",
    "join_stats",
    "aggregation_stats",
    "aggregation_ok",
    "aggregation_contract",
    "check_aggregation",
    "drift_stats",
    "drift_ok",
    "drift_contract",
    "check_drift",
    "foreign_key_stats",
    "foreign_key_ok",
    "foreign_key_contract",
    "check_foreign_key",
    "reconciliation_stats",
    "reconciliation_ok",
    "reconciliation_contract",
    "check_reconciliation",
    "freshness_stats",
    "freshness_ok",
    "freshness_contract",
    "check_freshness",
    "domain_stats",
    "domain_ok",
    "domain_contract",
    "check_domain",
    "ordering_stats",
    "ordering_ok",
    "ordering_contract",
    "check_ordering",
    "implication_stats",
    "implication_ok",
    "implication_contract",
    "check_implication",
    "interval_stats",
    "interval_ok",
    "interval_contract",
    "check_interval",
    "monotonic_stats",
    "monotonic_ok",
    "monotonic_contract",
    "check_monotonic",
    "cadence_stats",
    "cadence_ok",
    "cadence_contract",
    "check_cadence",
    "schema_evolution_stats",
    "schema_evolution_ok",
    "schema_evolution_contract",
    "check_schema_evolution",
    "as_of_join_stats",
    "as_of_join_ok",
    "as_of_join_contract",
    "check_as_of_join",
    "rolling_stats",
    "rolling_ok",
    "rolling_contract",
    "check_rolling",
    "lag_stats",
    "lag_ok",
    "lag_contract",
    "check_lag",
    "category_drift_contract",
    "category_drift_ok",
    "category_drift_stats",
    "check_category_drift",
    "nucleus_contract",
    "nucleus_ok",
    "nucleus_stats",
    "check_nucleus",
    "constrained_decoding_contract",
    "constrained_decoding_ok",
    "constrained_decoding_stats",
    "check_constrained_decoding",
    "verify_constrained_decoding",
    "lora_merge_contract",
    "lora_merge_ok",
    "lora_merge_stats",
    "check_lora_merge",
    "verify_lora_merge",
    "speculative_decoding_contract",
    "speculative_decoding_ok",
    "speculative_decoding_stats",
    "check_speculative_decoding",
    "verify_speculative_decoding",
    "prefix_cache_contract",
    "prefix_cache_ok",
    "prefix_cache_stats",
    "check_prefix_cache",
    "verify_prefix_cache",
    "moe_routing_contract",
    "moe_routing_ok",
    "moe_routing_stats",
    "check_moe_routing",
    "verify_moe_routing",
    "pipeline_parallel_contract",
    "pipeline_parallel_ok",
    "pipeline_parallel_stats",
    "check_pipeline_parallel",
    "verify_pipeline_parallel",
    "rollout_weight_sync_contract",
    "rollout_weight_sync_ok",
    "rollout_weight_sync_stats",
    "check_rollout_weight_sync",
    "verify_rollout_weight_sync",
    "gradient_accumulation_contract",
    "gradient_accumulation_ok",
    "gradient_accumulation_stats",
    "check_gradient_accumulation",
    "verify_gradient_accumulation",
    "join_cardinality",
    "join_contract",
    "check_join",
    "__version__",
]
