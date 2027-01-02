# Changelog

## 0.31.0

- Gradient accumulation window contracts in
  `holds.frames`: `verify_gradient_accumulation`,
  `gradient_accumulation_ok`,
  `gradient_accumulation_stats`,
  `gradient_accumulation_contract`, and
  `check_gradient_accumulation` verify a declared
  accumulation record against stated model and
  tokenizer revisions, normalization mode,
  accumulation steps, sequences per microbatch,
  maximum sequence length, base learning rate, warmup
  steps, maximum gradient norm, and initial optimizer
  step. Under the token mean mode a microbatch weight
  is its valid tokens over the window valid tokens,
  and under the microbatch mean mode it is one over
  the microbatches in the window, so averaging
  microbatch means over uneven token counts while
  claiming a token mean fails naming the microbatch.
  The denominator is the window that ran, never the
  stated accumulation count: a partial final window
  scales by its own microbatches and tokens, and a
  partial window anywhere but last fails as a dropped
  microbatch. Gradients must zero after the previous
  step and before each window, clipping runs once on
  the accumulated gradient after the last microbatch
  with coefficient min(1, maximum norm over the
  accumulated norm), and the optimizer steps exactly
  once per window after clipping at the linear warmup
  rate stated for that optimizer step, so stepping or
  advancing the schedule per microbatch, clipping per
  microbatch, and skipping clipping past the bound
  all fail naming the window. Microbatch and window
  ids and optimizer steps run consecutively from the
  stated initial step, microbatch intervals do not
  overlap, and the window and microbatch counts,
  optimizer steps, total valid tokens and sequences,
  partial windows, token mean loss, final optimizer
  step, and effective batch sequences must recompute
  from the record. Loss normalization by sequence
  count with variable sequences per microbatch,
  accumulation across data parallel ranks, and
  schedules past linear warmup are different policies
  and need a different contract. Every violation
  found is named, not just the first. Thin evidence
  (no revision, mode, accumulation count, geometry,
  rate, warmup, norm bound, initial step, windows, or
  summaries, a window or microbatch without its
  fields) returns unknown with the missing evidence
  named, never a pass; malformed records (a window or
  microbatch id out of sequence, a bool where a count
  belongs, a negative loss or norm, a microbatch
  ending at or before it starts) fail.
  `gradient_accumulation_stats` reports window and
  microbatch counts, optimizer steps, total valid
  tokens and sequences, partial and clipped window
  counts, token mean loss, final optimizer step,
  effective batch sequences, and the largest
  accumulated norm, without a verdict. Whether the
  stated loss sums came from the stated tokens,
  whether the gradients really accumulated without an
  early step, and whether the optimizer really
  stepped at the stated rate are outside what these
  numbers can settle; the report note says so.
- Worked example: three full windows of four
  microbatches and a partial final window of two,
  eight sequences per microbatch with varying valid
  tokens under token mean normalization, two windows
  clipping and two not, in
  `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three gradient accumulation
  faults added (a partial final window scaled by the
  full accumulation count, the optimizer stepping
  inside a window, clipping skipped past the bound),
  84 of 84 caught. Seeded random eval in the tests:
  300 seeded synthetic runs with clean records pass
  300 of 300, a norm exactly at the clip bound
  passes 300 of 300, and a partial window scaled by
  the full count, a premature optimizer step, skipped
  clipping, gradients not zeroed, a learning rate
  ahead of the schedule, an understated mean loss,
  and a revision mismatch are each detected in 300 of
  300 cases with their named kinds. The eval losses,
  norms, and times are synthetic, with no real model,
  no real optimizer, and no GPU.
- Tests: 828 total (41 new gradient accumulation
  tests), 4 SMT tests skip when z3-solver is absent.

## 0.30.0

- Rollout weight sync contracts for reinforcement
  learning post-training in `holds.frames`:
  `verify_rollout_weight_sync`,
  `rollout_weight_sync_ok`,
  `rollout_weight_sync_stats`,
  `rollout_weight_sync_contract`, and
  `check_rollout_weight_sync` verify a declared sync
  record against stated model and tokenizer revisions,
  sync mode, rollout worker and shard counts, weight
  bytes per worker, maximum staleness, and initial
  version. A policy version is a trainer step count,
  and syncs must chain from the initial version to
  strictly newer versions without overlapping, so a
  skipped or replayed version fails naming the sync.
  Every worker must receive every shard exactly once,
  the shard bytes for one shard index agreeing across
  workers and summing per worker to the stated weight
  bytes, with each shard checksum matching the trainer
  checksum for that shard. A worker applies a sync
  only after its last shard arrived and states the new
  version and the trainer checksum when it applies,
  and the sync completes when the last worker applies,
  so applying before the shards complete and
  generating with a mix of two versions, and one
  worker left on the old version while the final
  version summary claims the fleet moved, both fail
  naming the worker. A trajectory must state the
  policy version its worker had applied when it
  started, so under the async pinned mode a trajectory
  spanning a sync keeps the old version and
  relabelling it with the new one fails, while under
  the barrier mode no trajectory interval overlaps a
  sync window. Admission is exact: a trajectory is
  admitted exactly when the trainer step at admission
  minus its policy version sits between zero and the
  stated maximum staleness, so admitted stale work and
  silently dropped fresh work both fail naming the
  trajectory and its staleness. The sync count, final
  version per worker, admitted and dropped counts,
  largest and mean admitted staleness, and total bytes
  transferred must recompute from the record. Partial
  or delta weight updates, version schemes that are
  not trainer step counts, and admission rules with
  sampling or prioritization are different policies
  and need a different contract. Every violation found
  is named, not just the first. Thin evidence (no
  revision, mode, worker or shard count, weight bytes,
  staleness bound, initial version, syncs,
  trajectories, or summaries, a sync without its
  versions, checksums, times, shards, or workers, a
  shard, worker, or trajectory without its fields)
  returns unknown with the missing evidence named,
  never a pass; malformed records (a duplicated or
  missing shard, worker, or trajectory id, a worker or
  shard outside the stated range, a bool where a count
  belongs, a negative time, a trajectory ending before
  it starts) fail. `rollout_weight_sync_stats` reports
  sync, shard record, and trajectory counts, admitted
  and dropped counts, final version per worker,
  largest and mean admitted staleness, and total bytes
  transferred, without a verdict. Whether the stated
  checksums are the checksums of the tensors that
  really moved, whether a worker really generated with
  the version it states, and whether the trainer
  really admitted the trajectories it states are
  outside what these numbers can settle; the report
  note says so.
- Worked example: three rollout workers generating at
  version 10 while the trainer steps to 12 and then
  15, four shards per sync, one trajectory spanning
  each sync pinned to the old version, and one stale
  trajectory dropped past the staleness bound of two,
  in `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three rollout weight sync
  faults added (one worker left on the old version,
  stale work admitted past the bound, a trajectory
  relabelled with a version its worker had not applied
  when it started), 81 of 81 caught. Seeded random eval
  in the tests: 300 seeded synthetic fleets with clean
  records pass 300 of 300, and a partial apply, stale
  work admitted, a wrong version claim, a flipped
  shard checksum, understated bytes transferred, and a
  revision mismatch are each detected in 300 of 300
  cases. The eval versions, checksums, and times are
  synthetic, with no real trainer, no real rollout
  workers, and no GPU.
- Tests: 787 total (37 new rollout weight sync
  tests), 4 SMT tests skip when z3-solver is absent.

## 0.29.0

- Pipeline parallel schedule contracts in
  `holds.frames`: `verify_pipeline_parallel`,
  `pipeline_parallel_ok`, `pipeline_parallel_stats`,
  `pipeline_parallel_contract`, and
  `check_pipeline_parallel` verify a GPipe or 1F1B
  schedule trace against stated model and tokenizer
  revisions, stage and microbatch counts, communication
  time between neighbouring stages, forward and backward
  time per stage, and activation bytes per microbatch
  per stage. Each stage must follow the stated phase
  order, GPipe running every forward before any backward
  and 1F1B warming up with the forwards from that stage
  to the end of the pipeline (capped at the microbatch
  count), then alternating one backward and one forward,
  then cooling down with the remaining backwards, so a
  GPipe flush naming 1F1B fails naming the stage. Every
  event must start at the earliest time its stage order
  and dependencies allow, a forward needing the previous
  stage forward for the same microbatch plus
  communication and a backward needing its own forward
  and the next stage backward plus communication, and
  run for the stated stage time, so a backward starting
  before its gradient arrives, overlapping events on one
  stage, and a delayed event fail naming the stage,
  microbatch, and phase. The makespan, idle time and
  utilization per stage, bubble fraction, peak in flight
  microbatches, peak activation bytes, warmup and
  cooldown counts, gradient scale, and optimizer step
  time must recompute from the geometry, and the peak
  held activations recomputed from the stated times must
  stay inside the bound the named policy promises, so a
  bubble stated at zero, a memory peak stated below the
  activations really held, and an optimizer step before
  the last backward finishes fail beside the recomputed
  numbers. Interleaved or virtual pipeline schedules,
  zero bubble schedules, and hardware jitter beyond the
  stated tolerance are different policies and need a
  different contract. Every violation found is named, not
  just the first. Thin evidence (no revision, schedule,
  stage or microbatch count, communication time, stage
  times, activation bytes, events, or summaries, an event
  without its stage, microbatch, phase, start, or end)
  returns unknown with the missing evidence named, never
  a pass; malformed records (a duplicated, missing, or
  out of range event, a phase that is neither forward nor
  backward, a bool or negative time, an event ending at
  or before it starts) fail.
  `pipeline_parallel_stats` reports stage and microbatch
  counts, event count, makespan, busy and idle time,
  bubble fraction, utilization, peak in flight
  microbatches and peak activation bytes per stage, the
  sum of the per stage peaks, warmup and cooldown counts,
  gradient scale, and optimizer step time, without a
  verdict. Whether the stated stage times are the times
  the hardware really took, whether the activations held
  are the tensors the forward pass really produced, and
  whether the optimizer really waited for the stated step
  time are outside what these numbers can settle; the
  report note says so.
- Worked example: four stages streaming eight
  microbatches under 1F1B with unequal stage times and a
  stated communication time, peak held activations of
  four, three, two, and one microbatches by stage, in
  `examples/dataframe_contracts.py`. With unit stage
  times and no communication the tests check the textbook
  bubble fraction of stages minus one over microbatches
  plus stages minus one under both policies.
- Seeded-bug benchmark: three pipeline parallel faults
  added (a GPipe flush naming 1F1B, a bubble fraction
  stated at zero, peak held activations stated at half),
  78 of 78 caught. Seeded random eval in the tests: 300
  seeded synthetic geometries with clean traces pass 300
  of 300, and an understated bubble, an understated peak,
  a delayed event, an early backward, an understated
  makespan, and a revision mismatch are each detected in
  300 of 300 cases. The eval times are synthetic, with no
  real model and no GPU.
- Tests: 750 total (48 new pipeline parallel tests), 4
  SMT tests skip when z3-solver is absent.

## 0.28.0

- Mixture of experts (MoE) routing contracts in
  `holds.frames`: `verify_moe_routing`,
  `moe_routing_ok`, `moe_routing_stats`,
  `moe_routing_contract`, and `check_moe_routing` verify
  a routed batch against stated model and tokenizer
  revisions, expert count, top k, and capacity factor.
  Assignments must be the top k experts by router
  probability, in descending order, with a tie at the
  boundary allowed either way, so routing outside the
  top k fails naming the token, the worst selected
  expert, and the best unselected one. Gate weights must
  renormalize the selected router probabilities to sum
  to 1 within a stated tolerance (default 1e-6), so raw
  router probabilities stated as weights fail naming the
  expected weight. Capacity per expert must recompute as
  the capacity factor times the assignments per expert
  at perfect balance, rounded up and at least 1.
  Admission runs in token order, then assignment order,
  until each expert buffer fills, each admitted
  assignment stating its slot and a dropped assignment
  stating none, so admitting past capacity, dropping
  while an expert still had room, and a slot that does
  not match the order of admission fail. The admitted
  load per expert, the admitted and dropped counts, and
  the auxiliary load balancing loss (the number of
  experts times the sum of assigned fraction times mean
  router probability per expert) must recompute from the
  assignments. A dropless policy, expert choice routing,
  or unrenormalized gate weights are different policies
  and need a different contract. Every violation found
  is named, not just the first. Thin evidence (no
  revision, expert count, top k, capacity factor or
  capacity, tokens, expert loads, admitted or dropped
  counts, or auxiliary loss, a token without its id,
  router probabilities, or assignments, an assignment
  without its expert, weight, admitted flag, or slot)
  returns unknown with the missing evidence named, never
  a pass; malformed records (router probabilities of the
  wrong length, outside 0 to 1, or not summing to 1, a
  bool where a probability belongs, a duplicated token
  id, an expert outside the stated range, the same
  expert assigned twice to one token) fail.
  `moe_routing_stats` reports token, expert, and
  assignment counts, capacity per expert, admitted and
  dropped counts and drop rate, admitted loads and
  assigned counts per expert, largest and mean load,
  load imbalance, buffer utilization, and the recomputed
  auxiliary loss, without a verdict. Whether the stated
  router probabilities are the ones the model actually
  produced, whether the expert outputs were really
  combined with the stated weights, and whether a
  dropped token really bypassed its expert are outside
  what these numbers can settle; the report note says
  so.
- Worked example: eight tokens routing to their top two
  of four experts at a capacity factor of 1.0, with the
  last assignment to each of the two busiest experts
  dropped under capacity, in
  `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three MoE routing faults added
  (admitting past expert capacity, gate weights not
  renormalized, routing outside the top k), 75 of 75
  caught. Seeded random eval in the tests: 300 seeded
  synthetic batches with clean routing pass 300 of 300,
  and a perturbed gate weight, a wrong expert, a
  drifting expert load, an overstated capacity, a wrong
  auxiliary loss, and a revision mismatch are each
  detected in 300 of 300 cases. The eval probabilities
  are synthetic, with no real model and no GPU.
- Tests: 702 total (49 new MoE routing tests), 4 SMT
  tests skip when z3-solver is absent.

## 0.27.0

- Prefix (KV) cache contracts in `holds.frames`:
  `verify_prefix_cache`, `prefix_cache_ok`,
  `prefix_cache_stats`, `prefix_cache_contract`, and
  `check_prefix_cache` verify a paged prefix cache
  snapshot against stated model and tokenizer revisions,
  block size, and capacity in blocks. Every block must
  hold exactly the request tokens at its position, so
  reusing a block for a different prompt fails naming the
  request, position, and expected tokens. The same
  prefix must live in one physical block: two blocks
  with the same prefix hash fail as a duplicated prefix,
  different parents or tokens under one hash fail as a
  collision, and the same parent and tokens under two
  hashes fail as inconsistent. Each block parent hash
  must be the previous block hash in every request that
  uses it, with None for a first block; hash identity is
  judged over full blocks only, since a partial block
  hash is provisional while the block can still grow.
  Reference counts must recompute from the live requests
  in the snapshot. Cache hits must form a leading prefix
  of full blocks, cached tokens must recompute as the
  leading hit blocks times the block size, and computed
  tokens as the rest. Only full blocks are shareable in
  the stated paged model: a partial block held by two
  requests, sitting idle in the cache, or claimed as a
  hit fails, and a shared block stated writable fails.
  Evictions must state a reference count of zero and
  name a block no live request references and the
  snapshot no longer holds, and holding more blocks than
  capacity fails. Every violation found is named, not
  just the first. Thin evidence (no revision, block
  size, capacity, blocks, requests, or evictions field,
  a block without its id, tokens, reference count, or
  hashes, a request without its id, tokens, blocks, or
  cached and computed counts, a block entry without its
  hit flag, an eviction without its reference count)
  returns unknown with the missing evidence named, never
  a pass; malformed records (bool or negative token ids,
  a block longer than the block size, duplicated block
  or request ids, a reference to a block the snapshot
  does not hold) fail. `prefix_cache_stats` reports
  block, capacity, and request counts, request, cached,
  and computed token counts, the cache hit rate, block
  references, shared and idle block counts, evictions,
  and capacity utilization, without a verdict. Whether
  the tensors inside a block are the ones the model
  actually computed for those tokens, whether a block
  flagged as a hit was really resident before the
  request arrived rather than computed and relabelled,
  and whether the stated hashes came from the hash
  function the engine claims are outside what these
  numbers can settle; the report note says so.
- Worked example: three requests sharing a four token
  opening block, two of them sharing the next block as
  well, each ending in a private partial block, in
  `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three prefix cache faults added
  (storing a shared prefix twice, a reference count
  drifting from the live requests, evicting a block
  still in use), 72 of 72 caught. Seeded random eval in
  the tests: 300 seeded synthetic snapshots with shared
  prefixes pass 300 of 300, and a flipped block token, a
  duplicated prefix block, a drifting reference count,
  an eviction of a block in use, overstated cached
  tokens, and a revision mismatch are each detected in
  300 of 300 cases. The eval tokens are synthetic, with
  no real model, no GPU, and no real KV tensors.
- Tests: 653 total (56 new prefix cache tests), 4 SMT
  tests skip when z3-solver is absent.

## 0.26.0

- Speculative decoding contracts in `holds.frames`:
  `verify_speculative_decoding`,
  `speculative_decoding_ok`,
  `speculative_decoding_stats`,
  `speculative_decoding_contract`, and
  `check_speculative_decoding` verify a draft and
  target trace against stated draft model, target
  model, and tokenizer revisions and a stated gamma.
  A draft token must be accepted exactly when its
  uniform draw sits below min(1, p over q) for the
  stated draft and target distributions, so accepting
  a rejection anyway and rejecting a certain accept
  fail naming the round, step, threshold, and draw.
  The first rejection stops the round: the stated
  residual distribution must recompute as norm(max(0,
  p minus q)) within a stated tolerance (default
  1e-6), the resampled token must sit inside its
  support, and no later draft token may be examined
  or emitted. An all accepted round must state its
  bonus target distribution and a bonus token inside
  its support, and a bonus token after a rejection
  fails. Emitted tokens must be the accepted prefix
  plus exactly one replacement or bonus token,
  positions must run consecutively within and across
  rounds, the mode must state sampling, and with an
  end of sequence token stated nothing may be emitted
  after it. Every violation found is named, not just
  the first. Thin evidence (no revision, mode, gamma,
  or rounds, a round without its start position,
  draft tokens, steps, or emitted tokens, a step
  without its distributions, uniform draw, or
  accepted flag, a rejection without its residual or
  resampled token, or an all accepted round without
  its bonus distribution or bonus token) returns
  unknown with the missing evidence named, never a
  pass; malformed distributions, uniform draws
  outside [0, 1), and draft tokens at probability
  zero under the draft distribution fail.
  `speculative_decoding_stats` reports round, draft,
  examined, accepted, and emitted counts, rejected
  rounds, bonus tokens, the acceptance rate, and
  tokens per round, without a verdict. Whether the
  stated distributions are the ones the models
  actually produced, whether the uniform draws were
  drawn fairly, and whether the resampled and bonus
  tokens were drawn from their distributions rather
  than picked from inside their support are outside
  what these numbers can settle; the report note
  says so.
- Worked example: two rounds at gamma 3, the first
  rejecting its second draft token and resampling
  from the residual, the second accepting all three
  and adding the bonus token, in
  `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three speculative decoding
  faults added (accepting a rejected draft token,
  resampling from outside the residual, emitting a
  discarded draft token), 69 of 69 caught. Seeded
  random eval in the tests: 300 seeded synthetic
  traces with clean rounds pass 300 of 300, and an
  acceptance flip, a resample outside the residual,
  an emitted discarded token, a bonus token outside
  the target, a position gap, and a revision mismatch
  are each detected in 300 of 300 cases where the
  faulty record differs from the clean one. The eval
  distributions are synthetic, with no real model and
  no GPU.
- Tests: 597 total (17 new speculative decoding
  tests), 4 SMT tests skip when z3-solver is absent.

## 0.25.0

- LoRA adapter merge contracts in `holds.frames`:
  `verify_lora_merge`, `lora_merge_ok`,
  `lora_merge_contract`, and `check_lora_merge` verify
  a merge record against a stated base model revision,
  tokenizer revision, rank, alpha, target modules,
  dtype, and device. The merged weight must equal base
  plus alpha over rank times B at A, recomputed cell by
  cell within a stated tolerance (default 1e-6), so
  merging with alpha instead of alpha over rank and a
  perturbed merged cell fail naming the module, the
  worst cell, and the expected value beside the actual
  one. The record states its scaling, which must be
  alpha over rank, and the adapter shapes must carry
  the stated rank and line up with the base shape.
  Every target module must appear exactly once and no
  other module may appear. Unmerging must restore the
  base within the same tolerance, and a merged record
  with the adapter still active fails, because serving
  would apply the update twice, once folded in and
  once live. Every violation found is named, not just
  the first. Thin evidence (no revision, rank, alpha,
  scaling, target modules, dtype, device, merged or
  adapter active flag, no modules, or no unmerged
  weight) returns unknown with the missing evidence
  named, never a pass; malformed matrices fail.
  `lora_merge_stats` reports module and target counts,
  rank, alpha, scaling, base, adapter, and merged
  parameter counts, and the largest merge and unmerge
  errors, without a verdict. Whether the adapter was
  trained well, whether the stated base weights are
  the real checkpoint rather than a copy, and whether
  serving loads this record rather than another one
  are outside what these numbers can settle; the
  report note says so.
- Worked example: a rank 2 adapter over the query and
  value projections merged at scaling 2 with the input
  weights conserved, in
  `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three LoRA merge faults added
  (alpha applied instead of alpha over rank, adapter
  still active after merging, unmerge keeping the
  merged weight), 66 of 66 caught. Seeded random eval
  in the tests: 300 seeded synthetic adapters with
  clean merges pass 300 of 300, and wrong scaling,
  adapter still active, unmerge not restoring the
  base, base revision mismatch, a perturbed merged
  cell, and dtype mismatch are each detected in 300
  of 300 cases where the faulty record differs from
  the clean one. The eval matrices are synthetic, with
  no real model and no GPU.
- Tests: 580 total (18 new LoRA merge tests), 4 SMT
  tests skip when z3-solver is absent.

## 0.24.0

- Constrained decoding (grammar mask) contracts in
  `holds.frames`: `verify_constrained_decoding`,
  `constrained_decoding_ok`,
  `constrained_decoding_contract`, and
  `check_constrained_decoding` verify a decoding trace
  against a stated schema version and token budget. The
  mask must run before sampling with masked tokens at
  zero probability or -inf logit in the stated probs or
  logits (a finite logit at or below -50 counts as
  -inf), temperature and top-p must run after the mask,
  the mask version must stay pinned to the schema
  version, and the mask must be recomputed for each
  state, so a mask after sampling, a transform before
  the mask, a stale mask, version drift, and a masked
  token sampled or still carrying mass fail naming the
  step and state. With grammar transitions stated, every
  reachable state must offer a valid continuation and a
  path to EOS, the shortest EOS path must fit the stated
  max_tokens budget from the first state and from each
  visited state, allowed tokens must have a transition,
  and the trace must end in EOS or an accepting state,
  so an empty mask dead end, a trap state, and EOS
  outside the budget fail naming the state. A forced
  token must carry logprob zero or state a forced flag.
  Every violation found is named, not just the first.
  Thin evidence (no pipeline order, no mask version or
  mask state, no probs or logits, no transitions, a
  prefix that stops before EOS) returns unknown with the
  missing evidence named, never a pass; malformed steps
  fail. `constrained_decoding_stats` reports steps,
  states visited and reachable, forced steps, the
  smallest allowed set, the EOS step, and the shortest
  EOS path, without a verdict. Whether the grammar
  matches the schema it claims to encode, and whether
  the stated transitions are the real grammar rather
  than a simplified copy, are outside what these rows
  can settle; the report note says so.
- Worked example: a grammar constrained JSON object
  trace with the mask applied before sampling and the
  input steps conserved, in
  `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three constrained decoding
  faults added (mask after sampling, stale mask, mask
  version drift), 63 of 63 caught. Seeded random eval
  in the tests: 300 seeded simulated layered grammars
  with clean traces pass 300 of 300, and mask after
  sampling, stale mask, empty mask, unreachable EOS,
  version drift, and masked token sampled are each
  detected in 300 of 300 cases where the faulty trace
  differs from the clean one. The eval masks are
  simulated, not a real grammar engine.
- Tests: 562 total (19 new constrained decoding
  tests), 4 SMT tests skip when z3-solver is absent.

## 0.23.0

- Nucleus (top-p) truncation contracts in `holds.frames`:
  `nucleus_ok`, `nucleus_contract`, and `check_nucleus`
  verify that the kept candidates of a sampling
  distribution are the smallest set of highest
  probability candidates reaching a stated `top_p`, per
  group when a group column is stated, renormalized to
  sum to 1 when a renormalized column is stated. Domain
  contracts judge each probability on its own and
  ordering contracts judge columns within a row; neither
  recomputes the nucleus, so dropping the candidate that
  crosses the threshold, keeping one candidate too many,
  keeping a low probability candidate over a higher one,
  forgetting to renormalize (which leaves the kept
  values summing to the kept mass and biases every
  sampler and logprob computed from them), and
  truncating logits or other numbers that never summed
  to 1 passed both and fail here, naming the group, the
  masses, and the boundary rows. A tie at the boundary
  passes either way, a kept zero probability candidate
  is not minimal, an empty candidate list fails as no
  evidence, and a bool, NaN, or a probability outside 0
  to 1 fails instead of being skipped. Arithmetic is
  exact rational arithmetic with a stated tolerance
  (default 1e-9) on the mass, the threshold crossing,
  and the renormalized values, because probabilities
  arrive rounded; a `top_p` outside (0, 1] or a
  tolerance outside [0, 1) raises ValueError instead of
  stating nothing. `nucleus_stats` reports the candidate
  and kept counts, the total, kept, and dropped mass,
  the boundary probabilities, and the renormalized kept
  mass per group, without a verdict. Whether `top_p`
  and the probabilities were the right ones, and whether
  the candidate list was the full vocabulary or a
  shortlist with a missing tail, are outside what these
  rows can settle; the report note says so.
- Worked example: next token candidates for two prompts
  truncated to their nucleus at top_p 0.9 and
  renormalized, with conservation of the input
  probabilities, in `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three nucleus truncation faults
  added (crossing candidate dropped, one candidate too
  many, renormalization forgotten), 60 of 60 caught.
  Seeded random eval in the tests: 300 seeded
  distributions over 3 to 12 candidates with top_p
  between 0.5 and 0.99 truncated correctly pass 300 of
  300, dropping the crossing candidate is detected in
  300 of 300 cases, and keeping one candidate too many
  and forgetting to renormalize are each detected in
  284 of 284 cases where the output differs from the
  correct one beyond the stated tolerance.
- Tests: 543 total (18 new nucleus truncation tests), 4
  SMT tests skip when z3-solver is absent.

## 0.22.0

- Categorical drift contracts in `holds.frames`:
  `category_drift_ok`, `category_drift_contract`, and
  `check_category_drift` compare the category shares of a
  current batch against a reference batch, column by
  column. Numeric drift judges numbers against a reference
  and domain contracts judge values against a stated
  allowed list; neither compares the shares of two
  batches, so an upstream rename inventing a label no
  encoder was fitted on, a filter retiring a segment whose
  reports then read zero instead of missing, and a mix
  that walked with no label new or missing passed both and
  fail here, naming the column and the evidence. The
  bounds are the unseen share of the current batch (zero
  by default, so one renamed label fails, with the unseen
  categories, their shares, and the row each first arrived
  on), the vanished share of the reference batch when a
  bound is stated (opt-in, because a rare category
  missing from a small batch can be ordinary sampling),
  and total variation distance between the two mixes, the
  share of the batch that would have to change category
  to restore the reference mix. A value exactly at a bound
  passes, compared in exact rational arithmetic, and
  batches below `min_rows` fail as insufficient evidence
  instead of passing quietly. Category values compare by
  repr, so 1, True, 1.0, and "1" are four different
  categories and an upstream cast is a rename; None is a
  category like any other, so a null surge is mix shift
  rather than skipped rows, and NaN, infinity, or a
  container value fails with the side, row, and column
  named. A bound outside 0 to 1 raises ValueError instead
  of stating nothing. `category_drift_stats` reports the
  per-category counts and shares on both sides, the
  unseen and vanished categories, both fractions, total
  variation, and the category whose share moved most,
  without a verdict. The bounds are the contract, not a
  significance test, and the check is univariate per
  column, so combinations changing while each column
  keeps its mix, and whether the reference was the right
  reference, are outside what these rows can settle; the
  report note says so. `category_drift_contract`
  snapshots the reference when the contract is built, so
  later mutation cannot rewrite it.
- Worked example: a payment mix published only while its
  categories stay within stated bounds of a reference
  batch, in `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three categorical drift faults
  added (method renamed upstream, method dropped, mix
  walked toward one method), 57 of 57 caught. Seeded
  random eval in the tests: 300 seeded reference batches
  with the same category counts shuffled pass 300 of 300,
  a renamed label is detected in 300 of 300 cases, and a
  mix shift moving half of every other label into the
  first is detected in 300 of 300 cases where its output
  differs from the clean batch, against a stated total
  variation bound of 0.1 in that eval.
- Tests: 525 total (18 new categorical drift tests), 4
  SMT tests skip when z3-solver is absent.

## 0.21.0

- Lag feature contracts in `holds.frames`: `lag_ok`,
  `lag_contract`, and `check_lag` verify that an output
  column is exactly the value from the stated number of
  rows earlier in the same group, in row order. Rolling
  recomputes an aggregate over a stated window and point
  in time checks when a feature was observed; neither
  judges the plain copy, so a forgotten shift carrying
  the current row, a shift the wrong way carrying a
  future row, and history leaking across a group boundary
  passed both and fail here, naming the row, its group,
  the source row, and the expected copy beside the
  actual one. The first stated number of rows of each
  group are warm-up and must carry null, so a warm-up
  filled with zero fails, and a null past the warm-up
  fails the other way. A null source value copies as
  null and counts as computed, which keeps missing
  history distinguishable from no history in the stats,
  while a NaN source value fails, since it names no
  value a later row can copy. The copy is exact, same
  type and equal value, so 1 lagged as 1.0 or True fails
  and categorical values copy the same way. Rows are
  judged in the order given and never reordered, so row
  order is the statement. `group_cols` names whose
  history it is, with the whole table one group when
  none is stated; group values compare by repr, so 1,
  True, 1.0, and "1" are four different groups, a None
  group is a group like any other, and a NaN group value
  fails. A missing column fails however the values look,
  and an empty batch fails as no evidence unless
  `allow_empty=True` states otherwise. A statement that
  contradicts itself, such as a lag of zero rows or an
  output column that would overwrite the value or a
  group column, raises ValueError instead of failing
  every batch. `lag_stats` reports the group count,
  computed, warm-up, and unjudged row counts, null
  source count, and mismatch, warm-up violation, missing
  output, and invalid value counts, without a verdict.
  A correct lag is not thereby a correct feature, since
  the values copied can be wrong, the rows can arrive in
  the wrong order, and history before the first row
  given is outside what these rows can settle; the
  report note says so. `lag_contract` snapshots the
  statement when the contract is built, so later
  mutation cannot rewrite it.
- Worked example: daily store sales carrying the
  previous day as a feature, first day per store null,
  paired with input conservation, in
  `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three lag faults added
  (forgotten shift, yesterday ignoring the store,
  warm-up filled with zero), 54 of 54 caught. Seeded
  random eval in the tests: 300 seeded tables lagged
  correctly pass 300 of 300, and a forgotten shift is
  detected in 290 of 290 cases where its output differs
  from the correct one.
- Citation: the preprint reference now cites the Zenodo
  concept DOI 10.5281/zenodo.25696001, which resolves to
  the latest version, with the latest version DOI
  10.5281/zenodo.25696885 noted beside it. The DOI
  previously cited as the concept DOI,
  10.5281/zenodo.25696002, is the first version DOI;
  both version records report the same concept DOI.
- Tests: 507 total (19 new lag tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.20.0

- Rolling window contracts in `holds.frames`: `rolling_ok`,
  `rolling_contract`, and `check_rolling` verify that an
  output column is exactly the stated aggregate (sum,
  count, mean, min, max) over the previous stated number
  of rows of the same group in row order, recomputed in
  exact rational arithmetic. Point in time checks when a
  feature was observed and as-of join checks which past
  row it was copied from; neither recomputes the window a
  rolling feature claims to summarize, so a centered or
  lookahead window, a window one row too wide or too
  narrow, and history leaking across a group boundary
  passed both and fail here, naming the row, its group,
  the window rows, and the expected output beside the
  actual one. The current row is included only when
  `include_current=True` states so, excluded by default,
  so folding the current row into its own history fails
  against the stated window. `min_periods` states how
  many contributing observations a window must hold before
  the output may be a number, the full window by default;
  below it the output must be null, so a warm-up row
  filled with zero or a partial mean fails, and a null
  past the warm-up fails the other way. `nulls="skip"`
  states that a null value occupies a window slot without
  contributing, counting toward neither the aggregate nor
  `min_periods`, and count counts the non-null values in
  the window; `nulls="fail"` states that any null value
  fails with its row named, and rows whose window holds
  such a value are counted unjudged rather than judged
  against a window nobody stated. Rows are judged in the
  order given and never reordered, so row order is the
  statement. `group_cols` names whose history it is, with
  the whole table one group when none is stated; group
  values compare by repr, so 1, True, 1.0, and "1" are
  four different groups, a None group is a group like any
  other, and a NaN group value fails. Float outputs may
  differ by a stated relative tolerance (default 1e-9),
  because a mean like 5/3 has no exact float form, and
  int outputs must be exact. A bool, string, NaN, or
  infinity fails under either null policy instead of
  being skipped, a missing column fails however the
  values look, and an empty batch fails as no evidence
  unless `allow_empty=True` states otherwise. A statement
  that contradicts itself, such as a window of no rows, a
  `min_periods` above the window, or an output column
  that would overwrite the value or a group column,
  raises ValueError instead of failing every batch.
  `rolling_stats` reports the group count, computed,
  warm-up, and unjudged row counts, null input count,
  mismatch, warm-up violation, missing output, null
  violation, and invalid value counts, and the largest
  absolute difference from the recomputed window as an
  exact Fraction, without a verdict. A correct window is
  not thereby a correct feature, since the values
  summarized can be wrong, the rows can arrive in the
  wrong order, and history before the first row given is
  outside what these rows can settle; the report note
  says so. `rolling_contract` snapshots the statement
  when the contract is built, so later mutation cannot
  rewrite it.
- Worked example: daily store sales carrying the previous
  three days as a feature, current day excluded and
  warm-up days null, paired with input conservation, in
  `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three rolling faults added
  (centered window, history ignoring the store, warm-up
  filled with zero), 51 of 51 caught. Seeded random eval
  in the tests: 300 seeded tables computed correctly pass
  300 of 300, and a variant folding the current row into
  the window is detected in 246 of 246 cases where its
  output differs from the correct one.
- Tests: 488 total (28 new rolling tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.19.0

- As-of join contracts in `holds.frames`: `as_of_join_ok`,
  `as_of_join_contract`, and `check_as_of_join` verify that
  a joined table is exactly the stated as-of join of a left
  table against a right table, each left row matched to the
  right row the stated direction picks for its key. Point
  in time checks the timestamp a joined row carries and
  join cardinality checks fanout; neither checks the picked
  row is the eligible row it should be, so a future row
  picked by a backward join, an older row picked while a
  newer eligible row exists, and a match past its tolerance
  passed both and fail here, naming the left row, its key,
  the expected matched time and right row, and the actual
  one. `direction="backward"` states the latest right row
  at or before the left row, `"forward"` the earliest at
  or after it, and `"nearest"` the closest either way with
  ties breaking to the earlier row, stated rather than
  left to sort order. `allow_exact_matches=False` refuses a
  right row sitting exactly at the left time. `tolerance`
  states the largest match distance allowed, boundary
  included, in the units of the times (a number for
  numeric times, a timedelta for datetimes); the best
  eligible row beyond it means no match, and the joined
  row must carry a null matched time and null values,
  while `require_match=True` states every left row must
  match. `on` names the key columns on the left and
  `right_on` the matching columns on the right when they
  differ, composite keys included. The joined output
  carries one row per left row, in order, with the left
  fields untouched apart from the stated matched time
  column and value columns, so a dropped, duplicated,
  reordered, or edited left row fails as a conservation
  failure, the matched value must come from the chosen
  right row, an unmatched row carrying a value fails, and
  right rows tied at the chosen time carrying different
  values fail as ambiguous, since which one a rerun picks
  is unstated. Key values compare by repr, so 1, True,
  1.0, and "1" are four different keys, a key containing
  None matches nothing, SQL style, and a NaN key fails on
  either side. Times are numbers compared in exact
  rational arithmetic or dates and datetimes; a null time,
  bool, string, NaN, or infinity fails with the side and
  row named instead of being skipped, mixed kinds fail as
  incomparable, and an empty left table fails as no
  evidence unless `allow_empty=True` states otherwise. A
  statement that contradicts itself, such as an unknown
  direction, a zero tolerance beside exact matches
  refused, or a matched time column that would overwrite
  a left column, raises ValueError instead of failing
  every join. `as_of_join_stats` reports the left, right,
  and joined row counts, distinct left keys, expected
  matched and unmatched rows, exact, missed, wrong,
  future, beyond tolerance, and ambiguous match counts,
  duplicate chosen times, null key rows per side, and the
  smallest and largest expected match distances without a
  verdict. A correct match is not thereby a correct value,
  since the chosen right row can carry a wrong payload
  this check faithfully copies, and a right table missing
  the row that should have matched makes the older row
  the latest eligible one; the report note says so.
  `as_of_join_contract` snapshots the statement when the
  contract is built, so later mutation cannot rewrite it.
- Worked example: orders priced from a price history as of
  the order day, each carrying the latest price effective
  at or before it and at most 30 days old, nulls where no
  price is that fresh, in
  `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three as-of join faults added
  (future price picked, earliest price instead of latest
  eligible, tolerance ignored), 48 of 48 caught. Seeded
  random eval in the tests: 300 seeded table pairs joined
  correctly pass 300 of 300, and a forward join picking
  the next row instead is detected in 242 of 242 cases
  where its output differs from the correct join.
- Tests: 460 total (43 new as-of join tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.18.0

- Schema evolution contracts in `holds.frames`:
  `schema_evolution_ok`, `schema_evolution_contract`, and
  `check_schema_evolution` check a new schema version
  against the old for backward compatibility (a reader of
  the new schema can read data written under the old),
  forward compatibility (a reader of the old schema can
  read data written under the new), or both, with the
  counterexample naming every breaking change with its
  field and the direction it breaks. A schema is a dict of
  field name to field statement: a bare type, type name, or
  tuple of them is a required field, nullable only when the
  null type is stated, as in `schema_holds`; a dict states
  `type` and, as needed, `required` (False means the field
  may be absent), `nullable` (True means the field may be
  present as null, a different statement from absent), and
  `default`, the value a reader fills when data written
  under the other version lacks the field. Types come from
  a closed set stated as type objects or names (bool, int,
  float, decimal, str, bytes, date, datetime, any, null),
  and a type outside it raises ValueError instead of being
  guessed at. The rules are exact. An added optional field
  breaks neither direction. An added required field breaks
  backward unless the new schema states a default. A
  removed optional field breaks neither direction. A
  removed required field breaks forward unless the old
  schema states a default. Making an optional field
  required breaks backward and making a required field
  optional breaks forward, each rescued by a default on the
  side that must fill the absence. Tightening nullable to
  non-nullable breaks backward, since old data may carry
  null; loosening it breaks forward, since new data may.
  Type widening breaks forward and type narrowing breaks
  backward under a closed lattice: a type widens to itself
  and to any, and int widens to float and to decimal, and
  nothing else widens, so a bool is not an int, a float and
  a decimal accept neither values of the other, a date is
  not a datetime, and str and bytes do not widen to each
  other. A union widens member by member, a union of int
  and float to float accepts the same values and breaks
  neither direction, and a type change neither widening
  nor narrowing breaks both. A renamed field is a removal
  beside an addition, reported as exactly that with no
  alias guessed from similar names or matching types, so
  renaming a required field breaks both directions and
  renaming an optional field breaks neither while still
  being named in the change list. Readers are assumed to
  ignore fields they do not know, which is what makes an
  added field forward compatible;
  `unknown_fields="reject"` states strict readers, under
  which an added field also breaks forward and a removed
  field also breaks backward. Both direction answers are
  always computed and carried in the stats and the
  counterexample, so stating one direction never hides the
  other. A statement that contradicts itself, such as a
  default the field itself forbids, the null type beside
  `nullable=False`, or an unknown direction, raises
  ValueError instead of failing every schema pair.
  `schema_evolution_stats` reports the field counts on
  each side and compared, the added, removed, and changed
  field counts, every change with the directions it
  breaks, and the backward and forward breaking counts
  without a verdict. Compatible is not thereby correct,
  since a field can change meaning, unit, or allowed
  values under the same name and type, a default can be
  the wrong value to fill, and an int widened to float
  cannot represent every large int exactly; the report
  note says so. `schema_evolution_contract` snapshots the
  old schema when the contract is built, so later mutation
  cannot rewrite it.
- Worked example: an order schema migration published only
  while readers on either version can read orders written
  under the other, adding an optional coupon code and a
  required currency with a stated default and dropping an
  optional legacy note, in `examples/dataframe_contracts.py`,
  paired with carried-field conservation because
  compatibility alone accepts a migration that keeps a
  field on paper while changing what it states.
- Seeded-bug benchmark: three schema migration faults
  added (required field added with no default, required
  field renamed, type narrowed), 45 of 45 caught.
- Tests: 417 total (31 new schema evolution tests), 4 SMT
  tests skip when z3-solver is absent.

## 0.17.0

- Cadence contracts in `holds.frames`: `cadence_ok`,
  `cadence_contract`, and `check_cadence` verify that
  successive events in each group sit at most a stated
  `max_gap` apart, boundary included, so a heartbeat feed
  that stalls and recovers fails naming the group and the
  two rows around the hole while its latest row still
  looks fresh and every timestamp sits in its own domain.
  Freshness judges only the latest row; cadence is the
  statement that names a missing middle. `min_gap` states
  the smallest gap allowed, boundary included, so a
  duplicated emission or a retry that published twice
  fails as a burst; without it, duplicate times are
  counted, not failed. `group_cols` names whose cadence it
  is, as one column or a composite; with none stated the
  whole table is one group. Group values compare by repr,
  so 1, True, 1.0, and "1" are four different groups, a
  None group is a group like any other, and a NaN group
  value fails. Rows may arrive in any order.
  `expected_groups` states the groups that must report,
  as in freshness, since a missing group has a gap with
  no far side, and groups beyond the expected list pass
  but are judged. `window` states the coverage window as
  a (start, end) pair, never read from a clock: the first
  event in each group sits at most `max_gap` after the
  start, the last at most `max_gap` before the end, and
  no event sits outside the window, so coverage that
  starts late or ends early fails however regular the
  events between are. Times are numbers in exact rational
  arithmetic or dates and datetimes, and the bounds are
  in the units of the times, a number or a timedelta; a
  null time, bool, string, NaN, or infinity fails with
  the row named instead of being skipped, mixed kinds
  fail as incomparable, a missing column fails however
  the values look, and an empty batch fails as no
  evidence unless `allow_empty=True` states otherwise. A
  group with one row and no window carries no comparison,
  and the report names that instead of letting it pass as
  evidence. A statement that contradicts itself, such as
  a smallest gap above the largest, a window that ends
  before it starts, expected groups with no group
  columns, or an empty batch allowed beside stated
  coverage, raises ValueError instead of failing every
  batch. `cadence_stats` reports the group, comparison,
  window edge comparison, gap violation, burst violation,
  edge violation, outside window, and duplicate time
  counts with the first violating row, the missing
  expected groups, and the smallest and largest successive
  gaps, without a verdict. Regular is not thereby
  correct, since events can arrive like clockwork
  carrying the wrong values, every timestamp can shift
  together and keep its gaps, and filler rows invented to
  plug a hole satisfy the gap bound; the report note says
  so. `cadence_contract` snapshots the statement when the
  contract is built, so later mutation cannot rewrite it.
- Worked example: store heartbeats published only while
  every expected store reports every 15 minutes across
  the stated hour, never twice inside 5 minutes, in
  `examples/dataframe_contracts.py`, paired with row
  conservation because cadence alone accepts dropping a
  whole unexpected store, shifting every timestamp
  together, or inventing filler heartbeats to plug a
  stall.
- Seeded-bug benchmark: three heartbeat faults added
  (stall and recover, retry published twice, store never
  reports), 42 of 42 caught.
- Tests: 386 total (28 new cadence tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.16.0

- Monotonic sequence contracts in `holds.frames`:
  `monotonic_ok`, `monotonic_contract`, and
  `check_monotonic` verify that within each group, ordered
  by a stated column, every stated value column moves only
  in its stated direction, so a cumulative counter that
  resets, a remaining quota that refills, or a watermark
  that moves backwards fails naming the group, the column,
  and the two rows that part while every reading stays
  plausible on its own. Directions are stated per column
  when a counter rises and a quota drains in one table, or
  once for the whole statement. A value is judged against
  the furthest value reached in its direction, not merely
  the previous row, so a counter that drops and partly
  recovers still reverses on the recovery row. `strict`
  states every successive step moves. `max_step` states the
  largest step allowed in the stated direction between
  successive rows, boundary included, in the units of the
  values, as one bound or a dict of column to bound, so a
  unit change jump fails even though it moves the right
  way. `group_cols` names whose sequence it is, as one
  column or a composite; with none stated the whole table
  is one group. Group values compare by repr, so 1, True,
  1.0, and "1" are four different groups, a None group is a
  group like any other, and a NaN group value fails. Rows
  may arrive in any order. Two rows in a group sharing an
  order value with different values fail as ambiguous,
  since which came first is unstated, unless
  `allow_order_ties=True` states they are judged in input
  order; tied rows carrying identical values are counted,
  not failed, in a non-strict statement. Values are numbers
  in exact rational arithmetic or dates and datetimes; a
  null order or value, bool, string, NaN, or infinity fails
  with the row named instead of being skipped, mixed kinds
  fail as incomparable, a missing column fails however the
  values look, and an empty batch fails as no evidence
  unless `allow_empty=True` states otherwise. A group with
  one row carries no comparison, and the report names that
  instead of letting it pass as evidence. A statement that
  contradicts itself, such as the order column also stated
  as a value, a group column that is also ordered or
  valued, or strict beside a zero max_step, raises
  ValueError instead of failing every batch.
  `monotonic_stats` reports the group, comparison, value
  comparison, reversal, step violation, and order tie
  counts with the first violating row and the smallest and
  largest steps in the stated direction, without a verdict.
  Monotonic is not thereby correct, since a counter can
  advance by the wrong amount every step, or start from the
  wrong reading, and stay monotonic; the report note says
  so. `monotonic_contract` snapshots the statement when the
  contract is built, so later mutation cannot rewrite it.
- Worked example: meter readings published only while the
  cumulative counter advances and the remaining quota
  drains, each by at most a stated step, in
  `examples/dataframe_contracts.py`, paired with row
  conservation because monotonic alone accepts dropping
  the reversing readings, or rewriting a counter to match
  its neighbours.
- Seeded-bug benchmark: three meter faults added (counter
  reset, unit change jump, quota refilled), 39 of 39
  caught.
- Tests: 356 total (26 new monotonic tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.15.0

- Interval contracts in `holds.frames`: `interval_ok`,
  `interval_contract`, and `check_interval` verify that no
  two intervals in the same group overlap and coverage never
  breaks by more than a stated largest gap, so a
  double-booked room, two current rows in a slowly changing
  dimension, or two prices in force on one day fails naming
  the group and the two rows while every interval ends after
  it starts and passes ordering on its own. Intervals are
  half-open by default, so one ending exactly where the next
  starts is coverage handed over, not an overlap, and an
  interval must end after it starts; `end_inclusive=True`
  states closed intervals that may be a single point and
  must not share an endpoint. `group_cols` names whose
  intervals must not overlap, as one column or a composite;
  with none stated the whole table is one group. Group
  values compare by repr, so 1, True, 1.0, and "1" are four
  different groups, a None group is a group like any other,
  and a NaN group value fails. `max_gap` states the largest
  break in coverage allowed between successive intervals,
  boundary included, measured from the furthest end reached
  so a short interval nested in a long one cannot hide an
  overlap with the long one or inflate the gap after it;
  zero states continuous coverage, and the bound is in the
  units of the values, a number or a timedelta.
  `allow_open_end=True` lets a null end mean still in force,
  the current row, and any successor in the group then
  overlaps it. Rows may arrive in any order. Values are
  numbers in exact rational arithmetic or dates and
  datetimes; a null start, bool, string, NaN, or infinity
  fails with the row named instead of being skipped, mixed
  kinds fail as incomparable, a missing column fails
  however the values look, and an empty batch fails as no
  evidence unless `allow_empty=True` states otherwise. A
  statement that contradicts itself, such as one column as
  both ends, a group column that is also an end, or closed
  ends beside a zero max_gap, raises ValueError instead of
  failing every batch. `interval_stats` reports the group,
  interval, comparison, overlap, gap violation, and
  open-ended counts with the first violating row and the
  smallest and largest coverage gaps, without a verdict.
  Non-overlapping is not thereby correct, since every
  interval in a group can be shifted together and stay
  disjoint and coverage beginning or ending when it should
  is not stated; the report note says so.
  `interval_contract` snapshots the statement when the
  contract is built, so later mutation cannot rewrite it.
- Worked example: price periods published only while each
  product claims each day at most once with no day unpriced
  in `examples/dataframe_contracts.py`, paired with row
  conservation because non-overlap alone accepts dropping
  the overlapping periods, or closing the current price
  early to make room.
- Seeded-bug benchmark: three price faults added (period
  not closed, coverage gap, successor after an open end),
  36 of 36 caught.
- Tests: 330 total (26 new interval tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.14.0

- Cross-field implication contracts in `holds.frames`:
  `implication_ok`, `implication_contract`, and
  `check_implication` verify that when stated columns look
  one way, stated other columns look another, delivered
  implies a delivery time, a positive refund implies a
  refunded status and a refund no larger than the amount
  paid, a discount implies a coupon, cancelled implies
  never shipped, so a row that contradicts itself fails
  naming the row and the rule while every value stays
  plausible on its own. A rule states `when` and `then`
  conditions per column and an optional `name`; one rule
  may be stated directly. A condition states any of
  `equals`, `in`, and `not_in` value sets compared by repr,
  so 1, True, 1.0, and "1" are four different values,
  `is_null`, `min` and `max` numeric bounds in exact
  rational arithmetic, included unless stated exclusive,
  a whole-string `pattern`, and comparisons against
  another column in the same row (`equals_column`,
  `not_equals_column`, `gt_column`, `gte_column`,
  `lt_column`, `lte_column`), so a refund no larger than
  the amount paid is one stated condition. A bool, string,
  NaN, infinity, or null does not hold a numeric bound or
  an ordered column comparison. The converse is not
  implied and is not checked, since a delivery time
  present does not by itself make a row delivered; the
  report note says so. A rule that never triggers on a
  batch passes, because a batch may legitimately hold no
  such rows, but `implication_stats` reports triggered,
  satisfied, and violation counts with the exact trigger
  fraction per rule, and the check report names untriggered
  rules as carrying no evidence instead of letting them
  pass quietly. A rule that contradicts itself, such as an
  equals outside its own range or in set, is_null beside a
  pattern or range, a pattern beside a numeric range, a
  repeated rule or name, or a then side that only restates
  the when side, raises ValueError instead of failing or
  passing every batch vacuously. A missing referenced
  column fails however the values look, and an empty batch
  fails as no evidence unless `allow_empty=True` states
  otherwise. `implication_contract` snapshots the rule
  statement when the contract is built, so later mutation
  cannot rewrite it.
- Worked example: checkouts published only while their
  fields agree with each other in
  `examples/dataframe_contracts.py`, paired with row
  conservation because implication alone accepts dropping
  the violating rows, or rewriting a status so a rule stops
  triggering.
- Seeded-bug benchmark: three checkout faults added
  (delivered without a delivery time, refund above the
  amount paid, discount without a coupon), 33 of 33 caught.
- Tests: 304 total (25 new implication tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.13.0

- Ordering contracts in `holds.frames`: `ordering_ok`,
  `ordering_contract`, and `check_ordering` verify that the
  columns of a stated chain come out in order on every row,
  created before paid before shipped before delivered, p10
  before p50 before p90, start before end, so a row
  describing an impossible sequence fails naming the two
  stages that part while every timestamp stays plausible on
  its own and every duration computed from the row would
  come out negative or absurd. A chain is a sequence of
  column names, or a dict stating `columns` plus any of
  `strict` (equal neighbours fail), `allow_null` (a stage
  may not have happened yet; the stages around a null still
  compare, so delivered before created fails even with
  shipped missing), and `max_gap` (the largest gap allowed
  between neighbouring stages, boundary included, in the
  units of the values: a number for numeric columns, a
  timedelta for datetimes). One chain may be stated
  directly, as a sequence of column names or one dict.
  Values are numbers, compared in exact rational arithmetic
  so a gap stated as 0.3 means the exact binary value of
  0.3, or dates and datetimes. A bool, string, NaN, or
  infinity fails with the row named instead of being sorted
  as text, values of mixed kinds, such as aware beside
  naive datetimes, fail as incomparable, a max_gap stated
  in the wrong units fails naming the gap, and an empty
  batch fails as no evidence unless `allow_empty=True`
  states otherwise. A chain that contradicts itself, such
  as a repeated column, a chain stated twice, or strict
  beside a zero max_gap, raises ValueError instead of
  failing every batch. `ordering_stats` reports per chain
  the comparisons made, the nulls seen, the violation count
  with the first violating row, and the smallest and
  largest stage gaps (exact Fractions for numeric columns,
  timedeltas for datetimes), without a verdict; gaps of
  different kinds across rows have no smallest or largest
  and say so. Ordered is not thereby correct, since every
  timestamp in a chain can be shifted together and stay
  ordered, and a null stage passing says nothing about
  whether it should have happened by now; the report note
  says so. `ordering_contract` snapshots the chain
  statement when the contract is built, so later mutation
  cannot rewrite it.
- Worked example: shipments published only while their
  lifecycle stages run in order in
  `examples/dataframe_contracts.py`, paired with row
  conservation because ordering alone accepts dropping the
  violating rows, or sorting each row's stages into order.
- Seeded-bug benchmark: three shipment faults added
  (delivered before shipped, paid before created, delivered
  a month late), 30 of 30 caught.
- Tests: 279 total (26 new ordering tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.12.0

- Value domain contracts in `holds.frames`: `domain_ok`,
  `domain_contract`, and `check_domain` verify that every
  value in a stated column is one of the stated allowed
  values, inside the stated numeric range, or a string
  matching the stated pattern, so a percentage of 140, a
  status no downstream branch handles, or a temperature in
  the wrong unit fails naming the first row and column while
  the schema still passes. Bounds are included unless
  `min_exclusive` or `max_exclusive` is stated and compare
  in exact rational arithmetic, so a value a hair past a
  stated bound fails instead of rounding in. Allowed values
  compare by repr, so 1, True, 1.0, and "1" are four
  different values, and a pattern must match the whole
  string, not a part of it. Rules combine, and a spec that
  contradicts itself, such as an allowed value outside its
  own range, a pattern beside a numeric range, or an empty
  range, raises ValueError instead of failing every batch.
  Nulls fail unless the rule states `allow_null=True`; with
  `max_null_fraction` stated as well, nulls may appear in at
  most that fraction of rows, boundary included and compared
  exactly, so a column quietly going missing fails before it
  is mostly gone. A missing column, or a bool, string, NaN,
  or infinity in a ranged column, fails with the row named
  instead of being skipped, and an empty batch fails as no
  evidence unless `allow_empty=True` states otherwise.
  `domain_stats` reports per column the null count and exact
  fraction, the distinct non-null count, the observed
  numeric extremes as exact Fractions, and the violation
  count with the first violating row, without a verdict. A
  value inside its domain is not thereby correct, since two
  in-range columns can be swapped, and the report note says
  so. `domain_contract` snapshots the spec when the contract
  is built, so later mutation cannot rewrite it.
- Worked example: sensor readings published only while every
  value sits in its stated domain in
  `examples/dataframe_contracts.py`, paired with row
  conservation because domain alone accepts dropping or
  clamping the violating rows.
- Seeded-bug benchmark: three reading faults added
  (temperature in Fahrenheit, status case changed, battery
  blanked), 27 of 27 caught.
- Tests: 253 total (26 new domain tests), 4 SMT tests skip
  when z3-solver is absent.

## 0.11.0

- Freshness contracts in `holds.frames`: `freshness_ok`,
  `freshness_contract`, and `check_freshness` verify that the
  latest row, overall and per group, is no older than a
  stated maximum age as of a stated time, so a feed that
  stopped sending fails instead of quietly serving an old
  batch under a perfect schema, and one busy store cannot
  keep the table looking fresh while another store has not
  reported. The `as_of` time is always stated, never read
  from a clock, so a check is reproducible and a backfill is
  judged as of its own time, and `max_age` has no default,
  because the bound is the contract: an hourly feed and a
  daily feed state different numbers, in the units of the
  times themselves (numbers, or timedeltas for datetimes),
  with a value exactly at the bound passing. Older rows do
  not hurt, since freshness judges the latest row, and an
  empty table fails, since no latest row is not fresh.
  `expected_groups` states who must report, as scalars for a
  single group column or tuples and dicts for composite
  columns: a group with no rows fails as missing, and a
  group present but stale fails naming that group.
  Groups beyond the expected list pass by default, since a
  new store opening is not a freshness failure;
  `allow_extra_groups=False` states that only the expected
  groups may report. No row may be dated more than
  `max_future_skew` ahead of `as_of`, zero by default with
  the boundary included, so one future-dated row cannot
  make a stale table look fresh; stating no bound with None
  is explicit, and `freshness_stats` reports the future
  rows either way, with the earliest and latest times, the
  overall and per-group ages, the missing and unexpected
  groups, and the stalest group, without a verdict. A None
  group value is a group like any other, group values
  compare by repr, so 1, True, 1.0, and "1" are four
  different groups, and a NaN group value fails. A missing,
  None, bool, NaN, string, or non-finite time, or a time
  that cannot be compared with `as_of`, fails with the row
  named. Whether the timestamps tell the truth about the
  source system is not checked, and the report note says
  so. `freshness_contract` snapshots `as_of` and the
  expected groups when the contract is built, so later
  mutation cannot rewrite it, and bad arguments raise
  ValueError there instead of failing every check later; a
  recurring job builds a new contract per run with that
  run's `as_of`.
- Worked example: a store event feed published only while
  every expected store has reported within the stated hour
  in `examples/dataframe_contracts.py`, paired with row
  conservation because freshness alone accepts dropping
  every old row.
- Seeded-bug benchmark: three feed faults added (feed drops
  a store, feed stalls and the data goes stale, feed clock
  runs ahead), 24 of 24 caught.
- Tests: 227 total (28 new freshness tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.10.0

- Reconciliation contracts in `holds.frames`:
  `reconciliation_ok`, `reconciliation_contract`, and
  `check_reconciliation` verify that two independently produced
  tables agree per key, so a source ledger against the rows
  that landed in the warehouse, or order detail against control
  totals from the finance system, fails naming the key where
  they part instead of surfacing as a wrong dashboard total.
  Each side is summed per key over the stated measures, so
  detail rows reconcile against a control table carrying one
  row per key and two detail tables reconcile against each
  other; measures are a column name, a sequence of names
  present on both sides, or a dict mapping a left column to the
  right column carrying the same measure, and `right_key` names
  the right key columns when they differ. The comparison is per
  key, not grand totals, because grand totals can match while
  two stores have swapped amounts. A key present on only one
  side fails however small its total. Row counts per key
  compare only with `compare_counts=True`, since detail against
  control totals legitimately has different counts, and a
  count-only reconciliation states no measures at all.
  `reconciliation_stats` reports row and key counts per side,
  matched and one-sided keys, per-measure grand totals with
  their difference, the largest per-key difference, and the
  mismatched key count, without a verdict. The tolerance is
  part of the contract and zero by default: a per-key
  difference passes when it is at most `abs_tol` plus `rel_tol`
  times the larger side, boundary included, computed exactly.
  Arithmetic is exact rational arithmetic, so 0.1 + 0.2 against
  0.3 fails at zero tolerance and passes under a stated one. A
  None key is a group like any other and reconciles against a
  None key on the other side; key values compare by repr, so 1,
  True, 1.0, and "1" are four different keys, and a NaN key
  fails on either side. A None, NaN, bool, or string in a
  measure column fails with the side, row, and column named
  instead of being skipped. Agreement is not correctness, since
  both sides can be wrong the same way through a shared
  upstream bug, and the report note says so.
  `reconciliation_contract` snapshots the right table when the
  contract is built, so later mutation cannot rewrite it, and a
  malformed right table raises ValueError there instead of
  failing every check later.
- Worked example: an order load that must reconcile per store
  against the source ledger in
  `examples/dataframe_contracts.py`, paired with order-id
  conservation because reconciliation alone accepts an output
  that copies the right table regardless of its input.
- Seeded-bug benchmark: three load faults added (load drops a
  store, load converts cents to dollars, load runs twice and
  duplicates the batch), 21 of 21 caught.
- Tests: 199 total (28 new reconciliation tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.9.0

- Referential integrity contracts in `holds.frames`:
  `foreign_key_ok`, `foreign_key_contract`, and
  `check_foreign_key` verify that every child row references a
  parent row, so an order pointing at a deleted customer, or at
  an id cast to a string upstream, fails with the orphan key
  named instead of vanishing in an inner join downstream.
  Composite keys are supported, and `parent_key` names the
  parent columns when they differ from the child columns, as in
  orders.customer_id referencing customers.id.
  `foreign_key_stats` reports matched, orphan, and null counts,
  the distinct orphan keys in first-seen order, duplicated and
  unreferenced parent keys, and the most child rows pointing
  at one parent, without a verdict. A child key containing
  None references nothing, SQL style: it passes by default,
  matching a nullable foreign key, and fails with
  `allow_null=False`. A parent key containing None always
  fails, because no child can reference it. The parent key
  must be unique unless `require_parent_unique=False` states
  that existence is all that is checked. Orphans fail when
  their fraction of referencing (non-null) child rows exceeds
  a stated `max_orphan_fraction` (zero by default), computed
  exactly, with a value at the bound passing. Key values
  compare by repr, so 1, True, 1.0, and "1" are four different
  keys, unhashable key values work, and a NaN key fails on
  either side instead of matching another NaN. Whether the
  parent table itself is complete is outside the check, and
  the report note says so. `foreign_key_contract` snapshots
  the parent table when the contract is built, so later
  mutation cannot rewrite it, and a malformed, null-keyed, or
  duplicated parent raises ValueError there instead of failing
  every check later.
- Worked example: orders published only when each one
  references a known customer in
  `examples/dataframe_contracts.py`, paired with row
  conservation because referential integrity alone accepts
  quietly dropping child rows. The vacuity probe caught the
  weaker version during development; that behavior is pinned
  by the contract search test.
- Seeded-bug benchmark: three referential faults added (order
  ids cast to string, orders for a deleted customer, order
  customer blanked), 18 of 18 caught.
- Tests: 171 total (25 new foreign key tests), 4 SMT tests
  skip when z3-solver is absent.

## 0.8.0

- Distribution drift contracts in `holds.frames`: `drift_ok`,
  `drift_contract`, and `check_drift` verify that a current
  batch stays within a stated distance of a reference batch,
  column by column, so a unit change upstream or a filter
  dropping the slow tail fails with the column and the
  evidence named while the schema still passes. Distance is
  population stability index over reference quantile bins
  (10 by default, fewer effective bins when reference values
  repeat), with an optional bound on the largest p10 to p90
  quantile shift normalized by the reference spread, which
  catches movement inside a bin that PSI cannot see.
  `drift_stats` reports the per-column PSI, bin edges and
  shares, and quantile shifts without a verdict. The
  threshold is part of the contract, stated by whoever writes
  it: PSI above the stated maximum (0.25 by default) is a
  failed contract, not a significance test, and no p-value is
  computed. Batches below `min_rows` (20 by default) fail as
  insufficient evidence instead of passing quietly. A
  constant reference column has no PSI; if the current batch
  moves off that constant, the failure names the constant
  and the fraction of rows that moved. A None, NaN, bool, or
  string value fails with the side, row, and column named
  instead of being skipped. The check is univariate; joint
  drift across columns is not seen, and the report note says
  so. `drift_contract` snapshots the reference batch when
  the contract is built, so later mutation cannot rewrite it.
- Worked example: a minutes column published under a drift
  bound in `examples/dataframe_contracts.py`.
- Seeded-bug benchmark: three drift faults added (batch
  shifted by a unit change, slow half dropped, column
  replaced by its median), 15 of 15 caught.
- Tests: 146 total (25 new drift tests), 4 SMT tests skip
  when z3-solver is absent.

## 0.7.0

- Aggregation conservation contracts in `holds.frames`:
  `aggregation_ok`, `aggregation_contract`, and
  `check_aggregation` verify that a groupby result carries
  exactly one row per input group and that every stated measure
  (sum, count, mean, min, max) recomputes exactly from the input
  rows in rational arithmetic, so a group dropped by a stray
  filter, an invented group, a duplicated group row, or a total
  doubled by an upstream join fails with the group named.
  `aggregation_stats` predicts the output row count and the
  grand totals a correct result conserves before the groupby
  runs. A None group key is a group like any other; 1, True, and
  1.0 are three different groups. A None, NaN, bool, or string in
  a summed column fails with the row named instead of being
  skipped. Float outputs get a stated relative tolerance
  (default 1e-9) because a mean like 5/3 has no exact float
  form; int, Decimal, and Fraction outputs must be exact.
- Transformed-target leakage, opt-in: `leakage_free`,
  `leakage_contract`, and `check_leakage` accept
  `check_transformed=True`, which fails a numeric feature that
  is an exact affine transform of the target on every row
  (scaled, shifted, or negated), naming the scale and offset.
  It needs at least 20 rows and three distinct target values, so
  a binary target never looks affine, and it stays opt-in
  because a deterministic relation can be legitimate the other
  way round (a pre-tax subtotal feature, a tax-inclusive
  target). A binned, rounded, or noisy transform is not caught,
  and the report note says so.
- Worked example: daily store totals in
  `examples/dataframe_contracts.py`.
- Tests: 121 total (21 new aggregation and transformed-leakage
  tests), 4 SMT tests skip when z3-solver is absent.

## 0.6.0

- Deduplication and idempotency contracts in `holds.frames`,
  for pipelines that get retried. `dedupe_ok`, `dedupe_contract`,
  and `check_dedupe` verify that a dedupe keeps exactly the
  stated occurrence (first or last) of each key, in order, with
  its payload untouched: no distinct row dropped, none invented,
  no duplicate left behind, and a mutated retry kept in place of
  the original fails with the key named. `dedupe_stats` predicts
  the output row count and duplicate count before the dedupe
  runs. `idempotent_ok`, `idempotency_contract`, and
  `check_idempotent` verify that applying a transform twice
  gives exactly the rows one application gives, so a rerun
  cannot double-count; a transform that appends a marker row or
  stamps a run id fails with the row that changes. The transform
  runs on deep copies, so it cannot rewrite the rows being
  checked, and side effects outside the returned rows are
  outside the check, as the report note says. Unlike a join,
  None and NaN keys dedupe together, because the question is
  whether a key was seen before; 1, True, and 1.0 stay distinct,
  matching `unique_keys` and join cardinality.
- Worked example: event deduplication keeping the first copy of
  each event in `examples/dataframe_contracts.py`.
- Tests: 100 total (25 new deduplication and idempotency
  tests), 4 SMT tests skip when z3-solver is absent.

## 0.5.0

- Point-in-time correctness in `holds.frames`:
  `point_in_time_ok`, `point_in_time_contract`, and
  `check_point_in_time` verify that every feature was observed
  no later than the row's event time, less any stated serving
  lag, and no earlier than a stated maximum age, so future
  leakage and silently stale features fail with the row and
  feature named. Boundary values pass. Numeric times and
  datetimes are both supported, with lag and max_age as numbers
  or timedeltas to match. Missing, None, NaN, or incomparable
  timestamps fail: unknown timing is not evidence of
  correctness. The check is exact over the stated timestamps;
  whether the source system recorded them truthfully is outside
  what a row check can settle, and the report note says so.
- Tests: 75 total (12 new point-in-time tests), 4 SMT tests skip
  when z3-solver is absent.

## 0.4.1

- Fix: a function returning None in violation of its ensures
  clause was reported as passing. The counterexample search used
  None as its no-failure sentinel, so a bad None result collided
  with it and `check` returned TESTED and `prove_bounded`
  returned PROVED_BOUNDED over domains containing the failing
  input. The search now carries the failure flag separately from
  the result, None counterexamples are reported and shrunk like
  any other, and a valid None result still passes.
- Fix: `join_stats` worst fanout now counts the one output row
  an unmatched row preserved by a left, right, or full join
  produces. A left join with no matches reported
  `max_fanout_left` 0 while predicting one output row per left
  row; it now reports 1. Inner joins and empty sides are
  unchanged.
- Tests: 63 total (4 new regression tests), 4 SMT tests skip
  when z3-solver is absent.

## 0.4.0

- Join cardinality contracts in `holds.frames`: `join_stats`
  predicts the exact output row count of an inner, left, right,
  or full join before it runs, with matched and unmatched rows
  per side, duplicate key counts, worst fanout, and the observed
  relationship. `join_cardinality` and `check_join` verify a
  stated relationship (one_to_one, one_to_many, many_to_one,
  many_to_many) and name the duplicated key, its side, and both
  row positions when the statement is false. Handed the joined
  result, `check_join` also verifies its exact key multiset, so
  dropped, duplicated, and invented rows are caught even at the
  right row count. `join_contract` wraps the same check for
  `check()` counterexample search over join implementations.
  Keys containing None match nothing (SQL semantics), composite
  keys are supported, and key values compare by repr so 1, True,
  and 1.0 stay distinct, matching `unique_keys`.
- Worked example: a many-to-one orders-to-customers join in
  `examples/dataframe_contracts.py` that fails at the join when
  the customer table grows a duplicate id.
- Tests: 59 total (17 new join tests), 4 SMT tests skip when
  z3-solver is absent.

## 0.3.0

- Optional SMT backend in `holds.smt` (`pip install 'holds[smt]'`):
  `prove_smt` proves exact integer components for all inputs via
  Z3, with verdicts PROVED_SMT, FAILED with concrete model values,
  VACUOUS for an unsatisfiable precondition, and UNKNOWN on
  solver timeout. The core library stays standard library only;
  SMT tests skip cleanly when z3-solver is absent.
- Shrinking now covers strings and dicts, not just numbers and
  lists, so counterexamples in text and row-shaped inputs shrink
  to the smallest failing case.
- Dataframe uniqueness: `unique_keys`, `unique_contract`, and
  `check_unique` catch duplicated key columns exactly, naming
  the duplicated key and both row positions.

## 0.2.0

- Dataframe contracts in `holds.frames`: train/test separation
  (no shared id or group, rows conserved, strict time order),
  schema with bool-is-not-int, and target leakage including exact
  target copies. Predicates, contract factories for `check()`,
  and direct checkers for rows you already have.
- Task suite in `suite/`: 20 exact data-code tasks with contracts,
  reference implementations, seeded generators, and 40 seeded
  faulty implementations. Reference implementations pass 20/20
  tasks at 400 seeded cases each; all 40 seeded faults are caught
  with counterexamples.
- Counterexample leaderboard generated from real runs by
  `suite/run_suite.py` into `suite/leaderboard.md`, with the
  seeded candidates labeled as seeded. No external submissions
  yet.
- Demo in `examples/demo.py`: one of each verdict plus a leaking
  split, output reproduced in the README from a real run.
- Vacuity probe now perturbs dict and string results too.

## 0.1.0

- Contracts for Python data code: runtime enforcement,
  `prove_bounded` exhaustive proof over a stated domain, `check`
  seeded counterexample search with shrinking, and a vacuity probe.
  Evidence-graded verdicts: PROVED_BOUNDED, TESTED, FAILED,
  VACUOUS.
- Four case studies and a seeded-bug benchmark, 12 of 12 caught.
