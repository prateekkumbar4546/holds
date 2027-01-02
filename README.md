# holds: contracts for Python data code

Contracts for Python data code. Prove within bounds, or get the
counterexample.

When code is written faster than anyone can read it, line by line
review stops scaling. The artifact worth reviewing is a short
contract: what a function requires, and what it ensures. `holds`
checks implementations against contracts and reports exactly how
strong the evidence is. It never overstates it.

```python
from holds import contract, prove_bounded

@contract(
    requires=lambda equity_cents, cap_bps: equity_cents >= 0
    and 0 <= cap_bps <= 10_000,
    ensures=lambda equity_cents, cap_bps, r:
    0 <= r
    and r * 10_000 <= equity_cents * cap_bps
    and (r + 1) * 10_000 > equity_cents * cap_bps,
)
def cap_value_cents(equity_cents, cap_bps):
    """Largest position value within a percentage cap, in cents."""
    return equity_cents * cap_bps // 10_000

report = prove_bounded(cap_value_cents,
                       [range(0, 2_000), range(0, 10_001, 13)])
print(report.summary())
# cap_value_cents: PROVED_BOUNDED cases=... domain=...
```

## Verdicts, graded by evidence

| Verdict | Meaning |
|---|---|
| `PROVED_BOUNDED` | Exhaustive over a stated domain. A real proof over that domain, and only that domain. Domain size is in the report. |
| `TESTED` | Seeded random search, no counterexample in N cases. Evidence, not proof. Seed and case count are in the report. |
| `FAILED` | A concrete counterexample, shrunk to a small case you can paste into a debugger. |
| `VACUOUS` | The contract accepts every perturbed wrong output tried. It proves nothing, and the report says so instead of passing quietly. |
| `PROVED_SMT` | An SMT solver proved the symbolic statement for every integer input meeting the precondition. Only as good as the symbolic statement matching the code. |
| `UNKNOWN` | The solver could not decide in time. Reported, never rounded up to a pass. |

## Install

This project is not on PyPI, and the `holds` name there is a
different project, so install from the repository:

```bash
pip install git+https://github.com/prateekkumbar4546/holds.git
```

Or run it straight from a checkout with `PYTHONPATH=src`, as in the
demo below. Python 3.10 or newer, standard library only for the
core checks.

## Demo

`examples/demo.py` runs one of each verdict, plus a leaking split.
Real output:

```console
$ PYTHONPATH=src:examples python3 examples/demo.py
cap_value_cents: PROVED_BOUNDED cases=135500 domain=135500
cap_value_cents: FAILED cases=2 seed=1 counterexample={'args': '(1, 1)', 'result': '1', 'original_args': '(61898, 3439)'}
anything_goes: VACUOUS cases=100 seed=0
check_separation: FAILED cases=3 counterexample={'reason': 'group on both sides (leakage)', 'group': "'store-a'"}
```

## Why this exists

Verified languages showed the direction in December 2026: code
carrying a machine checked contract beats code carrying a hopeful
review. But most data work is Python, on laptops, today. `holds` is
the small, runnable version of that idea for exact components of
data pipelines: bounds and rounding rules, quantile repair, cell
conservation in table extraction, encoding round trips. Standard
library only, no build step, no cluster.

It is deliberately honest about limits:

- Bounded proof is bounded. The domain is printed, not implied.
- Random search can miss bugs. The seed makes a miss reproducible.
- A weak contract proves a weak statement. The vacuity probe
  catches contracts that accept anything, and the benchmark below
  shows a real case where the first contract was too weak and had
  to be strengthened.
- Statistical guarantees (coverage, calibration) are not exact
  contracts. They belong in evaluation, not here. See
  `docs/paper.md` for where the line sits.

## Case studies

`examples/case_studies.py` ships four contracted components:

1. Position cap in cents: rounding never exceeds the cap, result
   is maximal. Proved over a bounded domain.
2. Delivery-time quantile repair: p10, p50, p90 come out ordered
   and nonnegative, median anchored, tails exact. Proved bounded.
3. Table row chunking: every extracted cell exactly once, in
   order. Conservation checked by seeded search.
4. CSV field round trip: quoting then decoding is identity,
   including commas, quotes, and line breaks.

`examples/dataframe_contracts.py` adds twenty-seven dataframe shaped
components over plain dict rows: group split (no group on both
sides), time split (train strictly before the cutoff), feature
selection (no target, no forbidden columns, nothing dropped), a
many-to-one customer join that fails at the join, not in the
totals, when the customer table grows a duplicate id, event
deduplication that keeps the first copy of each event, daily
store totals whose sums conserve exactly, a minutes column
published under a drift bound against a reference batch,
orders published only when each one references a known
customer, an order load that must reconcile per store
against the source ledger, a store event feed published
only while every expected store has reported within the
stated hour, sensor readings published only while every
value sits in its stated domain, shipments published
only while their lifecycle stages run in order, and
checkouts published only while their fields agree with
each other, price periods published only while each
product claims each day at most once with no day unpriced,
meter readings published only while the cumulative counter
advances and the remaining quota drains, store
heartbeats published only while every expected store keeps
its stated cadence across the stated hour, and an order
schema migration published only while readers on either
version can read orders written under the other, and
orders priced from a price history as of the order day,
each carrying the latest price effective at or before it
and at most 30 days old, daily store sales carrying
the previous three days as a feature, current day excluded
and warm-up days null, and daily store sales carrying the
previous day as a feature, first day per store null, and a
payment mix published only while its categories stay within
stated bounds of a reference batch, and next token
candidates truncated to their nucleus at a stated top_p
and renormalized to sum to 1, and a grammar constrained
decoding trace published only while its mask runs before
sampling and stays pinned to the schema version, and a
LoRA adapter merged into a base model only while the
merged weights recompute from base plus alpha over rank
times B at A and the adapter is switched off, and
speculative decoding rounds published only while each
draft token is accepted exactly when its uniform draw
sits below min(1, p over q), a rejection is resampled
from the residual, and an all accepted round adds its
bonus token, and a paged prefix cache snapshot published
only while each shared prefix lives in one physical block
with reference counts and cache hits that recompute from
the live requests, and a mixture of experts routing batch
published only while its top k assignments, renormalized
gate weights, capacity admission, and expert loads
recompute from the router probabilities, and a pipeline
parallel schedule published only while its phase order,
dependencies, bubble fraction, and peak held activations
recompute from the stated stage times, and a rollout
weight sync published only while every worker applies
the new version after its shards arrive and admission
matches the staleness bound, and gradient accumulation
windows published only while microbatch weights
recompute under the stated normalization, a partial
final window scales by itself, and the optimizer steps
once per window.

## Seeded-bug benchmark

`benchmarks/seeded_bugs.py` runs eighty-four plausible but wrong
implementations against the same contracts: rounding the wrong
way, float money math, sorting away the median anchor, dropping a
chunk boundary, a batch shifted by a unit change, order ids cast
to strings so no order references a customer, a load that drops
a store or converts cents to dollars, a feed that drops a store
or stalls while still publishing, readings whose temperature
switched units or whose status was renamed, shipments
delivered before they shipped or paid before they were
created, checkouts delivered with no delivery time or
refunded more than was paid, price periods left overlapping
or leaving a coverage gap, meter counters reset or jumping
by a unit change, heartbeats stalling and recovering or
published twice by a retry or a store never reporting, a
schema migration adding a required field with no default or
renaming a required field or narrowing a type, an as-of
join picking a future price or the earliest price or a
price past its tolerance, a rolling feature centering its
window on the current day or borrowing history across
stores or filling its warm-up with zero, a lag feature
forgetting its shift or borrowing yesterday across stores
or filling its warm-up with zero, a payment batch renaming
a method upstream or dropping a method entirely or letting
the mix walk toward one method, a nucleus truncation
dropping the crossing candidate or keeping one candidate
too many or forgetting to renormalize, a constrained
decoding trace sampling before masking or reusing a stale
mask or running a mask built for the previous schema
version, a LoRA merge applying alpha instead of alpha
over rank or leaving the adapter active after merging or
unmerging to the merged weight instead of the base, a
speculative decoding trace accepting a rejected draft
token or resampling a rejection from outside the residual
or emitting a discarded draft token, a prefix cache
storing a shared prefix twice or letting a reference
count drift or evicting a block still in use, a mixture
of experts batch admitting past expert capacity or
stating raw router probabilities as gate weights or
routing outside the top k, a pipeline parallel trace
running a GPipe flush while naming 1F1B or stating a
bubble of zero or half its peak held activations, a
rollout weight sync leaving one worker on the old
version, admitting stale work, or relabelling a
trajectory with a version its worker had not applied,
a gradient accumulation run scaling a partial final
window by the full accumulation count, stepping the
optimizer inside a window, or skipping clipping, and
similar.
Current result: 84 of 84 caught, each with a concrete
counterexample. Results in `benchmarks/results.json`.

One honest note from building it: the first quantile contract
(ordered, nonnegative, median anchored) missed a tail-swapping
implementation, because that implementation satisfies the weak
contract. The fix was a stronger contract, not more test cases.
That is the whole point of writing the contract down where it can
be argued with.

## Dataframe contracts

`holds.frames` checks the invariants that quietly break models,
over plain dict rows, no dataframe library needed:

- Separation: train and test share no row id and no group, rows
  are conserved, and with a time column the latest train time is
  strictly before the earliest test time.
- Schema: exactly the stated columns, values of the stated types.
  A bool is not an int; a stray True in a count column is a bug.
- Uniqueness: no two rows share the stated key columns, with the
  duplicated key named. A duplicated key doubles every join.
- Leakage: the target and forbidden columns are not features, and
  no feature column exactly copies the target (checked with at
  least 20 rows, so small samples do not cry wolf; a transformed
  target is not caught, and the report says so).
- Point in time: every feature was observed no later than the
  row's event time, less any stated serving lag, and no earlier
  than a stated maximum age. This is the leak that survives a
  clean split: one column joined from the future, a model that
  scores beautifully offline and cannot exist at serving time.
  Missing, None, or NaN timestamps fail; unknown timing is not
  evidence of correctness.
- Join cardinality: a join stated as many-to-one really is, with
  the duplicated key named when it is not. Output rows are
  predicted exactly before the join runs, for inner, left, right,
  and full joins, and a joined result you already have is checked
  against the exact key multiset it should carry, so dropped,
  duplicated, and invented rows are caught even when the row
  count happens to match. A key containing None matches nothing,
  SQL style; that rule is stated, not assumed.
- Deduplication and idempotency: a dedupe keeps exactly the
  stated occurrence (first or last) of each key, in order, with
  its payload untouched; no distinct row dropped, none invented,
  no duplicate left behind. `dedupe_stats` predicts the output
  row count and duplicate count before the dedupe runs. A
  transform is idempotent when applying it twice gives exactly
  the rows one application gives, so a retry or rerun cannot
  double-count; a transform that appends a marker row or stamps
  a run id fails with the row that changes. Unlike a join, None
  and NaN keys dedupe together here, because the question is
  whether a key was seen before, not whether two keys match.
  That rule is stated too.
- Aggregation conservation: a groupby result carries exactly one
  row per input group, and every stated measure (sum, count,
  mean, min, max) recomputes exactly from the input rows in
  rational arithmetic, so a group dropped by a stray filter, an
  invented group, or a total doubled by an upstream join fails
  with the group named. `aggregation_stats` predicts the output
  row count and the grand totals a correct result conserves
  before the groupby runs. A None group key is a group like any
  other, because those rows still carry money that must land
  somewhere. A None, NaN, bool, or string in a summed column
  fails instead of being skipped, since a silently skipped value
  is how a total stops conserving. Float outputs get a stated
  relative tolerance (default 1e-9) because a mean like 5/3 has
  no exact float form; int outputs must be exact.
- Distribution drift: a current batch stays within a stated
  distance of a reference batch, column by column. Population
  stability index over reference quantile bins catches mass
  moving between bins; an optional bound on the largest p10 to
  p90 quantile shift, normalized by the reference spread,
  catches movement inside a bin that PSI cannot see, such as
  the top decile moving far away while its bin share stays
  put. The threshold is part of the contract, stated by
  whoever writes it: PSI above the stated maximum is a failed
  contract, not a significance test, and no p-value is
  computed or implied. Batches below 20 rows by default fail
  as insufficient evidence instead of passing quietly. A
  constant reference column has no bins and no PSI; if the
  current batch moves off that constant, the failure names
  the constant and the fraction of rows that moved. The check
  is univariate, so joint drift across columns is not seen,
  and the report note says so.
- Referential integrity: every child row references a parent
  row, so an order pointing at a deleted customer, or at an id
  cast to a string upstream, fails with the orphan key named
  instead of vanishing in an inner join downstream. Composite
  keys are supported, and the parent columns can carry
  different names from the child columns
  (orders.customer_id referencing customers.id). A child key
  containing None references nothing, SQL style: it passes by
  default, matching a nullable foreign key, and fails with
  `allow_null=False`, matching a NOT NULL one. A parent key
  containing None always fails, because no child can reference
  it. The parent key must be unique unless
  `require_parent_unique=False` states that existence is all
  that is checked and a join against the parent can still fan
  out. Orphans fail when their fraction of referencing
  (non-null) child rows exceeds a stated
  `max_orphan_fraction`, zero by default, with a value exactly
  at the bound passing. Key values compare by repr, so 1, True,
  1.0, and "1" are four different keys, and a NaN key fails on
  either side instead of matching another NaN. Whether the
  parent table itself is complete is outside what a row check
  can settle, and the report note says so. Referential
  integrity alone also accepts quietly dropping child rows,
  since the survivors still reference real parents; the worked
  example pairs it with row conservation, and the vacuity probe
  is what caught the weaker version while it was being built.
- Reconciliation: two independently produced tables agree per
  key, so a source ledger against the rows that landed in the
  warehouse, or order detail against control totals from the
  finance system, fails naming the key where they part instead
  of surfacing as a wrong dashboard total. Each side is summed
  per key over the stated measures, so detail rows reconcile
  against a control table carrying one row per key, and the
  measure and key columns can carry different names on the
  right. The comparison is per key, not grand totals, because
  grand totals can match while two stores have swapped amounts.
  A key present on only one side fails however small its total.
  Row counts per key compare only with `compare_counts=True`,
  since detail against control totals legitimately has
  different counts; a count-only reconciliation states no
  measures at all. The tolerance is part of the contract and
  zero by default: a per-key difference passes when it is at
  most `abs_tol` plus `rel_tol` times the larger side, boundary
  included, and a stated tolerance hides differences inside it
  by design, with the stated values carried in the report note
  so the hiding is visible. Arithmetic is exact rational
  arithmetic, so 0.1 + 0.2 against 0.3 fails at zero tolerance
  and passes under a stated one. A None key is a group like any
  other and reconciles against a None key on the other side; a
  NaN key fails on either side. A None, NaN, bool, or string in
  a measure column fails with the side, row, and column named
  instead of being skipped. Agreement is not correctness: both
  sides can be wrong the same way through a shared upstream
  bug, and the report note says so. Reconciliation alone also
  accepts an output that copies the right table regardless of
  its input; the worked example pairs it with order-id
  conservation.
- Freshness: the latest row, overall and per group, is no
  older than a stated maximum age as of a stated time, so a
  feed that stopped sending fails instead of quietly serving
  yesterday's batch under a perfect schema. The as_of time is
  always stated, never read from a clock, and the maximum age
  has no default, because the bound is the contract: an hourly
  feed and a daily feed state different numbers, in the units
  of the times themselves (numbers, or timedeltas for
  datetimes), with a value exactly at the bound passing.
  Older rows do not hurt; freshness judges the latest row.
  An empty table fails, since no latest row is not fresh.
  Expected groups state who must report: a group with no rows
  fails as missing, so one store going quiet cannot hide
  behind the stores still sending, and a group present but
  stale fails naming that group while the table looks fresh.
  Groups beyond the expected list pass by default, since a
  new store opening is not a freshness failure;
  allow_extra_groups=False states that only the expected
  groups may report. No row may be dated further ahead of
  as_of than a stated clock skew bound, zero by default, so
  one future-dated row cannot make a stale table look fresh;
  stating no bound is explicit, and the future rows are still
  reported. A None group value is a group like any other,
  group values compare by repr, so 1, True, 1.0, and "1" are
  four different groups, and a NaN group value fails. A
  missing, None, bool, NaN, string, or non-finite time fails
  with the row named; unknown timing is not evidence of
  freshness. Whether the timestamps tell the truth about the
  source system is outside what a row check can settle, and
  the report note says so. Freshness alone also accepts
  dropping every old row; the worked example pairs it with
  row conservation.
- Value domains: every value in a stated column is one of the
  stated allowed values, inside the stated numeric range, or
  a string matching the stated pattern, so a percentage of
  140, a status no downstream branch handles, or a
  temperature in the wrong unit fails naming the first row
  and column while the schema still passes. Bounds are
  included unless stated exclusive and compare in exact
  rational arithmetic, allowed values compare by repr, so 1,
  True, 1.0, and "1" are four different values, and a pattern
  must match the whole string, not a part of it. Nulls fail
  unless the rule allows them, and with a stated maximum
  null fraction they may appear only that often, boundary
  included, so a column quietly going missing fails before
  it is mostly gone. A bool, string, NaN, or infinity in a
  ranged column fails with the row named instead of being
  skipped, an empty batch fails as no evidence unless
  allow_empty states otherwise, and a spec that contradicts
  itself, such as an allowed value outside its own range,
  raises instead of failing every batch. A value inside its
  domain is not thereby correct, since two in-range columns
  can be swapped, and the report note says so. Domain alone
  also accepts dropping or clamping the violating rows; the
  worked example pairs it with row conservation.
- Ordering: the columns of a stated chain come out in order
  on every row, created before paid before shipped before
  delivered, p10 before p50 before p90, start before end, so
  a row describing an impossible sequence fails naming the
  two stages that part while every timestamp stays plausible
  on its own and every duration computed from the row would
  come out negative or absurd. A chain is a sequence of
  column names, or a dict stating strict (equal neighbours
  fail), allow_null (a stage may not have happened yet, and
  the stages around a null still compare, so delivered
  before created fails even with shipped missing), and
  max_gap (the largest gap allowed between neighbouring
  stages, boundary included, in the units of the values: a
  number for numeric columns, a timedelta for datetimes),
  because an order lifecycle, a quantile triple, and a
  booking interval do not mean the same thing by in order.
  One chain may be stated directly. Values are numbers,
  compared in exact rational arithmetic, or dates and
  datetimes; a bool, string, NaN, or infinity fails with
  the row named instead of being sorted as text, values of
  mixed kinds fail as incomparable, and an empty batch
  fails as no evidence unless allow_empty states otherwise.
  A chain that contradicts itself, such as a repeated
  column or strict beside a zero max_gap, raises instead of
  failing every batch. Ordered is not thereby correct,
  since every timestamp in a chain can be shifted together,
  by a timezone error say, and stay ordered, and a null
  stage passing says nothing about whether it should have
  happened by now; the report note says so. Ordering alone
  also accepts dropping the violating rows, or sorting each
  row's stages into order; the worked example pairs it with
  row conservation.

- Cross-field implication: when stated columns look one way,
  stated other columns must look another, delivered implies a
  delivery time, a positive refund implies a refunded status
  and a refund no larger than the amount paid, a discount
  implies a coupon, cancelled implies never shipped. A rule
  states `when` and `then` conditions per column: `equals`,
  `in`, and `not_in` value sets compared by repr, `is_null`,
  exact numeric `min` and `max` bounds, a whole-string
  `pattern`, and comparisons against another column in the
  same row (`lte_column` and friends), so each column can
  pass its own domain while the impossible combination
  fails naming the row and the rule. The converse is not
  implied and is not checked, since a delivery time present
  does not by itself make a row delivered. A rule that never
  triggers on a batch passes, because a batch may hold no
  such rows, but the stats and the report name it as
  carrying no evidence instead of letting it hide. A rule
  that contradicts itself, such as an equals outside its own
  range or a then side that only restates the when side,
  raises instead of passing every batch vacuously. An empty
  batch fails as no evidence unless allow_empty states
  otherwise. Implication alone also accepts dropping the
  violating rows, or rewriting a status so the rule stops
  triggering; the worked example pairs it with row
  conservation.
- Intervals: no two intervals in the same group overlap, and
  coverage never breaks by more than a stated largest gap, so
  a double-booked room, two current rows in a slowly changing
  dimension, or two prices in force on one day fails naming
  the group and the two rows, while every interval ends after
  it starts and passes ordering on its own. Intervals are
  half-open by default, so one ending exactly where the next
  starts is coverage handed over, not an overlap;
  end_inclusive states closed intervals that may be a single
  point and must not share an endpoint. max_gap states the
  largest break in coverage allowed, boundary included,
  measured from the furthest end reached, so a short interval
  nested in a long one cannot hide an overlap with the long
  one or inflate the gap after it; zero states continuous
  coverage. allow_open_end lets a null end mean still in
  force, and any successor in the group then overlaps it.
  Rows may arrive in any order. Group values compare by
  repr, so 1, True, 1.0, and "1" are four different groups, a
  None group is a group like any other, and a NaN group
  fails. Values are numbers in exact rational arithmetic or
  dates and datetimes; a null start, bool, string, NaN, or
  infinity fails with the row named, mixed kinds fail as
  incomparable, and an empty batch fails as no evidence
  unless allow_empty states otherwise. A statement that
  contradicts itself, such as closed ends beside a zero
  max_gap, raises instead of failing every batch.
  Non-overlapping is not thereby correct, since every
  interval in a group can be shifted together and stay
  disjoint, and coverage beginning or ending when it should
  is not stated; the report note says so. Non-overlap alone
  also accepts dropping the overlapping rows, or closing an
  open end early to make room; the worked example pairs it
  with row conservation.

- Monotonic sequences: within each group, ordered by a
  stated column, every stated value column moves only in its
  stated direction, so a cumulative counter that resets, a
  remaining quota that refills, or a watermark that moves
  backwards fails naming the group, the column, and the two
  rows that part, while every reading stays plausible on its
  own. Directions are stated per column when a counter rises
  and a quota drains in one table. A value is judged against
  the furthest value reached in its direction, not merely
  the previous row, so a counter that drops and partly
  recovers still reverses on the recovery row. strict states
  every successive step moves; max_step states the largest
  step allowed in the stated direction, boundary included,
  as one bound or per column, so a unit change jump fails
  even though it moves the right way. Rows may arrive in any
  order. Two rows in a group sharing an order value with
  different values fail as ambiguous, since which came first
  is unstated, unless allow_order_ties states they are
  judged in input order. Group values compare by repr, a
  None group is a group like any other, and a NaN group
  fails. Values are numbers in exact rational arithmetic or
  dates and datetimes; a null order or value, bool, string,
  NaN, or infinity fails with the row named instead of being
  skipped, mixed kinds fail as incomparable, and an empty
  batch fails as no evidence unless allow_empty states
  otherwise. A group with one row carries no comparison,
  and the report names that instead of letting it pass as
  evidence. Monotonic is not thereby correct, since a
  counter can advance by the wrong amount every step, or
  start from the wrong reading, and stay monotonic; the
  report note says so. Monotonic alone also accepts
  dropping the reversing rows, or rewriting a reading to
  match its neighbours; the worked example pairs it with
  row conservation.

- Cadence: successive events in each group sit at most a
  stated max_gap apart, boundary included, so a heartbeat
  feed that stalls for half the hour and recovers fails
  naming the group and the two rows around the hole, while
  its latest row still looks fresh and every timestamp sits
  in its own domain. min_gap states the smallest gap
  allowed, so a duplicated emission or a retry that
  published twice fails as a burst; without it, duplicate
  times are counted, not failed. expected_groups states the
  groups that must report, since a missing group has a gap
  with no far side, and window states the coverage window:
  the first event sits at most max_gap after the start, the
  last at most max_gap before the end, and no event sits
  outside it, so coverage that starts late or ends early
  fails however regular the events between are. The window
  is stated, never read from a clock. Rows may arrive in
  any order. Group values compare by repr, a None group is
  a group like any other, and a NaN group fails. Times are
  numbers in exact rational arithmetic or dates and
  datetimes; a null time, bool, string, NaN, or infinity
  fails with the row named instead of being skipped, mixed
  kinds fail as incomparable, and an empty batch fails as
  no evidence unless allow_empty states otherwise, which
  cannot be stated beside expected groups or a window. A
  group with one row and no window carries no comparison,
  and the report names that instead of letting it pass as
  evidence. Regular is not thereby correct, since events
  can arrive like clockwork carrying the wrong values,
  every timestamp can shift together and keep its gaps, and
  filler rows invented to plug a hole satisfy the gap
  bound; the report note says so. Cadence alone also
  accepts dropping a whole unexpected group or inventing
  filler rows; the worked example pairs it with row
  conservation.
- Schema evolution: a new schema version is checked against
  the old one for backward compatibility (a reader of the
  new schema can read data written under the old), forward
  compatibility (a reader of the old schema can read data
  written under the new), or both, and the counterexample
  names every breaking change with its field. A field states
  its type, whether it is required or may be absent, whether
  it may be present as null, which is a different statement,
  and a default a reader fills when data from the other
  version lacks it. An added optional field breaks neither
  direction; an added required field breaks backward unless
  it states a default; a removed optional field breaks
  neither; a removed required field breaks forward unless
  the old schema states a default. Making an optional field
  required breaks backward and making a required field
  optional breaks forward, each rescued by a default on the
  side that must fill the absence. Tightening nullable to
  non-nullable breaks backward, since old data may carry
  null; loosening it breaks forward, since new data may.
  Type widening breaks forward and type narrowing breaks
  backward, under a closed lattice stated exactly: a type
  widens to itself and to any, and int widens to float and
  to decimal, and nothing else widens, so a bool is not an
  int, a float and a decimal accept neither values of the
  other, a date is not a datetime, and str and bytes do not
  widen to each other. A union widens member by member, and
  a type change neither widening nor narrowing breaks both
  directions. A renamed field is a removal beside an
  addition, reported as exactly that with no alias guessed
  from similar names or matching types, so renaming a
  required field breaks both directions and renaming an
  optional field breaks neither while still being named.
  Readers are assumed to ignore fields they do not know;
  unknown_fields="reject" states strict readers, under
  which an added field also breaks forward and a removed
  field also breaks backward. Both direction answers are
  always computed, so stating one never hides the other.
  Compatible is not thereby correct, since a field can
  change meaning, unit, or allowed values under the same
  name and type, a default can be the wrong value to fill,
  and an int widened to float cannot represent every large
  int exactly; the report note says so. Compatibility alone
  also accepts a migration that keeps a field on paper while
  changing what it states; the worked example pairs it with
  carried-field conservation.

- As-of join: each left row is matched to the right row the
  stated direction picks for its key, the latest at or
  before it, the earliest at or after it, or the nearest
  with ties breaking to the earlier row, inside a stated
  tolerance, so a future row picked by a backward join, an
  older row picked while a newer eligible row exists, and
  a match past its tolerance fail naming the left row, the
  expected matched time, and the actual one. Point in time
  checks the timestamp a joined row carries and join
  cardinality checks fanout; neither checks the picked row
  is the eligible row it should be, and a stale pick still
  looks point in time correct. `allow_exact_matches=False`
  refuses a right row sitting exactly at the left time.
  Tolerance is the largest match distance allowed, boundary
  included, in the units of the times; the best eligible
  row beyond it means no match, and the joined row must
  carry a null matched time and null values, while
  `require_match=True` states every left row must match.
  The joined output carries one row per left row, in order,
  with the left fields untouched, so a dropped, duplicated,
  reordered, or edited left row fails as a conservation
  failure, the matched value must come from the chosen
  right row, and right rows tied at the chosen time
  carrying different values fail as ambiguous, since which
  one a rerun picks is unstated. Key values compare by
  repr, so 1, True, 1.0, and "1" are four different keys,
  a key containing None matches nothing, SQL style, and a
  NaN key fails on either side. Times are numbers in exact
  rational arithmetic or dates and datetimes; a null time,
  bool, string, NaN, or infinity fails with the side and
  row named instead of being skipped, mixed kinds fail as
  incomparable, and an empty left table fails as no
  evidence unless allow_empty states otherwise. A correct
  match is not thereby a correct value, since the chosen
  right row can carry a wrong payload this check faithfully
  copies, and a right table missing the row that should
  have matched makes the older row the latest eligible
  one; the report note says so. In the seeded eval behind
  the tests, 300 seeded random table pairs joined correctly
  pass 300 of 300, and a forward join picking the next row
  instead is detected in 242 of 242 cases where its output
  differs from the correct join.
- Rolling window: an output column is exactly the stated
  aggregate (sum, count, mean, min, max) over the previous
  stated number of rows of the same group in row order, so a
  centered or lookahead window, a window one row too wide or
  too narrow, and history leaking across a group boundary
  fail naming the row, the window rows, and the expected
  output beside the actual one. Point in time checks when a
  feature was observed and as-of join checks which past row
  it was copied from; neither recomputes the window a
  rolling feature claims to summarize, and every wrong
  window still produces plausible numbers on every row. The
  current row is included only when `include_current=True`
  states so, excluded by default. `min_periods` states how
  many contributing observations a window must hold before
  the output may be a number, the full window by default;
  below it the output must be null, so a warm-up row filled
  with zero or a partial mean fails, and a null past the
  warm-up fails the other way. `nulls="skip"` states that a
  null value occupies a window slot without contributing,
  counting toward neither the aggregate nor `min_periods`,
  and count counts the non-null values in the window;
  `nulls="fail"` states that any null value fails with its
  row named. Rows are judged in the order given and never
  reordered, so sort by the event time first. Group values
  compare by repr, so 1, True, 1.0, and "1" are four
  different groups, a None group is a group like any other,
  and a NaN group value fails. Arithmetic is exact rational
  arithmetic; float outputs get a stated relative tolerance
  (default 1e-9) because a mean like 5/3 has no exact float
  form, and int outputs must be exact. A bool, string, NaN,
  or infinity fails under either null policy instead of
  being skipped, and an empty batch fails as no evidence
  unless allow_empty states otherwise. A correct window is
  not thereby a correct feature, since the values
  summarized can be wrong, the rows can arrive in the wrong
  order, and history before the first row given is outside
  what these rows can settle; the report note says so. In
  the seeded eval behind the tests, 300 seeded random
  tables computed correctly pass 300 of 300, and a variant
  folding the current row into the window is detected in
  246 of 246 cases where its output differs from the
  correct one.

- Lag feature: an output column is exactly the value from
  the stated number of rows earlier in the same group, so
  a forgotten shift copying the current row, a shift the
  wrong way copying a future row, and history leaking
  across a group boundary fail naming the row, the source
  row, and the expected copy beside the actual one.
  Rolling recomputes an aggregate over a window; neither
  it nor point in time judges the plain copy, and the
  forgotten shift is the target wearing a feature name.
  The first stated number of rows of each group are
  warm-up and must carry null, so a filled zero fails. A
  null source value copies as null and counts as computed,
  which keeps missing history distinguishable from no
  history in the stats; a NaN source fails. The copy is
  exact, same type and equal value, so 1 lagged as 1.0 or
  True fails, and categorical values copy the same way.
  Rows are judged in the order given and never reordered,
  group values compare by repr, and an empty batch fails
  as no evidence unless allow_empty states otherwise. A
  correct lag is not thereby a correct feature, since the
  values copied can be wrong and the rows can arrive in
  the wrong order; the report note says so. In the seeded
  eval behind the tests, 300 seeded random tables lagged
  correctly pass 300 of 300, and a forgotten shift is
  detected in 290 of 290 cases where its output differs
  from the correct one.
- Categorical drift: a category column in a current batch
  stays within stated bounds of a reference batch, so an
  upstream rename inventing a label, a filter retiring a
  segment, and a mix that walked with no label new or
  missing fail naming the column and the evidence. Numeric
  drift judges numbers against a reference and domain
  contracts judge values against a stated allowed list;
  neither compares the category shares of two batches. The
  bounds are the unseen share of the current batch (zero by
  default, so one renamed label fails), the vanished share
  of the reference when stated (opt-in, because a rare
  category missing from a small batch can be ordinary
  sampling), and total variation distance between the two
  mixes, the share of the batch that would have to change
  category to restore the reference mix. A value exactly at
  a bound passes, compared in exact rational arithmetic,
  and batches below `min_rows` fail as insufficient
  evidence. Category values compare by repr, so 1, True,
  1.0, and "1" are four different categories and an
  upstream cast is a rename; None is a category like any
  other, so a null surge is mix shift, and NaN or a
  container fails. The bounds are the contract, not a
  significance test, and the check is univariate per
  column, so combinations changing while each column keeps
  its mix are outside what it can settle; the report note
  says so. In the seeded eval behind the tests, 300 seeded
  reference batches with the same category counts shuffled
  pass 300 of 300, a renamed label is detected in 300 of
  300 cases, and a mix shift moving half of every other
  label into the first is detected in 300 of 300 cases
  where its output differs from the clean batch, against a
  stated total variation bound of 0.1 in that eval.
- Nucleus truncation: the kept candidates of a sampling
  distribution are the smallest set of highest probability
  candidates reaching a stated top_p, per group when a
  group column is stated, so dropping the candidate that
  crosses the threshold, keeping one candidate too many,
  keeping a low probability candidate over a higher one,
  and truncating numbers that never summed to 1 fail
  naming the group and the masses. With a renormalized
  column stated, a kept candidate carries its probability
  divided by the kept mass and a dropped candidate
  carries zero, so a forgotten renormalization, which
  leaves the kept values summing to the kept mass and
  biases every sampler and logprob computed from them,
  fails naming the row and the expected value. A tie at
  the boundary passes either way, a kept zero probability
  candidate is not minimal, and a bool, NaN, or a
  probability outside 0 to 1 fails instead of being
  skipped. Arithmetic is exact rational arithmetic with a
  stated tolerance (default 1e-9) on the mass, the
  threshold crossing, and the renormalized values,
  because probabilities arrive rounded. Whether top_p and
  the probabilities were the right ones, and whether the
  candidate list was the full vocabulary or a shortlist
  with a missing tail, are outside what these rows can
  settle; the report note says so. In the seeded eval
  behind the tests, 300 seeded distributions truncated
  correctly pass 300 of 300, dropping the crossing
  candidate is detected in 300 of 300 cases, and keeping
  one candidate too many and forgetting to renormalize
  are each detected in 284 of 284 cases where the output
  differs from the correct one beyond the stated
  tolerance, over 3 to 12 candidates with top_p between
  0.5 and 0.99 in that eval.
- Constrained decoding: a grammar or JSON schema mask is
  applied before sampling, with masked tokens at zero
  probability or -inf logit in the stated probs or logits,
  temperature and top-p after the mask, the mask version
  pinned to the stated schema version, and the mask
  recomputed for each state, so a mask after sampling, a
  transform before the mask, a stale mask, version drift,
  and a masked token sampled or still carrying mass fail
  naming the step and state. With grammar transitions
  stated, every reachable state must offer a valid
  continuation and a path to EOS, the shortest EOS path
  must fit the stated max_tokens budget from the first
  state and from each visited state, and the trace must
  end in EOS or an accepting state, so an empty mask
  dead end, a trap state with no EOS path, and EOS
  outside the budget fail naming the state. A forced
  token, the only continuation the mask left, must carry
  logprob zero or state a forced flag, so counting it at
  its unmasked model logprob fails. Every violation found
  is named, not just the first. Thin evidence (no pipeline
  order, no mask version or mask state, no probs or
  logits, no transitions, a trace that stops before EOS
  with budget left) is unknown, not a pass, with the
  missing evidence named; `verify_constrained_decoding`
  returns pass, fail, or unknown with the full violation
  list. Whether the grammar matches the schema it claims
  to encode, and whether the stated transitions are the
  real grammar rather than a simplified copy, are outside
  what these rows can settle; the report note says so. In
  the seeded eval behind the tests, 300 seeded simulated
  grammars with clean traces pass 300 of 300, and mask
  after sampling, stale mask, empty mask, unreachable
  EOS, version drift, and masked token sampled are each
  detected in 300 of 300 cases where the faulty trace
  differs from the clean one. The eval masks are
  simulated layered grammars, not a real grammar engine,
  and that limit is stated with the numbers.
- LoRA adapter merge: a merged weight must equal base
  plus alpha over rank times B at A, recomputed cell by
  cell within a stated tolerance (default 1e-6), so
  merging with alpha instead of alpha over rank, or
  perturbing a merged cell, fails naming the module,
  the worst cell, and the expected value beside the
  actual one. The record is pinned to the stated base
  model revision and tokenizer revision, and states the
  rank, alpha, scaling, target modules, dtype, and
  device, so merging into a newer checkpoint, pairing a
  tokenizer the adapter never saw, a rank the adapter
  shapes do not carry, a missing or unexpected target
  module, and a dtype or device change fail naming the
  field. Unmerging must restore the base within the
  same tolerance, and a merged record with the adapter
  still active fails, because serving would apply the
  update twice, once folded in and once live. Every
  violation found is named, not just the first. Thin
  evidence (no revision, rank, alpha, scaling, target
  modules, dtype, device, merged or adapter active
  flag, no modules, or no unmerged weight) is unknown,
  not a pass, with the missing evidence named;
  `verify_lora_merge` returns pass, fail, or unknown
  with the full violation list. Whether the adapter was
  trained well, whether the stated base weights are the
  real checkpoint rather than a copy, and whether
  serving loads this record rather than another one are
  outside what these numbers can settle; the report
  note says so. In the seeded eval behind the tests,
  300 seeded synthetic adapters with clean merges pass
  300 of 300, and wrong scaling, adapter still active,
  unmerge not restoring the base, base revision
  mismatch, a perturbed merged cell, and dtype mismatch
  are each detected in 300 of 300 cases where the
  faulty record differs from the clean one. The eval
  matrices are synthetic, with no real model and no
  GPU, and that limit is stated with the numbers.

- Speculative decoding: a draft token must be accepted
  exactly when its uniform draw sits below min(1, p over
  q) for the stated draft and target distributions, so
  accepting a rejection anyway, which serves the draft
  distribution at that position, and rejecting a certain
  accept both fail naming the round, step, threshold, and
  draw. The first rejection stops the round: the stated
  residual distribution must recompute as norm(max(0, p
  minus q)), the resampled token must sit inside its
  support, so resampling from the target itself fails,
  and no later draft token may be examined or emitted,
  because it was conditioned on a prefix that never
  happened. An all accepted round must state its bonus
  target distribution and a bonus token inside its
  support. Emitted tokens must be the accepted prefix
  plus exactly one replacement or bonus token, positions
  must run consecutively within and across rounds, and
  the trace is pinned to the stated draft model, target
  model, and tokenizer revisions, sampling mode, and
  gamma. Every violation found is named, not just the
  first. Thin evidence (no revision, mode, gamma, or
  rounds, a round without its start position, draft
  tokens, steps, or emitted tokens, a step without its
  distributions, uniform draw, or accepted flag, a
  rejection without its residual or resampled token, or
  an all accepted round without its bonus distribution
  or bonus token) is unknown, not a pass, with the
  missing evidence named; `verify_speculative_decoding`
  returns pass, fail, or unknown with the full violation
  list. Whether the stated distributions are the ones
  the models actually produced, whether the uniform
  draws were drawn fairly rather than chosen after the
  fact, and whether the resampled and bonus tokens were
  drawn from their distributions rather than picked from
  inside their support are outside what these numbers
  can settle; the report note says so. In the seeded
  eval behind the tests, 300 seeded synthetic traces
  with clean rounds pass 300 of 300, and an acceptance
  flip, a resample outside the residual, an emitted
  discarded token, a bonus token outside the target, a
  position gap, and a revision mismatch are each
  detected in 300 of 300 cases where the faulty record
  differs from the clean one. The eval distributions are
  synthetic, with no real model and no GPU, and that
  limit is stated with the numbers.

- Prefix (KV) cache: a paged cache snapshot where every
  block holds exactly the request tokens at its position,
  so reusing a block for a different prompt fails naming
  the request, position, and expected tokens. The same
  prefix must live in one physical block: two blocks with
  the same prefix hash fail as a duplicated prefix, blocks
  with different parents or tokens sharing a hash fail as
  a collision, and the same parent and tokens under two
  hashes fail as inconsistent, because a later lookup
  would miss a resident block. Each block parent hash
  must be the previous block hash in every request that
  uses it, with None for a first block; hash identity is
  judged over full blocks only, since a partial block
  hash is provisional while the block can still grow.
  Reference counts must recompute from the live requests
  in the snapshot, so a count that leaks a block forever
  or frees one still being read fails naming both
  numbers. Cache hits must form a leading prefix of full
  blocks, cached tokens must recompute as the leading hit
  blocks times the block size, and computed tokens as
  the rest, so a hit claimed past a miss or in the middle
  of a block fails. Only full blocks are shareable in
  the stated paged model: a partial block held by two
  requests, sitting idle in the cache, or claimed as a
  hit fails, and a shared block stated writable fails,
  because one request could append into another prefix
  instead of copying on write. Evictions must state a
  reference count of zero and name a block no live
  request references and the snapshot no longer holds.
  The snapshot is pinned to the stated model and
  tokenizer revisions, block size, and capacity, and
  holding more blocks than capacity fails. Every
  violation found is named, not just the first. Thin
  evidence (no revision, block size, capacity, blocks,
  requests, or evictions field, a block without its id,
  tokens, reference count, or hashes, a request without
  its id, tokens, blocks, or cached and computed counts,
  a block entry without its hit flag, an eviction without
  its reference count) is unknown, not a pass, with the
  missing evidence named; `verify_prefix_cache` returns
  pass, fail, or unknown with the full violation list.
  Whether the tensors inside a block are the ones the
  model actually computed for those tokens, whether a
  block flagged as a hit was really resident before the
  request arrived rather than computed and relabelled,
  and whether the stated hashes came from the hash
  function the engine claims are outside what these
  numbers can settle; the report note says so. In the
  seeded eval behind the tests, 300 seeded synthetic
  snapshots with shared prefixes pass 300 of 300, and a
  flipped block token, a duplicated prefix block, a
  drifting reference count, an eviction of a block in
  use, overstated cached tokens, and a revision mismatch
  are each detected in 300 of 300 cases. The eval tokens
  are synthetic, with no real model, no GPU, and no real
  KV tensors, and that limit is stated with the numbers.

- Mixture of experts routing: assignments must be the top
  k experts by router probability, in descending order,
  with a tie at the boundary allowed either way, so
  routing a token to an expert outside its top k fails
  naming the token, the worst selected expert, and the
  best unselected one. Gate weights must renormalize the
  selected router probabilities to sum to 1 within a
  stated tolerance (default 1e-6), so stating the raw
  router probabilities as weights, which shrinks each
  expert contribution by the mass the unselected experts
  held, fails naming the expected weight. Capacity per
  expert must recompute as the capacity factor times the
  assignments per expert at perfect balance, rounded up
  and at least 1, and admission must run in token order,
  then assignment order, until each expert buffer fills,
  with each admitted assignment stating its slot and a
  dropped assignment stating none, so admitting past
  capacity, dropping while an expert still had room, and
  a slot that does not match the order of admission fail
  naming the token and expert. The admitted load per
  expert, the admitted and dropped counts, and the
  auxiliary load balancing loss, the number of experts
  times the sum of assigned fraction times mean router
  probability per expert, must recompute from the
  assignments, so a summary that hides an overloaded
  expert fails beside the recomputed numbers. The batch
  is pinned to the stated model and tokenizer revisions,
  expert count, top k, and capacity factor. A dropless
  policy, expert choice routing, or unrenormalized gate
  weights are different policies and need a different
  contract; this one states the policy above. Every
  violation found is named, not just the first. Thin
  evidence (no revision, expert count, top k, capacity
  factor or capacity, tokens, expert loads, admitted or
  dropped counts, or auxiliary loss, a token without its
  id, router probabilities, or assignments, an assignment
  without its expert, weight, admitted flag, or slot) is
  unknown, not a pass, with the missing evidence named;
  `verify_moe_routing` returns pass, fail, or unknown
  with the full violation list. Whether the stated router
  probabilities are the ones the model actually produced,
  whether the expert outputs were really combined with
  the stated weights, and whether a dropped token really
  bypassed its expert are outside what these numbers can
  settle; the report note says so. In the seeded eval
  behind the tests, 300 seeded synthetic batches with
  clean routing pass 300 of 300, and a perturbed gate
  weight, a wrong expert, a drifting expert load, an
  overstated capacity, a wrong auxiliary loss, and a
  revision mismatch are each detected in 300 of 300
  cases. The eval probabilities are synthetic, with no
  real model and no GPU, and that limit is stated with
  the numbers.

- Pipeline parallel schedules: a GPipe or 1F1B trace
  must follow the stated phase order on every stage,
  GPipe running every forward before any backward and
  1F1B warming up with the forwards from that stage to
  the end of the pipeline, then alternating one backward
  and one forward, then cooling down with the remaining
  backwards, so a GPipe flush naming 1F1B fails naming
  the stage whose order and held activations break the
  stated bound. Every event must start at the earliest
  time its stage order and its dependencies allow, a
  forward needing the previous stage forward for the same
  microbatch plus the stated communication time and a
  backward needing its own forward and the next stage
  backward plus communication, so a backward starting
  before its gradient arrives, two events overlapping on
  one stage, and an event delayed past its earliest start
  each fail naming the stage, microbatch, and phase. The
  makespan, idle time and utilization per stage, bubble
  fraction, peak in flight microbatches, peak activation
  bytes, warmup and cooldown counts, gradient scale of
  one over the microbatch count, and optimizer step time
  must recompute from the stated stage times, so a bubble
  stated at zero over idle stages, a memory peak stated
  below the activations really held, and an optimizer
  step before the last backward finishes fail beside the
  recomputed numbers. With unit stage times and no
  communication the recomputation gives the textbook
  bubble fraction of stages minus one over microbatches
  plus stages minus one under either policy, while the
  peak held activations differ, all microbatches under
  GPipe and the warmup count under 1F1B. The trace is
  pinned to the stated model and tokenizer revisions,
  schedule, stage and microbatch counts, communication
  time, stage times, and activation bytes. Interleaved or
  virtual pipeline schedules, zero bubble schedules, and
  hardware jitter beyond the stated tolerance (default
  1e-6 in the stated time units) are different policies
  and need a different contract; this one states the two
  policies above. Every violation found is named, not
  just the first. Thin evidence (no revision, schedule,
  stage or microbatch count, communication time, stage
  times, activation bytes, events, or summaries, an event
  without its stage, microbatch, phase, start, or end) is
  unknown, not a pass, with the missing evidence named;
  `verify_pipeline_parallel` returns pass, fail, or
  unknown with the full violation list. Whether the
  stated stage times are the times the hardware really
  took, whether the activations held are the tensors the
  forward pass really produced, and whether the optimizer
  really waited for the stated step time are outside what
  these numbers can settle; the report note says so. In
  the seeded eval behind the tests, 300 seeded synthetic
  geometries with clean traces pass 300 of 300, and an
  understated bubble, an understated peak, a delayed
  event, an early backward, an understated makespan, and
  a revision mismatch are each detected in 300 of 300
  cases. The eval times are synthetic, with no real model
  and no GPU, and that limit is stated with the numbers.

- Rollout weight sync for reinforcement learning
  post-training: syncs must chain from the stated
  initial version to strictly newer versions, a policy
  version being a trainer step count, so a skipped or
  replayed version fails naming the sync. Every rollout
  worker must receive every weight shard exactly once,
  the shard bytes for one shard index agreeing across
  workers and summing per worker to the stated weight
  bytes, with each shard checksum matching the trainer
  checksum for that shard, so a missing shard or a
  checksum from the previous version fails naming the
  worker and shard. A worker applies a sync only after
  its last shard arrived and states the new version and
  the trainer checksum when it applies, and the sync
  completes when the last worker applies, so applying
  early and generating with a mix of two versions, and
  one worker left on the old version while the summary
  claims the fleet moved, both fail. A trajectory must
  state the policy version its worker had applied when
  the trajectory started, so under the async pinned
  mode a trajectory spanning a sync keeps the old
  version and relabelling it with the new one fails,
  while under the barrier mode no trajectory interval
  overlaps a sync window at all. Admission is exact: a
  trajectory is admitted exactly when the trainer step
  at admission minus its policy version sits between
  zero and the stated maximum staleness, so admitted
  stale work and silently dropped fresh work both fail
  naming the trajectory and its staleness. The sync
  count, final version per worker, admitted and dropped
  counts, largest and mean admitted staleness, and
  total bytes transferred must recompute from the
  record. The record is pinned to the stated model and
  tokenizer revisions, sync mode, worker and shard
  counts, weight bytes, staleness bound, and initial
  version. Partial or delta weight updates, version
  schemes that are not trainer step counts, and
  admission rules with sampling or prioritization are
  different policies and need a different contract;
  this one states the policy above. Every violation
  found is named, not just the first. Thin evidence (no
  revision, mode, worker or shard count, weight bytes,
  staleness bound, initial version, syncs,
  trajectories, or summaries, a sync without its
  versions, checksums, times, shards, or workers, a
  shard, worker, or trajectory without its fields) is
  unknown, not a pass, with the missing evidence named;
  `verify_rollout_weight_sync` returns pass, fail, or
  unknown with the full violation list. Whether the
  stated checksums are the checksums of the tensors
  that really moved, whether a worker really generated
  with the version it states, and whether the trainer
  really admitted the trajectories it states are
  outside what these numbers can settle; the report
  note says so. In the seeded eval behind the tests,
  300 seeded synthetic fleets with clean records pass
  300 of 300, and a partial apply, stale work admitted,
  a wrong version claim, a flipped shard checksum,
  understated bytes transferred, and a revision
  mismatch are each detected in 300 of 300 cases. The
  eval versions, checksums, and times are synthetic,
  with no real trainer, no real rollout workers, and no
  GPU, and that limit is stated with the numbers.
- Gradient accumulation windows: microbatch weights
  recompute under the stated normalization over the
  window that ran, token mean weighting each microbatch
  by its share of the window valid tokens and
  microbatch mean weighting each microbatch mean
  equally, so averaging means over uneven token counts
  while claiming a token mean fails naming the
  microbatch. A partial window is last only and scales
  by its own microbatches and tokens, never by the
  stated accumulation count, so the short final window
  of an epoch shrinking its step by the missing
  fraction fails, and a short window mid run fails as
  a dropped microbatch. Gradients are zeroed after the
  previous step and before each window, clipping runs
  once on the accumulated gradient after the last
  microbatch with coefficient min(1, maximum norm over
  the accumulated norm), and the optimizer steps
  exactly once per window after clipping, at the
  linear warmup rate stated for that optimizer step,
  so stepping or advancing the schedule per microbatch
  and clipping per microbatch both fail. Microbatch
  and window ids and optimizer steps run consecutively
  from the stated initial step, microbatch intervals
  do not overlap, and the window and microbatch
  counts, optimizer steps, total valid tokens and
  sequences, partial windows, token mean loss, final
  optimizer step, and effective batch sequences must
  recompute from the record. The record is pinned to
  the stated model and tokenizer revisions,
  normalization, accumulation steps, sequences per
  microbatch, maximum sequence length, base learning
  rate, warmup steps, maximum gradient norm, and
  initial optimizer step. Loss normalization by
  sequence count with variable sequences per
  microbatch, accumulation across data parallel ranks,
  and schedules past linear warmup are different
  policies and need a different contract; this one
  states the two modes above. Every violation found
  is named, not just the first. Thin evidence (no
  revision, mode, accumulation count, geometry, rate,
  warmup, norm bound, initial step, windows, or
  summaries, a window or microbatch without its
  fields) is unknown, not a pass, with the missing
  evidence named; `verify_gradient_accumulation`
  returns pass, fail, or unknown with the full
  violation list. Whether the stated loss sums came
  from the stated tokens, whether the gradients really
  accumulated without an early step, and whether the
  optimizer really stepped at the stated rate are
  outside what these numbers can settle, and the
  report note says so. In the seeded eval behind the
  tests, 300 seeded synthetic runs with clean records
  pass 300 of 300, a norm exactly at the clip bound
  passes 300 of 300, and a partial window scaled by
  the full count, a premature optimizer step, skipped
  clipping, gradients not zeroed, a learning rate
  ahead of the schedule, an understated mean loss,
  and a revision mismatch are each detected in 300 of
  300 cases with their named kinds. The eval losses,
  norms, and times are synthetic, with no real model,
  no real optimizer, and no GPU, and that limit is
  stated with the numbers.

Each invariant is a predicate (`is_separated`, `schema_holds`,
`leakage_free`, `unique_keys`, `point_in_time_ok`,
`join_cardinality`, `dedupe_ok`, `idempotent_ok`,
`aggregation_ok`, `drift_ok`, `foreign_key_ok`,
`reconciliation_ok`, `freshness_ok`, `domain_ok`,
`ordering_ok`, `implication_ok`, `interval_ok`,
`monotonic_ok`, `cadence_ok`,
`schema_evolution_ok`, `as_of_join_ok`, `rolling_ok`,
`lag_ok`, `category_drift_ok`, `nucleus_ok`,
`constrained_decoding_ok`, `lora_merge_ok`,
`speculative_decoding_ok`, `prefix_cache_ok`,
`moe_routing_ok`, `pipeline_parallel_ok`,
`rollout_weight_sync_ok`,
`gradient_accumulation_ok`),
a contract
factory for `check()`
(`separation_contract`, `schema_contract`, `leakage_contract`,
`unique_contract`, `point_in_time_contract`, `join_contract`,
`dedupe_contract`, `idempotency_contract`,
`aggregation_contract`, `drift_contract`,
`foreign_key_contract`, `reconciliation_contract`,
`freshness_contract`, `domain_contract`,
`ordering_contract`, `implication_contract`,
`interval_contract`, `monotonic_contract`,
`cadence_contract`, `schema_evolution_contract`,
`as_of_join_contract`, `rolling_contract`, `lag_contract`,
`category_drift_contract`, `nucleus_contract`,
`constrained_decoding_contract`,
`lora_merge_contract`,
`speculative_decoding_contract`,
`prefix_cache_contract`, `moe_routing_contract`,
`pipeline_parallel_contract`,
`rollout_weight_sync_contract`,
`gradient_accumulation_contract`),
and a direct checker for data you already have
(`check_separation`, `check_schema`, `check_leakage`,
`check_unique`, `check_point_in_time`, `check_join`,
`check_dedupe`, `check_idempotent`, `check_aggregation`,
`check_drift`, `check_foreign_key`, `check_reconciliation`,
`check_freshness`, `check_domain`, `check_ordering`,
`check_implication`, `check_interval`,
`check_monotonic`, `check_cadence`,
`check_schema_evolution`, `check_as_of_join`,
`check_rolling`, `check_lag`, `check_category_drift`, `check_nucleus`,
`check_constrained_decoding`, `check_lora_merge`,
`check_speculative_decoding`,
`check_prefix_cache`, `check_moe_routing`,
`check_pipeline_parallel`,
`check_rollout_weight_sync`,
`check_gradient_accumulation`).
`drift_stats` gives the
per-column PSI, bin
shares, and quantile shifts without a verdict, the way
`join_stats`, `aggregation_stats`, `foreign_key_stats`,
`reconciliation_stats`, `freshness_stats`, `domain_stats`,
`ordering_stats`, `implication_stats`,
`interval_stats`, `monotonic_stats`, `cadence_stats`,
`schema_evolution_stats`, `as_of_join_stats`,
`rolling_stats`, `lag_stats`, `category_drift_stats`,
`nucleus_stats`, `constrained_decoding_stats`,
`lora_merge_stats`,
`speculative_decoding_stats`,
`prefix_cache_stats`, `moe_routing_stats`,
`pipeline_parallel_stats`,
`rollout_weight_sync_stats`, and
`gradient_accumulation_stats` give their
arithmetic.
Direct checks return verdict TESTED with the row count: exact
over these rows, silent about tomorrow's.

The point-in-time check, on a traffic feature joined one tick
too late (real output):

```console
>>> check_point_in_time(rows, "event_time",
...                     {"traffic": "traffic_observed_at"}).summary()
"check_point_in_time: FAILED cases=1 counterexample={'reason': 'feature observed after the event time (future leakage)', 'row': 0, 'feature': 'traffic', 'event_time': '100', 'observed_at': '101', 'lag': 'None'}"
```

The join check, on a customer table that quietly grew a duplicate
id (real output):

```console
>>> check_join(orders, customers, "customer_id", how="left",
...            expect="many_to_one").summary()
"check_join: FAILED cases=6 counterexample={'reason': 'join is not many_to_one: right key is duplicated', 'side': 'right', 'key': {'customer_id': '10'}, 'rows': [0, 1], 'relationship': 'many_to_many', 'predicted_output_rows': 5, 'left_rows': 3, 'right_rows': 3}"
```

Three orders in, five rows out, and every total after that join
is wrong for customer 10. `join_stats` gives the same arithmetic
without running the join: matched and unmatched rows per side,
duplicate key counts, and the worst fanout any single row
produces.

The dedupe check, on a retry whose mutated copy was kept instead
of the original event (real output):

```console
>>> check_dedupe(rows, kept_last, "event_id").summary()
'check_dedupe: FAILED cases=4 counterexample={\'reason\': \'kept row is not the first occurrence (payload differs)\', \'key\': {\'event_id\': \'2\'}, \'input_row\': 1, \'output_row\': 1, \'expected\': "{\'event_id\': 2, \'amount\': 20}", \'actual\': "{\'event_id\': 2, \'amount\': 99}"}'
>>> check_idempotent(dedupe_events, rows).summary()
'check_idempotent: TESTED cases=4'
```

The second line is the rerun guarantee: deduping already deduped
rows changes nothing, so the job is safe to retry.

The aggregation check, on daily store totals where one store was
filtered out before grouping (real output):

```console
>>> check_aggregation(rows, grouped, "store",
...                   {"total_cents": ("amount_cents", "sum"),
...                    "orders": (None, "count")}).summary()
"check_aggregation: FAILED cases=3 counterexample={'reason': 'group dropped by aggregation', 'group': {'store': \"'b\"'}, 'input_rows_in_group': 1}"
```

The drift check, on a minutes column shifted by a unit change
upstream while the schema stayed perfect (real output, with
`reference` holding minutes 0 to 99 and `current` the same
batch shifted by 30):

```console
>>> check_drift(reference, current, "minutes").counterexample["psi"]
'2.486142565446914'
>>> check_drift(reference, reference, "minutes").summary()
'check_drift: TESTED cases=200'
```

The stated maximum PSI is 0.25 by default, so the shifted
batch fails with the column, both medians, the quantile
shifts, and the bin shares named. A batch whose top decile
moved to 1000 instead passes PSI at exactly 0.0, because the
top bin share never changed; stating
`max_normalized_quantile_shift=1.0` catches it at a normalized
p90 shift of 1.84. Both behaviors are pinned by tests, because
a drift check should state what it cannot see.

The foreign key check, on orders carrying one order for a
customer the customer table no longer has (real output, with
`orders` holding four orders for customers 10, 20, and 30 plus
one for customer 99, and `customers` holding those three):

```console
>>> check_foreign_key(orders, customers, "customer_id",
...                   parent_key="id",
...                   allow_null=False).summary()
"check_foreign_key: FAILED cases=8 counterexample={'reason': 'orphan child key references no parent row (an inner join would drop the row silently)', 'side': 'child', 'row': 4, 'key': {'customer_id': '99'}, 'distinct_orphan_keys': 1, 'max_orphan_fraction': '0.0', 'child_rows': 5, 'parent_rows': 3, 'matched_rows': 4, 'orphan_rows': 1, 'orphan_fraction': '0.2'}"
```

An inner join would have dropped that order and every total
after it would be short by one order, with nothing in the
output saying so. `foreign_key_stats` gives the matched,
orphan, and null counts, the distinct orphan keys, and the
parent keys no child references, without a verdict.

The reconciliation check, on detail rows whose control totals
have the two stores swapped, so the grand total still matches
at 350 while both stores are wrong (real output, with `detail`
holding store a orders of 100 and 50 and a store b order of
200, and `swapped` carrying control totals of 200 for a and
150 for b):

```console
>>> check_reconciliation(detail, swapped, "store",
...                      {"amount_cents":
...                       "total_cents"}).summary()
"check_reconciliation: FAILED cases=5 counterexample={'reason': 'measure sum for the key does not reconcile between the two tables within the stated tolerance', 'key': {'store': \"'a\"'}, 'column': 'amount_cents', 'right_column': 'total_cents', 'left_total': '150', 'right_total': '200', 'difference': '-50', 'abs_tol': '0', 'rel_tol': '0', 'left_rows_in_key': 2, 'right_rows_in_key': 1, 'left_rows': 3, 'right_rows': 2, 'matched_keys': 2, 'keys_only_left': 0, 'keys_only_right': 0, 'mismatched_keys': 2}"
>>> check_reconciliation(detail, control, "store",
...                      {"amount_cents":
...                       "total_cents"}).summary()
'check_reconciliation: TESTED cases=5'
```

A grand-total check passes the first pair and the dashboard
for either store is still wrong. `reconciliation_stats` gives
the matched, one-sided, and mismatched key counts, the grand
totals per side, and the largest per-key difference, without
a verdict.

The freshness check, on an hourly store feed where store c has
stopped reporting while stores a and b keep the latest row
young (real output, with `events` holding a row from store a
at minute 990 and store b at 975, judged as of minute 1000
with a 60 minute bound):

```console
>>> check_freshness(events, "event_time", 1000, 60,
...                 group_cols="store",
...                 expected_groups=["a", "b", "c"],
...                 max_future_skew=5).summary()
"check_freshness: FAILED cases=2 counterexample={'reason': 'expected group has no rows (the group has stopped reporting, or never started)', 'group': {'store': \"'c\"'}, 'expected_groups': 3, 'rows': 2, 'as_of': '1000', 'latest': '990', 'age': '10', 'groups': 2, 'missing_groups': 1, 'future_rows': 0}"
>>> check_freshness(events_with_c, "event_time", 1000, 60,
...                 group_cols="store",
...                 expected_groups=["a", "b", "c"],
...                 max_future_skew=5).summary()
'check_freshness: TESTED cases=3'
```

The overall age is 10 minutes and the feed is still broken,
because store c sent nothing. `freshness_stats` gives the
latest row and its age overall and per group, the missing and
unexpected groups, and the future-row count, without a
verdict, so a group approaching its bound is visible before
it crosses.

The domain check, on sensor readings whose temperature column
switched to Fahrenheit upstream while the schema stayed perfect
(real output):

```console
>>> check_domain(readings_fahrenheit, READING_SPEC).summary()
"check_domain: FAILED cases=4 counterexample={'reason': 'value is above the stated maximum', 'row': 0, 'column': 'temp_c', 'value': '88.7', 'stated': {'min': '-40', 'min_exclusive': False, 'max': '60', 'max_exclusive': False}, 'column_violations': 4, 'rows': 4, 'columns': 4, 'violations': 4}"
>>> check_domain(readings, READING_SPEC).summary()
'check_domain: TESTED cases=4'
```

Every reading is out of range, and the counterexample names the
first row, the stated bounds, and the violation count for the
whole batch. `domain_stats` gives the per-column null counts
and exact fractions, distinct counts, observed numeric extremes,
and violation counts without a verdict.

The ordering check, on shipments whose first delivery scan
landed before the shipment left (real output, with
`SHIPMENTS` holding four shipments in minutes and
`SHIPMENT_CHAIN` stating created, paid, shipped, delivered
with a week at most between neighbouring stages):

```console
>>> check_ordering(shipments_delivered_early,
...                SHIPMENT_CHAIN).summary()
"check_ordering: FAILED cases=4 counterexample={'reason': 'later column is before the earlier column (the row describes an impossible sequence)', 'row': 0, 'chain': ['created_at', 'paid_at', 'shipped_at', 'delivered_at'], 'earlier_column': 'shipped_at', 'later_column': 'delivered_at', 'earlier_value': '200', 'later_value': '100', 'gap': '-100', 'stated': {'strict': False, 'max_gap': '10080'}, 'chain_violations': 1, 'rows': 4, 'chains': 1, 'violations': 1}"
>>> check_ordering(SHIPMENTS, SHIPMENT_CHAIN).summary()
'check_ordering: TESTED cases=4'
```

Every timestamp in the first batch is a plausible minute
count, and the row is still impossible. `ordering_stats`
gives the comparisons, nulls, and smallest and largest
stage gaps per chain without a verdict, so a gap
approaching its stated bound is visible before it crosses.

The implication check, on checkouts whose refund doubled
past the amount paid (real output, with `CHECKOUTS` holding
four checkouts and `CHECKOUT_RULES` stating delivered
implies its times, a positive refund implies a refunded
status and a refund no larger than the amount paid, a
discount implies a coupon, and cancelled implies never
shipped):

```console
>>> check_implication(checkouts_refund_doubled,
...                   CHECKOUT_RULES).summary()
"check_implication: FAILED cases=4 counterexample={'reason': 'row triggers the rule but breaks its then side (the row contradicts itself)', 'row': 1, 'rule': 'refund-is-a-refund', 'rule_index': 1, 'when': {'refund_cents': '16000'}, 'failed': [{'column': 'refund_cents', 'value': '16000', 'stated': {'lte_column': 'paid_cents'}, 'other_column': 'paid_cents', 'other_value': '8000'}], 'rule_violations': 1, 'rows': 4, 'rules': 4, 'violations': 1}"
>>> check_implication(CHECKOUTS, CHECKOUT_RULES).summary()
'check_implication: TESTED cases=4'
```

Every value in the first batch is a plausible cent amount,
and the row still contradicts itself. `implication_stats`
gives the triggered, satisfied, and violation counts per
rule without a verdict, so a rule that never triggered on a
batch, and therefore carries no evidence, is visible
instead of passing quietly.

The interval check, on price periods where a price change was
applied without closing the period before it (real output,
with `PRICES` holding five periods for two products, coverage
stated continuous and the current price of each product
open-ended):

```console
>>> check_interval(prices_not_closed, "valid_from",
...                "valid_to", group_cols="product",
...                max_gap=0,
...                allow_open_end=True).summary()
"check_interval: FAILED cases=5 counterexample={'reason': 'intervals in the same group overlap (the same time is claimed twice, so a join against this table fans out or picks one row arbitrarily)', 'row': 1, 'other_row': 0, 'group': {'product': \"'a\"'}, 'start_column': 'valid_from', 'end_column': 'valid_to', 'start': '100', 'end': '200', 'other_start': '0', 'other_end': '150', 'stated': {'end_inclusive': False, 'allow_open_end': True, 'max_gap': '0'}, 'gap': '-50', 'rows': 5, 'groups': 2, 'intervals': 5, 'violations': 1}"
>>> check_interval(PRICES, "valid_from", "valid_to",
...                group_cols="product", max_gap=0,
...                allow_open_end=True).summary()
'check_interval: TESTED cases=5'
```

Both periods are well formed on their own; together they
price the same days twice, and an orders join doubles them.
`interval_stats` gives the group, comparison, overlap, and
open-ended counts and the smallest and largest coverage gaps
without a verdict, so a gap approaching its stated bound is
visible before it crosses.

The schema evolution check, on an order schema migration that
renames the required status field to order_status, which is a
removal beside an addition and breaks both directions at once
(real output, with `ORDER_SCHEMA_V1` and `ORDER_SCHEMA_V2`
holding the worked example versions, version 2 adding an
optional coupon code, a required currency with a stated
default, and dropping an optional legacy note):

```console
>>> report = check_schema_evolution(ORDER_SCHEMA_V1, renamed)
>>> [(c["field"], c["kind"])
...  for c in report.counterexample["breaking_changes"]]
[('status', 'field_removed'), ('order_status', 'field_added')]
>>> check_schema_evolution(ORDER_SCHEMA_V1,
...                        ORDER_SCHEMA_V2).summary()
'check_schema_evolution: TESTED cases=7'
```

No alias is guessed from the similar name or the matching
type, and the verdict names each breaking change with its
field. `schema_evolution_stats` gives the added, removed, and
changed field counts, every change with the directions it
breaks, and both compatibility answers without a verdict, so
a change that breaks only the direction nobody stated is
still visible.

The as-of join check, on orders priced from a price history
where the first order carries the next price instead of the
latest eligible one (real output, with `PRICE_ORDERS` and
`PRICE_HISTORY` holding the worked example tables and
`joined_future` carrying the day 120 price on the day 100
order):

```console
>>> check_as_of_join(PRICE_ORDERS, PRICE_HISTORY,
...                  joined_future, "product", "day",
...                  "effective_day",
...                  value_cols="price_cents",
...                  tolerance=30).counterexample["reason"]
'matched row is from the future (a backward as-of join picked a right row after the left row, so every feature built on it leaks)'
>>> check_as_of_join(PRICE_ORDERS, PRICE_HISTORY, joined,
...                  "product", "day", "effective_day",
...                  value_cols="price_cents",
...                  tolerance=30).summary()
'check_as_of_join: TESTED cases=8'
```

The future price is a real price for the right product, and
the counterexample still names the expected match at day 90
beside the actual day 120. `as_of_join_stats` gives the
expected matched and unmatched counts, exact, missed, wrong,
future, beyond tolerance, and ambiguous match counts, and
the smallest and largest match distances without a verdict,
so a match distance approaching its tolerance is visible
before it crosses.

The rolling check, on daily store sales whose previous three
days feature was computed with a centered window, so day 3
carries days 2 to 4 instead of days 0 to 2 (real output, with
`SALES_DAYS` holding the worked example rows and `featured`
carrying the correct feature):

```console
>>> check_rolling(centered, "amount_cents", "prev3_cents",
...               3, group_cols="store").summary()
"check_rolling: FAILED cases=9 counterexample={'reason': 'rolling output does not recompute from the stated window (a window including the current row, a centered or lookahead window, an off by one window, or history leaking across a group boundary all land here)', 'row': 3, 'group': {'store': \"'a'\"}, 'value_column': 'amount_cents', 'output_column': 'prev3_cents', 'window_rows': [0, 1, 2], 'actual': '9000', 'stated': {'window': 3, 'op': 'sum', 'include_current': False, 'min_periods': 3, 'nulls': 'skip'}, 'observations': 3, 'expected': '6000', 'rows': 9, 'groups': 2, 'computed_rows': 3, 'warmup_rows': 6, 'violations': 1}"
>>> check_rolling(featured, "amount_cents", "prev3_cents",
...               3, group_cols="store").summary()
'check_rolling: TESTED cases=9'
```

The centered sum is a real three day sum for the right store,
and the counterexample still names the window rows that
should have produced it. `rolling_stats` gives the computed,
warm-up, and unjudged row counts, the mismatch, warm-up
violation, and missing output counts, and the largest
absolute difference from the recomputed window, without a
verdict, so a window drifting off by a little is visible
before it is off by a lot.

The lag check, on daily store sales whose previous day
feature forgot its shift, so every row carries its own
amount (real output, with `featured` carrying the correct
feature):

```console
>>> check_lag(forgotten, "amount_cents", "prev_day_cents",
...           group_cols="store").summary()
"check_lag: FAILED cases=9 counterexample={'reason': 'lag output is not null during warm-up (the group holds fewer than the stated periods of history, so a filled zero or a value borrowed from another group is dressed as history)', 'row': 0, 'group': {'store': \"'a\"'}, 'value_column': 'amount_cents', 'output_column': 'prev_day_cents', 'source_row': None, 'actual': '1000', 'stated': {'periods': 1}, 'expected': None, 'rows': 9, 'groups': 2, 'computed_rows': 7, 'warmup_rows': 2, 'violations': 9}"
>>> check_lag(featured, "amount_cents", "prev_day_cents",
...           group_cols="store").summary()
'check_lag: TESTED cases=9'
```

Every value in the forgotten shift is a real amount for
the right store, and the counterexample still names the
warm-up row that should have carried null. `lag_stats`
gives the computed, warm-up, and unjudged row counts, the
null source, mismatch, warm-up violation, and missing
output counts, without a verdict.

The categorical drift check, on a payment batch whose
wallet method was renamed upstream (real output, with
`published` carrying the reference mix):

```console
>>> check_category_drift(REFERENCE_PAYMENTS, renamed, "pay",
...                      max_unseen_fraction=0.0,
...                      max_vanished_fraction=0.05,
...                      max_total_variation=0.25).summary()
"check_category_drift: FAILED cases=200 counterexample={'reason': 'categorical drift: unseen categories above the stated maximum share of the current batch (an upstream rename or a new code no encoder was fitted on lands here)', 'column': 'pay', 'reference_rows': 100, 'current_rows': 100, 'reference_categories': 3, 'current_categories': 3, 'unseen_fraction': '0.2', 'vanished_fraction': '0.2', 'total_variation': '0.2', 'max_unseen_fraction': '0.0', 'unseen_categories': [{'category': "'WALLET'", 'current_count': 20, 'current_share': 0.2, 'first_row': 80}], 'unseen_category_count': 1}"
>>> check_category_drift(REFERENCE_PAYMENTS, published, "pay",
...                      max_unseen_fraction=0.0,
...                      max_vanished_fraction=0.05,
...                      max_total_variation=0.25).summary()
'check_category_drift: TESTED cases=200'
```

Every renamed value is a plausible string and the schema
passes, and the counterexample still names the unseen
label, its share, and the row it first arrived on.
`category_drift_stats` gives the per-category counts and
shares on both sides, the unseen and vanished categories,
and the category whose share moved most, without a
verdict.

The nucleus check, on next token candidates whose crossing
candidate was dropped (real output):

```console
>>> check_nucleus(broken, renormalized_col="renorm",
...               group_col="prompt", top_p=0.9).summary()
"check_nucleus: FAILED cases=7 counterexample={'reason': 'nucleus truncation: kept mass below top_p (the candidate that crosses the threshold was dropped, or the truncation ran before the probabilities were final)', 'group': \"'prompt-1'\", 'candidates': 4, 'kept': 2, 'top_p': '0.9', 'total_mass': '1.0', 'kept_mass': '0.8', 'dropped_mass': '0.2', 'most_probable_dropped_row': 2, 'most_probable_dropped_prob': '0.12'}"
>>> check_nucleus(truncated, renormalized_col="renorm",
...               group_col="prompt", top_p=0.9).summary()
'check_nucleus: TESTED cases=7'
```

Every kept probability is plausible on its own and the
renormalized values still sum to 1 over the kept set; the
counterexample names the prompt whose kept mass fell short
of the stated top_p and the candidate that should have
crossed it. `nucleus_stats` gives the candidate and kept
counts, the kept and dropped mass, and the boundary
probabilities per group, without a verdict.

The constrained decoding check, on a JSON object trace
whose mask at the value step was computed for the colon
state and reused (real output):

```console
>>> check_constrained_decoding(broken, JSON_SCHEMA_VERSION,
...                            JSON_MAX_TOKENS,
...                            transitions=JSON_TRANSITIONS).summary()
"check_constrained_decoding: FAILED cases=6 counterexample={'kind': 'stale_mask', 'reason': 'constrained decoding: mask was computed for a different state than the one sampled from (stale mask reused after a token)', 'step': 3, 'mask_state': \"'colon_name'\", 'state': \"'name_value'\", 'sampled': '\\'\"ada\"\\'', 'violation_count': 1, 'violations': [{'kind': 'stale_mask', 'reason': 'constrained decoding: mask was computed for a different state than the one sampled from (stale mask reused after a token)', 'step': 3, 'mask_state': \"'colon_name'\", 'state': \"'name_value'\", 'sampled': '\\'\"ada\"\\''}], 'missing_evidence': []}"
>>> check_constrained_decoding(trace, JSON_SCHEMA_VERSION,
...                            JSON_MAX_TOKENS,
...                            transitions=JSON_TRANSITIONS).summary()
'check_constrained_decoding: TESTED cases=6'
```

Every sampled token fits the grammar and the output is
valid JSON; the counterexample still names the step whose
mask was stale, because a mask reused from the previous
state forbids and allows the wrong tokens on the next
grammar change even when this trace got lucky.
`constrained_decoding_stats` gives the steps, states
visited and reachable, forced steps, smallest allowed
set, EOS step, and shortest EOS path without a verdict,
and `verify_constrained_decoding` returns pass, fail, or
unknown with every violation named.

The LoRA merge check, on an adapter merged into the base
weights and left active, so serving would apply the
update twice (real output):

```console
>>> check_lora_merge(broken, LORA_BASE_REVISION,
...                  LORA_TOKENIZER_REVISION, LORA_RANK,
...                  LORA_ALPHA, LORA_TARGET_MODULES,
...                  LORA_DTYPE, LORA_DEVICE).summary()
"check_lora_merge: FAILED cases=2 counterexample={'kind': 'adapter_still_active', 'reason': 'LoRA merge: adapter is still active after the merge, so serving applies the update twice, once folded in and once live', 'violation_count': 1, 'violations': [{'kind': 'adapter_still_active', 'reason': 'LoRA merge: adapter is still active after the merge, so serving applies the update twice, once folded in and once live'}], 'missing_evidence': []}"
>>> check_lora_merge(merged, LORA_BASE_REVISION,
...                  LORA_TOKENIZER_REVISION, LORA_RANK,
...                  LORA_ALPHA, LORA_TARGET_MODULES,
...                  LORA_DTYPE, LORA_DEVICE).summary()
'check_lora_merge: TESTED cases=2'
```

Every merged weight recomputes exactly and the model
loads fine; the counterexample still names the flag that
would double the update at serving time.
`lora_merge_stats` gives the module and parameter counts,
the scaling, and the largest merge and unmerge errors
without a verdict, and `verify_lora_merge` returns pass,
fail, or unknown with every violation named.

The speculative decoding check, on a trace that accepts a
draft token its uniform draw had rejected, so that
position follows the draft distribution instead of the
target (real output):

```console
>>> check_speculative_decoding(broken, SPEC_DRAFT_REVISION,
...                            SPEC_TARGET_REVISION,
...                            SPEC_TOKENIZER_REVISION,
...                            SPEC_GAMMA).summary()
"check_speculative_decoding: FAILED cases=2 counterexample={'kind': 'acceptance_mismatch', 'reason': 'speculative decoding: accepted flag does not match the uniform draw against min(1, p over q), so the output is not target distributed at this position', 'round': 0, 'step': 1, 'draft_token': '12', 'draft_probability': 0.8, 'target_probability': 0.2, 'threshold': 0.25, 'uniform': 0.5, 'accepted': True, 'expected_accepted': False, 'violation_count': 1, 'violations': [{'kind': 'acceptance_mismatch', 'reason': 'speculative decoding: accepted flag does not match the uniform draw against min(1, p over q), so the output is not target distributed at this position', 'round': 0, 'step': 1, 'draft_token': '12', 'draft_probability': 0.8, 'target_probability': 0.2, 'threshold': 0.25, 'uniform': 0.5, 'accepted': True, 'expected_accepted': False}], 'missing_evidence': ['round examines fewer draft tokens than it proposed with no rejection, so whether the rest were accepted is unstated (round=0)']}"
>>> check_speculative_decoding(trace, SPEC_DRAFT_REVISION,
...                            SPEC_TARGET_REVISION,
...                            SPEC_TOKENIZER_REVISION,
...                            SPEC_GAMMA).summary()
'check_speculative_decoding: TESTED cases=2'
```

The emitted text reads fine either way; the
counterexample still names the step whose acceptance
broke the rule that keeps speculative output target
distributed. `speculative_decoding_stats` gives the
round, examined, accepted, and emitted counts, the
acceptance rate, and tokens per round without a verdict,
and `verify_speculative_decoding` returns pass, fail, or
unknown with every violation named.

And the transformed-target check, on a feature that is the
target doubled under a new name (real output):

```console
>>> check_leakage(rows, ["minutes_x2"], "target",
...               check_transformed=True).summary()
"check_leakage: FAILED cases=30 counterexample={'reason': 'feature is an exact affine transform of the target (scaled or shifted copy)', 'column': 'minutes_x2', 'scale': '2.0', 'offset': '0.0'}"
```

## Task suite and counterexample leaderboard

`suite/` ships 20 exact data-code tasks, each with a contract, a
reference implementation, seeded generators, and two seeded faulty
implementations: money rounding, quantile repair, allocation,
basis point normalization, dedupe, cumsum, top-k, ranking,
groupby, join, histogram, date shift, imputation, percentage
change, latest-per-id, group and time splits, feature selection,
chunking, and CSV round trip.

`python3 suite/run_suite.py` scores candidates on the same seeds
and case counts and regenerates `suite/leaderboard.md`. Current
seeded run: reference implementations 20/20 tasks, a bundle built
from the first seeded fault of each task 0/20, and 40/40 seeded
faults caught with concrete counterexamples. Both candidates ship
with the suite to show it discriminates; there are no external
submissions yet. See `suite/README.md` to score your own
candidate mapping.

## Use as an eval harness

Any implementation can be scored against a contract it was not
written against:

```python
from holds import check, ints

report = check(candidate_fn, [ints(0, 100_000), ints(0, 10_000)],
               cases=2000, seed=7, contract=reference.__contract__)
```

That makes `holds` usable to evaluate generated code, vendor code,
or a refactor: pass means the contract held under stated evidence,
fail means here is the input that breaks it.

## Run the tests

```sh
PYTHONPATH=src:examples python3 -m unittest discover -s tests
PYTHONPATH=src:examples python3 benchmarks/seeded_bugs.py
python3 suite/run_suite.py
```

## SMT backend (optional)

With `z3-solver` installed (`pip install z3-solver`, or
`pip install 'holds[smt] @ git+https://github.com/prateekkumbar4546/holds.git'`),
`holds.smt.prove_smt` proves exact integer components for all
inputs, not a bounded domain: state the implementation, the
precondition, and the postcondition symbolically, and the solver
either proves it (`PROVED_SMT`), returns concrete model values
that break it (`FAILED`), or reports that the precondition can
never hold (`VACUOUS`) or that it could not decide (`UNKNOWN`).
The position-cap example in `holds/smt.py` is proved unbounded;
the same contract with rounding up fails with a model you can
paste into the Python function. Everything else in the library
stays standard library only.

## Roadmap

- More suite tasks, and external candidates on the leaderboard
  scored by the same runner.
- Leakage checks beyond exact affine copies (binned or rounded
  targets), with false-positive rates stated instead of hidden.

## Citation

If you use this software, please cite it:

```bibtex
@software{holds2026,
  author = {Kumbar, Prateek Kumar},
  title = {holds: contracts for Python data code},
  version = {0.30.0},
  year = {2026},
  url = {https://github.com/prateekkumbar4546/holds}
}
```

The design and evidence grading are described in a preprint,
"Prove the contract, not the code: evidence-graded verification for
Python data pipelines" (preprint, not peer reviewed):
[doi.org/10.5281/zenodo.25696001](https://doi.org/10.5281/zenodo.25696001),
the concept DOI, which always resolves to the latest
version. The latest version at the time of writing is
[doi.org/10.5281/zenodo.25696885](https://doi.org/10.5281/zenodo.25696885).

## License

MIT.
