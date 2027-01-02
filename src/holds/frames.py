"""Contracts for dataframe shaped data, without a dataframe library.

Rows are plain dicts, the shape data takes before it reaches pandas
or after it leaves it. Three invariants that quietly break models
when they slip:

- separation: train and test share no row id and no group, and when
  time matters every train row is strictly before every test row.
  A group that appears on both sides leaks, however random the
  split looked.
- schema: every row has exactly the stated columns, with values of
  the stated types. A bool is not an int here, because in data a
  stray True in a count column is a bug, not a 1.
- leakage: the target and named forbidden columns are not features,
  and no feature column is an exact copy of the target. With
  ``check_transformed=True`` a feature that is an exact affine
  transform of the target (scaled, shifted, or negated) fails too.
- aggregation: a groupby result carries exactly one row per input
  group, and every stated measure (sum, count, mean, min, max)
  recomputes exactly from the input rows. A dropped group, an
  invented group, or a total that does not conserve fails with
  the group named.
- distribution drift: a current batch stays within a stated
  distance of a reference batch, column by column, measured by
  population stability index over reference quantile bins and by
  quantile shifts. The threshold is part of the contract, stated
  by whoever writes it; the arithmetic over the two batches
  given is exact, and no significance claim is made.
- point in time: every feature was observed no later than the
  row's event time, less any stated lag, and no earlier than a
  stated maximum age. A feature built from tomorrow's data
  scores beautifully offline and cannot exist at serving time.
- join cardinality: a join stated as many-to-one really is, the
  output row count is predicted exactly before the join runs, and
  a joined result already produced has exactly the keys it should.
  A duplicated dimension key silently doubles every measure
  downstream; this is the check that names that key.
- referential integrity: every non-null child key names a parent
  key, the parent key is unique, and the orphan fraction stays
  within a stated bound. An orphan is the row an inner join
  drops without a word.
- reconciliation: two independently produced tables agree per
  key on summed measures, and on row counts when stated, within
  a stated tolerance that is zero by default. Grand totals can
  match while two keys have swapped amounts; the per-key
  comparison is the one that names the key where they part.
- freshness: the latest row, overall and per group, is no
  older than a stated maximum age as of a stated time, every
  expected group has reported, and no row is dated further
  into the future than a stated clock skew bound. A table can
  look fresh overall while one store stopped reporting hours
  ago; the per-group age is the check that names that store.
- value domains: every value in a stated column is one of the
  stated allowed values, inside the stated numeric range, or a
  string matching the stated pattern, with nulls only where the
  contract allows them and only up to a stated fraction. A
  column can carry the right type and still hold impossible
  values: a percentage of 140, a status nobody defined, a
  temperature in the wrong unit. The schema passes and every
  number after it is wrong.
- ordering: the columns of a stated chain come out in order
  on every row, created before paid before shipped before
  delivered, p10 before p50 before p90, start before end,
  with strictness, null policy, and a largest allowed gap
  stated per chain. Every column can sit inside its own
  domain while the row as a whole describes an impossible
  sequence, and that row is the one downstream durations and
  labels are computed from.
- cross-field implication: when stated columns look one
  way, stated other columns must look another, delivered
  implies a delivery time, a positive refund implies a
  refunded status and a refund no larger than the amount
  paid, a discount implies a coupon. Each column can pass
  its own domain while the combination is impossible, and
  downstream code trusting the status is wrong without a
  word. The converse is not implied, and a rule that never
  triggers on a batch is named as carrying no evidence.
- intervals: no two intervals in the same group overlap, and
  coverage never breaks by more than a stated largest gap, with
  half-open or closed ends and open-ended current rows stated.
  Every interval can end after it starts while two rows claim
  the same room or price period at the same time, and a join
  against that table fans out or picks one row arbitrarily.
- monotonic sequences: within each group, ordered by a stated
  column, every stated value column moves only in its stated
  direction, a cumulative counter never resets and a remaining
  quota never refills, with strictness, a largest allowed step,
  and order-tie policy stated. Every reading can sit inside its
  own domain while the sequence runs backwards, and every
  increment, rate, and label computed from it is wrong from
  that row on.
- cadence: successive events in each group sit within a
  stated largest gap, and above a stated smallest gap when
  bursts matter, with expected groups and a coverage window
  stated. A feed can stall for hours, recover, and pass
  freshness on its latest row while the middle of the batch
  is missing; cadence is the statement that names the hole,
  and the window edges name coverage that starts late or
  ends early however regular the events between are.
- schema evolution: a new schema version is checked against
  the old one for backward compatibility (a reader of the new
  schema can read data written under the old), forward
  compatibility (a reader of the old schema can read data
  written under the new), or both. An added optional field is
  compatible, an added required field without a default breaks
  backward, a removed required field breaks forward, a rename
  is a removal plus an addition and never a silent alias, type
  widening and narrowing break opposite directions, and
  nullable tightening and loosening do the same. Each breaking
  change is named with its field, because a schema that merely
  looks like the last one is how a deploy breaks every reader
  still running the previous version.
- as-of join: each left row is matched to the right row the
  stated direction picks for its key, the latest at or before
  it, the earliest at or after it, or the nearest with ties
  to the earlier row, inside a stated tolerance, with the
  left rows conserved in order and the matched value taken
  from the chosen row. Point in time checks the timestamp a
  joined row carries and join cardinality checks fanout;
  neither checks the picked row is the eligible row it
  should be, so a future row, a stale row picked while a
  newer eligible row exists, and a match past its tolerance
  pass both and fail here.
- rolling window: an output column is exactly the stated
  aggregate (sum, count, mean, min, max) over the previous
  stated number of rows of the same group in row order, the
  current row included only when stated, null through the
  warm-up until the stated minimum observations exist, with
  null inputs skipped or failed as stated. A centered or
  lookahead window trains on the outcome it predicts, an off
  by one window still looks plausible on every row, and
  history leaking across a group boundary gives a new group
  the last group's past; recomputing every window is the
  check that names the row where they part.
- categorical drift: a category column in a current batch
  stays within stated bounds of a reference batch, unseen
  categories as a share of the current batch, vanished
  categories as a share of the reference when stated, and
  total variation distance between the two mixes. A rename
  invents a label no encoder was fitted on, a filter retires
  a segment whose reports then read zero instead of missing,
  and a mix can walk with no label new or missing; domain
  contracts judge a stated allowed list and numeric drift
  judges numbers, so neither sees any of the three.
- nucleus truncation: the kept candidates of a sampling
  distribution are the smallest set of highest probability
  candidates reaching a stated top_p, renormalized to sum
  to 1. Dropping the crossing candidate, keeping one too
  many, keeping a low probability candidate over a higher
  one, and forgetting to renormalize each sample from a
  different distribution than the one stated, silently.
- constrained decoding: a grammar mask is applied before
  sampling (masked tokens at zero probability or -inf logit),
  temperature and top-p run after the mask, the mask version
  is pinned to the schema version, the mask is recomputed
  for each state instead of reused stale, no reachable state
  dead-ends or traps generation away from EOS inside the
  token budget, and forced tokens are counted at logprob
  zero or flagged. Thin evidence is unknown, not a pass.
- LoRA adapter merge: a merged weight equals base plus
  alpha over rank times B at A, recomputed cell by cell,
  pinned to the stated base model and tokenizer
  revisions, rank, alpha, scaling, target modules,
  dtype, and device, unmerging restores the base, and
  the adapter is not still active after the merge, so
  serving cannot apply the update twice. Thin evidence
  is unknown, not a pass.
- speculative decoding: a draft token is accepted
  exactly when its uniform draw sits below min(1, p
  over q), a rejection is resampled from the residual
  norm(max(0, p minus q)) with later draft tokens
  discarded, and an all accepted round adds a bonus
  token from the target, so emitted tokens are the
  accepted prefix plus one. Thin evidence is unknown,
  not a pass.
- prefix (KV) cache: block tokens equal the request
  tokens at that position, the same prefix lives in one
  physical block under a consistent hash chain,
  reference counts recompute from the live requests,
  hits form a leading prefix of full blocks with cached
  tokens recomputing from them, and only unreferenced
  blocks are evicted. Thin evidence is unknown, not a
  pass.
- mixture of experts routing: assignments are the top k
  experts by router probability, gate weights renormalize
  the selected mass to 1, capacity per expert recomputes
  from the capacity factor, admission runs in token order
  until each expert buffer fills, and expert loads and
  the auxiliary load balancing loss recompute from the
  assignments. Thin evidence is unknown, not a pass.
- pipeline parallel schedules: a GPipe or 1F1B trace
  follows the stated phase order on every stage, every
  event starts at the earliest time its stage and its
  activation or gradient dependencies allow, and the
  makespan, idle time, bubble fraction, peak in flight
  microbatches, and peak activation bytes recompute from
  the stated stage times, so a bubble or a memory peak
  stated below the schedule it names fails. Thin evidence
  is unknown, not a pass.
- deduplication and idempotency: a dedupe keeps exactly the
  stated occurrence of each key, in order, with its payload
  untouched, and no distinct row dropped or invented. A pipeline
  transform is idempotent when applying it twice gives the same
  rows as applying it once, so a retry or a rerun cannot
  double-count. Both are exact; no tolerance is involved.

Each invariant ships in two forms. A predicate (``is_separated``,
``schema_holds``, ``leakage_free``) returns ``(ok, counterexample)``
for direct use. A contract factory (``separation_contract`` and
friends) wraps the predicate so ``check()`` can hunt for a
counterexample over generated inputs. The ``check_*`` functions run
the predicate once over rows you already have and return a Report:
verdict TESTED with the row count, because an exact check over
these rows says nothing about rows that arrive tomorrow.
"""
from __future__ import annotations

import bisect
import copy
import math
import re
from datetime import date, datetime
from decimal import Decimal
from fractions import Fraction
from typing import Optional, Sequence

from .core import Contract, Report, Verdict


def _ids(rows, id_col):
    return [row.get(id_col) for row in rows]


def is_separated(rows, train, test, id_col="id", group_col=None,
                 time_col=None):
    """Check a split of ``rows`` into ``train`` and ``test``.

    Returns (True, None) or (False, counterexample dict). The split
    must conserve rows: every input id exactly once across the two
    sides, no id on both sides. With ``group_col`` no group value
    may appear on both sides. With ``time_col`` the latest train
    time must be strictly before the earliest test time.
    """
    if not isinstance(train, list) or not isinstance(test, list):
        return False, {"reason": "split must return (train, test) lists",
                       "result_type": type(train).__name__}
    train_ids, test_ids = _ids(train, id_col), _ids(test, id_col)
    if None in train_ids or None in test_ids:
        return False, {"reason": f"row missing {id_col!r} in split"}
    shared = sorted(set(train_ids) & set(test_ids), key=repr)
    if shared:
        return False, {"reason": "id on both sides", "id": repr(shared[0])}
    if sorted(train_ids + test_ids, key=repr) != sorted(
            _ids(rows, id_col), key=repr):
        return False, {"reason": "split does not conserve input ids",
                       "input_ids": len(rows),
                       "split_ids": len(train_ids) + len(test_ids)}
    if group_col is not None:
        train_groups = {row.get(group_col) for row in train}
        test_groups = {row.get(group_col) for row in test}
        shared_groups = sorted(train_groups & test_groups, key=repr)
        if shared_groups:
            return False, {"reason": "group on both sides (leakage)",
                           "group": repr(shared_groups[0])}
    if time_col is not None and train and test:
        latest_train = max(row.get(time_col) for row in train)
        earliest_test = min(row.get(time_col) for row in test)
        if not latest_train < earliest_test:
            return False, {"reason": "train time not strictly before "
                                     "test time",
                           "latest_train": repr(latest_train),
                           "earliest_test": repr(earliest_test)}
    return True, None


def _type_ok(value, spec) -> bool:
    types = spec if isinstance(spec, tuple) else (spec,)
    for t in types:
        if t is int and isinstance(value, bool):
            continue
        if isinstance(value, t):
            return True
    return False


def schema_holds(rows, spec, allow_extra=False):
    """Every row a dict with the columns in ``spec`` (name to type,
    or tuple of types; include type(None) to allow nulls) and values
    of those types. Extra columns fail unless ``allow_extra``."""
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return False, {"reason": "row is not a dict", "row": i}
        missing = [c for c in spec if c not in row]
        if missing:
            return False, {"reason": "missing column", "row": i,
                           "column": missing[0]}
        if not allow_extra:
            extra = [c for c in row if c not in spec]
            if extra:
                return False, {"reason": "unexpected column", "row": i,
                               "column": extra[0]}
        for col, types in spec.items():
            if not _type_ok(row[col], types):
                return False, {"reason": "wrong type", "row": i,
                               "column": col,
                               "value": repr(row[col])}
    return True, None


def _as_fraction(value):
    """Exact Fraction for a finite int, float, Decimal, or
    Fraction, else None. Bools are not numbers here, matching
    schema_holds: a stray True is a bug, not a 1."""
    if isinstance(value, bool):
        return None
    if isinstance(value, Fraction):
        return value
    if isinstance(value, int):
        return Fraction(value)
    if isinstance(value, Decimal):
        return Fraction(value) if value.is_finite() else None
    if isinstance(value, float):
        return Fraction(value) if math.isfinite(value) else None
    return None


def _affine_copy(target_values, feature_values):
    """(scale, offset) as Fractions when every feature value is
    exactly ``scale * target + offset`` with a nonzero scale and
    at least three distinct target values, else None. Three
    distinct values is the floor because any two points fit a
    line: with a binary target, a column that merely separates
    the classes would look affine and cry wolf. Arithmetic is
    exact (floats convert to their exact binary value), so a
    column that is only approximately affine is not flagged;
    that limit is stated in the check_leakage report note."""
    pairs = []
    for tv, fv in zip(target_values, feature_values):
        t, f = _as_fraction(tv), _as_fraction(fv)
        if t is None or f is None:
            return None
        pairs.append((t, f))
    distinct = {}
    for t, f in pairs:
        if t in distinct and distinct[t] != f:
            return None
        distinct[t] = f
    if len(distinct) < 3:
        return None
    points = sorted(distinct.items())
    (t0, f0), (t1, f1) = points[0], points[1]
    scale = (f1 - f0) / (t1 - t0)
    if scale == 0:
        return None
    offset = f0 - scale * t0
    if all(f == scale * t + offset for t, f in pairs):
        return scale, offset
    return None


def leakage_free(rows, features, target, forbidden=(),
                 check_copies=True, min_copy_rows=20,
                 check_transformed=False):
    """Feature list must exclude the target and forbidden columns,
    have no duplicates, name only columns that exist, and include
    no column that exactly copies the target on every row while the
    target varies. A copy under a new name is still the target.
    Copy detection needs at least ``min_copy_rows`` rows: on a
    handful of rows an innocent column can match the target by
    chance, and a checker that cries wolf gets switched off.

    With ``check_transformed=True`` a numeric feature that is an
    exact affine transform of the target on every row (scaled,
    shifted, or negated, with at least three distinct target
    values) also fails, with the scale and offset named. This is
    opt-in because it can flag a legitimate deterministic
    relation the other way round: if the target is defined as a
    tax-inclusive total and the feature is the pre-tax subtotal
    known before prediction, the relation is real but it is not
    leakage. Turn it on when no feature should determine the
    target exactly. A binned, rounded, or noisy transform of the
    target is not caught either way."""
    features = list(features)
    if target in features:
        return False, {"reason": "target is a feature",
                       "column": target}
    bad = [c for c in features if c in set(forbidden)]
    if bad:
        return False, {"reason": "forbidden column is a feature",
                       "column": bad[0]}
    if len(set(features)) != len(features):
        return False, {"reason": "duplicate feature"}
    if rows:
        columns = set(rows[0])
        unknown = [c for c in features if c not in columns]
        if unknown:
            return False, {"reason": "feature is not a column",
                           "column": unknown[0]}
        target_values = [row.get(target) for row in rows]
        if (check_copies and len(rows) >= min_copy_rows
                and len(set(map(repr, target_values))) > 1):
            for col in features:
                if all(row.get(col) == tv
                       for row, tv in zip(rows, target_values)):
                    return False, {"reason": "feature copies the target",
                                   "column": col}
                if check_transformed:
                    fit = _affine_copy(
                        target_values,
                        [row.get(col) for row in rows])
                    if fit is not None:
                        scale, offset = fit
                        return False, {
                            "reason": "feature is an exact affine "
                                      "transform of the target "
                                      "(scaled or shifted copy)",
                            "column": col,
                            "scale": repr(float(scale)),
                            "offset": repr(float(offset))}
    return True, None


def unique_keys(rows, key_cols):
    """Every row carries ``key_cols`` and no two rows share the same
    key values. A duplicated key silently doubles counts in every
    join and groupby downstream, so it is checked exactly, with
    the duplicated key in the counterexample. Key values are
    compared by repr, so unhashable values (lists, dicts) work and
    1 and True stay distinct."""
    key_cols = list(key_cols)
    if not key_cols:
        return False, {"reason": "no key columns stated"}
    seen = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return False, {"reason": "row is not a dict", "row": i}
        missing = [c for c in key_cols if c not in row]
        if missing:
            return False, {"reason": "missing key column", "row": i,
                           "column": missing[0]}
        key = tuple(repr(row[c]) for c in key_cols)
        if key in seen:
            return False, {"reason": "duplicate key",
                           "key": {c: repr(row[c]) for c in key_cols},
                           "rows": [seen[key], i]}
        seen[key] = i
    return True, None


def unique_contract(key_cols, name="unique"):
    """Contract for fn(...) -> rows with unique ``key_cols``."""
    def ensures(*args):
        rows = args[-1]
        if not isinstance(rows, list):
            return False
        ok, _ = unique_keys(rows, key_cols)
        return ok

    return Contract(ensures=ensures, name=name)


def separation_contract(id_col="id", group_col=None, time_col=None,
                        name="split"):
    """Contract for fn(rows, ...) -> (train, test). Extra arguments
    (a cutoff, a fraction) are allowed and ignored by the contract;
    pin them with a stronger ensures if they carry meaning."""
    def requires(rows, *rest):
        ids = _ids(rows, id_col)
        if None in ids or len(set(ids)) != len(ids):
            return False
        for col in (group_col, time_col):
            if col is not None and any(row.get(col) is None
                                       for row in rows):
                return False
        return True

    def ensures(*args):
        rows, result = args[0], args[-1]
        try:
            train, test = result
        except (TypeError, ValueError):
            return False
        ok, _ = is_separated(rows, train, test, id_col, group_col,
                             time_col)
        return ok

    return Contract(requires=requires, ensures=ensures, name=name)


def schema_contract(spec, allow_extra=False, name="schema"):
    """Contract for fn(...) -> rows."""
    def ensures(*args):
        rows = args[-1]
        if not isinstance(rows, list):
            return False
        ok, _ = schema_holds(rows, spec, allow_extra)
        return ok

    return Contract(ensures=ensures, name=name)


def leakage_contract(target, forbidden=(), name="features",
                     check_copies=True, min_copy_rows=20,
                     check_transformed=False):
    """Contract for fn(rows, ...) -> feature column names."""
    def ensures(*args):
        rows, features = args[0], args[-1]
        ok, _ = leakage_free(rows, features, target, forbidden,
                             check_copies, min_copy_rows,
                             check_transformed)
        return ok

    return Contract(ensures=ensures, name=name)


def _direct_report(name, ok, counterexample, cases, note):
    report = Report(function=name,
                    verdict=Verdict.TESTED if ok else Verdict.FAILED,
                    cases_run=cases)
    if not ok:
        report.counterexample = counterexample
    report.notes.append(note)
    return report


def check_separation(train, test, id_col="id", group_col=None,
                     time_col=None) -> Report:
    """Exact separation check over a split you already have."""
    rows = list(train) + list(test)
    ok, counterexample = is_separated(rows, list(train), list(test),
                                      id_col, group_col, time_col)
    return _direct_report(
        "check_separation", ok, counterexample, len(rows),
        "exact over the rows given; future rows are not covered")


def check_schema(rows, spec, allow_extra=False) -> Report:
    """Exact schema check over rows you already have."""
    rows = list(rows)
    ok, counterexample = schema_holds(rows, spec, allow_extra)
    return _direct_report(
        "check_schema", ok, counterexample, len(rows),
        "exact over the rows given; future rows are not covered")


def check_unique(rows, key_cols) -> Report:
    """Exact duplicate-key check over rows you already have."""
    rows = list(rows)
    ok, counterexample = unique_keys(rows, key_cols)
    return _direct_report(
        "check_unique", ok, counterexample, len(rows),
        "exact over the rows given; future rows are not covered")


def check_leakage(rows, features, target, forbidden=(),
                  check_transformed=False) -> Report:
    """Exact leakage check over rows and a feature list."""
    rows = list(rows)
    ok, counterexample = leakage_free(
        rows, features, target, forbidden,
        check_transformed=check_transformed)
    if check_transformed:
        note = ("exact copy and exact affine transform detection, "
                "and only with at least 20 rows and three distinct "
                "target values; a binned, rounded, or noisy "
                "transform of the target is not caught")
    else:
        note = ("exact copy detection only, and only with at "
                "least 20 rows; a transformed target (scaled, "
                "shifted, binned) is not caught unless "
                "check_transformed=True")
    return _direct_report(
        "check_leakage", ok, counterexample, len(rows), note)


# --- point in time ----------------------------------------------------
# The leak that survives a clean split: a feature whose value was
# only knowable after the moment being predicted. The split is
# honest, the schema is honest, and the model still trains on the
# future, because one joined column was observed too late. Each
# row states its event time and, per feature, the column holding
# when that feature value was observed. The check is exact over
# the stated times; whether those timestamps tell the truth about
# the source system is a claim no row check can settle, and the
# report note says so.


def _validate_point_in_time_args(event_time_col, feature_time_cols,
                                 lag, max_age):
    if not isinstance(event_time_col, str) or not event_time_col:
        raise ValueError("event_time_col must be a column name")
    if not isinstance(feature_time_cols, dict) \
            or not feature_time_cols:
        raise ValueError("feature_time_cols must be a non-empty "
                         "dict of feature name to observed-at "
                         "column name")
    for feature, col in feature_time_cols.items():
        if not isinstance(feature, str) or not feature \
                or not isinstance(col, str) or not col:
            raise ValueError("feature_time_cols keys and values "
                             "must be column names")
    for name, bound in (("lag", lag), ("max_age", max_age)):
        if isinstance(bound, bool):
            raise ValueError(f"{name} must be a duration, not a bool")
        if bound is not None:
            try:
                negative = bound < bound * 0
            except TypeError:
                negative = False
            if negative:
                raise ValueError(f"{name} must not be negative")


def _time_problem(value):
    if value is None:
        return "time is None"
    if isinstance(value, bool):
        return "time is a bool"
    if isinstance(value, float) and value != value:
        return "time is NaN"
    return None


def point_in_time_ok(rows, event_time_col, feature_time_cols,
                     lag=None, max_age=None):
    """Every feature observed in time for the row it describes.

    ``feature_time_cols`` maps each feature name to the column
    holding when that feature's value was observed. A row passes
    when, for every feature, the observed time is no later than
    the event time less ``lag`` (the delay before a value could
    actually be served) and, when ``max_age`` is stated, no
    earlier than ``max_age`` before the event time, so stale
    values fail instead of passing silently. Boundary values
    pass: observed exactly at the deadline, or exactly
    ``max_age`` old, is in time.

    Times may be numbers or datetimes; ``lag`` and ``max_age``
    must be durations of the matching kind (numbers for numeric
    times, timedeltas for datetimes). A missing feature, a
    missing or None time, a NaN, or times that cannot be
    compared all fail with the row and feature named: unknown
    timing is not evidence of correctness. Bad arguments (an
    empty mapping, a negative bound) raise ValueError instead.
    """
    _validate_point_in_time_args(event_time_col, feature_time_cols,
                                 lag, max_age)
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return False, {"reason": "row is not a dict", "row": i}
        if event_time_col not in row:
            return False, {"reason": "missing event time column",
                           "row": i, "column": event_time_col}
        event = row[event_time_col]
        problem = _time_problem(event)
        if problem:
            return False, {"reason": problem, "row": i,
                           "column": event_time_col,
                           "value": repr(event)}
        for feature, col in feature_time_cols.items():
            if feature not in row:
                return False, {"reason": "missing feature column",
                               "row": i, "column": feature}
            if col not in row:
                return False, {"reason": "missing observed-at "
                                         "column",
                               "row": i, "column": col,
                               "feature": feature}
            observed = row[col]
            problem = _time_problem(observed)
            if problem:
                return False, {"reason": problem, "row": i,
                               "column": col, "feature": feature,
                               "value": repr(observed)}
            try:
                deadline = event if not lag else event - lag
                age = event - observed
                too_late = observed > deadline
                too_old = max_age is not None and age > max_age
            except TypeError:
                return False, {"reason": "times are not comparable",
                               "row": i, "feature": feature,
                               "event_time": repr(event),
                               "observed_at": repr(observed)}
            if too_late:
                return False, {
                    "reason": "feature observed after the event "
                              "time (future leakage)",
                    "row": i, "feature": feature,
                    "event_time": repr(event),
                    "observed_at": repr(observed),
                    "lag": repr(lag)}
            if too_old:
                return False, {
                    "reason": "feature older than max_age (stale)",
                    "row": i, "feature": feature,
                    "event_time": repr(event),
                    "observed_at": repr(observed),
                    "age": repr(age),
                    "max_age": repr(max_age)}
    return True, None


def point_in_time_contract(event_time_col, feature_time_cols,
                           lag=None, max_age=None,
                           name="point_in_time"):
    """Contract for fn(...) -> rows whose features were all
    observed in time for each row's event."""
    _validate_point_in_time_args(event_time_col, feature_time_cols,
                                 lag, max_age)

    def ensures(*args):
        rows = args[-1]
        if not isinstance(rows, list):
            return False
        ok, _ = point_in_time_ok(rows, event_time_col,
                                 feature_time_cols, lag, max_age)
        return ok

    return Contract(ensures=ensures, name=name)


def check_point_in_time(rows, event_time_col, feature_time_cols,
                        lag=None, max_age=None) -> Report:
    """Exact point-in-time check over rows you already have."""
    rows = list(rows)
    ok, counterexample = point_in_time_ok(
        rows, event_time_col, feature_time_cols, lag, max_age)
    return _direct_report(
        "check_point_in_time", ok, counterexample, len(rows),
        "exact over the stated timestamps; whether the source "
        "system recorded those times truthfully is not checked")


# --- join cardinality -------------------------------------------------
# The most expensive silent bug in data code is a join that fans
# out: a dimension table that was supposed to have one row per key
# grows a duplicate, and every sum after the join doubles for that
# key. Nothing crashes. The numbers are just wrong.
#
# join_stats predicts the exact output row count of a join before
# it runs. join_cardinality checks a stated relationship
# (one_to_one, one_to_many, many_to_one, many_to_many) and names
# the duplicated key when the statement is false. check_join runs
# both over rows you already have, and when handed the joined
# result too, verifies its row count and its exact key multiset.
# join_contract wraps the same check for fn(left, right) -> joined
# so check() can hunt for a faulty join implementation.
#
# Key semantics, stated plainly: a key containing None never
# matches anything, including another None (SQL semantics, not
# pandas NaN matching). Key values compare by repr, so unhashable
# values work and 1, True, and 1.0 are three different keys, the
# same rule unique_keys uses.

_JOIN_HOW = ("inner", "left", "right", "full")
_JOIN_EXPECT = ("one_to_one", "one_to_many", "many_to_one",
                "many_to_many")


def _key_cols(on):
    if isinstance(on, str):
        cols = [on]
    else:
        cols = list(on)
    if not cols or not all(isinstance(c, str) for c in cols):
        raise ValueError("on must be a column name or a non-empty "
                         "sequence of column names")
    return cols


def _validate_join_args(how, expect):
    if how not in _JOIN_HOW:
        raise ValueError(f"how must be one of {_JOIN_HOW}, "
                         f"got {how!r}")
    if expect is not None and expect not in _JOIN_EXPECT:
        raise ValueError(f"expect must be one of {_JOIN_EXPECT} "
                         f"or None, got {expect!r}")


def _raw_key(row, cols):
    """Key as a tuple of reprs, None components kept. This is the
    identity of a key in an output row, matched or not."""
    return tuple(repr(row[c]) for c in cols)


def _match_key(row, cols):
    """Key for matching, or None when any component is None: a
    null key matches nothing."""
    if any(row[c] is None for c in cols):
        return None
    return _raw_key(row, cols)


def _index_keys(rows, cols, side):
    """Map match key to row positions. Returns (index, null_rows,
    counterexample)."""
    index = {}
    null_rows = 0
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return None, 0, {"reason": f"{side} row is not a dict",
                             "row": i}
        missing = [c for c in cols if c not in row]
        if missing:
            return None, 0, {"reason": f"{side} row missing key "
                                       f"column",
                             "row": i, "column": missing[0]}
        key = _match_key(row, cols)
        if key is None:
            null_rows += 1
        else:
            index.setdefault(key, []).append(i)
    return index, null_rows, None


def _first_duplicate(rows, index, cols):
    """(key dict, [first row, second row]) for the earliest
    duplicated key, or None."""
    best = None
    for positions in index.values():
        if len(positions) > 1 and (best is None
                                   or positions[1] < best[1][1]):
            row = rows[positions[0]]
            best = ({c: repr(row[c]) for c in cols},
                    [positions[0], positions[1]])
    return best


def join_stats(left, right, on, how="inner"):
    """Exact join arithmetic over dict rows, computed without
    running the join.

    Returns a dict with the predicted output row count for
    ``how`` in inner/left/right/full, matched and unmatched row
    counts per side (null keys count as unmatched), the observed
    relationship (one_to_one, one_to_many, many_to_one, or
    many_to_many, from key duplication on each side), duplicate
    key counts, and the worst fanout: the most output rows any
    single left or right row produces, counting the one output
    row an unmatched row preserved by an outer join produces.

    Raises ValueError for a bad ``how`` or ``on``, and for rows
    that are not dicts or lack a key column. Use
    ``join_cardinality`` or ``check_join`` when malformed rows
    should be a FAILED verdict instead of an exception.
    """
    _validate_join_args(how, None)
    cols = _key_cols(on)
    left, right = list(left), list(right)
    left_index, left_nulls, bad = _index_keys(left, cols, "left")
    if bad:
        raise ValueError(f"{bad['reason']} at row {bad['row']}")
    right_index, right_nulls, bad = _index_keys(right, cols, "right")
    if bad:
        raise ValueError(f"{bad['reason']} at row {bad['row']}")

    matched_pairs = 0
    matched_left = matched_right = 0
    max_fanout_left = max_fanout_right = 0
    for key, positions in left_index.items():
        partners = len(right_index.get(key, ()))
        matched_pairs += len(positions) * partners
        if partners:
            matched_left += len(positions)
            max_fanout_left = max(max_fanout_left, partners)
    for key, positions in right_index.items():
        partners = len(left_index.get(key, ()))
        if partners:
            matched_right += len(positions)
            max_fanout_right = max(max_fanout_right, partners)
    unmatched_left = len(left) - matched_left
    unmatched_right = len(right) - matched_right
    predicted = matched_pairs
    if how in ("left", "full"):
        predicted += unmatched_left
        # A preserved unmatched row still produces one output
        # row, so worst fanout on that side is at least 1.
        if unmatched_left:
            max_fanout_left = max(max_fanout_left, 1)
    if how in ("right", "full"):
        predicted += unmatched_right
        if unmatched_right:
            max_fanout_right = max(max_fanout_right, 1)

    left_unique = all(len(p) == 1 for p in left_index.values())
    right_unique = all(len(p) == 1 for p in right_index.values())
    relationship = (
        f"{'one' if left_unique else 'many'}"
        f"_to_{'one' if right_unique else 'many'}")
    return {
        "how": how,
        "on": cols,
        "left_rows": len(left),
        "right_rows": len(right),
        "predicted_output_rows": predicted,
        "matched_pairs": matched_pairs,
        "matched_left_rows": matched_left,
        "unmatched_left_rows": unmatched_left,
        "matched_right_rows": matched_right,
        "unmatched_right_rows": unmatched_right,
        "null_key_left_rows": left_nulls,
        "null_key_right_rows": right_nulls,
        "duplicate_left_keys": sum(
            1 for p in left_index.values() if len(p) > 1),
        "duplicate_right_keys": sum(
            1 for p in right_index.values() if len(p) > 1),
        "max_fanout_left": max_fanout_left,
        "max_fanout_right": max_fanout_right,
        "relationship": relationship,
    }


def _expected_key_counts(left, right, cols, how):
    """Multiset of output keys a correct join must produce, as a
    dict from raw key to count."""
    left_index, _, _ = _index_keys(left, cols, "left")
    right_index, _, _ = _index_keys(right, cols, "right")
    counts = {}
    for key, positions in left_index.items():
        partners = len(right_index.get(key, ()))
        if partners:
            counts[key] = counts.get(key, 0) + len(positions) * partners
    if how in ("left", "full"):
        for row in left:
            if _match_key(row, cols) is None or \
                    _match_key(row, cols) not in right_index:
                key = _raw_key(row, cols)
                counts[key] = counts.get(key, 0) + 1
    if how in ("right", "full"):
        for row in right:
            if _match_key(row, cols) is None or \
                    _match_key(row, cols) not in left_index:
                key = _raw_key(row, cols)
                counts[key] = counts.get(key, 0) + 1
    return counts


def _join_verdict(left, right, on, how, expect, joined=None):
    """(ok, counterexample, stats). Shared by the predicate, the
    direct checker, and the contract factory so all three mean
    exactly the same thing by a correct join."""
    _validate_join_args(how, expect)
    cols = _key_cols(on)
    left, right = list(left), list(right)
    for rows, side in ((left, "left"), (right, "right")):
        _, _, bad = _index_keys(rows, cols, side)
        if bad:
            return False, bad, None
    stats = join_stats(left, right, cols, how)

    if expect is not None:
        left_must_be_unique = expect in ("one_to_one", "one_to_many")
        right_must_be_unique = expect in ("one_to_one", "many_to_one")
        for rows, side, must in (
                (left, "left", left_must_be_unique),
                (right, "right", right_must_be_unique)):
            if not must:
                continue
            index, _, _ = _index_keys(rows, cols, side)
            duplicate = _first_duplicate(rows, index, cols)
            if duplicate:
                key, positions = duplicate
                return False, {
                    "reason": f"join is not {expect}: {side} key "
                              f"is duplicated",
                    "side": side,
                    "key": key,
                    "rows": positions,
                    "relationship": stats["relationship"],
                    "predicted_output_rows":
                        stats["predicted_output_rows"],
                    "left_rows": stats["left_rows"],
                    "right_rows": stats["right_rows"],
                }, stats

    if joined is not None:
        joined = list(joined)
        expected = _expected_key_counts(left, right, cols, how)
        actual = {}
        for i, row in enumerate(joined):
            if not isinstance(row, dict):
                return False, {"reason": "joined row is not a dict",
                               "row": i}, stats
            missing = [c for c in cols if c not in row]
            if missing:
                return False, {"reason": "joined row missing key "
                                         "column",
                               "row": i, "column": missing[0]}, stats
            key = _raw_key(row, cols)
            actual[key] = actual.get(key, 0) + 1
        if actual != expected:
            differing = sorted(
                (k for k in set(expected) | set(actual)
                 if expected.get(k, 0) != actual.get(k, 0)),
                key=repr)
            key = differing[0]
            return False, {
                "reason": "joined keys do not match the join "
                          "inputs (rows dropped, duplicated, or "
                          "invented)",
                "key": {c: v for c, v in zip(cols, key)},
                "expected_rows_for_key": expected.get(key, 0),
                "actual_rows_for_key": actual.get(key, 0),
                "expected_output_rows":
                    stats["predicted_output_rows"],
                "actual_output_rows": len(joined),
            }, stats
    return True, None, stats


def join_cardinality(left, right, on, how="inner", expect=None):
    """Predicate form: (True, None) when the join of ``left`` and
    ``right`` on ``on`` (a column name or sequence of names) has
    the stated relationship, else (False, counterexample) naming
    the duplicated key, its side, and both row positions. With
    ``expect=None`` any relationship passes and only malformed
    rows fail; use ``join_stats`` for the numbers either way."""
    ok, counterexample, _ = _join_verdict(left, right, on, how,
                                          expect)
    return ok, counterexample


def join_contract(on, how="inner", expect=None, name="join"):
    """Contract for fn(left, right, ...) -> joined rows.

    Ensures the stated relationship holds for the inputs and the
    joined result carries exactly the key multiset a correct
    ``how`` join produces: no dropped rows, no fanout beyond what
    the inputs imply, no invented keys. Joined rows must carry
    the key columns under their original names.
    """
    _validate_join_args(how, expect)
    cols = _key_cols(on)

    def requires(left, right, *rest):
        for rows in (left, right):
            if not isinstance(rows, list):
                return False
            _, _, bad = _index_keys(rows, cols, "input")
            if bad:
                return False
        return True

    def ensures(*args):
        left, right, joined = args[0], args[1], args[-1]
        if not isinstance(joined, list):
            return False
        ok, _, _ = _join_verdict(left, right, cols, how, expect,
                                 joined=joined)
        return ok

    return Contract(requires=requires, ensures=ensures, name=name)


def check_join(left, right, on, how="inner", expect=None,
               joined=None) -> Report:
    """Exact join check over rows you already have.

    Without ``joined``: verifies the stated relationship and
    reports the predicted output row count in the notes, so the
    fanout is known before the join runs. With ``joined``: also
    verifies the result has exactly the predicted keys, catching
    rows a pipeline dropped, duplicated, or invented. Verdict
    TESTED is exact over these rows and silent about tomorrow's,
    same as the other direct checkers.
    """
    left, right = list(left), list(right)
    ok, counterexample, stats = _join_verdict(
        left, right, on, how, expect, joined=joined)
    report = _direct_report(
        "check_join", ok, counterexample, len(left) + len(right),
        "exact over the rows given; future rows are not covered")
    if stats is not None:
        report.notes.append(
            f"{how} join on {stats['on']}: relationship="
            f"{stats['relationship']} predicted_output_rows="
            f"{stats['predicted_output_rows']} "
            f"unmatched_left={stats['unmatched_left_rows']} "
            f"unmatched_right={stats['unmatched_right_rows']} "
            f"max_fanout_left={stats['max_fanout_left']}")
    return report


# --- deduplication and idempotency -----------------------------------
# Pipelines get retried. A job that appends instead of replacing,
# or a dedupe that quietly keeps the last copy instead of the
# first, passes every row-count sanity check and still corrupts
# totals. These checks state the exact relation between input and
# output rows: one output row per distinct key, the stated
# occurrence kept with its payload untouched, order preserved,
# nothing distinct dropped and nothing invented. Idempotency is
# the same idea for a whole transform: twice must equal once.
#
# Key semantics, stated plainly: unlike a join, rows whose key
# contains None dedupe together, and so do NaN keys, because the
# question here is "have I seen this key", not "does this key
# match that one". Key values compare by repr, so unhashable
# values work and 1, True, and 1.0 are three different keys, the
# same rule unique_keys and join cardinality use. Payloads also
# compare by repr per column, so a kept row whose 1 became True
# fails instead of passing as equal.


def _dedupe_cols(key_cols):
    if isinstance(key_cols, str):
        cols = [key_cols]
    else:
        cols = list(key_cols)
    if not cols or not all(isinstance(c, str) for c in cols):
        raise ValueError("key_cols must be a column name or a "
                         "non-empty sequence of column names")
    return cols


def _validate_keep(keep):
    if keep not in ("first", "last"):
        raise ValueError(f"keep must be 'first' or 'last', "
                         f"got {keep!r}")


def _fingerprint(row):
    """Row identity for exact comparison: column names and repr
    of values, independent of dict insertion order."""
    return tuple(sorted((repr(col), repr(value))
                        for col, value in row.items()))


def _kept_rows(rows, cols, keep):
    """(kept, counterexample): kept is a list of (input index,
    row) holding the stated occurrence of each distinct key, in
    the order those occurrences appear."""
    kept = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return None, {"reason": "row is not a dict", "row": i}
        missing = [c for c in cols if c not in row]
        if missing:
            return None, {"reason": "missing key column",
                          "row": i, "column": missing[0]}
        key = _raw_key(row, cols)
        if keep == "first":
            kept.setdefault(key, (i, row))
        else:
            kept[key] = (i, row)
    return sorted(kept.values(), key=lambda pair: pair[0]), None


def dedupe_stats(rows, key_cols):
    """Exact dedupe arithmetic over dict rows, computed without
    running a dedupe: input rows, distinct keys, duplicate rows,
    and the predicted output row count, which is the same for
    keep='first' and keep='last'.

    Raises ValueError for a bad ``key_cols`` and for rows that
    are not dicts or lack a key column. Use ``dedupe_ok`` or
    ``check_dedupe`` when malformed rows should be a FAILED
    verdict instead of an exception.
    """
    cols = _dedupe_cols(key_cols)
    rows = list(rows)
    kept, bad = _kept_rows(rows, cols, "first")
    if bad:
        raise ValueError(f"{bad['reason']} at row {bad['row']}")
    return {
        "key_cols": cols,
        "input_rows": len(rows),
        "distinct_keys": len(kept),
        "duplicate_rows": len(rows) - len(kept),
        "predicted_output_rows": len(kept),
    }


def dedupe_ok(input_rows, output_rows, key_cols, keep="first"):
    """Predicate form: (True, None) when ``output_rows`` is
    exactly the dedupe of ``input_rows`` on ``key_cols`` keeping
    the ``keep`` occurrence of each key. Else (False,
    counterexample) naming the key that was duplicated, dropped,
    invented, kept from the wrong occurrence, or moved out of
    order. The kept row must match the input row column for
    column; a dedupe that edits payloads is a transform, and it
    should say so in its own contract."""
    _validate_keep(keep)
    cols = _dedupe_cols(key_cols)
    input_rows = list(input_rows)
    if not isinstance(output_rows, list):
        return False, {"reason": "dedupe must return a list of "
                                 "rows",
                       "result_type": type(output_rows).__name__}
    kept, bad = _kept_rows(input_rows, cols, keep)
    if bad:
        return False, bad
    expected_keys = [_raw_key(row, cols) for _, row in kept]
    seen = {}
    for i, row in enumerate(output_rows):
        if not isinstance(row, dict):
            return False, {"reason": "output row is not a dict",
                           "row": i}
        missing = [c for c in cols if c not in row]
        if missing:
            return False, {"reason": "output row missing key "
                                     "column",
                           "row": i, "column": missing[0]}
        key = _raw_key(row, cols)
        if key in seen:
            return False, {"reason": "duplicate key left in "
                                     "dedupe output",
                           "key": {c: v for c, v in zip(cols, key)},
                           "rows": [seen[key], i]}
        seen[key] = i
    for key in seen:
        if key not in expected_keys:
            return False, {"reason": "invented key in dedupe "
                                     "output (not in input)",
                           "key": {c: v for c, v in zip(cols, key)},
                           "row": seen[key]}
    for key in expected_keys:
        if key not in seen:
            return False, {"reason": "distinct key dropped by "
                                     "dedupe",
                           "key": {c: v for c, v in zip(cols, key)}}
    for i, ((input_index, expected), actual) in enumerate(
            zip(kept, output_rows)):
        if _raw_key(actual, cols) != _raw_key(expected, cols):
            return False, {"reason": "dedupe output out of order",
                           "row": i,
                           "expected_key": {
                               c: repr(expected[c]) for c in cols},
                           "actual_key": {
                               c: repr(actual[c]) for c in cols}}
        if _fingerprint(actual) != _fingerprint(expected):
            return False, {
                "reason": f"kept row is not the {keep} occurrence "
                          f"(payload differs)",
                "key": {c: repr(expected[c]) for c in cols},
                "input_row": input_index,
                "output_row": i,
                "expected": repr(expected),
                "actual": repr(actual)}
    return True, None


def dedupe_contract(key_cols, keep="first", name="dedupe"):
    """Contract for fn(rows, ...) -> deduped rows keeping the
    stated occurrence of each ``key_cols`` key."""
    _validate_keep(keep)
    cols = _dedupe_cols(key_cols)

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        _, bad = _kept_rows(rows, cols, keep)
        return bad is None

    def ensures(*args):
        rows, result = args[0], args[-1]
        ok, _ = dedupe_ok(rows, result, cols, keep)
        return ok

    return Contract(requires=requires, ensures=ensures, name=name)


def check_dedupe(input_rows, output_rows, key_cols,
                 keep="first") -> Report:
    """Exact dedupe check over rows you already have. The notes
    carry the duplicate count, so a dedupe that removed nothing
    from data known to contain retries is visible at a glance."""
    input_rows = list(input_rows)
    ok, counterexample = dedupe_ok(input_rows, output_rows,
                                   key_cols, keep)
    report = _direct_report(
        "check_dedupe", ok, counterexample, len(input_rows),
        "exact over the rows given; future rows are not covered")
    _, bad = _kept_rows(input_rows, _dedupe_cols(key_cols), keep)
    if bad is None:
        stats = dedupe_stats(input_rows, key_cols)
        report.notes.append(
            f"dedupe on {stats['key_cols']} keep={keep}: "
            f"input_rows={stats['input_rows']} "
            f"distinct_keys={stats['distinct_keys']} "
            f"duplicate_rows={stats['duplicate_rows']} "
            f"predicted_output_rows="
            f"{stats['predicted_output_rows']}")
    return report


def _apply_transform(transform, rows, which):
    """(output, counterexample). The transform gets a deep copy,
    so a transform that mutates its input cannot rewrite the
    rows being checked."""
    try:
        output = transform(copy.deepcopy(rows))
    except Exception as error:
        return None, {"reason": f"transform raised on the "
                                f"{which} application: "
                                f"{type(error).__name__}: {error}"}
    if not isinstance(output, list) or not all(
            isinstance(row, dict) for row in output):
        return None, {"reason": f"transform must return a list "
                                f"of dict rows ({which} "
                                f"application)",
                      "result_type": type(output).__name__}
    return output, None


def idempotent_ok(transform, rows):
    """Predicate form: (True, None) when applying ``transform``
    twice to ``rows`` gives exactly the rows one application
    gives, row for row and column for column. Else (False,
    counterexample) naming the first row that changes on the
    second application, or the row counts when a retry appends
    or drops rows. This is the property that makes a pipeline
    safe to rerun; a transform that stamps a run id, increments
    a version, or appends a marker row does not have it."""
    rows = list(rows)
    first, bad = _apply_transform(transform, rows, "first")
    if bad:
        return False, bad
    second, bad = _apply_transform(transform, first, "second")
    if bad:
        return False, bad
    if len(first) != len(second):
        return False, {"reason": "applying the transform twice "
                                 "changes the row count (not "
                                 "idempotent)",
                       "first_output_rows": len(first),
                       "second_output_rows": len(second)}
    for i, (once, twice) in enumerate(zip(first, second)):
        if _fingerprint(once) != _fingerprint(twice):
            return False, {"reason": "applying the transform "
                                     "twice changes this row "
                                     "(not idempotent)",
                           "row": i,
                           "after_once": repr(once),
                           "after_twice": repr(twice)}
    return True, None


def idempotency_contract(transform, name="idempotent"):
    """Contract for fn(rows, ...) -> rows, where ``transform``
    is the same function: ensures the result is a fixed point,
    so check() can hunt inputs whose second application drifts.
    The transform is applied to a deep copy of the result."""
    def requires(rows, *rest):
        return isinstance(rows, list)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list) or not all(
                isinstance(row, dict) for row in result):
            return False
        again, bad = _apply_transform(transform, result, "second")
        if bad:
            return False
        return len(again) == len(result) and all(
            _fingerprint(a) == _fingerprint(b)
            for a, b in zip(result, again))

    return Contract(requires=requires, ensures=ensures, name=name)


def check_idempotent(transform, rows) -> Report:
    """Exact idempotency check: run the transform twice over
    copies of ``rows`` and compare. Side effects outside the
    returned rows (writes, counters elsewhere) are not visible
    to this check, and the report note says so."""
    rows = list(rows)
    ok, counterexample = idempotent_ok(transform, rows)
    return _direct_report(
        "check_idempotent", ok, counterexample, len(rows),
        "exact over the rows given, comparing returned rows "
        "only; side effects outside the return value and "
        "future rows are not covered")


# --- aggregation conservation ----------------------------------------
# A groupby is where totals quietly stop adding up: a filter
# applied before grouping drops a group, a join before grouping
# doubles one, and the dashboard still renders. These checks
# recompute the aggregation from the input rows and compare
# exactly, group by group, so the failure names the group whose
# total does not conserve instead of surfacing as a wrong number
# in a report. Arithmetic is exact rational arithmetic; the only
# tolerance is for float outputs, where a mean like 5/3 has no
# exact float form, and that tolerance is a stated parameter.
#
# Group semantics, stated plainly: a group key containing None is
# a group like any other (unlike a join key, where None matches
# nothing), because rows with a missing store or city still carry
# money that must land somewhere. Key values compare by repr, so
# 1, True, and 1.0 are three different groups, matching
# unique_keys. Measure values must be finite numbers: a None, NaN,
# bool, or string in a summed column fails with the row named
# rather than being skipped the way some groupby tools skip it,
# because a silently skipped value is exactly how a total stops
# conserving. Clean or impute first, then state the contract.


_AGGREGATE_OPS = ("sum", "count", "mean", "min", "max")


def _validate_aggregation_args(group_cols, measures, rel_tol):
    if isinstance(group_cols, str):
        cols = [group_cols]
    else:
        cols = list(group_cols)
    if not cols or not all(isinstance(c, str) and c for c in cols):
        raise ValueError("group_cols must be a column name or a "
                         "non-empty sequence of column names")
    if len(set(cols)) != len(cols):
        raise ValueError("group_cols must not repeat a column")
    if not isinstance(measures, dict) or not measures:
        raise ValueError("measures must be a non-empty dict of "
                         "output column to (input column, op)")
    for out_col, spec in measures.items():
        if not isinstance(out_col, str) or not out_col:
            raise ValueError("measure output columns must be "
                             "column names")
        if out_col in cols:
            raise ValueError(f"measure output column {out_col!r} "
                             "is also a group column")
        if not isinstance(spec, (tuple, list)) or len(spec) != 2:
            raise ValueError(f"measure {out_col!r} must be "
                             "(input column, op)")
        in_col, op = spec
        if op not in _AGGREGATE_OPS:
            raise ValueError(f"measure {out_col!r} op must be one "
                             f"of {_AGGREGATE_OPS}, got {op!r}")
        if in_col is None:
            if op != "count":
                raise ValueError(f"measure {out_col!r}: a None "
                                 "input column only makes sense "
                                 "for count (row count)")
        elif not isinstance(in_col, str) or not in_col:
            raise ValueError(f"measure {out_col!r} input column "
                             "must be a column name or None")
    if isinstance(rel_tol, bool) \
            or _as_fraction(rel_tol) is None or rel_tol < 0:
        raise ValueError("rel_tol must be a finite number >= 0")
    return cols


def _expected_groups(rows, cols, measures):
    """(groups, counterexample): groups maps a repr key tuple to
    {"group": {col: repr}, "values": {out_col: Fraction or int},
    "rows": n}, recomputed exactly from the input rows."""
    groups = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return None, {"reason": "row is not a dict", "row": i}
        missing = [c for c in cols if c not in row]
        if missing:
            return None, {"reason": "missing group column",
                          "row": i, "column": missing[0]}
        key = tuple(repr(row[c]) for c in cols)
        entry = groups.setdefault(key, {
            "group": {c: repr(row[c]) for c in cols},
            "values": {}, "rows": 0, "_sums": {}, "_counts": {}})
        entry["rows"] += 1
        for out_col, (in_col, op) in measures.items():
            if op == "count":
                if in_col is None:
                    entry["values"][out_col] = entry["rows"]
                else:
                    if in_col not in row:
                        return None, {
                            "reason": "missing measure column",
                            "row": i, "column": in_col}
                    counted = entry["_counts"].get(out_col, 0)
                    if row[in_col] is not None:
                        counted += 1
                    entry["_counts"][out_col] = counted
                    entry["values"][out_col] = counted
                continue
            if in_col not in row:
                return None, {"reason": "missing measure column",
                              "row": i, "column": in_col}
            value = _as_fraction(row[in_col])
            if value is None:
                return None, {
                    "reason": "measure value is not a finite "
                              "number (None, NaN, bool, and "
                              "strings are not skipped)",
                    "row": i, "column": in_col,
                    "value": repr(row[in_col])}
            if op in ("sum", "mean"):
                total = entry["_sums"].get(out_col, Fraction(0))
                entry["_sums"][out_col] = total + value
                entry["values"][out_col] = (
                    entry["_sums"][out_col] if op == "sum"
                    else entry["_sums"][out_col] / entry["rows"])
            elif op == "min":
                current = entry["values"].get(out_col)
                entry["values"][out_col] = (
                    value if current is None
                    else min(current, value))
            else:  # max
                current = entry["values"].get(out_col)
                entry["values"][out_col] = (
                    value if current is None
                    else max(current, value))
    for entry in groups.values():
        del entry["_sums"], entry["_counts"]
    return groups, None


def _measure_matches(expected, actual_raw, rel_tol):
    actual = _as_fraction(actual_raw)
    if actual is None:
        return False
    expected = Fraction(expected)
    if actual == expected:
        return True
    # Tolerance is only for float outputs, where the exact value
    # may have no float form. An int, Decimal, or Fraction output
    # that is not exact is simply wrong.
    if not isinstance(actual_raw, float):
        return False
    tolerance = Fraction(rel_tol) * max(Fraction(1), abs(expected))
    return abs(actual - expected) <= tolerance


def _expected_repr(expected):
    expected = Fraction(expected)
    if expected.denominator == 1:
        return str(expected.numerator)
    return f"{expected.numerator}/{expected.denominator}"


def aggregation_stats(rows, group_cols, measures):
    """Exact aggregation arithmetic over dict rows, computed
    without running a groupby: input rows, group count, the
    predicted output row count (one row per group), and grand
    totals for sum and count measures, which a correct grouped
    result must conserve. Raises ValueError for bad arguments or
    malformed rows; use ``aggregation_ok`` when malformed rows
    should be a FAILED verdict instead of an exception."""
    cols = _validate_aggregation_args(group_cols, measures, 0.0)
    rows = list(rows)
    groups, bad = _expected_groups(rows, cols, measures)
    if bad:
        raise ValueError(f"{bad['reason']} at row {bad['row']}")
    totals = {}
    for out_col, (_, op) in measures.items():
        if op in ("sum", "count"):
            total = sum((Fraction(entry["values"][out_col])
                         for entry in groups.values()),
                        Fraction(0))
            totals[out_col] = (total.numerator
                               if total.denominator == 1
                               else float(total))
    return {
        "group_cols": cols,
        "input_rows": len(rows),
        "groups": len(groups),
        "predicted_output_rows": len(groups),
        "totals": totals,
    }


def aggregation_ok(rows, grouped, group_cols, measures,
                   rel_tol=1e-9):
    """Predicate form: (True, None) when ``grouped`` is exactly
    the aggregation of ``rows`` by ``group_cols`` with the stated
    ``measures`` (output column to (input column, op), op one of
    sum, count, mean, min, max; count with a None input column
    counts rows, count with a column counts non-None values).
    One output row per input group, no group dropped or
    invented, and every measure recomputed exactly. Float
    outputs may differ by ``rel_tol`` relative, because a mean
    like 5/3 has no exact float form; int outputs must be exact.
    Extra columns in ``grouped`` are allowed; state a schema
    contract as well if they should not be there. Else (False,
    counterexample) naming the group and column that break."""
    cols = _validate_aggregation_args(group_cols, measures, rel_tol)
    rows = list(rows)
    if not isinstance(grouped, list):
        return False, {"reason": "aggregation must return a list "
                                 "of rows",
                       "result_type": type(grouped).__name__}
    groups, bad = _expected_groups(rows, cols, measures)
    if bad:
        return False, bad
    seen = {}
    for i, row in enumerate(grouped):
        if not isinstance(row, dict):
            return False, {"reason": "output row is not a dict",
                           "row": i}
        missing = [c for c in cols if c not in row]
        if missing:
            return False, {"reason": "output row missing group "
                                     "column",
                           "row": i, "column": missing[0]}
        missing = [c for c in measures if c not in row]
        if missing:
            return False, {"reason": "output row missing measure "
                                     "column",
                           "row": i, "column": missing[0]}
        key = tuple(repr(row[c]) for c in cols)
        if key in seen:
            return False, {"reason": "duplicate group row in "
                                     "aggregation output",
                           "group": {c: repr(row[c]) for c in cols},
                           "rows": [seen[key], i]}
        seen[key] = i
    for key, i in seen.items():
        if key not in groups:
            return False, {"reason": "invented group in "
                                     "aggregation output (not in "
                                     "input)",
                           "group": {c: repr(grouped[i][c])
                                     for c in cols},
                           "row": i}
    for key, entry in groups.items():
        if key not in seen:
            return False, {"reason": "group dropped by "
                                     "aggregation",
                           "group": entry["group"],
                           "input_rows_in_group": entry["rows"]}
    for key, i in seen.items():
        entry = groups[key]
        for out_col in measures:
            expected = entry["values"][out_col]
            actual = grouped[i][out_col]
            if not _measure_matches(expected, actual, rel_tol):
                return False, {
                    "reason": "measure does not recompute from "
                              "the input rows (total does not "
                              "conserve)",
                    "group": entry["group"],
                    "column": out_col,
                    "expected": _expected_repr(expected),
                    "actual": repr(actual),
                    "input_rows_in_group": entry["rows"]}
    return True, None


def aggregation_contract(group_cols, measures, name="aggregate",
                         rel_tol=1e-9):
    """Contract for fn(rows, ...) -> grouped rows aggregating by
    ``group_cols`` with the stated ``measures``."""
    cols = _validate_aggregation_args(group_cols, measures, rel_tol)

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        _, bad = _expected_groups(rows, cols, measures)
        return bad is None

    def ensures(*args):
        rows, result = args[0], args[-1]
        ok, _ = aggregation_ok(rows, result, cols, measures,
                               rel_tol)
        return ok

    return Contract(requires=requires, ensures=ensures, name=name)


def check_aggregation(rows, grouped, group_cols, measures,
                      rel_tol=1e-9) -> Report:
    """Exact aggregation check over input and grouped rows you
    already have. The notes carry the group count and the grand
    totals a correct result conserves."""
    rows = list(rows)
    ok, counterexample = aggregation_ok(rows, grouped, group_cols,
                                        measures, rel_tol)
    report = _direct_report(
        "check_aggregation", ok, counterexample, len(rows),
        "exact over the rows given, with float outputs allowed "
        f"rel_tol={rel_tol:g} relative; future rows are not "
        "covered")
    try:
        stats = aggregation_stats(rows, group_cols, measures)
    except ValueError:
        return report
    report.notes.append(
        f"aggregation on {stats['group_cols']}: "
        f"input_rows={stats['input_rows']} "
        f"groups={stats['groups']} "
        f"predicted_output_rows="
        f"{stats['predicted_output_rows']} "
        f"totals={stats['totals']}")
    return report


# --- distribution drift ----------------------------------------------
# A model does not break only when code changes. The batch it
# scores drifts: a unit changes upstream, a filter starts dropping
# the slow tail, a new store mix shifts every feature, and the
# schema still passes because the columns and types are fine.
# These checks compare a current batch against a reference batch,
# column by column, with two stated measures. Population stability
# index (PSI) over bins cut at the reference quantiles catches
# mass moving between bins. Quantile shifts (p10 to p90) catch
# movement inside a bin that PSI cannot see, such as the top
# decile moving far away while its bin share stays put.
#
# Honesty rules, stated plainly: the threshold is part of the
# contract and belongs to whoever writes it. PSI above a stated
# maximum is a failed contract, not a significance test, and no
# p-value is computed or implied. The check is univariate: two
# columns can keep their own distributions while their joint
# distribution changes, and this check will not see it. Batches
# below min_rows fail as insufficient evidence instead of passing
# quietly, because PSI over a handful of rows is noise wearing a
# number. A constant reference column has no bins and no PSI; if
# the current batch moves off that constant, the failure names
# the constant and the fraction of rows that moved.
#
# Values must be finite numbers, as in aggregation: a None, NaN,
# bool, or string fails with the side, row, and column named
# rather than being skipped, because a silently skipped value
# changes the distribution being measured. Quantiles and bin
# shares are exact rational arithmetic; only the logarithm in
# PSI is floating point. An empty bin share is replaced by
# 0.0001 in the PSI sum so the logarithm is defined; the shares
# reported in drift_stats are the true shares, unsmoothed.

_PSI_EPSILON = 0.0001
_DRIFT_QUANTILES = (("p10", Fraction(1, 10)),
                    ("p25", Fraction(1, 4)),
                    ("p50", Fraction(1, 2)),
                    ("p75", Fraction(3, 4)),
                    ("p90", Fraction(9, 10)))


def _validate_drift_args(columns, max_psi,
                         max_normalized_quantile_shift, bins,
                         min_rows):
    if isinstance(columns, str):
        cols = [columns]
    else:
        cols = list(columns)
    if not cols or not all(isinstance(c, str) and c for c in cols):
        raise ValueError("columns must be a column name or a "
                         "non-empty sequence of column names")
    if len(set(cols)) != len(cols):
        raise ValueError("columns must not repeat a column")
    for name, bound in (("max_psi", max_psi),
                        ("max_normalized_quantile_shift",
                         max_normalized_quantile_shift)):
        if bound is None and name != "max_psi":
            continue
        if isinstance(bound, bool) \
                or _as_fraction(bound) is None or bound < 0:
            raise ValueError(f"{name} must be a finite number "
                             ">= 0")
    if isinstance(bins, bool) or not isinstance(bins, int) \
            or not 2 <= bins <= 100:
        raise ValueError("bins must be an int between 2 and 100")
    if isinstance(min_rows, bool) or not isinstance(min_rows, int) \
            or min_rows < 1:
        raise ValueError("min_rows must be an int >= 1")
    return cols


def _drift_values(rows, cols, side):
    """(values, counterexample): values maps each column to its
    list of exact Fractions, in row order."""
    values = {col: [] for col in cols}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return None, {"reason": f"{side} row is not a dict",
                          "row": i}
        for col in cols:
            if col not in row:
                return None, {"reason": f"{side} row missing "
                                        "column",
                              "row": i, "column": col}
            value = _as_fraction(row[col])
            if value is None:
                return None, {
                    "reason": f"{side} value is not a finite "
                              "number (None, NaN, bool, and "
                              "strings are not skipped)",
                    "row": i, "column": col,
                    "value": repr(row[col])}
            values[col].append(value)
    return values, None


def _quantile(sorted_values, q):
    """Exact linear-interpolation quantile of sorted Fractions."""
    if len(sorted_values) == 1:
        return sorted_values[0]
    position = q * (len(sorted_values) - 1)
    lower = position.numerator // position.denominator
    fraction = position - lower
    if fraction == 0:
        return sorted_values[lower]
    return (sorted_values[lower]
            + fraction * (sorted_values[lower + 1]
                          - sorted_values[lower]))


def _column_drift(reference_values, current_values, bins):
    reference = sorted(reference_values)
    current = sorted(current_values)
    reference_quantiles = {
        name: _quantile(reference, q)
        for name, q in _DRIFT_QUANTILES}
    current_quantiles = {
        name: _quantile(current, q) for name, q in _DRIFT_QUANTILES}
    shifts = {name: current_quantiles[name]
              - reference_quantiles[name]
              for name, _ in _DRIFT_QUANTILES}
    worst = max(shifts, key=lambda name: abs(shifts[name]))
    scale = (reference_quantiles["p75"]
             - reference_quantiles["p25"])
    if scale == 0:
        scale = (reference_quantiles["p90"]
                 - reference_quantiles["p10"])
    if scale == 0:
        scale = reference[-1] - reference[0]
    normalized = (None if scale == 0
                  else abs(shifts[worst]) / scale)

    constant = reference[0] == reference[-1]
    different = sum(1 for value in current
                    if value != reference[0])
    edges = []
    for i in range(1, bins):
        edge = _quantile(reference, Fraction(i, bins))
        if not edges or edge > edges[-1]:
            edges.append(edge)
    if constant:
        edges = []

    def shares(values):
        counts = [0] * (len(edges) + 1)
        for value in values:
            counts[bisect.bisect_right(edges, value)] += 1
        return [Fraction(count, len(values)) for count in counts]

    reference_shares = shares(reference)
    current_shares = shares(current)
    if constant and different:
        psi = None
    else:
        psi = 0.0
        for reference_share, current_share in zip(
                reference_shares, current_shares):
            expected = max(float(reference_share), _PSI_EPSILON)
            actual = max(float(current_share), _PSI_EPSILON)
            psi += (actual - expected) * math.log(actual / expected)
    return {
        "reference_rows": len(reference),
        "current_rows": len(current),
        "psi": psi,
        "effective_bins": len(edges) + 1,
        "bin_edges": [float(edge) for edge in edges],
        "reference_bin_shares": [float(share)
                                 for share in reference_shares],
        "current_bin_shares": [float(share)
                               for share in current_shares],
        "reference_quantiles": {
            name: float(value)
            for name, value in reference_quantiles.items()},
        "current_quantiles": {
            name: float(value)
            for name, value in current_quantiles.items()},
        "quantile_shifts": {name: float(value)
                            for name, value in shifts.items()},
        "max_abs_quantile_shift": float(abs(shifts[worst])),
        "max_quantile_shift_at": worst,
        "max_normalized_quantile_shift": (
            None if normalized is None else float(normalized)),
        "constant_reference": constant,
        "reference_constant": (
            float(reference[0]) if constant else None),
        "current_different_fraction": (
            float(Fraction(different, len(current)))
            if constant else None),
        "_normalized_exact": normalized,
    }


def drift_stats(reference, current, columns, bins=10):
    """Exact drift arithmetic over two batches of dict rows,
    computed without a verdict: per stated column, the population
    stability index over ``bins`` reference-quantile bins (fewer
    effective bins when reference values repeat), the bin edges
    and true bin shares on both sides, p10 to p90 quantiles and
    their shifts, and the largest quantile shift normalized by
    the reference interquartile range (falling back to the p90
    to p10 range, then the full range, when the interquartile
    range is zero). PSI is None for a constant reference column
    that the current batch moved off, because a single value has
    no bins; the constant and the fraction of current rows that
    differ are reported instead. Raises ValueError for bad
    arguments or malformed rows; use ``drift_ok`` when malformed
    rows should be a FAILED verdict instead of an exception."""
    cols = _validate_drift_args(columns, 0.0, None, bins, 1)
    reference, current = list(reference), list(current)
    if not reference or not current:
        raise ValueError("reference and current must both be "
                         "non-empty")
    stats = {}
    extracted = {}
    for rows, side in ((reference, "reference"),
                       (current, "current")):
        values, bad = _drift_values(rows, cols, side)
        if bad:
            raise ValueError(f"{bad['reason']} at row {bad['row']}")
        extracted[side] = values
    for col in cols:
        column = _column_drift(extracted["reference"][col],
                               extracted["current"][col], bins)
        del column["_normalized_exact"]
        stats[col] = column
    return {
        "columns": cols,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "bins": bins,
        "per_column": stats,
    }


def _drift_verdict(reference, current, columns, max_psi,
                   max_normalized_quantile_shift, bins, min_rows):
    """(ok, counterexample, stats). Shared by the predicate, the
    direct checker, and the contract factory so all three mean
    exactly the same thing by drift within bounds."""
    cols = _validate_drift_args(columns, max_psi,
                                max_normalized_quantile_shift,
                                bins, min_rows)
    reference, current = list(reference), list(current)
    extracted = {}
    for rows, side in ((reference, "reference"),
                       (current, "current")):
        values, bad = _drift_values(rows, cols, side)
        if bad:
            return False, bad, None
        extracted[side] = values
    if len(reference) < min_rows or len(current) < min_rows:
        return False, {
            "reason": "insufficient rows to measure drift "
                      "(below min_rows); a small batch passing "
                      "would be noise, not evidence",
            "reference_rows": len(reference),
            "current_rows": len(current),
            "min_rows": min_rows}, None
    stats = drift_stats(reference, current, cols, bins)
    for col in cols:
        column = _column_drift(extracted["reference"][col],
                               extracted["current"][col], bins)
        evidence = {
            "column": col,
            "reference_rows": len(reference),
            "current_rows": len(current),
            "reference_median":
                repr(column["reference_quantiles"]["p50"]),
            "current_median":
                repr(column["current_quantiles"]["p50"]),
            "quantile_shifts": {
                name: repr(value)
                for name, value in column["quantile_shifts"].items()},
        }
        if column["constant_reference"] \
                and column["current_different_fraction"]:
            return False, {
                "reason": "constant reference column shifted in "
                          "the current batch (PSI is undefined "
                          "for a single reference value)",
                **evidence,
                "reference_constant":
                    repr(column["reference_constant"]),
                "current_different_fraction":
                    repr(column["current_different_fraction"]),
            }, stats
        if column["psi"] > max_psi:
            return False, {
                "reason": "distribution drift: population "
                          "stability index above the stated "
                          "maximum",
                **evidence,
                "psi": repr(column["psi"]),
                "max_psi": repr(max_psi),
                "bin_edges": [repr(edge)
                              for edge in column["bin_edges"]],
                "reference_bin_shares": [
                    repr(share) for share
                    in column["reference_bin_shares"]],
                "current_bin_shares": [
                    repr(share) for share
                    in column["current_bin_shares"]],
            }, stats
        if max_normalized_quantile_shift is not None:
            normalized = column["_normalized_exact"]
            if normalized is None:
                over = column["max_abs_quantile_shift"] > 0
            else:
                over = normalized > _as_fraction(
                    max_normalized_quantile_shift)
            if over:
                return False, {
                    "reason": "distribution drift: quantile "
                              "shift above the stated maximum "
                              "(normalized by the reference "
                              "spread)",
                    **evidence,
                    "psi": repr(column["psi"]),
                    "max_quantile_shift_at":
                        column["max_quantile_shift_at"],
                    "max_abs_quantile_shift":
                        repr(column["max_abs_quantile_shift"]),
                    "max_normalized_quantile_shift": repr(
                        column["max_normalized_quantile_shift"]),
                    "stated_max_normalized_quantile_shift":
                        repr(max_normalized_quantile_shift),
                }, stats
    return True, None, stats


def drift_ok(reference, current, columns, max_psi=0.25,
             max_normalized_quantile_shift=None, bins=10,
             min_rows=20):
    """Predicate form: (True, None) when every stated column of
    ``current`` stays within the stated distance of ``reference``,
    else (False, counterexample) naming the first column that
    moved and the evidence. Distance is population stability
    index over ``bins`` reference-quantile bins, at most
    ``max_psi``; a value exactly at the maximum passes. With
    ``max_normalized_quantile_shift`` stated, the largest p10 to
    p90 quantile shift, divided by the reference interquartile
    range, must also stay within it, which catches movement
    inside a bin that PSI cannot see. Both batches need at least
    ``min_rows`` rows or the verdict is insufficient evidence,
    never a quiet pass. The thresholds are the contract: whoever
    writes them owns what counts as too much drift for their
    data, and no significance claim is made either way."""
    ok, counterexample, _ = _drift_verdict(
        reference, current, columns, max_psi,
        max_normalized_quantile_shift, bins, min_rows)
    return ok, counterexample


def drift_contract(reference, columns, max_psi=0.25,
                   max_normalized_quantile_shift=None, bins=10,
                   min_rows=20, name="drift"):
    """Contract for fn(rows, ...) -> current rows, where the
    output batch must stay within the stated drift bounds of the
    captured ``reference`` batch. The reference is snapshotted
    when the contract is built, so later mutation of the
    caller's rows cannot rewrite the contract, and a malformed
    or too-small reference raises ValueError here instead of
    failing every check later. The input batch must carry the
    stated columns with finite numeric values and at least
    ``min_rows`` rows; that precondition is what lets check()
    shrink a counterexample without shrinking it into an empty
    batch that fails for the wrong reason."""
    cols = _validate_drift_args(columns, max_psi,
                                max_normalized_quantile_shift,
                                bins, min_rows)
    snapshot = copy.deepcopy(list(reference))
    _, bad = _drift_values(snapshot, cols, "reference")
    if bad:
        raise ValueError(f"reference: {bad['reason']} at row "
                         f"{bad['row']}")
    if len(snapshot) < min_rows:
        raise ValueError(f"reference has {len(snapshot)} rows, "
                         f"below min_rows={min_rows}")

    def requires(rows, *rest):
        if not isinstance(rows, list) or len(rows) < min_rows:
            return False
        _, bad = _drift_values(rows, cols, "current")
        return bad is None

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        ok, _, _ = _drift_verdict(
            snapshot, result, cols, max_psi,
            max_normalized_quantile_shift, bins, min_rows)
        return ok

    return Contract(requires=requires, ensures=ensures, name=name)


def check_drift(reference, current, columns, max_psi=0.25,
                max_normalized_quantile_shift=None, bins=10,
                min_rows=20) -> Report:
    """Exact drift check over two batches you already have. The
    notes carry the PSI of every stated column, so a column
    approaching its bound is visible before it crosses. Verdict
    TESTED is exact over these two batches and silent about the
    next one, same as the other direct checkers."""
    reference, current = list(reference), list(current)
    ok, counterexample, stats = _drift_verdict(
        reference, current, columns, max_psi,
        max_normalized_quantile_shift, bins, min_rows)
    report = _direct_report(
        "check_drift", ok, counterexample,
        len(reference) + len(current),
        "exact over the two batches given, univariate per stated "
        "column; the threshold is the stated contract bound, "
        "not a significance test, joint drift across columns "
        "and future batches are not covered")
    if stats is not None:
        summary = ", ".join(
            f"{col} psi={column['psi']}"
            if column["psi"] is not None
            else f"{col} psi=undefined (constant reference)"
            for col, column in stats["per_column"].items())
        report.notes.append(
            f"drift on {stats['columns']}: "
            f"reference_rows={stats['reference_rows']} "
            f"current_rows={stats['current_rows']} {summary}")
    return report


# --- referential integrity --------------------------------------------
# The orphan that vanishes in an inner join. Orders point at a
# customer id that no customer row carries, because the customer
# was deleted, the id was cast to a string upstream, or the load
# order flipped. An inner join drops those orders without a word,
# a left join keeps them with null attributes, and either way the
# totals after the join are quietly wrong. The check is exact
# over the two tables given: every non-null child key must name a
# parent key, the parent key must be unique unless stated
# otherwise, and the orphan fraction must stay within a stated
# bound (zero by default). Whether the parent table itself is
# complete is a claim no row check can settle, and the report
# note says so.

def _validate_foreign_key_args(child_key, parent_key, allow_null,
                               require_parent_unique,
                               max_orphan_fraction):
    child_cols = _key_cols(child_key)
    parent_cols = (list(child_cols) if parent_key is None
                   else _key_cols(parent_key))
    if len(child_cols) != len(parent_cols):
        raise ValueError(
            "child_key and parent_key must name the same number "
            f"of columns, got {child_cols} and {parent_cols}")
    if len(set(child_cols)) != len(child_cols):
        raise ValueError("child_key columns must not repeat")
    if len(set(parent_cols)) != len(parent_cols):
        raise ValueError("parent_key columns must not repeat")
    for flag, value in (("allow_null", allow_null),
                        ("require_parent_unique",
                         require_parent_unique)):
        if not isinstance(value, bool):
            raise ValueError(f"{flag} must be True or False, "
                             f"got {value!r}")
    bound = _as_fraction(max_orphan_fraction)
    if bound is None or bound < 0 or bound > 1:
        raise ValueError(
            "max_orphan_fraction must be a finite number "
            f"between 0 and 1, got {max_orphan_fraction!r}")
    return child_cols, parent_cols, bound


def _foreign_key_scan(rows, cols, side):
    """(entries, counterexample): entries is a list of
    (row index, match key or None for a null key, key dict of
    reprs) in row order. A missing column, a non-dict row, or a
    NaN key component is malformed: NaN is not an identity a
    child can reference or a parent can carry, so it fails
    instead of matching another NaN by repr."""
    entries = []
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return None, {"reason": f"{side} row is not a dict",
                          "row": i}
        missing = [c for c in cols if c not in row]
        if missing:
            return None, {"reason": f"{side} row missing key "
                                    "column",
                          "row": i, "column": missing[0]}
        for col in cols:
            value = row[col]
            if isinstance(value, float) and math.isnan(value):
                return None, {
                    "reason": f"NaN in {side} key column (NaN "
                              "is not a key identity)",
                    "row": i, "column": col}
        key_dict = {c: repr(row[c]) for c in cols}
        match = _match_key(row, cols)
        entries.append((i, match, key_dict))
    return entries, None


def _foreign_key_arithmetic(child_entries, parent_entries):
    """Exact counts over scanned entries, no verdict."""
    parent_positions = {}
    parent_null_rows = []
    for i, match, _ in parent_entries:
        if match is None:
            parent_null_rows.append(i)
        else:
            parent_positions.setdefault(match, []).append(i)
    duplicate_parent_keys = sum(
        1 for positions in parent_positions.values()
        if len(positions) > 1)
    child_null_rows = []
    matched_rows = 0
    orphan_rows = []
    orphan_keys = []
    seen_orphan = set()
    children_per_parent = {}
    for i, match, key_dict in child_entries:
        if match is None:
            child_null_rows.append(i)
        elif match in parent_positions:
            matched_rows += 1
            children_per_parent[match] = (
                children_per_parent.get(match, 0) + 1)
        else:
            orphan_rows.append(i)
            if match not in seen_orphan:
                seen_orphan.add(match)
                orphan_keys.append(key_dict)
    referencing = matched_rows + len(orphan_rows)
    return {
        "parent_positions": parent_positions,
        "parent_null_rows": parent_null_rows,
        "duplicate_parent_keys": duplicate_parent_keys,
        "child_null_rows": child_null_rows,
        "matched_rows": matched_rows,
        "orphan_row_indexes": orphan_rows,
        "orphan_keys": orphan_keys,
        "referencing_rows": referencing,
        "orphan_fraction": (Fraction(len(orphan_rows),
                                     referencing)
                            if referencing else Fraction(0)),
        "unreferenced_parent_keys": sum(
            1 for match in parent_positions
            if match not in children_per_parent),
        "max_children_per_parent": max(
            children_per_parent.values(), default=0),
    }


def foreign_key_stats(child, parent, child_key, parent_key=None):
    """Exact referential arithmetic over two tables of dict rows,
    computed without a verdict: how many child rows reference a
    parent, how many are orphans (non-null key naming no parent
    row) and the distinct orphan keys in first-seen order, the
    orphan fraction over referencing (non-null) child rows, null
    key rows on both sides, distinct and duplicated parent keys,
    parent keys no child references, and the most child rows
    pointing at one parent. ``parent_key`` defaults to the
    ``child_key`` column names; state it when the names differ,
    as in orders.customer_id referencing customers.id. Key
    values compare by repr, so 1, True, 1.0, and "1" are four
    different keys and an id cast to a string upstream shows up
    as orphans, not as a silent match. Raises ValueError for bad
    arguments or malformed rows; use ``foreign_key_ok`` when
    malformed rows should be a FAILED verdict instead."""
    child_cols, parent_cols, _ = _validate_foreign_key_args(
        child_key, parent_key, True, True, 0)
    child, parent = list(child), list(parent)
    scanned = {}
    for rows, cols, side in ((parent, parent_cols, "parent"),
                             (child, child_cols, "child")):
        entries, bad = _foreign_key_scan(rows, cols, side)
        if bad:
            raise ValueError(f"{bad['reason']} at row "
                             f"{bad['row']}")
        scanned[side] = entries
    counts = _foreign_key_arithmetic(scanned["child"],
                                     scanned["parent"])
    return {
        "child_key": child_cols,
        "parent_key": parent_cols,
        "child_rows": len(child),
        "parent_rows": len(parent),
        "distinct_parent_keys": len(counts["parent_positions"]),
        "duplicate_parent_keys":
            counts["duplicate_parent_keys"],
        "parent_null_key_rows": len(counts["parent_null_rows"]),
        "child_null_key_rows": len(counts["child_null_rows"]),
        "referencing_rows": counts["referencing_rows"],
        "matched_rows": counts["matched_rows"],
        "orphan_rows": len(counts["orphan_row_indexes"]),
        "distinct_orphan_keys": len(counts["orphan_keys"]),
        "orphan_keys": counts["orphan_keys"],
        "orphan_fraction": float(counts["orphan_fraction"]),
        "unreferenced_parent_keys":
            counts["unreferenced_parent_keys"],
        "max_children_per_parent":
            counts["max_children_per_parent"],
    }


def _foreign_key_verdict(child, parent, child_key, parent_key,
                         allow_null, require_parent_unique,
                         max_orphan_fraction):
    """(ok, counterexample, stats). Shared by the predicate, the
    direct checker, and the contract factory so all three mean
    exactly the same thing by referential integrity."""
    child_cols, parent_cols, bound = _validate_foreign_key_args(
        child_key, parent_key, allow_null,
        require_parent_unique, max_orphan_fraction)
    child, parent = list(child), list(parent)
    scanned = {}
    for rows, cols, side in ((parent, parent_cols, "parent"),
                             (child, child_cols, "child")):
        entries, bad = _foreign_key_scan(rows, cols, side)
        if bad:
            return False, bad, None
        scanned[side] = entries
    counts = _foreign_key_arithmetic(scanned["child"],
                                     scanned["parent"])
    stats = foreign_key_stats(child, parent, child_cols,
                              parent_cols)
    evidence = {
        "child_rows": len(child),
        "parent_rows": len(parent),
        "matched_rows": counts["matched_rows"],
        "orphan_rows": len(counts["orphan_row_indexes"]),
        "orphan_fraction": repr(float(
            counts["orphan_fraction"])),
    }
    if counts["parent_null_rows"]:
        i = counts["parent_null_rows"][0]
        return False, {
            "reason": "parent key is null (a null key can "
                      "never be referenced, so the parent row "
                      "is unreachable)",
            "side": "parent",
            "row": i,
            "key": scanned["parent"][i][2],
            "parent_null_key_rows":
                len(counts["parent_null_rows"]),
            **evidence}, stats
    if require_parent_unique and counts["duplicate_parent_keys"]:
        duplicate = _first_duplicate(
            parent, counts["parent_positions"], parent_cols)
        key_dict, rows = duplicate
        return False, {
            "reason": "parent key is duplicated (a reference "
                      "to it is ambiguous, and a join against "
                      "it doubles the child rows)",
            "side": "parent",
            "key": key_dict,
            "rows": rows,
            "duplicate_parent_keys":
                counts["duplicate_parent_keys"],
            **evidence}, stats
    if not allow_null and counts["child_null_rows"]:
        i = counts["child_null_rows"][0]
        return False, {
            "reason": "child key is null and allow_null is "
                      "False (the row references nothing)",
            "side": "child",
            "row": i,
            "key": scanned["child"][i][2],
            "child_null_key_rows":
                len(counts["child_null_rows"]),
            **evidence}, stats
    if counts["orphan_fraction"] > bound:
        i = counts["orphan_row_indexes"][0]
        return False, {
            "reason": "orphan child key references no parent "
                      "row (an inner join would drop the row "
                      "silently)",
            "side": "child",
            "row": i,
            "key": scanned["child"][i][2],
            "distinct_orphan_keys": len(counts["orphan_keys"]),
            "max_orphan_fraction": repr(max_orphan_fraction),
            **evidence}, stats
    return True, None, stats


def foreign_key_ok(child, parent, child_key, parent_key=None,
                   allow_null=True, require_parent_unique=True,
                   max_orphan_fraction=0.0):
    """Predicate form: (True, None) when every child row
    references a parent row, else (False, counterexample)
    naming the first problem and the counts around it.

    A child key with any None component references nothing, SQL
    style: it passes when ``allow_null`` is True (the default,
    matching a nullable foreign key) and fails when False,
    matching a NOT NULL foreign key. A parent key containing
    None always fails, because no child can reference it. The
    parent key must be unique unless ``require_parent_unique``
    is False, in which case existence is all that is checked
    and a join against the parent can still fan out; that
    trade-off is stated, not hidden. Orphans fail when their
    fraction of referencing (non-null) child rows exceeds
    ``max_orphan_fraction``; exactly at the bound passes, and
    the bound is part of the contract, stated by whoever writes
    it. Composite keys are supported on both sides, and
    ``parent_key`` names the parent columns when they differ
    from the child columns."""
    ok, counterexample, _ = _foreign_key_verdict(
        child, parent, child_key, parent_key, allow_null,
        require_parent_unique, max_orphan_fraction)
    return ok, counterexample


def foreign_key_contract(parent, child_key, parent_key=None,
                         allow_null=True,
                         require_parent_unique=True,
                         max_orphan_fraction=0.0,
                         name="foreign_key"):
    """Contract for fn(rows, ...) -> child rows, where every
    output row must reference the captured ``parent`` table.
    The parent is snapshotted when the contract is built, so
    later mutation of the caller's rows cannot rewrite the
    contract, and a malformed, null-keyed, or (when uniqueness
    is required) duplicated parent raises ValueError here
    instead of failing every check later. The input batch must
    be dict rows carrying the child key columns; that
    precondition is what lets check() shrink a counterexample
    without shrinking it into a malformed batch that fails for
    the wrong reason."""
    child_cols, parent_cols, _ = _validate_foreign_key_args(
        child_key, parent_key, allow_null,
        require_parent_unique, max_orphan_fraction)
    snapshot = copy.deepcopy(list(parent))
    entries, bad = _foreign_key_scan(snapshot, parent_cols,
                                     "parent")
    if bad:
        raise ValueError(f"parent: {bad['reason']} at row "
                         f"{bad['row']}")
    counts = _foreign_key_arithmetic([], entries)
    if counts["parent_null_rows"]:
        raise ValueError(
            "parent key is null at row "
            f"{counts['parent_null_rows'][0]}")
    if require_parent_unique and counts["duplicate_parent_keys"]:
        duplicate = _first_duplicate(
            snapshot, counts["parent_positions"], parent_cols)
        raise ValueError(
            f"parent key {duplicate[0]} is duplicated at rows "
            f"{duplicate[1]}")

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        _, bad = _foreign_key_scan(rows, child_cols, "child")
        return bad is None

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        ok, _, _ = _foreign_key_verdict(
            result, snapshot, child_cols, parent_cols,
            allow_null, require_parent_unique,
            max_orphan_fraction)
        return ok

    return Contract(requires=requires, ensures=ensures, name=name)


def check_foreign_key(child, parent, child_key, parent_key=None,
                      allow_null=True,
                      require_parent_unique=True,
                      max_orphan_fraction=0.0) -> Report:
    """Exact referential integrity check over two tables you
    already have. The notes carry the matched, orphan, and null
    counts, so a table approaching a stated orphan bound is
    visible before it crosses. Verdict TESTED is exact over
    these rows and silent about the next load, same as the
    other direct checkers."""
    child, parent = list(child), list(parent)
    ok, counterexample, stats = _foreign_key_verdict(
        child, parent, child_key, parent_key, allow_null,
        require_parent_unique, max_orphan_fraction)
    report = _direct_report(
        "check_foreign_key", ok, counterexample,
        len(child) + len(parent),
        "exact over the two tables given; whether the parent "
        "table is complete, and rows that arrive in the next "
        "load, are not covered")
    if stats is not None:
        report.notes.append(
            f"foreign key {stats['child_key']} -> "
            f"{stats['parent_key']}: "
            f"child_rows={stats['child_rows']} "
            f"parent_rows={stats['parent_rows']} "
            f"matched={stats['matched_rows']} "
            f"orphans={stats['orphan_rows']} "
            f"orphan_fraction={stats['orphan_fraction']} "
            f"child_null_keys={stats['child_null_key_rows']} "
            f"unreferenced_parents="
            f"{stats['unreferenced_parent_keys']}")
    return report


# --- reconciliation ---------------------------------------------------
# Aggregation checks a result against the input it was derived
# from. Reconciliation checks two tables that were produced
# independently: a source ledger against the rows that landed in
# the warehouse, or order detail against control totals from the
# finance system. Neither side is derived from the other here, so
# agreement is evidence about the pipeline between them, and
# disagreement names the key where they part. The comparison is
# per key, not just grand totals, because grand totals can match
# while two stores have swapped amounts, and a dashboard over
# either store is still wrong.
#
# Each side is summed per key over the stated measures, so detail
# rows reconcile against a control table carrying one row per key,
# and two detail tables reconcile against each other. Row counts
# per key compare only when compare_counts=True states they
# should, since detail against control totals legitimately has
# different counts. The tolerance is part of the contract, stated
# by whoever writes it, and it is zero by default: a difference
# passes when it is at most abs_tol plus rel_tol times the larger
# side, with the boundary passing. A stated tolerance hides
# differences inside it, by design, and the report note carries
# the stated values so the hiding is visible. Arithmetic is exact
# rational arithmetic, so float values compare as the exact binary
# fractions they are; 0.1 + 0.2 against 0.3 fails at zero
# tolerance and passes under a stated one, and both behaviors are
# pinned by tests.
#
# Key semantics match aggregation: a key containing None is a
# group like any other, because those rows still carry money that
# must land somewhere, and it reconciles against a None key on
# the other side. Key values compare by repr, so 1, True, 1.0,
# and "1" are four different keys. A NaN key fails on either
# side, because NaN is not an identity two tables can agree on.
# A None, NaN, bool, or string in a measure column fails with the
# side, row, and column named instead of being skipped, since a
# skipped value is exactly how two totals drift apart quietly.
# Agreement is not correctness: both sides can be wrong the same
# way when they share an upstream bug, and the report note says
# so.

def _validate_reconciliation_args(key, measures, right_key,
                                  abs_tol, rel_tol,
                                  compare_counts):
    left_cols = _key_cols(key)
    right_cols = (list(left_cols) if right_key is None
                  else _key_cols(right_key))
    if len(left_cols) != len(right_cols):
        raise ValueError(
            "key and right_key must name the same number of "
            f"columns, got {left_cols} and {right_cols}")
    if len(set(left_cols)) != len(left_cols):
        raise ValueError("key columns must not repeat")
    if len(set(right_cols)) != len(right_cols):
        raise ValueError("right_key columns must not repeat")
    if not isinstance(compare_counts, bool):
        raise ValueError("compare_counts must be True or False, "
                         f"got {compare_counts!r}")
    if isinstance(measures, str):
        pairs = [(measures, measures)]
    elif isinstance(measures, dict):
        pairs = list(measures.items())
    elif measures is None:
        pairs = []
    else:
        pairs = [(column, column) for column in measures]
    if not pairs and not compare_counts:
        raise ValueError(
            "measures must name at least one measure column, "
            "unless compare_counts=True states a count-only "
            "reconciliation")
    for left_col, right_col in pairs:
        for column in (left_col, right_col):
            if not isinstance(column, str) or not column:
                raise ValueError(
                    "measure columns must be column names, "
                    f"got {column!r}")
    left_measures = [left_col for left_col, _ in pairs]
    right_measures = [right_col for _, right_col in pairs]
    if len(set(left_measures)) != len(left_measures):
        raise ValueError("left measure columns must not repeat")
    if len(set(right_measures)) != len(right_measures):
        raise ValueError("right measure columns must not repeat")
    for column in left_measures:
        if column in left_cols:
            raise ValueError(
                f"measure column {column!r} is also a key "
                "column on the left")
    for column in right_measures:
        if column in right_cols:
            raise ValueError(
                f"measure column {column!r} is also a key "
                "column on the right")
    tolerances = []
    for name, value in (("abs_tol", abs_tol),
                        ("rel_tol", rel_tol)):
        fraction = _as_fraction(value)
        if fraction is None or fraction < 0:
            raise ValueError(
                f"{name} must be a finite number >= 0, "
                f"got {value!r}")
        tolerances.append(fraction)
    return left_cols, right_cols, pairs, tolerances[0], \
        tolerances[1]


def _reconciliation_scan(rows, key_cols, measure_cols, side):
    """(groups, counterexample): groups maps a repr key tuple to
    {"key": {col: repr}, "rows": n, "sums": {col: Fraction},
    "first_row": i} in first-seen key order, summed exactly."""
    groups = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return None, {"reason": f"{side} row is not a dict",
                          "side": side, "row": i}
        missing = [c for c in key_cols if c not in row]
        if missing:
            return None, {"reason": f"{side} row missing key "
                                    "column",
                          "side": side, "row": i,
                          "column": missing[0]}
        for col in key_cols:
            value = row[col]
            if isinstance(value, float) and math.isnan(value):
                return None, {
                    "reason": f"NaN in {side} key column (NaN "
                              "is not a key identity two tables "
                              "can agree on)",
                    "side": side, "row": i, "column": col}
        key = tuple(repr(row[c]) for c in key_cols)
        entry = groups.setdefault(key, {
            "key": {c: repr(row[c]) for c in key_cols},
            "rows": 0, "sums": {}, "first_row": i})
        entry["rows"] += 1
        for col in measure_cols:
            if col not in row:
                return None, {"reason": f"{side} row missing "
                                        "measure column",
                              "side": side, "row": i,
                              "column": col}
            value = _as_fraction(row[col])
            if value is None:
                return None, {
                    "reason": "measure value is not a finite "
                              "number (None, NaN, bool, and "
                              "strings are not skipped)",
                    "side": side, "row": i, "column": col,
                    "value": repr(row[col])}
            entry["sums"][col] = (entry["sums"].get(col,
                                                    Fraction(0))
                                  + value)
    return groups, None


def _within_tolerance(left_value, right_value, abs_tol, rel_tol):
    difference = abs(left_value - right_value)
    bound = abs_tol + rel_tol * max(abs(left_value),
                                    abs(right_value))
    return difference <= bound


def _fraction_number(value):
    value = Fraction(value)
    return (value.numerator if value.denominator == 1
            else float(value))


def _reconciliation_arithmetic(left_groups, right_groups, pairs,
                               abs_tol, rel_tol, compare_counts):
    """Exact counts and totals over scanned groups, no verdict."""
    matched = [key for key in left_groups if key in right_groups]
    only_left = [key for key in left_groups
                 if key not in right_groups]
    only_right = [key for key in right_groups
                  if key not in left_groups]
    totals = {}
    mismatched = set()
    for left_col, right_col in pairs:
        left_total = sum((entry["sums"][left_col]
                          for entry in left_groups.values()),
                         Fraction(0))
        right_total = sum((entry["sums"][right_col]
                           for entry in right_groups.values()),
                          Fraction(0))
        max_difference = Fraction(0)
        for key in matched:
            left_value = left_groups[key]["sums"][left_col]
            right_value = right_groups[key]["sums"][right_col]
            max_difference = max(
                max_difference, abs(left_value - right_value))
            if not _within_tolerance(left_value, right_value,
                                     abs_tol, rel_tol):
                mismatched.add(key)
        totals[left_col] = {
            "right_column": right_col,
            "left_total": _fraction_number(left_total),
            "right_total": _fraction_number(right_total),
            "difference": _fraction_number(left_total
                                           - right_total),
            "max_abs_difference": _fraction_number(
                max_difference),
        }
    if compare_counts:
        for key in matched:
            if (left_groups[key]["rows"]
                    != right_groups[key]["rows"]):
                mismatched.add(key)
    return {
        "matched_keys": matched,
        "only_left": only_left,
        "only_right": only_right,
        "totals": totals,
        "mismatched_keys": len(mismatched),
    }


def reconciliation_stats(left, right, key, measures,
                         right_key=None, abs_tol=0, rel_tol=0,
                         compare_counts=False):
    """Exact reconciliation arithmetic over two tables of dict
    rows, computed without a verdict: row and distinct key counts
    per side, matched keys, the keys present on only one side in
    first-seen order, per-measure grand totals per side with
    their difference, the largest per-key difference over matched
    keys, and how many matched keys disagree beyond the stated
    tolerance (or on row count, when ``compare_counts`` states
    counts must agree). ``measures`` is a column name, a sequence
    of column names present on both sides, or a dict mapping a
    left measure column to the right column carrying the same
    measure. ``right_key`` defaults to the ``key`` column names;
    state it when the names differ. Raises ValueError for bad
    arguments or malformed rows; use ``reconciliation_ok`` when
    malformed rows should be a FAILED verdict instead."""
    left_cols, right_cols, pairs, abs_fraction, rel_fraction = \
        _validate_reconciliation_args(key, measures, right_key,
                                      abs_tol, rel_tol,
                                      compare_counts)
    left, right = list(left), list(right)
    scanned = {}
    for rows, cols, measure_cols, side in (
            (left, left_cols,
             [left_col for left_col, _ in pairs], "left"),
            (right, right_cols,
             [right_col for _, right_col in pairs], "right")):
        groups, bad = _reconciliation_scan(rows, cols,
                                           measure_cols, side)
        if bad:
            raise ValueError(f"{bad['reason']} at row "
                             f"{bad['row']}")
        scanned[side] = groups
    counts = _reconciliation_arithmetic(
        scanned["left"], scanned["right"], pairs, abs_fraction,
        rel_fraction, compare_counts)
    return {
        "key": left_cols,
        "right_key": right_cols,
        "left_rows": len(left),
        "right_rows": len(right),
        "left_keys": len(scanned["left"]),
        "right_keys": len(scanned["right"]),
        "matched_keys": len(counts["matched_keys"]),
        "keys_only_left": [scanned["left"][key]["key"]
                           for key in counts["only_left"]],
        "keys_only_right": [scanned["right"][key]["key"]
                            for key in counts["only_right"]],
        "mismatched_keys": counts["mismatched_keys"],
        "totals": counts["totals"],
    }


def _reconciliation_verdict(left, right, key, measures, right_key,
                            abs_tol, rel_tol, compare_counts):
    """(ok, counterexample, stats). Shared by the predicate, the
    direct checker, and the contract factory so all three mean
    exactly the same thing by reconciliation."""
    left_cols, right_cols, pairs, abs_fraction, rel_fraction = \
        _validate_reconciliation_args(key, measures, right_key,
                                      abs_tol, rel_tol,
                                      compare_counts)
    left, right = list(left), list(right)
    scanned = {}
    for rows, cols, measure_cols, side in (
            (left, left_cols,
             [left_col for left_col, _ in pairs], "left"),
            (right, right_cols,
             [right_col for _, right_col in pairs], "right")):
        groups, bad = _reconciliation_scan(rows, cols,
                                           measure_cols, side)
        if bad:
            return False, bad, None
        scanned[side] = groups
    counts = _reconciliation_arithmetic(
        scanned["left"], scanned["right"], pairs, abs_fraction,
        rel_fraction, compare_counts)
    stats = reconciliation_stats(left, right, left_cols,
                                 dict(pairs), right_cols,
                                 abs_tol, rel_tol,
                                 compare_counts)
    evidence = {
        "left_rows": len(left),
        "right_rows": len(right),
        "matched_keys": len(counts["matched_keys"]),
        "keys_only_left": len(counts["only_left"]),
        "keys_only_right": len(counts["only_right"]),
        "mismatched_keys": counts["mismatched_keys"],
    }
    if counts["only_left"]:
        entry = scanned["left"][counts["only_left"][0]]
        return False, {
            "reason": "key present on the left with no matching "
                      "key on the right (rows landed on one side "
                      "only)",
            "side": "left",
            "key": entry["key"],
            "row": entry["first_row"],
            "rows_in_key": entry["rows"],
            **evidence}, stats
    if counts["only_right"]:
        entry = scanned["right"][counts["only_right"][0]]
        return False, {
            "reason": "key present on the right with no matching "
                      "key on the left (rows landed on one side "
                      "only)",
            "side": "right",
            "key": entry["key"],
            "row": entry["first_row"],
            "rows_in_key": entry["rows"],
            **evidence}, stats
    for key_tuple in counts["matched_keys"]:
        left_entry = scanned["left"][key_tuple]
        right_entry = scanned["right"][key_tuple]
        if compare_counts and (left_entry["rows"]
                               != right_entry["rows"]):
            return False, {
                "reason": "row count for the key does not "
                          "reconcile between the two tables",
                "key": left_entry["key"],
                "left_rows_in_key": left_entry["rows"],
                "right_rows_in_key": right_entry["rows"],
                **evidence}, stats
        for left_col, right_col in pairs:
            left_value = left_entry["sums"][left_col]
            right_value = right_entry["sums"][right_col]
            if not _within_tolerance(left_value, right_value,
                                     abs_fraction,
                                     rel_fraction):
                return False, {
                    "reason": "measure sum for the key does not "
                              "reconcile between the two tables "
                              "within the stated tolerance",
                    "key": left_entry["key"],
                    "column": left_col,
                    "right_column": right_col,
                    "left_total": _expected_repr(left_value),
                    "right_total": _expected_repr(right_value),
                    "difference": _expected_repr(left_value
                                                 - right_value),
                    "abs_tol": repr(abs_tol),
                    "rel_tol": repr(rel_tol),
                    "left_rows_in_key": left_entry["rows"],
                    "right_rows_in_key": right_entry["rows"],
                    **evidence}, stats
    return True, None, stats


def reconciliation_ok(left, right, key, measures, right_key=None,
                      abs_tol=0, rel_tol=0, compare_counts=False):
    """Predicate form: (True, None) when the two tables reconcile
    per key, else (False, counterexample) naming the first key
    where they part and the counts around it.

    Each side is summed per key over ``measures`` (a column name,
    a sequence of names present on both sides, or a dict mapping
    a left column to the right column carrying the same measure),
    so detail rows reconcile against control totals carrying one
    row per key, and two detail tables reconcile against each
    other. A key present on only one side fails, however small
    its total. Row counts per key compare only when
    ``compare_counts`` is True. A per-key difference passes when
    it is at most ``abs_tol`` plus ``rel_tol`` times the larger
    side; both are zero by default, so the default contract is
    exact, and a stated tolerance is part of the contract, not a
    fudge factor applied after the fact. Composite keys are
    supported, and ``right_key`` names the right key columns when
    they differ from the left. A key containing None is a group
    like any other and reconciles against a None key on the
    other side; a NaN key fails on either side."""
    ok, counterexample, _ = _reconciliation_verdict(
        left, right, key, measures, right_key, abs_tol, rel_tol,
        compare_counts)
    return ok, counterexample


def reconciliation_contract(right, key, measures, right_key=None,
                            abs_tol=0, rel_tol=0,
                            compare_counts=False,
                            name="reconcile"):
    """Contract for fn(rows, ...) -> rows, where the output rows
    must reconcile per key against the captured ``right`` table:
    a load step whose output must agree with the source ledger,
    or a totals publish step that must agree with control totals.
    The right table is snapshotted when the contract is built, so
    later mutation of the caller's rows cannot rewrite the
    contract, and a malformed right table raises ValueError here
    instead of failing every check later. The input batch must be
    dict rows carrying the key and measure columns; that
    precondition is what lets check() shrink a counterexample
    without shrinking it into a malformed batch that fails for
    the wrong reason. Reconciliation alone accepts an output that
    copies the right table regardless of its input, so pair it
    with a conservation statement about the input when the
    function is supposed to transform the rows it was given; the
    worked example does exactly that."""
    left_cols, right_cols, pairs, _, _ = \
        _validate_reconciliation_args(key, measures, right_key,
                                      abs_tol, rel_tol,
                                      compare_counts)
    snapshot = copy.deepcopy(list(right))
    _, bad = _reconciliation_scan(
        snapshot, right_cols,
        [right_col for _, right_col in pairs], "right")
    if bad:
        raise ValueError(f"right: {bad['reason']} at row "
                         f"{bad['row']}")

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        _, bad = _reconciliation_scan(
            rows, left_cols,
            [left_col for left_col, _ in pairs], "left")
        return bad is None

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        ok, _, _ = _reconciliation_verdict(
            result, snapshot, left_cols, dict(pairs), right_cols,
            abs_tol, rel_tol, compare_counts)
        return ok

    return Contract(requires=requires, ensures=ensures, name=name)


def check_reconciliation(left, right, key, measures,
                         right_key=None, abs_tol=0, rel_tol=0,
                         compare_counts=False) -> Report:
    """Exact reconciliation check over two tables you already
    have. The notes carry the matched, one-sided, and mismatched
    key counts and the grand totals per measure, so a table
    approaching a stated tolerance is visible before it crosses.
    Verdict TESTED is exact over these rows and silent about the
    next load, same as the other direct checkers."""
    left, right = list(left), list(right)
    ok, counterexample, stats = _reconciliation_verdict(
        left, right, key, measures, right_key, abs_tol, rel_tol,
        compare_counts)
    report = _direct_report(
        "check_reconciliation", ok, counterexample,
        len(left) + len(right),
        "exact over the two tables given, within the stated "
        f"tolerance abs_tol={abs_tol!r} rel_tol={rel_tol!r}; "
        "agreement is not correctness, since both sides can be "
        "wrong the same way through a shared upstream bug, and "
        "rows that arrive in the next load are not covered")
    if stats is not None:
        totals = {column: (entry["left_total"],
                           entry["right_total"])
                  for column, entry in stats["totals"].items()}
        report.notes.append(
            f"reconciliation on {stats['key']} -> "
            f"{stats['right_key']}: "
            f"left_rows={stats['left_rows']} "
            f"right_rows={stats['right_rows']} "
            f"matched_keys={stats['matched_keys']} "
            f"keys_only_left={len(stats['keys_only_left'])} "
            f"keys_only_right={len(stats['keys_only_right'])} "
            f"mismatched_keys={stats['mismatched_keys']} "
            f"totals(left, right)={totals}")
    return report


# --- freshness --------------------------------------------------------
# The failure that looks like success: the job ran, the schema is
# perfect, the row count is plausible, and the newest row is from
# yesterday, because the source stopped sending and nothing
# downstream can tell old data from quiet data. The overall
# latest row is not enough either. One busy store keeps the table
# looking fresh while another store has not reported since
# morning, and every per-store number after that is quietly
# incomplete. So the contract states three things: a maximum age
# for the latest row overall and per group, the groups that are
# expected to report (a group with no rows at all has no latest
# row to age, and must fail as missing rather than vanish), and
# a bound on how far ahead of the stated time a row may be dated,
# because one future-dated row would otherwise make a stale
# table look fresh. The as_of time is always stated by the
# caller, never read from a clock here, so a check is
# reproducible and a backfill can be judged as of its own time.
# Whether the timestamps tell the truth about the source system
# is a claim no row check can settle, and the report note says
# so.

_UNSET = object()


def _validate_duration(name, bound, allow_none=False):
    if bound is None:
        if allow_none:
            return
        raise ValueError(
            f"{name} must be stated as a duration, got None")
    if isinstance(bound, bool) or isinstance(bound, str):
        raise ValueError(
            f"{name} must be a duration, got {bound!r}")
    if isinstance(bound, float) and not math.isfinite(bound):
        raise ValueError(
            f"{name} must be a finite duration, got {bound!r}")
    if isinstance(bound, Decimal) and not bound.is_finite():
        raise ValueError(
            f"{name} must be a finite duration, got {bound!r}")
    try:
        negative = bound < bound * 0
    except TypeError:
        raise ValueError(
            f"{name} must be a duration (a number for numeric "
            f"times, a timedelta for datetimes), got {bound!r}")
    if negative:
        raise ValueError(f"{name} must not be negative")


def _validate_as_of(as_of):
    problem = _time_problem(as_of)
    if problem is None and isinstance(as_of, str):
        problem = "time is a string"
    if problem is None and isinstance(as_of, float) \
            and not math.isfinite(as_of):
        problem = "time is not finite"
    if problem is None and isinstance(as_of, Decimal) \
            and not as_of.is_finite():
        problem = "time is not finite"
    if problem is not None:
        raise ValueError(
            "as_of must be an explicit time (a number or a "
            f"datetime), got {as_of!r}")


def _normalize_expected_groups(expected_groups, cols):
    if isinstance(expected_groups, (str, dict)):
        raise ValueError(
            "expected_groups must be a sequence of groups, "
            "one entry per expected group")
    expected = []
    seen = set()
    for entry in expected_groups:
        if isinstance(entry, dict):
            if set(entry) != set(cols):
                raise ValueError(
                    "expected group dicts must name exactly "
                    f"the group columns {cols}, got "
                    f"{sorted(entry)}")
            values = tuple(entry[col] for col in cols)
        elif isinstance(entry, (tuple, list)):
            if len(entry) != len(cols):
                raise ValueError(
                    "expected group tuples must carry one "
                    f"value per group column {cols}, got "
                    f"{entry!r}")
            values = tuple(entry)
        elif len(cols) == 1:
            values = (entry,)
        else:
            raise ValueError(
                "expected groups for composite group columns "
                f"{cols} must be tuples or dicts, got "
                f"{entry!r}")
        for value in values:
            if isinstance(value, float) and math.isnan(value):
                raise ValueError(
                    "an expected group value is NaN, which no "
                    "row can match")
        key = tuple(repr(value) for value in values)
        if key in seen:
            raise ValueError(
                f"expected group {entry!r} is stated twice")
        seen.add(key)
        expected.append(values)
    if not expected:
        raise ValueError(
            "expected_groups must name at least one group, "
            "or be None when no coverage is stated")
    return expected


def _validate_freshness_shape(time_col, as_of, group_cols,
                              expected_groups):
    if not isinstance(time_col, str) or not time_col:
        raise ValueError("time_col must be a column name")
    _validate_as_of(as_of)
    cols = None
    if group_cols is not None:
        if isinstance(group_cols, str):
            cols = [group_cols]
        else:
            cols = list(group_cols)
        if not cols or not all(
                isinstance(col, str) and col for col in cols):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        if len(set(cols)) != len(cols):
            raise ValueError("group columns must not repeat")
        if time_col in cols:
            raise ValueError(
                f"group column {time_col!r} is also the time "
                "column")
    expected = None
    if expected_groups is not None:
        if cols is None:
            raise ValueError(
                "expected_groups requires group_cols: state "
                "which columns name a group")
        expected = _normalize_expected_groups(expected_groups,
                                              cols)
    return cols, expected


def _validate_freshness_args(time_col, as_of, max_age,
                             group_cols, expected_groups,
                             max_future_skew,
                             allow_extra_groups):
    cols, expected = _validate_freshness_shape(
        time_col, as_of, group_cols, expected_groups)
    _validate_duration("max_age", max_age)
    _validate_duration("max_future_skew", max_future_skew,
                       allow_none=True)
    if not isinstance(allow_extra_groups, bool):
        raise ValueError(
            "allow_extra_groups must be True or False, got "
            f"{allow_extra_groups!r}")
    if not allow_extra_groups and expected is None:
        raise ValueError(
            "allow_extra_groups=False requires "
            "expected_groups: state which groups may report")
    return cols, expected


def _exceeds(amount, bound):
    """True when amount is past bound, False when within it
    (boundary included), None when the two cannot be compared.
    A zero bound of the wrong kind still means zero, so the
    default max_future_skew=0 works for datetime ages."""
    try:
        return amount > bound
    except TypeError:
        if bound == 0 and not isinstance(bound, bool):
            return amount > amount * 0
        return None


def _freshness_scan(rows, time_col, as_of, cols,
                    max_future_skew=_UNSET):
    """(scan, counterexample). The scan carries the overall and
    per-group latest rows, future-row counts, and, when a skew
    bound is passed, the first row dated past it. Malformed
    rows are reported wherever they sit, so a verdict checks
    malformed rows before any freshness failure."""
    groups = {}
    scan = {
        "latest": None, "latest_row": None, "earliest": None,
        "future_rows": 0, "max_future": None,
        "skew_violation": None, "skew_incomparable": None,
        "groups": groups,
    }
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return None, {"reason": "row is not a dict",
                          "row": i}
        if time_col not in row:
            return None, {"reason": "missing time column",
                          "row": i, "column": time_col}
        value = row[time_col]
        problem = _time_problem(value)
        if problem is None and isinstance(value, str):
            problem = ("time is a string (state times as "
                       "numbers or datetimes, not text)")
        if problem is None and isinstance(value, float) \
                and not math.isfinite(value):
            problem = "time is not finite"
        if problem is None and isinstance(value, Decimal) \
                and not value.is_finite():
            problem = "time is not finite"
        if problem is not None:
            return None, {"reason": problem, "row": i,
                          "column": time_col,
                          "value": repr(value)}
        group = None
        if cols is not None:
            missing = [col for col in cols if col not in row]
            if missing:
                return None, {"reason": "missing group column",
                              "row": i, "column": missing[0]}
            for col in cols:
                if isinstance(row[col], float) \
                        and math.isnan(row[col]):
                    return None, {
                        "reason": "NaN in group column (NaN "
                                  "is not a group identity a "
                                  "coverage statement can "
                                  "name)",
                        "row": i, "column": col}
            group = {col: repr(row[col]) for col in cols}
        try:
            ahead = value - as_of
            is_future = ahead > ahead * 0
            is_latest = scan["latest"] is None \
                or value > scan["latest"]
            is_earliest = scan["earliest"] is None \
                or value < scan["earliest"]
        except TypeError:
            return None, {
                "reason": "time is not comparable with as_of",
                "row": i, "column": time_col,
                "value": repr(value), "as_of": repr(as_of)}
        if is_latest:
            scan["latest"] = value
            scan["latest_row"] = i
        if is_earliest:
            scan["earliest"] = value
        if is_future:
            scan["future_rows"] += 1
            if scan["max_future"] is None \
                    or ahead > scan["max_future"]:
                scan["max_future"] = ahead
            if max_future_skew is not _UNSET \
                    and max_future_skew is not None \
                    and scan["skew_violation"] is None \
                    and scan["skew_incomparable"] is None:
                past = _exceeds(ahead, max_future_skew)
                if past is None:
                    scan["skew_incomparable"] = {
                        "row": i, "value": value,
                        "ahead": ahead, "group": group}
                elif past:
                    scan["skew_violation"] = {
                        "row": i, "value": value,
                        "ahead": ahead, "group": group}
        if cols is not None:
            key = tuple(group[col] for col in cols)
            entry = groups.setdefault(key, {
                "group": group, "rows": 0, "latest": value,
                "latest_row": i, "future_rows": 0})
            entry["rows"] += 1
            if value > entry["latest"]:
                entry["latest"] = value
                entry["latest_row"] = i
            if is_future:
                entry["future_rows"] += 1
    return scan, None


def _freshness_stats(rows, time_col, as_of, cols, expected,
                     scan):
    groups = scan["groups"]
    group_list = [{
        "group": entry["group"],
        "rows": entry["rows"],
        "latest": entry["latest"],
        "age": as_of - entry["latest"],
        "future_rows": entry["future_rows"],
    } for entry in groups.values()]
    missing = []
    unexpected = []
    if expected is not None:
        expected_keys = {tuple(repr(value) for value in values)
                         for values in expected}
        missing = [{col: repr(value)
                    for col, value in zip(cols, values)}
                   for values in expected
                   if tuple(repr(value) for value in values)
                   not in groups]
        unexpected = [entry["group"]
                      for key, entry in groups.items()
                      if key not in expected_keys]
    stalest = None
    for entry in group_list:
        if stalest is None or entry["age"] > stalest["age"]:
            stalest = entry
    return {
        "time_col": time_col,
        "as_of": as_of,
        "rows": len(rows),
        "latest": scan["latest"],
        "earliest": scan["earliest"],
        "age": (None if scan["latest"] is None
                else as_of - scan["latest"]),
        "future_rows": scan["future_rows"],
        "max_future": scan["max_future"],
        "group_cols": cols,
        "groups": group_list,
        "expected_groups": (None if expected is None
                            else len(expected)),
        "missing_groups": missing,
        "unexpected_groups": unexpected,
        "stalest_group": (None if stalest is None
                          else stalest["group"]),
        "stalest_age": (None if stalest is None
                        else stalest["age"]),
    }


def freshness_stats(rows, time_col, as_of, group_cols=None,
                    expected_groups=None):
    """Exact freshness arithmetic over rows of dicts, computed
    without a verdict: row count, earliest and latest times,
    the age of the latest row as of ``as_of``, how many rows
    are dated after ``as_of`` and by how much at most, and per
    group (in first-seen order) the row count, latest time,
    its age, and future-row count, plus the expected groups
    with no rows, the groups present but not expected, and the
    stalest group. Times and ages come back as the values
    themselves (numbers or datetimes and timedeltas), not
    reprs. Raises ValueError for bad arguments or malformed
    rows; use ``freshness_ok`` when malformed rows should be a
    FAILED verdict instead."""
    cols, expected = _validate_freshness_shape(
        time_col, as_of, group_cols, expected_groups)
    rows = list(rows)
    scan, bad = _freshness_scan(rows, time_col, as_of, cols)
    if bad:
        raise ValueError(f"{bad['reason']} at row {bad['row']}")
    return _freshness_stats(rows, time_col, as_of, cols,
                            expected, scan)


def _freshness_verdict(rows, time_col, as_of, max_age,
                       group_cols, expected_groups,
                       max_future_skew, allow_extra_groups):
    """(ok, counterexample, stats). Shared by the predicate,
    the direct checker, and the contract factory so all three
    mean exactly the same thing by fresh."""
    cols, expected = _validate_freshness_args(
        time_col, as_of, max_age, group_cols, expected_groups,
        max_future_skew, allow_extra_groups)
    rows = list(rows)
    scan, bad = _freshness_scan(rows, time_col, as_of, cols,
                                max_future_skew)
    if bad:
        return False, bad, None
    stats = _freshness_stats(rows, time_col, as_of, cols,
                             expected, scan)
    evidence = {
        "rows": len(rows),
        "as_of": repr(as_of),
        "latest": repr(scan["latest"]),
        "age": repr(stats["age"]),
        "groups": len(scan["groups"]),
        "missing_groups": len(stats["missing_groups"]),
        "future_rows": scan["future_rows"],
    }
    if not rows:
        return False, {
            "reason": "no rows: a table with no latest row "
                      "is not fresh, however quiet the source "
                      "was supposed to be",
            **evidence}, stats
    if scan["skew_incomparable"] is not None:
        entry = scan["skew_incomparable"]
        return False, {
            "reason": "max_future_skew is not comparable "
                      "with the row times (state a number "
                      "for numeric times, a timedelta for "
                      "datetimes)",
            "row": entry["row"], "column": time_col,
            "value": repr(entry["value"]),
            "ahead": repr(entry["ahead"]),
            "max_future_skew": repr(max_future_skew),
            **evidence}, stats
    if scan["skew_violation"] is not None:
        entry = scan["skew_violation"]
        counterexample = {
            "reason": "row timestamp is ahead of as_of by "
                      "more than max_future_skew (clock skew, "
                      "or a future-dated row making a stale "
                      "table look fresh)",
            "row": entry["row"], "column": time_col,
            "value": repr(entry["value"]),
            "ahead": repr(entry["ahead"]),
            "max_future_skew": repr(max_future_skew),
            **evidence}
        if entry["group"] is not None:
            counterexample["group"] = entry["group"]
        return False, counterexample, stats
    if stats["missing_groups"]:
        return False, {
            "reason": "expected group has no rows (the "
                      "group has stopped reporting, or never "
                      "started)",
            "group": stats["missing_groups"][0],
            "expected_groups": len(expected),
            **evidence}, stats
    if not allow_extra_groups and stats["unexpected_groups"]:
        return False, {
            "reason": "group is present but not in "
                      "expected_groups",
            "group": stats["unexpected_groups"][0],
            "expected_groups": len(expected),
            **evidence}, stats
    past = _exceeds(stats["age"], max_age)
    if past is None:
        return False, {
            "reason": "max_age is not comparable with the "
                      "row times (state a number for numeric "
                      "times, a timedelta for datetimes)",
            "column": time_col,
            "max_age": repr(max_age),
            **evidence}, stats
    if past:
        return False, {
            "reason": "latest row is older than max_age as "
                      "of as_of (the table is stale)",
            "column": time_col,
            "latest_row": scan["latest_row"],
            "max_age": repr(max_age),
            **evidence}, stats
    stale = [entry for entry in stats["groups"]
             if _exceeds(entry["age"], max_age)]
    if stale:
        entry = stale[0]
        return False, {
            "reason": "latest row for the group is older "
                      "than max_age as of as_of (the group "
                      "is stale while the table looks fresh)",
            "group": entry["group"],
            "rows_in_group": entry["rows"],
            "group_latest": repr(entry["latest"]),
            "group_age": repr(entry["age"]),
            "max_age": repr(max_age),
            "stale_groups": len(stale),
            **evidence}, stats
    return True, None, stats


def freshness_ok(rows, time_col, as_of, max_age, group_cols=None,
                 expected_groups=None, max_future_skew=0,
                 allow_extra_groups=True):
    """Predicate form: (True, None) when the rows are fresh as
    of the stated time, else (False, counterexample) naming
    the stale table, the stale or missing group, or the
    future-dated row.

    The latest row overall, and the latest row of each group
    when ``group_cols`` is stated, must be no older than
    ``max_age`` as of ``as_of``; a value exactly ``max_age``
    old passes. ``as_of`` is always stated, never read from a
    clock, and ``max_age`` has no default, because the right
    bound is the contract: an hourly feed and a daily feed
    state different numbers, in the units of the times
    themselves (numbers, or timedeltas for datetimes). Older
    rows do not hurt; freshness is a statement about the
    latest row, not about every row. An empty table fails:
    no latest row is not fresh.

    ``expected_groups`` states the groups that must report: a
    column name in ``group_cols`` plus one entry per expected
    group, a scalar for a single group column, a tuple or a
    dict of column to value for composite columns. An
    expected group with no rows fails as missing, so a group
    that silently stops reporting cannot hide behind the
    groups still sending. Groups beyond the expected list
    pass by default, since a new store opening is not a
    freshness failure; ``allow_extra_groups=False`` states
    that only the expected groups may report. A None group
    value is a group like any other; group values compare by
    repr, so 1, True, 1.0, and "1" are four different groups,
    and a NaN group value fails.

    No row may be dated more than ``max_future_skew`` ahead
    of ``as_of`` (zero by default, boundary included), so one
    future-dated row cannot make a stale table look fresh.
    State a small bound for honest clock skew, or None when
    future-dated rows are legitimate and only the age bound
    should judge; ``freshness_stats`` reports them either
    way. A missing column, a None, bool, NaN, string, or
    non-finite time, or a time that cannot be compared with
    ``as_of`` all fail with the row named: unknown timing is
    not evidence of freshness. Bad arguments (a negative
    bound, expected groups without group columns) raise
    ValueError instead."""
    ok, counterexample, _ = _freshness_verdict(
        rows, time_col, as_of, max_age, group_cols,
        expected_groups, max_future_skew, allow_extra_groups)
    return ok, counterexample


def freshness_contract(time_col, as_of, max_age, group_cols=None,
                       expected_groups=None, max_future_skew=0,
                       allow_extra_groups=True,
                       name="freshness"):
    """Contract for fn(rows, ...) -> rows, where the output
    rows must be fresh as of the stated time: a publish step
    whose output must carry a recent row overall and per
    expected group, with no row dated past the stated skew.
    ``as_of`` and the expected groups are snapshotted when
    the contract is built, so later mutation cannot rewrite
    it, and bad arguments raise ValueError there instead of
    failing every check later. A recurring job builds a new
    contract per run with that run's ``as_of``; the time is
    part of the contract, not read from a clock at check
    time. The input batch must be dict rows carrying the
    time and group columns with comparable times; that
    precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed
    batch that fails for the wrong reason. Freshness alone
    accepts an output that drops every old row, or keeps
    only the latest row per group, so pair it with a
    conservation statement about the input when the function
    is supposed to pass rows through; the worked example
    does exactly that."""
    cols, expected = _validate_freshness_args(
        time_col, as_of, max_age, group_cols, expected_groups,
        max_future_skew, allow_extra_groups)
    as_of_snapshot = copy.deepcopy(as_of)
    expected_snapshot = copy.deepcopy(expected)

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        _, bad = _freshness_scan(rows, time_col,
                                 as_of_snapshot, cols)
        return bad is None

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        ok, _, _ = _freshness_verdict(
            result, time_col, as_of_snapshot, max_age, cols,
            expected_snapshot, max_future_skew,
            allow_extra_groups)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_freshness(rows, time_col, as_of, max_age,
                    group_cols=None, expected_groups=None,
                    max_future_skew=0,
                    allow_extra_groups=True) -> Report:
    """Exact freshness check over rows you already have, as
    of the stated time. The notes carry the latest row and
    its age, the group and missing-group counts, the
    future-row count, and the stalest group, so a group
    approaching its bound is visible before it crosses.
    Verdict TESTED is exact over these rows as of ``as_of``
    and silent about the next batch, same as the other
    direct checkers."""
    rows = list(rows)
    ok, counterexample, stats = _freshness_verdict(
        rows, time_col, as_of, max_age, group_cols,
        expected_groups, max_future_skew, allow_extra_groups)
    report = _direct_report(
        "check_freshness", ok, counterexample, len(rows),
        f"exact over the rows given as of {as_of!r} with "
        f"max_age={max_age!r} and "
        f"max_future_skew={max_future_skew!r}; whether the "
        "timestamps tell the truth about the source system, "
        "and whether rows are missing for reasons other "
        "than a stopped group, is not checked")
    if stats is not None:
        report.notes.append(
            f"freshness on {time_col!r}: "
            f"rows={stats['rows']} "
            f"latest={stats['latest']!r} "
            f"age={stats['age']!r} "
            f"groups={len(stats['groups'])} "
            f"missing_groups={len(stats['missing_groups'])} "
            f"future_rows={stats['future_rows']} "
            f"stalest_group={stats['stalest_group']} "
            f"stalest_age={stats['stalest_age']!r}")
    return report


# --- value domains ----------------------------------------------------
# The failure the schema cannot see: the column is present, the type
# is right, and the values are impossible. A discount of 140 percent,
# a status that no downstream branch handles because an upstream
# deploy renamed it, a temperature that quietly switched units and
# now sits outside every range the model was trained on, a sensor
# reading blanked to null by a broken enrichment. Type checks pass
# all of these. So the contract states the domain itself, per
# column: the allowed values, the numeric range, the string
# pattern, and whether nulls may appear at all and how often. The
# bounds are part of the contract, stated by whoever writes it;
# there are no defaults to guess from, because a range inferred
# from the batch being checked would bless whatever arrived. A
# value inside its domain is not thereby correct, since two
# in-range columns can still be swapped, and the report note says
# so.

_DOMAIN_RULE_KEYS = frozenset({
    "allowed", "min", "max", "min_exclusive", "max_exclusive",
    "pattern", "allow_null", "max_null_fraction",
})


def _validate_domain_spec(spec, allow_empty):
    """Normalized rules, or ValueError. A spec that contradicts
    itself (an allowed value outside its own range, a pattern
    beside a numeric range, an empty range) is a mistake in the
    contract, and it raises here instead of failing every batch
    that arrives."""
    if not isinstance(allow_empty, bool):
        raise ValueError(
            f"allow_empty must be True or False, got {allow_empty!r}")
    if not isinstance(spec, dict) or not spec:
        raise ValueError(
            "spec must be a non-empty dict of column name to "
            "domain rule")
    rules = {}
    for col, rule in spec.items():
        if not isinstance(col, str) or not col:
            raise ValueError(
                f"spec column names must be non-empty strings, "
                f"got {col!r}")
        if not isinstance(rule, dict) or not rule:
            raise ValueError(
                f"domain rule for {col!r} must be a non-empty dict")
        unknown = sorted(set(rule) - _DOMAIN_RULE_KEYS)
        if unknown:
            raise ValueError(
                f"domain rule for {col!r} states unknown keys "
                f"{unknown}; stated keys are "
                f"{sorted(_DOMAIN_RULE_KEYS)}")
        for flag in ("min_exclusive", "max_exclusive", "allow_null"):
            if flag in rule and not isinstance(rule[flag], bool):
                raise ValueError(
                    f"{flag} for {col!r} must be True or False, "
                    f"got {rule[flag]!r}")
        bounds = {}
        for side in ("min", "max"):
            if side in rule:
                bound = _as_fraction(rule[side])
                if bound is None:
                    raise ValueError(
                        f"{side} for {col!r} must be a finite "
                        f"number, got {rule[side]!r}")
                bounds[side] = bound
        for flag, side in (("min_exclusive", "min"),
                           ("max_exclusive", "max")):
            if rule.get(flag) and side not in bounds:
                raise ValueError(
                    f"{flag} for {col!r} states no {side} bound "
                    "to make exclusive")
        if "min" in bounds and "max" in bounds:
            if bounds["min"] > bounds["max"]:
                raise ValueError(
                    f"domain for {col!r} is empty: min "
                    f"{rule['min']!r} is above max {rule['max']!r}")
            if bounds["min"] == bounds["max"] and (
                    rule.get("min_exclusive")
                    or rule.get("max_exclusive")):
                raise ValueError(
                    f"domain for {col!r} is empty: min equals max "
                    "and a bound is exclusive")
        pattern = None
        if "pattern" in rule:
            if bounds:
                raise ValueError(
                    f"domain rule for {col!r} states both a "
                    "pattern and a numeric range; a value cannot "
                    "be both a matching string and a number")
            if not isinstance(rule["pattern"], str) \
                    or not rule["pattern"]:
                raise ValueError(
                    f"pattern for {col!r} must be a non-empty "
                    f"regular expression string, "
                    f"got {rule['pattern']!r}")
            try:
                pattern = re.compile(rule["pattern"])
            except re.error as exc:
                raise ValueError(
                    f"pattern for {col!r} does not compile: {exc}")
        allowed = None
        if "allowed" in rule:
            raw = rule["allowed"]
            if isinstance(raw, (str, bytes, dict)) \
                    or not hasattr(raw, "__iter__"):
                raise ValueError(
                    f"allowed for {col!r} must be a sequence of "
                    "allowed values, not a single value")
            allowed = list(raw)
            if not allowed:
                raise ValueError(
                    f"allowed for {col!r} is empty; no value "
                    "could ever pass")
            seen = set()
            for value in allowed:
                if value is None:
                    raise ValueError(
                        f"allowed for {col!r} contains None; "
                        "state nulls with allow_null instead")
                if isinstance(value, float) and math.isnan(value):
                    raise ValueError(
                        f"allowed for {col!r} contains NaN, which "
                        "no row value can match")
                if repr(value) in seen:
                    raise ValueError(
                        f"allowed for {col!r} states {value!r} "
                        "twice")
                seen.add(repr(value))
        max_null_fraction = None
        if "max_null_fraction" in rule:
            if not rule.get("allow_null"):
                raise ValueError(
                    f"max_null_fraction for {col!r} requires "
                    "allow_null=True: state that nulls may appear "
                    "before stating how often")
            fraction = _as_fraction(rule["max_null_fraction"])
            if fraction is None or fraction < 0 or fraction > 1:
                raise ValueError(
                    f"max_null_fraction for {col!r} must be a "
                    f"number from 0 to 1, "
                    f"got {rule['max_null_fraction']!r}")
            max_null_fraction = fraction
        if allowed is None and not bounds and pattern is None:
            raise ValueError(
                f"domain rule for {col!r} states no allowed "
                "values, range, or pattern; a null policy alone "
                "constrains nothing else")
        normalized = {
            "allowed": allowed,
            "allowed_reprs": (None if allowed is None else
                              frozenset(repr(v) for v in allowed)),
            "min": bounds.get("min"),
            "max": bounds.get("max"),
            "min_exclusive": bool(rule.get("min_exclusive")),
            "max_exclusive": bool(rule.get("max_exclusive")),
            "pattern": pattern,
            "pattern_text": rule.get("pattern"),
            "allow_null": bool(rule.get("allow_null")),
            "max_null_fraction": max_null_fraction,
        }
        if allowed is not None:
            for value in allowed:
                reason = _domain_value_problem(value, normalized,
                                               check_allowed=False)
                if reason is not None:
                    raise ValueError(
                        f"allowed value {value!r} for {col!r} "
                        f"breaks its own rule: {reason}")
        rules[col] = normalized
    return rules


def _domain_value_problem(value, rule, check_allowed=True):
    """Reason string when a non-null value breaks the rule, else
    None. Range arithmetic is exact rational arithmetic, so a
    bound stated as 0.1 means the exact binary value of 0.1 and a
    value a hair past it fails instead of rounding in."""
    if check_allowed and rule["allowed_reprs"] is not None \
            and repr(value) not in rule["allowed_reprs"]:
        return "value is not one of the allowed values"
    if rule["min"] is not None or rule["max"] is not None:
        number = _as_fraction(value)
        if number is None:
            return ("value is not a finite number (a bool, "
                    "string, NaN, or infinity in a ranged column "
                    "is a bug, not a value to skip)")
        if rule["min"] is not None and (
                number < rule["min"]
                or (rule["min_exclusive"]
                    and number == rule["min"])):
            return "value is below the stated minimum"
        if rule["max"] is not None and (
                number > rule["max"]
                or (rule["max_exclusive"]
                    and number == rule["max"])):
            return "value is above the stated maximum"
    if rule["pattern"] is not None:
        if not isinstance(value, str):
            return "value is not a string"
        if rule["pattern"].fullmatch(value) is None:
            return ("value does not match the stated pattern "
                    "(the whole value must match, not a part)")
    return None


def _domain_scan(rows, rules):
    """(per-column stats, first malformed counterexample). Every
    row is scanned even after a violation, so the counts in a
    counterexample describe the whole batch, and a malformed row
    anywhere is reported before any domain violation, matching
    the other checkers: shape first, then values."""
    columns = {col: {
        "nulls": 0, "distinct": set(), "min": None, "max": None,
        "violations": 0, "first_violation": None,
    } for col in rules}
    malformed = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            if malformed is None:
                malformed = {"reason": "row is not a dict",
                             "row": i}
            continue
        for col, rule in rules.items():
            entry = columns[col]
            if col not in row:
                if malformed is None:
                    malformed = {"reason": "missing column",
                                 "row": i, "column": col}
                continue
            value = row[col]
            if value is None:
                entry["nulls"] += 1
                if not rule["allow_null"]:
                    entry["violations"] += 1
                    if entry["first_violation"] is None:
                        entry["first_violation"] = {
                            "reason": "null value where the "
                                      "contract allows none",
                            "row": i, "column": col,
                            "value": repr(value)}
                continue
            entry["distinct"].add(repr(value))
            number = _as_fraction(value)
            if number is not None:
                if entry["min"] is None or number < entry["min"]:
                    entry["min"] = number
                if entry["max"] is None or number > entry["max"]:
                    entry["max"] = number
            reason = _domain_value_problem(value, rule)
            if reason is not None:
                entry["violations"] += 1
                if entry["first_violation"] is None:
                    entry["first_violation"] = {
                        "reason": reason, "row": i, "column": col,
                        "value": repr(value)}
    return columns, malformed


def _domain_stats(rows, rules, columns):
    return {
        "rows": len(rows),
        "columns": {col: {
            "nulls": entry["nulls"],
            "null_fraction": (None if not rows else
                              Fraction(entry["nulls"], len(rows))),
            "distinct": len(entry["distinct"]),
            "min": entry["min"],
            "max": entry["max"],
            "violations": entry["violations"],
            "first_violation_row": (
                None if entry["first_violation"] is None
                else entry["first_violation"]["row"]),
        } for col, entry in columns.items()},
    }


def domain_stats(rows, spec):
    """Exact domain arithmetic over rows of dicts, computed
    without a verdict: per stated column the null count and its
    exact fraction of the rows, the distinct non-null value
    count (compared by repr, so 1, True, 1.0, and "1" are four
    values), the smallest and largest finite numeric values as
    exact Fractions, and the violation count with the first
    violating row. Raises ValueError for a bad spec or malformed
    rows; use ``domain_ok`` when malformed rows should be a
    FAILED verdict instead."""
    rules = _validate_domain_spec(spec, False)
    rows = list(rows)
    columns, malformed = _domain_scan(rows, rules)
    if malformed is not None:
        raise ValueError(
            f"{malformed['reason']} at row {malformed['row']}")
    return _domain_stats(rows, rules, columns)


def _domain_verdict(rows, rules, allow_empty):
    """(ok, counterexample, stats). Shared by the predicate, the
    direct checker, and the contract factory so all three mean
    exactly the same thing by in domain."""
    rows = list(rows)
    columns, malformed = _domain_scan(rows, rules)
    if malformed is not None:
        return False, malformed, None
    stats = _domain_stats(rows, rules, columns)
    violations = sum(entry["violations"]
                     for entry in columns.values())
    evidence = {"rows": len(rows), "columns": len(rules),
                "violations": violations}
    if not rows and not allow_empty:
        return False, {
            "reason": "no rows: an empty batch carries no "
                      "evidence that values land in their "
                      "domains (state allow_empty=True when an "
                      "empty batch is legitimate)",
            **evidence}, stats
    first = None
    for entry in columns.values():
        candidate = entry["first_violation"]
        if candidate is not None and (
                first is None or candidate["row"] < first["row"]):
            first = candidate
    if first is not None:
        rule = rules[first["column"]]
        stated = {}
        if rule["allowed"] is not None:
            stated["allowed"] = [repr(v) for v in rule["allowed"]]
        if rule["min"] is not None:
            stated["min"] = repr(float(rule["min"])) \
                if rule["min"].denominator != 1 \
                else repr(rule["min"].numerator)
            stated["min_exclusive"] = rule["min_exclusive"]
        if rule["max"] is not None:
            stated["max"] = repr(float(rule["max"])) \
                if rule["max"].denominator != 1 \
                else repr(rule["max"].numerator)
            stated["max_exclusive"] = rule["max_exclusive"]
        if rule["pattern_text"] is not None:
            stated["pattern"] = rule["pattern_text"]
        return False, {**first, "stated": stated,
                       "column_violations":
                           columns[first["column"]]["violations"],
                       **evidence}, stats
    for col, rule in rules.items():
        limit = rule["max_null_fraction"]
        if limit is not None and rows and Fraction(
                columns[col]["nulls"], len(rows)) > limit:
            return False, {
                "reason": "null fraction is above the stated "
                          "maximum (the column is going missing "
                          "more often than the contract allows)",
                "column": col,
                "nulls": columns[col]["nulls"],
                "null_fraction": repr(float(Fraction(
                    columns[col]["nulls"], len(rows)))),
                "max_null_fraction": repr(float(limit)),
                **evidence}, stats
    return True, None, stats


def domain_ok(rows, spec, allow_empty=False):
    """Predicate form: (True, None) when every value sits in its
    stated domain, else (False, counterexample) naming the
    first violating row and column, the stated rule, and how
    many violations the batch carries in all.

    ``spec`` maps a column name to a rule dict stating any of:
    ``allowed`` (the sequence of values the column may carry,
    compared by repr, so 1, True, 1.0, and "1" are four
    different values), ``min`` and ``max`` (numeric bounds,
    included unless ``min_exclusive`` or ``max_exclusive`` is
    stated, compared in exact rational arithmetic), and
    ``pattern`` (a regular expression the whole string value
    must match). Rules combine: allowed values must also sit
    inside a stated range or match a stated pattern, and a spec
    whose allowed values break its own rule raises ValueError,
    as do an empty range, a pattern beside a numeric range, and
    unknown rule keys. A bool, string, NaN, or infinity in a
    ranged column fails with the row named instead of being
    skipped.

    Nulls fail unless the rule states ``allow_null=True``; with
    ``max_null_fraction`` stated as well, nulls may appear but
    in at most that fraction of rows, boundary included,
    compared exactly, so a column quietly going missing fails
    before it is mostly gone. A missing column fails however
    the values look. An empty batch fails as no evidence unless
    ``allow_empty=True`` states that empty is legitimate here.
    A value inside its domain is not thereby correct: two
    in-range columns can be swapped and both pass, which is
    what the other contracts are for."""
    rules = _validate_domain_spec(spec, allow_empty)
    ok, counterexample, _ = _domain_verdict(rows, rules,
                                            allow_empty)
    return ok, counterexample


def domain_contract(spec, allow_empty=False, name="domain"):
    """Contract for fn(rows, ...) -> rows, where every output
    value must sit in its stated domain: a publish step whose
    percentages stay within 0 and 100, whose status column
    carries only the states downstream handles, whose codes
    match their stated shape. The spec is snapshotted when the
    contract is built, so later mutation cannot rewrite it,
    and a self-contradicting spec raises ValueError there
    instead of failing every check later. The input batch must
    be dict rows carrying the stated columns; that
    precondition is what lets check() shrink a counterexample
    without shrinking it into a malformed batch that fails for
    the wrong reason. Domain alone accepts an output that
    drops the violating rows, or clamps every value into
    range, so pair it with a conservation statement about the
    input when the function is supposed to pass rows through;
    the worked example does exactly that."""
    rules = _validate_domain_spec(spec, allow_empty)
    spec_snapshot = copy.deepcopy(spec)
    cols = list(rules)

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        return all(isinstance(row, dict)
                   and all(col in row for col in cols)
                   for row in rows)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        ok, _, _ = _domain_verdict(
            result,
            _validate_domain_spec(spec_snapshot, allow_empty),
            allow_empty)
        return ok

    return Contract(requires=requires, ensures=ensures, name=name)


def check_domain(rows, spec, allow_empty=False) -> Report:
    """Exact domain check over rows you already have. The notes
    carry the per-column violation and null counts, so a column
    drifting toward its null bound is visible before it
    crosses. Verdict TESTED is exact over these rows and silent
    about the next batch, same as the other direct checkers."""
    rules = _validate_domain_spec(spec, allow_empty)
    rows = list(rows)
    ok, counterexample, stats = _domain_verdict(rows, rules,
                                                allow_empty)
    report = _direct_report(
        "check_domain", ok, counterexample, len(rows),
        "exact over the rows given; a value inside its domain "
        "is not thereby correct (two in-range columns can be "
        "swapped), and future rows are not covered")
    if stats is not None:
        per_column = ", ".join(
            f"{col}: violations={entry['violations']} "
            f"nulls={entry['nulls']}"
            for col, entry in stats["columns"].items())
        report.notes.append(
            f"domain: rows={stats['rows']} {per_column}")
    return report


# --- ordering ---------------------------------------------------------
# The failure a per-column check cannot see: every value sits in
# its own domain, the schema is perfect, and the row still
# describes an impossible sequence. Delivered before shipped, a
# payment recorded before the order was created because one
# source wrote local time and another wrote UTC, p90 below p50
# after a repair step sorted the wrong pair, an interval whose
# end precedes its start. Durations computed from such a row
# come out negative, labels built on stage order come out
# wrong, and nothing downstream says why. So the contract
# states the chain itself: these columns, in this order, on
# every row. Strictness, whether a stage may be missing yet,
# and the largest gap allowed between neighbouring stages are
# part of the statement, because an order lifecycle, a
# quantile triple, and a booking interval do not mean the same
# thing by in order. Ordered is not thereby correct, since
# every timestamp in a chain can be shifted together and stay
# ordered, and the report note says so.

_ORDERING_CHAIN_KEYS = frozenset({
    "columns", "strict", "allow_null", "max_gap",
})


def _validate_ordering_chains(chains, allow_empty):
    """Normalized chains, or ValueError. A chain that
    contradicts itself (one column, a repeated column, strict
    beside a zero largest gap) is a mistake in the contract,
    and it raises here instead of failing every batch."""
    if not isinstance(allow_empty, bool):
        raise ValueError(
            f"allow_empty must be True or False, "
            f"got {allow_empty!r}")
    # Shorthands: one chain stated directly, as a sequence of
    # column names or as one chain dict.
    if isinstance(chains, dict):
        chains = [chains]
    elif isinstance(chains, (list, tuple)) and chains and all(
            isinstance(col, str) for col in chains):
        chains = [list(chains)]
    if isinstance(chains, (str, bytes)) \
            or not hasattr(chains, "__iter__"):
        raise ValueError(
            "chains must be a sequence of chains, each a "
            "sequence of column names or a dict stating "
            "columns and options")
    raw_chains = list(chains)
    if not raw_chains:
        raise ValueError(
            "chains must state at least one chain; an empty "
            "statement orders nothing")
    normalized = []
    seen = set()
    for raw in raw_chains:
        options = {}
        if isinstance(raw, dict):
            unknown = sorted(set(raw) - _ORDERING_CHAIN_KEYS)
            if unknown:
                raise ValueError(
                    f"ordering chain states unknown keys "
                    f"{unknown}; stated keys are "
                    f"{sorted(_ORDERING_CHAIN_KEYS)}")
            if "columns" not in raw:
                raise ValueError(
                    "ordering chain dict must state its "
                    "columns")
            columns = raw["columns"]
            options = {key: raw[key] for key in raw
                       if key != "columns"}
        else:
            columns = raw
        if isinstance(columns, (str, bytes, dict)) \
                or not hasattr(columns, "__iter__"):
            raise ValueError(
                "chain columns must be a sequence of column "
                f"names, got {columns!r}")
        columns = list(columns)
        if len(columns) < 2:
            raise ValueError(
                "an ordering chain needs at least two "
                f"columns, got {columns!r}")
        for col in columns:
            if not isinstance(col, str) or not col:
                raise ValueError(
                    "chain column names must be non-empty "
                    f"strings, got {col!r}")
        if len(set(columns)) != len(columns):
            raise ValueError(
                f"chain columns must not repeat, got {columns!r}")
        if tuple(columns) in seen:
            raise ValueError(
                f"chain {columns!r} is stated twice")
        seen.add(tuple(columns))
        for flag in ("strict", "allow_null"):
            if flag in options and not isinstance(
                    options[flag], bool):
                raise ValueError(
                    f"{flag} for chain {columns!r} must be "
                    f"True or False, got {options[flag]!r}")
        max_gap = options.get("max_gap")
        if "max_gap" in options:
            _validate_duration(
                f"max_gap for chain {columns!r}", max_gap)
            if options.get("strict"):
                try:
                    zero = max_gap == max_gap * 0
                except TypeError:
                    zero = False
                if zero:
                    raise ValueError(
                        f"chain {columns!r} is strict beside a "
                        "zero max_gap; no gap can be both "
                        "positive and at most zero")
        normalized.append({
            "columns": columns,
            "strict": bool(options.get("strict")),
            "allow_null": bool(options.get("allow_null")),
            "max_gap": max_gap,
        })
    return normalized


def _ordering_value(value):
    """(normalized value, problem). Numbers normalize to exact
    Fractions and dates and datetimes stay as they are, so a
    gap is exact arithmetic in the units of the values. A
    bool, a string, NaN, and infinity are not orderable here:
    a timestamp cast to text upstream is a bug to name, not a
    value to sort lexicographically and bless."""
    if isinstance(value, date):
        return value, None
    number = _as_fraction(value)
    if number is not None:
        return number, None
    return None, ("value is not orderable here (a bool, string, "
                  "NaN, or infinity in an ordered column is a "
                  "bug, not a value to skip; parse text "
                  "timestamps before stating the chain)")


def _ordering_scan(rows, chains):
    """(per-chain stats, first malformed counterexample).
    Every row is scanned even after a violation, so the
    counts in a counterexample describe the whole batch, and
    a malformed row anywhere is reported before any ordering
    violation, matching the other checkers: shape first, then
    values."""
    stats = [{
        "columns": chain["columns"],
        "comparisons": 0,
        "nulls": 0,
        "violations": 0,
        "first_violation": None,
        "smallest_gap": None,
        "largest_gap": None,
        "gaps_comparable": True,
    } for chain in chains]
    malformed = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            if malformed is None:
                malformed = {"reason": "row is not a dict",
                             "row": i}
            continue
        for chain, entry in zip(chains, stats):
            columns = chain["columns"]
            missing = [col for col in columns if col not in row]
            if missing:
                if malformed is None:
                    malformed = {"reason": "missing column",
                                 "row": i,
                                 "column": missing[0]}
                continue

            def violate(counterexample, entry=entry):
                entry["violations"] += 1
                if entry["first_violation"] is None:
                    entry["first_violation"] = counterexample

            previous = None  # (column, raw value, normalized)
            for col in columns:
                value = row[col]
                if value is None:
                    entry["nulls"] += 1
                    if chain["allow_null"]:
                        # A stage not reached yet. The stages
                        # around it still compare, so delivered
                        # before created fails even with shipped
                        # missing; whether the missing stage
                        # itself is a problem is a completeness
                        # statement, not an ordering one.
                        continue
                    violate({
                        "reason": "null value in an ordered "
                                  "chain that allows none "
                                  "(state allow_null=True for "
                                  "a stage that may not have "
                                  "happened yet)",
                        "row": i, "chain": list(columns),
                        "column": col, "value": repr(value)})
                    previous = None
                    continue
                normalized, problem = _ordering_value(value)
                if problem is not None:
                    violate({
                        "reason": problem,
                        "row": i, "chain": list(columns),
                        "column": col, "value": repr(value)})
                    previous = None
                    continue
                if previous is not None:
                    prev_col, prev_value, prev_normalized = previous
                    entry["comparisons"] += 1
                    try:
                        gap = normalized - prev_normalized
                    except TypeError:
                        violate({
                            "reason": "values in the chain "
                                      "cannot be compared "
                                      "(mixed kinds, such as a "
                                      "number beside a "
                                      "datetime, or aware beside "
                                      "naive datetimes)",
                            "row": i, "chain": list(columns),
                            "earlier_column": prev_col,
                            "later_column": col,
                            "earlier_value": repr(prev_value),
                            "later_value": repr(value)})
                        previous = (col, value, normalized)
                        continue
                    if entry["gaps_comparable"]:
                        try:
                            if entry["smallest_gap"] is None or \
                                    gap < entry["smallest_gap"]:
                                entry["smallest_gap"] = gap
                            if entry["largest_gap"] is None or \
                                    gap > entry["largest_gap"]:
                                entry["largest_gap"] = gap
                        except TypeError:
                            # Gaps of different kinds across rows
                            # have no smallest or largest; say
                            # so instead of picking one kind.
                            entry["smallest_gap"] = None
                            entry["largest_gap"] = None
                            entry["gaps_comparable"] = False
                    zero = gap == gap * 0
                    stated = {"strict": chain["strict"]}
                    if chain["max_gap"] is not None:
                        stated["max_gap"] = repr(chain["max_gap"])
                    base = {
                        "row": i, "chain": list(columns),
                        "earlier_column": prev_col,
                        "later_column": col,
                        "earlier_value": repr(prev_value),
                        "later_value": repr(value),
                        "gap": (str(gap)
                                if isinstance(gap, Fraction)
                                else repr(gap)),
                        "stated": stated,
                    }
                    if gap < gap * 0:
                        violate({
                            "reason": "later column is before "
                                      "the earlier column (the "
                                      "row describes an "
                                      "impossible sequence)",
                            **base})
                    elif chain["strict"] and zero:
                        violate({
                            "reason": "later column equals the "
                                      "earlier column in a "
                                      "strict chain",
                            **base})
                    elif chain["max_gap"] is not None:
                        exceeds = _exceeds(gap, chain["max_gap"])
                        if exceeds is None:
                            violate({
                                "reason": "gap cannot be "
                                          "compared with the "
                                          "stated max_gap "
                                          "(state max_gap in "
                                          "the units of the "
                                          "values: a number for "
                                          "numeric columns, a "
                                          "timedelta for "
                                          "datetimes)",
                                **base})
                        elif exceeds:
                            violate({
                                "reason": "gap is above the "
                                          "stated max_gap (the "
                                          "stages are further "
                                          "apart than the "
                                          "contract allows)",
                                **base})
                previous = (col, value, normalized)
    return stats, malformed


def _ordering_stats(rows, stats):
    return {
        "rows": len(rows),
        "chains": [{
            "columns": list(entry["columns"]),
            "comparisons": entry["comparisons"],
            "nulls": entry["nulls"],
            "violations": entry["violations"],
            "first_violation_row": (
                None if entry["first_violation"] is None
                else entry["first_violation"]["row"]),
            "smallest_gap": entry["smallest_gap"],
            "largest_gap": entry["largest_gap"],
            "gaps_comparable": entry["gaps_comparable"],
        } for entry in stats],
    }


def ordering_stats(rows, chains):
    """Exact ordering arithmetic over rows of dicts, computed
    without a verdict: per stated chain the comparisons made,
    the nulls seen, the violation count with the first
    violating row, and the smallest and largest gaps between
    neighbouring stages (exact Fractions for numeric columns,
    timedeltas for datetimes), so a gap approaching its stated
    bound is visible before it crosses. When gaps of different
    kinds appear across rows they have no smallest or largest,
    both read None, and ``gaps_comparable`` is False. Raises
    ValueError for a bad chain statement or malformed rows;
    use ``ordering_ok`` when malformed rows should be a
    FAILED verdict instead."""
    normalized = _validate_ordering_chains(chains, False)
    rows = list(rows)
    stats, malformed = _ordering_scan(rows, normalized)
    if malformed is not None:
        raise ValueError(
            f"{malformed['reason']} at row {malformed['row']}")
    return _ordering_stats(rows, stats)


def _ordering_verdict(rows, chains, allow_empty):
    """(ok, counterexample, stats). Shared by the predicate,
    the direct checker, and the contract factory so all three
    mean exactly the same thing by ordered."""
    rows = list(rows)
    stats, malformed = _ordering_scan(rows, chains)
    if malformed is not None:
        return False, malformed, None
    summary = _ordering_stats(rows, stats)
    violations = sum(entry["violations"] for entry in stats)
    evidence = {"rows": len(rows), "chains": len(chains),
                "violations": violations}
    if not rows and not allow_empty:
        return False, {
            "reason": "no rows: an empty batch carries no "
                      "evidence that rows come out in order "
                      "(state allow_empty=True when an empty "
                      "batch is legitimate)",
            **evidence}, summary
    first = None
    for entry in stats:
        candidate = entry["first_violation"]
        if candidate is not None and (
                first is None or candidate["row"] < first["row"]):
            first = candidate
    if first is not None:
        chain_violations = next(
            entry["violations"] for entry in stats
            if entry["columns"] == first["chain"])
        return False, {**first,
                       "chain_violations": chain_violations,
                       **evidence}, summary
    return True, None, summary


def ordering_ok(rows, chains, allow_empty=False):
    """Predicate form: (True, None) when every stated chain
    comes out in order on every row, else (False,
    counterexample) naming the first violating row, the chain,
    and the two columns that part, with the whole batch
    violation count.

    ``chains`` is a sequence of chains. A chain is a sequence
    of column names that must be nondecreasing on every row,
    or a dict stating ``columns`` plus any of: ``strict``
    (each stage strictly after the one before, so equal
    neighbours fail), ``allow_null`` (a stage may be missing
    yet; the stages around a null still compare, so delivered
    before created fails even with shipped missing), and
    ``max_gap`` (the largest gap allowed between neighbouring
    stages, boundary included, in the units of the values: a
    number for numeric columns, a timedelta for datetimes).
    One chain may be stated directly, as a sequence of column
    names or one dict. A chain that contradicts itself, such
    as a repeated column or strict beside a zero max_gap,
    raises ValueError instead of failing every batch.

    Values are numbers (compared in exact rational
    arithmetic, so a gap stated as 0.3 means the exact binary
    value of 0.3) or dates and datetimes. A bool, string,
    NaN, or infinity fails with the row named instead of
    being skipped or sorted as text, values of mixed kinds
    fail as incomparable, and a missing column fails however
    the values look. An empty batch fails as no evidence
    unless ``allow_empty=True`` states that empty is
    legitimate here. Ordered is not thereby correct: every
    timestamp in a chain can be shifted together, by a
    timezone error say, and stay ordered, and a null stage
    passing says nothing about whether that stage should
    have happened by now."""
    normalized = _validate_ordering_chains(chains, allow_empty)
    ok, counterexample, _ = _ordering_verdict(
        rows, normalized, allow_empty)
    return ok, counterexample


def ordering_contract(chains, allow_empty=False, name="ordering"):
    """Contract for fn(rows, ...) -> rows, where every output
    row must carry its stated chains in order: a publish step
    whose lifecycle timestamps run created, paid, shipped,
    delivered, whose quantile columns come out p10, p50, p90,
    whose intervals end after they start. The chain statement
    is snapshotted when the contract is built, so later
    mutation cannot rewrite it, and a self-contradicting
    statement raises ValueError there instead of failing
    every check later. The input batch must be dict rows
    carrying the stated columns; that precondition is what
    lets check() shrink a counterexample without shrinking it
    into a malformed batch that fails for the wrong reason.
    Ordering alone accepts an output that drops the violating
    rows, or sorts each row's stages into order and destroys
    which stage was which, so pair it with a conservation
    statement about the input when the function is supposed
    to pass rows through; the worked example does exactly
    that."""
    normalized = _validate_ordering_chains(chains, allow_empty)
    chains_snapshot = copy.deepcopy(chains)
    cols = sorted({col for chain in normalized
                   for col in chain["columns"]})

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        return all(isinstance(row, dict)
                   and all(col in row for col in cols)
                   for row in rows)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        ok, _, _ = _ordering_verdict(
            result,
            _validate_ordering_chains(chains_snapshot,
                                      allow_empty),
            allow_empty)
        return ok

    return Contract(requires=requires, ensures=ensures, name=name)


def check_ordering(rows, chains, allow_empty=False) -> Report:
    """Exact ordering check over rows you already have. The
    notes carry the per-chain comparison, null, and violation
    counts, so a chain collecting null stages is visible
    before it breaks. Verdict TESTED is exact over these rows
    and silent about the next batch, same as the other direct
    checkers."""
    normalized = _validate_ordering_chains(chains, allow_empty)
    rows = list(rows)
    ok, counterexample, summary = _ordering_verdict(
        rows, normalized, allow_empty)
    report = _direct_report(
        "check_ordering", ok, counterexample, len(rows),
        "exact over the rows given; ordered is not thereby "
        "correct (every timestamp in a chain can be shifted "
        "together and stay ordered, and a null stage passing "
        "says nothing about whether it should have happened "
        "by now), and future rows are not covered")
    if summary is not None:
        per_chain = ", ".join(
            f"{' <= '.join(entry['columns'])}: "
            f"comparisons={entry['comparisons']} "
            f"nulls={entry['nulls']} "
            f"violations={entry['violations']}"
            for entry in summary["chains"])
        report.notes.append(
            f"ordering: rows={summary['rows']} {per_chain}")
    return report


# --- cross-field implication ------------------------------------------
# The failure per-column checks cannot see and ordering does not
# state: every value sits in its own domain, every timestamp is
# in order, and the row still contradicts itself. Status says
# delivered and delivered_at is null. A refund larger than the
# amount paid. A discount with no coupon behind it. A cancelled
# order that shipped anyway. Each column passes alone; the
# combination is impossible, and downstream code that trusts
# the status, or sums the refund, is wrong without a word. So
# the contract states the implication itself: when these
# columns look like this, those columns must look like that.
# The converse is not implied and is not checked: delivered_at
# present does not make a row delivered unless a rule says so.
# A rule that never triggers on a batch passes with triggered=0
# in the stats, because a batch with no delivered orders is
# legitimate, but it carries no evidence the rule holds, and
# the report note names it instead of letting it hide.

_IMPLICATION_RULE_KEYS = frozenset({"name", "when", "then"})
_IMPLICATION_CONDITION_KEYS = frozenset({
    "equals", "in", "not_in", "is_null", "min", "max",
    "min_exclusive", "max_exclusive", "pattern",
    "equals_column", "not_equals_column", "gt_column",
    "gte_column", "lt_column", "lte_column",
})
_IMPLICATION_COLUMN_KEYS = (
    "equals_column", "not_equals_column", "gt_column",
    "gte_column", "lt_column", "lte_column",
)


def _implication_bound(column, cond, key):
    bound = _as_fraction(cond[key])
    if bound is None:
        raise ValueError(
            f"{key} for column {column!r} must be a finite "
            f"number, got {cond[key]!r}")
    return bound


def _validate_implication_condition(column, cond, side):
    """Normalized condition, or ValueError. A condition that can
    never hold (an equals outside its own range, is_null beside
    a pattern) is a mistake in the contract, and it raises here
    instead of making a when side that never triggers or a then
    side that always fails."""
    where = f"{side} condition for column {column!r}"
    if not isinstance(cond, dict) or not cond:
        raise ValueError(
            f"{where} must be a non-empty dict stating what "
            f"the column must look like, got {cond!r}")
    unknown = sorted(set(cond) - _IMPLICATION_CONDITION_KEYS)
    if unknown:
        raise ValueError(
            f"{where} states unknown keys {unknown}; stated "
            f"keys are {sorted(_IMPLICATION_CONDITION_KEYS)}")
    normalized = dict(cond)
    for flag, bound_key in (("min_exclusive", "min"),
                            ("max_exclusive", "max")):
        if flag in cond:
            if not isinstance(cond[flag], bool):
                raise ValueError(
                    f"{flag} in {where} must be True or False, "
                    f"got {cond[flag]!r}")
            if bound_key not in cond:
                raise ValueError(
                    f"{flag} in {where} states no {bound_key} "
                    "to make exclusive")
    if "is_null" in cond and not isinstance(cond["is_null"], bool):
        raise ValueError(
            f"is_null in {where} must be True or False, "
            f"got {cond['is_null']!r}")
    for key in _IMPLICATION_COLUMN_KEYS:
        if key in cond:
            other = cond[key]
            if not isinstance(other, str) or not other:
                raise ValueError(
                    f"{key} in {where} must name another "
                    f"column, got {other!r}")
            if other == column:
                raise ValueError(
                    f"{key} in {where} names the column "
                    "itself; a column always equals itself and "
                    "never exceeds itself, so the condition "
                    "states nothing")
    for key in ("in", "not_in"):
        if key in cond:
            values = cond[key]
            if isinstance(values, (str, bytes, dict)) \
                    or not hasattr(values, "__iter__"):
                raise ValueError(
                    f"{key} in {where} must be a sequence of "
                    f"values, got {values!r}")
            values = list(values)
            if not values:
                raise ValueError(
                    f"{key} in {where} is empty; an empty set "
                    "states nothing")
            if len({repr(v) for v in values}) != len(values):
                raise ValueError(
                    f"{key} in {where} repeats a value: "
                    f"{values!r}")
            normalized[key] = values
    if "in" in normalized and "not_in" in normalized:
        overlap = {repr(v) for v in normalized["in"]} & {
            repr(v) for v in normalized["not_in"]}
        if overlap:
            raise ValueError(
                f"{where} both allows and forbids "
                f"{sorted(overlap)}")
    if "min" in cond:
        normalized["min"] = _implication_bound(column, cond, "min")
    if "max" in cond:
        normalized["max"] = _implication_bound(column, cond, "max")
    if "min" in normalized and "max" in normalized:
        if normalized["min"] > normalized["max"]:
            raise ValueError(
                f"{where} states min above max; no value can "
                "hold it")
        if normalized["min"] == normalized["max"] and (
                cond.get("min_exclusive")
                or cond.get("max_exclusive")):
            raise ValueError(
                f"{where} states one value and then excludes "
                "it; no value can hold it")
    if "pattern" in cond:
        if not isinstance(cond["pattern"], str) \
                or not cond["pattern"]:
            raise ValueError(
                f"pattern in {where} must be a non-empty "
                f"regular expression, got {cond['pattern']!r}")
        try:
            re.compile(cond["pattern"])
        except re.error as error:
            raise ValueError(
                f"pattern in {where} does not compile: "
                f"{error}") from error
        if "min" in cond or "max" in cond:
            raise ValueError(
                f"{where} states a pattern beside a numeric "
                "range; a value cannot be both text matching "
                "a pattern and a number in a range here")

    def value_can_hold(value):
        if cond.get("is_null") is True and value is not None:
            return False
        if cond.get("is_null") is False and value is None:
            return False
        if "min" in normalized or "max" in normalized:
            number = _as_fraction(value)
            if number is None:
                return False
            if "min" in normalized and (
                    number < normalized["min"] or (
                        cond.get("min_exclusive")
                        and number == normalized["min"])):
                return False
            if "max" in normalized and (
                    number > normalized["max"] or (
                        cond.get("max_exclusive")
                        and number == normalized["max"])):
                return False
        if "pattern" in cond and not (
                isinstance(value, str)
                and re.fullmatch(cond["pattern"], value)):
            return False
        return True

    if cond.get("is_null") is True:
        beside = [key for key in cond if key not in (
            "is_null", "equals", "in", "not_in")]
        if beside:
            raise ValueError(
                f"{where} states is_null beside {beside}; a "
                "null has no range, pattern, or comparison "
                "to hold")
    if "equals" in cond:
        value = cond["equals"]
        if not value_can_hold(value):
            raise ValueError(
                f"{where} states equals {value!r} beside "
                "conditions that value cannot hold")
        if "in" in normalized and repr(value) not in {
                repr(v) for v in normalized["in"]}:
            raise ValueError(
                f"{where} states equals {value!r} outside "
                "its own in set")
        if "not_in" in normalized and repr(value) in {
                repr(v) for v in normalized["not_in"]}:
            raise ValueError(
                f"{where} states equals {value!r} inside "
                "its own not_in set")
    if "in" in normalized:
        impossible = [v for v in normalized["in"]
                      if not value_can_hold(v)]
        if impossible:
            raise ValueError(
                f"{where} allows values its other conditions "
                f"exclude: {impossible!r}")
    return normalized


def _validate_implication_rules(rules, allow_empty):
    """Normalized rules, or ValueError."""
    if not isinstance(allow_empty, bool):
        raise ValueError(
            f"allow_empty must be True or False, "
            f"got {allow_empty!r}")
    if isinstance(rules, dict):
        rules = [rules]
    if isinstance(rules, (str, bytes)) \
            or not hasattr(rules, "__iter__"):
        raise ValueError(
            "rules must be a sequence of rule dicts, each "
            "stating when and then conditions")
    raw_rules = list(rules)
    if not raw_rules:
        raise ValueError(
            "rules must state at least one rule; an empty "
            "statement implies nothing")
    normalized = []
    seen_names = set()
    seen_rules = set()
    for index, raw in enumerate(raw_rules):
        if not isinstance(raw, dict):
            raise ValueError(
                f"rule {index} must be a dict stating when "
                f"and then, got {raw!r}")
        unknown = sorted(set(raw) - _IMPLICATION_RULE_KEYS)
        if unknown:
            raise ValueError(
                f"rule {index} states unknown keys {unknown}; "
                f"stated keys are "
                f"{sorted(_IMPLICATION_RULE_KEYS)}")
        for side in ("when", "then"):
            if side not in raw:
                raise ValueError(
                    f"rule {index} states no {side} side")
            if not isinstance(raw[side], dict) or not raw[side]:
                raise ValueError(
                    f"rule {index} {side} side must be a "
                    "non-empty dict of column to condition")
        name = raw.get("name")
        if name is not None:
            if not isinstance(name, str) or not name:
                raise ValueError(
                    f"rule {index} name must be a non-empty "
                    f"string, got {name!r}")
            if name in seen_names:
                raise ValueError(
                    f"rule name {name!r} is stated twice")
            seen_names.add(name)
        sides = {}
        for side in ("when", "then"):
            conditions = {}
            for column, cond in raw[side].items():
                if not isinstance(column, str) or not column:
                    raise ValueError(
                        f"rule {index} {side} column names "
                        f"must be non-empty strings, "
                        f"got {column!r}")
                conditions[column] = \
                    _validate_implication_condition(
                        column, cond, side)
            sides[side] = conditions
        if all(column in sides["when"]
               and repr(sides["when"][column]) == repr(cond)
               for column, cond in sides["then"].items()):
            raise ValueError(
                f"rule {index} then side only restates its "
                "when side; it implies nothing and would pass "
                "on every batch")
        fingerprint = repr((sides["when"], sides["then"]))
        if fingerprint in seen_rules:
            raise ValueError(f"rule {index} is stated twice")
        seen_rules.add(fingerprint)
        normalized.append({"name": name, "when": sides["when"],
                           "then": sides["then"]})
    return normalized


def _implication_columns(rules):
    columns = set()
    for rule in rules:
        for side in ("when", "then"):
            for column, cond in rule[side].items():
                columns.add(column)
                for key in _IMPLICATION_COLUMN_KEYS:
                    if key in cond:
                        columns.add(cond[key])
    return sorted(columns)


def _implication_condition_holds(row, column, cond):
    value = row[column]
    if "equals" in cond and repr(value) != repr(cond["equals"]):
        return False
    if "in" in cond and repr(value) not in {
            repr(v) for v in cond["in"]}:
        return False
    if "not_in" in cond and repr(value) in {
            repr(v) for v in cond["not_in"]}:
        return False
    if "is_null" in cond and (value is None) != cond["is_null"]:
        return False
    if "min" in cond or "max" in cond:
        number = _as_fraction(value)
        if number is None:
            return False
        if "min" in cond and (number < cond["min"] or (
                cond.get("min_exclusive")
                and number == cond["min"])):
            return False
        if "max" in cond and (number > cond["max"] or (
                cond.get("max_exclusive")
                and number == cond["max"])):
            return False
    if "pattern" in cond and not (
            isinstance(value, str)
            and re.fullmatch(cond["pattern"], value)):
        return False
    for key in _IMPLICATION_COLUMN_KEYS:
        if key not in cond:
            continue
        other = row[cond[key]]
        if key == "equals_column":
            if repr(value) != repr(other):
                return False
            continue
        if key == "not_equals_column":
            if repr(value) == repr(other):
                return False
            continue
        if value is None or other is None:
            return False
        left, left_problem = _ordering_value(value)
        right, right_problem = _ordering_value(other)
        if left_problem is not None or right_problem is not None:
            return False
        try:
            holds = {
                "gt_column": left > right,
                "gte_column": left >= right,
                "lt_column": left < right,
                "lte_column": left <= right,
            }[key]
        except TypeError:
            return False
        if not holds:
            return False
    return True


def _implication_stated(cond):
    stated = {}
    for key, value in cond.items():
        if key in ("in", "not_in"):
            stated[key] = [repr(v) for v in value]
        elif key in ("min", "max"):
            stated[key] = str(value)
        elif key in _IMPLICATION_COLUMN_KEYS \
                or key in ("is_null", "min_exclusive",
                           "max_exclusive", "pattern"):
            stated[key] = value
        else:
            stated[key] = repr(value)
    return stated


def _implication_scan(rows, rules):
    """(per-rule stats, first malformed counterexample). Every
    row is scanned even after a violation, so the counts in a
    counterexample describe the whole batch, and a malformed
    row anywhere is reported before any violation, matching
    the other checkers: shape first, then values."""
    columns = _implication_columns(rules)
    stats = [{
        "name": rule["name"],
        "index": index,
        "triggered": 0,
        "satisfied": 0,
        "violations": 0,
        "first_violation": None,
    } for index, rule in enumerate(rules)]
    malformed = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            if malformed is None:
                malformed = {"reason": "row is not a dict",
                             "row": i}
            continue
        missing = [col for col in columns if col not in row]
        if missing:
            if malformed is None:
                malformed = {"reason": "missing column",
                             "row": i, "column": missing[0]}
            continue
        for rule, entry in zip(rules, stats):
            if not all(_implication_condition_holds(
                    row, column, cond)
                    for column, cond in rule["when"].items()):
                continue
            entry["triggered"] += 1
            failed = []
            for column, cond in rule["then"].items():
                if _implication_condition_holds(row, column, cond):
                    continue
                failure = {
                    "column": column,
                    "value": repr(row[column]),
                    "stated": _implication_stated(cond),
                }
                for key in _IMPLICATION_COLUMN_KEYS:
                    if key in cond:
                        failure["other_column"] = cond[key]
                        failure["other_value"] = repr(
                            row[cond[key]])
                failed.append(failure)
            if failed:
                entry["violations"] += 1
                if entry["first_violation"] is None:
                    entry["first_violation"] = {
                        "reason": "row triggers the rule but "
                                  "breaks its then side (the "
                                  "row contradicts itself)",
                        "row": i,
                        "rule": rule["name"],
                        "rule_index": entry["index"],
                        "when": {column: repr(row[column])
                                 for column in rule["when"]},
                        "failed": failed,
                    }
            else:
                entry["satisfied"] += 1
    return stats, malformed


def _implication_stats(rows, stats):
    return {
        "rows": len(rows),
        "rules": [{
            "name": entry["name"],
            "index": entry["index"],
            "triggered": entry["triggered"],
            "satisfied": entry["satisfied"],
            "violations": entry["violations"],
            "first_violation_row": (
                None if entry["first_violation"] is None
                else entry["first_violation"]["row"]),
            "trigger_fraction": (
                None if not rows else
                Fraction(entry["triggered"], len(rows))),
        } for entry in stats],
    }


def implication_stats(rows, rules):
    """Exact implication arithmetic over rows of dicts, computed
    without a verdict: per stated rule how many rows triggered
    it, how many of those satisfied the then side, how many
    violated it with the first violating row, and the exact
    fraction of rows that triggered it, so a rule collecting
    no triggers, and therefore carrying no evidence, is
    visible before it is trusted. Raises ValueError for a bad
    rule statement or malformed rows; use ``implication_ok``
    when malformed rows should be a FAILED verdict instead."""
    normalized = _validate_implication_rules(rules, False)
    rows = list(rows)
    stats, malformed = _implication_scan(rows, normalized)
    if malformed is not None:
        raise ValueError(
            f"{malformed['reason']} at row {malformed['row']}")
    return _implication_stats(rows, stats)


def _implication_verdict(rows, rules, allow_empty):
    """(ok, counterexample, stats). Shared by the predicate,
    the direct checker, and the contract factory so all three
    mean exactly the same thing by implied."""
    rows = list(rows)
    stats, malformed = _implication_scan(rows, rules)
    if malformed is not None:
        return False, malformed, None
    summary = _implication_stats(rows, stats)
    violations = sum(entry["violations"] for entry in stats)
    evidence = {"rows": len(rows), "rules": len(rules),
                "violations": violations}
    if not rows and not allow_empty:
        return False, {
            "reason": "no rows: an empty batch carries no "
                      "evidence that the implications hold "
                      "(state allow_empty=True when an empty "
                      "batch is legitimate)",
            **evidence}, summary
    first = None
    for entry in stats:
        candidate = entry["first_violation"]
        if candidate is not None and (
                first is None or candidate["row"] < first["row"]):
            first = candidate
    if first is not None:
        rule_violations = stats[first["rule_index"]]["violations"]
        return False, {**first,
                       "rule_violations": rule_violations,
                       **evidence}, summary
    return True, None, summary


def implication_ok(rows, rules, allow_empty=False):
    """Predicate form: (True, None) when every row that
    triggers a stated rule satisfies its then side, else
    (False, counterexample) naming the first violating row,
    the rule, the when values that triggered it, and each
    then condition that failed, with the whole batch violation
    count.

    ``rules`` is a sequence of rule dicts, or one rule dict
    stated directly. A rule states ``when`` and ``then``, each
    a dict of column name to condition, and an optional
    ``name``. Every when condition must hold for the rule to
    trigger, and then every then condition must hold. A
    condition states any of: ``equals`` (compared by repr, so
    1, True, 1.0, and "1" are four different values), ``in``
    and ``not_in`` value sets, ``is_null``, ``min`` and
    ``max`` numeric bounds in exact rational arithmetic
    (included unless ``min_exclusive`` or ``max_exclusive``
    is stated; a bool, string, NaN, infinity, or null is not
    a number and does not hold a bound), ``pattern`` (a
    regular expression the whole string must match), and
    column comparisons ``equals_column``,
    ``not_equals_column``, ``gt_column``, ``gte_column``,
    ``lt_column``, and ``lte_column`` naming another column
    in the same row, so a refund no larger than the amount
    paid is one stated condition. Ordered column comparisons
    compare numbers exactly or dates and datetimes; a null,
    bool, string, NaN, or mixed kinds do not hold them.

    Delivered implies delivered_at present, a positive refund
    implies a refunded status and a refund no larger than the
    amount paid, a discount implies a coupon: combinations no
    per-column domain can state. The converse is not checked,
    since delivered_at present does not by itself make a row
    delivered. A rule that never triggers passes, because a
    batch may legitimately hold no such rows, but
    ``implication_stats`` and the check report show
    triggered=0 for it, since it carries no evidence. A rule
    that contradicts itself, such as an equals outside its
    own range, is_null beside a pattern, a repeated rule or
    name, or a then side that only restates the when side,
    raises ValueError instead of failing or passing every
    batch vacuously. A missing referenced column fails
    however the values look, and an empty batch fails as no
    evidence unless ``allow_empty=True`` states otherwise."""
    normalized = _validate_implication_rules(rules, allow_empty)
    ok, counterexample, _ = _implication_verdict(
        rows, normalized, allow_empty)
    return ok, counterexample


def implication_contract(rules, allow_empty=False,
                         name="implication"):
    """Contract for fn(rows, ...) -> rows, where every output
    row must satisfy the stated cross-field implications: a
    publish step whose delivered rows carry a delivery time,
    whose refunds never exceed what was paid, whose discounts
    name their coupon. The rule statement is snapshotted when
    the contract is built, so later mutation cannot rewrite
    it, and a self-contradicting statement raises ValueError
    there instead of failing every check later. The input
    batch must be dict rows carrying the referenced columns;
    that precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed batch
    that fails for the wrong reason. Implication alone
    accepts an output that drops the violating rows, or
    rewrites a status so the rule stops triggering, so pair
    it with a conservation statement about the input when the
    function is supposed to pass rows through; the worked
    example does exactly that."""
    normalized = _validate_implication_rules(rules, allow_empty)
    rules_snapshot = copy.deepcopy(rules)
    cols = _implication_columns(normalized)

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        return all(isinstance(row, dict)
                   and all(col in row for col in cols)
                   for row in rows)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        ok, _, _ = _implication_verdict(
            result,
            _validate_implication_rules(rules_snapshot,
                                        allow_empty),
            allow_empty)
        return ok

    return Contract(requires=requires, ensures=ensures, name=name)


def check_implication(rows, rules, allow_empty=False) -> Report:
    """Exact implication check over rows you already have. The
    notes carry the per-rule triggered, satisfied, and
    violation counts, and name any rule that never triggered,
    so a rule carrying no evidence on this batch is visible
    instead of passing quietly. Verdict TESTED is exact over
    these rows and silent about the next batch, same as the
    other direct checkers."""
    normalized = _validate_implication_rules(rules, allow_empty)
    rows = list(rows)
    ok, counterexample, summary = _implication_verdict(
        rows, normalized, allow_empty)
    report = _direct_report(
        "check_implication", ok, counterexample, len(rows),
        "exact over the rows given; only the stated direction "
        "is checked (the converse is not implied), and future "
        "rows are not covered")
    if summary is not None:
        per_rule = ", ".join(
            f"{entry['name'] or entry['index']}: "
            f"triggered={entry['triggered']} "
            f"satisfied={entry['satisfied']} "
            f"violations={entry['violations']}"
            for entry in summary["rules"])
        report.notes.append(
            f"implication: rows={summary['rows']} {per_rule}")
        untriggered = [
            str(entry["name"] or entry["index"])
            for entry in summary["rules"]
            if entry["triggered"] == 0]
        if untriggered and rows:
            report.notes.append(
                "rule(s) never triggered on this batch, so "
                "they carry no evidence here: "
                + ", ".join(untriggered))
    return report


# --- intervals --------------------------------------------------------
# The failure ordering within a row cannot state: every interval
# ends after it starts, every value sits in its domain, and two
# rows still claim the same room, machine, or price period at the
# same time. A double booking, a slowly changing dimension with
# two current rows, a price table where two prices are in force
# on one day: downstream, a join against the interval table fans
# out or picks one row arbitrarily, and totals move without a
# word. The mirror failure is a gap: coverage that should be
# continuous stops for a day, and rows in the gap join to nothing
# and vanish. So the contract states the intervals themselves,
# per group: no two overlap, and when max_gap is stated, coverage
# never breaks by more than that. Whether the stated times tell
# the truth about the source system is outside what a row check
# can settle, and the report note says so.


def _validate_interval_args(start_col, end_col, group_cols,
                            max_gap, end_inclusive,
                            allow_open_end, allow_empty):
    """Normalized group columns, or ValueError. A statement that
    contradicts itself (one column as both ends, a group column
    that is also an end, closed ends beside a zero largest gap)
    raises here instead of failing every batch."""
    for label, col in (("start_col", start_col),
                       ("end_col", end_col)):
        if not isinstance(col, str) or not col:
            raise ValueError(
                f"{label} must be a column name, got {col!r}")
    if start_col == end_col:
        raise ValueError(
            f"start_col and end_col are both {start_col!r}; "
            "an interval needs two columns")
    cols = []
    if group_cols is not None:
        if isinstance(group_cols, str):
            cols = [group_cols]
        elif isinstance(group_cols, (bytes, dict)) or not hasattr(
                group_cols, "__iter__"):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        else:
            cols = list(group_cols)
        if not cols or not all(
                isinstance(col, str) and col for col in cols):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        if len(set(cols)) != len(cols):
            raise ValueError("group columns must not repeat")
        for col in cols:
            if col in (start_col, end_col):
                raise ValueError(
                    f"group column {col!r} is also an "
                    "interval end column")
    _validate_duration("max_gap", max_gap, allow_none=True)
    for label, flag in (("end_inclusive", end_inclusive),
                        ("allow_open_end", allow_open_end),
                        ("allow_empty", allow_empty)):
        if not isinstance(flag, bool):
            raise ValueError(
                f"{label} must be True or False, got {flag!r}")
    if end_inclusive and max_gap is not None:
        try:
            zero = max_gap == max_gap * 0
        except TypeError:
            zero = False
        if zero:
            raise ValueError(
                "end_inclusive beside a zero max_gap; closed "
                "intervals that touch overlap, and any later "
                "start leaves a positive gap, so no second "
                "interval in a group can pass")
    return cols


def _interval_scan(rows, start_col, end_col, cols, max_gap,
                   end_inclusive, allow_open_end):
    """(stats, first malformed counterexample). Every row is
    scanned even after a violation, so counts describe the whole
    batch, and a malformed row anywhere is reported before any
    interval violation: shape first, then values."""
    stats = {
        "rows": len(rows), "groups": 0, "intervals": 0,
        "comparisons": 0, "overlaps": 0, "gap_violations": 0,
        "open_ended": 0, "violations": 0,
        "first_violation": None, "smallest_gap": None,
        "largest_gap": None, "gaps_comparable": True,
    }
    stated = {"end_inclusive": end_inclusive,
              "allow_open_end": allow_open_end}
    if max_gap is not None:
        stated["max_gap"] = repr(max_gap)
    violations = []

    def violate(counterexample):
        violations.append(counterexample)

    groups = {}
    malformed = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            if malformed is None:
                malformed = {"reason": "row is not a dict",
                             "row": i}
            continue
        missing = [col for col in cols + [start_col, end_col]
                   if col not in row]
        if missing:
            if malformed is None:
                malformed = {"reason": "missing column",
                             "row": i, "column": missing[0]}
            continue
        group = {col: repr(row[col]) for col in cols}
        base = {"row": i, "group": group,
                "start_column": start_col,
                "end_column": end_col,
                "start": repr(row[start_col]),
                "end": repr(row[end_col]),
                "stated": dict(stated)}
        if any(isinstance(row[col], float)
               and math.isnan(row[col]) for col in cols):
            violate({
                "reason": "group value is NaN, which names "
                          "no group an interval can belong to",
                **base})
            continue
        start_raw, end_raw = row[start_col], row[end_col]
        if start_raw is None:
            violate({
                "reason": "interval start is null (an "
                          "interval that may not have started "
                          "is a completeness statement, not "
                          "an interval)",
                **base})
            continue
        start, problem = _ordering_value(start_raw)
        if problem is not None:
            violate({"reason": problem, "column": start_col,
                     "value": repr(start_raw), **base})
            continue
        open_ended = end_raw is None
        if open_ended and not allow_open_end:
            violate({
                "reason": "interval end is null (state "
                          "allow_open_end=True for a current "
                          "row with no end yet)",
                **base})
            continue
        end = None
        if not open_ended:
            end, problem = _ordering_value(end_raw)
            if problem is not None:
                violate({"reason": problem,
                         "column": end_col,
                         "value": repr(end_raw), **base})
                continue
            try:
                length = end - start
            except TypeError:
                violate({
                    "reason": "interval ends cannot be "
                              "compared (mixed kinds, such "
                              "as a number beside a datetime, "
                              "or aware beside naive "
                              "datetimes)",
                    **base})
                continue
            zero = length == length * 0
            if length < length * 0 or (zero
                                       and not end_inclusive):
                violate({
                    "reason": "interval ends at or before "
                              "it starts (a half-open "
                              "interval needs end after "
                              "start; state "
                              "end_inclusive=True for a "
                              "closed interval that may be "
                              "a single point)"
                              if zero else
                              "interval ends before it "
                              "starts",
                    "length": (str(length) if isinstance(
                        length, Fraction) else repr(length)),
                    **base})
                continue
        key = tuple(repr(row[col]) for col in cols)
        groups.setdefault(key, []).append({
            "row": i, "group": group, "start": start,
            "end": end, "open": open_ended,
            "start_raw": start_raw, "end_raw": end_raw,
        })
        stats["intervals"] += 1
        if open_ended:
            stats["open_ended"] += 1
    stats["groups"] = len(groups)
    for intervals in groups.values():
        try:
            ordered = sorted(
                intervals,
                key=lambda item: (item["start"], item["row"]))
        except TypeError:
            first = min(intervals, key=lambda item: item["row"])
            violate({
                "reason": "interval starts in one group "
                          "cannot be compared (mixed kinds, "
                          "such as a number beside a "
                          "datetime, or aware beside naive "
                          "datetimes)",
                "row": first["row"], "group": first["group"],
                "start_column": start_col,
                "end_column": end_col,
                "start": repr(first["start_raw"]),
                "end": repr(first["end_raw"]),
                "stated": dict(stated)})
            continue
        # The running interval is the one reaching furthest, not
        # merely the previous row: a short interval nested in a
        # long one must not hide that the next interval still
        # sits inside the long one.
        running = None
        for item in ordered:
            if running is not None:
                stats["comparisons"] += 1
                base = {
                    "row": item["row"],
                    "other_row": running["row"],
                    "group": item["group"],
                    "start_column": start_col,
                    "end_column": end_col,
                    "start": repr(item["start_raw"]),
                    "end": repr(item["end_raw"]),
                    "other_start": repr(running["start_raw"]),
                    "other_end": repr(running["end_raw"]),
                    "stated": dict(stated),
                }
                if running["open"]:
                    stats["overlaps"] += 1
                    violate({
                        "reason": "interval starts while an "
                                  "open-ended interval in "
                                  "the same group is still "
                                  "in force (two current "
                                  "rows, or a successor "
                                  "added before the current "
                                  "row was closed)",
                        **base})
                else:
                    try:
                        gap = item["start"] - running["end"]
                    except TypeError:
                        violate({
                            "reason": "interval values in "
                                      "one group cannot be "
                                      "compared (mixed kinds, "
                                      "such as a number "
                                      "beside a datetime, or "
                                      "aware beside naive "
                                      "datetimes)",
                            **base})
                        gap = None
                    if gap is not None:
                        zero = gap == gap * 0
                        base["gap"] = (
                            str(gap) if isinstance(
                                gap, Fraction) else repr(gap))
                        if gap < gap * 0 or (
                                zero and end_inclusive):
                            stats["overlaps"] += 1
                            violate({
                                "reason": "intervals in "
                                          "the same group "
                                          "overlap (the same "
                                          "time is claimed "
                                          "twice, so a join "
                                          "against this table "
                                          "fans out or picks "
                                          "one row "
                                          "arbitrarily)"
                                          if not zero else
                                          "closed intervals "
                                          "in the same group "
                                          "share an endpoint "
                                          "(state "
                                          "end_inclusive=False "
                                          "for half-open "
                                          "intervals that may "
                                          "touch)",
                                **base})
                        else:
                            if stats["gaps_comparable"]:
                                try:
                                    if stats["smallest_gap"] \
                                            is None or gap < \
                                            stats["smallest_gap"]:
                                        stats["smallest_gap"] = gap
                                    if stats["largest_gap"] \
                                            is None or gap > \
                                            stats["largest_gap"]:
                                        stats["largest_gap"] = gap
                                except TypeError:
                                    stats["smallest_gap"] = None
                                    stats["largest_gap"] = None
                                    stats["gaps_comparable"] = False
                            if max_gap is not None:
                                exceeds = _exceeds(gap, max_gap)
                                if exceeds is None:
                                    violate({
                                        "reason": "gap cannot "
                                                  "be compared "
                                                  "with the "
                                                  "stated "
                                                  "max_gap "
                                                  "(state "
                                                  "max_gap in "
                                                  "the units "
                                                  "of the "
                                                  "values: a "
                                                  "number for "
                                                  "numeric "
                                                  "columns, a "
                                                  "timedelta "
                                                  "for "
                                                  "datetimes)",
                                        **base})
                                elif exceeds:
                                    stats["gap_violations"] += 1
                                    violate({
                                        "reason": "gap between "
                                                  "intervals "
                                                  "in the same "
                                                  "group is "
                                                  "above the "
                                                  "stated "
                                                  "max_gap "
                                                  "(coverage "
                                                  "breaks, and "
                                                  "rows in the "
                                                  "gap join to "
                                                  "nothing)",
                                        **base})
            if running is None:
                running = item
            elif item["open"] and not running["open"]:
                running = item
            elif not running["open"] and not item["open"]:
                try:
                    if item["end"] > running["end"]:
                        running = item
                except TypeError:
                    pass
    stats["violations"] = len(violations)
    if violations:
        stats["first_violation"] = min(
            enumerate(violations),
            key=lambda pair: (pair[1]["row"], pair[0]))[1]
    return stats, malformed


def interval_stats(rows, start_col, end_col, group_cols=None,
                   max_gap=None, end_inclusive=False,
                   allow_open_end=False):
    """Exact interval arithmetic over rows of dicts, computed
    without a verdict: the group and interval counts, the
    comparisons made, overlap and gap violation counts with
    the first violating row, the open-ended count, and the
    smallest and largest gaps between successive coverage in
    a group (exact Fractions for numeric columns, timedeltas
    for datetimes), so a gap approaching its stated bound is
    visible before it crosses. When gaps of different kinds
    appear they have no smallest or largest, both read None,
    and ``gaps_comparable`` is False. Raises ValueError for a
    bad interval statement or malformed rows; use
    ``interval_ok`` when malformed rows should be a FAILED
    verdict instead."""
    cols = _validate_interval_args(
        start_col, end_col, group_cols, max_gap,
        end_inclusive, allow_open_end, False)
    rows = list(rows)
    stats, malformed = _interval_scan(
        rows, start_col, end_col, cols, max_gap,
        end_inclusive, allow_open_end)
    if malformed is not None:
        raise ValueError(
            f"{malformed['reason']} at row {malformed['row']}")
    return {key: value for key, value in stats.items()
            if key != "first_violation"} | {
            "first_violation_row": (
                None if stats["first_violation"] is None
                else stats["first_violation"]["row"])}


def _interval_verdict(rows, start_col, end_col, cols, max_gap,
                      end_inclusive, allow_open_end,
                      allow_empty):
    """(ok, counterexample, stats). Shared by the predicate,
    the direct checker, and the contract factory so all three
    mean exactly the same thing by non-overlapping."""
    rows = list(rows)
    stats, malformed = _interval_scan(
        rows, start_col, end_col, cols, max_gap,
        end_inclusive, allow_open_end)
    if malformed is not None:
        return False, malformed, None
    summary = {key: value for key, value in stats.items()
               if key != "first_violation"} | {
               "first_violation_row": (
                   None if stats["first_violation"] is None
                   else stats["first_violation"]["row"])}
    evidence = {"rows": len(rows), "groups": stats["groups"],
                "intervals": stats["intervals"],
                "violations": stats["violations"]}
    if not rows and not allow_empty:
        return False, {
            "reason": "no rows: an empty batch carries no "
                      "evidence that intervals do not "
                      "overlap (state allow_empty=True when "
                      "an empty batch is legitimate)",
            **evidence}, summary
    if stats["first_violation"] is not None:
        return False, {**stats["first_violation"],
                       **evidence}, summary
    return True, None, summary


def interval_ok(rows, start_col, end_col, group_cols=None,
                max_gap=None, end_inclusive=False,
                allow_open_end=False, allow_empty=False):
    """Predicate form: (True, None) when no two intervals in
    the same group overlap and no stated coverage gap is
    exceeded, else (False, counterexample) naming the group
    and the two rows that part, with the whole batch violation
    count.

    Intervals are half-open, [start, end), by default, so one
    interval ending exactly where the next starts is coverage
    handed over, not an overlap, and an interval must end
    after it starts. ``end_inclusive=True`` states closed
    intervals instead: sharing an endpoint is an overlap, and
    a single-point interval is legitimate. ``group_cols`` is
    a column name or sequence of names naming whose intervals
    must not overlap (a room, a product, a customer); with
    none stated, the whole table is one group. Group values
    compare by repr, so 1, True, 1.0, and "1" are four
    different groups, a None group is a group like any other,
    and a NaN group value fails. ``max_gap`` states the
    largest break in coverage allowed between successive
    intervals in a group, boundary included, measured as the
    next start less the furthest end reached so far, in the
    units of the values; zero states continuous coverage.
    ``allow_open_end=True`` lets a null end mean still in
    force, the current row of a slowly changing dimension;
    any other interval in the group starting at or after it
    then overlaps it. Rows may arrive in any order; intervals
    are judged sorted by start within each group, against the
    interval reaching furthest, so a short interval nested in
    a long one cannot hide an overlap with the long one.

    Values are numbers (compared in exact rational
    arithmetic) or dates and datetimes. A null start, a bool,
    string, NaN, or infinity fails with the row named instead
    of being skipped, values of mixed kinds fail as
    incomparable, and a missing column fails however the
    values look. An empty batch fails as no evidence unless
    ``allow_empty=True`` states that empty is legitimate
    here. Non-overlapping is not thereby correct: every
    interval in a group can be shifted together and stay
    disjoint, and nothing here states that coverage begins or
    ends when it should."""
    cols = _validate_interval_args(
        start_col, end_col, group_cols, max_gap,
        end_inclusive, allow_open_end, allow_empty)
    ok, counterexample, _ = _interval_verdict(
        rows, start_col, end_col, cols, max_gap,
        end_inclusive, allow_open_end, allow_empty)
    return ok, counterexample


def interval_contract(start_col, end_col, group_cols=None,
                      max_gap=None, end_inclusive=False,
                      allow_open_end=False,
                      allow_empty=False, name="interval"):
    """Contract for fn(rows, ...) -> rows, where the output
    intervals must not overlap within each group: a publish
    step whose price periods, bookings, or dimension versions
    claim each moment at most once per group, with no coverage
    break past a stated bound. The statement is snapshotted
    when the contract is built, so later mutation cannot
    rewrite it, and a self-contradicting statement raises
    ValueError there instead of failing every check later.
    The input batch must be dict rows carrying the stated
    columns; that precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed batch
    that fails for the wrong reason. Non-overlap alone accepts
    an output that drops the overlapping rows, or closes an
    open end early to make room, so pair it with a
    conservation statement about the input when the function
    is supposed to pass rows through; the worked example does
    exactly that."""
    cols = _validate_interval_args(
        start_col, end_col, group_cols, max_gap,
        end_inclusive, allow_open_end, allow_empty)
    snapshot = copy.deepcopy(
        (start_col, end_col, group_cols, max_gap,
         end_inclusive, allow_open_end, allow_empty))
    required = cols + [start_col, end_col]

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        return all(isinstance(row, dict)
                   and all(col in row for col in required)
                   for row in rows)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        (start, end, groups, gap, inclusive, open_end,
         empty) = snapshot
        ok, _ = interval_ok(
            result, start, end, group_cols=groups,
            max_gap=gap, end_inclusive=inclusive,
            allow_open_end=open_end, allow_empty=empty)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_interval(rows, start_col, end_col, group_cols=None,
                   max_gap=None, end_inclusive=False,
                   allow_open_end=False,
                   allow_empty=False) -> Report:
    """Exact interval check over rows you already have. The
    notes carry the group, interval, comparison, overlap, gap
    violation, and open-ended counts, so coverage collecting
    open ends is visible before it breaks. Verdict TESTED is
    exact over these rows and silent about the next batch,
    same as the other direct checkers."""
    cols = _validate_interval_args(
        start_col, end_col, group_cols, max_gap,
        end_inclusive, allow_open_end, allow_empty)
    rows = list(rows)
    ok, counterexample, summary = _interval_verdict(
        rows, start_col, end_col, cols, max_gap,
        end_inclusive, allow_open_end, allow_empty)
    report = _direct_report(
        "check_interval", ok, counterexample, len(rows),
        "exact over the rows given; non-overlapping is not "
        "thereby correct (every interval in a group can be "
        "shifted together and stay disjoint, and coverage "
        "beginning or ending when it should is not stated), "
        "and future rows are not covered")
    if summary is not None:
        report.notes.append(
            f"interval: rows={summary['rows']} "
            f"groups={summary['groups']} "
            f"intervals={summary['intervals']} "
            f"comparisons={summary['comparisons']} "
            f"overlaps={summary['overlaps']} "
            f"gap_violations={summary['gap_violations']} "
            f"open_ended={summary['open_ended']} "
            f"violations={summary['violations']}")
    return report


_MONOTONIC_DIRECTIONS = ("nondecreasing", "nonincreasing")


def _validate_monotonic_args(order_col, value_cols, group_cols,
                             direction, strict, max_step,
                             allow_order_ties, allow_empty):
    """(group columns, [(value column, direction)], max steps
    by column), or ValueError. A statement that contradicts
    itself (the order column also a value, a group column that
    is also ordered or valued, strict beside a zero largest
    step) raises here instead of failing every batch."""
    if not isinstance(order_col, str) or not order_col:
        raise ValueError(
            f"order_col must be a column name, got {order_col!r}")
    if direction not in _MONOTONIC_DIRECTIONS:
        raise ValueError(
            f"direction must be one of "
            f"{list(_MONOTONIC_DIRECTIONS)}, got {direction!r}")
    if isinstance(value_cols, dict):
        if direction != "nondecreasing":
            raise ValueError(
                "direction is stated per column in value_cols; "
                "do not also state a direction for the whole "
                "statement")
        values = list(value_cols.items())
    elif isinstance(value_cols, str):
        values = [(value_cols, direction)]
    elif isinstance(value_cols, (bytes,)) or not hasattr(
            value_cols, "__iter__"):
        raise ValueError(
            "value_cols must be a column name, a sequence of "
            "column names, or a dict of column to direction")
    else:
        values = [(col, direction) for col in value_cols]
    if not values or not all(
            isinstance(col, str) and col for col, _ in values):
        raise ValueError(
            "value_cols must name at least one value column")
    for col, col_direction in values:
        if col_direction not in _MONOTONIC_DIRECTIONS:
            raise ValueError(
                f"direction for {col!r} must be one of "
                f"{list(_MONOTONIC_DIRECTIONS)}, "
                f"got {col_direction!r}")
    value_names = [col for col, _ in values]
    if len(set(value_names)) != len(value_names):
        raise ValueError("value columns must not repeat")
    if order_col in value_names:
        raise ValueError(
            f"order column {order_col!r} is also a value "
            "column; a column ordered by itself states nothing")
    cols = []
    if group_cols is not None:
        if isinstance(group_cols, str):
            cols = [group_cols]
        elif isinstance(group_cols, (bytes, dict)) or not hasattr(
                group_cols, "__iter__"):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        else:
            cols = list(group_cols)
        if not cols or not all(
                isinstance(col, str) and col for col in cols):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        if len(set(cols)) != len(cols):
            raise ValueError("group columns must not repeat")
        for col in cols:
            if col == order_col or col in value_names:
                raise ValueError(
                    f"group column {col!r} is also the order "
                    "or a value column")
    for label, flag in (("strict", strict),
                        ("allow_order_ties", allow_order_ties),
                        ("allow_empty", allow_empty)):
        if not isinstance(flag, bool):
            raise ValueError(
                f"{label} must be True or False, got {flag!r}")
    if isinstance(max_step, dict):
        unknown = sorted(set(max_step) - set(value_names))
        if unknown:
            raise ValueError(
                f"max_step states columns {unknown} that are "
                f"not value columns {value_names}")
        max_steps = {}
        for col, bound in max_step.items():
            _validate_duration(
                f"max_step for {col!r}", bound, allow_none=True)
            if bound is not None:
                max_steps[col] = bound
    else:
        _validate_duration("max_step", max_step, allow_none=True)
        max_steps = ({col: max_step for col in value_names}
                     if max_step is not None else {})
    if strict:
        for col, bound in max_steps.items():
            try:
                zero = bound == bound * 0
            except TypeError:
                zero = False
            if zero:
                raise ValueError(
                    f"strict beside a zero max_step for "
                    f"{col!r}; no step can be both positive "
                    "and at most zero")
    return cols, values, max_steps


def _monotonic_scan(rows, order_col, values, cols, strict,
                    max_steps, allow_order_ties):
    """(stats, first malformed counterexample). Every row is
    scanned even after a violation, so counts describe the
    whole batch, and a malformed row anywhere is reported
    before any sequence violation: shape first, then values."""
    stats = {
        "rows": len(rows), "groups": 0, "comparisons": 0,
        "value_comparisons": 0, "reversals": 0,
        "step_violations": 0, "order_ties": 0,
        "violations": 0, "first_violation": None,
        "smallest_step": None, "largest_step": None,
        "steps_comparable": True,
    }
    stated = {"strict": strict,
              "allow_order_ties": allow_order_ties}
    violations = []
    value_names = [col for col, _ in values]
    groups = {}
    malformed = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            if malformed is None:
                malformed = {"reason": "row is not a dict",
                             "row": i}
            continue
        missing = [col for col in cols + [order_col]
                   + value_names if col not in row]
        if missing:
            if malformed is None:
                malformed = {"reason": "missing column",
                             "row": i, "column": missing[0]}
            continue
        group = {col: repr(row[col]) for col in cols}
        base = {"row": i, "group": group,
                "order_column": order_col,
                "order": repr(row[order_col]),
                "stated": dict(stated)}
        if any(isinstance(row[col], float)
               and math.isnan(row[col]) for col in cols):
            violate = {
                "reason": "group value is NaN, which names "
                          "no group a sequence can belong to",
                **base}
            violations.append(violate)
            continue
        bad = None
        normalized = {}
        for col in [order_col] + value_names:
            raw = row[col]
            if raw is None:
                bad = {
                    "reason": "value is null (a missing "
                              "reading is a completeness "
                              "statement, not a step in a "
                              "sequence)",
                    "column": col, "value": repr(raw), **base}
                break
            value, problem = _ordering_value(raw)
            if problem is not None:
                bad = {"reason": problem, "column": col,
                       "value": repr(raw), **base}
                break
            normalized[col] = value
        if bad is not None:
            violations.append(bad)
            continue
        key = tuple(repr(row[col]) for col in cols)
        groups.setdefault(key, []).append({
            "row": i, "group": group,
            "order": normalized[order_col],
            "order_raw": row[order_col],
            "values": {col: normalized[col]
                       for col in value_names},
            "raw": {col: row[col] for col in value_names},
        })
    stats["groups"] = len(groups)
    for items in groups.values():
        try:
            ordered = sorted(
                items, key=lambda item: (item["order"],
                                         item["row"]))
        except TypeError:
            first = min(items, key=lambda item: item["row"])
            violations.append({
                "reason": "order values in one group cannot "
                          "be compared (mixed kinds, such as "
                          "a number beside a datetime, or "
                          "aware beside naive datetimes)",
                "row": first["row"], "group": first["group"],
                "order_column": order_col,
                "order": repr(first["order_raw"]),
                "stated": dict(stated)})
            continue
        # The extreme is the furthest value reached in the
        # stated direction, not merely the previous row: a
        # counter that drops and partly recovers is still
        # below where it stood, and each such row reverses.
        extremes = {col: ordered[0] for col in value_names}
        previous = ordered[0]
        for item in ordered[1:]:
            stats["comparisons"] += 1
            tied = item["order"] == previous["order"]
            ambiguous = False
            if tied:
                stats["order_ties"] += 1
                same_values = all(
                    repr(item["raw"][col])
                    == repr(previous["raw"][col])
                    for col in value_names)
                if not allow_order_ties and not same_values:
                    ambiguous = True
                    violations.append({
                        "reason": "two rows in one group "
                                  "share an order value but "
                                  "carry different values, "
                                  "so which came first is "
                                  "unstated and the sequence "
                                  "between them cannot be "
                                  "judged (state "
                                  "allow_order_ties=True to "
                                  "judge tied rows in input "
                                  "order)",
                        "row": item["row"],
                        "other_row": previous["row"],
                        "group": item["group"],
                        "order_column": order_col,
                        "order": repr(item["order_raw"]),
                        "other_order": repr(
                            previous["order_raw"]),
                        "values": {col: repr(item["raw"][col])
                                   for col in value_names},
                        "other_values": {
                            col: repr(previous["raw"][col])
                            for col in value_names},
                        "stated": dict(stated)})
            if not ambiguous:
                for col, col_direction in values:
                    stats["value_comparisons"] += 1
                    extreme = extremes[col]
                    base = {
                        "row": item["row"],
                        "other_row": extreme["row"],
                        "group": item["group"],
                        "order_column": order_col,
                        "order": repr(item["order_raw"]),
                        "other_order": repr(
                            extreme["order_raw"]),
                        "column": col,
                        "value": repr(item["raw"][col]),
                        "other_value": repr(
                            extreme["raw"][col]),
                        "direction": col_direction,
                        "stated": dict(stated),
                    }
                    if col in max_steps:
                        base["stated"]["max_step"] = repr(
                            max_steps[col])
                    try:
                        delta = (item["values"][col]
                                 - previous["values"][col])
                        against = (item["values"][col]
                                   - extreme["values"][col])
                    except TypeError:
                        violations.append({
                            "reason": "values in one group "
                                      "cannot be compared "
                                      "(mixed kinds, such as "
                                      "a number beside a "
                                      "datetime, or aware "
                                      "beside naive "
                                      "datetimes)",
                            **base})
                        continue
                    step = (delta if col_direction
                            == "nondecreasing" else -delta)
                    base["step"] = (str(step) if isinstance(
                        step, Fraction) else repr(step))
                    if stats["steps_comparable"]:
                        try:
                            if stats["smallest_step"] is None \
                                    or step < stats[
                                        "smallest_step"]:
                                stats["smallest_step"] = step
                            if stats["largest_step"] is None \
                                    or step > stats[
                                        "largest_step"]:
                                stats["largest_step"] = step
                        except TypeError:
                            stats["smallest_step"] = None
                            stats["largest_step"] = None
                            stats["steps_comparable"] = False
                    zero = step == step * 0
                    reversed_step = (
                        against < against * 0
                        if col_direction == "nondecreasing"
                        else against > against * 0)
                    if reversed_step:
                        stats["reversals"] += 1
                        violations.append({
                            "reason": "value moves against "
                                      "its stated direction "
                                      "from the furthest "
                                      "value reached in the "
                                      "group (a cumulative "
                                      "counter reset, a "
                                      "remaining quota "
                                      "refilled, or a late "
                                      "row overwriting a "
                                      "later reading; every "
                                      "value stays plausible "
                                      "on its own)",
                            **base})
                    elif strict and zero:
                        stats["step_violations"] += 1
                        violations.append({
                            "reason": "value does not move "
                                      "between successive "
                                      "rows, and strict "
                                      "states every step "
                                      "moves in the stated "
                                      "direction",
                            **base})
                    if col in max_steps:
                        exceeds = _exceeds(step, max_steps[col])
                        if exceeds is None:
                            violations.append({
                                "reason": "step cannot be "
                                          "compared with "
                                          "the stated "
                                          "max_step (state "
                                          "max_step in the "
                                          "units of the "
                                          "values: a number "
                                          "for numeric "
                                          "columns, a "
                                          "timedelta for "
                                          "datetimes)",
                                **base})
                        elif exceeds:
                            stats["step_violations"] += 1
                            violations.append({
                                "reason": "step in the "
                                          "stated direction "
                                          "is above the "
                                          "stated max_step "
                                          "(a unit change, a "
                                          "counter replaced "
                                          "rather than "
                                          "advanced, or a "
                                          "reading joined "
                                          "from another "
                                          "group)",
                                **base})
            for col, col_direction in values:
                extreme = extremes[col]
                try:
                    further = (
                        item["values"][col]
                        > extreme["values"][col]
                        if col_direction == "nondecreasing"
                        else item["values"][col]
                        < extreme["values"][col])
                except TypeError:
                    further = False
                if further:
                    extremes[col] = item
            previous = item
    stats["violations"] = len(violations)
    if violations:
        stats["first_violation"] = min(
            enumerate(violations),
            key=lambda pair: (pair[1]["row"], pair[0]))[1]
    return stats, malformed


def _monotonic_summary(stats):
    return {key: value for key, value in stats.items()
            if key != "first_violation"} | {
            "first_violation_row": (
                None if stats["first_violation"] is None
                else stats["first_violation"]["row"])}


def monotonic_stats(rows, order_col, value_cols, group_cols=None,
                    direction="nondecreasing", strict=False,
                    max_step=None, allow_order_ties=False):
    """Exact sequence arithmetic over rows of dicts, computed
    without a verdict: the group, comparison, and value
    comparison counts, reversal, step violation, and order
    tie counts with the first violating row, and the smallest
    and largest steps in the stated direction (exact Fractions
    for numeric columns, timedeltas for datetimes), so a step
    approaching its stated bound is visible before it crosses.
    A negative smallest step is the worst reversal. When steps
    of different kinds appear they have no smallest or
    largest, both read None, and ``steps_comparable`` is
    False. Raises ValueError for a bad sequence statement or
    malformed rows; use ``monotonic_ok`` when malformed rows
    should be a FAILED verdict instead."""
    cols, values, max_steps = _validate_monotonic_args(
        order_col, value_cols, group_cols, direction, strict,
        max_step, allow_order_ties, False)
    rows = list(rows)
    stats, malformed = _monotonic_scan(
        rows, order_col, values, cols, strict, max_steps,
        allow_order_ties)
    if malformed is not None:
        raise ValueError(
            f"{malformed['reason']} at row {malformed['row']}")
    return _monotonic_summary(stats)


def _monotonic_verdict(rows, order_col, values, cols, strict,
                       max_steps, allow_order_ties,
                       allow_empty):
    """(ok, counterexample, summary). Shared by the predicate,
    the direct checker, and the contract factory so all three
    mean exactly the same thing by monotonic."""
    rows = list(rows)
    stats, malformed = _monotonic_scan(
        rows, order_col, values, cols, strict, max_steps,
        allow_order_ties)
    if malformed is not None:
        return False, malformed, None
    summary = _monotonic_summary(stats)
    evidence = {"rows": len(rows), "groups": stats["groups"],
                "comparisons": stats["comparisons"],
                "violations": stats["violations"]}
    if not rows and not allow_empty:
        return False, {
            "reason": "no rows: an empty batch carries no "
                      "evidence that values move only in "
                      "their stated direction (state "
                      "allow_empty=True when an empty batch "
                      "is legitimate)",
            **evidence}, summary
    if stats["first_violation"] is not None:
        return False, {**stats["first_violation"],
                       **evidence}, summary
    return True, None, summary


def monotonic_ok(rows, order_col, value_cols, group_cols=None,
                 direction="nondecreasing", strict=False,
                 max_step=None, allow_order_ties=False,
                 allow_empty=False):
    """Predicate form: (True, None) when every stated value
    column moves only in its stated direction within each
    group, ordered by ``order_col``, else (False,
    counterexample) naming the group, the column, and the two
    rows that part, with the whole batch violation count.

    A cumulative counter, odometer, running total, or
    watermark is nondecreasing; a remaining quota or stock
    count is nonincreasing. ``value_cols`` is a column name, a
    sequence of names sharing ``direction``, or a dict of
    column to direction when columns move opposite ways in
    one table. ``group_cols`` is a column name or sequence of
    names naming whose sequence it is (a meter, an account, a
    store); with none stated, the whole table is one group.
    Group values compare by repr, so 1, True, 1.0, and "1" are
    four different groups, a None group is a group like any
    other, and a NaN group value fails. Rows may arrive in
    any order; each group is judged sorted by ``order_col``.
    A value is judged against the furthest value reached in
    its direction, not merely the previous row, so a counter
    that drops and partly recovers still reverses on the
    recovery row. ``strict=True`` states every successive
    step moves. ``max_step`` states the largest step allowed
    in the stated direction between successive rows, boundary
    included, in the units of the values, as one bound or a
    dict of column to bound; a jump past it is a unit change
    or a replaced counter, not a reading. Two rows in a group
    sharing an order value with different values fail as
    ambiguous, since which came first is unstated, unless
    ``allow_order_ties=True`` states they are judged in input
    order; tied rows carrying identical values are counted,
    not failed, in a non-strict statement.

    Values are numbers (compared in exact rational
    arithmetic) or dates and datetimes. A null order or
    value, a bool, string, NaN, or infinity fails with the
    row named instead of being skipped, values of mixed
    kinds fail as incomparable, and a missing column fails
    however the values look. An empty batch fails as no
    evidence unless ``allow_empty=True`` states that empty is
    legitimate here, and a group with one row carries no
    comparison, which the stats and report name. Monotonic
    is not thereby correct: a counter can advance by the
    wrong amount every step, or start from the wrong reading,
    and stay monotonic; nothing here states the increments
    are the right ones."""
    cols, values, max_steps = _validate_monotonic_args(
        order_col, value_cols, group_cols, direction, strict,
        max_step, allow_order_ties, allow_empty)
    ok, counterexample, _ = _monotonic_verdict(
        rows, order_col, values, cols, strict, max_steps,
        allow_order_ties, allow_empty)
    return ok, counterexample


def monotonic_contract(order_col, value_cols, group_cols=None,
                       direction="nondecreasing", strict=False,
                       max_step=None, allow_order_ties=False,
                       allow_empty=False, name="monotonic"):
    """Contract for fn(rows, ...) -> rows, where the output
    sequences move only in their stated directions within
    each group: a publish step whose cumulative readings never
    reset, whose remaining quota never refills, and whose
    steps never jump past a stated bound. The statement is
    snapshotted when the contract is built, so later mutation
    cannot rewrite it, and a self-contradicting statement
    raises ValueError there instead of failing every check
    later. The input batch must be dict rows carrying the
    stated columns; that precondition is what lets check()
    shrink a counterexample without shrinking it into a
    malformed batch that fails for the wrong reason.
    Monotonic alone accepts an output that drops the
    reversing rows, or rewrites a reading to match its
    neighbours, so pair it with a conservation statement
    about the input when the function is supposed to pass
    rows through; the worked example does exactly that."""
    cols, values, max_steps = _validate_monotonic_args(
        order_col, value_cols, group_cols, direction, strict,
        max_step, allow_order_ties, allow_empty)
    snapshot = copy.deepcopy(
        (order_col, value_cols, group_cols, direction, strict,
         max_step, allow_order_ties, allow_empty))
    required = cols + [order_col] + [col for col, _ in values]

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        return all(isinstance(row, dict)
                   and all(col in row for col in required)
                   for row in rows)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        (order, value_statement, groups, stated_direction,
         stated_strict, stated_max_step, stated_ties,
         stated_empty) = snapshot
        ok, _ = monotonic_ok(
            result, order, value_statement,
            group_cols=groups, direction=stated_direction,
            strict=stated_strict, max_step=stated_max_step,
            allow_order_ties=stated_ties,
            allow_empty=stated_empty)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_monotonic(rows, order_col, value_cols, group_cols=None,
                    direction="nondecreasing", strict=False,
                    max_step=None, allow_order_ties=False,
                    allow_empty=False) -> Report:
    """Exact monotonic check over rows you already have. The
    notes carry the group, comparison, reversal, step
    violation, and order tie counts, and name a batch with no
    successive pair as carrying no evidence about direction.
    Verdict TESTED is exact over these rows and silent about
    the next batch, same as the other direct checkers."""
    cols, values, max_steps = _validate_monotonic_args(
        order_col, value_cols, group_cols, direction, strict,
        max_step, allow_order_ties, allow_empty)
    rows = list(rows)
    ok, counterexample, summary = _monotonic_verdict(
        rows, order_col, values, cols, strict, max_steps,
        allow_order_ties, allow_empty)
    report = _direct_report(
        "check_monotonic", ok, counterexample, len(rows),
        "exact over the rows given; monotonic is not thereby "
        "correct (a counter can advance by the wrong amount "
        "every step, or start from the wrong reading, and "
        "stay monotonic), and future rows are not covered")
    if summary is not None:
        report.notes.append(
            f"monotonic: rows={summary['rows']} "
            f"groups={summary['groups']} "
            f"comparisons={summary['comparisons']} "
            f"value_comparisons="
            f"{summary['value_comparisons']} "
            f"reversals={summary['reversals']} "
            f"step_violations={summary['step_violations']} "
            f"order_ties={summary['order_ties']} "
            f"violations={summary['violations']}")
        if summary["comparisons"] == 0 and rows:
            report.notes.append(
                "monotonic: no successive pair in any group, "
                "so direction carries no evidence here")
    return report


def _validate_cadence_args(time_col, max_gap, group_cols,
                           min_gap, expected_groups, window,
                           allow_empty):
    """(group columns, expected groups or None, normalized
    window or None), or ValueError. A statement that
    contradicts itself (a smallest gap above the largest, an
    empty batch allowed beside stated coverage, a window that
    ends before it starts) raises here instead of failing
    every batch."""
    if not isinstance(time_col, str) or not time_col:
        raise ValueError(
            f"time_col must be a column name, got {time_col!r}")
    _validate_duration("max_gap", max_gap)
    _validate_duration("min_gap", min_gap, allow_none=True)
    if min_gap is not None:
        try:
            inverted = min_gap > max_gap
        except TypeError:
            # A zero bound of either kind still means zero:
            # a zero smallest gap inverts nothing, and a
            # positive smallest gap beside a zero largest
            # gap inverts everything.
            if min_gap == min_gap * 0:
                inverted = False
            elif max_gap == max_gap * 0:
                inverted = True
            else:
                raise ValueError(
                    "min_gap and max_gap must be stated in "
                    "the same units (numbers for numeric "
                    "times, timedeltas for datetimes), got "
                    f"min_gap={min_gap!r} and "
                    f"max_gap={max_gap!r}")
        if inverted:
            raise ValueError(
                f"min_gap {min_gap!r} is above max_gap "
                f"{max_gap!r}; no gap can satisfy both")
    cols = []
    if group_cols is not None:
        if isinstance(group_cols, str):
            cols = [group_cols]
        elif isinstance(group_cols, (bytes, dict)) or not hasattr(
                group_cols, "__iter__"):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        else:
            cols = list(group_cols)
        if not cols or not all(
                isinstance(col, str) and col for col in cols):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        if len(set(cols)) != len(cols):
            raise ValueError("group columns must not repeat")
        if time_col in cols:
            raise ValueError(
                f"group column {time_col!r} is also the time "
                "column")
    if not isinstance(allow_empty, bool):
        raise ValueError(
            f"allow_empty must be True or False, "
            f"got {allow_empty!r}")
    expected = None
    if expected_groups is not None:
        if not cols:
            raise ValueError(
                "expected_groups requires group_cols: state "
                "which columns name a group")
        expected = _normalize_expected_groups(expected_groups,
                                              cols)
    normalized_window = None
    if window is not None:
        if isinstance(window, (str, bytes, dict)) or not hasattr(
                window, "__iter__"):
            raise ValueError(
                "window must be a (start, end) pair, got "
                f"{window!r}")
        bounds = list(window)
        if len(bounds) != 2:
            raise ValueError(
                "window must be a (start, end) pair, got "
                f"{window!r}")
        normalized = []
        for label, bound in zip(("start", "end"), bounds):
            if bound is None:
                raise ValueError(
                    f"window {label} must be stated, got None")
            value, problem = _ordering_value(bound)
            if problem is not None:
                raise ValueError(
                    f"window {label} must be a number or a "
                    f"date or datetime, got {bound!r}")
            normalized.append(value)
        try:
            ordered = normalized[0] < normalized[1]
        except TypeError:
            raise ValueError(
                "window start and end cannot be compared "
                "(mixed kinds, such as a number beside a "
                f"datetime), got {window!r}")
        if not ordered:
            raise ValueError(
                f"window must start before it ends, got "
                f"{window!r}")
        normalized_window = (normalized[0], normalized[1],
                             bounds[0], bounds[1])
    if allow_empty and (expected is not None
                        or normalized_window is not None):
        raise ValueError(
            "allow_empty beside expected_groups or a window "
            "contradicts itself: stated coverage is exactly "
            "what an empty batch cannot carry")
    return cols, expected, normalized_window


def _below_min_gap(gap, min_gap):
    """True when gap is below min_gap, False when at or above
    it (boundary included), None when the two cannot be
    compared. A zero bound of the wrong kind still means
    zero, and no successive gap is below zero."""
    try:
        return gap < min_gap
    except TypeError:
        if min_gap == min_gap * 0 \
                and not isinstance(min_gap, bool):
            return False
        return None


def _cadence_scan(rows, time_col, max_gap, cols, min_gap,
                  expected, window):
    """(stats, first malformed counterexample). Every row is
    scanned even after a violation, so counts describe the
    whole batch, and a malformed row anywhere is reported
    before any cadence violation: shape first, then values."""
    stats = {
        "rows": len(rows), "groups": 0,
        "expected_groups": (None if expected is None
                            else len(expected)),
        "missing_groups": [],
        "comparisons": 0, "edge_comparisons": 0,
        "gap_violations": 0, "burst_violations": 0,
        "edge_violations": 0, "outside_window": 0,
        "duplicate_times": 0,
        "violations": 0, "first_violation": None,
        "smallest_gap": None, "largest_gap": None,
        "gaps_comparable": True,
    }
    stated = {"max_gap": repr(max_gap)}
    if min_gap is not None:
        stated["min_gap"] = repr(min_gap)
    if window is not None:
        stated["window"] = (repr(window[2]), repr(window[3]))
    violations = []
    groups = {}
    seen_groups = set()
    malformed = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            if malformed is None:
                malformed = {"reason": "row is not a dict",
                             "row": i}
            continue
        missing = [col for col in cols + [time_col]
                   if col not in row]
        if missing:
            if malformed is None:
                malformed = {"reason": "missing column",
                             "row": i, "column": missing[0]}
            continue
        group = {col: repr(row[col]) for col in cols}
        base = {"row": i, "group": group,
                "time_column": time_col,
                "time": repr(row[time_col]),
                "stated": dict(stated)}
        if any(isinstance(row[col], float)
               and math.isnan(row[col]) for col in cols):
            violations.append({
                "reason": "group value is NaN, which names "
                          "no group a cadence can belong to",
                **base})
            continue
        key = tuple(repr(row[col]) for col in cols)
        seen_groups.add(key)
        raw = row[time_col]
        if raw is None:
            violations.append({
                "reason": "time is null (a missing timestamp "
                          "is a completeness statement, not "
                          "an event in a cadence)",
                "column": time_col, "value": repr(raw),
                **base})
            continue
        value, problem = _ordering_value(raw)
        if problem is not None:
            violations.append({"reason": problem,
                               "column": time_col,
                               "value": repr(raw), **base})
            continue
        groups.setdefault(key, []).append({
            "row": i, "group": group, "time": value,
            "time_raw": raw,
        })
    stats["groups"] = len(groups)
    if expected is not None:
        for values in expected:
            key = tuple(repr(value) for value in values)
            if key not in seen_groups:
                group = {col: repr(value) for col, value
                         in zip(cols, values)}
                stats["missing_groups"].append(group)
                violations.append({
                    "reason": "expected group has no rows "
                              "(the group never reported in "
                              "the batch, so its cadence has "
                              "a gap with no far side; the "
                              "groups still reporting cannot "
                              "cover for it)",
                    "row": None, "group": group,
                    "time_column": time_col,
                    "stated": dict(stated)})
    for items in groups.values():
        try:
            ordered = sorted(
                items, key=lambda item: (item["time"],
                                         item["row"]))
        except TypeError:
            first = min(items, key=lambda item: item["row"])
            violations.append({
                "reason": "times in one group cannot be "
                          "compared (mixed kinds, such as a "
                          "number beside a datetime, or "
                          "aware beside naive datetimes)",
                "row": first["row"], "group": first["group"],
                "time_column": time_col,
                "time": repr(first["time_raw"]),
                "stated": dict(stated)})
            continue
        for previous, item in zip(ordered, ordered[1:]):
            stats["comparisons"] += 1
            gap = item["time"] - previous["time"]
            base = {
                "row": item["row"],
                "other_row": previous["row"],
                "group": item["group"],
                "time_column": time_col,
                "time": repr(item["time_raw"]),
                "other_time": repr(previous["time_raw"]),
                "gap": (str(gap) if isinstance(gap, Fraction)
                        else repr(gap)),
                "stated": dict(stated),
            }
            if gap == gap * 0:
                stats["duplicate_times"] += 1
            if stats["gaps_comparable"]:
                try:
                    if stats["smallest_gap"] is None \
                            or gap < stats["smallest_gap"]:
                        stats["smallest_gap"] = gap
                    if stats["largest_gap"] is None \
                            or gap > stats["largest_gap"]:
                        stats["largest_gap"] = gap
                except TypeError:
                    stats["smallest_gap"] = None
                    stats["largest_gap"] = None
                    stats["gaps_comparable"] = False
            exceeds = _exceeds(gap, max_gap)
            if exceeds is None:
                violations.append({
                    "reason": "gap cannot be compared with "
                              "the stated max_gap (state "
                              "max_gap in the units of the "
                              "times: a number for numeric "
                              "times, a timedelta for "
                              "datetimes)",
                    **base})
            elif exceeds:
                stats["gap_violations"] += 1
                violations.append({
                    "reason": "gap between successive "
                              "events in the group is above "
                              "the stated max_gap (the source "
                              "stalled, a batch was dropped, "
                              "or late rows were filtered "
                              "out; the latest row can still "
                              "look fresh while the middle "
                              "of the batch is missing)",
                    **base})
            if min_gap is not None:
                below = _below_min_gap(gap, min_gap)
                if below is None:
                    violations.append({
                        "reason": "gap cannot be compared "
                                  "with the stated min_gap "
                                  "(state min_gap in the "
                                  "units of the times: a "
                                  "number for numeric times, "
                                  "a timedelta for "
                                  "datetimes)",
                        **base})
                elif below:
                    stats["burst_violations"] += 1
                    violations.append({
                        "reason": "gap between successive "
                                  "events in the group is "
                                  "below the stated min_gap "
                                  "(a duplicated emission, a "
                                  "retry that published twice, "
                                  "or two sources reporting "
                                  "as one group)",
                        **base})
        if window is not None:
            start, end, start_raw, end_raw = window
            for item in ordered:
                try:
                    outside = (item["time"] < start
                               or item["time"] > end)
                except TypeError:
                    outside = None
                if outside is None:
                    violations.append({
                        "reason": "time cannot be compared "
                                  "with the stated window "
                                  "(state the window in the "
                                  "same kind as the times: "
                                  "numbers for numeric times, "
                                  "datetimes for datetimes)",
                        "row": item["row"],
                        "group": item["group"],
                        "time_column": time_col,
                        "time": repr(item["time_raw"]),
                        "stated": dict(stated)})
                    break
                if outside:
                    stats["outside_window"] += 1
                    violations.append({
                        "reason": "event sits outside the "
                                  "stated window (a late row "
                                  "from before the window, or "
                                  "a future-dated row past "
                                  "its end)",
                        "row": item["row"],
                        "group": item["group"],
                        "time_column": time_col,
                        "time": repr(item["time_raw"]),
                        "stated": dict(stated)})
            edges = ((ordered[0], start, start_raw,
                      "window start", 1),
                     (ordered[-1], end, end_raw,
                      "window end", -1))
            for item, bound, bound_raw, label, sign in edges:
                try:
                    edge_gap = (item["time"] - bound) * sign
                except TypeError:
                    continue
                stats["edge_comparisons"] += 1
                if edge_gap < edge_gap * 0:
                    continue
                base = {
                    "row": item["row"],
                    "group": item["group"],
                    "time_column": time_col,
                    "time": repr(item["time_raw"]),
                    "edge": label,
                    "edge_time": repr(bound_raw),
                    "gap": (str(edge_gap)
                            if isinstance(edge_gap, Fraction)
                            else repr(edge_gap)),
                    "stated": dict(stated),
                }
                exceeds = _exceeds(edge_gap, max_gap)
                if exceeds is None:
                    violations.append({
                        "reason": "edge gap cannot be "
                                  "compared with the stated "
                                  "max_gap (state max_gap in "
                                  "the units of the times: a "
                                  "number for numeric times, "
                                  "a timedelta for "
                                  "datetimes)",
                        **base})
                elif exceeds:
                    stats["edge_violations"] += 1
                    violations.append({
                        "reason": "gap between the stated "
                                  + label + " and the nearest "
                                  "event in the group is "
                                  "above the stated max_gap "
                                  "(coverage starts late or "
                                  "ends early, however "
                                  "regular the events between "
                                  "are)",
                        **base})
    stats["violations"] = len(violations)
    if violations:
        stats["first_violation"] = min(
            enumerate(violations),
            key=lambda pair: (pair[1]["row"] is None,
                              pair[1]["row"] or 0,
                              pair[0]))[1]
    return stats, malformed


def _cadence_summary(stats):
    return {key: value for key, value in stats.items()
            if key != "first_violation"} | {
            "first_violation_row": (
                None if stats["first_violation"] is None
                else stats["first_violation"]["row"])}


def cadence_stats(rows, time_col, max_gap, group_cols=None,
                  min_gap=None, expected_groups=None,
                  window=None):
    """Exact cadence arithmetic over rows of dicts, computed
    without a verdict: the group, successive comparison, and
    window edge comparison counts, gap, burst, edge, outside
    window, and duplicate time counts with the first
    violating row, the missing expected groups, and the
    smallest and largest successive gaps (exact Fractions for
    numeric times, timedeltas for datetimes), so a gap
    approaching its stated bound is visible before it
    crosses. When gaps of different kinds appear they have
    no smallest or largest, both read None, and
    ``gaps_comparable`` is False. Raises ValueError for a
    bad cadence statement or malformed rows; use
    ``cadence_ok`` when malformed rows should be a FAILED
    verdict instead."""
    cols, expected, normalized_window = _validate_cadence_args(
        time_col, max_gap, group_cols, min_gap,
        expected_groups, window, False)
    rows = list(rows)
    stats, malformed = _cadence_scan(
        rows, time_col, max_gap, cols, min_gap, expected,
        normalized_window)
    if malformed is not None:
        raise ValueError(
            f"{malformed['reason']} at row {malformed['row']}")
    return _cadence_summary(stats)


def _cadence_verdict(rows, time_col, max_gap, cols, min_gap,
                     expected, window, allow_empty):
    """(ok, counterexample, summary). Shared by the
    predicate, the direct checker, and the contract factory
    so all three mean exactly the same thing by cadence."""
    rows = list(rows)
    stats, malformed = _cadence_scan(
        rows, time_col, max_gap, cols, min_gap, expected,
        window)
    if malformed is not None:
        return False, malformed, None
    summary = _cadence_summary(stats)
    evidence = {"rows": len(rows), "groups": stats["groups"],
                "comparisons": stats["comparisons"],
                "violations": stats["violations"]}
    if not rows and not allow_empty:
        return False, {
            "reason": "no rows: an empty batch carries no "
                      "evidence that events arrive within "
                      "the stated gap (state "
                      "allow_empty=True when an empty batch "
                      "is legitimate)",
            **evidence}, summary
    if stats["first_violation"] is not None:
        return False, {**stats["first_violation"],
                       **evidence}, summary
    return True, None, summary


def cadence_ok(rows, time_col, max_gap, group_cols=None,
               min_gap=None, expected_groups=None,
               window=None, allow_empty=False):
    """Predicate form: (True, None) when successive events in
    each group sit within the stated gap bounds, else
    (False, counterexample) naming the group and the two
    rows that part, with the whole batch violation count.

    A heartbeat, a scheduled snapshot, or a sensor feed
    states a cadence: no two successive events in a group
    sit more than ``max_gap`` apart, boundary included, in
    the units of the times (a number for numeric times, a
    timedelta for datetimes). Freshness judges only the
    latest row, so a feed can stall for hours, recover, and
    look fresh while the middle of the batch is missing;
    cadence is the statement that names the hole. ``min_gap``
    states the smallest gap allowed, boundary included, so
    a duplicated emission or a retry that published twice
    fails as a burst; without it, duplicate times are
    counted, not failed. ``group_cols`` is a column name or
    sequence of names naming whose cadence it is (a store, a
    device, a job); with none stated, the whole table is one
    group. Group values compare by repr, so 1, True, 1.0,
    and "1" are four different groups, a None group is a
    group like any other, and a NaN group value fails. Rows
    may arrive in any order; each group is judged sorted by
    ``time_col``.

    ``expected_groups`` states the groups that must report,
    as in ``freshness_ok``: an expected group with no rows
    fails as missing, since its gap has no far side.
    ``window=(start, end)`` states the coverage window: the
    first event in each group sits at most ``max_gap`` after
    the start, the last at most ``max_gap`` before the end,
    and no event sits outside the window, so coverage that
    starts late or ends early fails however regular the
    events between are. The window is stated, never read
    from a clock, so a backfill is judged against its own
    window.

    Times are numbers (compared in exact rational
    arithmetic) or dates and datetimes. A null time, a bool,
    string, NaN, or infinity fails with the row named
    instead of being skipped, times of mixed kinds fail as
    incomparable, and a missing column fails however the
    values look. An empty batch fails as no evidence unless
    ``allow_empty=True`` states that empty is legitimate
    here, which cannot be stated beside expected groups or
    a window, and a group with one row and no window carries
    no comparison, which the stats and report name. Regular
    is not thereby correct: events can arrive like clockwork
    carrying the wrong values, every timestamp can shift
    together and keep its gaps, and filler rows invented to
    plug a hole satisfy the gap bound; nothing here states
    the events are the right ones."""
    cols, expected, normalized_window = _validate_cadence_args(
        time_col, max_gap, group_cols, min_gap,
        expected_groups, window, allow_empty)
    ok, counterexample, _ = _cadence_verdict(
        rows, time_col, max_gap, cols, min_gap, expected,
        normalized_window, allow_empty)
    return ok, counterexample


def cadence_contract(time_col, max_gap, group_cols=None,
                     min_gap=None, expected_groups=None,
                     window=None, allow_empty=False,
                     name="cadence"):
    """Contract for fn(rows, ...) -> rows, where the output
    events keep the stated cadence within each group: a
    publish step whose heartbeats never stall past the
    stated gap, never burst below the stated smallest gap,
    cover every expected group, and cover the stated window
    edge to edge. The statement is snapshotted when the
    contract is built, so later mutation cannot rewrite it,
    and a self-contradicting statement raises ValueError
    there instead of failing every check later. The input
    batch must be dict rows carrying the stated columns;
    that precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed
    batch that fails for the wrong reason. Cadence alone
    accepts an output that drops a whole unexpected group,
    shifts every timestamp together, or invents filler rows
    to plug a hole, so pair it with a conservation statement
    about the input when the function is supposed to pass
    rows through; the worked example does exactly that."""
    cols, expected, normalized_window = _validate_cadence_args(
        time_col, max_gap, group_cols, min_gap,
        expected_groups, window, allow_empty)
    # Snapshot the normalized statement, not the raw
    # arguments, so a generator stated for group columns,
    # expected groups, or the window is consumed once here
    # and cannot be exhausted before a later check.
    snapshot = copy.deepcopy(
        (time_col, max_gap, cols or None, min_gap,
         expected,
         None if normalized_window is None
         else (normalized_window[2], normalized_window[3]),
         allow_empty))
    required = cols + [time_col]

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        return all(isinstance(row, dict)
                   and all(col in row for col in required)
                   for row in rows)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        (stated_time, stated_max, stated_groups, stated_min,
         stated_expected, stated_window,
         stated_empty) = snapshot
        ok, _ = cadence_ok(
            result, stated_time, stated_max,
            group_cols=stated_groups, min_gap=stated_min,
            expected_groups=stated_expected,
            window=stated_window, allow_empty=stated_empty)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_cadence(rows, time_col, max_gap, group_cols=None,
                  min_gap=None, expected_groups=None,
                  window=None, allow_empty=False) -> Report:
    """Exact cadence check over rows you already have. The
    notes carry the group, comparison, gap violation, burst
    violation, edge violation, and duplicate time counts,
    and name a batch with no successive pair and no window
    edge as carrying no evidence about cadence. Verdict
    TESTED is exact over these rows and silent about the
    next batch, same as the other direct checkers."""
    cols, expected, normalized_window = _validate_cadence_args(
        time_col, max_gap, group_cols, min_gap,
        expected_groups, window, allow_empty)
    rows = list(rows)
    ok, counterexample, summary = _cadence_verdict(
        rows, time_col, max_gap, cols, min_gap, expected,
        normalized_window, allow_empty)
    report = _direct_report(
        "check_cadence", ok, counterexample, len(rows),
        "exact over the rows given; regular is not thereby "
        "correct (events can arrive like clockwork carrying "
        "the wrong values, every timestamp can shift "
        "together and keep its gaps, and filler rows "
        "invented to plug a hole satisfy the gap bound), "
        "and future rows are not covered")
    if summary is not None:
        report.notes.append(
            f"cadence: rows={summary['rows']} "
            f"groups={summary['groups']} "
            f"comparisons={summary['comparisons']} "
            f"edge_comparisons="
            f"{summary['edge_comparisons']} "
            f"gap_violations={summary['gap_violations']} "
            f"burst_violations="
            f"{summary['burst_violations']} "
            f"edge_violations={summary['edge_violations']} "
            f"duplicate_times={summary['duplicate_times']} "
            f"violations={summary['violations']}")
        if summary["comparisons"] == 0 \
                and summary["edge_comparisons"] == 0 and rows:
            report.notes.append(
                "cadence: no successive pair in any group "
                "and no window edge, so cadence carries "
                "no evidence here")
    return report


# --- schema evolution -------------------------------------------------
# A schema is judged against its previous version, not against
# rows. Backward compatibility means a reader of the new schema
# can read data written under the old schema. Forward
# compatibility means a reader of the old schema can read data
# written under the new schema. The two directions break on
# opposite changes, so the direction is part of the statement
# and every breaking change names its field and the direction
# it breaks. A rename is a removal plus an addition: nothing
# here guesses that two names mean one field.

_EVOLUTION_COMPATIBILITIES = ("backward", "forward", "full")
_EVOLUTION_UNKNOWN_FIELDS = ("ignore", "reject")
_EVOLUTION_TYPE_ORDER = ("bool", "int", "float", "decimal",
                         "str", "bytes", "date", "datetime",
                         "any")
_EVOLUTION_TYPE_OBJECTS = (
    (bool, "bool"), (int, "int"), (float, "float"),
    (Decimal, "decimal"), (str, "str"), (bytes, "bytes"),
    (date, "date"), (datetime, "datetime"), (object, "any"),
)


def _evolution_type_name(value, field):
    """Canonical type name for a type object or a stated name,
    "null" for the null type, or ValueError. The judged type
    set is closed on purpose: a type outside it raises instead
    of being guessed at, since widening rules for a type nobody
    stated cannot be exact."""
    if value is type(None) or value == "null":
        return "null"
    if isinstance(value, str):
        if value in _EVOLUTION_TYPE_ORDER:
            return value
        raise ValueError(
            f"field {field!r} states unknown type {value!r}; "
            "state one of "
            + ", ".join(_EVOLUTION_TYPE_ORDER + ("null",)))
    for type_object, name in _EVOLUTION_TYPE_OBJECTS:
        if value is type_object:
            return name
    raise ValueError(
        f"field {field!r} states unsupported type {value!r}; "
        "state a type object or name from: "
        + ", ".join(_EVOLUTION_TYPE_ORDER + ("null",)))


def _evolution_default_matches(value, types, nullable):
    """True when a stated default is a value the field itself
    allows. An int default fills a float or decimal field, as
    writers promote it; a bool fills only a bool field, a float
    never fills an int field, and a date never fills a datetime
    field. A non-finite number is not a default a reader can
    fill with."""
    if value is None:
        return nullable
    if "any" in types:
        return True
    if isinstance(value, bool):
        return "bool" in types
    if isinstance(value, int):
        return any(name in types
                   for name in ("int", "float", "decimal"))
    if isinstance(value, float):
        return "float" in types and math.isfinite(value)
    if isinstance(value, Decimal):
        return "decimal" in types and value.is_finite()
    if isinstance(value, str):
        return "str" in types
    if isinstance(value, bytes):
        return "bytes" in types
    if isinstance(value, datetime):
        return "datetime" in types
    if isinstance(value, date):
        return "date" in types
    return False


def _normalize_evolution_field(field, spec):
    """One field statement, normalized to a dict with types (a
    tuple of canonical names, null excluded), required,
    nullable, has_default, and default. A bare type, type name,
    or tuple of them is shorthand for a required field, nullable
    only when the null type is stated, matching schema_holds.
    A dict states type and, as needed, required (default True),
    nullable (default False, or True when the null type is
    stated), and default, the value a reader fills when data
    written under the other version lacks the field."""
    stated_nullable = None
    required = True
    has_default = False
    default = None
    if isinstance(spec, dict):
        unknown = sorted(set(spec)
                         - {"type", "required", "nullable",
                            "default"})
        if unknown:
            raise ValueError(
                f"field {field!r} states unknown keys "
                f"{unknown}; state type, required, nullable, "
                "and default only")
        if "type" not in spec:
            raise ValueError(
                f"field {field!r} states no type")
        type_spec = spec["type"]
        required = spec.get("required", True)
        stated_nullable = spec.get("nullable")
        has_default = "default" in spec
        default = spec.get("default")
    else:
        type_spec = spec
    if not isinstance(required, bool):
        raise ValueError(
            f"field {field!r} required must be True or False, "
            f"got {required!r}")
    if stated_nullable is not None and not isinstance(
            stated_nullable, bool):
        raise ValueError(
            f"field {field!r} nullable must be True or False, "
            f"got {stated_nullable!r}")
    if isinstance(type_spec, (tuple, list, set, frozenset)):
        stated_types = list(type_spec)
    else:
        stated_types = [type_spec]
    if not stated_types:
        raise ValueError(
            f"field {field!r} states no types")
    names = {_evolution_type_name(value, field)
             for value in stated_types}
    null_stated = "null" in names
    names.discard("null")
    if null_stated and stated_nullable is False:
        raise ValueError(
            f"field {field!r} states the null type beside "
            "nullable=False, which contradict each other")
    nullable = null_stated if stated_nullable is None \
        else stated_nullable
    if not names and not nullable:
        raise ValueError(
            f"field {field!r} states no types")
    types = tuple(name for name in _EVOLUTION_TYPE_ORDER
                  if name in names)
    if has_default and not _evolution_default_matches(
            default, types, nullable):
        raise ValueError(
            f"field {field!r} default {default!r} is not a "
            "value the field allows, so no reader could fill "
            "with it")
    return {"types": types, "required": required,
            "nullable": nullable, "has_default": has_default,
            "default": default}


def _validate_evolution_args(old, new, compatibility,
                             unknown_fields):
    """(normalized old fields, normalized new fields), or
    ValueError. A statement that contradicts itself, such as a
    default the field itself forbids or an unknown direction,
    raises here instead of failing every schema pair."""
    if compatibility not in _EVOLUTION_COMPATIBILITIES:
        raise ValueError(
            "compatibility must be \"backward\", \"forward\", "
            f"or \"full\", got {compatibility!r}")
    if unknown_fields not in _EVOLUTION_UNKNOWN_FIELDS:
        raise ValueError(
            "unknown_fields must be \"ignore\" or \"reject\", "
            f"got {unknown_fields!r}")
    normalized = []
    for label, schema in (("old", old), ("new", new)):
        if not isinstance(schema, dict):
            raise ValueError(
                f"{label} schema must be a dict of field name "
                f"to field statement, got {schema!r}")
        fields = {}
        for field, spec in schema.items():
            if not isinstance(field, str) or not field:
                raise ValueError(
                    f"{label} schema field names must be "
                    f"non-empty strings, got {field!r}")
            fields[field] = _normalize_evolution_field(
                field, spec)
        normalized.append(fields)
    return normalized[0], normalized[1]


def _evolution_type_leq(one, other):
    """True when every value of type ``one`` is a value of type
    ``other``. The whole widening lattice, stated exactly: a
    type widens to itself and to any, and int widens to float
    and to decimal. Nothing else widens. A bool is not an int,
    a float is not a decimal and a decimal is not a float, a
    date is not a datetime and a datetime is not a date, and
    str and bytes do not widen to each other, however the host
    language subclasses them."""
    if one == other or other == "any":
        return True
    return one == "int" and other in ("float", "decimal")


def _evolution_types_subset(types, others):
    """True when every stated type widens to some stated type
    on the other side, so a union widens member by member. The
    empty type set, a null-only field, is a subset of every
    type set, and only itself is a subset of it."""
    return all(any(_evolution_type_leq(one, other)
                   for other in others) for one in types)


def _evolution_field_summary(field):
    if field is None:
        return None
    return {"types": list(field["types"]),
            "required": field["required"],
            "nullable": field["nullable"],
            "has_default": field["has_default"]}


def _evolution_changes(old_fields, new_fields, unknown_fields):
    """Every difference between the two versions, in old field
    order with additions last in new field order. Each change
    names its field, its kind, the direction or directions it
    breaks, and why. Compatible changes are listed too, so an
    added optional field or a rename of an optional field is
    visible as the removal and addition it is, not silent."""
    reject = unknown_fields == "reject"
    changes = []

    def record(field, kind, breaks_backward, breaks_forward,
               reason, old_field, new_field, **extra):
        changes.append({
            "field": field, "kind": kind,
            "breaks_backward": breaks_backward,
            "breaks_forward": breaks_forward,
            "reason": reason,
            "old": _evolution_field_summary(old_field),
            "new": _evolution_field_summary(new_field),
            **extra})

    for field, old_field in old_fields.items():
        new_field = new_fields.get(field)
        if new_field is None:
            breaks_forward = old_field["required"] \
                and not old_field["has_default"]
            if breaks_forward:
                reason = (
                    "required field removed (a reader of the "
                    "old schema requires it and data written "
                    "under the new schema no longer carries "
                    "it; a rename looks exactly like this "
                    "removal beside an addition, and no alias "
                    "is guessed)")
            elif old_field["required"]:
                reason = (
                    "required field removed, and the old "
                    "schema states a default, so a reader of "
                    "the old schema fills it when new data "
                    "lacks the field")
            else:
                reason = (
                    "optional field removed (a reader of the "
                    "old schema already accepts its absence; "
                    "values written under the old name are "
                    "simply no longer read)")
            if reject:
                reason += (
                    "; data written under the old schema "
                    "still carries the field, which a reader "
                    "of the new schema rejects as unknown")
            record(field, "field_removed", reject,
                   breaks_forward, reason, old_field, None)
            continue
        if old_field["required"] != new_field["required"]:
            if new_field["required"]:
                breaks = not new_field["has_default"]
                reason = (
                    "optional field made required (data "
                    "written under the old schema may lack "
                    "it, and a reader of the new schema now "
                    "requires it)"
                    if breaks else
                    "optional field made required with a "
                    "default stated, so a reader of the new "
                    "schema fills it when old data lacks it")
                record(field, "presence_tightened", breaks,
                       False, reason, old_field, new_field)
            else:
                breaks = not old_field["has_default"]
                reason = (
                    "required field made optional (data "
                    "written under the new schema may lack "
                    "it, and a reader of the old schema "
                    "requires it)"
                    if breaks else
                    "required field made optional, and the "
                    "old schema states a default, so a "
                    "reader of the old schema fills it when "
                    "new data lacks the field")
                record(field, "presence_loosened", False,
                       breaks, reason, old_field, new_field)
        if old_field["nullable"] != new_field["nullable"]:
            if old_field["nullable"]:
                record(
                    field, "nullable_tightened", True, False,
                    "nullable field made non-nullable (data "
                    "written under the old schema may carry "
                    "null, and a reader of the new schema "
                    "now rejects it)",
                    old_field, new_field)
            else:
                record(
                    field, "nullable_loosened", False, True,
                    "non-nullable field made nullable (data "
                    "written under the new schema may carry "
                    "null, and a reader of the old schema "
                    "rejects it)",
                    old_field, new_field)
        if set(old_field["types"]) != set(new_field["types"]):
            old_subset = _evolution_types_subset(
                old_field["types"], new_field["types"])
            new_subset = _evolution_types_subset(
                new_field["types"], old_field["types"])
            old_types = ", ".join(old_field["types"]) or "null"
            new_types = ", ".join(new_field["types"]) or "null"
            if old_subset and new_subset:
                kind, relation = "type_changed", "equivalent"
                breaks_backward = breaks_forward = False
                reason = (
                    f"type changed from {old_types} to "
                    f"{new_types}, which accept the same "
                    "values under the stated widening rules, "
                    "so neither direction breaks")
            elif old_subset:
                kind, relation = "type_widened", "widened"
                breaks_backward, breaks_forward = False, True
                reason = (
                    f"type widened from {old_types} to "
                    f"{new_types} (a reader of the new "
                    "schema accepts every old value, but "
                    "data written under the new schema may "
                    "carry a value a reader of the old "
                    "schema rejects)")
            elif new_subset:
                kind, relation = "type_narrowed", "narrowed"
                breaks_backward, breaks_forward = True, False
                reason = (
                    f"type narrowed from {old_types} to "
                    f"{new_types} (data written under the "
                    "old schema may carry a value a reader "
                    "of the new schema now rejects)")
            else:
                kind = "type_changed"
                relation = "incomparable"
                breaks_backward = breaks_forward = True
                reason = (
                    f"type changed from {old_types} to "
                    f"{new_types}, neither accepting the "
                    "values of the other under the stated "
                    "widening rules, so both directions "
                    "break")
            record(field, kind, breaks_backward, breaks_forward,
                   reason, old_field, new_field,
                   relation=relation)
        if old_field["has_default"] != new_field["has_default"] \
                or (old_field["has_default"]
                    and repr(old_field["default"])
                    != repr(new_field["default"])):
            record(
                field, "default_changed", False, False,
                "default changed (no reader breaks, but a "
                "reader filling an absent field now fills a "
                "different value, and whether that value "
                "means the same thing is not judged here)",
                old_field, new_field)
    for field, new_field in new_fields.items():
        if field in old_fields:
            continue
        breaks_backward = new_field["required"] \
            and not new_field["has_default"]
        if breaks_backward:
            reason = (
                "required field added without a default "
                "(data written under the old schema lacks "
                "it, and a reader of the new schema "
                "requires it; a rename looks exactly like "
                "this addition beside a removal, and no "
                "alias is guessed)")
        elif new_field["required"]:
            reason = (
                "required field added with a default "
                "stated, so a reader of the new schema "
                "fills it when old data lacks it")
        else:
            reason = (
                "optional field added (a reader of the "
                "new schema accepts its absence in old "
                "data)")
        if reject:
            reason += (
                "; data written under the new schema "
                "carries the field, which a reader of the "
                "old schema rejects as unknown")
        record(field, "field_added", breaks_backward, reject,
               reason, None, new_field)
    return changes


def _evolution_summary(old_fields, new_fields, changes,
                       compatibility, unknown_fields):
    backward_breaking = sum(
        1 for change in changes if change["breaks_backward"])
    forward_breaking = sum(
        1 for change in changes if change["breaks_forward"])
    backward_compatible = backward_breaking == 0
    forward_compatible = forward_breaking == 0
    compatible = {
        "backward": backward_compatible,
        "forward": forward_compatible,
        "full": backward_compatible and forward_compatible,
    }[compatibility]
    return {
        "fields_old": len(old_fields),
        "fields_new": len(new_fields),
        "fields_compared": len(set(old_fields)
                               | set(new_fields)),
        "added": sum(1 for change in changes
                     if change["kind"] == "field_added"),
        "removed": sum(1 for change in changes
                       if change["kind"] == "field_removed"),
        "changed_fields": len({change["field"]
                               for change in changes}),
        "changes": changes,
        "change_count": len(changes),
        "backward_breaking": backward_breaking,
        "forward_breaking": forward_breaking,
        "backward_compatible": backward_compatible,
        "forward_compatible": forward_compatible,
        "compatible": compatible,
        "compatibility": compatibility,
        "unknown_fields": unknown_fields,
    }


def _evolution_verdict(old, new, compatibility, unknown_fields):
    """(ok, counterexample, summary). Shared by the predicate,
    the direct checker, and the contract factory so all three
    mean exactly the same thing by compatible. The
    counterexample names every change that breaks the stated
    direction, each with its field, not only the first."""
    old_fields, new_fields = _validate_evolution_args(
        old, new, compatibility, unknown_fields)
    changes = _evolution_changes(
        old_fields, new_fields, unknown_fields)
    summary = _evolution_summary(
        old_fields, new_fields, changes, compatibility,
        unknown_fields)
    if summary["compatible"]:
        return True, None, summary
    breaking = [
        change for change in changes
        if (compatibility in ("backward", "full")
            and change["breaks_backward"])
        or (compatibility in ("forward", "full")
            and change["breaks_forward"])]
    counterexample = {
        "reason": (
            f"schema evolution breaks {compatibility} "
            f"compatibility in {len(breaking)} change(s): "
            + "; ".join(
                f"{change['field']} ({change['kind']})"
                for change in breaking)),
        "field": breaking[0]["field"],
        "breaking_changes": breaking,
        "changes": changes,
        "backward_compatible":
            summary["backward_compatible"],
        "forward_compatible": summary["forward_compatible"],
        "compatibility": compatibility,
        "unknown_fields": unknown_fields,
        "fields_old": summary["fields_old"],
        "fields_new": summary["fields_new"],
        "change_count": summary["change_count"],
    }
    return False, counterexample, summary


def schema_evolution_stats(old, new, compatibility="full",
                           unknown_fields="ignore"):
    """Exact schema evolution arithmetic without a verdict:
    the field counts on each side and compared, the added,
    removed, and changed field counts, every change with its
    field, kind, the directions it breaks, and why, and the
    backward and forward breaking counts with both
    compatibility answers, so a change that breaks only the
    direction nobody stated is still visible. Raises
    ValueError for a bad schema statement; a breaking change
    is arithmetic here, not an exception."""
    old_fields, new_fields = _validate_evolution_args(
        old, new, compatibility, unknown_fields)
    changes = _evolution_changes(
        old_fields, new_fields, unknown_fields)
    return _evolution_summary(
        old_fields, new_fields, changes, compatibility,
        unknown_fields)


def schema_evolution_ok(old, new, compatibility="full",
                        unknown_fields="ignore"):
    """Predicate form: (True, None) when the new schema is
    compatible with the old in the stated direction, else
    (False, counterexample) naming every breaking change with
    its field.

    Backward compatibility means a reader of the new schema
    can read data written under the old schema. Forward
    compatibility means a reader of the old schema can read
    data written under the new schema. ``compatibility`` states
    which direction is required: "backward", "forward", or
    "full" for both, the default. Both answers are always
    computed and carried in the stats and the counterexample,
    so stating one direction never hides the other.

    A schema is a dict of field name to field statement. A bare
    type, type name, or tuple of them is a required field,
    nullable only when the null type is stated, as in
    ``schema_holds``. A dict states ``type`` and, as needed,
    ``required`` (default True; False means the field may be
    absent), ``nullable`` (default False; True means the field
    may be present as null, which is a different statement
    from absent), and ``default``, the value a reader fills
    when data written under the other version lacks the field.
    Types are stated as type objects or names from a closed
    set: bool, int, float, decimal, str, bytes, date, datetime,
    any, and null. A type outside the set raises ValueError
    instead of being guessed at.

    The rules, stated exactly. An added optional field breaks
    neither direction. An added required field breaks backward
    unless the new schema states a default a reader can fill.
    A removed optional field breaks neither direction. A
    removed required field breaks forward unless the old
    schema states a default. Making an optional field required
    breaks backward, and making a required field optional
    breaks forward, each rescued by a default on the side that
    must fill the absence. Tightening nullable to
    non-nullable breaks backward, since old data may carry
    null; loosening it breaks forward, since new data may.
    Type widening breaks forward and type narrowing breaks
    backward. The widening lattice is the whole of it: a type
    widens to itself and to any, and int widens to float and
    to decimal; nothing else widens, so a bool is not an int, a
    float and a decimal accept neither values of the other, a
    date is not a datetime, and str and bytes do not widen to
    each other. A union widens member by member, so int to a
    union of int and str widens, and a union of int and float
    to float accepts the same values and breaks neither
    direction. A type change neither widening nor narrowing,
    int to str say, breaks both. A renamed field is a removal
    beside an addition and is reported as exactly that, with
    no alias guessed from similar names or matching types:
    renaming a required field breaks both directions, and
    renaming an optional field breaks neither, because values
    under the old name are simply no longer read, which the
    change list still names.

    A changed default on a retained field breaks neither
    direction and is still named, since a reader filling an
    absent field now fills a different value.

    Readers are assumed to ignore fields they do not know,
    which is what makes an added field forward compatible.
    ``unknown_fields="reject"`` states strict readers instead:
    an added field then also breaks forward and a removed
    field also breaks backward, since data from the other
    version carries a field the reader refuses.

    Compatible is not thereby correct. The same field name
    with the same type can change meaning, unit, or allowed
    values between versions, a default can be the wrong value
    to fill, an int widened to float cannot represent every
    large int exactly, and nothing here states that writers
    actually write what either schema says. The check judges
    the two statements given, and no other version."""
    ok, counterexample, _ = _evolution_verdict(
        old, new, compatibility, unknown_fields)
    return ok, counterexample


def schema_evolution_contract(old, compatibility="full",
                              unknown_fields="ignore",
                              name="schema_evolution"):
    """Contract for fn(old_schema, ...) -> new_schema, where
    the returned schema stays compatible with the stated old
    schema in the stated direction: a migration step that adds
    an optional field, or a required field with a default, and
    never removes, renames, narrows, or tightens its way into
    breaking a reader still on the previous version. The old
    schema is snapshotted when the contract is built, so later
    mutation cannot rewrite it, and a statement that
    contradicts itself raises ValueError there instead of
    failing every check later. The result is judged against
    the stated old schema whatever the function was handed.
    Compatibility alone accepts a migration that adds only
    optional fields and quietly stops writing a required one
    it kept on paper, or changes what a field means under the
    same name and type, so pair it with a statement about the
    fields the migration is supposed to carry; the worked
    example does exactly that."""
    _validate_evolution_args(
        old, old, compatibility, unknown_fields)
    snapshot = copy.deepcopy(old)

    def requires(*args):
        return not args or isinstance(args[0], dict)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, dict):
            return False
        try:
            ok, _ = schema_evolution_ok(
                snapshot, result,
                compatibility=compatibility,
                unknown_fields=unknown_fields)
        except ValueError:
            return False
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_schema_evolution(old, new, compatibility="full",
                           unknown_fields="ignore") -> Report:
    """Exact schema evolution check over two schema statements
    you already have. The notes carry the field, added,
    removed, and change counts with the backward and forward
    breaking counts, and the counterexample names every
    breaking change with its field. Verdict TESTED is exact
    over these two statements and silent about every other
    version, same as the other direct checkers. The case count
    is the number of distinct fields compared."""
    ok, counterexample, summary = _evolution_verdict(
        old, new, compatibility, unknown_fields)
    report = _direct_report(
        "check_schema_evolution", ok, counterexample,
        summary["fields_compared"],
        "exact over the two schema statements given; "
        "compatible is not thereby correct (a field can "
        "change meaning, unit, or allowed values under the "
        "same name and type, a default can be the wrong "
        "value to fill, and an int widened to float cannot "
        "represent every large int exactly), and no other "
        "version is covered")
    report.notes.append(
        f"schema_evolution: fields_old={summary['fields_old']} "
        f"fields_new={summary['fields_new']} "
        f"fields_compared={summary['fields_compared']} "
        f"added={summary['added']} "
        f"removed={summary['removed']} "
        f"changed_fields={summary['changed_fields']} "
        f"changes={summary['change_count']} "
        f"backward_breaking={summary['backward_breaking']} "
        f"forward_breaking={summary['forward_breaking']} "
        f"backward_compatible="
        f"{summary['backward_compatible']} "
        f"forward_compatible={summary['forward_compatible']} "
        f"compatibility={compatibility} "
        f"unknown_fields={unknown_fields}")
    if summary["fields_compared"] == 0:
        report.notes.append(
            "schema_evolution: no fields on either side, so "
            "compatibility carries no evidence here")
    return report


# --- as-of join -------------------------------------------------------
# Point in time checks the timestamp a joined row carries, and join
# cardinality checks that a join does not fan out. Neither checks
# that the row an as-of join picked is the row it should have
# picked: the latest right row at or before each left row, for the
# same key, inside a stated tolerance. Picking the next row instead
# leaks the future into every feature built on it. Picking an older
# row than the latest eligible one serves a stale value that still
# looks point-in-time correct. Picking past the tolerance dresses a
# value nobody would still trust as a match. This family recomputes
# the expected match for every left row from the two input tables
# and judges the joined output against it, row by row, with the
# left rows conserved in order so a dropped or duplicated left row
# cannot hide behind correct matches on the survivors.

_AS_OF_DIRECTIONS = ("backward", "forward", "nearest")


def _validate_as_of_args(on, left_time, right_time, right_on,
                         value_cols, matched_time_col, direction,
                         tolerance, allow_exact_matches,
                         require_match, allow_empty):
    """(left key cols, right key cols, value cols, matched time
    column), or ValueError. A statement that contradicts itself
    (an unknown direction, a zero tolerance beside exact matches
    refused, a matched time column that would overwrite the left
    time) raises here instead of failing every join."""
    cols = _key_cols(on)
    if not all(col for col in cols):
        raise ValueError(
            "on must be a column name or a non-empty sequence "
            "of column names")
    if len(set(cols)) != len(cols):
        raise ValueError("key columns must not repeat")
    right_cols = cols if right_on is None else _key_cols(right_on)
    if not all(col for col in right_cols):
        raise ValueError(
            "right_on must be a column name or a non-empty "
            "sequence of column names")
    if len(set(right_cols)) != len(right_cols):
        raise ValueError("right key columns must not repeat")
    if len(right_cols) != len(cols):
        raise ValueError(
            f"on states {len(cols)} key columns and right_on "
            f"states {len(right_cols)}; state one right column "
            "per left column")
    for label, col in (("left_time", left_time),
                       ("right_time", right_time)):
        if not isinstance(col, str) or not col:
            raise ValueError(
                f"{label} must be a column name, got {col!r}")
    if left_time in cols:
        raise ValueError(
            f"left_time {left_time!r} is also a key column")
    if right_time in right_cols:
        raise ValueError(
            f"right_time {right_time!r} is also a right key "
            "column")
    matched_col = (right_time if matched_time_col is None
                   else matched_time_col)
    if not isinstance(matched_col, str) or not matched_col:
        raise ValueError(
            "matched_time_col must be a column name, got "
            f"{matched_time_col!r}")
    if matched_col == left_time or matched_col in cols:
        raise ValueError(
            f"matched_time_col {matched_col!r} would overwrite "
            "a left column in the joined output; state the "
            "column the joined rows carry the matched right "
            "time under")
    if value_cols is None:
        values = []
    elif isinstance(value_cols, str):
        values = [value_cols]
    elif isinstance(value_cols, (bytes, dict)) or not hasattr(
            value_cols, "__iter__"):
        raise ValueError(
            "value_cols must be a column name or a sequence "
            "of column names")
    else:
        values = list(value_cols)
    if not all(isinstance(col, str) and col for col in values):
        raise ValueError(
            "value_cols must be a column name or a sequence "
            "of column names")
    if len(set(values)) != len(values):
        raise ValueError("value columns must not repeat")
    stated = set(cols) | set(right_cols) | {
        left_time, right_time, matched_col}
    clash = [col for col in values if col in stated]
    if clash:
        raise ValueError(
            f"value column {clash[0]!r} is also a stated key "
            "or time column; state the payload columns the "
            "joined rows carry from the right table")
    if direction not in _AS_OF_DIRECTIONS:
        raise ValueError(
            f"direction must be one of {_AS_OF_DIRECTIONS}, "
            f"got {direction!r}")
    _validate_duration("tolerance", tolerance, allow_none=True)
    for label, flag in (
            ("allow_exact_matches", allow_exact_matches),
            ("require_match", require_match),
            ("allow_empty", allow_empty)):
        if not isinstance(flag, bool):
            raise ValueError(
                f"{label} must be True or False, got {flag!r}")
    if tolerance is not None and not allow_exact_matches:
        try:
            zero = tolerance == tolerance * 0
        except TypeError:
            zero = False
        if zero:
            raise ValueError(
                "a zero tolerance beside "
                "allow_exact_matches=False contradicts "
                "itself: only an exact match sits within "
                "zero distance, and exact matches are refused")
    return cols, right_cols, values, matched_col


def _as_of_scan(left, right, joined, cols, right_cols, values,
                left_time, right_time, matched_col, direction,
                tolerance, allow_exact_matches, require_match):
    """(stats, first malformed counterexample). Every left row is
    judged even after a violation, so counts describe the whole
    join, and a malformed row anywhere is reported before any
    match violation: shape first, then values."""
    stats = {
        "left_rows": len(left), "right_rows": len(right),
        "joined_rows": len(joined), "keys": 0,
        "matched_rows": 0, "unmatched_rows": 0,
        "exact_matches": 0, "missed_matches": 0,
        "wrong_matches": 0, "future_matches": 0,
        "beyond_tolerance": 0, "ambiguous_matches": 0,
        "duplicate_chosen_rows": 0,
        "null_key_left_rows": 0, "null_key_right_rows": 0,
        "violations": 0, "first_violation": None,
        "smallest_distance": None, "largest_distance": None,
        "distances_comparable": True,
    }
    stated = {"direction": direction,
              "tolerance": repr(tolerance),
              "allow_exact_matches": allow_exact_matches,
              "require_match": require_match}
    violations = []
    malformed = None

    def note_malformed(entry):
        nonlocal malformed
        if malformed is None:
            malformed = entry

    # Index the right table by match key. A null key matches
    # nothing, SQL style, as in join_cardinality. A NaN key and
    # a null or unorderable right time are violations, because a
    # right row that can never be judged eligible is not evidence
    # the join picked correctly around it.
    index = {}
    for i, row in enumerate(right):
        if not isinstance(row, dict):
            note_malformed({"reason": "right row is not a dict",
                            "side": "right", "row": i})
            continue
        missing = [col for col in right_cols + [right_time]
                   + values if col not in row]
        if missing:
            note_malformed({
                "reason": "right row missing column",
                "side": "right", "row": i,
                "column": missing[0]})
            continue
        base = {"side": "right", "row": i,
                "key": {col: repr(row[col])
                        for col in right_cols},
                "right_time_column": right_time,
                "right_time": repr(row[right_time]),
                "stated": dict(stated)}
        if any(isinstance(row[col], float)
               and math.isnan(row[col]) for col in right_cols):
            violations.append({
                "reason": "right key value is NaN, which "
                          "matches no left key an as-of join "
                          "can state",
                **base})
            continue
        key = _match_key(row, right_cols)
        if key is None:
            stats["null_key_right_rows"] += 1
            continue
        raw = row[right_time]
        if raw is None:
            violations.append({
                "reason": "right time is null (a row with no "
                          "stated time can be neither the "
                          "latest eligible row nor safely "
                          "ignored)",
                "column": right_time, "value": repr(raw),
                **base})
            continue
        value, problem = _ordering_value(raw)
        if problem is not None:
            violations.append({"reason": problem,
                               "column": right_time,
                               "value": repr(raw), **base})
            continue
        index.setdefault(key, []).append({
            "row": i, "time": value, "time_raw": raw,
            "payload": tuple(repr(row[col]) for col in values),
        })

    if len(joined) != len(left):
        violations.append({
            "reason": "joined row count differs from the left "
                      "row count (an as-of join keeps one "
                      "output row per left row, so a dropped, "
                      "duplicated, or invented row is a "
                      "conservation failure however correct "
                      "the surviving matches look)",
            "side": "joined", "row": None,
            "left_rows": len(left),
            "joined_rows": len(joined),
            "stated": dict(stated)})

    seen_keys = set()
    for i, row in enumerate(left):
        if not isinstance(row, dict):
            note_malformed({"reason": "left row is not a dict",
                            "side": "left", "row": i})
            continue
        missing = [col for col in cols + [left_time]
                   if col not in row]
        if missing:
            note_malformed({
                "reason": "left row missing column",
                "side": "left", "row": i,
                "column": missing[0]})
            continue
        out = joined[i] if i < len(joined) else None
        if out is not None:
            if not isinstance(out, dict):
                note_malformed({
                    "reason": "joined row is not a dict",
                    "side": "joined", "row": i})
                continue
            missing = [col for col in [matched_col] + values
                       if col not in out]
            if missing:
                note_malformed({
                    "reason": "joined row missing column",
                    "side": "joined", "row": i,
                    "column": missing[0]})
                continue
        key_dict = {col: repr(row[col]) for col in cols}
        base = {"side": "left", "row": i, "key": key_dict,
                "left_time_column": left_time,
                "left_time": repr(row[left_time]),
                "right_time_column": right_time,
                "matched_time_column": matched_col,
                "stated": dict(stated)}
        if any(isinstance(row[col], float)
               and math.isnan(row[col]) for col in cols):
            violations.append({
                "reason": "left key value is NaN, which "
                          "matches no right key an as-of join "
                          "can state",
                **base})
            continue
        raw_left = row[left_time]
        if raw_left is None:
            violations.append({
                "reason": "left time is null (an event with "
                          "no stated time has no latest "
                          "eligible row)",
                "column": left_time, "value": repr(raw_left),
                **base})
            continue
        left_value, problem = _ordering_value(raw_left)
        if problem is not None:
            violations.append({"reason": problem,
                               "column": left_time,
                               "value": repr(raw_left), **base})
            continue
        key = _match_key(row, cols)
        if key is None:
            stats["null_key_left_rows"] += 1
        else:
            seen_keys.add(key)
        candidates = [] if key is None else index.get(key, [])

        # The expected match: eligible right rows for this key,
        # judged by the stated direction. Nearest ties break to
        # the earlier row, stated here rather than left to sort
        # order. Tolerance then decides whether the best
        # eligible row is close enough to count as a match.
        expected = None
        expected_distance = None
        nearest_eligible = None
        incomparable = False
        for cand in candidates:
            try:
                delta = cand["time"] - left_value
                distance = delta if delta >= delta * 0 \
                    else -delta
            except TypeError:
                incomparable = True
                break
            exact = delta == delta * 0
            if direction == "backward":
                eligible = delta < delta * 0 or (
                    exact and allow_exact_matches)
            elif direction == "forward":
                eligible = delta > delta * 0 or (
                    exact and allow_exact_matches)
            else:
                eligible = allow_exact_matches or not exact
            if not eligible:
                continue
            cand = {**cand, "delta": delta,
                    "distance": distance, "exact": exact}
            if nearest_eligible is None or _as_of_better(
                    cand, nearest_eligible, direction):
                nearest_eligible = cand
        if incomparable:
            violations.append({
                "reason": "left and right times for the key "
                          "cannot be compared (mixed kinds, "
                          "such as a number beside a datetime, "
                          "or aware beside naive datetimes)",
                **base})
            continue
        if nearest_eligible is not None:
            exceeds = (False if tolerance is None
                       else _exceeds(
                           nearest_eligible["distance"],
                           tolerance))
            if exceeds is None:
                violations.append({
                    "reason": "match distance cannot be "
                              "compared with the stated "
                              "tolerance (state tolerance in "
                              "the units of the times: a "
                              "number for numeric times, a "
                              "timedelta for datetimes)",
                    "expected_time": repr(
                        nearest_eligible["time_raw"]),
                    **base})
                continue
            if not exceeds:
                expected = nearest_eligible
                expected_distance = expected["distance"]
        chosen = [cand for cand in candidates
                  if expected is not None
                  and cand["time"] == expected["time"]]
        if expected is not None:
            stats["matched_rows"] += 1
            if expected["exact"]:
                stats["exact_matches"] += 1
            if len(chosen) > 1:
                stats["duplicate_chosen_rows"] += 1
            if stats["distances_comparable"]:
                try:
                    if stats["smallest_distance"] is None \
                            or expected_distance \
                            < stats["smallest_distance"]:
                        stats["smallest_distance"] = \
                            expected_distance
                    if stats["largest_distance"] is None \
                            or expected_distance \
                            > stats["largest_distance"]:
                        stats["largest_distance"] = \
                            expected_distance
                except TypeError:
                    stats["smallest_distance"] = None
                    stats["largest_distance"] = None
                    stats["distances_comparable"] = False
        else:
            stats["unmatched_rows"] += 1

        if out is None:
            continue
        # Left conservation: the joined row carries this left
        # row, in this position, with its fields untouched
        # apart from the stated matched time and value columns.
        for col in row:
            if col == matched_col or col in values:
                continue
            if col not in out or repr(out[col]) \
                    != repr(row[col]):
                violations.append({
                    "reason": "left row is not conserved in "
                              "the joined output (a field "
                              "changed, vanished, or the rows "
                              "were reordered)",
                    "column": col,
                    "expected": repr(row[col]),
                    "actual": (repr(out[col])
                               if col in out else None),
                    **base})
                break
        actual_raw = out[matched_col]
        expected_fields = {
            "expected_time": (None if expected is None
                              else repr(expected["time_raw"])),
            "expected_right_row": (None if expected is None
                                   else expected["row"]),
            "actual_time": repr(actual_raw),
            "distance": (None if expected_distance is None
                         else _as_of_gap(expected_distance)),
        }
        if expected is not None and values:
            payloads = {cand["payload"] for cand in chosen}
            if len(payloads) > 1:
                stats["ambiguous_matches"] += 1
                violations.append({
                    "reason": "right rows at the chosen time "
                              "for the key carry different "
                              "values, so the match is "
                              "ambiguous (which row the join "
                              "picks is unstated, and a rerun "
                              "may pick the other)",
                    "chosen_right_rows": [cand["row"]
                                          for cand in chosen],
                    **expected_fields, **base})
                continue
        if actual_raw is None:
            carried = [col for col in values
                       if out[col] is not None]
            if carried:
                violations.append({
                    "reason": "unmatched joined row carries "
                              "a value (a null matched time "
                              "beside a payload reads as a "
                              "match nobody can audit)",
                    "column": carried[0],
                    "actual": repr(out[carried[0]]),
                    **expected_fields, **base})
            elif expected is not None:
                stats["missed_matches"] += 1
                violations.append({
                    "reason": "row left unmatched although "
                              "an eligible right row exists "
                              "within the stated tolerance",
                    **expected_fields, **base})
            elif require_match:
                violations.append({
                    "reason": "row has no eligible match and "
                              "require_match is stated",
                    "nearest_eligible_time": (
                        None if nearest_eligible is None
                        else repr(
                            nearest_eligible["time_raw"])),
                    "nearest_eligible_distance": (
                        None if nearest_eligible is None
                        else _as_of_gap(
                            nearest_eligible["distance"])),
                    **expected_fields, **base})
            continue
        actual_value, problem = _ordering_value(actual_raw)
        if problem is not None:
            violations.append({
                "reason": "matched time " + problem,
                "column": matched_col,
                "value": repr(actual_raw),
                **expected_fields, **base})
            continue
        try:
            actual_delta = actual_value - left_value
            actual_distance = actual_delta \
                if actual_delta >= actual_delta * 0 \
                else -actual_delta
            same_time = expected is not None \
                and actual_value == expected["time"]
        except TypeError:
            violations.append({
                "reason": "matched time cannot be compared "
                          "with the left time (mixed kinds, "
                          "such as a number beside a "
                          "datetime)",
                **expected_fields, **base})
            continue
        if not same_time:
            stats["wrong_matches"] += 1
            future = direction == "backward" \
                and actual_delta > actual_delta * 0
            past = direction == "forward" \
                and actual_delta < actual_delta * 0
            exact_refused = not allow_exact_matches \
                and actual_delta == actual_delta * 0
            too_far = tolerance is not None and _exceeds(
                actual_distance, tolerance)
            if future:
                stats["future_matches"] += 1
                reason = ("matched row is from the future "
                          "(a backward as-of join picked a "
                          "right row after the left row, so "
                          "every feature built on it leaks)")
            elif past:
                stats["future_matches"] += 1
                reason = ("matched row is from the past "
                          "(a forward as-of join picked a "
                          "right row before the left row)")
            elif exact_refused:
                reason = ("matched row sits exactly at the "
                          "left time and exact matches are "
                          "refused")
            elif expected is None and too_far:
                stats["beyond_tolerance"] += 1
                reason = ("matched row is beyond the stated "
                          "tolerance (the best eligible row "
                          "is too far away to count as a "
                          "match, so the row should carry "
                          "no match)")
            elif expected is None:
                reason = ("row matched although no eligible "
                          "right row exists for the key")
            elif direction == "backward":
                reason = ("matched row is not the latest "
                          "eligible right row (an older row "
                          "was picked while a newer eligible "
                          "row exists, so the value is stale "
                          "while still looking point in "
                          "time correct)")
            elif direction == "forward":
                reason = ("matched row is not the earliest "
                          "eligible right row (a later row "
                          "was picked while an earlier "
                          "eligible row exists)")
            else:
                reason = ("matched row is not the nearest "
                          "eligible right row (nearest ties "
                          "break to the earlier row)")
            violations.append({
                "reason": reason,
                "actual_distance": _as_of_gap(actual_distance),
                **expected_fields, **base})
            continue
        if values:
            actual_payload = tuple(repr(out[col])
                                   for col in values)
            if actual_payload != expected["payload"]:
                violations.append({
                    "reason": "matched value does not come "
                              "from the chosen right row "
                              "(the time is right and the "
                              "payload is from another row, "
                              "a stale copy, or a transform "
                              "nobody stated)",
                    "expected_values": {
                        col: value for col, value
                        in zip(values, expected["payload"])},
                    "actual_values": {
                        col: repr(out[col]) for col in values},
                    **expected_fields, **base})
    stats["keys"] = len(seen_keys)
    stats["violations"] = len(violations)
    if violations:
        stats["first_violation"] = min(
            enumerate(violations),
            key=lambda pair: (pair[1]["row"] is None,
                              pair[1]["row"] or 0,
                              pair[0]))[1]
    return stats, malformed


def _as_of_better(cand, best, direction):
    """True when cand beats best under the stated direction.
    Backward takes the latest eligible time, forward the
    earliest, nearest the smallest distance with ties to the
    earlier row. Deltas share a kind by construction, since
    both were subtracted from the same left time."""
    if direction == "backward":
        return cand["time"] > best["time"]
    if direction == "forward":
        return cand["time"] < best["time"]
    if cand["distance"] != best["distance"]:
        return cand["distance"] < best["distance"]
    return cand["time"] < best["time"]


def _as_of_gap(distance):
    return (str(distance) if isinstance(distance, Fraction)
            else repr(distance))


def _as_of_summary(stats):
    return {key: value for key, value in stats.items()
            if key != "first_violation"} | {
            "first_violation_row": (
                None if stats["first_violation"] is None
                else stats["first_violation"]["row"])}


def as_of_join_stats(left, right, joined, on, left_time,
                     right_time, right_on=None, value_cols=(),
                     matched_time_col=None,
                     direction="backward", tolerance=None,
                     allow_exact_matches=True,
                     require_match=False):
    """Exact as-of join arithmetic over the two input tables and
    the joined output, computed without a verdict: left, right,
    and joined row counts, distinct left keys, expected matched
    and unmatched rows, exact matches, missed and wrong matches
    with future and beyond tolerance counts, ambiguous chosen
    times, null key rows per side, and the smallest and largest
    expected match distances (exact Fractions for numeric
    times, timedeltas for datetimes), so a match distance
    approaching its stated tolerance is visible before it
    crosses. When distances of different kinds appear they have
    no smallest or largest, both read None, and
    ``distances_comparable`` is False. Raises ValueError for a
    bad as-of statement or malformed rows; use
    ``as_of_join_ok`` when malformed rows should be a FAILED
    verdict instead."""
    cols, right_cols, values, matched_col = \
        _validate_as_of_args(
            on, left_time, right_time, right_on, value_cols,
            matched_time_col, direction, tolerance,
            allow_exact_matches, require_match, False)
    left, right, joined = list(left), list(right), list(joined)
    stats, malformed = _as_of_scan(
        left, right, joined, cols, right_cols, values,
        left_time, right_time, matched_col, direction,
        tolerance, allow_exact_matches, require_match)
    if malformed is not None:
        raise ValueError(
            f"{malformed['reason']} at {malformed['side']} "
            f"row {malformed['row']}")
    return _as_of_summary(stats)


def _as_of_verdict(left, right, joined, cols, right_cols,
                   values, left_time, right_time, matched_col,
                   direction, tolerance, allow_exact_matches,
                   require_match, allow_empty):
    """(ok, counterexample, summary). Shared by the predicate,
    the direct checker, and the contract factory so all three
    mean exactly the same thing by an as-of join."""
    left, right, joined = list(left), list(right), list(joined)
    stats, malformed = _as_of_scan(
        left, right, joined, cols, right_cols, values,
        left_time, right_time, matched_col, direction,
        tolerance, allow_exact_matches, require_match)
    if malformed is not None:
        return False, malformed, None
    summary = _as_of_summary(stats)
    evidence = {"left_rows": len(left),
                "right_rows": len(right),
                "joined_rows": len(joined),
                "matched_rows": stats["matched_rows"],
                "unmatched_rows": stats["unmatched_rows"],
                "violations": stats["violations"]}
    if not left and not allow_empty:
        return False, {
            "reason": "no left rows: an empty join carries "
                      "no evidence that matches are picked "
                      "correctly (state allow_empty=True "
                      "when an empty left table is "
                      "legitimate)",
            **evidence}, summary
    if stats["first_violation"] is not None:
        return False, {**stats["first_violation"],
                       **evidence}, summary
    return True, None, summary


def as_of_join_ok(left, right, joined, on, left_time, right_time,
                  right_on=None, value_cols=(),
                  matched_time_col=None, direction="backward",
                  tolerance=None, allow_exact_matches=True,
                  require_match=False, allow_empty=False):
    """Predicate form: (True, None) when ``joined`` is exactly
    the stated as-of join of ``left`` against ``right``, else
    (False, counterexample) naming the left row, its key, the
    expected matched time, and the actual one, with the whole
    join violation count.

    An as-of join attaches to each left row one right row for
    the same key, chosen by time. ``direction="backward"``
    states the latest right row at or before the left row,
    ``"forward"`` the earliest at or after it, and
    ``"nearest"`` the closest either way, with ties breaking
    to the earlier row. Point in time checks the timestamp a
    joined row carries and join cardinality checks fanout;
    neither checks the picked row is the eligible row it
    should be, so a future row picked by a backward join, an
    older row picked while a newer eligible row exists, and a
    row picked past its tolerance all pass those checks and
    fail this one. ``allow_exact_matches=False`` refuses a
    right row sitting exactly at the left time.
    ``tolerance`` states the largest match distance allowed,
    boundary included, in the units of the times (a number
    for numeric times, a timedelta for datetimes); the best
    eligible row beyond it means no match, and the joined row
    must carry a null matched time and null values.
    ``require_match=True`` states every left row must match,
    so a row with no eligible right row fails instead of
    carrying nulls.

    ``on`` names the key columns on the left and ``right_on``
    the matching columns on the right when they differ.
    ``joined`` carries one row per left row, in order, with
    the left fields untouched, the matched right time under
    ``matched_time_col`` (the right time column by default),
    and the payload under ``value_cols``; a dropped,
    duplicated, reordered, or edited left row fails as a
    conservation failure. The matched value must come from
    the chosen right row, and right rows tied at the chosen
    time carrying different values fail as ambiguous, since
    which one a rerun picks is unstated. Key values compare
    by repr, so 1, True, 1.0, and "1" are four different
    keys, a key containing None matches nothing, SQL style,
    and a NaN key fails on either side. Times are numbers
    compared in exact rational arithmetic or dates and
    datetimes; a null time, a bool, string, NaN, or infinity
    fails with the side and row named instead of being
    skipped, mixed kinds fail as incomparable, and an empty
    left table fails as no evidence unless ``allow_empty``
    states otherwise. A correct match is not thereby a
    correct value, since the chosen right row can carry a
    wrong payload that this check faithfully copies, and a
    right table missing the row that should have matched
    makes the older row the latest eligible one; the report
    note says so."""
    cols, right_cols, values, matched_col = \
        _validate_as_of_args(
            on, left_time, right_time, right_on, value_cols,
            matched_time_col, direction, tolerance,
            allow_exact_matches, require_match, allow_empty)
    ok, counterexample, _ = _as_of_verdict(
        left, right, joined, cols, right_cols, values,
        left_time, right_time, matched_col, direction,
        tolerance, allow_exact_matches, require_match,
        allow_empty)
    return ok, counterexample


def as_of_join_contract(on, left_time, right_time, right_on=None,
                        value_cols=(), matched_time_col=None,
                        direction="backward", tolerance=None,
                        allow_exact_matches=True,
                        require_match=False, allow_empty=False,
                        name="as_of_join"):
    """Contract for fn(left, right) -> joined, where the output
    is exactly the stated as-of join: one row per left row in
    order, each carrying the eligible right row the stated
    direction and tolerance pick, or nulls where none is
    eligible. The statement is snapshotted when the contract
    is built, so later mutation cannot rewrite it, and a
    self-contradicting statement raises ValueError there
    instead of failing every check later. Both inputs must be
    dict rows carrying the stated columns; that precondition
    is what lets check() shrink a counterexample without
    shrinking it into a malformed batch that fails for the
    wrong reason. The contract judges the joined output
    against the two tables the function was handed, so
    dropping a left row, picking a future or stale row, and
    matching past the tolerance all fail here without a
    separate conservation statement."""
    cols, right_cols, values, matched_col = \
        _validate_as_of_args(
            on, left_time, right_time, right_on, value_cols,
            matched_time_col, direction, tolerance,
            allow_exact_matches, require_match, allow_empty)
    snapshot = copy.deepcopy(
        (cols, left_time, right_time, right_cols, values,
         matched_col, direction, tolerance,
         allow_exact_matches, require_match, allow_empty))
    left_required = cols + [left_time]
    right_required = right_cols + [right_time] + values

    def requires(left, right, *rest):
        return (
            isinstance(left, list) and isinstance(right, list)
            and all(isinstance(row, dict) and all(
                col in row for col in left_required)
                for row in left)
            and all(isinstance(row, dict) and all(
                col in row for col in right_required)
                for row in right))

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list) or len(args) < 3:
            return False
        (stated_cols, stated_left_time, stated_right_time,
         stated_right_cols, stated_values, stated_matched,
         stated_direction, stated_tolerance, stated_exact,
         stated_require, stated_empty) = snapshot
        ok, _ = as_of_join_ok(
            args[0], args[1], result, stated_cols,
            stated_left_time, stated_right_time,
            right_on=stated_right_cols,
            value_cols=stated_values,
            matched_time_col=stated_matched,
            direction=stated_direction,
            tolerance=stated_tolerance,
            allow_exact_matches=stated_exact,
            require_match=stated_require,
            allow_empty=stated_empty)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_as_of_join(left, right, joined, on, left_time,
                     right_time, right_on=None, value_cols=(),
                     matched_time_col=None,
                     direction="backward", tolerance=None,
                     allow_exact_matches=True,
                     require_match=False,
                     allow_empty=False) -> Report:
    """Exact as-of join check over tables you already have. The
    notes carry the left, right, and joined row counts, the
    expected matched and unmatched counts, exact, missed,
    wrong, future, beyond tolerance, and ambiguous match
    counts, and name a join where no left row matched as
    carrying no evidence about match choice. Verdict TESTED
    is exact over these rows and silent about the next batch,
    same as the other direct checkers. The case count is the
    left plus right rows, as in check_join."""
    cols, right_cols, values, matched_col = \
        _validate_as_of_args(
            on, left_time, right_time, right_on, value_cols,
            matched_time_col, direction, tolerance,
            allow_exact_matches, require_match, allow_empty)
    left, right, joined = list(left), list(right), list(joined)
    ok, counterexample, summary = _as_of_verdict(
        left, right, joined, cols, right_cols, values,
        left_time, right_time, matched_col, direction,
        tolerance, allow_exact_matches, require_match,
        allow_empty)
    report = _direct_report(
        "check_as_of_join", ok, counterexample,
        len(left) + len(right),
        "exact over the rows given; a correct match is not "
        "thereby a correct value (the chosen right row can "
        "carry a wrong payload this check faithfully copies, "
        "and a right table missing the row that should have "
        "matched makes the older row the latest eligible "
        "one), and future rows are not covered")
    if summary is not None:
        report.notes.append(
            f"as_of_join: left_rows={summary['left_rows']} "
            f"right_rows={summary['right_rows']} "
            f"joined_rows={summary['joined_rows']} "
            f"keys={summary['keys']} "
            f"matched_rows={summary['matched_rows']} "
            f"unmatched_rows={summary['unmatched_rows']} "
            f"exact_matches={summary['exact_matches']} "
            f"missed_matches={summary['missed_matches']} "
            f"wrong_matches={summary['wrong_matches']} "
            f"future_matches={summary['future_matches']} "
            f"beyond_tolerance={summary['beyond_tolerance']} "
            f"ambiguous_matches="
            f"{summary['ambiguous_matches']} "
            f"violations={summary['violations']}")
        if summary["matched_rows"] == 0 and left:
            report.notes.append(
                "as_of_join: no left row matched, so match "
                "choice carries no evidence here")
    return report


# --- rolling window ---------------------------------------------------
# Point in time checks when a feature was observed, and as-of join
# checks which past row a feature was copied from. Neither checks
# a rolling feature against the rows it claims to summarize. A
# window that includes the current row, or centers on it, trains
# on the outcome it predicts. A window one row too wide or too
# narrow still produces plausible numbers on every row. History
# that leaks across a group boundary gives a new store the last
# store's past. A warm-up row filled with zero or a partial mean
# dresses no history as a full one. This family recomputes the
# stated aggregate over the stated window for every row, in row
# order within each group, and judges the output column against
# it, so the window that was actually used has to be the window
# that was stated.

_ROLLING_NULLS = ("skip", "fail")


def _validate_rolling_args(value_col, output_col, window, op,
                           group_cols, include_current,
                           min_periods, nulls, rel_tol,
                           allow_empty):
    """(group columns, stated min_periods), or ValueError. A
    statement that contradicts itself (a window of no rows, a
    min_periods above the window, an output column that would
    overwrite the value or a group column) raises here instead
    of failing every batch."""
    for label, col in (("value_col", value_col),
                       ("output_col", output_col)):
        if not isinstance(col, str) or not col:
            raise ValueError(
                f"{label} must be a column name, got {col!r}")
    if value_col == output_col:
        raise ValueError(
            f"output_col {output_col!r} is also the value "
            "column; state the column the rolling result is "
            "carried under, beside the values it summarizes")
    if op not in _AGGREGATE_OPS:
        raise ValueError(
            f"op must be one of {_AGGREGATE_OPS}, got {op!r}")
    if isinstance(window, bool) \
            or not isinstance(window, int) or window < 1:
        raise ValueError(
            f"window must be a positive row count, "
            f"got {window!r}")
    cols = []
    if group_cols is not None:
        if isinstance(group_cols, str):
            cols = [group_cols]
        elif isinstance(group_cols, (bytes, dict)) \
                or not hasattr(group_cols, "__iter__"):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        else:
            cols = list(group_cols)
        if not cols or not all(
                isinstance(col, str) and col for col in cols):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        if len(set(cols)) != len(cols):
            raise ValueError("group columns must not repeat")
        for col in (value_col, output_col):
            if col in cols:
                raise ValueError(
                    f"group column {col!r} is also the value "
                    "or output column")
    for label, flag in (("include_current", include_current),
                        ("allow_empty", allow_empty)):
        if not isinstance(flag, bool):
            raise ValueError(
                f"{label} must be True or False, got {flag!r}")
    if min_periods is None:
        stated_min = window
    elif isinstance(min_periods, bool) \
            or not isinstance(min_periods, int) \
            or min_periods < 1:
        raise ValueError(
            "min_periods must be a positive observation "
            f"count or None for the full window, "
            f"got {min_periods!r}")
    elif min_periods > window:
        raise ValueError(
            f"min_periods {min_periods} is above window "
            f"{window}; no window can hold that many "
            "observations, so every output would be null")
    else:
        stated_min = min_periods
    if nulls not in _ROLLING_NULLS:
        raise ValueError(
            f"nulls must be one of {_ROLLING_NULLS}, "
            f"got {nulls!r}")
    if isinstance(rel_tol, bool) \
            or _as_fraction(rel_tol) is None or rel_tol < 0:
        raise ValueError("rel_tol must be a finite number >= 0")
    return cols, stated_min


def _rolling_expected(values, op):
    """Exact Fraction aggregate of the contributing values.
    Count counts the contributing observations themselves,
    which under nulls="skip" is the non-null values in the
    window, as in aggregation."""
    if op == "count":
        return Fraction(len(values))
    if op == "sum":
        return sum(values, Fraction(0))
    if op == "mean":
        return sum(values, Fraction(0)) / len(values)
    if op == "min":
        return min(values)
    return max(values)


def _rolling_scan(rows, value_col, output_col, window, op,
                  cols, include_current, min_periods, nulls,
                  rel_tol):
    """(stats, first malformed counterexample). Every row is
    scanned even after a violation, so counts describe the
    whole batch, and a malformed row anywhere is reported
    before any window violation: shape first, then values.
    A row whose window holds a value that cannot contribute
    (an invalid value, or a null under nulls="fail") is
    counted unjudged rather than judged against a window
    nobody stated."""
    stats = {
        "rows": len(rows), "groups": 0,
        "computed_rows": 0, "warmup_rows": 0,
        "unjudged_rows": 0, "null_inputs": 0,
        "mismatches": 0, "warmup_violations": 0,
        "missing_outputs": 0, "null_violations": 0,
        "invalid_values": 0,
        "violations": 0, "first_violation": None,
        "largest_abs_difference": None,
    }
    stated = {"window": window, "op": op,
              "include_current": include_current,
              "min_periods": min_periods, "nulls": nulls}
    violations = []
    groups = {}
    malformed = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            if malformed is None:
                malformed = {"reason": "row is not a dict",
                             "row": i}
            continue
        missing = [col for col in cols + [value_col,
                                          output_col]
                   if col not in row]
        if missing:
            if malformed is None:
                malformed = {"reason": "missing column",
                             "row": i, "column": missing[0]}
            continue
        group = {col: repr(row[col]) for col in cols}
        base = {"row": i, "group": group,
                "value_column": value_col,
                "output_column": output_col,
                "stated": dict(stated)}
        if any(isinstance(row[col], float)
               and math.isnan(row[col]) for col in cols):
            violations.append({
                "reason": "group value is NaN, which names "
                          "no group a rolling window can "
                          "belong to",
                **base})
            stats["unjudged_rows"] += 1
            continue
        raw = row[value_col]
        value = None
        bad = False
        if raw is None:
            stats["null_inputs"] += 1
            if nulls == "fail":
                stats["null_violations"] += 1
                violations.append({
                    "reason": "value is null and the stated "
                              "null policy is fail (clean or "
                              "impute first, or state "
                              "nulls=\"skip\" so nulls occupy "
                              "a window slot without "
                              "contributing)",
                    "column": value_col, "value": repr(raw),
                    **base})
                bad = True
        else:
            value = _as_fraction(raw)
            if value is None:
                stats["invalid_values"] += 1
                violations.append({
                    "reason": "value is not a finite number "
                              "(a bool, string, NaN, or "
                              "infinity is not skipped the "
                              "way a stated null is)",
                    "column": value_col, "value": repr(raw),
                    **base})
                bad = True
        key = tuple(repr(row[col]) for col in cols)
        groups.setdefault(key, []).append({
            "row": i, "group": group, "value": value,
            "bad": bad, "actual": row[output_col],
        })
    stats["groups"] = len(groups)
    for items in groups.values():
        for pos, item in enumerate(items):
            end = pos + 1 if include_current else pos
            window_items = items[max(0, end - window):end]
            base = {
                "row": item["row"], "group": item["group"],
                "value_column": value_col,
                "output_column": output_col,
                "window_rows": [entry["row"]
                                for entry in window_items],
                "actual": repr(item["actual"]),
                "stated": dict(stated),
            }
            if any(entry["bad"] for entry in window_items):
                stats["unjudged_rows"] += 1
                continue
            values = [entry["value"] for entry in window_items
                      if entry["value"] is not None]
            base["observations"] = len(values)
            if len(values) < min_periods:
                stats["warmup_rows"] += 1
                base["expected"] = None
                if item["actual"] is not None:
                    stats["warmup_violations"] += 1
                    violations.append({
                        "reason": "rolling output is not "
                                  "null during warm-up "
                                  "(the window holds fewer "
                                  "than the stated "
                                  "min_periods observations, "
                                  "so a partial window or a "
                                  "filled zero is dressed as "
                                  "a full history; state a "
                                  "smaller min_periods when "
                                  "a partial window is "
                                  "legitimate)",
                        **base})
                continue
            stats["computed_rows"] += 1
            expected = _rolling_expected(values, op)
            base["expected"] = _expected_repr(expected)
            if item["actual"] is None:
                stats["missing_outputs"] += 1
                violations.append({
                    "reason": "rolling output is null where "
                              "the stated window holds "
                              "enough history to compute "
                              "(warm-up nulls past the "
                              "warm-up, or a window stated "
                              "wider than the one computed)",
                    **base})
            elif not _measure_matches(expected, item["actual"],
                                      rel_tol):
                stats["mismatches"] += 1
                actual = _as_fraction(item["actual"])
                if actual is not None:
                    difference = abs(actual - expected)
                    if stats["largest_abs_difference"] is None \
                            or difference > stats[
                                "largest_abs_difference"]:
                        stats["largest_abs_difference"] = \
                            difference
                violations.append({
                    "reason": "rolling output does not "
                              "recompute from the stated "
                              "window (a window including "
                              "the current row, a centered "
                              "or lookahead window, an off "
                              "by one window, or history "
                              "leaking across a group "
                              "boundary all land here)",
                    **base})
    stats["violations"] = len(violations)
    if violations:
        stats["first_violation"] = min(
            enumerate(violations),
            key=lambda pair: (pair[1]["row"], pair[0]))[1]
    return stats, malformed


def _rolling_summary(stats):
    return {key: value for key, value in stats.items()
            if key != "first_violation"} | {
            "first_violation_row": (
                None if stats["first_violation"] is None
                else stats["first_violation"]["row"])}


def rolling_stats(rows, value_col, output_col, window,
                  op="sum", group_cols=None,
                  include_current=False, min_periods=None,
                  nulls="skip", rel_tol=1e-9):
    """Exact rolling arithmetic over rows of dicts, computed
    without a verdict: the group count, computed, warm-up,
    and unjudged row counts, null input count, mismatch,
    warm-up violation, missing output, null violation, and
    invalid value counts with the first violating row, and
    the largest absolute difference between an output and
    its recomputed window as an exact Fraction, so a window
    drifting off by a little is visible before it is off by
    a lot. Raises ValueError for a bad rolling statement or
    malformed rows; use ``rolling_ok`` when malformed rows
    should be a FAILED verdict instead."""
    cols, stated_min = _validate_rolling_args(
        value_col, output_col, window, op, group_cols,
        include_current, min_periods, nulls, rel_tol, False)
    rows = list(rows)
    stats, malformed = _rolling_scan(
        rows, value_col, output_col, window, op, cols,
        include_current, stated_min, nulls, rel_tol)
    if malformed is not None:
        raise ValueError(
            f"{malformed['reason']} at row {malformed['row']}")
    return _rolling_summary(stats)


def _rolling_verdict(rows, value_col, output_col, window, op,
                     cols, include_current, min_periods,
                     nulls, rel_tol, allow_empty):
    """(ok, counterexample, summary). Shared by the
    predicate, the direct checker, and the contract factory
    so all three mean exactly the same thing by rolling."""
    rows = list(rows)
    stats, malformed = _rolling_scan(
        rows, value_col, output_col, window, op, cols,
        include_current, min_periods, nulls, rel_tol)
    if malformed is not None:
        return False, malformed, None
    summary = _rolling_summary(stats)
    evidence = {"rows": len(rows), "groups": stats["groups"],
                "computed_rows": stats["computed_rows"],
                "warmup_rows": stats["warmup_rows"],
                "violations": stats["violations"]}
    if not rows and not allow_empty:
        return False, {
            "reason": "no rows: an empty batch carries no "
                      "evidence that the rolling output "
                      "summarizes the stated window (state "
                      "allow_empty=True when an empty batch "
                      "is legitimate)",
            **evidence}, summary
    if stats["first_violation"] is not None:
        return False, {**stats["first_violation"],
                       **evidence}, summary
    return True, None, summary


def rolling_ok(rows, value_col, output_col, window, op="sum",
               group_cols=None, include_current=False,
               min_periods=None, nulls="skip", rel_tol=1e-9,
               allow_empty=False):
    """Predicate form: (True, None) when every row's
    ``output_col`` is exactly the stated rolling aggregate
    of ``value_col``, else (False, counterexample) naming
    the row, its group, the window rows, and the expected
    and actual outputs, with the whole batch violation
    count.

    The window is the previous ``window`` rows of the same
    group in row order, or the current row and the
    ``window - 1`` before it when ``include_current=True``
    states so. The default excludes the current row, so a
    feature computed with a centered window, a lookahead
    window, or the current row folded in fails against the
    stated history, and so does a window one row too wide
    or too narrow and history leaking across a group
    boundary. Rows are judged in the order given and never
    reordered: sort by the event time first, because row
    order is the statement. ``group_cols`` is a column name
    or sequence of names naming whose history it is (a
    store, a customer, a device); with none stated, the
    whole table is one group. Group values compare by
    repr, so 1, True, 1.0, and "1" are four different
    groups, a None group is a group like any other, and a
    NaN group value fails. ``op`` is one of sum, count,
    mean, min, max, recomputed in exact rational
    arithmetic; float outputs may differ by ``rel_tol``
    relative, because a mean like 5/3 has no exact float
    form, and int outputs must be exact, as in aggregation.

    ``min_periods`` states how many contributing
    observations a window must hold before the output may
    be a number, the full window by default. Below it the
    output must be null, so a warm-up row filled with zero
    or a partial mean fails; state a smaller
    ``min_periods`` when a partial window is legitimate,
    and a null past the warm-up fails the other way.
    ``nulls="skip"`` states that a null value occupies a
    window slot without contributing, so it counts toward
    neither the aggregate nor ``min_periods``, and count
    counts the non-null values in the window.
    ``nulls="fail"`` states that any null value fails with
    its row named. A bool, string, NaN, or infinity fails
    under either policy instead of being skipped, and a
    missing column fails however the values look. An empty
    batch fails as no evidence unless ``allow_empty=True``
    states that empty is legitimate here, and a batch
    where every row is warm-up carries no computed output,
    which the stats and report name. A correct window is
    not thereby a correct feature: the values summarized
    can be wrong, the rows can be in the wrong order
    before they arrive, and history before the first row
    given is outside what these rows can settle."""
    cols, stated_min = _validate_rolling_args(
        value_col, output_col, window, op, group_cols,
        include_current, min_periods, nulls, rel_tol,
        allow_empty)
    ok, counterexample, _ = _rolling_verdict(
        rows, value_col, output_col, window, op, cols,
        include_current, stated_min, nulls, rel_tol,
        allow_empty)
    return ok, counterexample


def rolling_contract(value_col, output_col, window, op="sum",
                     group_cols=None, include_current=False,
                     min_periods=None, nulls="skip",
                     rel_tol=1e-9, allow_empty=False,
                     name="rolling"):
    """Contract for fn(rows, ...) -> rows, where the output
    carries the stated rolling aggregate of ``value_col``
    under ``output_col``: a feature step whose trailing
    window excludes the current row unless stated, warms up
    null, and never borrows history across a group. The
    statement is snapshotted when the contract is built, so
    later mutation cannot rewrite it, and a
    self-contradicting statement raises ValueError there
    instead of failing every check later. The input batch
    must be dict rows carrying the group and value columns;
    that precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed
    batch that fails for the wrong reason. The output is
    judged against the values the output itself carries,
    so a step that rewrites the value column and summarizes
    the rewrite passes here; pair it with a conservation
    statement about the input when the function is supposed
    to pass values through, as the worked example does."""
    cols, stated_min = _validate_rolling_args(
        value_col, output_col, window, op, group_cols,
        include_current, min_periods, nulls, rel_tol,
        allow_empty)
    # Snapshot the normalized statement, not the raw
    # arguments, so a generator stated for group columns is
    # consumed once here and cannot be exhausted before a
    # later check.
    snapshot = copy.deepcopy(
        (value_col, output_col, window, op, cols or None,
         include_current, stated_min, nulls, rel_tol,
         allow_empty))
    required = cols + [value_col]

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        return all(isinstance(row, dict)
                   and all(col in row for col in required)
                   for row in rows)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        (stated_value, stated_output, stated_window,
         stated_op, stated_groups, stated_current,
         stated_min_periods, stated_nulls, stated_tol,
         stated_empty) = snapshot
        ok, _ = rolling_ok(
            result, stated_value, stated_output,
            stated_window, op=stated_op,
            group_cols=stated_groups,
            include_current=stated_current,
            min_periods=stated_min_periods,
            nulls=stated_nulls, rel_tol=stated_tol,
            allow_empty=stated_empty)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_rolling(rows, value_col, output_col, window,
                  op="sum", group_cols=None,
                  include_current=False, min_periods=None,
                  nulls="skip", rel_tol=1e-9,
                  allow_empty=False) -> Report:
    """Exact rolling check over rows you already have. The
    notes carry the group, computed, warm-up, and unjudged
    row counts, the null input, mismatch, warm-up
    violation, and missing output counts, and name a batch
    with no computed row as carrying no evidence about the
    window. Verdict TESTED is exact over these rows and
    silent about the next batch, same as the other direct
    checkers."""
    cols, stated_min = _validate_rolling_args(
        value_col, output_col, window, op, group_cols,
        include_current, min_periods, nulls, rel_tol,
        allow_empty)
    rows = list(rows)
    ok, counterexample, summary = _rolling_verdict(
        rows, value_col, output_col, window, op, cols,
        include_current, stated_min, nulls, rel_tol,
        allow_empty)
    report = _direct_report(
        "check_rolling", ok, counterexample, len(rows),
        "exact over the rows given; a correct window is not "
        "thereby a correct feature (the values summarized "
        "can be wrong, the rows can arrive in the wrong "
        "order, and history before the first row given is "
        "outside what these rows can settle), and future "
        "rows are not covered")
    if summary is not None:
        report.notes.append(
            f"rolling: rows={summary['rows']} "
            f"groups={summary['groups']} "
            f"computed_rows={summary['computed_rows']} "
            f"warmup_rows={summary['warmup_rows']} "
            f"unjudged_rows={summary['unjudged_rows']} "
            f"null_inputs={summary['null_inputs']} "
            f"mismatches={summary['mismatches']} "
            f"warmup_violations="
            f"{summary['warmup_violations']} "
            f"missing_outputs={summary['missing_outputs']} "
            f"violations={summary['violations']}")
        if summary["computed_rows"] == 0 and rows:
            report.notes.append(
                "rolling: no row holds enough history to "
                "compute, so the window carries no "
                "evidence here")
    return report


# --- lag feature ------------------------------------------------------
# Rolling recomputes an aggregate over a stated window, but the
# simplest history feature is a copy: yesterday's value carried
# onto today's row. Forgetting the shift copies the current row,
# which is the target wearing a feature name. Shifting the wrong
# way copies tomorrow. Shifting across a group boundary gives a
# new store the last store's yesterday, and filling the first row
# with zero dresses no history as a real value. This family states
# the distance and the group, then judges every output against
# the exact source row it claims to copy.

def _validate_lag_args(value_col, output_col, periods,
                       group_cols, allow_empty):
    """Group columns, or ValueError. A statement that
    contradicts itself (a lag of no rows, which would copy
    the current row by definition, or an output column that
    would overwrite the value or a group column) raises here
    instead of failing every batch."""
    for label, col in (("value_col", value_col),
                       ("output_col", output_col)):
        if not isinstance(col, str) or not col:
            raise ValueError(
                f"{label} must be a column name, got {col!r}")
    if value_col == output_col:
        raise ValueError(
            f"output_col {output_col!r} is also the value "
            "column; state the column the lagged value is "
            "carried under, beside the values it copies")
    if isinstance(periods, bool) \
            or not isinstance(periods, int) or periods < 1:
        raise ValueError(
            "periods must be a positive row count, "
            f"got {periods!r}; a lag of zero rows copies "
            "the current row, which is not history")
    cols = []
    if group_cols is not None:
        if isinstance(group_cols, str):
            cols = [group_cols]
        elif isinstance(group_cols, (bytes, dict)) \
                or not hasattr(group_cols, "__iter__"):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        else:
            cols = list(group_cols)
        if not cols or not all(
                isinstance(col, str) and col for col in cols):
            raise ValueError(
                "group_cols must be a column name or a "
                "non-empty sequence of column names")
        if len(set(cols)) != len(cols):
            raise ValueError("group columns must not repeat")
        for col in (value_col, output_col):
            if col in cols:
                raise ValueError(
                    f"group column {col!r} is also the value "
                    "or output column")
    if not isinstance(allow_empty, bool):
        raise ValueError(
            f"allow_empty must be True or False, "
            f"got {allow_empty!r}")
    return cols


def _lag_same(expected, actual):
    """Exact copy: same type and equal value, so 1, True,
    1.0, and "1" are four different copied values, as group
    values are four different groups."""
    if type(expected) is not type(actual):
        return False
    try:
        return bool(expected == actual)
    except Exception:
        return False


def _lag_scan(rows, value_col, output_col, periods, cols):
    """(stats, first malformed counterexample). Every row is
    scanned even after a violation, so counts describe the
    whole batch, and a malformed row anywhere is reported
    before any lag violation: shape first, then values."""
    stats = {
        "rows": len(rows), "groups": 0,
        "computed_rows": 0, "warmup_rows": 0,
        "unjudged_rows": 0, "null_sources": 0,
        "mismatches": 0, "warmup_violations": 0,
        "missing_outputs": 0, "invalid_values": 0,
        "violations": 0, "first_violation": None,
    }
    stated = {"periods": periods}
    violations = []
    groups = {}
    malformed = None
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            if malformed is None:
                malformed = {"reason": "row is not a dict",
                             "row": i}
            continue
        missing = [col for col in cols + [value_col,
                                          output_col]
                   if col not in row]
        if missing:
            if malformed is None:
                malformed = {"reason": "missing column",
                             "row": i, "column": missing[0]}
            continue
        group = {col: repr(row[col]) for col in cols}
        base = {"row": i, "group": group,
                "value_column": value_col,
                "output_column": output_col,
                "stated": dict(stated)}
        if any(isinstance(row[col], float)
               and math.isnan(row[col]) for col in cols):
            violations.append({
                "reason": "group value is NaN, which names "
                          "no group a lag can belong to",
                **base})
            stats["unjudged_rows"] += 1
            continue
        raw = row[value_col]
        bad = isinstance(raw, float) and math.isnan(raw)
        if bad:
            stats["invalid_values"] += 1
            violations.append({
                "reason": "value is NaN, which names no "
                          "value a later row can copy "
                          "(state null for a missing value, "
                          "so warm-up and missing stay "
                          "distinguishable)",
                "column": value_col, "value": repr(raw),
                **base})
        if raw is None:
            stats["null_sources"] += 1
        key = tuple(repr(row[col]) for col in cols)
        groups.setdefault(key, []).append({
            "row": i, "group": group, "value": raw,
            "bad": bad, "actual": row[output_col],
        })
    stats["groups"] = len(groups)
    for items in groups.values():
        for pos, item in enumerate(items):
            source = (items[pos - periods]
                      if pos >= periods else None)
            base = {
                "row": item["row"], "group": item["group"],
                "value_column": value_col,
                "output_column": output_col,
                "source_row": (None if source is None
                               else source["row"]),
                "actual": repr(item["actual"]),
                "stated": dict(stated),
            }
            if source is None:
                stats["warmup_rows"] += 1
                base["expected"] = None
                if item["actual"] is not None:
                    stats["warmup_violations"] += 1
                    violations.append({
                        "reason": "lag output is not null "
                                  "during warm-up (the "
                                  "group holds fewer than "
                                  "the stated periods of "
                                  "history, so a filled "
                                  "zero or a value borrowed "
                                  "from another group is "
                                  "dressed as history)",
                        **base})
                continue
            if source["bad"]:
                stats["unjudged_rows"] += 1
                continue
            stats["computed_rows"] += 1
            expected = source["value"]
            base["expected"] = repr(expected)
            if expected is not None \
                    and item["actual"] is None:
                stats["missing_outputs"] += 1
                violations.append({
                    "reason": "lag output is null where "
                              "the stated source row holds "
                              "a value (warm-up nulls past "
                              "the warm-up, or a lag stated "
                              "longer than the one "
                              "computed)",
                    **base})
            elif not _lag_same(expected, item["actual"]):
                stats["mismatches"] += 1
                violations.append({
                    "reason": "lag output is not an exact "
                              "copy of the stated source "
                              "row (a forgotten shift "
                              "copies the current row, a "
                              "shift the wrong way copies "
                              "a future row, and history "
                              "leaking across a group "
                              "boundary all land here)",
                    **base})
    stats["violations"] = len(violations)
    if violations:
        stats["first_violation"] = min(
            enumerate(violations),
            key=lambda pair: (pair[1]["row"], pair[0]))[1]
    return stats, malformed


def _lag_summary(stats):
    return {key: value for key, value in stats.items()
            if key != "first_violation"} | {
            "first_violation_row": (
                None if stats["first_violation"] is None
                else stats["first_violation"]["row"])}


def lag_stats(rows, value_col, output_col, periods=1,
              group_cols=None):
    """Exact lag arithmetic over rows of dicts, computed
    without a verdict: the group count, computed, warm-up,
    and unjudged row counts, null source count, mismatch,
    warm-up violation, missing output, and invalid value
    counts with the first violating row. Raises ValueError
    for a bad lag statement or malformed rows; use
    ``lag_ok`` when malformed rows should be a FAILED
    verdict instead."""
    cols = _validate_lag_args(value_col, output_col, periods,
                              group_cols, False)
    rows = list(rows)
    stats, malformed = _lag_scan(rows, value_col, output_col,
                                 periods, cols)
    if malformed is not None:
        raise ValueError(
            f"{malformed['reason']} at row {malformed['row']}")
    return _lag_summary(stats)


def _lag_verdict(rows, value_col, output_col, periods, cols,
                 allow_empty):
    """(ok, counterexample, summary). Shared by the
    predicate, the direct checker, and the contract factory
    so all three mean exactly the same thing by lag."""
    rows = list(rows)
    stats, malformed = _lag_scan(rows, value_col, output_col,
                                 periods, cols)
    if malformed is not None:
        return False, malformed, None
    summary = _lag_summary(stats)
    evidence = {"rows": len(rows), "groups": stats["groups"],
                "computed_rows": stats["computed_rows"],
                "warmup_rows": stats["warmup_rows"],
                "violations": stats["violations"]}
    if not rows and not allow_empty:
        return False, {
            "reason": "no rows: an empty batch carries no "
                      "evidence that the lag output copies "
                      "the stated source row (state "
                      "allow_empty=True when an empty batch "
                      "is legitimate)",
            **evidence}, summary
    if stats["first_violation"] is not None:
        return False, {**stats["first_violation"],
                       **evidence}, summary
    return True, None, summary


def lag_ok(rows, value_col, output_col, periods=1,
           group_cols=None, allow_empty=False):
    """Predicate form: (True, None) when every row's
    ``output_col`` is exactly the ``value_col`` of the row
    ``periods`` rows earlier in the same group, else
    (False, counterexample) naming the row, its group, the
    source row, and the expected and actual outputs, with
    the whole batch violation count.

    Rows are judged in the order given and never reordered:
    sort by the event time first, because row order is the
    statement. ``group_cols`` is a column name or sequence
    of names naming whose history it is (a store, a
    customer, a device); with none stated, the whole table
    is one group. Group values compare by repr, so 1, True,
    1.0, and "1" are four different groups, a None group is
    a group like any other, and a NaN group value fails.
    The first ``periods`` rows of each group are warm-up
    and must carry null, so a filled zero or a value
    borrowed from the previous group fails. A null source
    value copies as null and counts as computed, which
    keeps missing history distinguishable from no history
    in the stats; a NaN source value fails, since it names
    no value a later row can copy. The copy is exact, same
    type and equal value, so a lag that casts 1 to 1.0 or
    True fails. An empty batch fails as no evidence unless
    ``allow_empty=True`` states that empty is legitimate
    here, and a batch where every row is warm-up carries
    no computed output, which the stats and report name.
    A correct lag is not thereby a correct feature: the
    values copied can be wrong, the rows can be in the
    wrong order before they arrive, and history before the
    first row given is outside what these rows can settle."""
    cols = _validate_lag_args(value_col, output_col, periods,
                              group_cols, allow_empty)
    ok, counterexample, _ = _lag_verdict(
        rows, value_col, output_col, periods, cols,
        allow_empty)
    return ok, counterexample


def lag_contract(value_col, output_col, periods=1,
                 group_cols=None, allow_empty=False,
                 name="lag"):
    """Contract for fn(rows, ...) -> rows, where the output
    carries the stated lag of ``value_col`` under
    ``output_col``: a history feature that copies the row
    the stated distance back in the same group, warms up
    null, and never borrows across a group boundary. The
    statement is snapshotted when the contract is built, so
    later mutation cannot rewrite it, and a
    self-contradicting statement raises ValueError there
    instead of failing every check later. The input batch
    must be dict rows carrying the group and value columns;
    that precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed
    batch that fails for the wrong reason. The output is
    judged against the values the output itself carries,
    so a step that rewrites the value column and lags the
    rewrite passes here; pair it with a conservation
    statement about the input when the function is supposed
    to pass values through, as the worked example does."""
    cols = _validate_lag_args(value_col, output_col, periods,
                              group_cols, allow_empty)
    snapshot = copy.deepcopy(
        (value_col, output_col, periods, cols or None,
         allow_empty))
    required = cols + [value_col]

    def requires(rows, *rest):
        if not isinstance(rows, list):
            return False
        return all(isinstance(row, dict)
                   and all(col in row for col in required)
                   for row in rows)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        (stated_value, stated_output, stated_periods,
         stated_groups, stated_empty) = snapshot
        ok, _ = lag_ok(result, stated_value, stated_output,
                       periods=stated_periods,
                       group_cols=stated_groups,
                       allow_empty=stated_empty)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_lag(rows, value_col, output_col, periods=1,
              group_cols=None, allow_empty=False) -> Report:
    """Exact lag check over rows you already have. The notes
    carry the group, computed, warm-up, and unjudged row
    counts, the null source, mismatch, warm-up violation,
    and missing output counts, and name a batch with no
    computed row as carrying no evidence about the lag.
    Verdict TESTED is exact over these rows and silent
    about the next batch, same as the other direct
    checkers."""
    cols = _validate_lag_args(value_col, output_col, periods,
                              group_cols, allow_empty)
    rows = list(rows)
    ok, counterexample, summary = _lag_verdict(
        rows, value_col, output_col, periods, cols,
        allow_empty)
    report = _direct_report(
        "check_lag", ok, counterexample, len(rows),
        "exact over the rows given; a correct lag is not "
        "thereby a correct feature (the values copied can "
        "be wrong, the rows can arrive in the wrong order, "
        "and history before the first row given is outside "
        "what these rows can settle), and future rows are "
        "not covered")
    if summary is not None:
        report.notes.append(
            f"lag: rows={summary['rows']} "
            f"groups={summary['groups']} "
            f"computed_rows={summary['computed_rows']} "
            f"warmup_rows={summary['warmup_rows']} "
            f"unjudged_rows={summary['unjudged_rows']} "
            f"null_sources={summary['null_sources']} "
            f"mismatches={summary['mismatches']} "
            f"warmup_violations="
            f"{summary['warmup_violations']} "
            f"missing_outputs={summary['missing_outputs']} "
            f"violations={summary['violations']}")
        if summary["computed_rows"] == 0 and rows:
            report.notes.append(
                "lag: no row holds enough history to "
                "compute, so the lag carries no evidence "
                "here")
    return report


# --- categorical drift ------------------------------------------------
# Numeric drift has bins and quantiles. A category column has
# neither, and it breaks in its own three ways. An upstream
# rename ("card" becomes "CARD") invents a category no encoder
# was fitted on, and a one-hot step quietly maps it to all
# zeros. A filter or a retired code makes a category vanish,
# and every segment report for it reads zero instead of
# missing. Or the mix itself walks: no new label, no missing
# label, but half the batch is suddenly one category. Domain
# contracts judge values against a stated allowed list and
# numeric drift judges numbers against a reference batch;
# neither compares the category shares of two batches, so all
# three pass both and fail here.
#
# The measures are exact fractions over the two batches given.
# The unseen fraction is the share of current rows carrying a
# category the reference never carried. The vanished fraction
# is the share of reference rows carrying a category the
# current batch no longer carries, checked only when a bound
# is stated, because a rare category missing from a small
# batch can be ordinary sampling. Total variation distance is
# half the sum of absolute share changes over every category
# on either side: the share of the batch that would have to
# change category to restore the reference mix. It catches a
# mix shift that invents and retires nothing. The bounds are
# the contract, stated by whoever writes it; no significance
# test is computed or implied, and a batch below min_rows
# fails as insufficient evidence rather than passing quietly.
#
# Category values compare by repr, as group values do
# elsewhere in this module, so 1, True, 1.0, and "1" are four
# different categories and an upstream cast is a rename this
# check can see. None is a category like any other, so a null
# surge is mix shift, not skipped rows. NaN names no category
# and fails, as do containers: a list or dict in a category
# column is a shape bug, not a label. The check is univariate
# per stated column; two columns can keep their own mixes
# while their combinations change, and this check will not
# see it. Whether the reference batch itself was the right
# reference is a claim no row check can settle.

def _validate_category_drift_args(columns, max_unseen_fraction,
                                  max_vanished_fraction,
                                  max_total_variation,
                                  min_rows):
    if isinstance(columns, str):
        cols = [columns]
    else:
        if isinstance(columns, (bytes, dict)) \
                or not hasattr(columns, "__iter__"):
            raise ValueError(
                "columns must be a column name or a "
                "non-empty sequence of column names")
        cols = list(columns)
    if not cols or not all(isinstance(c, str) and c
                           for c in cols):
        raise ValueError("columns must be a column name or a "
                         "non-empty sequence of column names")
    if len(set(cols)) != len(cols):
        raise ValueError("columns must not repeat a column")
    for name, bound in (
            ("max_unseen_fraction", max_unseen_fraction),
            ("max_vanished_fraction", max_vanished_fraction),
            ("max_total_variation", max_total_variation)):
        if bound is None and name == "max_vanished_fraction":
            continue
        exact = _as_fraction(bound)
        if exact is None or not 0 <= exact <= 1:
            raise ValueError(
                f"{name} must be a finite number between "
                f"0 and 1, got {bound!r}; it is a share of "
                "a batch, so a bound outside that range "
                "states nothing")
    if isinstance(min_rows, bool) \
            or not isinstance(min_rows, int) or min_rows < 1:
        raise ValueError("min_rows must be an int >= 1")
    return cols


def _category_problem(value):
    """Why a value names no category, or None. Scalars only:
    a string, int, bool, finite float, or None. Containers
    are shape bugs, and NaN and infinity name no label a
    later batch can repeat."""
    if value is None or isinstance(value, (str, bool, int)):
        return None
    if isinstance(value, float):
        if math.isfinite(value):
            return None
        return "category value is NaN or infinite, which " \
               "names no category a later batch can repeat"
    return "category value is not a scalar label (string, " \
           "int, bool, finite float, or null)"


def _category_counts(rows, cols, side):
    """(counts, counterexample): counts maps each column to
    {repr: {"count": n, "first_row": i}} in first-seen
    order, so an unseen category names the row it first
    arrived on."""
    counts = {col: {} for col in cols}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return None, {"reason": f"{side} row is not a dict",
                          "row": i}
        for col in cols:
            if col not in row:
                return None, {
                    "reason": f"{side} row missing column",
                    "row": i, "column": col}
            problem = _category_problem(row[col])
            if problem is not None:
                return None, {
                    "reason": f"{side} {problem}",
                    "row": i, "column": col,
                    "value": repr(row[col])}
            key = repr(row[col])
            entry = counts[col].setdefault(
                key, {"count": 0, "first_row": i})
            entry["count"] += 1
    return counts, None


def _column_category_drift(reference_counts, current_counts,
                           reference_rows, current_rows):
    """Exact shares and distances for one column. Fractions
    stay exact until the stats dict turns them into floats;
    the verdict compares the fractions, so a share exactly
    at a stated bound passes on arithmetic, not on float
    rounding."""
    keys = list(reference_counts) + [
        key for key in current_counts
        if key not in reference_counts]
    per_category = {}
    unseen = []
    vanished = []
    unseen_rows = 0
    vanished_rows = 0
    variation = Fraction(0)
    worst_key = None
    worst_shift = Fraction(-1)
    for key in keys:
        ref_entry = reference_counts.get(key)
        cur_entry = current_counts.get(key)
        ref_count = 0 if ref_entry is None \
            else ref_entry["count"]
        cur_count = 0 if cur_entry is None \
            else cur_entry["count"]
        ref_share = Fraction(ref_count, reference_rows)
        cur_share = Fraction(cur_count, current_rows)
        shift = abs(cur_share - ref_share)
        variation += shift
        if shift > worst_shift:
            worst_shift = shift
            worst_key = key
        per_category[key] = {
            "reference_count": ref_count,
            "current_count": cur_count,
            "reference_share": float(ref_share),
            "current_share": float(cur_share),
            "share_shift": float(cur_share - ref_share),
        }
        if ref_entry is None:
            unseen_rows += cur_count
            unseen.append({
                "category": key,
                "current_count": cur_count,
                "current_share": float(cur_share),
                "first_row": cur_entry["first_row"],
            })
        if cur_entry is None:
            vanished_rows += ref_count
            vanished.append({
                "category": key,
                "reference_count": ref_count,
                "reference_share": float(ref_share),
                "first_row": ref_entry["first_row"],
            })
    # Largest first, so a capped counterexample still names
    # the categories carrying the most rows.
    unseen.sort(key=lambda e: (-e["current_count"],
                               e["first_row"]))
    vanished.sort(key=lambda e: (-e["reference_count"],
                                 e["first_row"]))
    return {
        "reference_categories": len(reference_counts),
        "current_categories": len(current_counts),
        "unseen_categories": unseen,
        "vanished_categories": vanished,
        "unseen_fraction": float(
            Fraction(unseen_rows, current_rows)),
        "vanished_fraction": float(
            Fraction(vanished_rows, reference_rows)),
        "total_variation": float(variation / 2),
        "max_share_shift_category": worst_key,
        "max_share_shift": float(worst_shift),
        "per_category": per_category,
        "_unseen_exact": Fraction(unseen_rows, current_rows),
        "_vanished_exact": Fraction(vanished_rows,
                                    reference_rows),
        "_variation_exact": variation / 2,
    }


def category_drift_stats(reference, current, columns):
    """Exact categorical drift arithmetic over two batches
    of dict rows, computed without a verdict: per stated
    column, the category counts and shares on both sides,
    the unseen categories with the current row each first
    arrived on, the vanished categories, the unseen and
    vanished fractions, total variation distance between
    the two mixes, and the category whose share moved
    most. Raises ValueError for bad arguments or malformed
    rows; use ``category_drift_ok`` when malformed rows
    should be a FAILED verdict instead of an exception."""
    cols = _validate_category_drift_args(columns, 0.0, None,
                                         0.0, 1)
    reference, current = list(reference), list(current)
    if not reference or not current:
        raise ValueError("reference and current must both "
                         "be non-empty")
    extracted = {}
    for rows, side in ((reference, "reference"),
                       (current, "current")):
        counts, bad = _category_counts(rows, cols, side)
        if bad:
            raise ValueError(
                f"{bad['reason']} at row {bad['row']}")
        extracted[side] = counts
    stats = {}
    for col in cols:
        column = _column_category_drift(
            extracted["reference"][col],
            extracted["current"][col],
            len(reference), len(current))
        for exact in ("_unseen_exact", "_vanished_exact",
                      "_variation_exact"):
            del column[exact]
        stats[col] = column
    return {
        "columns": cols,
        "reference_rows": len(reference),
        "current_rows": len(current),
        "per_column": stats,
    }


def _category_drift_verdict(reference, current, columns,
                            max_unseen_fraction,
                            max_vanished_fraction,
                            max_total_variation, min_rows):
    """(ok, counterexample, stats). Shared by the predicate,
    the direct checker, and the contract factory so all
    three mean exactly the same thing by categorical drift
    within bounds."""
    cols = _validate_category_drift_args(
        columns, max_unseen_fraction, max_vanished_fraction,
        max_total_variation, min_rows)
    reference, current = list(reference), list(current)
    extracted = {}
    for rows, side in ((reference, "reference"),
                       (current, "current")):
        counts, bad = _category_counts(rows, cols, side)
        if bad:
            return False, bad, None
        extracted[side] = counts
    if len(reference) < min_rows or len(current) < min_rows:
        return False, {
            "reason": "insufficient rows to measure "
                      "categorical drift (below min_rows); "
                      "a small batch passing would be "
                      "noise, not evidence",
            "reference_rows": len(reference),
            "current_rows": len(current),
            "min_rows": min_rows}, None
    stats = category_drift_stats(reference, current, cols)
    for col in cols:
        column = _column_category_drift(
            extracted["reference"][col],
            extracted["current"][col],
            len(reference), len(current))
        evidence = {
            "column": col,
            "reference_rows": len(reference),
            "current_rows": len(current),
            "reference_categories":
                column["reference_categories"],
            "current_categories":
                column["current_categories"],
            "unseen_fraction": repr(
                column["unseen_fraction"]),
            "vanished_fraction": repr(
                column["vanished_fraction"]),
            "total_variation": repr(
                column["total_variation"]),
        }
        if column["_unseen_exact"] > _as_fraction(
                max_unseen_fraction):
            return False, {
                "reason": "categorical drift: unseen "
                          "categories above the stated "
                          "maximum share of the current "
                          "batch (an upstream rename or a "
                          "new code no encoder was fitted "
                          "on lands here)",
                **evidence,
                "max_unseen_fraction": repr(
                    max_unseen_fraction),
                "unseen_categories":
                    column["unseen_categories"][:10],
                "unseen_category_count": len(
                    column["unseen_categories"]),
            }, stats
        if max_vanished_fraction is not None \
                and column["_vanished_exact"] \
                > _as_fraction(max_vanished_fraction):
            return False, {
                "reason": "categorical drift: vanished "
                          "categories above the stated "
                          "maximum share of the reference "
                          "batch (a filter dropping a "
                          "segment or a retired code lands "
                          "here, and its reports read zero "
                          "instead of missing)",
                **evidence,
                "max_vanished_fraction": repr(
                    max_vanished_fraction),
                "vanished_categories":
                    column["vanished_categories"][:10],
                "vanished_category_count": len(
                    column["vanished_categories"]),
            }, stats
        if column["_variation_exact"] > _as_fraction(
                max_total_variation):
            return False, {
                "reason": "categorical drift: total "
                          "variation distance between the "
                          "category mixes above the stated "
                          "maximum (the mix walked even "
                          "though no label is new or "
                          "missing)",
                **evidence,
                "max_total_variation": repr(
                    max_total_variation),
                "max_share_shift_category":
                    column["max_share_shift_category"],
                "max_share_shift": repr(
                    column["max_share_shift"]),
            }, stats
    return True, None, stats


def category_drift_ok(reference, current, columns,
                      max_unseen_fraction=0.0,
                      max_vanished_fraction=None,
                      max_total_variation=0.25, min_rows=20):
    """Predicate form: (True, None) when every stated
    column of ``current`` stays within the stated distance
    of ``reference``, else (False, counterexample) naming
    the first column that moved and the evidence. Distance
    is three stated bounds: the share of current rows
    carrying a category the reference never carried, at
    most ``max_unseen_fraction`` (zero by default, so one
    renamed label fails); with ``max_vanished_fraction``
    stated, the share of reference rows whose category the
    current batch no longer carries; and total variation
    distance between the two mixes, at most
    ``max_total_variation``. A value exactly at a bound
    passes, compared in exact rational arithmetic. Both
    batches need at least ``min_rows`` rows or the verdict
    is insufficient evidence, never a quiet pass. Category
    values compare by repr, so 1, True, 1.0, and "1" are
    four different categories, None is a category like any
    other, and NaN or a container fails. The thresholds
    are the contract: whoever writes them owns what counts
    as too much drift for their data, and no significance
    claim is made either way. The check is univariate per
    column, so combinations changing while each column
    keeps its mix are outside what it can settle."""
    ok, counterexample, _ = _category_drift_verdict(
        reference, current, columns, max_unseen_fraction,
        max_vanished_fraction, max_total_variation, min_rows)
    return ok, counterexample


def category_drift_contract(reference, columns,
                            max_unseen_fraction=0.0,
                            max_vanished_fraction=None,
                            max_total_variation=0.25,
                            min_rows=20,
                            name="category_drift"):
    """Contract for fn(rows, ...) -> current rows, where
    the output batch must stay within the stated
    categorical drift bounds of the captured ``reference``
    batch. The reference is snapshotted when the contract
    is built, so later mutation of the caller's rows
    cannot rewrite the contract, and a malformed or
    too-small reference raises ValueError here instead of
    failing every check later. The input batch must carry
    the stated columns with scalar category values and at
    least ``min_rows`` rows; that precondition is what
    lets check() shrink a counterexample without shrinking
    it into a small batch that fails for the wrong
    reason."""
    cols = _validate_category_drift_args(
        columns, max_unseen_fraction, max_vanished_fraction,
        max_total_variation, min_rows)
    snapshot = copy.deepcopy(list(reference))
    _, bad = _category_counts(snapshot, cols, "reference")
    if bad:
        raise ValueError(f"reference: {bad['reason']} at row "
                         f"{bad['row']}")
    if len(snapshot) < min_rows:
        raise ValueError(
            f"reference has {len(snapshot)} rows, below "
            f"min_rows={min_rows}")
    bounds = copy.deepcopy(
        (max_unseen_fraction, max_vanished_fraction,
         max_total_variation, min_rows))

    def requires(rows, *rest):
        if not isinstance(rows, list) \
                or len(rows) < bounds[3]:
            return False
        _, bad = _category_counts(rows, cols, "current")
        return bad is None

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        ok, _, _ = _category_drift_verdict(
            snapshot, result, cols, bounds[0], bounds[1],
            bounds[2], bounds[3])
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_category_drift(reference, current, columns,
                         max_unseen_fraction=0.0,
                         max_vanished_fraction=None,
                         max_total_variation=0.25,
                         min_rows=20) -> Report:
    """Exact categorical drift check over two batches you
    already have. The notes carry the unseen and vanished
    fractions and the total variation of every stated
    column, so a column approaching its bound is visible
    before it crosses. Verdict TESTED is exact over these
    two batches and silent about the next one, same as the
    other direct checkers."""
    reference, current = list(reference), list(current)
    ok, counterexample, stats = _category_drift_verdict(
        reference, current, columns, max_unseen_fraction,
        max_vanished_fraction, max_total_variation, min_rows)
    report = _direct_report(
        "check_category_drift", ok, counterexample,
        len(reference) + len(current),
        "exact over the two batches given, univariate per "
        "stated column; the bounds are the stated contract, "
        "not a significance test, combinations across "
        "columns, whether the reference was the right "
        "reference, and future batches are not covered")
    if stats is not None:
        summary = ", ".join(
            f"{col} unseen={column['unseen_fraction']} "
            f"vanished={column['vanished_fraction']} "
            f"total_variation="
            f"{column['total_variation']}"
            for col, column in stats["per_column"].items())
        report.notes.append(
            f"category drift on {stats['columns']}: "
            f"reference_rows={stats['reference_rows']} "
            f"current_rows={stats['current_rows']} {summary}")
    return report


# --- nucleus (top-p) truncation ---------------------------------------
# Sampling from a language model usually truncates the candidate
# distribution first: keep the smallest set of highest probability
# tokens whose cumulative probability reaches top_p, drop the rest,
# and renormalize what is left so the kept probabilities sum to 1.
# Each step breaks quietly. Excluding the token that crosses the
# threshold keeps less mass than top_p states. Keeping one token
# too many samples from a wider distribution than stated. Sorting
# the wrong way, or truncating before a temperature or penalty step
# reorders the candidates, keeps low probability tokens while
# dropping higher ones. Forgetting to renormalize leaves kept
# probabilities summing to the kept mass instead of 1, so every
# downstream logprob and every sampler that assumes a distribution
# is biased. Truncating logits as if they were probabilities
# produces a kept set over numbers that never summed to 1 at all.
# Domain contracts judge each probability on its own and ordering
# contracts judge columns within a row; neither recomputes the
# nucleus, so all of these pass both and fail here.
#
# The statement, per group (one decoding step, or one stated group
# column such as a prompt id): probabilities are finite, between 0
# and 1, and sum to 1 within the stated tolerance; the kept rows
# carry at least top_p of the mass; no dropped row has probability
# strictly above the least probable kept row, so a dropped token
# tied with the boundary token is a tie either way and passes;
# removing the least probable kept row drops the kept mass below
# top_p, so the kept set is minimal and a kept zero probability
# token fails; and when a renormalized column is stated, a kept
# row carries its probability divided by the kept mass and a
# dropped row carries zero, each within the stated tolerance.
# Arithmetic is exact rational arithmetic over the values given,
# with the tolerance applied to the mass, the threshold crossing,
# and the renormalized values, because probabilities arrive as
# floats that were rounded somewhere upstream. Whether top_p was
# the right value, whether the probabilities themselves came from
# the right model or the right temperature, and whether the
# candidate list was the full vocabulary or a top-k shortlist
# whose missing tail matters are outside what these rows can
# settle; the report note says so.

def _validate_nucleus_args(prob_col, kept_col,
                           renormalized_col, group_col,
                           top_p, tolerance):
    named = [("prob_col", prob_col), ("kept_col", kept_col)]
    if renormalized_col is not None:
        named.append(("renormalized_col", renormalized_col))
    if group_col is not None:
        named.append(("group_col", group_col))
    for name, col in named:
        if not isinstance(col, str) or not col:
            raise ValueError(
                f"{name} must be a non-empty column name")
    cols = [col for _, col in named]
    if len(set(cols)) != len(cols):
        raise ValueError(
            "prob_col, kept_col, renormalized_col, and "
            "group_col must be different columns")
    exact_top_p = _as_fraction(top_p)
    if exact_top_p is None or not 0 < exact_top_p <= 1:
        raise ValueError(
            f"top_p must be a finite number in (0, 1], got "
            f"{top_p!r}; a nucleus holding no mass or more "
            f"than the whole distribution states nothing")
    exact_tolerance = _as_fraction(tolerance)
    if exact_tolerance is None \
            or not 0 <= exact_tolerance < 1:
        raise ValueError(
            f"tolerance must be a finite number in [0, 1), "
            f"got {tolerance!r}")
    return exact_top_p, exact_tolerance


def _nucleus_scan(rows, prob_col, kept_col,
                  renormalized_col, group_col,
                  exact_tolerance):
    """(groups, counterexample): groups maps each group key
    (repr of the group value, or None for one distribution)
    to its entries in row order, each entry holding the row
    index and the exact probability, kept flag, and
    renormalized value. Malformed rows are named, never
    skipped, because a skipped candidate changes the mass
    every other row is judged against."""
    if not rows:
        return None, {
            "reason": "no candidate rows: an empty nucleus "
                      "carries no evidence about the "
                      "truncation"}
    groups = {}
    for i, row in enumerate(rows):
        if not isinstance(row, dict):
            return None, {"reason": "row is not a dict",
                          "row": i}
        required = [prob_col, kept_col]
        if renormalized_col is not None:
            required.append(renormalized_col)
        if group_col is not None:
            required.append(group_col)
        for col in required:
            if col not in row:
                return None, {"reason": "row missing column",
                              "row": i, "column": col}
        prob = _as_fraction(row[prob_col])
        if prob is None or prob < 0 \
                or prob > 1 + exact_tolerance:
            return None, {
                "reason": "probability is not a finite "
                          "number between 0 and 1 (a bool, "
                          "NaN, infinity, a negative value, "
                          "or a logit wearing a probability "
                          "column name lands here)",
                "row": i, "column": prob_col,
                "value": repr(row[prob_col])}
        if not isinstance(row[kept_col], bool):
            return None, {
                "reason": "kept flag is not a bool",
                "row": i, "column": kept_col,
                "value": repr(row[kept_col])}
        renormalized = None
        if renormalized_col is not None:
            renormalized = _as_fraction(
                row[renormalized_col])
            if renormalized is None or renormalized < 0 \
                    or renormalized > 1 + exact_tolerance:
                return None, {
                    "reason": "renormalized probability is "
                              "not a finite number between "
                              "0 and 1",
                    "row": i, "column": renormalized_col,
                    "value": repr(row[renormalized_col])}
        key = None
        if group_col is not None:
            problem = _category_problem(row[group_col])
            if problem is not None:
                return None, {
                    "reason": f"group {problem}",
                    "row": i, "column": group_col,
                    "value": repr(row[group_col])}
            key = repr(row[group_col])
        groups.setdefault(key, []).append({
            "row": i, "prob": prob,
            "kept": row[kept_col],
            "renormalized": renormalized})
    return groups, None


def _group_nucleus(entries):
    """Exact mass arithmetic for one distribution."""
    kept = [e for e in entries if e["kept"]]
    dropped = [e for e in entries if not e["kept"]]
    kept_mass = sum((e["prob"] for e in kept), Fraction(0))
    total_mass = sum((e["prob"] for e in entries),
                     Fraction(0))
    return {
        "candidates": len(entries),
        "kept": len(kept),
        "total_mass": float(total_mass),
        "kept_mass": float(kept_mass),
        "dropped_mass": float(total_mass - kept_mass),
        "threshold_prob": (
            float(min(e["prob"] for e in kept))
            if kept else None),
        "max_dropped_prob": (
            float(max(e["prob"] for e in dropped))
            if dropped else None),
        "renormalized_mass": (
            float(sum((e["renormalized"] for e in kept),
                      Fraction(0)))
            if kept and kept[0]["renormalized"] is not None
            else None),
        "_kept_mass_exact": kept_mass,
        "_total_mass_exact": total_mass,
    }


def nucleus_stats(rows, prob_col="prob", kept_col="kept",
                  renormalized_col=None, group_col=None,
                  top_p=0.9, tolerance=1e-9):
    """Exact nucleus arithmetic over candidate rows,
    computed without a verdict: per group, the candidate
    and kept counts, the total, kept, and dropped mass,
    the least probable kept candidate, the most probable
    dropped candidate, and the renormalized kept mass when
    a renormalized column is stated. Raises ValueError for
    bad arguments or malformed rows; use ``nucleus_ok``
    when malformed rows should be a FAILED verdict instead
    of an exception."""
    _, exact_tolerance = _validate_nucleus_args(
        prob_col, kept_col, renormalized_col, group_col,
        top_p, tolerance)
    rows = list(rows)
    groups, bad = _nucleus_scan(
        rows, prob_col, kept_col, renormalized_col,
        group_col, exact_tolerance)
    if bad:
        raise ValueError(
            f"{bad['reason']} at row {bad.get('row')}")
    per_group = {}
    for key, entries in groups.items():
        stats = _group_nucleus(entries)
        del stats["_kept_mass_exact"]
        del stats["_total_mass_exact"]
        per_group[key] = stats
    return {
        "rows": len(rows),
        "groups": len(groups),
        "top_p": float(_as_fraction(top_p)),
        "per_group": per_group,
    }


def _nucleus_verdict(rows, prob_col, kept_col,
                     renormalized_col, group_col, top_p,
                     tolerance):
    """(ok, counterexample, stats). Shared by the
    predicate, the direct checker, and the contract
    factory so all three mean exactly the same thing by a
    nucleus truncation."""
    exact_top_p, exact_tolerance = _validate_nucleus_args(
        prob_col, kept_col, renormalized_col, group_col,
        top_p, tolerance)
    rows = list(rows)
    groups, bad = _nucleus_scan(
        rows, prob_col, kept_col, renormalized_col,
        group_col, exact_tolerance)
    if bad:
        return False, bad, None
    stats = nucleus_stats(rows, prob_col, kept_col,
                          renormalized_col, group_col,
                          top_p, tolerance)
    threshold = exact_top_p - exact_tolerance
    for key, entries in groups.items():
        group = _group_nucleus(entries)
        kept = [e for e in entries if e["kept"]]
        dropped = [e for e in entries if not e["kept"]]
        evidence = {
            "group": key,
            "candidates": len(entries),
            "kept": len(kept),
            "top_p": repr(float(exact_top_p)),
            "total_mass": repr(group["total_mass"]),
            "kept_mass": repr(group["kept_mass"]),
            "dropped_mass": repr(group["dropped_mass"]),
        }
        if abs(group["_total_mass_exact"] - 1) \
                > exact_tolerance:
            return False, {
                "reason": "nucleus truncation: candidate "
                          "probabilities do not sum to 1 "
                          "within the stated tolerance "
                          "(logits, unnormalized scores, or "
                          "a truncated shortlist stated as "
                          "the whole distribution lands "
                          "here)",
                **evidence,
                "tolerance": repr(float(exact_tolerance)),
            }, stats
        if group["_kept_mass_exact"] < threshold:
            crossing = max(dropped,
                           key=lambda e: e["prob"],
                           default=None)
            return False, {
                "reason": "nucleus truncation: kept mass "
                          "below top_p (the candidate "
                          "that crosses the threshold was "
                          "dropped, or the truncation ran "
                          "before the probabilities were "
                          "final)",
                **evidence,
                "most_probable_dropped_row": (
                    crossing["row"] if crossing else None),
                "most_probable_dropped_prob": (
                    repr(float(crossing["prob"]))
                    if crossing else None),
            }, stats
        least_kept = min(kept, key=lambda e: e["prob"])
        over = [e for e in dropped
                if e["prob"] > least_kept["prob"]]
        if over:
            worst = max(over, key=lambda e: e["prob"])
            return False, {
                "reason": "nucleus truncation: a dropped "
                          "candidate is more probable than "
                          "a kept candidate (the kept set "
                          "is not the highest probability "
                          "candidates, as a wrong sort or "
                          "a stale ordering produces)",
                **evidence,
                "dropped_row": worst["row"],
                "dropped_prob": repr(float(worst["prob"])),
                "least_probable_kept_row":
                    least_kept["row"],
                "least_probable_kept_prob":
                    repr(float(least_kept["prob"])),
            }, stats
        if group["_kept_mass_exact"] \
                - least_kept["prob"] >= threshold:
            return False, {
                "reason": "nucleus truncation: kept set "
                          "is not minimal, removing the "
                          "least probable kept candidate "
                          "still reaches top_p (one "
                          "candidate too many, or a kept "
                          "zero probability candidate)",
                **evidence,
                "least_probable_kept_row":
                    least_kept["row"],
                "least_probable_kept_prob":
                    repr(float(least_kept["prob"])),
                "kept_mass_without_it": repr(float(
                    group["_kept_mass_exact"]
                    - least_kept["prob"])),
            }, stats
        if renormalized_col is not None:
            kept_mass = group["_kept_mass_exact"]
            for entry in entries:
                expected = (entry["prob"] / kept_mass
                            if entry["kept"]
                            else Fraction(0))
                if abs(entry["renormalized"] - expected) \
                        > exact_tolerance:
                    return False, {
                        "reason": "nucleus truncation: "
                                  "renormalized "
                                  "probability is not the "
                                  "candidate probability "
                                  "divided by the kept "
                                  "mass (a forgotten "
                                  "renormalization leaves "
                                  "the kept values summing "
                                  "to the kept mass, and a "
                                  "dropped candidate must "
                                  "carry zero)",
                        **evidence,
                        "row": entry["row"],
                        "kept": entry["kept"],
                        "prob": repr(float(entry["prob"])),
                        "expected_renormalized":
                            repr(float(expected)),
                        "actual_renormalized": repr(float(
                            entry["renormalized"])),
                        "tolerance":
                            repr(float(exact_tolerance)),
                    }, stats
    return True, None, stats


def nucleus_ok(rows, prob_col="prob", kept_col="kept",
               renormalized_col=None, group_col=None,
               top_p=0.9, tolerance=1e-9):
    """Predicate form: (True, None) when every group of
    candidate rows is a correct nucleus (top-p) truncation
    at the stated ``top_p``, else (False, counterexample)
    naming the first group that breaks and the evidence.
    Probabilities sum to 1 within ``tolerance``, the kept
    candidates carry at least ``top_p`` of the mass, no
    dropped candidate is strictly more probable than the
    least probable kept candidate (a tie at the boundary
    passes either way), removing that candidate drops the
    kept mass below ``top_p`` so the kept set is minimal,
    and with ``renormalized_col`` stated a kept candidate
    carries its probability divided by the kept mass and
    a dropped candidate carries zero. A bool, NaN, or a
    probability outside 0 to 1 fails instead of being
    skipped. Whether ``top_p`` and the probabilities
    themselves were the right ones is outside what these
    rows can settle."""
    ok, counterexample, _ = _nucleus_verdict(
        rows, prob_col, kept_col, renormalized_col,
        group_col, top_p, tolerance)
    return ok, counterexample


def nucleus_contract(prob_col="prob", kept_col="kept",
                     renormalized_col=None, group_col=None,
                     top_p=0.9, tolerance=1e-9,
                     name="nucleus"):
    """Contract for fn(rows, ...) -> rows, where the output
    rows mark the nucleus truncation of the candidate
    probabilities they carry. The statement is snapshotted
    when the contract is built, so later mutation cannot
    rewrite it, and a self-contradicting statement raises
    ValueError there instead of failing every check later.
    The input batch must be dict rows carrying the
    probability column (and the group column when stated);
    that precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed
    batch that fails for the wrong reason. The output is
    judged against the probabilities the output itself
    carries, so a step that rewrites the probabilities and
    truncates the rewrite passes here; pair it with a
    conservation statement about the input when the
    function is supposed to pass probabilities through, as
    the worked example does."""
    _validate_nucleus_args(prob_col, kept_col,
                           renormalized_col, group_col,
                           top_p, tolerance)
    snapshot = copy.deepcopy(
        (prob_col, kept_col, renormalized_col, group_col,
         top_p, tolerance))
    required = [prob_col]
    if group_col is not None:
        required.append(group_col)

    def requires(rows, *rest):
        if not isinstance(rows, list) or not rows:
            return False
        return all(isinstance(row, dict)
                   and all(col in row for col in required)
                   for row in rows)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        ok, _ = nucleus_ok(result, *snapshot)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_nucleus(rows, prob_col="prob", kept_col="kept",
                  renormalized_col=None, group_col=None,
                  top_p=0.9, tolerance=1e-9) -> Report:
    """Exact nucleus truncation check over candidate rows
    you already have. The notes carry the group count and,
    per group, the candidate and kept counts and the kept
    mass, so a kept mass sitting just over top_p is
    visible. Verdict TESTED is exact over these rows and
    silent about the next decoding step, same as the other
    direct checkers."""
    rows = list(rows)
    ok, counterexample, stats = _nucleus_verdict(
        rows, prob_col, kept_col, renormalized_col,
        group_col, top_p, tolerance)
    report = _direct_report(
        "check_nucleus", ok, counterexample, len(rows),
        "exact over the candidate rows given; whether "
        "top_p, the probabilities, the model, and the "
        "temperature behind them were the right ones, and "
        "whether the candidate list was the full vocabulary "
        "rather than a shortlist with a missing tail, are "
        "outside what these rows can settle, and future "
        "decoding steps are not covered")
    if stats is not None:
        summary = ", ".join(
            f"group={key} candidates="
            f"{group['candidates']} kept={group['kept']} "
            f"kept_mass={group['kept_mass']}"
            for key, group in stats["per_group"].items())
        report.notes.append(
            f"nucleus: rows={stats['rows']} "
            f"groups={stats['groups']} "
            f"top_p={stats['top_p']} {summary}")
    return report


# --- constrained decoding (grammar mask) ------------------------------
# Constrained decoding promises output that fits a grammar or a
# JSON schema: at each step a mask built from the grammar state
# forbids every token that cannot continue a valid output, and
# sampling happens only over what is left. Each part breaks
# quietly. A mask applied after sampling, or temperature and
# top-p applied before the mask, samples from a distribution
# the grammar never approved. A mask built for a previous schema
# version enforces last month's shape. A stale mask, computed
# for the previous state and reused, forbids the right tokens
# and allows the wrong ones. A mask that empties the vocabulary
# dead-ends generation mid-output, and a grammar state with no
# path to EOS inside the token budget truncates instead of
# finishing. A forced token, the only continuation the mask
# left, counted at its unmasked model logprob makes a sequence
# look far less likely than the constrained distribution says.
# Nucleus contracts judge a kept set against top_p and domain
# contracts judge values one at a time; neither recomputes the
# mask discipline, so all of these pass both and fail here.
#
# The statement, over a trace of decoding steps (plain dicts):
# each step states its grammar ``state``, the ``allowed``
# tokens the mask left, and the ``sampled`` token. Evidence
# fields state how the step was produced: ``order`` (the
# pipeline steps, mask before temperature and top-p before
# sampling), ``mask_version`` pinned to the stated schema
# version, ``mask_state`` naming the state the mask was
# computed for, and ``probs`` or ``logits`` after masking, in
# which a masked token carries zero probability or a -inf
# logit (a finite logit at or below -50 counts as -inf, since
# engines that add a large negative bias mean the same thing).
# With grammar ``transitions`` stated (state to token to next
# state), every reachable state must offer a valid
# continuation and a path to EOS, the shortest EOS path from
# the first state and from each visited state must fit the
# stated ``max_tokens`` budget, allowed tokens must have a
# transition from the state, and the trace must end in EOS or
# an accepting state within the budget. A forced step (the
# mask left one token, or the step states ``forced``) must
# carry a logprob of zero, the honest value under the mask,
# or state ``forced_flagged`` so the accounting excludes it
# on purpose.
#
# Verdicts name the evidence honestly. A step that breaks a
# stated rule is a violation, and every violation found is
# named, not just the first. Missing evidence (no order, no
# mask version, no mask state, no probs or logits, no
# transitions, a trace that stops before EOS with budget
# left) is unknown, not a pass: the trace does not carry
# enough to settle the statement. Malformed steps (a missing
# state, allowed list, or sampled token, a bool where a
# number belongs, a NaN probability) fail, because a trace
# that cannot be read is not thin evidence, it is wrong.
# Whether the grammar itself matches the schema it claims to
# encode, and whether the stated transitions are the real
# grammar rather than a simplified copy, are outside what
# these rows can settle; the report note says so.

_MASK_ORDER_ALIASES = {
    "mask": "mask",
    "grammar_mask": "mask",
    "schema_mask": "mask",
    "apply_mask": "mask",
    "constrained_mask": "mask",
    "sample": "sample",
    "sampling": "sample",
    "draw": "sample",
    "choose": "sample",
    "temperature": "temperature",
    "temp": "temperature",
    "top_p": "top_p",
    "topp": "top_p",
    "nucleus": "top_p",
}

# A masked logit at or below this is numerically zero
# probability, the large negative bias some engines add
# instead of -inf.
_MASKED_LOGIT_FLOOR = -50.0


def _is_token(value):
    return isinstance(value, (str, int)) \
        and not isinstance(value, bool) \
        and value != ""


def _validate_constrained_args(schema_version, max_tokens,
                               eos_token, transitions,
                               accept_states, tolerance):
    if not _is_token(schema_version):
        raise ValueError(
            "schema_version must be a non-empty string or "
            f"an int, got {schema_version!r}; the mask is "
            "pinned to it, so it has to name a version")
    if isinstance(max_tokens, bool) \
            or not isinstance(max_tokens, int) \
            or max_tokens < 1:
        raise ValueError(
            f"max_tokens must be a positive int, got "
            f"{max_tokens!r}")
    if not _is_token(eos_token):
        raise ValueError(
            f"eos_token must be a token (string or int), "
            f"got {eos_token!r}")
    exact_tolerance = _as_fraction(tolerance)
    if exact_tolerance is None \
            or not 0 <= exact_tolerance < 1:
        raise ValueError(
            f"tolerance must be a finite number in [0, 1), "
            f"got {tolerance!r}")
    graph = None
    if transitions is not None:
        if not isinstance(transitions, dict) \
                or not transitions:
            raise ValueError(
                "transitions must be a non-empty dict of "
                "state to token to next state")
        graph = {}
        for state, edges in transitions.items():
            if not _is_token(state):
                raise ValueError(
                    f"transition state {state!r} is not a "
                    "state name (string or int)")
            if isinstance(edges, dict):
                pairs = list(edges.items())
            else:
                try:
                    pairs = [tuple(pair) for pair in edges]
                except TypeError:
                    raise ValueError(
                        f"transitions for state {state!r} "
                        "must be a dict of token to next "
                        "state or pairs of the two")
            graph[state] = {}
            for pair in pairs:
                if len(pair) != 2:
                    raise ValueError(
                        f"transition {pair!r} in state "
                        f"{state!r} is not a token and "
                        "next state pair")
                token, next_state = pair
                if not _is_token(token) \
                        or not _is_token(next_state):
                    raise ValueError(
                        f"transition {pair!r} in state "
                        f"{state!r} names a token or state "
                        "that is not a string or int")
                if token in graph[state]:
                    raise ValueError(
                        f"state {state!r} states token "
                        f"{token!r} twice with different "
                        "next states")
                graph[state][token] = next_state
    accepting = set()
    if accept_states is not None:
        for state in accept_states:
            if not _is_token(state):
                raise ValueError(
                    f"accept state {state!r} is not a "
                    "state name (string or int)")
            accepting.add(state)
    return graph, accepting, exact_tolerance


def _eos_distances(graph, eos_token, accepting):
    """Shortest token count from each state to termination:
    0 for an accepting state, 1 for a state that can sample
    EOS next, else one plus the best next state. States
    with no path to EOS are absent."""
    distance = {}
    frontier = []
    for state in accepting:
        distance[state] = 0
        frontier.append(state)
    for state, edges in graph.items():
        if eos_token in edges and state not in distance:
            distance[state] = 1
            frontier.append(state)
    predecessors = {}
    for state, edges in graph.items():
        for token, next_state in edges.items():
            if token != eos_token:
                predecessors.setdefault(
                    next_state, []).append(state)
    queue = sorted(frontier, key=lambda s: distance[s])
    while queue:
        state = queue.pop(0)
        for previous in predecessors.get(state, ()):
            if previous not in distance:
                distance[previous] = distance[state] + 1
                queue.append(previous)
    return distance


def _reachable_states(graph, start, eos_token):
    """(reachable, post_eos): states reachable from start,
    and the subset first reached by sampling EOS, which are
    terminal and need no outgoing continuation."""
    reachable = {start}
    post_eos = set()
    frontier = [start]
    while frontier:
        state = frontier.pop()
        for token, next_state in graph.get(state, {}).items():
            if next_state not in reachable:
                reachable.add(next_state)
                frontier.append(next_state)
                if token == eos_token:
                    post_eos.add(next_state)
    return reachable, post_eos


def _constrained_scan(steps, schema_version, max_tokens,
                      eos_token, graph, accepting,
                      exact_tolerance):
    """(violations, missing, stats). Every violation found
    is named; missing evidence is listed separately so the
    verdict can be unknown instead of a pass."""
    violations = []
    missing = []

    def violate(kind, reason, step=None, **evidence):
        entry = {"kind": kind, "reason": reason,
                 "step": step}
        entry.update(evidence)
        violations.append(entry)

    def miss(what, step=None):
        entry = what if step is None \
            else f"step {step}: {what}"
        if entry not in missing:
            missing.append(entry)

    if not steps:
        miss("no decoding steps: an empty trace carries "
             "no evidence about the mask")
        return violations, missing, {
            "steps": 0, "states_visited": 0,
            "reachable_states": None, "forced_steps": 0,
            "min_allowed": None, "max_allowed": None,
            "masked_mentions": 0, "eos_step": None,
            "shortest_eos_path": None,
        }

    tolerance = float(exact_tolerance)
    forced_steps = 0
    masked_mentions = 0
    allowed_counts = []
    states_visited = []
    eos_step = None
    terminated = False

    if len(steps) > max_tokens:
        violate(
            "exceeds_max_tokens",
            "constrained decoding: trace runs past the "
            "stated max_tokens budget",
            steps=len(steps), max_tokens=max_tokens)

    for i, row in enumerate(steps):
        if not isinstance(row, dict):
            violate("malformed_step",
                    "constrained decoding: step is not a "
                    "dict", step=i,
                    value=repr(row))
            continue
        core = [col for col in ("state", "allowed",
                                "sampled")
                if col not in row]
        if core:
            violate("malformed_step",
                    "constrained decoding: step missing "
                    "core field", step=i, column=core[0])
            continue
        state, allowed, sampled = (row["state"],
                                   row["allowed"],
                                   row["sampled"])
        if not _is_token(state) \
                or not _is_token(sampled):
            violate("malformed_step",
                    "constrained decoding: state and "
                    "sampled must be tokens (string or "
                    "int)", step=i, state=repr(state),
                    sampled=repr(sampled))
            continue
        if isinstance(allowed, (str, bytes)) \
                or not isinstance(allowed,
                                  (list, tuple, set,
                                   frozenset)):
            violate("malformed_step",
                    "constrained decoding: allowed must "
                    "be a list of tokens the mask left",
                    step=i, allowed=repr(allowed))
            continue
        allowed = list(allowed)
        bad_tokens = [t for t in allowed
                      if not _is_token(t)]
        if bad_tokens:
            violate("malformed_step",
                    "constrained decoding: allowed holds "
                    "a value that is not a token",
                    step=i, token=repr(bad_tokens[0]))
            continue
        states_visited.append(state)
        allowed_counts.append(len(allowed))
        allowed_set = set(allowed)
        evidence = {"state": repr(state),
                    "sampled": repr(sampled)}

        if "step" in row and row["step"] != i:
            violate("step_index_mismatch",
                    "constrained decoding: stated step "
                    "index does not match the trace "
                    "position (reordered or stale trace)",
                    step=i, stated_step=repr(row["step"]),
                    **evidence)
        if len(allowed_set) != len(allowed):
            violate("duplicate_allowed_token",
                    "constrained decoding: mask lists a "
                    "token twice", step=i, **evidence)
        if not allowed:
            violate("empty_mask_dead_end",
                    "constrained decoding: mask empties "
                    "the vocabulary, no valid "
                    "continuation exists at this state",
                    step=i, **evidence)
        if sampled not in allowed_set:
            violate("masked_token_sampled",
                    "constrained decoding: sampled token "
                    "was masked out at this state",
                    step=i, allowed=sorted(
                        map(repr, allowed_set)),
                    **evidence)
        if eos_step is not None:
            violate("tokens_after_eos",
                    "constrained decoding: generation "
                    "continues after EOS was sampled",
                    step=i, eos_step=eos_step, **evidence)
        if sampled == eos_token and eos_step is None:
            eos_step = i

        # Version pinning.
        if "mask_version" not in row:
            miss("no mask_version, so the mask cannot be "
                 "pinned to the schema version", step=i)
        elif not _is_token(row["mask_version"]):
            violate("malformed_step",
                    "constrained decoding: mask_version "
                    "is not a version name", step=i,
                    mask_version=repr(row["mask_version"]),
                    **evidence)
        elif row["mask_version"] != schema_version:
            violate("version_drift",
                    "constrained decoding: mask was built "
                    "for a different schema version than "
                    "the one stated", step=i,
                    mask_version=repr(row["mask_version"]),
                    schema_version=repr(schema_version),
                    **evidence)
        if "schema_version" in row \
                and row["schema_version"] != schema_version:
            violate("version_drift",
                    "constrained decoding: step states a "
                    "schema version different from the "
                    "one the mask is pinned to", step=i,
                    step_schema_version=repr(
                        row["schema_version"]),
                    schema_version=repr(schema_version),
                    **evidence)

        # Mask freshness.
        if "mask_state" not in row:
            miss("no mask_state, so a stale mask cannot "
                 "be ruled out", step=i)
        elif row["mask_state"] != state:
            violate("stale_mask",
                    "constrained decoding: mask was "
                    "computed for a different state than "
                    "the one sampled from (stale mask "
                    "reused after a token)", step=i,
                    mask_state=repr(row["mask_state"]),
                    **evidence)
        if "mask_step" in row and row["mask_step"] != i:
            violate("stale_mask",
                    "constrained decoding: mask was "
                    "computed for a different step than "
                    "the one sampled from (stale mask)",
                    step=i,
                    mask_step=repr(row["mask_step"]),
                    **evidence)

        # Pipeline order: mask, then temperature and
        # top-p, then sampling.
        if "order" not in row:
            miss("no pipeline order, so mask before "
                 "sampling cannot be settled", step=i)
        else:
            order = row["order"]
            if isinstance(order, (str, bytes)) \
                    or not isinstance(order,
                                      (list, tuple)):
                violate("malformed_step",
                        "constrained decoding: order "
                        "must be a list of pipeline "
                        "step names", step=i,
                        order=repr(order), **evidence)
            else:
                positions = {}
                for position, name in enumerate(order):
                    if isinstance(name, str):
                        key = _MASK_ORDER_ALIASES.get(
                            name.strip().lower()
                            .replace("-", "_")
                            .replace(" ", "_"))
                        if key is not None \
                                and key not in positions:
                            positions[key] = position
                if "sample" not in positions:
                    miss("pipeline order does not state "
                         "the sampling step", step=i)
                elif "mask" not in positions:
                    violate(
                        "mask_not_in_order",
                        "constrained decoding: pipeline "
                        "order samples with no mask step "
                        "before it", step=i,
                        order=list(map(repr, order)),
                        **evidence)
                else:
                    if positions["mask"] \
                            > positions["sample"]:
                        violate(
                            "mask_after_sampling",
                            "constrained decoding: mask "
                            "is applied after sampling, "
                            "so the sampled token was "
                            "drawn from the unmasked "
                            "distribution", step=i,
                            order=list(map(repr, order)),
                            **evidence)
                    for transform in ("temperature",
                                      "top_p"):
                        if transform in positions \
                                and positions[transform] \
                                < positions["mask"]:
                            violate(
                                "transform_before_mask",
                                "constrained decoding: "
                                f"{transform} is applied "
                                "before the grammar mask, "
                                "so it truncates and "
                                "reshapes the unmasked "
                                "distribution the mask "
                                "was meant to constrain "
                                "first", step=i,
                                transform=transform,
                                order=list(
                                    map(repr, order)),
                                **evidence)
                        if transform in positions \
                                and positions[transform] \
                                > positions["sample"]:
                            violate(
                                "transform_after_sampling",
                                "constrained decoding: "
                                f"{transform} is applied "
                                "after sampling, where it "
                                "cannot shape the token "
                                "already drawn", step=i,
                                transform=transform,
                                order=list(
                                    map(repr, order)),
                                **evidence)

        # Probabilities and logits after masking.
        probs = row.get("probs")
        logits = row.get("logits")
        if probs is None and logits is None:
            miss("no probs or logits after masking, so "
                 "masked tokens carrying mass cannot be "
                 "ruled out", step=i)
        sampled_prob = None
        if probs is not None:
            if not isinstance(probs, dict):
                violate("malformed_step",
                        "constrained decoding: probs "
                        "must be a dict of token to "
                        "probability after masking",
                        step=i, **evidence)
                probs = None
            else:
                total = Fraction(0)
                readable = True
                for token, value in probs.items():
                    exact = _as_fraction(value)
                    if not _is_token(token) \
                            or exact is None \
                            or exact < 0 \
                            or exact > 1 + exact_tolerance:
                        violate(
                            "invalid_probability",
                            "constrained decoding: "
                            "probability after masking "
                            "is not a finite number "
                            "between 0 and 1", step=i,
                            token=repr(token),
                            value=repr(value), **evidence)
                        readable = False
                        continue
                    total += exact
                    if token not in allowed_set:
                        masked_mentions += 1
                        if exact > exact_tolerance:
                            violate(
                                "masked_token_probability",
                                "constrained decoding: "
                                "masked token carries "
                                "probability after "
                                "masking, so it can "
                                "still be sampled",
                                step=i, token=repr(token),
                                prob=repr(float(exact)),
                                **evidence)
                    if token == sampled:
                        sampled_prob = exact
                if readable and abs(total - 1) \
                        > exact_tolerance:
                    violate(
                        "probabilities_do_not_sum_to_one",
                        "constrained decoding: "
                        "probabilities after masking "
                        "do not sum to 1 within the "
                        "stated tolerance", step=i,
                        total_prob=repr(float(total)),
                        **evidence)
                if sampled in probs \
                        and sampled_prob is not None \
                        and sampled_prob <= exact_tolerance:
                    violate(
                        "sampled_zero_probability",
                        "constrained decoding: sampled "
                        "token carries zero probability "
                        "after masking", step=i,
                        **evidence)
        if logits is not None:
            if not isinstance(logits, dict):
                violate("malformed_step",
                        "constrained decoding: logits "
                        "must be a dict of token to "
                        "logit after masking", step=i,
                        **evidence)
            else:
                finite_allowed = False
                for token, value in logits.items():
                    if not _is_token(token) \
                            or isinstance(value, bool) \
                            or not isinstance(
                                value, (int, float,
                                        Decimal, Fraction)):
                        violate(
                            "invalid_logit",
                            "constrained decoding: "
                            "logit after masking is "
                            "not a number", step=i,
                            token=repr(token),
                            value=repr(value), **evidence)
                        continue
                    number = float(value)
                    if math.isnan(number) \
                            or number == math.inf:
                        violate(
                            "invalid_logit",
                            "constrained decoding: "
                            "logit after masking is "
                            "NaN or +inf", step=i,
                            token=repr(token),
                            value=repr(value), **evidence)
                        continue
                    if token in allowed_set \
                            and number > _MASKED_LOGIT_FLOOR:
                        finite_allowed = True
                    if token not in allowed_set:
                        masked_mentions += 1
                        if number > _MASKED_LOGIT_FLOOR:
                            violate(
                                "masked_token_logit",
                                "constrained decoding: "
                                "masked token keeps a "
                                "finite logit after "
                                "masking instead of "
                                "-inf, so it can still "
                                "be sampled", step=i,
                                token=repr(token),
                                logit=repr(number),
                                **evidence)
                    if token == sampled \
                            and number <= _MASKED_LOGIT_FLOOR:
                        violate(
                            "sampled_masked_logit",
                            "constrained decoding: "
                            "sampled token carries a "
                            "-inf logit after masking",
                            step=i, **evidence)
                if allowed and not finite_allowed:
                    violate(
                        "no_finite_allowed_logit",
                        "constrained decoding: every "
                        "allowed token carries a -inf "
                        "logit, so the mask and the "
                        "logits disagree and nothing "
                        "can be sampled", step=i,
                        **evidence)

        # Forced tokens and logprob accounting.
        stated_forced = row.get("forced")
        if stated_forced is not None \
                and not isinstance(stated_forced, bool):
            violate("malformed_step",
                    "constrained decoding: forced must "
                    "be a bool when stated", step=i,
                    forced=repr(stated_forced), **evidence)
            stated_forced = None
        forced = len(allowed_set) == 1 \
            or stated_forced is True
        if forced:
            forced_steps += 1
        flagged = row.get("forced_flagged") is True
        logprob = row.get("logprob")
        if logprob is not None:
            exact_logprob = _as_fraction(logprob)
            if exact_logprob is None:
                violate("invalid_logprob",
                        "constrained decoding: logprob "
                        "is not a finite number", step=i,
                        logprob=repr(logprob), **evidence)
                logprob = None
            else:
                logprob = float(exact_logprob)
                if logprob > tolerance:
                    violate(
                        "invalid_logprob",
                        "constrained decoding: logprob "
                        "is positive, a probability "
                        "above 1", step=i,
                        logprob=repr(logprob), **evidence)
        if forced and not flagged:
            if logprob is None:
                miss("forced step states no logprob and "
                     "no forced flag, so its logprob "
                     "accounting cannot be settled",
                     step=i)
            elif abs(logprob) > max(tolerance, 1e-9):
                violate(
                    "forced_token_logprob",
                    "constrained decoding: forced token "
                    "is counted at a logprob other than "
                    "zero without a forced flag, so "
                    "the sequence logprob prices a "
                    "choice the mask never offered",
                    step=i, logprob=repr(logprob),
                    **evidence)
        if not flagged and logprob is not None \
                and sampled_prob is not None \
                and sampled_prob > 0:
            expected = math.log(float(sampled_prob))
            if abs(logprob - expected) \
                    > max(tolerance, 1e-6):
                violate(
                    "logprob_mismatch",
                    "constrained decoding: stated "
                    "logprob is not the log of the "
                    "sampled token probability after "
                    "masking", step=i,
                    logprob=repr(logprob),
                    expected_logprob=repr(expected),
                    **evidence)

        # Grammar transitions, when stated.
        if graph is not None:
            edges = graph.get(state)
            if edges is None:
                if state not in accepting:
                    violate(
                        "state_not_in_grammar",
                        "constrained decoding: step "
                        "state has no transitions in "
                        "the stated grammar", step=i,
                        **evidence)
            else:
                for token in allowed:
                    if token not in edges:
                        violate(
                            "allowed_token_without_transition",
                            "constrained decoding: mask "
                            "allows a token with no "
                            "transition from this state, "
                            "so the mask admits an "
                            "invalid continuation",
                            step=i, token=repr(token),
                            **evidence)
                if sampled in edges:
                    expected_next = edges[sampled]
                    if "next_state" in row \
                            and row["next_state"] \
                            != expected_next:
                        violate(
                            "next_state_mismatch",
                            "constrained decoding: "
                            "stated next state is not "
                            "the state the grammar "
                            "transition reaches",
                            step=i,
                            next_state=repr(
                                row["next_state"]),
                            expected_next_state=repr(
                                expected_next),
                            **evidence)
                    if i + 1 < len(steps) \
                            and isinstance(steps[i + 1],
                                           dict) \
                            and "state" in steps[i + 1] \
                            and steps[i + 1]["state"] \
                            != expected_next:
                        violate(
                            "state_discontinuity",
                            "constrained decoding: next "
                            "step starts in a different "
                            "state than the transition "
                            "from this step reaches",
                            step=i,
                            expected_next_state=repr(
                                expected_next),
                            next_step_state=repr(
                                steps[i + 1]["state"]),
                            **evidence)

    # Termination.
    last = steps[-1] if isinstance(steps[-1], dict) \
        else {}
    if eos_step is not None:
        terminated = True
        if eos_step + 1 > max_tokens:
            violate(
                "eos_after_max_tokens",
                "constrained decoding: EOS arrives "
                "after the stated max_tokens budget",
                step=eos_step, max_tokens=max_tokens)
    elif last.get("next_state") in accepting \
            or last.get("state") in accepting:
        terminated = True
    if not terminated:
        if len(steps) >= max_tokens:
            violate(
                "eos_not_reached_within_max_tokens",
                "constrained decoding: trace uses the "
                "whole max_tokens budget without "
                "reaching EOS or an accepting state",
                steps=len(steps),
                max_tokens=max_tokens)
        else:
            miss("trace ends before EOS or an accepting "
                 "state with budget left, so it is a "
                 "prefix, not a finished generation")

    # Reachability over the stated grammar.
    reachable_count = None
    shortest_eos = None
    if graph is None:
        miss("no grammar transitions stated, so dead "
             "ends and EOS reachability at unvisited "
             "states cannot be settled")
    elif states_visited:
        start = states_visited[0]
        reachable, post_eos = _reachable_states(
            graph, start, eos_token)
        reachable_count = len(reachable)
        distances = _eos_distances(graph, eos_token,
                                   accepting)
        shortest_eos = distances.get(start)
        for state in sorted(reachable, key=repr):
            if state in accepting or state in post_eos:
                continue
            if not graph.get(state):
                violate(
                    "dead_end_state",
                    "constrained decoding: reachable "
                    "grammar state offers no valid "
                    "continuation (dead end)",
                    state=repr(state))
            elif state not in distances:
                violate(
                    "eos_unreachable_from_state",
                    "constrained decoding: EOS is not "
                    "reachable from a reachable grammar "
                    "state, so generation entering it "
                    "can only truncate",
                    state=repr(state))
        if shortest_eos is None:
            if start not in accepting:
                violate(
                    "eos_unreachable",
                    "constrained decoding: EOS is not "
                    "reachable from the first state",
                    state=repr(start))
        elif shortest_eos > max_tokens:
            violate(
                "eos_not_reachable_within_max_tokens",
                "constrained decoding: shortest path "
                "to EOS from the first state exceeds "
                "the stated max_tokens budget",
                state=repr(start),
                shortest_eos_path=shortest_eos,
                max_tokens=max_tokens)
        for i, state in enumerate(states_visited):
            distance = distances.get(state)
            if distance is not None \
                    and distance > max_tokens - i:
                violate(
                    "eos_not_reachable_within_remaining_budget",
                    "constrained decoding: from this "
                    "visited state, EOS cannot be "
                    "reached inside the remaining "
                    "max_tokens budget", step=i,
                    state=repr(state),
                    shortest_eos_path=distance,
                    remaining_budget=max_tokens - i)

    stats = {
        "steps": len(steps),
        "states_visited": len(set(states_visited)),
        "reachable_states": reachable_count,
        "forced_steps": forced_steps,
        "min_allowed": (min(allowed_counts)
                        if allowed_counts else None),
        "max_allowed": (max(allowed_counts)
                        if allowed_counts else None),
        "masked_mentions": masked_mentions,
        "eos_step": eos_step,
        "shortest_eos_path": shortest_eos,
    }
    return violations, missing, stats


def _constrained_verdict(steps, schema_version, max_tokens,
                         eos_token, transitions,
                         accept_states, tolerance):
    graph, accepting, exact_tolerance = \
        _validate_constrained_args(
            schema_version, max_tokens, eos_token,
            transitions, accept_states, tolerance)
    steps = list(steps)
    violations, missing, stats = _constrained_scan(
        steps, schema_version, max_tokens, eos_token,
        graph, accepting, exact_tolerance)
    if violations:
        verdict = "fail"
    elif missing:
        verdict = "unknown"
    else:
        verdict = "pass"
    stats = {**stats, "verdict": verdict,
             "violations": len(violations),
             "missing_evidence": list(missing)}
    return verdict, violations, missing, stats


def verify_constrained_decoding(
        steps, schema_version, max_tokens,
        eos_token="<eos>", transitions=None,
        accept_states=None, tolerance=1e-9):
    """Verify a constrained decoding trace, naming every
    violation found.

    Returns a dict with ``verdict`` (``"pass"``, ``"fail"``,
    or ``"unknown"`` on thin evidence), ``violations`` (one
    entry per broken rule, with the step, state, and token
    named), ``missing_evidence`` (what the trace does not
    state, which is why an unknown is not a pass), and
    ``stats``. Each step is a dict stating ``state``,
    ``allowed`` (tokens the grammar mask left), and
    ``sampled``, plus evidence: ``order`` (pipeline steps,
    mask before temperature and top-p before sampling),
    ``mask_version`` pinned to ``schema_version``,
    ``mask_state`` (the state the mask was computed for, so
    a stale mask fails), and ``probs`` or ``logits`` after
    masking (masked tokens at zero probability or -inf
    logit). With ``transitions`` stated, every reachable
    state must offer a continuation and a path to EOS
    inside ``max_tokens``; without them the verdict is
    unknown, because unvisited states cannot be judged
    from the trace alone. A forced step must carry logprob
    zero or state ``forced_flagged``. Bad arguments (a
    non-positive ``max_tokens``, a tolerance outside
    [0, 1), malformed transitions) raise ValueError
    instead of stating nothing."""
    verdict, violations, missing, stats = \
        _constrained_verdict(
            steps, schema_version, max_tokens, eos_token,
            transitions, accept_states, tolerance)
    return {"verdict": verdict,
            "violations": violations,
            "missing_evidence": missing,
            "stats": stats}


def constrained_decoding_ok(
        steps, schema_version, max_tokens,
        eos_token="<eos>", transitions=None,
        accept_states=None, tolerance=1e-9):
    """Predicate form: (True, None) only when the trace
    passes with full evidence. A fail returns (False,
    counterexample) carrying every violation; an unknown
    on thin evidence also returns False, with the missing
    evidence named, because a contract that passes on no
    evidence proves nothing. Use
    ``verify_constrained_decoding`` when pass, fail, and
    unknown must stay distinct."""
    verdict, violations, missing, stats = \
        _constrained_verdict(
            steps, schema_version, max_tokens, eos_token,
            transitions, accept_states, tolerance)
    if verdict == "pass":
        return True, None
    if verdict == "fail":
        first = violations[0]
        return False, {
            **first,
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    return False, {
        "reason": "constrained decoding: insufficient "
                  "evidence to settle the statement "
                  "(unknown, not a pass)",
        "kind": "insufficient_evidence",
        "missing_evidence": missing,
        "violations": [],
    }


def constrained_decoding_stats(
        steps, schema_version, max_tokens,
        eos_token="<eos>", transitions=None,
        accept_states=None, tolerance=1e-9):
    """Constrained decoding arithmetic over a trace,
    without a verdict of its own beyond the counts: steps,
    states visited and reachable, forced steps, smallest
    and largest allowed set, masked token mentions in the
    stated probs and logits, the EOS step, the shortest
    EOS path from the first state, and the violation and
    missing evidence counts. Raises ValueError for bad
    arguments; use ``verify_constrained_decoding`` for
    the named violations."""
    _, _, _, stats = _constrained_verdict(
        steps, schema_version, max_tokens, eos_token,
        transitions, accept_states, tolerance)
    return stats


def constrained_decoding_contract(
        schema_version, max_tokens, eos_token="<eos>",
        transitions=None, accept_states=None,
        tolerance=1e-9, name="constrained_decoding"):
    """Contract for fn(steps, ...) -> trace rows, where
    the output trace must pass the constrained decoding
    statement with full evidence; an unknown on thin
    evidence fails the contract, since check() passing on
    no evidence would prove nothing. The statement is
    snapshotted when the contract is built, so later
    mutation cannot rewrite it, and a self-contradicting
    statement raises ValueError there instead of failing
    every check later. The input batch must be dict rows
    carrying state, allowed, and sampled; that
    precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed
    batch that fails for the wrong reason."""
    _validate_constrained_args(
        schema_version, max_tokens, eos_token,
        transitions, accept_states, tolerance)
    snapshot = copy.deepcopy(
        (schema_version, max_tokens, eos_token,
         transitions, accept_states, tolerance))

    def requires(rows, *rest):
        if not isinstance(rows, list) or not rows:
            return False
        return all(isinstance(row, dict)
                   and all(col in row for col in
                           ("state", "allowed",
                            "sampled"))
                   for row in rows)

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, list):
            return False
        ok, _ = constrained_decoding_ok(result, *snapshot)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_constrained_decoding(
        steps, schema_version, max_tokens,
        eos_token="<eos>", transitions=None,
        accept_states=None, tolerance=1e-9) -> Report:
    """Exact constrained decoding check over a trace you
    already have. Verdict TESTED is a pass with full
    evidence over these steps, FAILED names every
    violation in the counterexample, and UNKNOWN means
    the trace states too little to settle the statement
    (no order, no mask version or state, no probs or
    logits, no transitions, or a prefix that stops before
    EOS), with the missing evidence named instead of a
    pass dressed as proof."""
    steps = list(steps)
    verdict, violations, missing, stats = \
        _constrained_verdict(
            steps, schema_version, max_tokens, eos_token,
            transitions, accept_states, tolerance)
    report = Report(
        function="check_constrained_decoding",
        verdict={"pass": Verdict.TESTED,
                 "fail": Verdict.FAILED,
                 "unknown": Verdict.UNKNOWN}[verdict],
        cases_run=len(steps))
    if verdict == "fail":
        report.counterexample = {
            **violations[0],
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    elif verdict == "unknown":
        report.counterexample = {
            "reason": "constrained decoding: "
                      "insufficient evidence to settle "
                      "the statement (unknown, not a "
                      "pass)",
            "kind": "insufficient_evidence",
            "missing_evidence": missing,
        }
    report.notes.append(
        "exact over the trace and transitions given; "
        "whether the grammar matches the schema it "
        "claims to encode, whether the stated "
        "transitions are the real grammar rather than a "
        "simplified copy, and whether the mask at "
        "unvisited states would match the transitions "
        "are outside what these rows can settle, and "
        "future generations are not covered")
    report.notes.append(
        f"constrained decoding: steps={stats['steps']} "
        f"states_visited={stats['states_visited']} "
        f"reachable_states={stats['reachable_states']} "
        f"forced_steps={stats['forced_steps']} "
        f"min_allowed={stats['min_allowed']} "
        f"eos_step={stats['eos_step']} "
        f"shortest_eos_path={stats['shortest_eos_path']} "
        f"violations={stats['violations']}")
    return report


# --- LoRA adapter merge -----------------------------------------------
# A LoRA adapter is a low rank update, scaling times B at A, trained
# against one base model. Merging folds that update into the base
# weights so serving needs no adapter path. Each part breaks
# quietly. Merging with alpha instead of alpha over rank, or with
# A and B swapped in shape, serves a different model than the one
# that was evaluated. Merging into a newer base revision, or with
# a tokenizer the adapter never saw, pairs weights that were never
# trained together. Leaving the adapter active after the merge
# applies the update twice. An unmerge that does not restore the
# base makes the merge irreversible in practice, so the next
# adapter starts from contaminated weights. Nucleus and
# constrained decoding contracts judge sampling; none recomputes
# a merged weight, so all of these pass both and fail here.
#
# The statement, over one merge record (a plain dict): the record
# states the base model revision and tokenizer revision it was
# merged against, the rank, alpha, and scaling, the target
# modules, the dtype and device, whether it is merged, whether
# the adapter is still active, and one entry per module carrying
# the base weight, the LoRA A and B matrices, the merged weight,
# and the weight after unmerging. The merged weight must equal
# base plus alpha over rank times B at A, recomputed cell by
# cell, within the stated tolerance. The unmerged weight must
# equal the base within the same tolerance. A merged record with
# the adapter still active fails, because serving would apply
# the update twice. Every target module must appear exactly
# once and no other module may appear.
#
# Verdicts name the evidence honestly. A record that breaks a
# stated rule is a violation, and every violation found is
# named, not just the first. Missing evidence (no revision, no
# rank, alpha, or scaling, no target modules, no dtype or
# device, no merged or adapter active flag, no modules, or a
# module without its unmerged weight) is unknown, not a pass.
# Malformed records (a matrix that is not a list of rows of
# finite numbers, a bool where a number belongs, a ragged
# matrix, a shape that cannot multiply) fail, because a record
# that cannot be read is not thin evidence, it is wrong.
# Whether the adapter was trained well, whether the stated base
# weights are the real checkpoint rather than a copy, and
# whether serving loads this record rather than another one are
# outside what these numbers can settle; the report note says so.


def _validate_lora_args(base_model_revision,
                        tokenizer_revision, rank, alpha,
                        target_modules, dtype, device,
                        tolerance):
    for label, value in (
            ("base_model_revision", base_model_revision),
            ("tokenizer_revision", tokenizer_revision)):
        if not _is_token(value):
            raise ValueError(
                f"{label} must be a non-empty string or "
                f"an int, got {value!r}; the adapter is "
                "pinned to it, so it has to name a "
                "revision")
    if isinstance(rank, bool) \
            or not isinstance(rank, int) or rank <= 0:
        raise ValueError(
            f"rank must be a positive int, got {rank!r}")
    if isinstance(alpha, bool) \
            or not isinstance(alpha, (int, float)) \
            or not math.isfinite(alpha) or alpha == 0:
        raise ValueError(
            "alpha must be a finite non-zero number, "
            f"got {alpha!r}")
    if isinstance(target_modules, (str, bytes)) \
            or not isinstance(target_modules,
                              (list, tuple)) \
            or not target_modules \
            or any(not isinstance(name, str) or not name
                   for name in target_modules) \
            or len(set(target_modules)) \
            != len(target_modules):
        raise ValueError(
            "target_modules must be a non-empty list of "
            "unique non-empty module names, got "
            f"{target_modules!r}")
    for label, value in (("dtype", dtype),
                         ("device", device)):
        if not isinstance(value, str) or not value:
            raise ValueError(
                f"{label} must be a non-empty string, "
                f"got {value!r}")
    if isinstance(tolerance, bool) \
            or not isinstance(tolerance, (int, float)) \
            or not math.isfinite(tolerance) \
            or tolerance < 0:
        raise ValueError(
            "tolerance must be a finite number at or "
            f"above 0, got {tolerance!r}")
    return list(target_modules)


def _lora_matrix(value):
    """(rows, cols, cells) for a matrix of finite numbers,
    or None when the value is not one. Cells are floats."""
    if not isinstance(value, (list, tuple)) or not value:
        return None
    cells = []
    width = None
    for row in value:
        if not isinstance(row, (list, tuple)) or not row:
            return None
        if width is None:
            width = len(row)
        elif len(row) != width:
            return None
        out_row = []
        for cell in row:
            if isinstance(cell, bool) \
                    or not isinstance(cell, (int, float)) \
                    or not math.isfinite(cell):
                return None
            out_row.append(float(cell))
        cells.append(out_row)
    return len(cells), width, cells


def _lora_scan(record, base_model_revision,
               tokenizer_revision, rank, alpha,
               target_modules, dtype, device, tolerance):
    violations = []
    missing = []

    def violate(kind, reason, **fields):
        violations.append({"kind": kind,
                           "reason": "LoRA merge: "
                           + reason, **fields})

    def miss(what, **fields):
        entry = what
        if fields:
            entry = what + " (" + ", ".join(
                f"{key}={value!r}"
                for key, value in fields.items()) + ")"
        if entry not in missing:
            missing.append(entry)

    scaling = alpha / rank
    stats = {
        "modules": 0,
        "target_modules": len(target_modules),
        "rank": rank,
        "alpha": alpha,
        "scaling": scaling,
        "base_parameters": 0,
        "adapter_parameters": 0,
        "merged_parameters": 0,
        "max_merge_error": None,
        "max_unmerge_error": None,
        "worst_merge_module": None,
        "dtype": dtype,
        "device": device,
    }
    if not isinstance(record, dict):
        violate("malformed_record",
                "record is not a dict stating the merge",
                record_type=type(record).__name__)
        return violations, missing, stats

    pinned = (
        ("base_model_revision", base_model_revision,
         "base_revision_mismatch",
         "adapter was merged against a different base "
         "model revision than the one stated"),
        ("tokenizer_revision", tokenizer_revision,
         "tokenizer_revision_mismatch",
         "adapter was merged against a different "
         "tokenizer revision than the one stated"),
        ("dtype", dtype, "dtype_mismatch",
         "merged weights carry a different dtype than "
         "the one stated"),
        ("device", device, "device_mismatch",
         "merged weights sit on a different device "
         "than the one stated"),
    )
    for field, stated, kind, reason in pinned:
        if field not in record:
            miss(f"no {field}, so the merge cannot be "
                 "pinned to the stated value")
        elif record[field] != stated:
            violate(kind, reason,
                    **{field: repr(record[field]),
                       "stated_" + field: repr(stated)})

    if "rank" not in record:
        miss("no rank, so the scaling cannot be "
             "checked against the adapter shapes")
    elif record["rank"] != rank \
            or isinstance(record["rank"], bool):
        violate("rank_mismatch",
                "record states a different rank than "
                "the one stated",
                rank=repr(record["rank"]),
                stated_rank=rank)
    if "alpha" not in record:
        miss("no alpha, so the scaling cannot be "
             "checked")
    elif isinstance(record["alpha"], bool) \
            or not isinstance(record["alpha"],
                              (int, float)) \
            or not math.isfinite(record["alpha"]) \
            or abs(record["alpha"] - alpha) > tolerance:
        violate("alpha_mismatch",
                "record states a different alpha than "
                "the one stated",
                alpha=repr(record["alpha"]),
                stated_alpha=alpha)
    if "scaling" not in record:
        miss("no scaling, so the multiplier applied "
             "at merge time is unstated")
    elif isinstance(record["scaling"], bool) \
            or not isinstance(record["scaling"],
                              (int, float)) \
            or not math.isfinite(record["scaling"]) \
            or abs(record["scaling"] - scaling) \
            > tolerance:
        violate("scaling_mismatch",
                "stated scaling is not alpha over rank, "
                "so the merge applied a different "
                "multiplier than the adapter states",
                scaling=repr(record["scaling"]),
                expected_scaling=scaling)

    if "target_modules" not in record:
        miss("no target_modules, so which modules the "
             "adapter targets is unstated")
    elif not isinstance(record["target_modules"],
                        (list, tuple)) \
            or list(record["target_modules"]) \
            != target_modules:
        violate("target_modules_mismatch",
                "record states different target modules "
                "than the ones stated",
                target_modules=repr(
                    record["target_modules"]),
                stated_target_modules=repr(
                    target_modules))

    merged_flag = record.get("merged")
    if "merged" not in record:
        miss("no merged flag, so whether the update "
             "was folded into the base is unstated")
    elif not isinstance(merged_flag, bool):
        violate("malformed_record",
                "merged flag is not a bool",
                merged=repr(merged_flag))
    elif not merged_flag:
        violate("not_merged",
                "record states the adapter was not "
                "merged into the base weights")
    active_flag = record.get("adapter_active")
    if "adapter_active" not in record:
        miss("no adapter_active flag, so whether "
             "serving would apply the update twice is "
             "unstated")
    elif not isinstance(active_flag, bool):
        violate("malformed_record",
                "adapter_active flag is not a bool",
                adapter_active=repr(active_flag))
    elif merged_flag is True and active_flag:
        violate("adapter_still_active",
                "adapter is still active after the "
                "merge, so serving applies the update "
                "twice, once folded in and once live")

    modules = record.get("modules")
    if "modules" not in record or modules == []:
        miss("no modules, so no merged weight can be "
             "recomputed")
        return violations, missing, stats
    if not isinstance(modules, (list, tuple)):
        violate("malformed_record",
                "modules is not a list of module "
                "entries",
                modules_type=type(modules).__name__)
        return violations, missing, stats
    stats["modules"] = len(modules)

    seen = {}
    for index, entry in enumerate(modules):
        if not isinstance(entry, dict) \
                or not isinstance(entry.get("name"), str) \
                or not entry.get("name"):
            violate("malformed_module",
                    "module entry does not state a "
                    "module name",
                    module_index=index)
            continue
        name = entry["name"]
        if name in seen:
            violate("duplicate_module",
                    "module appears more than once, so "
                    "which merged weight serving loads "
                    "is ambiguous",
                    module=name,
                    module_index=index,
                    first_index=seen[name])
            continue
        seen[name] = index
        if name not in target_modules:
            violate("unexpected_module",
                    "module is merged but is not one of "
                    "the stated target modules",
                    module=name)
        for field, stated, kind in (
                ("dtype", dtype, "dtype_mismatch"),
                ("device", device, "device_mismatch")):
            if field in entry and entry[field] != stated:
                violate(kind,
                        f"module carries a different "
                        f"{field} than the one stated",
                        module=name,
                        **{field: repr(entry[field]),
                           "stated_" + field:
                           repr(stated)})
        matrices = {}
        readable = True
        for field in ("base", "lora_a", "lora_b",
                      "merged"):
            if field not in entry:
                miss(f"module has no {field} weight, "
                     "so the merged weight cannot be "
                     "recomputed", module=name)
                readable = False
                continue
            parsed = _lora_matrix(entry[field])
            if parsed is None:
                violate("malformed_matrix",
                        f"{field} is not a matrix of "
                        "finite numbers",
                        module=name, field=field)
                readable = False
                continue
            matrices[field] = parsed
        unmerged = None
        if "unmerged" not in entry:
            miss("module has no unmerged weight, so "
                 "whether unmerging restores the base "
                 "is unstated", module=name)
        else:
            unmerged = _lora_matrix(entry["unmerged"])
            if unmerged is None:
                violate("malformed_matrix",
                        "unmerged is not a matrix of "
                        "finite numbers",
                        module=name, field="unmerged")
        if not readable:
            continue
        base_rows, base_cols, base = matrices["base"]
        a_rows, a_cols, lora_a = matrices["lora_a"]
        b_rows, b_cols, lora_b = matrices["lora_b"]
        m_rows, m_cols, merged = matrices["merged"]
        stats["base_parameters"] += base_rows * base_cols
        stats["adapter_parameters"] += \
            a_rows * a_cols + b_rows * b_cols
        stats["merged_parameters"] += m_rows * m_cols
        shape_ok = True
        if a_rows != rank or b_cols != rank:
            violate("rank_mismatch",
                    "adapter shapes do not carry the "
                    "stated rank: A must have rank rows "
                    "and B must have rank columns",
                    module=name,
                    lora_a_shape=f"{a_rows}x{a_cols}",
                    lora_b_shape=f"{b_rows}x{b_cols}",
                    stated_rank=rank)
            shape_ok = False
        if b_rows != base_rows or a_cols != base_cols:
            violate("shape_mismatch",
                    "adapter shapes do not line up with "
                    "the base weight: B rows and A "
                    "columns must match the base shape",
                    module=name,
                    base_shape=f"{base_rows}x{base_cols}",
                    lora_a_shape=f"{a_rows}x{a_cols}",
                    lora_b_shape=f"{b_rows}x{b_cols}")
            shape_ok = False
        if (m_rows, m_cols) != (base_rows, base_cols):
            violate("shape_mismatch",
                    "merged weight does not carry the "
                    "base weight shape",
                    module=name,
                    base_shape=f"{base_rows}x{base_cols}",
                    merged_shape=f"{m_rows}x{m_cols}")
            shape_ok = False
        if unmerged is not None \
                and (unmerged[0], unmerged[1]) \
                != (base_rows, base_cols):
            violate("shape_mismatch",
                    "unmerged weight does not carry "
                    "the base weight shape",
                    module=name,
                    base_shape=f"{base_rows}x{base_cols}",
                    unmerged_shape=f"{unmerged[0]}x"
                    f"{unmerged[1]}")
            shape_ok = False
        if not shape_ok:
            continue
        worst = 0.0
        worst_cell = None
        for i in range(base_rows):
            for j in range(base_cols):
                update = sum(lora_b[i][k] * lora_a[k][j]
                             for k in range(rank))
                expected = base[i][j] + scaling * update
                error = abs(merged[i][j] - expected)
                if error > worst:
                    worst = error
                    worst_cell = (i, j, expected,
                                  merged[i][j])
        if stats["max_merge_error"] is None \
                or worst > stats["max_merge_error"]:
            stats["max_merge_error"] = worst
            stats["worst_merge_module"] = name
        if worst > tolerance:
            i, j, expected, actual = worst_cell
            violate("merged_weight_mismatch",
                    "merged weight is not base plus "
                    "alpha over rank times B at A, "
                    "recomputed cell by cell",
                    module=name, row=i, column=j,
                    expected=expected, actual=actual,
                    error=worst, tolerance=tolerance)
        if unmerged is not None:
            cells = unmerged[2]
            worst_unmerge = max(
                abs(cells[i][j] - base[i][j])
                for i in range(base_rows)
                for j in range(base_cols))
            if stats["max_unmerge_error"] is None \
                    or worst_unmerge \
                    > stats["max_unmerge_error"]:
                stats["max_unmerge_error"] = \
                    worst_unmerge
            if worst_unmerge > tolerance:
                violate("unmerge_mismatch",
                        "unmerging does not restore "
                        "the base weight, so the next "
                        "adapter would start from "
                        "contaminated weights",
                        module=name,
                        error=worst_unmerge,
                        tolerance=tolerance)
    for name in target_modules:
        if name not in seen:
            violate("missing_target_module",
                    "stated target module has no merged "
                    "weight in the record, so serving "
                    "runs that module without the "
                    "adapter update",
                    module=name)
    return violations, missing, stats


def _lora_verdict(record, base_model_revision,
                  tokenizer_revision, rank, alpha,
                  target_modules, dtype, device,
                  tolerance):
    targets = _validate_lora_args(
        base_model_revision, tokenizer_revision, rank,
        alpha, target_modules, dtype, device, tolerance)
    violations, missing, stats = _lora_scan(
        record, base_model_revision, tokenizer_revision,
        rank, alpha, targets, dtype, device, tolerance)
    if violations:
        verdict = "fail"
    elif missing:
        verdict = "unknown"
    else:
        verdict = "pass"
    stats = {**stats,
             "violations": len(violations),
             "missing_evidence": list(missing)}
    return verdict, violations, missing, stats


def verify_lora_merge(record, base_model_revision,
                      tokenizer_revision, rank, alpha,
                      target_modules, dtype, device,
                      tolerance=1e-6):
    """Verify a LoRA adapter merge record, naming every
    violation found.

    Returns a dict with ``verdict`` (``"pass"``,
    ``"fail"``, or ``"unknown"`` on thin evidence),
    ``violations`` (one entry per broken rule, with the
    module and cell named), ``missing_evidence`` (what
    the record does not state, which is why an unknown
    is not a pass), and ``stats``. The record states the
    base model and tokenizer revisions, rank, alpha,
    scaling, target modules, dtype, device, merged and
    adapter active flags, and per module the base, LoRA
    A, LoRA B, merged, and unmerged weights. The merged
    weight must equal base plus alpha over rank times B
    at A within ``tolerance``, unmerging must restore
    the base, and a merged record with the adapter still
    active fails because serving would apply the update
    twice. Bad arguments (a non-positive rank, a zero
    or non-finite alpha, empty or duplicated target
    modules, a negative tolerance) raise ValueError
    instead of stating nothing."""
    verdict, violations, missing, stats = _lora_verdict(
        record, base_model_revision, tokenizer_revision,
        rank, alpha, target_modules, dtype, device,
        tolerance)
    return {"verdict": verdict,
            "violations": violations,
            "missing_evidence": missing,
            "stats": stats}


def lora_merge_ok(record, base_model_revision,
                  tokenizer_revision, rank, alpha,
                  target_modules, dtype, device,
                  tolerance=1e-6):
    """Predicate form: (True, None) only when the merge
    passes with full evidence. A fail returns (False,
    counterexample) carrying every violation; an unknown
    on thin evidence also returns False, with the
    missing evidence named, because a contract that
    passes on no evidence proves nothing. Use
    ``verify_lora_merge`` when pass, fail, and unknown
    must stay distinct."""
    verdict, violations, missing, stats = _lora_verdict(
        record, base_model_revision, tokenizer_revision,
        rank, alpha, target_modules, dtype, device,
        tolerance)
    if verdict == "pass":
        return True, None
    if verdict == "fail":
        first = violations[0]
        return False, {
            **first,
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    return False, {
        "reason": "LoRA merge: insufficient evidence "
                  "to settle the statement (unknown, "
                  "not a pass)",
        "kind": "insufficient_evidence",
        "missing_evidence": missing,
        "violations": [],
    }


def lora_merge_stats(record, base_model_revision,
                     tokenizer_revision, rank, alpha,
                     target_modules, dtype, device,
                     tolerance=1e-6):
    """LoRA merge arithmetic over a record, without a
    verdict: module and target counts, rank, alpha,
    scaling, base, adapter, and merged parameter counts,
    the largest merge and unmerge errors and the module
    carrying the largest merge error, the stated dtype
    and device, and the violation and missing evidence
    counts. Raises ValueError for bad arguments; use
    ``verify_lora_merge`` for the named violations."""
    _, _, _, stats = _lora_verdict(
        record, base_model_revision, tokenizer_revision,
        rank, alpha, target_modules, dtype, device,
        tolerance)
    return stats


def lora_merge_contract(base_model_revision,
                        tokenizer_revision, rank, alpha,
                        target_modules, dtype, device,
                        tolerance=1e-6,
                        name="lora_merge"):
    """Contract for fn(spec, ...) -> merge record, where
    the output record must pass the LoRA merge statement
    with full evidence; an unknown on thin evidence
    fails the contract, since check() passing on no
    evidence would prove nothing. The statement is
    snapshotted when the contract is built, so later
    mutation cannot rewrite it, and a self-contradicting
    statement raises ValueError there instead of failing
    every check later. The input must be a dict stating
    a non-empty modules list; that precondition is what
    lets check() shrink a counterexample without
    shrinking it into a malformed input that fails for
    the wrong reason."""
    _validate_lora_args(
        base_model_revision, tokenizer_revision, rank,
        alpha, target_modules, dtype, device, tolerance)
    snapshot = copy.deepcopy(
        (base_model_revision, tokenizer_revision, rank,
         alpha, target_modules, dtype, device,
         tolerance))

    def requires(spec, *rest):
        return isinstance(spec, dict) \
            and isinstance(spec.get("modules"), list) \
            and bool(spec["modules"])

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, dict):
            return False
        ok, _ = lora_merge_ok(result, *snapshot)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_lora_merge(record, base_model_revision,
                     tokenizer_revision, rank, alpha,
                     target_modules, dtype, device,
                     tolerance=1e-6) -> Report:
    """Exact LoRA merge check over a record you already
    have. Verdict TESTED is a pass with full evidence
    over these modules, FAILED names every violation in
    the counterexample, and UNKNOWN means the record
    states too little to settle the statement (no
    revision, rank, alpha, scaling, target modules,
    dtype, device, merged or adapter active flag, no
    modules, or no unmerged weight), with the missing
    evidence named instead of a pass dressed as proof."""
    verdict, violations, missing, stats = _lora_verdict(
        record, base_model_revision, tokenizer_revision,
        rank, alpha, target_modules, dtype, device,
        tolerance)
    report = Report(
        function="check_lora_merge",
        verdict={"pass": Verdict.TESTED,
                 "fail": Verdict.FAILED,
                 "unknown": Verdict.UNKNOWN}[verdict],
        cases_run=stats["modules"])
    if verdict == "fail":
        report.counterexample = {
            **violations[0],
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    elif verdict == "unknown":
        report.counterexample = {
            "reason": "LoRA merge: insufficient "
                      "evidence to settle the "
                      "statement (unknown, not a "
                      "pass)",
            "kind": "insufficient_evidence",
            "missing_evidence": missing,
        }
    report.notes.append(
        "exact over the record given; whether the "
        "adapter was trained well, whether the stated "
        "base weights are the real checkpoint rather "
        "than a copy, and whether serving loads this "
        "record rather than another one are outside "
        "what these numbers can settle, and future "
        "merges are not covered")
    report.notes.append(
        f"LoRA merge: modules={stats['modules']} "
        f"rank={stats['rank']} "
        f"scaling={stats['scaling']} "
        f"max_merge_error={stats['max_merge_error']} "
        f"max_unmerge_error="
        f"{stats['max_unmerge_error']} "
        f"violations={stats['violations']}")
    return report


# Speculative decoding (draft and target) contracts.
#
# A small draft model proposes gamma tokens, the target model
# scores them in one pass, and the output is supposed to follow
# the target distribution exactly, only faster. That exactness
# rests on one rule per proposed token x, with draft probability
# q(x), target probability p(x), and a uniform draw u in [0, 1):
# accept x when u is below min(1, p(x) / q(x)). The first
# rejection stops the round: the replacement token is drawn from
# the residual distribution norm(max(0, p - q)) at that position,
# and every later draft token is discarded, because it was
# conditioned on a prefix that never happened. When every draft
# token is accepted, one bonus token is drawn from the target
# distribution at the next position, so a round emits the
# accepted prefix plus exactly one more token.
#
# Each shortcut breaks the distribution quietly. Accepting every
# draft token serves the draft model. Resampling a rejection from
# the target distribution instead of the residual double counts
# the mass the draft already proposed. Emitting a token after a
# rejection publishes text conditioned on a rejected prefix.
# Skipping the bonus token wastes the one free token per round
# and shifts every later position. None of these raise an error;
# the text just stops being target distributed.
#
# The record states the draft model, target model, and tokenizer
# revisions, the mode (sampling; a greedy trace follows a
# different rule and is not judged here), gamma, and per round
# the start position, the draft tokens, and one step per examined
# draft token: position, draft token, draft distribution, target
# distribution, uniform draw, and the accepted flag. A rejection
# round also states the residual distribution and the resampled
# token; an all accepted round states the bonus target
# distribution and the bonus token. Every round states the
# emitted tokens. Distributions are sparse dicts from token to
# probability; a token absent from a distribution has probability
# zero there. Positions must run consecutively within a round
# and across rounds, so a round that starts where the previous
# round did not end fails naming both positions.
#
# Verdicts name the evidence honestly. A record that breaks a
# stated rule is a violation, and every violation found is named,
# not just the first. Missing evidence (no revision, mode, gamma,
# or rounds, a round without its start position, draft tokens,
# steps, or emitted tokens, a step without its distributions,
# uniform draw, or accepted flag, a rejection without its
# residual distribution or resampled token, an all accepted round
# without its bonus distribution or bonus token) is unknown, not
# a pass. Malformed records (a distribution that does not sum to
# 1, a probability outside [0, 1], a uniform draw outside [0, 1),
# a draft token the draft distribution gives probability zero, a
# bool where a token or number belongs) fail, because a record
# that cannot be read is not thin evidence, it is wrong. Whether
# the stated distributions are the ones the models actually
# produced, whether the uniform draws were drawn fairly rather
# than chosen after the fact, and whether the resampled and bonus
# tokens were drawn from their distributions rather than picked
# from inside their support are outside what these numbers can
# settle; the report note says so.


def _spec_token_ok(value):
    return (isinstance(value, int)
            and not isinstance(value, bool)) \
        or (isinstance(value, str) and bool(value))


def _validate_spec_args(draft_model_revision,
                        target_model_revision,
                        tokenizer_revision, gamma,
                        eos_token, tolerance):
    for label, value in (
            ("draft_model_revision", draft_model_revision),
            ("target_model_revision",
             target_model_revision),
            ("tokenizer_revision", tokenizer_revision)):
        if not _is_token(value):
            raise ValueError(
                f"{label} must be a non-empty string or "
                f"an int, got {value!r}; the trace is "
                "pinned to it, so it has to name a "
                "revision")
    if isinstance(gamma, bool) \
            or not isinstance(gamma, int) or gamma <= 0:
        raise ValueError(
            f"gamma must be a positive int, got {gamma!r}")
    if eos_token is not None and not _spec_token_ok(eos_token):
        raise ValueError(
            "eos_token must be an int token id, a "
            f"non-empty string, or None, got {eos_token!r}")
    if isinstance(tolerance, bool) \
            or not isinstance(tolerance, (int, float)) \
            or not math.isfinite(tolerance) \
            or tolerance < 0:
        raise ValueError(
            "tolerance must be a finite number at or "
            f"above 0, got {tolerance!r}")


def _spec_distribution(value, tolerance):
    """A sparse token to probability dict, or None when the
    value is not one: tokens are int ids or non-empty strings,
    probabilities are finite numbers in [0, 1], and the total
    sits within tolerance of 1."""
    if not isinstance(value, dict) or not value:
        return None
    out = {}
    for token, prob in value.items():
        if not _spec_token_ok(token):
            return None
        if isinstance(prob, bool) \
                or not isinstance(prob, (int, float)) \
                or not math.isfinite(prob) \
                or prob < 0 or prob > 1:
            return None
        out[token] = float(prob)
    if abs(sum(out.values()) - 1.0) > tolerance:
        return None
    return out


def _spec_scan(record, draft_model_revision,
               target_model_revision, tokenizer_revision,
               gamma, eos_token, tolerance):
    violations = []
    missing = []

    def violate(kind, reason, **fields):
        violations.append(
            {"kind": kind,
             "reason": "speculative decoding: " + reason,
             **fields})

    def miss(what, **fields):
        entry = what
        if fields:
            entry = what + " (" + ", ".join(
                f"{key}={value!r}"
                for key, value in fields.items()) + ")"
        if entry not in missing:
            missing.append(entry)

    stats = {
        "rounds": 0,
        "gamma": gamma,
        "draft_tokens": 0,
        "examined_tokens": 0,
        "accepted_tokens": 0,
        "rejected_rounds": 0,
        "bonus_tokens": 0,
        "emitted_tokens": 0,
        "acceptance_rate": None,
        "tokens_per_round": None,
    }
    if not isinstance(record, dict):
        violate("malformed_record",
                "record is not a dict stating the trace",
                record_type=type(record).__name__)
        return violations, missing, stats

    pinned = (
        ("draft_model_revision", draft_model_revision,
         "draft_revision_mismatch",
         "draft tokens were proposed by a different "
         "draft model revision than the one stated"),
        ("target_model_revision", target_model_revision,
         "target_revision_mismatch",
         "draft tokens were scored by a different "
         "target model revision than the one stated"),
        ("tokenizer_revision", tokenizer_revision,
         "tokenizer_revision_mismatch",
         "trace was recorded under a different "
         "tokenizer revision than the one stated"),
    )
    for field, stated, kind, reason in pinned:
        if field not in record:
            miss(f"no {field}, so the trace cannot be "
                 "pinned to the stated value")
        elif record[field] != stated:
            violate(kind, reason,
                    **{field: repr(record[field]),
                       "stated_" + field: repr(stated)})

    if "mode" not in record:
        miss("no mode, so whether the sampling "
             "acceptance rule is the rule this trace "
             "claims is unstated")
    elif record["mode"] != "sampling":
        violate("mode_mismatch",
                "trace does not state sampling mode, so "
                "the acceptance rule checked here is not "
                "the rule it claims to follow",
                mode=repr(record["mode"]))
    if "gamma" not in record:
        miss("no gamma, so the stated draft length "
             "cannot be checked")
    elif record["gamma"] != gamma \
            or isinstance(record["gamma"], bool):
        violate("gamma_mismatch",
                "record states a different gamma than "
                "the one stated",
                gamma=repr(record["gamma"]),
                stated_gamma=gamma)

    rounds = record.get("rounds")
    if "rounds" not in record or rounds == []:
        miss("no rounds, so no acceptance decision "
             "can be recomputed")
        return violations, missing, stats
    if not isinstance(rounds, (list, tuple)):
        violate("malformed_record",
                "rounds is not a list of round entries",
                rounds_type=type(rounds).__name__)
        return violations, missing, stats
    stats["rounds"] = len(rounds)

    expected_start = None
    eos_seen = False
    for r_index, entry in enumerate(rounds):
        if eos_seen:
            violate("rounds_after_eos",
                    "a round runs after the end of "
                    "sequence token was emitted",
                    round=r_index)
        if not isinstance(entry, dict):
            violate("malformed_round",
                    "round entry is not a dict stating "
                    "the round",
                    round=r_index)
            expected_start = None
            continue

        start = entry.get("start_position")
        start_ok = isinstance(start, int) \
            and not isinstance(start, bool) and start >= 0
        if "start_position" not in entry:
            miss("round has no start_position, so "
                 "position continuity cannot be checked",
                 round=r_index)
        elif not start_ok:
            violate("malformed_round",
                    "start_position is not a non-negative "
                    "int",
                    round=r_index,
                    start_position=repr(start))
        elif expected_start is not None \
                and start != expected_start:
            violate("position_gap",
                    "round starts at a position the "
                    "previous round did not end at, so "
                    "tokens were skipped or repeated "
                    "between rounds",
                    round=r_index, start_position=start,
                    expected_start_position=expected_start)

        draft_tokens = entry.get("draft_tokens")
        draft_ok = isinstance(draft_tokens, (list, tuple))
        if "draft_tokens" not in entry:
            miss("round has no draft_tokens, so what "
                 "the draft model proposed is unstated",
                 round=r_index)
            draft_tokens = []
        elif not draft_ok:
            violate("malformed_round",
                    "draft_tokens is not a list of tokens",
                    round=r_index)
            draft_tokens = []
        else:
            stats["draft_tokens"] += len(draft_tokens)
            if len(draft_tokens) != gamma:
                violate("draft_length_mismatch",
                        "round proposes a number of draft "
                        "tokens other than the stated "
                        "gamma",
                        round=r_index,
                        draft_tokens=len(draft_tokens),
                        stated_gamma=gamma)
            for token in draft_tokens:
                if not _spec_token_ok(token):
                    violate("malformed_round",
                            "draft token is not an int "
                            "token id or a non-empty "
                            "string",
                            round=r_index,
                            draft_token=repr(token))

        steps = entry.get("steps")
        if "steps" not in entry:
            miss("round has no steps, so no acceptance "
                 "decision can be recomputed",
                 round=r_index)
            steps = []
        elif not isinstance(steps, (list, tuple)):
            violate("malformed_round",
                    "steps is not a list of step entries",
                    round=r_index)
            steps = []

        accepted_prefix = []
        rejection = None
        examined = 0
        for s_index, step in enumerate(steps):
            if rejection is not None:
                violate("step_after_rejection",
                        "a draft token past the first "
                        "rejection was examined, but it "
                        "was conditioned on a prefix that "
                        "never happened and must be "
                        "discarded unexamined",
                        round=r_index, step=s_index,
                        rejection_step=rejection[0])
                continue
            if not isinstance(step, dict):
                violate("malformed_step",
                        "step entry is not a dict "
                        "stating the decision",
                        round=r_index, step=s_index)
                continue
            examined += 1
            if s_index >= len(draft_tokens):
                violate("step_without_draft_token",
                        "step examines more draft tokens "
                        "than the round proposed",
                        round=r_index, step=s_index)
                continue
            token = draft_tokens[s_index]
            if "draft_token" not in step:
                miss("step has no draft_token, so which "
                     "token was judged is unstated",
                     round=r_index, step=s_index)
            elif step["draft_token"] != token:
                violate("draft_token_mismatch",
                        "step judges a different token "
                        "than the one the draft model "
                        "proposed at this position",
                        round=r_index, step=s_index,
                        draft_token=repr(
                            step["draft_token"]),
                        proposed_token=repr(token))
            if "position" not in step:
                miss("step has no position, so where "
                     "the token sits is unstated",
                     round=r_index, step=s_index)
            elif start_ok and step["position"] != \
                    start + s_index:
                violate("position_mismatch",
                        "step position is not the round "
                        "start plus its index, so the "
                        "target scored a different "
                        "position than the one emitted",
                        round=r_index, step=s_index,
                        position=repr(step["position"]),
                        expected_position=start + s_index)

            draft_dist = target_dist = None
            for field in ("draft_dist", "target_dist"):
                if field not in step:
                    miss(f"step has no {field}, so the "
                         "acceptance threshold cannot be "
                         "recomputed",
                         round=r_index, step=s_index)
                    continue
                parsed = _spec_distribution(
                    step[field], tolerance)
                if parsed is None:
                    violate("malformed_distribution",
                            f"{field} is not a sparse "
                            "distribution summing to 1 "
                            "over int or string tokens",
                            round=r_index, step=s_index,
                            field=field)
                elif field == "draft_dist":
                    draft_dist = parsed
                else:
                    target_dist = parsed

            uniform = step.get("uniform")
            uniform_ok = isinstance(
                uniform, (int, float)) \
                and not isinstance(uniform, bool) \
                and math.isfinite(uniform) \
                and 0 <= uniform < 1
            if "uniform" not in step:
                miss("step has no uniform draw, so the "
                     "acceptance decision cannot be "
                     "recomputed",
                     round=r_index, step=s_index)
            elif not uniform_ok:
                violate("malformed_step",
                        "uniform draw is not a number "
                        "in [0, 1)",
                        round=r_index, step=s_index,
                        uniform=repr(uniform))
            accepted = step.get("accepted")
            if "accepted" not in step:
                miss("step has no accepted flag, so "
                     "the decision taken is unstated",
                     round=r_index, step=s_index)
                accepted = None
            elif not isinstance(accepted, bool):
                violate("malformed_step",
                        "accepted flag is not a bool",
                        round=r_index, step=s_index,
                        accepted=repr(accepted))
                accepted = None

            if draft_dist is None or target_dist is None \
                    or not _spec_token_ok(token):
                continue
            q = draft_dist.get(token, 0.0)
            p = target_dist.get(token, 0.0)
            if q <= 0:
                violate("draft_token_zero_probability",
                        "draft token carries probability "
                        "zero under the draft "
                        "distribution, so it cannot have "
                        "been sampled from it",
                        round=r_index, step=s_index,
                        draft_token=repr(token))
                continue
            threshold = min(1.0, p / q)
            if uniform_ok and accepted is not None:
                expected = uniform < threshold
                if accepted != expected:
                    violate("acceptance_mismatch",
                            "accepted flag does not match "
                            "the uniform draw against "
                            "min(1, p over q), so the "
                            "output is not target "
                            "distributed at this position",
                            round=r_index, step=s_index,
                            draft_token=repr(token),
                            draft_probability=q,
                            target_probability=p,
                            threshold=threshold,
                            uniform=float(uniform),
                            accepted=accepted,
                            expected_accepted=expected)
            if accepted:
                accepted_prefix.append(token)
            elif accepted is False:
                rejection = (s_index, token, draft_dist,
                             target_dist)
        stats["examined_tokens"] += examined
        stats["accepted_tokens"] += len(accepted_prefix)

        emitted = entry.get("emitted_tokens")
        emitted_ok = isinstance(emitted, (list, tuple))
        if "emitted_tokens" not in entry:
            miss("round has no emitted_tokens, so what "
                 "the round published is unstated",
                 round=r_index)
            emitted = None
        elif not emitted_ok:
            violate("malformed_round",
                    "emitted_tokens is not a list of "
                    "tokens",
                    round=r_index)
            emitted = None
        else:
            stats["emitted_tokens"] += len(emitted)
            for token in emitted:
                if not _spec_token_ok(token):
                    violate("malformed_round",
                            "emitted token is not an int "
                            "token id or a non-empty "
                            "string",
                            round=r_index,
                            emitted_token=repr(token))

        replacement = None
        replacement_known = False
        if rejection is not None:
            stats["rejected_rounds"] += 1
            s_index, token, draft_dist, target_dist = \
                rejection
            residual = {}
            mass = 0.0
            for cand in set(draft_dist) | set(target_dist):
                diff = target_dist.get(cand, 0.0) \
                    - draft_dist.get(cand, 0.0)
                if diff > 0:
                    residual[cand] = diff
                    mass += diff
            if mass > 0:
                residual = {cand: prob / mass
                            for cand, prob
                            in residual.items()}
            if "residual_dist" not in entry:
                miss("rejection round has no "
                     "residual_dist, so the "
                     "distribution the replacement was "
                     "drawn from is unstated",
                     round=r_index)
            else:
                stated = _spec_distribution(
                    entry["residual_dist"], tolerance)
                if stated is None:
                    violate("malformed_distribution",
                            "residual_dist is not a "
                            "sparse distribution summing "
                            "to 1 over int or string "
                            "tokens",
                            round=r_index,
                            field="residual_dist")
                else:
                    worst = None
                    for cand in set(stated) | set(residual):
                        error = abs(
                            stated.get(cand, 0.0)
                            - residual.get(cand, 0.0))
                        if worst is None \
                                or error > worst[0]:
                            worst = (error, cand)
                    if worst is not None \
                            and worst[0] > tolerance:
                        violate("residual_mismatch",
                                "stated residual "
                                "distribution is not "
                                "norm(max(0, p minus q)) "
                                "at the rejection "
                                "position, so the "
                                "replacement was not drawn "
                                "from the distribution "
                                "that keeps the output "
                                "target distributed",
                                round=r_index,
                                step=s_index,
                                token=repr(worst[1]),
                                stated_probability=stated.get(
                                    worst[1], 0.0),
                                expected_probability=
                                residual.get(worst[1], 0.0),
                                error=worst[0])
            if "resampled_token" not in entry:
                miss("rejection round has no "
                     "resampled_token, so the "
                     "replacement published is unstated",
                     round=r_index)
            else:
                replacement = entry["resampled_token"]
                replacement_known = True
                if not _spec_token_ok(replacement):
                    violate("malformed_round",
                            "resampled token is not an "
                            "int token id or a non-empty "
                            "string",
                            round=r_index,
                            resampled_token=repr(
                                replacement))
                elif residual.get(replacement, 0.0) <= 0:
                    violate(
                        "resampled_outside_residual",
                        "resampled token carries "
                        "probability zero under the "
                        "residual distribution, so it "
                        "was drawn from some other "
                        "distribution, such as the "
                        "target itself",
                        round=r_index, step=s_index,
                        resampled_token=repr(replacement),
                        target_probability=target_dist.get(
                            replacement, 0.0),
                        draft_probability=draft_dist.get(
                            replacement, 0.0))
            if "bonus_token" in entry:
                violate("bonus_after_rejection",
                        "round states a bonus token "
                        "after a rejection, but the "
                        "bonus token exists only when "
                        "every draft token is accepted",
                        round=r_index)
        elif len(steps) >= len(draft_tokens) \
                and draft_tokens:
            # Every proposed token was examined and none
            # was rejected: the round owes a bonus token.
            if "bonus_target_dist" not in entry:
                miss("all accepted round has no "
                     "bonus_target_dist, so the "
                     "distribution the bonus token was "
                     "drawn from is unstated",
                     round=r_index)
                bonus_dist = None
            else:
                bonus_dist = _spec_distribution(
                    entry["bonus_target_dist"], tolerance)
                if bonus_dist is None:
                    violate("malformed_distribution",
                            "bonus_target_dist is not a "
                            "sparse distribution summing "
                            "to 1 over int or string "
                            "tokens",
                            round=r_index,
                            field="bonus_target_dist")
            if "bonus_token" not in entry:
                miss("all accepted round has no "
                     "bonus_token, so the free token "
                     "the target pass already scored "
                     "was dropped and every later "
                     "position shifts",
                     round=r_index)
            else:
                replacement = entry["bonus_token"]
                replacement_known = True
                stats["bonus_tokens"] += 1
                if not _spec_token_ok(replacement):
                    violate("malformed_round",
                            "bonus token is not an int "
                            "token id or a non-empty "
                            "string",
                            round=r_index,
                            bonus_token=repr(replacement))
                elif bonus_dist is not None \
                        and bonus_dist.get(
                            replacement, 0.0) <= 0:
                    violate("bonus_outside_target",
                            "bonus token carries "
                            "probability zero under the "
                            "bonus target distribution, "
                            "so it was not drawn from "
                            "the target at the next "
                            "position",
                            round=r_index,
                            bonus_token=repr(replacement))
            if "resampled_token" in entry:
                violate("resample_without_rejection",
                        "round states a resampled token "
                        "but no draft token was "
                        "rejected",
                        round=r_index)
        else:
            if steps:
                miss("round examines fewer draft "
                     "tokens than it proposed with no "
                     "rejection, so whether the rest "
                     "were accepted is unstated",
                     round=r_index)

        if emitted is not None and replacement_known:
            expected_emitted = accepted_prefix \
                + [replacement]
            if list(emitted) != expected_emitted:
                violate("emitted_mismatch",
                        "emitted tokens are not the "
                        "accepted prefix plus the one "
                        "replacement or bonus token, so "
                        "a discarded draft token was "
                        "published or an accepted token "
                        "was dropped",
                        round=r_index,
                        emitted_tokens=repr(list(emitted)),
                        expected_emitted_tokens=repr(
                            expected_emitted))
        if emitted is not None and eos_token is not None:
            for token in emitted:
                if eos_seen:
                    violate("tokens_after_eos",
                            "a token was emitted after "
                            "the end of sequence token",
                            round=r_index,
                            emitted_token=repr(token))
                    break
                if token == eos_token:
                    eos_seen = True
        if start_ok and emitted is not None:
            expected_start = start + len(emitted)
        else:
            expected_start = None

    if stats["examined_tokens"]:
        stats["acceptance_rate"] = \
            stats["accepted_tokens"] \
            / stats["examined_tokens"]
    if stats["rounds"]:
        stats["tokens_per_round"] = \
            stats["emitted_tokens"] / stats["rounds"]
    return violations, missing, stats


def _spec_verdict(record, draft_model_revision,
                  target_model_revision,
                  tokenizer_revision, gamma, eos_token,
                  tolerance):
    _validate_spec_args(draft_model_revision,
                        target_model_revision,
                        tokenizer_revision, gamma,
                        eos_token, tolerance)
    violations, missing, stats = _spec_scan(
        record, draft_model_revision,
        target_model_revision, tokenizer_revision,
        gamma, eos_token, tolerance)
    if violations:
        verdict = "fail"
    elif missing:
        verdict = "unknown"
    else:
        verdict = "pass"
    stats = {**stats,
             "violations": len(violations),
             "missing_evidence": list(missing)}
    return verdict, violations, missing, stats


def verify_speculative_decoding(
        record, draft_model_revision,
        target_model_revision, tokenizer_revision, gamma,
        eos_token=None, tolerance=1e-6):
    """Verify a speculative decoding trace, naming every
    violation found.

    Returns a dict with ``verdict`` (``"pass"``, ``"fail"``,
    or ``"unknown"`` on thin evidence), ``violations`` (one
    entry per broken rule, with the round and step named),
    ``missing_evidence`` (what the record does not state,
    which is why an unknown is not a pass), and ``stats``.
    The record states the draft model, target model, and
    tokenizer revisions, mode ``"sampling"``, gamma, and per
    round the start position, draft tokens, one step per
    examined draft token (position, draft token, draft and
    target distributions, uniform draw, accepted flag), the
    residual distribution and resampled token after a
    rejection or the bonus target distribution and bonus
    token when every draft token is accepted, and the
    emitted tokens. Acceptance is recomputed as the uniform
    draw below min(1, p over q); the residual is recomputed
    as norm(max(0, p minus q)); emitted tokens must be the
    accepted prefix plus exactly one replacement or bonus
    token, with positions consecutive across rounds. Bad
    arguments (a non-positive gamma, a bad eos token, a
    negative tolerance) raise ValueError instead of stating
    nothing."""
    verdict, violations, missing, stats = _spec_verdict(
        record, draft_model_revision,
        target_model_revision, tokenizer_revision, gamma,
        eos_token, tolerance)
    return {"verdict": verdict,
            "violations": violations,
            "missing_evidence": missing,
            "stats": stats}


def speculative_decoding_ok(
        record, draft_model_revision,
        target_model_revision, tokenizer_revision, gamma,
        eos_token=None, tolerance=1e-6):
    """Predicate form: (True, None) only when the trace
    passes with full evidence. A fail returns (False,
    counterexample) carrying every violation; an unknown on
    thin evidence also returns False, with the missing
    evidence named, because a contract that passes on no
    evidence proves nothing. Use
    ``verify_speculative_decoding`` when pass, fail, and
    unknown must stay distinct."""
    verdict, violations, missing, stats = _spec_verdict(
        record, draft_model_revision,
        target_model_revision, tokenizer_revision, gamma,
        eos_token, tolerance)
    if verdict == "pass":
        return True, None
    if verdict == "fail":
        first = violations[0]
        return False, {
            **first,
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    return False, {
        "reason": "speculative decoding: insufficient "
                  "evidence to settle the statement "
                  "(unknown, not a pass)",
        "kind": "insufficient_evidence",
        "missing_evidence": missing,
        "violations": [],
    }


def speculative_decoding_stats(
        record, draft_model_revision,
        target_model_revision, tokenizer_revision, gamma,
        eos_token=None, tolerance=1e-6):
    """Speculative decoding arithmetic over a trace, without
    a verdict: round and gamma counts, draft, examined,
    accepted, and emitted token counts, rejected rounds,
    bonus tokens, the acceptance rate over examined tokens,
    emitted tokens per round, and the violation and missing
    evidence counts. Raises ValueError for bad arguments;
    use ``verify_speculative_decoding`` for the named
    violations."""
    _, _, _, stats = _spec_verdict(
        record, draft_model_revision,
        target_model_revision, tokenizer_revision, gamma,
        eos_token, tolerance)
    return stats


def speculative_decoding_contract(
        draft_model_revision, target_model_revision,
        tokenizer_revision, gamma, eos_token=None,
        tolerance=1e-6, name="speculative_decoding"):
    """Contract for fn(spec, ...) -> trace record, where the
    output record must pass the speculative decoding
    statement with full evidence; an unknown on thin
    evidence fails the contract, since check() passing on
    no evidence would prove nothing. The statement is
    snapshotted when the contract is built, so later
    mutation cannot rewrite it, and a self-contradicting
    statement raises ValueError there instead of failing
    every check later. The input must be a dict stating a
    non-empty rounds list; that precondition is what lets
    check() shrink a counterexample without shrinking it
    into a malformed input that fails for the wrong
    reason."""
    _validate_spec_args(draft_model_revision,
                        target_model_revision,
                        tokenizer_revision, gamma,
                        eos_token, tolerance)
    snapshot = copy.deepcopy(
        (draft_model_revision, target_model_revision,
         tokenizer_revision, gamma, eos_token, tolerance))

    def requires(spec, *rest):
        return isinstance(spec, dict) \
            and isinstance(spec.get("rounds"), list) \
            and bool(spec["rounds"])

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, dict):
            return False
        ok, _ = speculative_decoding_ok(result, *snapshot)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_speculative_decoding(
        record, draft_model_revision,
        target_model_revision, tokenizer_revision, gamma,
        eos_token=None, tolerance=1e-6) -> Report:
    """Exact speculative decoding check over a trace you
    already have. Verdict TESTED is a pass with full
    evidence over these rounds, FAILED names every
    violation in the counterexample, and UNKNOWN means the
    record states too little to settle the statement (no
    revision, mode, gamma, or rounds, a round without its
    start position, draft tokens, steps, or emitted
    tokens, a step without its distributions, uniform
    draw, or accepted flag, a rejection without its
    residual or resampled token, or an all accepted round
    without its bonus distribution or bonus token), with
    the missing evidence named instead of a pass dressed
    as proof."""
    verdict, violations, missing, stats = _spec_verdict(
        record, draft_model_revision,
        target_model_revision, tokenizer_revision, gamma,
        eos_token, tolerance)
    report = Report(
        function="check_speculative_decoding",
        verdict={"pass": Verdict.TESTED,
                 "fail": Verdict.FAILED,
                 "unknown": Verdict.UNKNOWN}[verdict],
        cases_run=stats["rounds"])
    if verdict == "fail":
        report.counterexample = {
            **violations[0],
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    elif verdict == "unknown":
        report.counterexample = {
            "reason": "speculative decoding: insufficient "
                      "evidence to settle the statement "
                      "(unknown, not a pass)",
            "kind": "insufficient_evidence",
            "missing_evidence": missing,
        }
    report.notes.append(
        "exact over the trace given; whether the stated "
        "distributions are the ones the models actually "
        "produced, whether the uniform draws were drawn "
        "fairly rather than chosen after the fact, and "
        "whether the resampled and bonus tokens were "
        "drawn from their distributions rather than "
        "picked from inside their support are outside "
        "what these numbers can settle, and future "
        "rounds are not covered")
    report.notes.append(
        f"speculative decoding: rounds={stats['rounds']} "
        f"gamma={stats['gamma']} "
        f"accepted={stats['accepted_tokens']} "
        f"examined={stats['examined_tokens']} "
        f"acceptance_rate={stats['acceptance_rate']} "
        f"emitted={stats['emitted_tokens']} "
        f"tokens_per_round={stats['tokens_per_round']} "
        f"violations={stats['violations']}")
    return report


# Prefix (KV) cache contracts.
#
# A paged prefix cache stores the key and value tensors for a
# prompt prefix in fixed size blocks, keyed by a hash chain: each
# block hash covers its parent hash and its own tokens, so two
# prompts that share a prefix share the physical blocks, counted
# once and held by a reference count, and a later prompt that
# repeats the prefix skips recomputing those tokens. That is the
# whole saving, and every part of it can break quietly. Reusing a
# block whose tokens are not the request tokens at that position
# serves attention over a different prompt. Storing the same
# prefix in two physical blocks wastes the memory the cache was
# meant to save and splits the reference count, so one copy can
# be evicted while the other still looks live. A reference count
# that disagrees with the live requests either leaks blocks that
# can never be evicted or frees blocks still being read. Evicting
# a block a request still references corrupts that request.
# Claiming cached tokens past the first miss, or in the middle of
# a block, overstates the hit and skips tokens nobody computed.
# Sharing a partial block is unsafe in the paged model stated
# here, because a partial block can still grow: only full blocks
# are cacheable and shareable, and a partial block belongs to
# exactly one live request. A shared block left writable lets one
# request append into another request's prefix.
#
# The record is a snapshot stating the model and tokenizer
# revisions, the block size, and the capacity in blocks, the
# physical blocks (id, token ids, reference count, prefix hash,
# parent hash, and whether the block is writable), the live
# requests (id, token ids, the blocks in position order with a
# cache hit flag per block, and the cached and computed token
# counts), and the evictions since the last snapshot (block id
# and its reference count at eviction). The hash algorithm itself
# is not imposed: the audit checks that the stated hashes are
# consistent, meaning the same parent and tokens always carry
# the same hash, different parents or tokens never share one,
# each block parent hash is the previous block hash in every
# request that uses it, and the first block parent is None.
# Hash identity is judged over full blocks only: a partial
# block hash is provisional, since the block can still grow
# and its hash with it, and no lookup may return it. A
# reference count must equal the number of live request
# references in the snapshot, so the snapshot has to state every
# live request for the count to mean anything.
#
# Verdicts name the evidence honestly. A record that breaks a
# stated rule is a violation, and every violation found is named,
# not just the first. Missing evidence (no revision, block size,
# capacity, blocks, requests, or evictions field, a block without
# its id, tokens, reference count, or hashes, a request without
# its id, tokens, blocks, or cached and computed counts, a block
# entry without its hit flag, an eviction without its reference
# count) is unknown, not a pass. Malformed records (a bool where
# a token belongs, a negative token id, a block longer than the
# block size, a duplicated block or request id, a reference to a
# block the snapshot does not hold) fail, because a record that
# cannot be read is not thin evidence, it is wrong. Whether the
# tensors inside a block are the ones the model actually computed
# for those tokens, whether a block flagged as a hit was really
# resident before the request arrived rather than computed and
# relabelled, and whether the stated hashes came from the hash
# function the engine claims are outside what these numbers can
# settle; the report note says so.


def _prefix_id_ok(value):
    return (isinstance(value, int)
            and not isinstance(value, bool) and value >= 0) \
        or (isinstance(value, str) and bool(value))


def _prefix_hash_ok(value):
    return (isinstance(value, int)
            and not isinstance(value, bool)) \
        or (isinstance(value, str) and bool(value))


def _prefix_tokens_ok(value):
    return isinstance(value, (list, tuple)) and bool(value) \
        and all(isinstance(token, int)
                and not isinstance(token, bool)
                and token >= 0 for token in value)


def _validate_prefix_args(model_revision, tokenizer_revision,
                          block_size, capacity_blocks):
    for label, value in (
            ("model_revision", model_revision),
            ("tokenizer_revision", tokenizer_revision)):
        if not _is_token(value):
            raise ValueError(
                f"{label} must be a non-empty string or "
                f"an int, got {value!r}; the snapshot is "
                "pinned to it, so it has to name a "
                "revision")
    for label, value in (("block_size", block_size),
                         ("capacity_blocks",
                          capacity_blocks)):
        if isinstance(value, bool) \
                or not isinstance(value, int) or value <= 0:
            raise ValueError(
                f"{label} must be a positive int, "
                f"got {value!r}")


def _prefix_scan(record, model_revision, tokenizer_revision,
                 block_size, capacity_blocks):
    violations = []
    missing = []

    def violate(kind, reason, **fields):
        violations.append(
            {"kind": kind,
             "reason": "prefix cache: " + reason,
             **fields})

    def miss(what, **fields):
        entry = what
        if fields:
            entry = what + " (" + ", ".join(
                f"{key}={value!r}"
                for key, value in fields.items()) + ")"
        if entry not in missing:
            missing.append(entry)

    stats = {
        "blocks": 0,
        "capacity_blocks": capacity_blocks,
        "block_size": block_size,
        "requests": 0,
        "request_tokens": 0,
        "cached_tokens": 0,
        "computed_tokens": 0,
        "cache_hit_rate": None,
        "block_references": 0,
        "shared_blocks": 0,
        "idle_blocks": 0,
        "evictions": 0,
        "utilization": None,
    }
    if not isinstance(record, dict):
        violate("malformed_record",
                "record is not a dict stating the snapshot",
                record_type=type(record).__name__)
        return violations, missing, stats

    pinned = (
        ("model_revision", model_revision,
         "model_revision_mismatch",
         "blocks were computed by a different model "
         "revision than the one stated, so reusing them "
         "serves another model's tensors"),
        ("tokenizer_revision", tokenizer_revision,
         "tokenizer_revision_mismatch",
         "snapshot was recorded under a different "
         "tokenizer revision than the one stated, so "
         "its token ids do not name the same text"),
    )
    for field, stated, kind, reason in pinned:
        if field not in record:
            miss(f"no {field}, so the snapshot cannot be "
                 "pinned to the stated value")
        elif record[field] != stated:
            violate(kind, reason,
                    **{field: repr(record[field]),
                       "stated_" + field: repr(stated)})
    for field, stated, kind in (
            ("block_size", block_size,
             "block_size_mismatch"),
            ("capacity_blocks", capacity_blocks,
             "capacity_mismatch")):
        if field not in record:
            miss(f"no {field}, so the stated value "
                 "cannot be checked")
        elif record[field] != stated \
                or isinstance(record[field], bool):
            violate(kind,
                    f"record states a different {field} "
                    "than the one stated",
                    **{field: repr(record[field]),
                       "stated_" + field: stated})

    blocks = record.get("blocks")
    if "blocks" not in record or blocks == []:
        miss("no blocks, so no physical block can be "
             "audited")
        blocks = []
    elif not isinstance(blocks, (list, tuple)):
        violate("malformed_record",
                "blocks is not a list of block entries",
                blocks_type=type(blocks).__name__)
        blocks = []
    requests = record.get("requests")
    if "requests" not in record or requests == []:
        miss("no requests, so no reference count or "
             "cache hit can be recomputed")
        requests = []
    elif not isinstance(requests, (list, tuple)):
        violate("malformed_record",
                "requests is not a list of request entries",
                requests_type=type(requests).__name__)
        requests = []
    evictions = record.get("evictions")
    if "evictions" not in record:
        miss("no evictions field, so whether anything "
             "was evicted while still referenced is "
             "unstated; state an empty list when nothing "
             "was evicted")
        evictions = []
    elif not isinstance(evictions, (list, tuple)):
        violate("malformed_record",
                "evictions is not a list of eviction "
                "entries",
                evictions_type=type(evictions).__name__)
        evictions = []
    stats["blocks"] = len(blocks)
    stats["requests"] = len(requests)
    stats["evictions"] = len(evictions)
    stats["utilization"] = len(blocks) / capacity_blocks
    if len(blocks) > capacity_blocks:
        violate("capacity_exceeded",
                "snapshot holds more physical blocks than "
                "the stated capacity, so the cache is "
                "overcommitted",
                blocks=len(blocks),
                capacity_blocks=capacity_blocks)

    # Physical blocks, keyed by repr so 1 and "1" stay distinct.
    by_id = {}
    for b_index, entry in enumerate(blocks):
        if not isinstance(entry, dict):
            violate("malformed_block",
                    "block entry is not a dict stating "
                    "the block",
                    block_index=b_index)
            continue
        block_id = entry.get("block_id")
        if "block_id" not in entry:
            miss("block has no block_id, so requests "
                 "cannot name it",
                 block_index=b_index)
            continue
        if not _prefix_id_ok(block_id):
            violate("malformed_block",
                    "block_id is not a non-negative int "
                    "or a non-empty string",
                    block_index=b_index,
                    block_id=repr(block_id))
            continue
        if repr(block_id) in by_id:
            violate("duplicate_block_id",
                    "two physical blocks state the same "
                    "block_id, so a reference to it names "
                    "neither one",
                    block_id=repr(block_id),
                    block_index=b_index)
            continue
        parsed = {"block_id": block_id, "tokens": None,
                  "ref_count": None, "prefix_hash": None,
                  "parent_hash": None, "has_parent": False,
                  "writable": None, "references": 0}
        by_id[repr(block_id)] = parsed
        if "token_ids" not in entry:
            miss("block has no token_ids, so what it "
                 "holds is unstated",
                 block_id=repr(block_id))
        elif not _prefix_tokens_ok(entry["token_ids"]):
            violate("malformed_block",
                    "token_ids is not a non-empty list "
                    "of non-negative int token ids",
                    block_id=repr(block_id))
        elif len(entry["token_ids"]) > block_size:
            violate("block_too_long",
                    "block holds more tokens than the "
                    "stated block size",
                    block_id=repr(block_id),
                    tokens=len(entry["token_ids"]),
                    block_size=block_size)
            parsed["tokens"] = list(entry["token_ids"])
        else:
            parsed["tokens"] = list(entry["token_ids"])
        if "ref_count" not in entry:
            miss("block has no ref_count, so whether it "
                 "may be evicted is unstated",
                 block_id=repr(block_id))
        elif isinstance(entry["ref_count"], bool) \
                or not isinstance(entry["ref_count"], int) \
                or entry["ref_count"] < 0:
            violate("malformed_block",
                    "ref_count is not a non-negative int",
                    block_id=repr(block_id),
                    ref_count=repr(entry["ref_count"]))
        else:
            parsed["ref_count"] = entry["ref_count"]
        if "prefix_hash" not in entry:
            miss("block has no prefix_hash, so its place "
                 "in the hash chain is unstated",
                 block_id=repr(block_id))
        elif not _prefix_hash_ok(entry["prefix_hash"]):
            violate("malformed_block",
                    "prefix_hash is not an int or a "
                    "non-empty string",
                    block_id=repr(block_id),
                    prefix_hash=repr(entry["prefix_hash"]))
        else:
            parsed["prefix_hash"] = entry["prefix_hash"]
        if "parent_hash" not in entry:
            miss("block has no parent_hash, so the "
                 "prefix it extends is unstated; state "
                 "None for a first block",
                 block_id=repr(block_id))
        elif entry["parent_hash"] is not None \
                and not _prefix_hash_ok(
                    entry["parent_hash"]):
            violate("malformed_block",
                    "parent_hash is not None, an int, or "
                    "a non-empty string",
                    block_id=repr(block_id),
                    parent_hash=repr(entry["parent_hash"]))
        else:
            parsed["parent_hash"] = entry["parent_hash"]
            parsed["has_parent"] = True
        if "writable" in entry:
            if not isinstance(entry["writable"], bool):
                violate("malformed_block",
                        "writable is not a bool",
                        block_id=repr(block_id),
                        writable=repr(entry["writable"]))
            else:
                parsed["writable"] = entry["writable"]

    # Hash chain consistency and one physical block per prefix.
    by_hash = {}
    by_prefix = {}
    for parsed in by_id.values():
        if parsed["prefix_hash"] is None:
            continue
        if parsed["tokens"] is not None \
                and len(parsed["tokens"]) < block_size:
            # Provisional hash on a block that can still
            # grow; it is not a cache key yet.
            continue
        by_hash.setdefault(
            repr(parsed["prefix_hash"]), []).append(parsed)
        if parsed["has_parent"] \
                and parsed["tokens"] is not None:
            key = (repr(parsed["parent_hash"]),
                   tuple(parsed["tokens"]))
            by_prefix.setdefault(key, []).append(parsed)
    for group in by_hash.values():
        if len(group) < 2:
            continue
        ids = [repr(p["block_id"]) for p in group]
        violate("duplicate_prefix_block",
                "the same prefix is stored in more than "
                "one physical block, so the sharing the "
                "cache exists for did not happen and the "
                "reference count is split across copies",
                block_ids=ids,
                prefix_hash=repr(group[0]["prefix_hash"]))
        shapes = {(repr(p["parent_hash"]),
                   tuple(p["tokens"]))
                  for p in group
                  if p["has_parent"]
                  and p["tokens"] is not None}
        if len(shapes) > 1:
            violate("prefix_hash_collision",
                    "blocks with different parents or "
                    "tokens state the same prefix_hash, "
                    "so a lookup by hash can return a "
                    "block for a different prompt",
                    block_ids=ids,
                    prefix_hash=repr(
                        group[0]["prefix_hash"]))
    for group in by_prefix.values():
        hashes = {repr(p["prefix_hash"]) for p in group}
        if len(group) > 1 and len(hashes) > 1:
            violate("prefix_hash_inconsistent",
                    "blocks with the same parent and "
                    "tokens state different prefix "
                    "hashes, so a later lookup for this "
                    "prefix will miss a block that is "
                    "already resident",
                    block_ids=[repr(p["block_id"])
                               for p in group],
                    prefix_hashes=sorted(hashes))

    # Live requests: token conservation per position, the hash
    # chain along the request, hits as a leading prefix only,
    # and cached and computed counts that recompute.
    seen_requests = set()
    for r_index, entry in enumerate(requests):
        if not isinstance(entry, dict):
            violate("malformed_request",
                    "request entry is not a dict stating "
                    "the request",
                    request_index=r_index)
            continue
        request_id = entry.get("request_id")
        if "request_id" not in entry:
            miss("request has no request_id, so its "
                 "blocks cannot be attributed",
                 request_index=r_index)
            request_id = r_index
        elif not _prefix_id_ok(request_id):
            violate("malformed_request",
                    "request_id is not a non-negative int "
                    "or a non-empty string",
                    request_index=r_index,
                    request_id=repr(request_id))
        elif repr(request_id) in seen_requests:
            violate("duplicate_request_id",
                    "two live requests state the same "
                    "request_id",
                    request_id=repr(request_id),
                    request_index=r_index)
        seen_requests.add(repr(request_id))

        tokens = entry.get("token_ids")
        tokens_ok = _prefix_tokens_ok(tokens)
        if "token_ids" not in entry:
            miss("request has no token_ids, so what its "
                 "blocks must hold is unstated",
                 request_id=repr(request_id))
            tokens = []
        elif not tokens_ok:
            violate("malformed_request",
                    "token_ids is not a non-empty list "
                    "of non-negative int token ids",
                    request_id=repr(request_id))
            tokens = []
        else:
            tokens = list(tokens)
            stats["request_tokens"] += len(tokens)

        entries = entry.get("blocks")
        if "blocks" not in entry:
            miss("request has no blocks, so which "
                 "physical blocks it reads is unstated",
                 request_id=repr(request_id))
            entries = []
        elif not isinstance(entries, (list, tuple)):
            violate("malformed_request",
                    "blocks is not a list of block "
                    "entries in position order",
                    request_id=repr(request_id))
            entries = []
        if tokens and entries:
            expected_blocks = -(-len(tokens) // block_size)
            if len(entries) != expected_blocks:
                violate("block_count_mismatch",
                        "request holds a number of blocks "
                        "other than its token count "
                        "divided by the block size, "
                        "rounded up",
                        request_id=repr(request_id),
                        blocks=len(entries),
                        expected_blocks=expected_blocks,
                        tokens=len(tokens),
                        block_size=block_size)

        leading_hits = 0
        hits_known = bool(entries)
        seen_miss = False
        seen_blocks = set()
        previous = None
        for position, item in enumerate(entries):
            if isinstance(item, dict):
                if "block_id" not in item:
                    miss("request block entry has no "
                         "block_id",
                         request_id=repr(request_id),
                         position=position)
                    previous = None
                    continue
                block_id = item["block_id"]
                if "cache_hit" not in item:
                    miss("request block entry has no "
                         "cache_hit flag, so whether its "
                         "tokens were computed or reused "
                         "is unstated",
                         request_id=repr(request_id),
                         position=position)
                    hit = None
                elif not isinstance(item["cache_hit"],
                                    bool):
                    violate("malformed_request",
                            "cache_hit is not a bool",
                            request_id=repr(request_id),
                            position=position,
                            cache_hit=repr(
                                item["cache_hit"]))
                    hit = None
                else:
                    hit = item["cache_hit"]
            else:
                block_id = item
                miss("request block entry has no "
                     "cache_hit flag, so whether its "
                     "tokens were computed or reused is "
                     "unstated",
                     request_id=repr(request_id),
                     position=position)
                hit = None
            if hit is None:
                hits_known = False
            if hit is True:
                if seen_miss:
                    violate("hit_after_miss",
                            "a cache hit follows a miss in "
                            "the same request, but a hit "
                            "is a prefix: once a block is "
                            "computed, every later block "
                            "extends a prefix that was not "
                            "resident as stated",
                            request_id=repr(request_id),
                            position=position,
                            block_id=repr(block_id))
                elif position == leading_hits:
                    leading_hits += 1
            elif hit is False:
                seen_miss = True
            if not _prefix_id_ok(block_id) \
                    or repr(block_id) not in by_id:
                violate("unknown_block",
                        "request references a block the "
                        "snapshot does not hold",
                        request_id=repr(request_id),
                        position=position,
                        block_id=repr(block_id))
                previous = None
                continue
            if repr(block_id) in seen_blocks:
                violate("block_reused_in_request",
                        "the same physical block appears "
                        "twice in one request, so it "
                        "would have to hold two different "
                        "positions at once",
                        request_id=repr(request_id),
                        position=position,
                        block_id=repr(block_id))
            seen_blocks.add(repr(block_id))
            parsed = by_id[repr(block_id)]
            parsed["references"] += 1
            stats["block_references"] += 1
            if tokens and parsed["tokens"] is not None:
                start = position * block_size
                expected = tokens[start:start + block_size]
                if parsed["tokens"] != expected:
                    violate("block_token_mismatch",
                            "block tokens are not the "
                            "request tokens at this "
                            "position, so reusing it "
                            "serves attention over a "
                            "different prompt",
                            request_id=repr(request_id),
                            position=position,
                            block_id=repr(block_id),
                            expected_tokens=expected,
                            actual_tokens=parsed["tokens"])
            if hit is True and parsed["tokens"] is not None \
                    and len(parsed["tokens"]) < block_size:
                violate("partial_cache_hit",
                        "a partial block is claimed as a "
                        "cache hit, but only full blocks "
                        "are cacheable in the stated "
                        "paged model",
                        request_id=repr(request_id),
                        position=position,
                        block_id=repr(block_id),
                        tokens=len(parsed["tokens"]),
                        block_size=block_size)
            if parsed["has_parent"]:
                if position == 0:
                    if parsed["parent_hash"] is not None:
                        violate("parent_hash_mismatch",
                                "first block of a request "
                                "states a parent hash, but "
                                "a first block extends no "
                                "prefix and its parent is "
                                "None",
                                request_id=repr(request_id),
                                position=position,
                                block_id=repr(block_id),
                                parent_hash=repr(
                                    parsed["parent_hash"]))
                elif previous is not None \
                        and previous["prefix_hash"] \
                        is not None \
                        and parsed["parent_hash"] \
                        != previous["prefix_hash"]:
                    violate("parent_hash_mismatch",
                            "block parent hash is not the "
                            "previous block prefix hash in "
                            "this request, so the block "
                            "extends a different prefix "
                            "than the one before it",
                            request_id=repr(request_id),
                            position=position,
                            block_id=repr(block_id),
                            parent_hash=repr(
                                parsed["parent_hash"]),
                            expected_parent_hash=repr(
                                previous["prefix_hash"]))
            previous = parsed

        cached = entry.get("cached_tokens")
        computed = entry.get("computed_tokens")
        for field, value in (("cached_tokens", cached),
                             ("computed_tokens", computed)):
            if field not in entry:
                miss(f"request has no {field}, so the "
                     "hit it claims cannot be recomputed",
                     request_id=repr(request_id))
            elif isinstance(value, bool) \
                    or not isinstance(value, int) \
                    or value < 0:
                violate("malformed_request",
                        f"{field} is not a non-negative "
                        "int",
                        request_id=repr(request_id),
                        **{field: repr(value)})
        if isinstance(cached, int) \
                and not isinstance(cached, bool) \
                and cached >= 0:
            stats["cached_tokens"] += cached
            if tokens and cached > len(tokens):
                violate("cached_exceeds_request",
                        "cached_tokens is larger than the "
                        "request itself",
                        request_id=repr(request_id),
                        cached_tokens=cached,
                        tokens=len(tokens))
            if entries and hits_known and cached \
                    != leading_hits * block_size:
                violate("cached_tokens_mismatch",
                        "cached_tokens does not recompute "
                        "as the leading cache hit blocks "
                        "times the block size, so the "
                        "claimed hit is not the hit the "
                        "blocks state",
                        request_id=repr(request_id),
                        cached_tokens=cached,
                        leading_hit_blocks=leading_hits,
                        block_size=block_size,
                        expected_cached_tokens=(
                            leading_hits * block_size))
        if isinstance(computed, int) \
                and not isinstance(computed, bool) \
                and computed >= 0:
            stats["computed_tokens"] += computed
            if tokens and isinstance(cached, int) \
                    and not isinstance(cached, bool) \
                    and computed != len(tokens) - cached:
                violate("computed_tokens_mismatch",
                        "computed_tokens does not "
                        "recompute as request tokens "
                        "minus cached tokens",
                        request_id=repr(request_id),
                        computed_tokens=computed,
                        tokens=len(tokens),
                        cached_tokens=cached,
                        expected_computed_tokens=(
                            len(tokens) - cached))

    # Reference counts against the live references, sharing
    # rules for partial and writable blocks.
    for parsed in by_id.values():
        references = parsed["references"]
        ref_count = parsed["ref_count"]
        if references > 1:
            stats["shared_blocks"] += 1
        if references == 0:
            stats["idle_blocks"] += 1
        if ref_count is not None and requests \
                and ref_count != references:
            violate("ref_count_mismatch",
                    "stated ref_count does not equal the "
                    "number of live request references in "
                    "the snapshot, so the block either "
                    "leaks or can be freed while read",
                    block_id=repr(parsed["block_id"]),
                    ref_count=ref_count,
                    references=references)
        holders = max(references, ref_count or 0)
        if parsed["tokens"] is not None \
                and len(parsed["tokens"]) < block_size:
            if holders > 1:
                violate("shared_partial_block",
                        "a partial block is held by more "
                        "than one request, but a partial "
                        "block can still grow and only "
                        "full blocks are shareable in the "
                        "stated paged model",
                        block_id=repr(parsed["block_id"]),
                        tokens=len(parsed["tokens"]),
                        block_size=block_size,
                        holders=holders)
            elif holders == 0:
                violate("partial_cached_block",
                        "a partial block sits in the "
                        "cache with no live request, but "
                        "only full blocks are cacheable "
                        "in the stated paged model",
                        block_id=repr(parsed["block_id"]),
                        tokens=len(parsed["tokens"]),
                        block_size=block_size)
        if holders > 1 and parsed["writable"] is True:
            violate("shared_block_writable",
                    "a block shared by more than one "
                    "request is stated writable, so one "
                    "request can append into another "
                    "request's prefix instead of copying "
                    "on write",
                    block_id=repr(parsed["block_id"]),
                    holders=holders)

    # Evictions: only an unreferenced block may leave, and an
    # evicted block is gone from the snapshot.
    seen_evictions = set()
    for e_index, entry in enumerate(evictions):
        if isinstance(entry, dict):
            if "block_id" not in entry:
                miss("eviction has no block_id",
                     eviction_index=e_index)
                continue
            block_id = entry["block_id"]
            if "ref_count" not in entry:
                miss("eviction has no ref_count, so "
                     "whether the block was still "
                     "referenced when evicted is unstated",
                     block_id=repr(block_id))
                evicted_ref = None
            elif isinstance(entry["ref_count"], bool) \
                    or not isinstance(entry["ref_count"],
                                      int) \
                    or entry["ref_count"] < 0:
                violate("malformed_eviction",
                        "eviction ref_count is not a "
                        "non-negative int",
                        block_id=repr(block_id),
                        ref_count=repr(entry["ref_count"]))
                evicted_ref = None
            else:
                evicted_ref = entry["ref_count"]
        else:
            block_id = entry
            miss("eviction has no ref_count, so whether "
                 "the block was still referenced when "
                 "evicted is unstated",
                 block_id=repr(block_id))
            evicted_ref = None
        if not _prefix_id_ok(block_id):
            violate("malformed_eviction",
                    "evicted block_id is not a "
                    "non-negative int or a non-empty "
                    "string",
                    eviction_index=e_index,
                    block_id=repr(block_id))
            continue
        if repr(block_id) in seen_evictions:
            violate("duplicate_eviction",
                    "the same block is evicted twice",
                    block_id=repr(block_id))
        seen_evictions.add(repr(block_id))
        if evicted_ref is not None and evicted_ref != 0:
            violate("evicting_referenced_block",
                    "a block was evicted while its "
                    "reference count was above zero",
                    block_id=repr(block_id),
                    ref_count=evicted_ref)
        if repr(block_id) in by_id:
            parsed = by_id[repr(block_id)]
            if parsed["references"] > 0:
                violate("evicting_in_use_block",
                        "an evicted block is still "
                        "referenced by a live request in "
                        "the snapshot",
                        block_id=repr(block_id),
                        references=parsed["references"])
            else:
                violate("evicted_block_present",
                        "an evicted block is still "
                        "present in the snapshot, so the "
                        "eviction did not free it",
                        block_id=repr(block_id))

    if stats["request_tokens"]:
        stats["cache_hit_rate"] = (
            stats["cached_tokens"]
            / stats["request_tokens"])
    return violations, missing, stats


def _prefix_verdict(record, model_revision,
                    tokenizer_revision, block_size,
                    capacity_blocks):
    _validate_prefix_args(model_revision, tokenizer_revision,
                          block_size, capacity_blocks)
    violations, missing, stats = _prefix_scan(
        record, model_revision, tokenizer_revision,
        block_size, capacity_blocks)
    if violations:
        verdict = "fail"
    elif missing:
        verdict = "unknown"
    else:
        verdict = "pass"
    stats = {**stats,
             "violations": len(violations),
             "missing_evidence": list(missing)}
    return verdict, violations, missing, stats


def verify_prefix_cache(record, model_revision,
                        tokenizer_revision, block_size,
                        capacity_blocks):
    """Verify a prefix (KV) cache snapshot, naming every
    violation found.

    Returns a dict with ``verdict`` (``"pass"``, ``"fail"``, or
    ``"unknown"`` on thin evidence), ``violations`` (one entry
    per broken rule, with the block and request named),
    ``missing_evidence`` (what the record does not state, which
    is why an unknown is not a pass), and ``stats``. The record
    states the model and tokenizer revisions, block size, and
    capacity in blocks, the physical blocks (id, token ids,
    reference count, prefix hash, parent hash, writable flag),
    the live requests (id, token ids, blocks in position order
    with a cache hit flag each, cached and computed token
    counts), and the evictions (block id and reference count at
    eviction, an empty list when nothing was evicted). Block
    tokens must equal the request tokens at that position, the
    same prefix must live in one physical block with a
    consistent hash chain, reference counts must recompute from
    the live requests, hits must form a leading prefix of full
    blocks with cached tokens recomputing from them, and only
    unreferenced blocks may be evicted. Bad arguments (a
    non-positive block size or capacity) raise ValueError
    instead of stating nothing."""
    verdict, violations, missing, stats = _prefix_verdict(
        record, model_revision, tokenizer_revision,
        block_size, capacity_blocks)
    return {"verdict": verdict,
            "violations": violations,
            "missing_evidence": missing,
            "stats": stats}


def prefix_cache_ok(record, model_revision,
                    tokenizer_revision, block_size,
                    capacity_blocks):
    """Predicate form: (True, None) only when the snapshot
    passes with full evidence. A fail returns (False,
    counterexample) carrying every violation; an unknown on
    thin evidence also returns False, with the missing
    evidence named, because a contract that passes on no
    evidence proves nothing. Use ``verify_prefix_cache`` when
    pass, fail, and unknown must stay distinct."""
    verdict, violations, missing, stats = _prefix_verdict(
        record, model_revision, tokenizer_revision,
        block_size, capacity_blocks)
    if verdict == "pass":
        return True, None
    if verdict == "fail":
        first = violations[0]
        return False, {
            **first,
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    return False, {
        "reason": "prefix cache: insufficient evidence "
                  "to settle the statement (unknown, "
                  "not a pass)",
        "kind": "insufficient_evidence",
        "missing_evidence": missing,
        "violations": [],
    }


def prefix_cache_stats(record, model_revision,
                       tokenizer_revision, block_size,
                       capacity_blocks):
    """Prefix cache arithmetic over a snapshot, without a
    verdict: block, capacity, and request counts, request,
    cached, and computed token counts, the cache hit rate over
    request tokens, block references, shared and idle block
    counts, evictions, capacity utilization, and the violation
    and missing evidence counts. Raises ValueError for bad
    arguments; use ``verify_prefix_cache`` for the named
    violations."""
    _, _, _, stats = _prefix_verdict(
        record, model_revision, tokenizer_revision,
        block_size, capacity_blocks)
    return stats


def prefix_cache_contract(model_revision, tokenizer_revision,
                          block_size, capacity_blocks,
                          name="prefix_cache"):
    """Contract for fn(spec, ...) -> snapshot record, where
    the output record must pass the prefix cache statement
    with full evidence; an unknown on thin evidence fails the
    contract, since check() passing on no evidence would prove
    nothing. The statement is snapshotted when the contract is
    built, so later mutation cannot rewrite it, and a
    self-contradicting statement raises ValueError there
    instead of failing every check later. The input must be a
    dict stating a non-empty requests list; that precondition
    is what lets check() shrink a counterexample without
    shrinking it into a malformed input that fails for the
    wrong reason."""
    _validate_prefix_args(model_revision, tokenizer_revision,
                          block_size, capacity_blocks)
    snapshot = copy.deepcopy(
        (model_revision, tokenizer_revision, block_size,
         capacity_blocks))

    def requires(spec, *rest):
        return isinstance(spec, dict) \
            and isinstance(spec.get("requests"), list) \
            and bool(spec["requests"])

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, dict):
            return False
        ok, _ = prefix_cache_ok(result, *snapshot)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_prefix_cache(record, model_revision,
                       tokenizer_revision, block_size,
                       capacity_blocks):
    """Exact prefix cache check over a snapshot you already
    have. Verdict TESTED is a pass with full evidence over
    these requests, FAILED names every violation in the
    counterexample, and UNKNOWN means the record states too
    little to settle the statement (no revision, block size,
    capacity, blocks, requests, or evictions field, a block
    without its id, tokens, reference count, or hashes, a
    request without its id, tokens, blocks, or cached and
    computed counts, a block entry without its hit flag, or
    an eviction without its reference count), with the
    missing evidence named instead of a pass dressed as
    proof."""
    verdict, violations, missing, stats = _prefix_verdict(
        record, model_revision, tokenizer_revision,
        block_size, capacity_blocks)
    report = Report(
        function="check_prefix_cache",
        verdict={"pass": Verdict.TESTED,
                 "fail": Verdict.FAILED,
                 "unknown": Verdict.UNKNOWN}[verdict],
        cases_run=stats["requests"])
    if verdict == "fail":
        report.counterexample = {
            **violations[0],
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    elif verdict == "unknown":
        report.counterexample = {
            "reason": "prefix cache: insufficient "
                      "evidence to settle the statement "
                      "(unknown, not a pass)",
            "kind": "insufficient_evidence",
            "missing_evidence": missing,
        }
    report.notes.append(
        "exact over the snapshot given; whether the "
        "tensors inside a block are the ones the model "
        "actually computed for those tokens, whether a "
        "block flagged as a hit was really resident "
        "before the request arrived rather than computed "
        "and relabelled, and whether the stated hashes "
        "came from the hash function the engine claims "
        "are outside what these numbers can settle, and "
        "later snapshots are not covered")
    report.notes.append(
        f"prefix cache: requests={stats['requests']} "
        f"blocks={stats['blocks']} "
        f"capacity={stats['capacity_blocks']} "
        f"cached={stats['cached_tokens']} "
        f"request_tokens={stats['request_tokens']} "
        f"cache_hit_rate={stats['cache_hit_rate']} "
        f"shared_blocks={stats['shared_blocks']} "
        f"evictions={stats['evictions']} "
        f"violations={stats['violations']}")
    return report


# Mixture of experts (MoE) routing contracts.
#
# A sparse MoE layer sends each token to a small number of
# experts chosen by a router, instead of running every expert
# for every token. That saving is the point, and every part
# of it can break quietly. Routing a token to an expert
# outside its top k serves a different model than the router
# stated. Gate weights that are the raw router probabilities
# instead of the renormalized selected mass shrink the expert
# contribution by whatever mass the unselected experts held.
# An expert admitted past its capacity overruns the fixed
# size buffer the capacity exists to bound, and a token
# dropped while its expert still had room loses the expert
# contribution for no stated reason. Expert loads that do
# not recompute from the assignments hide both. An auxiliary
# load balancing loss that does not recompute from the
# routing fractions and mean router probabilities trains
# against a balance objective nobody stated.
#
# The record is one routed batch stating the model and
# tokenizer revisions, the number of experts, top k, the
# capacity factor, and the capacity per expert, the tokens
# in batch order (id, the full router probability vector
# over the experts, and one assignment per selected expert
# stating the expert, the gate weight, whether the
# assignment was admitted under capacity, and its slot in
# the expert buffer, None when dropped), the admitted load
# per expert, the admitted and dropped assignment counts,
# and the auxiliary load balancing loss. The stated routing
# policy is fixed so it can be recomputed: assignments are
# the top k experts by router probability, in descending
# probability order, with a tie at the boundary allowed
# either way; gate weights are the selected probabilities
# renormalized to sum to 1; capacity per expert is the
# capacity factor times the assignments per expert at
# perfect balance, rounded up and at least 1; assignments
# are admitted in token order, then assignment order, until
# an expert buffer fills, and the rest are dropped; the
# auxiliary loss is the number of experts times the sum
# over experts of the assigned fraction times the mean
# router probability. A dropless policy, expert choice
# routing, or unrenormalized gate weights are different
# policies and need a different contract; this one states
# the policy above and checks a batch against it.
#
# Verdicts name the evidence honestly. A record that breaks
# a stated rule is a violation, and every violation found
# is named, not just the first. Missing evidence (no
# revision, expert count, top k, capacity factor or
# capacity, tokens, expert loads, admitted or dropped
# counts, or auxiliary loss, a token without its id, router
# probabilities, or assignments, an assignment without its
# expert, weight, admitted flag, or slot) is unknown, not a
# pass. Malformed records (router probabilities of the
# wrong length, outside 0 to 1, or not summing to 1, a bool
# where a probability belongs, a duplicated token id, an
# expert outside the stated range, the same expert assigned
# twice to one token) fail, because a record that cannot be
# read is not thin evidence, it is wrong. Whether the
# stated router probabilities are the ones the model
# actually produced, whether the expert outputs were really
# combined with the stated weights, and whether a dropped
# token really bypassed its expert are outside what these
# numbers can settle; the report note says so.


def _moe_number_ok(value):
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool) \
        and math.isfinite(value)


def _validate_moe_args(model_revision, tokenizer_revision,
                       num_experts, top_k, capacity_factor,
                       tolerance):
    for label, value in (
            ("model_revision", model_revision),
            ("tokenizer_revision", tokenizer_revision)):
        if not _is_token(value):
            raise ValueError(
                f"{label} must be a non-empty string or "
                f"an int, got {value!r}; the batch is "
                "pinned to it, so it has to name a "
                "revision")
    if isinstance(num_experts, bool) \
            or not isinstance(num_experts, int) \
            or num_experts < 2:
        raise ValueError(
            f"num_experts must be an int of at least 2, "
            f"got {num_experts!r}")
    if isinstance(top_k, bool) \
            or not isinstance(top_k, int) \
            or not 1 <= top_k <= num_experts:
        raise ValueError(
            f"top_k must be an int between 1 and "
            f"num_experts, got {top_k!r}")
    if not _moe_number_ok(capacity_factor) \
            or capacity_factor <= 0:
        raise ValueError(
            f"capacity_factor must be a positive finite "
            f"number, got {capacity_factor!r}")
    if not _moe_number_ok(tolerance) or tolerance < 0:
        raise ValueError(
            f"tolerance must be a nonnegative finite "
            f"number, got {tolerance!r}")


def _moe_capacity(num_tokens, num_experts, top_k,
                  capacity_factor):
    exact = Fraction(str(capacity_factor)) \
        * num_tokens * top_k / num_experts
    return max(1, -(-exact.numerator // exact.denominator))


def _moe_scan(record, model_revision, tokenizer_revision,
              num_experts, top_k, capacity_factor,
              tolerance):
    violations = []
    missing = []
    stats = {
        "tokens": 0,
        "num_experts": num_experts,
        "top_k": top_k,
        "capacity_factor": capacity_factor,
        "capacity_per_expert": 0,
        "assignments": 0,
        "admitted_assignments": 0,
        "dropped_assignments": 0,
        "drop_rate": 0.0,
        "expert_loads": [0] * num_experts,
        "assigned_counts": [0] * num_experts,
        "max_load": 0,
        "mean_load": 0.0,
        "load_imbalance": 0.0,
        "utilization": 0.0,
        "aux_loss": 0.0,
    }

    def violate(kind, reason, **fields):
        violations.append({"kind": kind, "reason": reason,
                           **fields})

    def miss(text):
        if text not in missing:
            missing.append(text)

    if not isinstance(record, dict):
        violate("malformed_record",
                "MoE routing record is not a dict, so "
                "nothing in it can be recomputed",
                record_type=type(record).__name__)
        return violations, missing, stats

    for field, expected in (
            ("model_revision", model_revision),
            ("tokenizer_revision", tokenizer_revision),
            ("num_experts", num_experts),
            ("top_k", top_k)):
        if field not in record:
            miss(f"record does not state {field}")
        elif record[field] != expected \
                or isinstance(record[field], bool):
            violate(f"{field}_mismatch",
                    f"record states {field} "
                    f"{record[field]!r}, not the stated "
                    f"{expected!r}",
                    field=field,
                    expected=repr(expected),
                    actual=repr(record[field]))
    if "capacity_factor" not in record:
        miss("record does not state capacity_factor")
    elif not _moe_number_ok(record["capacity_factor"]) \
            or Fraction(str(record["capacity_factor"])) \
            != Fraction(str(capacity_factor)):
        violate("capacity_factor_mismatch",
                "record states capacity_factor "
                f"{record['capacity_factor']!r}, not the "
                f"stated {capacity_factor!r}",
                expected=repr(capacity_factor),
                actual=repr(record["capacity_factor"]))
    for field in ("capacity_per_expert", "tokens",
                  "expert_loads", "admitted_assignments",
                  "dropped_assignments", "aux_loss"):
        if field not in record:
            miss(f"record does not state {field}")

    tokens = record.get("tokens")
    if tokens is not None and not isinstance(tokens, list):
        violate("malformed_record",
                "tokens is not a list, so the batch "
                "order capacity admission runs in is "
                "not stated",
                tokens_type=type(tokens).__name__)
        tokens = None
    if isinstance(tokens, list) and not tokens:
        miss("record states no tokens, so there is no "
             "routing to check")
        tokens = None
    if tokens is None:
        return violations, missing, stats

    stats["tokens"] = len(tokens)
    capacity = _moe_capacity(len(tokens), num_experts,
                             top_k, capacity_factor)
    stats["capacity_per_expert"] = capacity
    stated_capacity = record.get("capacity_per_expert")
    if stated_capacity is not None:
        if isinstance(stated_capacity, bool) \
                or not isinstance(stated_capacity, int) \
                or stated_capacity < 0:
            violate("malformed_record",
                    "capacity_per_expert is not a "
                    "nonnegative int",
                    capacity_per_expert=repr(
                        stated_capacity))
        elif stated_capacity != capacity:
            violate("capacity_mismatch",
                    "stated capacity per expert does not "
                    "recompute as the capacity factor "
                    "times the assignments per expert at "
                    "perfect balance, rounded up",
                    capacity_per_expert=stated_capacity,
                    expected_capacity=capacity,
                    tokens=len(tokens))

    seen_token_ids = set()
    parsed = []
    all_probs_valid = True
    incomplete = False
    for index, token in enumerate(tokens):
        entry = {"token_id": None, "probs": None,
                 "assignments": []}
        parsed.append(entry)
        if not isinstance(token, dict):
            incomplete = True
            violate("malformed_token",
                    "a token is not a dict, so its "
                    "routing cannot be recomputed",
                    token_index=index)
            all_probs_valid = False
            continue
        for field in ("token_id", "router_probs",
                      "assignments"):
            if field not in token:
                incomplete = True
                miss(f"token {index} does not state "
                     f"{field}")
        token_id = token.get("token_id")
        if token_id is not None:
            if not ((isinstance(token_id, int)
                     and not isinstance(token_id, bool)
                     and token_id >= 0)
                    or (isinstance(token_id, str)
                        and bool(token_id))):
                violate("malformed_token",
                        "token_id is not a nonnegative "
                        "int or a non-empty string",
                        token_index=index,
                        token_id=repr(token_id))
            elif repr(token_id) in seen_token_ids:
                violate("duplicate_token_id",
                        "two tokens state the same "
                        "token_id, so an assignment "
                        "cannot be tied to one token",
                        token_id=repr(token_id))
            else:
                seen_token_ids.add(repr(token_id))
                entry["token_id"] = token_id
        probs = token.get("router_probs")
        if probs is not None:
            if not isinstance(probs, (list, tuple)) \
                    or len(probs) != num_experts \
                    or not all(_moe_number_ok(prob)
                               and 0 <= prob <= 1
                               for prob in probs):
                violate("malformed_router_probs",
                        "router_probs is not one "
                        "probability in 0 to 1 per "
                        "stated expert",
                        token_index=index,
                        token_id=repr(token_id))
                all_probs_valid = False
            else:
                entry["probs"] = [float(prob)
                                   for prob in probs]
                total = sum(entry["probs"])
                if abs(total - 1.0) > tolerance:
                    violate("router_probs_not_normalized",
                            "router probabilities do not "
                            "sum to 1, so top k and the "
                            "gate weights are computed "
                            "from a distribution that is "
                            "not one",
                            token_index=index,
                            token_id=repr(token_id),
                            prob_sum=total)
        else:
            all_probs_valid = False
        assignments = token.get("assignments")
        if assignments is None:
            continue
        if not isinstance(assignments, list):
            violate("malformed_assignments",
                    "assignments is not a list",
                    token_index=index,
                    token_id=repr(token_id))
            continue
        if len(assignments) != top_k:
            violate("assignment_count_mismatch",
                    "a token does not state exactly "
                    "top_k assignments",
                    token_index=index,
                    token_id=repr(token_id),
                    assignments=len(assignments),
                    top_k=top_k)
        seen_experts = set()
        for position, assignment in enumerate(assignments):
            parsed_assignment = {"expert": None,
                                 "weight": None,
                                 "admitted": None,
                                 "slot": None,
                                 "slot_stated": False}
            entry["assignments"].append(parsed_assignment)
            if not isinstance(assignment, dict):
                incomplete = True
                violate("malformed_assignment",
                        "an assignment is not a dict",
                        token_index=index,
                        token_id=repr(token_id),
                        position=position)
                continue
            for field in ("expert", "weight", "admitted",
                          "slot"):
                if field not in assignment:
                    incomplete = True
                    miss(f"token {index} assignment "
                         f"{position} does not state "
                         f"{field}")
            expert = assignment.get("expert")
            if expert is not None:
                if isinstance(expert, bool) \
                        or not isinstance(expert, int):
                    violate("malformed_assignment",
                            "expert is not an int",
                            token_index=index,
                            token_id=repr(token_id),
                            position=position,
                            expert=repr(expert))
                elif not 0 <= expert < num_experts:
                    violate("expert_out_of_range",
                            "an assignment names an "
                            "expert outside the stated "
                            "expert range",
                            token_index=index,
                            token_id=repr(token_id),
                            position=position,
                            expert=expert,
                            num_experts=num_experts)
                elif expert in seen_experts:
                    violate("duplicate_expert_assignment",
                            "a token is assigned to the "
                            "same expert twice, so one "
                            "expert contribution is "
                            "counted twice and another "
                            "selected expert never runs",
                            token_index=index,
                            token_id=repr(token_id),
                            expert=expert)
                else:
                    seen_experts.add(expert)
                    parsed_assignment["expert"] = expert
            weight = assignment.get("weight")
            if weight is not None:
                if not _moe_number_ok(weight) \
                        or not 0 <= weight <= 1:
                    violate("malformed_assignment",
                            "gate weight is not a number "
                            "in 0 to 1",
                            token_index=index,
                            token_id=repr(token_id),
                            position=position,
                            weight=repr(weight))
                else:
                    parsed_assignment["weight"] = float(
                        weight)
            admitted = assignment.get("admitted")
            if admitted is not None:
                if not isinstance(admitted, bool):
                    violate("malformed_assignment",
                            "admitted is not a bool, so "
                            "whether the assignment ran "
                            "under capacity is not "
                            "stated",
                            token_index=index,
                            token_id=repr(token_id),
                            position=position,
                            admitted=repr(admitted))
                else:
                    parsed_assignment["admitted"] = admitted
            if "slot" in assignment:
                parsed_assignment["slot_stated"] = True
                slot = assignment["slot"]
                if admitted is True:
                    if isinstance(slot, bool) \
                            or not isinstance(slot, int) \
                            or slot < 0:
                        violate("malformed_assignment",
                                "an admitted assignment "
                                "does not state a "
                                "nonnegative int slot in "
                                "its expert buffer",
                                token_index=index,
                                token_id=repr(token_id),
                                position=position,
                                slot=repr(slot))
                    else:
                        parsed_assignment["slot"] = slot
                elif admitted is False and slot is not None:
                    violate("dropped_assignment_has_slot",
                            "a dropped assignment states "
                            "a slot in its expert buffer, "
                            "so it is counted as both "
                            "dropped and resident",
                            token_index=index,
                            token_id=repr(token_id),
                            position=position,
                            slot=repr(slot))

    for index, entry in enumerate(parsed):
        probs = entry["probs"]
        assignments = entry["assignments"]
        experts = [item["expert"] for item in assignments]
        if probs is None or len(assignments) != top_k \
                or any(expert is None
                       for expert in experts):
            continue
        selected = [probs[expert] for expert in experts]
        unselected = [prob for expert, prob
                      in enumerate(probs)
                      if expert not in experts]
        if unselected and min(selected) \
                < max(unselected) - tolerance:
            worst = experts[selected.index(min(selected))]
            best_unselected = max(
                (expert for expert in range(num_experts)
                 if expert not in experts),
                key=lambda expert: probs[expert])
            violate("not_top_k",
                    "a token is routed to an expert "
                    "outside its top k by router "
                    "probability, so it runs a "
                    "different expert than the router "
                    "stated",
                    token_index=index,
                    token_id=repr(entry["token_id"]),
                    selected_experts=list(experts),
                    worst_selected_expert=worst,
                    worst_selected_prob=min(selected),
                    best_unselected_expert=best_unselected,
                    best_unselected_prob=max(unselected))
        for position in range(1, len(selected)):
            if selected[position] \
                    > selected[position - 1] + tolerance:
                violate("assignment_order_mismatch",
                        "assignments are not in "
                        "descending router probability "
                        "order, so the stated rank of "
                        "each expert is wrong",
                        token_index=index,
                        token_id=repr(entry["token_id"]),
                        position=position,
                        prob=selected[position],
                        previous_prob=selected[position - 1])
        mass = sum(selected)
        if mass <= 0:
            violate("zero_selected_mass",
                    "the selected experts carry no "
                    "router probability mass, so gate "
                    "weights cannot renormalize from "
                    "them",
                    token_index=index,
                    token_id=repr(entry["token_id"]))
            continue
        for position, item in enumerate(assignments):
            if item["weight"] is None:
                continue
            expected_weight = selected[position] / mass
            if abs(item["weight"] - expected_weight) \
                    > tolerance:
                violate("gate_weight_mismatch",
                        "a gate weight does not "
                        "recompute as the selected "
                        "router probability divided by "
                        "the selected mass, so the "
                        "expert contribution is scaled "
                        "by a weight nobody stated",
                        token_index=index,
                        token_id=repr(entry["token_id"]),
                        position=position,
                        expert=item["expert"],
                        weight=item["weight"],
                        expected_weight=expected_weight)

    admitted_per_expert = [0] * num_experts
    assigned_counts = [0] * num_experts
    admitted_total = 0
    dropped_total = 0
    for index, entry in enumerate(parsed):
        for position, item in enumerate(
                entry["assignments"]):
            expert = item["expert"]
            if expert is None:
                continue
            assigned_counts[expert] += 1
            expected_admitted = \
                admitted_per_expert[expert] < capacity
            expected_slot = admitted_per_expert[expert] \
                if expected_admitted else None
            if not incomplete \
                    and item["admitted"] is not None \
                    and item["admitted"] \
                    != expected_admitted:
                violate("capacity_admission_mismatch",
                        "an assignment is admitted past "
                        "its expert capacity, or dropped "
                        "while its expert still had "
                        "room, under admission in token "
                        "order",
                        token_index=index,
                        token_id=repr(entry["token_id"]),
                        position=position,
                        expert=expert,
                        admitted=item["admitted"],
                        expected_admitted=expected_admitted,
                        capacity_per_expert=capacity,
                        admitted_before=(
                            admitted_per_expert[expert]))
            elif not incomplete and expected_admitted \
                    and item["slot"] is not None \
                    and item["slot"] != expected_slot:
                violate("slot_mismatch",
                        "an admitted assignment does "
                        "not state the slot its order "
                        "of admission gives it in the "
                        "expert buffer",
                        token_index=index,
                        token_id=repr(entry["token_id"]),
                        position=position,
                        expert=expert,
                        slot=item["slot"],
                        expected_slot=expected_slot)
            if expected_admitted:
                admitted_per_expert[expert] += 1
                admitted_total += 1
            else:
                dropped_total += 1

    stats["assignments"] = admitted_total + dropped_total
    stats["admitted_assignments"] = admitted_total
    stats["dropped_assignments"] = dropped_total
    if stats["assignments"]:
        stats["drop_rate"] = dropped_total \
            / stats["assignments"]
    stats["expert_loads"] = list(admitted_per_expert)
    stats["assigned_counts"] = list(assigned_counts)
    stats["max_load"] = max(admitted_per_expert)
    stats["mean_load"] = admitted_total / num_experts
    if stats["mean_load"]:
        stats["load_imbalance"] = stats["max_load"] \
            / stats["mean_load"]
    stats["utilization"] = admitted_total \
        / (num_experts * capacity)
    if all_probs_valid:
        mean_probs = [
            sum(entry["probs"][expert] for entry in parsed)
            / len(parsed)
            for expert in range(num_experts)]
        denominator = len(parsed) * top_k
        stats["aux_loss"] = num_experts * sum(
            (assigned_counts[expert] / denominator)
            * mean_probs[expert]
            for expert in range(num_experts))

    # Summary comparisons run only on complete token
    # evidence: with a token or assignment field missing,
    # the recomputed loads and counts describe a partial
    # batch, and the verdict is already unknown on the
    # missing evidence rather than failed on arithmetic
    # the record never gave the inputs for.
    stated_loads = record.get("expert_loads")
    if stated_loads is not None and not incomplete:
        if not isinstance(stated_loads, (list, tuple)) \
                or len(stated_loads) != num_experts \
                or not all(isinstance(load, int)
                           and not isinstance(load, bool)
                           and load >= 0
                           for load in stated_loads):
            violate("malformed_record",
                    "expert_loads is not one "
                    "nonnegative int per stated expert",
                    expert_loads=repr(stated_loads))
        elif list(stated_loads) != admitted_per_expert:
            violate("expert_load_mismatch",
                    "stated expert loads do not "
                    "recompute as the admitted "
                    "assignments per expert, so an "
                    "overloaded or idle expert is "
                    "hidden by the summary",
                    expert_loads=list(stated_loads),
                    expected_expert_loads=list(
                        admitted_per_expert))
    for field, expected in (
            ("admitted_assignments", admitted_total),
            ("dropped_assignments", dropped_total)):
        stated = record.get(field)
        if stated is None or incomplete:
            continue
        if isinstance(stated, bool) \
                or not isinstance(stated, int) \
                or stated < 0:
            violate("malformed_record",
                    f"{field} is not a nonnegative int",
                    **{field: repr(stated)})
        elif stated != expected:
            violate(f"{field[:-1]}_count_mismatch",
                    f"stated {field} does not "
                    "recompute from the assignments "
                    "under capacity",
                    **{field: stated,
                       f"expected_{field}": expected})
    stated_aux = record.get("aux_loss")
    if stated_aux is not None and all_probs_valid \
            and not incomplete:
        if not _moe_number_ok(stated_aux) or stated_aux < 0:
            violate("malformed_record",
                    "aux_loss is not a nonnegative "
                    "finite number",
                    aux_loss=repr(stated_aux))
        elif abs(stated_aux - stats["aux_loss"]) \
                > tolerance * max(1.0, stats["aux_loss"]):
            violate("aux_loss_mismatch",
                    "stated auxiliary load balancing "
                    "loss does not recompute as the "
                    "number of experts times the sum "
                    "of assigned fraction times mean "
                    "router probability per expert",
                    aux_loss=stated_aux,
                    expected_aux_loss=stats["aux_loss"])
    return violations, missing, stats


def _moe_verdict(record, model_revision,
                 tokenizer_revision, num_experts, top_k,
                 capacity_factor, tolerance):
    _validate_moe_args(model_revision, tokenizer_revision,
                       num_experts, top_k, capacity_factor,
                       tolerance)
    violations, missing, stats = _moe_scan(
        record, model_revision, tokenizer_revision,
        num_experts, top_k, capacity_factor, tolerance)
    if violations:
        verdict = "fail"
    elif missing:
        verdict = "unknown"
    else:
        verdict = "pass"
    stats = {**stats,
             "violations": len(violations),
             "missing_evidence": list(missing)}
    return verdict, violations, missing, stats


def verify_moe_routing(record, model_revision,
                       tokenizer_revision, num_experts,
                       top_k, capacity_factor,
                       tolerance=1e-6):
    """Verify a mixture of experts routing batch, naming
    every violation found.

    Returns a dict with ``verdict`` (``"pass"``, ``"fail"``,
    or ``"unknown"`` on thin evidence), ``violations`` (one
    entry per broken rule, with the token and expert
    named), ``missing_evidence`` (what the record does not
    state, which is why an unknown is not a pass), and
    ``stats``. The record states the model and tokenizer
    revisions, number of experts, top k, capacity factor,
    and capacity per expert, the tokens in batch order (id,
    full router probability vector, and one assignment per
    selected expert stating expert, gate weight, admitted
    flag, and buffer slot or None when dropped), the
    admitted load per expert, the admitted and dropped
    counts, and the auxiliary load balancing loss.
    Assignments must be the top k experts by router
    probability in descending order, gate weights must
    renormalize the selected mass to 1, capacity must
    recompute from the capacity factor, admission must run
    in token order until each expert buffer fills, and the
    loads, counts, and auxiliary loss must recompute from
    the assignments. Bad arguments (fewer than two experts,
    a top k outside the expert range, a non-positive
    capacity factor) raise ValueError instead of stating
    nothing."""
    verdict, violations, missing, stats = _moe_verdict(
        record, model_revision, tokenizer_revision,
        num_experts, top_k, capacity_factor, tolerance)
    return {"verdict": verdict,
            "violations": violations,
            "missing_evidence": missing,
            "stats": stats}


def moe_routing_ok(record, model_revision,
                   tokenizer_revision, num_experts, top_k,
                   capacity_factor, tolerance=1e-6):
    """Predicate form: (True, None) only when the batch
    passes with full evidence. A fail returns (False,
    counterexample) carrying every violation; an unknown on
    thin evidence also returns False, with the missing
    evidence named, because a contract that passes on no
    evidence proves nothing. Use ``verify_moe_routing``
    when pass, fail, and unknown must stay distinct."""
    verdict, violations, missing, stats = _moe_verdict(
        record, model_revision, tokenizer_revision,
        num_experts, top_k, capacity_factor, tolerance)
    if verdict == "pass":
        return True, None
    if verdict == "fail":
        first = violations[0]
        return False, {
            **first,
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    return False, {
        "reason": "MoE routing: insufficient evidence "
                  "to settle the statement (unknown, "
                  "not a pass)",
        "kind": "insufficient_evidence",
        "missing_evidence": missing,
        "violations": [],
    }


def moe_routing_stats(record, model_revision,
                      tokenizer_revision, num_experts,
                      top_k, capacity_factor,
                      tolerance=1e-6):
    """MoE routing arithmetic over a batch, without a
    verdict: token, expert, and assignment counts, capacity
    per expert, admitted and dropped counts and drop rate,
    admitted loads and assigned counts per expert, largest
    and mean load, load imbalance, buffer utilization, the
    recomputed auxiliary load balancing loss, and the
    violation and missing evidence counts. Raises
    ValueError for bad arguments; use
    ``verify_moe_routing`` for the named violations."""
    _, _, _, stats = _moe_verdict(
        record, model_revision, tokenizer_revision,
        num_experts, top_k, capacity_factor, tolerance)
    return stats


def moe_routing_contract(model_revision,
                         tokenizer_revision, num_experts,
                         top_k, capacity_factor,
                         tolerance=1e-6,
                         name="moe_routing"):
    """Contract for fn(spec, ...) -> routing record, where
    the output record must pass the MoE routing statement
    with full evidence; an unknown on thin evidence fails
    the contract, since check() passing on no evidence
    would prove nothing. The statement is snapshotted when
    the contract is built, so later mutation cannot rewrite
    it, and a self-contradicting statement raises
    ValueError there instead of failing every check later.
    The input must be a dict stating a non-empty tokens
    list; that precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed
    input that fails for the wrong reason."""
    _validate_moe_args(model_revision, tokenizer_revision,
                       num_experts, top_k, capacity_factor,
                       tolerance)
    snapshot = copy.deepcopy(
        (model_revision, tokenizer_revision, num_experts,
         top_k, capacity_factor, tolerance))

    def requires(spec, *rest):
        return isinstance(spec, dict) \
            and isinstance(spec.get("tokens"), list) \
            and bool(spec["tokens"])

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, dict):
            return False
        ok, _ = moe_routing_ok(result, *snapshot)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_moe_routing(record, model_revision,
                      tokenizer_revision, num_experts,
                      top_k, capacity_factor,
                      tolerance=1e-6):
    """Exact MoE routing check over a batch you already
    have. Verdict TESTED is a pass with full evidence over
    these tokens, FAILED names every violation in the
    counterexample, and UNKNOWN means the record states too
    little to settle the statement (no revision, expert
    count, top k, capacity factor or capacity, tokens,
    expert loads, admitted or dropped counts, or auxiliary
    loss, a token without its id, router probabilities, or
    assignments, or an assignment without its expert,
    weight, admitted flag, or slot), with the missing
    evidence named instead of a pass dressed as proof."""
    verdict, violations, missing, stats = _moe_verdict(
        record, model_revision, tokenizer_revision,
        num_experts, top_k, capacity_factor, tolerance)
    report = Report(
        function="check_moe_routing",
        verdict={"pass": Verdict.TESTED,
                 "fail": Verdict.FAILED,
                 "unknown": Verdict.UNKNOWN}[verdict],
        cases_run=stats["tokens"])
    if verdict == "fail":
        report.counterexample = {
            **violations[0],
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    elif verdict == "unknown":
        report.counterexample = {
            "reason": "MoE routing: insufficient "
                      "evidence to settle the statement "
                      "(unknown, not a pass)",
            "kind": "insufficient_evidence",
            "missing_evidence": missing,
        }
    report.notes.append(
        "exact over the batch given, under the stated "
        "policy of top k routing, renormalized gate "
        "weights, and admission in token order under "
        "capacity; whether the stated router "
        "probabilities are the ones the model actually "
        "produced, whether the expert outputs were "
        "really combined with the stated weights, and "
        "whether a dropped token really bypassed its "
        "expert are outside what these numbers can "
        "settle, and later batches are not covered")
    report.notes.append(
        f"MoE routing: tokens={stats['tokens']} "
        f"experts={stats['num_experts']} "
        f"top_k={stats['top_k']} "
        f"capacity={stats['capacity_per_expert']} "
        f"admitted={stats['admitted_assignments']} "
        f"dropped={stats['dropped_assignments']} "
        f"drop_rate={stats['drop_rate']} "
        f"expert_loads={stats['expert_loads']} "
        f"aux_loss={stats['aux_loss']} "
        f"violations={stats['violations']}")
    return report


# Pipeline parallel schedule contracts.
#
# Pipeline parallelism splits a model across stages and
# streams microbatches through them, so one stage runs the
# forward pass for one microbatch while another stage runs
# a different microbatch. The saving is real and so are the
# ways it breaks quietly. A backward pass that starts
# before the gradient it needs has crossed back from the
# next stage trains on a gradient that does not exist yet.
# Two microbatches on one stage at the same time state a
# device doing two things at once. A bubble fraction
# stated below the idle time the schedule actually leaves
# makes a badly balanced pipeline look efficient, and the
# next capacity decision is made from that number. A peak
# in flight count stated below the microbatches whose
# activations are really being held understates activation
# memory by exactly the amount that later runs out of
# memory. An optimizer step taken before the last backward
# pass finishes updates weights from a partial gradient,
# and a gradient scale other than one over the number of
# microbatches silently rescales the effective learning
# rate.
#
# The record is one schedule trace stating the model and
# tokenizer revisions, the schedule name, the number of
# stages and microbatches, the communication time between
# neighbouring stages, the forward and backward time and
# the activation bytes per microbatch for each stage, the
# events (stage, microbatch, phase, start, end), and the
# summaries: makespan, idle time and utilization per
# stage, bubble fraction, peak in flight microbatches and
# peak activation bytes per stage, warmup forwards and
# cooldown backwards per stage, the gradient scale, and
# the optimizer step time. Two schedule policies are
# stated exactly so they can be recomputed. In GPipe each
# stage runs every forward pass, then every backward pass.
# In 1F1B each stage first runs its warmup forwards, the
# number of stages from it to the end of the pipeline
# capped at the microbatch count, then alternates one
# backward and one forward until the forwards run out,
# then runs the remaining backwards as cooldown, so the
# activations held per stage never exceed the warmup
# count. Microbatches run in order in both phases. A
# forward pass on a stage after the first needs the
# previous stage forward for the same microbatch plus the
# communication time; a backward pass needs its own
# forward pass and, except on the last stage, the next
# stage backward for the same microbatch plus the
# communication time. Every event starts at the earliest
# time its stage and its dependencies allow, so the whole
# trace, the makespan, the idle time, and the bubble
# recompute from the stated times alone. Interleaved or
# virtual pipeline schedules, zero bubble schedules, and
# traces with hardware jitter beyond the stated tolerance
# are different policies and need a different contract;
# this one states the two policies above and checks a
# trace against them.
#
# Verdicts name the evidence honestly. A record that
# breaks a stated rule is a violation, and every violation
# found is named, not just the first. Missing evidence (no
# revision, schedule, stage or microbatch count,
# communication time, stage times or activation bytes,
# events, or summaries, an event without its stage,
# microbatch, phase, start, or end) is unknown, not a
# pass. Malformed records (a duplicated or missing event,
# an event for a stage or microbatch outside the stated
# range, a phase that is neither forward nor backward, a
# bool or negative time, an event ending at or before it
# starts) fail, because a record that cannot be read is
# not thin evidence, it is wrong. Whether the stated stage
# times are the times the hardware really took, whether
# the activations held are the tensors the forward pass
# really produced, and whether the optimizer really waited
# for the stated step time are outside what these numbers
# can settle; the report note says so.


def _pipeline_number_ok(value):
    return isinstance(value, (int, float)) \
        and not isinstance(value, bool) \
        and math.isfinite(value)


def _validate_pipeline_args(model_revision,
                            tokenizer_revision, schedule,
                            num_stages, num_microbatches,
                            comm_time, forward_times,
                            backward_times,
                            activation_bytes, tolerance):
    for label, value in (
            ("model_revision", model_revision),
            ("tokenizer_revision", tokenizer_revision)):
        if not _is_token(value):
            raise ValueError(
                f"{label} must be a non-empty string or "
                f"an int, got {value!r}; the trace is "
                "pinned to it, so it has to name a "
                "revision")
    if schedule not in ("gpipe", "1f1b"):
        raise ValueError(
            "schedule must be 'gpipe' or '1f1b', got "
            f"{schedule!r}; other pipeline schedules are "
            "different policies and need a different "
            "contract")
    if isinstance(num_stages, bool) \
            or not isinstance(num_stages, int) \
            or num_stages < 2:
        raise ValueError(
            "num_stages must be an int of at least 2, "
            f"got {num_stages!r}")
    if isinstance(num_microbatches, bool) \
            or not isinstance(num_microbatches, int) \
            or num_microbatches < 1:
        raise ValueError(
            "num_microbatches must be an int of at "
            f"least 1, got {num_microbatches!r}")
    if not _pipeline_number_ok(comm_time) or comm_time < 0:
        raise ValueError(
            "comm_time must be a nonnegative finite "
            f"number, got {comm_time!r}")
    for label, values in (("forward_times", forward_times),
                          ("backward_times",
                           backward_times)):
        if not isinstance(values, (list, tuple)) \
                or len(values) != num_stages \
                or not all(_pipeline_number_ok(value)
                           and value > 0
                           for value in values):
            raise ValueError(
                f"{label} must state one positive finite "
                "time per stage, got "
                f"{values!r}")
    if not isinstance(activation_bytes, (list, tuple)) \
            or len(activation_bytes) != num_stages \
            or not all(isinstance(value, int)
                       and not isinstance(value, bool)
                       and value > 0
                       for value in activation_bytes):
        raise ValueError(
            "activation_bytes must state one positive "
            "int per stage, got "
            f"{activation_bytes!r}")
    if not _pipeline_number_ok(tolerance) or tolerance < 0:
        raise ValueError(
            "tolerance must be a nonnegative finite "
            f"number, got {tolerance!r}")


def _pipeline_sequence(schedule, num_stages,
                       num_microbatches, stage):
    """The stated phase order for one stage, as a list of
    (phase, microbatch) pairs."""
    if schedule == "gpipe":
        return ([("forward", microbatch)
                 for microbatch in range(num_microbatches)]
                + [("backward", microbatch)
                   for microbatch
                   in range(num_microbatches)])
    warmup = min(num_microbatches, num_stages - stage)
    sequence = [("forward", microbatch)
                for microbatch in range(warmup)]
    for index in range(num_microbatches - warmup):
        sequence.append(("backward", index))
        sequence.append(("forward", warmup + index))
    sequence.extend(
        ("backward", microbatch)
        for microbatch in range(num_microbatches - warmup,
                                num_microbatches))
    return sequence


def _pipeline_expected(schedule, num_stages,
                       num_microbatches, comm_time,
                       forward_times, backward_times,
                       activation_bytes):
    """Recompute the whole trace and its summaries from
    the stated geometry. Every event starts at the
    earliest time its stage order and its dependencies
    allow, so this is a recomputation, not a fit."""
    sequences = [
        _pipeline_sequence(schedule, num_stages,
                           num_microbatches, stage)
        for stage in range(num_stages)]
    dependencies = {}
    for stage, sequence in enumerate(sequences):
        for position, (phase, microbatch) \
                in enumerate(sequence):
            node = (stage, phase, microbatch)
            deps = {}
            if position:
                prev_phase, prev_microbatch = \
                    sequence[position - 1]
                deps[(stage, prev_phase,
                      prev_microbatch)] = 0.0
            if phase == "forward" and stage:
                deps[(stage - 1, "forward",
                      microbatch)] = float(comm_time)
            if phase == "backward":
                deps[(stage, "forward", microbatch)] = \
                    max(deps.get((stage, "forward",
                                  microbatch), 0.0), 0.0)
                if stage < num_stages - 1:
                    deps[(stage + 1, "backward",
                          microbatch)] = float(comm_time)
            dependencies[node] = deps
    # Kahn topological order. The stated sequences are
    # acyclic by construction; the queue order only makes
    # the walk deterministic, never the times.
    dependents = {node: [] for node in dependencies}
    indegree = {}
    for node, deps in dependencies.items():
        indegree[node] = len(deps)
        for dep in deps:
            dependents[dep].append(node)
    ready = sorted(node for node in dependencies
                   if indegree[node] == 0)
    times = {}
    while ready:
        node = ready.pop(0)
        stage, phase, _microbatch = node
        start = 0.0
        for dep, lag in dependencies[node].items():
            start = max(start, times[dep][1] + lag)
        duration = (forward_times[stage]
                    if phase == "forward"
                    else backward_times[stage])
        times[node] = (start, start + float(duration))
        for dependent in dependents[node]:
            indegree[dependent] -= 1
            if indegree[dependent] == 0:
                ready.append(dependent)
        ready.sort()
    makespan = max(end for _start, end in times.values())
    busy = [num_microbatches
            * (float(forward_times[stage])
               + float(backward_times[stage]))
            for stage in range(num_stages)]
    idle = [makespan - busy[stage]
            for stage in range(num_stages)]
    peak_inflight = []
    for stage in range(num_stages):
        points = []
        for microbatch in range(num_microbatches):
            points.append(
                (times[(stage, "forward", microbatch)][0],
                 1))
            points.append(
                (times[(stage, "backward", microbatch)][1],
                 -1))
        # A backward ending and a forward starting at the
        # same time on one stage free the activation
        # before the next one is held.
        points.sort(key=lambda point: (point[0], point[1]))
        held = 0
        peak = 0
        for _when, delta in points:
            held += delta
            peak = max(peak, held)
        peak_inflight.append(peak)
    if schedule == "gpipe":
        warmup = [num_microbatches] * num_stages
    else:
        warmup = [min(num_microbatches, num_stages - stage)
                  for stage in range(num_stages)]
    return {
        "sequences": sequences,
        "times": times,
        "makespan": makespan,
        "busy": busy,
        "idle": idle,
        "bubble_fraction": sum(idle)
        / (num_stages * makespan),
        "utilizations": [busy[stage] / makespan
                         for stage in range(num_stages)],
        "peak_inflight": peak_inflight,
        "peak_activation_bytes": [
            peak_inflight[stage]
            * activation_bytes[stage]
            for stage in range(num_stages)],
        "warmup": warmup,
        "cooldown": list(warmup),
        "gradient_scale": 1.0 / num_microbatches,
        "optimizer_step_time": max(
            times[(stage, "backward", microbatch)][1]
            for stage in range(num_stages)
            for microbatch in range(num_microbatches)),
    }


def _pipeline_scan(record, model_revision,
                   tokenizer_revision, schedule,
                   num_stages, num_microbatches, comm_time,
                   forward_times, backward_times,
                   activation_bytes, tolerance):
    violations = []
    missing = []
    expected = _pipeline_expected(
        schedule, num_stages, num_microbatches, comm_time,
        forward_times, backward_times, activation_bytes)
    stats = {
        "schedule": schedule,
        "num_stages": num_stages,
        "num_microbatches": num_microbatches,
        "events": 2 * num_stages * num_microbatches,
        "stated_events": 0,
        "comm_time": float(comm_time),
        "makespan": expected["makespan"],
        "busy_times": expected["busy"],
        "stage_idle_times": expected["idle"],
        "bubble_fraction": expected["bubble_fraction"],
        "stage_utilizations": expected["utilizations"],
        "peak_inflight": expected["peak_inflight"],
        "peak_activation_bytes":
            expected["peak_activation_bytes"],
        "sum_stage_peak_activation_bytes":
            sum(expected["peak_activation_bytes"]),
        "warmup_forwards": expected["warmup"],
        "cooldown_backwards": expected["cooldown"],
        "gradient_scale": expected["gradient_scale"],
        "optimizer_step_time":
            expected["optimizer_step_time"],
    }

    def violate(kind, reason, **fields):
        violations.append({"kind": kind, "reason": reason,
                           **fields})

    def miss(text):
        if text not in missing:
            missing.append(text)

    def close(actual, wanted):
        return _pipeline_number_ok(actual) \
            and abs(float(actual) - wanted) <= tolerance

    if not isinstance(record, dict):
        violate("malformed_record",
                "pipeline schedule record is not a dict, "
                "so nothing in it can be recomputed",
                record_type=type(record).__name__)
        return violations, missing, stats

    for field, wanted in (
            ("model_revision", model_revision),
            ("tokenizer_revision", tokenizer_revision),
            ("schedule", schedule),
            ("num_stages", num_stages),
            ("num_microbatches", num_microbatches)):
        if field not in record:
            miss(f"record does not state {field}")
        elif record[field] != wanted \
                or isinstance(record[field], bool):
            violate(f"{field}_mismatch",
                    f"record states {field} "
                    f"{record[field]!r}, not the stated "
                    f"{wanted!r}",
                    field=field,
                    expected=repr(wanted),
                    actual=repr(record[field]))
    if "comm_time" not in record:
        miss("record does not state comm_time")
    elif not close(record["comm_time"], float(comm_time)):
        violate("comm_time_mismatch",
                "record states comm_time "
                f"{record['comm_time']!r}, not the stated "
                f"{comm_time!r}",
                expected=repr(comm_time),
                actual=repr(record["comm_time"]))
    for field, wanted in (
            ("forward_times", forward_times),
            ("backward_times", backward_times)):
        if field not in record:
            miss(f"record does not state {field}")
        elif not isinstance(record[field], (list, tuple)) \
                or len(record[field]) != num_stages \
                or not all(close(actual, float(want))
                           for actual, want
                           in zip(record[field], wanted)):
            violate(f"{field}_mismatch",
                    f"record states {field} "
                    f"{record[field]!r}, not the stated "
                    f"{list(wanted)!r}",
                    expected=repr(list(wanted)),
                    actual=repr(record[field]))
    if "activation_bytes" not in record:
        miss("record does not state activation_bytes")
    elif not isinstance(record["activation_bytes"],
                        (list, tuple)) \
            or list(record["activation_bytes"]) \
            != list(activation_bytes) \
            or any(isinstance(value, bool)
                   for value in record["activation_bytes"]):
        violate("activation_bytes_mismatch",
                "record states activation_bytes "
                f"{record['activation_bytes']!r}, not the "
                f"stated {list(activation_bytes)!r}",
                expected=repr(list(activation_bytes)),
                actual=repr(record["activation_bytes"]))
    for field in ("events", "makespan",
                  "stage_idle_times", "bubble_fraction",
                  "stage_utilizations", "peak_inflight",
                  "peak_activation_bytes",
                  "warmup_forwards", "cooldown_backwards",
                  "gradient_scale", "optimizer_step_time"):
        if field not in record:
            miss(f"record does not state {field}")

    # Summaries recompute from the geometry whether or
    # not the events are readable, so a summary that
    # hides idle time or held activations fails beside
    # the recomputed numbers.
    for field, wanted, kind in (
            ("makespan", expected["makespan"],
             "makespan_mismatch"),
            ("bubble_fraction",
             expected["bubble_fraction"],
             "bubble_fraction_mismatch"),
            ("gradient_scale", expected["gradient_scale"],
             "gradient_scale_mismatch"),
            ("optimizer_step_time",
             expected["optimizer_step_time"],
             "optimizer_step_mismatch")):
        if field in record and not close(record[field],
                                         wanted):
            violate(kind,
                    f"stated {field} does not recompute "
                    "from the stated schedule geometry",
                    field=field,
                    actual=repr(record[field]),
                    expected=wanted)
    for field, wanted, kind, exact in (
            ("stage_idle_times", expected["idle"],
             "idle_time_mismatch", False),
            ("stage_utilizations",
             expected["utilizations"],
             "utilization_mismatch", False),
            ("peak_inflight", expected["peak_inflight"],
             "peak_inflight_mismatch", True),
            ("peak_activation_bytes",
             expected["peak_activation_bytes"],
             "peak_activation_bytes_mismatch", True),
            ("warmup_forwards", expected["warmup"],
             "warmup_mismatch", True),
            ("cooldown_backwards", expected["cooldown"],
             "cooldown_mismatch", True)):
        if field not in record:
            continue
        stated = record[field]
        if not isinstance(stated, (list, tuple)) \
                or len(stated) != num_stages:
            violate(kind,
                    f"stated {field} does not state one "
                    "value per stage",
                    field=field,
                    actual=repr(stated),
                    expected=list(wanted))
            continue
        for stage, (actual, want) in enumerate(
                zip(stated, wanted)):
            matches = (isinstance(actual, int)
                       and not isinstance(actual, bool)
                       and actual == want) if exact \
                else close(actual, want)
            if not matches:
                violate(kind,
                        f"stated {field} for stage "
                        f"{stage} does not recompute from "
                        "the stated schedule geometry",
                        field=field,
                        stage=stage,
                        actual=repr(actual),
                        expected=want)

    events = record.get("events")
    if events is not None and not isinstance(events, list):
        violate("malformed_record",
                "events is not a list, so the trace order "
                "is not stated",
                events_type=type(events).__name__)
        events = None
    if isinstance(events, list) and not events:
        miss("record states no events, so there is no "
             "schedule to check")
        events = None
    if events is None:
        return violations, missing, stats
    stats["stated_events"] = len(events)

    stated_times = {}
    incomplete = False
    for index, event in enumerate(events):
        if not isinstance(event, dict):
            incomplete = True
            violate("malformed_event",
                    "an event is not a dict, so its place "
                    "in the schedule cannot be recomputed",
                    event_index=index)
            continue
        for field in ("stage", "microbatch", "phase",
                      "start", "end"):
            if field not in event:
                incomplete = True
                miss(f"event {index} does not state "
                     f"{field}")
        if any(field not in event for field in
               ("stage", "microbatch", "phase", "start",
                "end")):
            continue
        stage = event["stage"]
        microbatch = event["microbatch"]
        phase = event["phase"]
        start = event["start"]
        end = event["end"]
        if isinstance(stage, bool) \
                or not isinstance(stage, int) \
                or isinstance(microbatch, bool) \
                or not isinstance(microbatch, int) \
                or phase not in ("forward", "backward"):
            violate("malformed_event",
                    "an event states a stage, microbatch, "
                    "or phase that cannot be read",
                    event_index=index,
                    stage=repr(stage),
                    microbatch=repr(microbatch),
                    phase=repr(phase))
            continue
        if not 0 <= stage < num_stages \
                or not 0 <= microbatch < num_microbatches:
            violate("extra_event",
                    "an event names a stage or microbatch "
                    "outside the stated geometry, so the "
                    "trace runs work the schedule does "
                    "not state",
                    event_index=index,
                    stage=stage,
                    microbatch=microbatch,
                    phase=phase)
            continue
        node = (stage, phase, microbatch)
        if node in stated_times:
            violate("duplicate_event",
                    "the same stage, phase, and "
                    "microbatch is stated twice, so the "
                    "work runs twice or the trace cannot "
                    "be tied to one run",
                    stage=stage,
                    microbatch=microbatch,
                    phase=phase)
            continue
        if not _pipeline_number_ok(start) \
                or not _pipeline_number_ok(end) \
                or start < 0 or end <= start:
            violate("malformed_event",
                    "an event states a start or end that "
                    "is not a nonnegative finite time "
                    "with the end after the start",
                    stage=stage,
                    microbatch=microbatch,
                    phase=phase,
                    start=repr(start),
                    end=repr(end))
            continue
        stated_times[node] = (float(start), float(end))

    for node in sorted(expected["times"]):
        if node not in stated_times and not incomplete:
            stage, phase, microbatch = node
            violate("missing_event",
                    "the trace states no event for a "
                    "stage, phase, and microbatch the "
                    "schedule requires, so that work is "
                    "missing or unaccounted for",
                    stage=stage,
                    microbatch=microbatch,
                    phase=phase)

    for node, (start, end) in sorted(stated_times.items()):
        stage, phase, microbatch = node
        duration = (forward_times[stage]
                    if phase == "forward"
                    else backward_times[stage])
        if abs((end - start) - float(duration)) \
                > tolerance:
            violate("duration_mismatch",
                    "an event duration does not equal "
                    "the stated stage time for its phase",
                    stage=stage,
                    microbatch=microbatch,
                    phase=phase,
                    actual_duration=end - start,
                    expected_duration=float(duration))
        wanted_start, wanted_end = expected["times"][node]
        if abs(start - wanted_start) > tolerance \
                or abs(end - wanted_end) > tolerance:
            violate("event_time_mismatch",
                    "an event does not start at the "
                    "earliest time its stage order and "
                    "dependencies allow under the stated "
                    "schedule",
                    stage=stage,
                    microbatch=microbatch,
                    phase=phase,
                    actual_start=start,
                    actual_end=end,
                    expected_start=wanted_start,
                    expected_end=wanted_end)

    # Dependencies and stage exclusivity are also checked
    # on the stated times directly, so the counterexample
    # names the broken rule and not only the recomputed
    # time it disagrees with.
    for node, (start, _end) in sorted(stated_times.items()):
        stage, phase, microbatch = node
        needs = []
        if phase == "forward" and stage:
            needs.append(((stage - 1, "forward",
                           microbatch),
                          float(comm_time),
                          "the previous stage forward "
                          "plus communication"))
        if phase == "backward":
            needs.append(((stage, "forward", microbatch),
                          0.0,
                          "its own forward pass"))
            if stage < num_stages - 1:
                needs.append(((stage + 1, "backward",
                               microbatch),
                              float(comm_time),
                              "the next stage backward "
                              "plus communication"))
        for dep, lag, label in needs:
            if dep in stated_times \
                    and start + tolerance \
                    < stated_times[dep][1] + lag:
                violate("dependency_violation",
                        "an event starts before "
                        f"{label} has finished, so it "
                        "runs on an activation or "
                        "gradient that does not exist yet",
                        stage=stage,
                        microbatch=microbatch,
                        phase=phase,
                        start=start,
                        dependency_stage=dep[0],
                        dependency_phase=dep[1],
                        ready_at=stated_times[dep][1] + lag)
    for stage in range(num_stages):
        stage_events = sorted(
            (start, end, phase, microbatch)
            for (event_stage, phase, microbatch),
            (start, end) in stated_times.items()
            if event_stage == stage)
        for previous, current in zip(stage_events,
                                     stage_events[1:]):
            if current[0] + tolerance < previous[1]:
                violate("stage_overlap",
                        "two events overlap on one stage, "
                        "so the trace states one device "
                        "doing two things at once",
                        stage=stage,
                        first_phase=previous[2],
                        first_microbatch=previous[3],
                        second_phase=current[2],
                        second_microbatch=current[3],
                        first_end=previous[1],
                        second_start=current[0])
        if len(stage_events) == 2 * num_microbatches:
            stated_sequence = [(phase, microbatch)
                               for _start, _end, phase,
                               microbatch in stage_events]
            if stated_sequence \
                    != expected["sequences"][stage]:
                violate("phase_sequence_mismatch",
                        "the phase order on a stage is "
                        "not the stated schedule order, "
                        "so the trace runs a different "
                        "policy than the one it names",
                        stage=stage,
                        actual=repr(stated_sequence),
                        expected=repr(
                            expected["sequences"][stage]))
        # Peak held activations recomputed from the
        # stated times, judged against the bound the
        # stated policy promises.
        points = []
        complete = True
        for microbatch in range(num_microbatches):
            forward = stated_times.get(
                (stage, "forward", microbatch))
            backward = stated_times.get(
                (stage, "backward", microbatch))
            if forward is None or backward is None:
                complete = False
                break
            points.append((forward[0], 1))
            points.append((backward[1], -1))
        if complete:
            points.sort(key=lambda point: (point[0],
                                           point[1]))
            held = 0
            peak = 0
            for _when, delta in points:
                held += delta
                peak = max(peak, held)
            bound = expected["warmup"][stage]
            if peak > bound:
                violate("inflight_bound_exceeded",
                        "the stated times hold more "
                        "microbatch activations on a "
                        "stage than the stated schedule "
                        "policy allows, so activation "
                        "memory exceeds the stated bound",
                        stage=stage,
                        peak_inflight=peak,
                        bound=bound)
    return violations, missing, stats


def _pipeline_verdict(record, model_revision,
                      tokenizer_revision, schedule,
                      num_stages, num_microbatches,
                      comm_time, forward_times,
                      backward_times, activation_bytes,
                      tolerance):
    _validate_pipeline_args(
        model_revision, tokenizer_revision, schedule,
        num_stages, num_microbatches, comm_time,
        forward_times, backward_times, activation_bytes,
        tolerance)
    violations, missing, stats = _pipeline_scan(
        record, model_revision, tokenizer_revision,
        schedule, num_stages, num_microbatches, comm_time,
        forward_times, backward_times, activation_bytes,
        tolerance)
    if violations:
        verdict = "fail"
    elif missing:
        verdict = "unknown"
    else:
        verdict = "pass"
    stats = {**stats,
             "violations": len(violations),
             "missing_evidence": list(missing)}
    return verdict, violations, missing, stats


def verify_pipeline_parallel(record, model_revision,
                             tokenizer_revision, schedule,
                             num_stages, num_microbatches,
                             comm_time, forward_times,
                             backward_times,
                             activation_bytes,
                             tolerance=1e-6):
    """Verify a pipeline parallel schedule trace, naming
    every violation found.

    Returns a dict with ``verdict`` (``"pass"``, ``"fail"``,
    or ``"unknown"`` on thin evidence), ``violations`` (one
    entry per broken rule, with the stage, microbatch, and
    phase named), ``missing_evidence`` (what the record
    does not state, which is why an unknown is not a
    pass), and ``stats``. The record states the model and
    tokenizer revisions, the schedule (``"gpipe"`` or
    ``"1f1b"``), the stage and microbatch counts, the
    communication time between neighbouring stages, the
    forward and backward time and activation bytes per
    microbatch for each stage, the events, and the
    summaries. Every event must follow the stated phase
    order for its stage, start at the earliest time its
    stage and dependencies allow, and run for the stated
    stage time; the makespan, idle time, bubble fraction,
    utilization, peak in flight microbatches, peak
    activation bytes, warmup and cooldown counts, gradient
    scale, and optimizer step time must recompute from the
    geometry. Bad arguments (fewer than two stages, an
    unknown schedule, a stage time list of the wrong
    length, a non-positive time) raise ValueError instead
    of stating nothing."""
    verdict, violations, missing, stats = \
        _pipeline_verdict(
            record, model_revision, tokenizer_revision,
            schedule, num_stages, num_microbatches,
            comm_time, forward_times, backward_times,
            activation_bytes, tolerance)
    return {"verdict": verdict,
            "violations": violations,
            "missing_evidence": missing,
            "stats": stats}


def pipeline_parallel_ok(record, model_revision,
                         tokenizer_revision, schedule,
                         num_stages, num_microbatches,
                         comm_time, forward_times,
                         backward_times, activation_bytes,
                         tolerance=1e-6):
    """Predicate form: (True, None) only when the trace
    passes with full evidence. A fail returns (False,
    counterexample) carrying every violation; an unknown
    on thin evidence also returns False, with the missing
    evidence named, because a contract that passes on no
    evidence proves nothing. Use
    ``verify_pipeline_parallel`` when pass, fail, and
    unknown must stay distinct."""
    verdict, violations, missing, stats = \
        _pipeline_verdict(
            record, model_revision, tokenizer_revision,
            schedule, num_stages, num_microbatches,
            comm_time, forward_times, backward_times,
            activation_bytes, tolerance)
    if verdict == "pass":
        return True, None
    if verdict == "fail":
        first = violations[0]
        return False, {
            **first,
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    return False, {
        "reason": "pipeline parallel: insufficient "
                  "evidence to settle the statement "
                  "(unknown, not a pass)",
        "kind": "insufficient_evidence",
        "missing_evidence": missing,
        "violations": [],
    }


def pipeline_parallel_stats(record, model_revision,
                            tokenizer_revision, schedule,
                            num_stages, num_microbatches,
                            comm_time, forward_times,
                            backward_times,
                            activation_bytes,
                            tolerance=1e-6):
    """Pipeline parallel arithmetic over a trace, without
    a verdict: stage and microbatch counts, event count,
    makespan, busy and idle time per stage, bubble
    fraction, utilization per stage, peak in flight
    microbatches and peak activation bytes per stage, the
    sum of the per stage peak activation bytes (the peaks
    need not happen at the same time, so the sum is not a
    simultaneous total), warmup and cooldown counts,
    gradient scale, optimizer step time, and the violation
    and missing evidence counts. Raises ValueError for bad
    arguments; use ``verify_pipeline_parallel`` for the
    named violations."""
    _, _, _, stats = _pipeline_verdict(
        record, model_revision, tokenizer_revision,
        schedule, num_stages, num_microbatches, comm_time,
        forward_times, backward_times, activation_bytes,
        tolerance)
    return stats


def pipeline_parallel_contract(model_revision,
                               tokenizer_revision, schedule,
                               num_stages,
                               num_microbatches, comm_time,
                               forward_times,
                               backward_times,
                               activation_bytes,
                               tolerance=1e-6,
                               name="pipeline_parallel"):
    """Contract for fn(spec, ...) -> schedule trace, where
    the output record must pass the pipeline parallel
    statement with full evidence; an unknown on thin
    evidence fails the contract, since check() passing on
    no evidence would prove nothing. The statement is
    snapshotted when the contract is built, so later
    mutation cannot rewrite it, and a self-contradicting
    statement raises ValueError there instead of failing
    every check later. The input must be a dict stating a
    positive stage count and microbatch count; that
    precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed
    input that fails for the wrong reason."""
    _validate_pipeline_args(
        model_revision, tokenizer_revision, schedule,
        num_stages, num_microbatches, comm_time,
        forward_times, backward_times, activation_bytes,
        tolerance)
    snapshot = copy.deepcopy(
        (model_revision, tokenizer_revision, schedule,
         num_stages, num_microbatches, comm_time,
         forward_times, backward_times, activation_bytes,
         tolerance))

    def requires(spec, *rest):
        return isinstance(spec, dict) \
            and isinstance(spec.get("num_stages"), int) \
            and not isinstance(spec.get("num_stages"),
                               bool) \
            and spec["num_stages"] >= 2 \
            and isinstance(spec.get("num_microbatches"),
                           int) \
            and not isinstance(
                spec.get("num_microbatches"), bool) \
            and spec["num_microbatches"] >= 1

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, dict):
            return False
        ok, _ = pipeline_parallel_ok(result, *snapshot)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_pipeline_parallel(record, model_revision,
                            tokenizer_revision, schedule,
                            num_stages, num_microbatches,
                            comm_time, forward_times,
                            backward_times,
                            activation_bytes,
                            tolerance=1e-6):
    """Exact pipeline parallel check over a trace you
    already have. Verdict TESTED is a pass with full
    evidence over these events, FAILED names every
    violation in the counterexample, and UNKNOWN means the
    record states too little to settle the statement (no
    revision, schedule, stage or microbatch count,
    communication time, stage times, activation bytes,
    events, or summaries, an event without its stage,
    microbatch, phase, start, or end), with the missing
    evidence named instead of a pass dressed as proof."""
    verdict, violations, missing, stats = \
        _pipeline_verdict(
            record, model_revision, tokenizer_revision,
            schedule, num_stages, num_microbatches,
            comm_time, forward_times, backward_times,
            activation_bytes, tolerance)
    report = Report(
        function="check_pipeline_parallel",
        verdict={"pass": Verdict.TESTED,
                 "fail": Verdict.FAILED,
                 "unknown": Verdict.UNKNOWN}[verdict],
        cases_run=stats["events"])
    if verdict == "fail":
        report.counterexample = {
            **violations[0],
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    elif verdict == "unknown":
        report.counterexample = {
            "reason": "pipeline parallel: insufficient "
                      "evidence to settle the statement "
                      "(unknown, not a pass)",
            "kind": "insufficient_evidence",
            "missing_evidence": missing,
        }
    report.notes.append(
        "exact over the trace given, under the stated "
        "GPipe or 1F1B phase order with every event at "
        "its earliest allowed start; whether the stated "
        "stage times are the times the hardware really "
        "took, whether the activations held are the "
        "tensors the forward pass really produced, and "
        "whether the optimizer really waited for the "
        "stated step time are outside what these numbers "
        "can settle, and later steps are not covered")
    report.notes.append(
        f"pipeline parallel: schedule={stats['schedule']} "
        f"stages={stats['num_stages']} "
        f"microbatches={stats['num_microbatches']} "
        f"events={stats['events']} "
        f"makespan={stats['makespan']} "
        f"bubble_fraction={stats['bubble_fraction']} "
        f"peak_inflight={stats['peak_inflight']} "
        f"violations={stats['violations']}")
    return report


# Rollout weight sync contracts. In reinforcement
# learning post-training, rollout workers generate
# trajectories with one policy version while a trainer
# keeps stepping, and new weights are pushed to the
# workers in shards. The failures are quiet ones: a
# worker applies a sync before every shard arrived, so
# it generates with a mix of two versions; one worker
# never applies and keeps generating with stale weights
# while the summary claims the fleet moved; a trajectory
# that started before a sync is relabelled with the new
# version, so its log probabilities are scored against a
# policy that never produced it; a trajectory generated
# many trainer steps ago is admitted to the batch past
# the stated staleness bound, so the update is off
# policy by more than the run admits; or a fresh
# trajectory is dropped while the summary counts it
# admitted. None of these show up in a loss curve until
# the run is already hard to explain.
#
# The stated policy: a policy version is a trainer step
# count. Syncs chain, each sync moving every worker from
# the previous version to a strictly newer one, starting
# from the stated initial version. Every worker receives
# every shard exactly once, the shard bytes for one
# shard index agree across workers and sum per worker to
# the stated weight bytes, and each shard checksum
# matches the trainer checksum for that shard in that
# sync. A worker applies a sync only after its last
# shard arrived, states the new version and the trainer
# checksum when it applies, and the sync completes when
# the last worker applies; syncs do not overlap. A
# trajectory is pinned to the version its worker had
# applied when the trajectory started, so a trajectory
# spanning a sync keeps the old version under the
# "async_pinned" mode, while under "barrier" no
# trajectory interval overlaps a sync window at all.
# Admission is exact: a trajectory is admitted exactly
# when the trainer step at admission minus its policy
# version sits between zero and the stated maximum
# staleness, so admitted stale work and silently dropped
# fresh work both fail. The sync count, final version
# per worker, admitted and dropped counts, largest and
# mean admitted staleness, and total bytes transferred
# (syncs times workers times weight bytes) recompute
# from the record. Partial or delta weight updates,
# version schemes that are not trainer step counts, and
# admission rules with sampling or prioritization are
# different policies and need a different contract.
#
# Verdicts name the evidence honestly. A record that
# breaks a stated rule is a violation, and every
# violation found is named, not just the first. Missing
# evidence (no revision, mode, worker or shard count,
# weight bytes, staleness bound, initial version, syncs,
# trajectories, or summaries, a sync without its
# versions, checksums, times, shards, or workers, a
# shard, worker, or trajectory without its fields) is
# unknown, not a pass. Malformed records (a duplicated
# or missing shard, worker, or trajectory id, a worker
# or shard outside the stated range, a bool where a
# count belongs, a negative time, a trajectory ending
# before it starts) fail, because a record that cannot
# be read is not thin evidence, it is wrong. Whether the
# stated checksums are the checksums of the tensors that
# really moved, whether a worker really generated with
# the version it states, and whether the trainer really
# admitted the trajectories it states are outside what
# these numbers can settle; the report note says so.


def _validate_rollout_sync_args(model_revision,
                                tokenizer_revision,
                                sync_mode,
                                num_rollout_workers,
                                num_shards, weight_bytes,
                                max_staleness,
                                initial_version,
                                tolerance):
    for label, value in (
            ("model_revision", model_revision),
            ("tokenizer_revision", tokenizer_revision)):
        if not _is_token(value):
            raise ValueError(
                f"{label} must be a non-empty string or "
                f"an int, got {value!r}; the record is "
                "pinned to it, so it has to name a "
                "revision")
    if sync_mode not in ("barrier", "async_pinned"):
        raise ValueError(
            "sync_mode must be 'barrier' or "
            f"'async_pinned', got {sync_mode!r}; other "
            "sync policies are different policies and "
            "need a different contract")
    for label, value, floor in (
            ("num_rollout_workers", num_rollout_workers,
             1),
            ("num_shards", num_shards, 1),
            ("weight_bytes", weight_bytes, 1),
            ("max_staleness", max_staleness, 0),
            ("initial_version", initial_version, 0)):
        if isinstance(value, bool) \
                or not isinstance(value, int) \
                or value < floor:
            raise ValueError(
                f"{label} must be an int of at least "
                f"{floor}, got {value!r}")
    if not _pipeline_number_ok(tolerance) \
            or tolerance < 0:
        raise ValueError(
            "tolerance must be a nonnegative finite "
            f"number, got {tolerance!r}")


def _rollout_sync_scan(record, model_revision,
                       tokenizer_revision, sync_mode,
                       num_rollout_workers, num_shards,
                       weight_bytes, max_staleness,
                       initial_version, tolerance):
    violations = []
    missing = []
    stats = {
        "sync_mode": sync_mode,
        "num_rollout_workers": num_rollout_workers,
        "num_shards": num_shards,
        "weight_bytes": weight_bytes,
        "max_staleness": max_staleness,
        "initial_version": initial_version,
        "syncs": 0,
        "shard_records": 0,
        "trajectories": 0,
        "admitted_trajectories": 0,
        "dropped_trajectories": 0,
        "final_worker_versions":
            [initial_version] * num_rollout_workers,
        "final_version": initial_version,
        "max_observed_staleness": 0,
        "mean_admitted_staleness": 0.0,
        "total_bytes_transferred": 0,
    }

    def violate(kind, reason, **fields):
        violations.append({"kind": kind, "reason": reason,
                           **fields})

    def miss(text):
        if text not in missing:
            missing.append(text)

    def is_int(value):
        return isinstance(value, int) \
            and not isinstance(value, bool)

    if not isinstance(record, dict):
        violate("malformed_record",
                "rollout weight sync record is not a "
                "dict, so nothing in it can be "
                "recomputed",
                record_type=type(record).__name__)
        return violations, missing, stats

    for field, wanted in (
            ("model_revision", model_revision),
            ("tokenizer_revision", tokenizer_revision),
            ("sync_mode", sync_mode),
            ("num_rollout_workers", num_rollout_workers),
            ("num_shards", num_shards),
            ("weight_bytes", weight_bytes),
            ("max_staleness", max_staleness),
            ("initial_version", initial_version)):
        if field not in record:
            miss(f"record does not state {field}")
        elif record[field] != wanted \
                or isinstance(record[field], bool):
            violate(f"{field}_mismatch",
                    f"record states {field} "
                    f"{record[field]!r}, not the stated "
                    f"{wanted!r}",
                    field=field,
                    expected=repr(wanted),
                    actual=repr(record[field]))
    for field in ("syncs", "trajectories", "sync_count",
                  "final_worker_versions",
                  "admitted_trajectories",
                  "dropped_trajectories",
                  "max_observed_staleness",
                  "mean_admitted_staleness",
                  "total_bytes_transferred"):
        if field not in record:
            miss(f"record does not state {field}")

    syncs = record.get("syncs")
    if syncs is not None and not isinstance(syncs, list):
        violate("malformed_record",
                "syncs is not a list, so the sync order "
                "is not stated",
                syncs_type=type(syncs).__name__)
        syncs = None
    if isinstance(syncs, list) and not syncs:
        miss("record states no syncs, so no weight "
             "movement is evidenced")
        syncs = None
    trajectories = record.get("trajectories")
    if trajectories is not None \
            and not isinstance(trajectories, list):
        violate("malformed_record",
                "trajectories is not a list, so the "
                "rollout work is not stated",
                trajectories_type=
                type(trajectories).__name__)
        trajectories = None
    if isinstance(trajectories, list) \
            and not trajectories:
        miss("record states no trajectories, so no "
             "rollout work is evidenced")
        trajectories = None

    # Parsed sync facts the trajectory checks and the
    # summaries recompute from. A sync that cannot be
    # read in full sets syncs_complete False, which
    # suppresses the checks that would otherwise turn
    # thin evidence into a second, misleading failure.
    parsed_syncs = []
    syncs_complete = syncs is not None
    if syncs is not None:
        stats["syncs"] = len(syncs)
        seen_sync_ids = set()
        previous = None
        for index, sync in enumerate(syncs):
            if not isinstance(sync, dict):
                syncs_complete = False
                violate("malformed_sync",
                        "a sync is not a dict, so its "
                        "versions and times cannot be "
                        "recomputed",
                        sync_index=index)
                continue
            fields = ("sync_id", "from_version",
                      "to_version", "trainer_checksum",
                      "trainer_shard_checksums",
                      "started_at", "completed_at",
                      "shards", "workers")
            absent = [field for field in fields
                      if field not in sync]
            for field in absent:
                syncs_complete = False
                miss(f"sync {index} does not state "
                     f"{field}")
            if absent:
                # Keep the chain readable for the next
                # sync when this one states its target
                # version and completion, so thin
                # evidence here does not manufacture a
                # chain break there.
                if is_int(sync.get("to_version")) \
                        and _pipeline_number_ok(
                            sync.get("completed_at")):
                    previous = {
                        "to_version":
                            sync["to_version"],
                        "completed_at": float(
                            sync["completed_at"]),
                    }
                continue
            sync_id = sync["sync_id"]
            if not _is_token(sync_id):
                syncs_complete = False
                violate("malformed_sync",
                        "a sync states an id that "
                        "cannot be read",
                        sync_index=index,
                        sync_id=repr(sync_id))
                continue
            if repr(sync_id) in seen_sync_ids:
                violate("duplicate_sync",
                        "the same sync id is stated "
                        "twice, so the weight movement "
                        "cannot be tied to one sync",
                        sync_id=repr(sync_id))
            seen_sync_ids.add(repr(sync_id))
            from_version = sync["from_version"]
            to_version = sync["to_version"]
            started = sync["started_at"]
            completed = sync["completed_at"]
            if not is_int(from_version) \
                    or not is_int(to_version) \
                    or from_version < 0 or to_version < 0 \
                    or not _pipeline_number_ok(started) \
                    or not _pipeline_number_ok(completed) \
                    or started < 0 \
                    or completed <= started \
                    or not _is_token(
                        sync["trainer_checksum"]):
                syncs_complete = False
                violate("malformed_sync",
                        "a sync states versions, times, "
                        "or a trainer checksum that "
                        "cannot be read",
                        sync_index=index,
                        from_version=repr(from_version),
                        to_version=repr(to_version),
                        started_at=repr(started),
                        completed_at=repr(completed))
                continue
            if to_version <= from_version:
                violate("version_not_increasing",
                        "a sync moves workers to a "
                        "version no newer than the one "
                        "they already had, so the sync "
                        "states progress it did not make",
                        sync_id=repr(sync_id),
                        from_version=from_version,
                        to_version=to_version)
            if previous is None:
                if from_version != initial_version:
                    violate("version_chain_break",
                            "the first sync does not "
                            "start from the stated "
                            "initial version, so the "
                            "workers held weights the "
                            "record never accounts for",
                            sync_id=repr(sync_id),
                            expected=initial_version,
                            actual=from_version)
            else:
                if from_version != previous["to_version"]:
                    violate("version_chain_break",
                            "a sync does not start from "
                            "the version the previous "
                            "sync applied, so a version "
                            "was skipped or replayed",
                            sync_id=repr(sync_id),
                            expected=
                            previous["to_version"],
                            actual=from_version)
                if float(started) + tolerance \
                        < previous["completed_at"]:
                    violate("sync_overlap",
                            "a sync starts before the "
                            "previous sync completed, so "
                            "two weight versions are in "
                            "flight at once and a worker "
                            "can apply them out of order",
                            sync_id=repr(sync_id),
                            started_at=float(started),
                            previous_completed_at=
                            previous["completed_at"])
            trainer_shards = \
                sync["trainer_shard_checksums"]
            if not isinstance(trainer_shards, list) \
                    or len(trainer_shards) != num_shards \
                    or not all(_is_token(value)
                               for value
                               in trainer_shards):
                syncs_complete = False
                violate("shard_checksum_count",
                        "a sync does not state one "
                        "trainer checksum per shard, so "
                        "received shards cannot be "
                        "checked against the trainer",
                        sync_id=repr(sync_id),
                        expected=num_shards,
                        actual=repr(trainer_shards))
                trainer_shards = None

            shard_entries = sync["shards"]
            worker_entries = sync["workers"]
            if not isinstance(shard_entries, list) \
                    or not isinstance(worker_entries,
                                      list):
                syncs_complete = False
                violate("malformed_sync",
                        "a sync states shards or "
                        "workers that are not lists, so "
                        "delivery cannot be recomputed",
                        sync_id=repr(sync_id))
                continue
            stats["shard_records"] += len(shard_entries)

            received = {}
            shard_bytes = {}
            shards_readable = True
            for shard_index, entry in enumerate(
                    shard_entries):
                if not isinstance(entry, dict):
                    shards_readable = False
                    syncs_complete = False
                    violate("malformed_shard",
                            "a shard record is not a "
                            "dict, so its delivery "
                            "cannot be recomputed",
                            sync_id=repr(sync_id),
                            shard_index=shard_index)
                    continue
                absent = [field for field in
                          ("worker", "shard", "bytes",
                           "checksum", "received_at")
                          if field not in entry]
                for field in absent:
                    shards_readable = False
                    syncs_complete = False
                    miss(f"sync {index} shard "
                         f"{shard_index} does not state "
                         f"{field}")
                if absent:
                    continue
                worker = entry["worker"]
                shard = entry["shard"]
                size = entry["bytes"]
                arrived = entry["received_at"]
                if not is_int(worker) \
                        or not is_int(shard) \
                        or not is_int(size) or size <= 0 \
                        or not _is_token(
                            entry["checksum"]) \
                        or not _pipeline_number_ok(
                            arrived) or arrived < 0:
                    shards_readable = False
                    syncs_complete = False
                    violate("malformed_shard",
                            "a shard record states a "
                            "worker, shard, byte count, "
                            "checksum, or arrival time "
                            "that cannot be read",
                            sync_id=repr(sync_id),
                            shard_index=shard_index,
                            worker=repr(worker),
                            shard=repr(shard),
                            bytes=repr(size))
                    continue
                if not 0 <= worker < num_rollout_workers \
                        or not 0 <= shard < num_shards:
                    violate("extra_shard",
                            "a shard record names a "
                            "worker or shard outside the "
                            "stated geometry, so weights "
                            "went somewhere the record "
                            "does not state",
                            sync_id=repr(sync_id),
                            worker=worker, shard=shard)
                    continue
                if (worker, shard) in received:
                    violate("duplicate_shard",
                            "the same worker and shard "
                            "is stated twice in one "
                            "sync, so delivery cannot be "
                            "tied to one transfer",
                            sync_id=repr(sync_id),
                            worker=worker, shard=shard)
                    continue
                received[(worker, shard)] = entry
                if trainer_shards is not None and \
                        entry["checksum"] \
                        != trainer_shards[shard]:
                    violate("shard_checksum_mismatch",
                            "a received shard checksum "
                            "does not match the trainer "
                            "checksum for that shard, so "
                            "the worker holds different "
                            "weights than the trainer "
                            "sent",
                            sync_id=repr(sync_id),
                            worker=worker, shard=shard,
                            expected=repr(
                                trainer_shards[shard]),
                            actual=repr(
                                entry["checksum"]))
                if shard in shard_bytes and \
                        shard_bytes[shard] != size:
                    violate("shard_bytes_inconsistent",
                            "the same shard index "
                            "states different byte counts "
                            "on different workers, so "
                            "the workers did not receive "
                            "the same weights",
                            sync_id=repr(sync_id),
                            worker=worker, shard=shard,
                            expected=shard_bytes[shard],
                            actual=size)
                else:
                    shard_bytes.setdefault(shard, size)
                if float(arrived) + tolerance \
                        < float(started):
                    violate("shard_before_sync",
                            "a shard arrives before its "
                            "sync starts, so it belongs "
                            "to an earlier movement the "
                            "record does not state",
                            sync_id=repr(sync_id),
                            worker=worker, shard=shard,
                            received_at=float(arrived),
                            started_at=float(started))
            if shards_readable:
                for worker in range(num_rollout_workers):
                    held = [shard for shard
                            in range(num_shards)
                            if (worker, shard) in received]
                    for shard in range(num_shards):
                        if (worker, shard) not in received:
                            violate("missing_shard",
                                    "a worker never "
                                    "receives a shard in "
                                    "a sync, so applying "
                                    "it leaves that shard "
                                    "at the old version",
                                    sync_id=repr(sync_id),
                                    worker=worker,
                                    shard=shard)
                    if len(held) == num_shards:
                        total = sum(
                            received[(worker, shard)]
                            ["bytes"]
                            for shard in held)
                        if total != weight_bytes:
                            violate(
                                "shard_bytes_mismatch",
                                "the shards a worker "
                                "received do not sum "
                                "to the stated weight "
                                "bytes, so the worker "
                                "holds a partial or "
                                "padded model",
                                sync_id=repr(sync_id),
                                worker=worker,
                                expected=weight_bytes,
                                actual=total)

            applied = {}
            workers_readable = True
            for worker_index, entry in enumerate(
                    worker_entries):
                if not isinstance(entry, dict):
                    workers_readable = False
                    syncs_complete = False
                    violate("malformed_worker",
                            "a worker record is not a "
                            "dict, so its apply cannot "
                            "be recomputed",
                            sync_id=repr(sync_id),
                            worker_index=worker_index)
                    continue
                absent = [field for field in
                          ("worker", "applied_version",
                           "applied_at", "checksum")
                          if field not in entry]
                for field in absent:
                    workers_readable = False
                    syncs_complete = False
                    miss(f"sync {index} worker "
                         f"{worker_index} does not "
                         f"state {field}")
                if absent:
                    continue
                worker = entry["worker"]
                version = entry["applied_version"]
                applied_at = entry["applied_at"]
                if not is_int(worker) \
                        or not is_int(version) \
                        or version < 0 \
                        or not _pipeline_number_ok(
                            applied_at) \
                        or applied_at < 0 \
                        or not _is_token(
                            entry["checksum"]):
                    workers_readable = False
                    syncs_complete = False
                    violate("malformed_worker",
                            "a worker record states a "
                            "worker, version, apply "
                            "time, or checksum that "
                            "cannot be read",
                            sync_id=repr(sync_id),
                            worker_index=worker_index,
                            worker=repr(worker),
                            applied_version=repr(version))
                    continue
                if not 0 <= worker < num_rollout_workers:
                    violate("extra_worker",
                            "a worker record names a "
                            "worker outside the stated "
                            "fleet",
                            sync_id=repr(sync_id),
                            worker=worker)
                    continue
                if worker in applied:
                    violate("duplicate_worker",
                            "the same worker applies "
                            "one sync twice in the "
                            "record",
                            sync_id=repr(sync_id),
                            worker=worker)
                    continue
                applied[worker] = entry
                if version != to_version:
                    violate("partial_apply",
                            "a worker states an applied "
                            "version other than the "
                            "sync target, so it keeps "
                            "generating with older "
                            "weights while the fleet "
                            "summary claims it moved",
                            sync_id=repr(sync_id),
                            worker=worker,
                            expected=to_version,
                            actual=version)
                if entry["checksum"] \
                        != sync["trainer_checksum"]:
                    violate("worker_checksum_mismatch",
                            "a worker checksum after "
                            "applying does not match "
                            "the trainer checksum, so "
                            "the applied weights are not "
                            "the weights the trainer "
                            "sent",
                            sync_id=repr(sync_id),
                            worker=worker,
                            expected=repr(
                                sync["trainer_checksum"]),
                            actual=repr(
                                entry["checksum"]))
                if float(applied_at) + tolerance \
                        < float(started) \
                        or float(applied_at) \
                        > float(completed) + tolerance:
                    violate("apply_outside_sync",
                            "a worker applies a sync "
                            "outside the sync window, "
                            "so generation around it "
                            "cannot be pinned to a "
                            "version",
                            sync_id=repr(sync_id),
                            worker=worker,
                            applied_at=float(applied_at),
                            started_at=float(started),
                            completed_at=float(completed))
                arrivals = [
                    float(received[(worker, shard)]
                          ["received_at"])
                    for shard in range(num_shards)
                    if (worker, shard) in received]
                if len(arrivals) == num_shards and \
                        float(applied_at) + tolerance \
                        < max(arrivals):
                    violate("apply_before_shards_complete",
                            "a worker applies a sync "
                            "before its last shard "
                            "arrived, so it generates "
                            "with a mix of the old and "
                            "new versions",
                            sync_id=repr(sync_id),
                            worker=worker,
                            applied_at=float(applied_at),
                            last_shard_at=max(arrivals))
            if workers_readable:
                for worker in range(num_rollout_workers):
                    if worker not in applied:
                        violate("missing_worker",
                                "a worker never applies "
                                "a sync in the record, "
                                "so it keeps generating "
                                "with the old version",
                                sync_id=repr(sync_id),
                                worker=worker)
                if len(applied) == num_rollout_workers:
                    last_apply = max(
                        float(entry["applied_at"])
                        for entry in applied.values())
                    if abs(float(completed)
                           - last_apply) > tolerance:
                        violate("completed_at_mismatch",
                                "the stated sync "
                                "completion is not the "
                                "last worker apply, so "
                                "the window generation "
                                "must avoid is misstated",
                                sync_id=repr(sync_id),
                                expected=last_apply,
                                actual=float(completed))
            parsed = {
                "sync_id": sync_id,
                "from_version": from_version,
                "to_version": to_version,
                "started_at": float(started),
                "completed_at": float(completed),
                "applied": applied,
            }
            parsed_syncs.append(parsed)
            previous = parsed

    if syncs is not None:
        stats["total_bytes_transferred"] = \
            len(syncs) * num_rollout_workers \
            * weight_bytes
    if syncs_complete and parsed_syncs:
        final_versions = []
        for worker in range(num_rollout_workers):
            version = initial_version
            for parsed in parsed_syncs:
                entry = parsed["applied"].get(worker)
                if entry is not None:
                    version = entry["applied_version"]
            final_versions.append(version)
        stats["final_worker_versions"] = final_versions
        stats["final_version"] = \
            parsed_syncs[-1]["to_version"]

    parsed_trajectories = []
    trajectories_complete = trajectories is not None
    if trajectories is not None:
        stats["trajectories"] = len(trajectories)
        seen_ids = set()
        for index, entry in enumerate(trajectories):
            if not isinstance(entry, dict):
                trajectories_complete = False
                violate("malformed_trajectory",
                        "a trajectory is not a dict, "
                        "so its policy version cannot "
                        "be recomputed",
                        trajectory_index=index)
                continue
            fields = ("trajectory_id", "worker",
                      "policy_version", "started_at",
                      "finished_at",
                      "trainer_step_at_admission",
                      "admitted")
            absent = [field for field in fields
                      if field not in entry]
            for field in absent:
                trajectories_complete = False
                miss(f"trajectory {index} does not "
                     f"state {field}")
            if absent:
                continue
            traj_id = entry["trajectory_id"]
            worker = entry["worker"]
            policy = entry["policy_version"]
            started = entry["started_at"]
            finished = entry["finished_at"]
            step = entry["trainer_step_at_admission"]
            admitted = entry["admitted"]
            if not _is_token(traj_id) \
                    or not is_int(worker) \
                    or not is_int(policy) or policy < 0 \
                    or not _pipeline_number_ok(started) \
                    or not _pipeline_number_ok(finished) \
                    or started < 0 \
                    or finished < started \
                    or not is_int(step) or step < 0 \
                    or not isinstance(admitted, bool):
                trajectories_complete = False
                violate("malformed_trajectory",
                        "a trajectory states an id, "
                        "worker, policy version, "
                        "times, trainer step, or "
                        "admitted flag that cannot be "
                        "read",
                        trajectory_index=index,
                        trajectory_id=repr(traj_id),
                        worker=repr(worker),
                        policy_version=repr(policy),
                        started_at=repr(started),
                        finished_at=repr(finished),
                        admitted=repr(admitted))
                continue
            if repr(traj_id) in seen_ids:
                violate("duplicate_trajectory",
                        "the same trajectory id is "
                        "stated twice, so its work "
                        "can be admitted twice",
                        trajectory_id=repr(traj_id))
            seen_ids.add(repr(traj_id))
            if not 0 <= worker < num_rollout_workers:
                violate("extra_worker",
                        "a trajectory names a worker "
                        "outside the stated fleet",
                        trajectory_id=repr(traj_id),
                        worker=worker)
                continue
            staleness = step - policy
            if staleness < 0:
                violate("future_policy",
                        "a trajectory states a policy "
                        "version newer than the "
                        "trainer step at admission, "
                        "so it claims weights that did "
                        "not exist yet",
                        trajectory_id=repr(traj_id),
                        worker=worker,
                        policy_version=policy,
                        trainer_step_at_admission=step)
            elif admitted and staleness > max_staleness:
                violate("admitted_stale",
                        "a trajectory is admitted "
                        "past the stated staleness "
                        "bound, so the update is off "
                        "policy by more than the run "
                        "admits",
                        trajectory_id=repr(traj_id),
                        worker=worker,
                        policy_version=policy,
                        trainer_step_at_admission=step,
                        staleness=staleness,
                        max_staleness=max_staleness)
            elif not admitted \
                    and staleness <= max_staleness:
                violate("dropped_fresh",
                        "a trajectory inside the "
                        "staleness bound is dropped, "
                        "so usable rollout work is "
                        "discarded while the summary "
                        "can count it admitted",
                        trajectory_id=repr(traj_id),
                        worker=worker,
                        policy_version=policy,
                        trainer_step_at_admission=step,
                        staleness=staleness,
                        max_staleness=max_staleness)
            if syncs_complete:
                active = initial_version
                for parsed in parsed_syncs:
                    entry_applied = \
                        parsed["applied"].get(worker)
                    if entry_applied is not None and \
                            float(entry_applied
                                  ["applied_at"]) \
                            <= float(started) + tolerance:
                        active = parsed["to_version"]
                if policy != active:
                    violate("policy_version_not_active",
                            "a trajectory states a "
                            "policy version its worker "
                            "had not applied when the "
                            "trajectory started, so "
                            "its tokens are scored "
                            "against a policy that did "
                            "not produce them",
                            trajectory_id=repr(traj_id),
                            worker=worker,
                            expected=active,
                            actual=policy,
                            started_at=float(started))
                if sync_mode == "barrier":
                    for parsed in parsed_syncs:
                        if float(started) \
                                < parsed["completed_at"] \
                                - tolerance \
                                and float(finished) \
                                > parsed["started_at"] \
                                + tolerance:
                            violate(
                                "generation_during_sync",
                                "a trajectory "
                                "overlaps a barrier "
                                "sync window, so "
                                "generation ran while "
                                "weights were being "
                                "replaced",
                                trajectory_id=
                                repr(traj_id),
                                worker=worker,
                                sync_id=repr(
                                    parsed["sync_id"]),
                                started_at=float(started),
                                finished_at=
                                float(finished))
            parsed_trajectories.append({
                "trajectory_id": traj_id,
                "worker": worker,
                "policy_version": policy,
                "staleness": staleness,
                "admitted": admitted,
            })

    if trajectories_complete and parsed_trajectories:
        admitted_rows = [row for row
                         in parsed_trajectories
                         if row["admitted"]]
        stats["admitted_trajectories"] = \
            len(admitted_rows)
        stats["dropped_trajectories"] = \
            len(parsed_trajectories) - len(admitted_rows)
        if admitted_rows:
            stats["max_observed_staleness"] = max(
                row["staleness"] for row in admitted_rows)
            stats["mean_admitted_staleness"] = sum(
                row["staleness"]
                for row in admitted_rows) \
                / len(admitted_rows)

    # Summaries recompute from the readable record, so a
    # summary that hides a stale worker or stale admitted
    # work fails beside the recomputed numbers. A summary
    # whose inputs are thin evidence is not judged, so an
    # unknown stays unknown instead of failing twice.
    def check_summary(field, wanted, kind, exact=True):
        if field not in record:
            return
        actual = record[field]
        if exact:
            matches = is_int(actual) and actual == wanted
        else:
            matches = _pipeline_number_ok(actual) \
                and abs(float(actual) - wanted) \
                <= tolerance
        if not matches:
            violate(kind,
                    f"stated {field} does not "
                    "recompute from the stated syncs "
                    "and trajectories",
                    field=field,
                    actual=repr(actual),
                    expected=wanted)

    if syncs is not None:
        check_summary("sync_count", len(syncs),
                      "sync_count_mismatch")
        check_summary("total_bytes_transferred",
                      stats["total_bytes_transferred"],
                      "total_bytes_mismatch")
    if syncs_complete and parsed_syncs \
            and "final_worker_versions" in record:
        stated = record["final_worker_versions"]
        wanted = stats["final_worker_versions"]
        if not isinstance(stated, (list, tuple)) \
                or len(stated) != num_rollout_workers \
                or any(not is_int(value)
                       or value != want
                       for value, want
                       in zip(stated, wanted)):
            violate("final_versions_mismatch",
                    "stated final_worker_versions "
                    "does not recompute from the "
                    "worker applies, so a worker left "
                    "on an old version is hidden",
                    field="final_worker_versions",
                    actual=repr(stated),
                    expected=list(wanted))
    if trajectories_complete and parsed_trajectories:
        check_summary("admitted_trajectories",
                      stats["admitted_trajectories"],
                      "admitted_count_mismatch")
        check_summary("dropped_trajectories",
                      stats["dropped_trajectories"],
                      "dropped_count_mismatch")
        check_summary("max_observed_staleness",
                      stats["max_observed_staleness"],
                      "max_staleness_mismatch")
        check_summary("mean_admitted_staleness",
                      stats["mean_admitted_staleness"],
                      "mean_staleness_mismatch",
                      exact=False)
    return violations, missing, stats


def _rollout_sync_verdict(record, model_revision,
                          tokenizer_revision, sync_mode,
                          num_rollout_workers, num_shards,
                          weight_bytes, max_staleness,
                          initial_version, tolerance):
    _validate_rollout_sync_args(
        model_revision, tokenizer_revision, sync_mode,
        num_rollout_workers, num_shards, weight_bytes,
        max_staleness, initial_version, tolerance)
    violations, missing, stats = _rollout_sync_scan(
        record, model_revision, tokenizer_revision,
        sync_mode, num_rollout_workers, num_shards,
        weight_bytes, max_staleness, initial_version,
        tolerance)
    if violations:
        verdict = "fail"
    elif missing:
        verdict = "unknown"
    else:
        verdict = "pass"
    stats = {**stats,
             "violations": len(violations),
             "missing_evidence": list(missing)}
    return verdict, violations, missing, stats


def verify_rollout_weight_sync(record, model_revision,
                               tokenizer_revision,
                               sync_mode,
                               num_rollout_workers,
                               num_shards, weight_bytes,
                               max_staleness,
                               initial_version,
                               tolerance=1e-6):
    """Verify a rollout weight sync record, naming every
    violation found.

    Returns a dict with ``verdict`` (``"pass"``,
    ``"fail"``, or ``"unknown"`` on thin evidence),
    ``violations`` (one entry per broken rule, with the
    sync, worker, shard, or trajectory named),
    ``missing_evidence`` (what the record does not
    state, which is why an unknown is not a pass), and
    ``stats``. The record states the model and tokenizer
    revisions, the sync mode (``"barrier"`` or
    ``"async_pinned"``), the rollout worker and shard
    counts, the weight bytes per worker, the maximum
    staleness, the initial version, the syncs with their
    shard deliveries and worker applies, the
    trajectories, and the summaries. Syncs must chain
    from the initial version to strictly newer versions,
    every worker must receive every shard with the
    trainer checksum and apply only after its last shard
    arrived, a trajectory must state the version its
    worker had applied when it started, admission must
    match the staleness bound exactly, and the summaries
    must recompute. Bad arguments (an unknown mode, no
    workers or shards, a negative staleness bound) raise
    ValueError instead of stating nothing."""
    verdict, violations, missing, stats = \
        _rollout_sync_verdict(
            record, model_revision, tokenizer_revision,
            sync_mode, num_rollout_workers, num_shards,
            weight_bytes, max_staleness, initial_version,
            tolerance)
    return {"verdict": verdict,
            "violations": violations,
            "missing_evidence": missing,
            "stats": stats}


def rollout_weight_sync_ok(record, model_revision,
                           tokenizer_revision, sync_mode,
                           num_rollout_workers,
                           num_shards, weight_bytes,
                           max_staleness, initial_version,
                           tolerance=1e-6):
    """Predicate form: (True, None) only when the record
    passes with full evidence. A fail returns (False,
    counterexample) carrying every violation; an unknown
    on thin evidence also returns False, with the
    missing evidence named, because a contract that
    passes on no evidence proves nothing. Use
    ``verify_rollout_weight_sync`` when pass, fail, and
    unknown must stay distinct."""
    verdict, violations, missing, stats = \
        _rollout_sync_verdict(
            record, model_revision, tokenizer_revision,
            sync_mode, num_rollout_workers, num_shards,
            weight_bytes, max_staleness, initial_version,
            tolerance)
    if verdict == "pass":
        return True, None
    if verdict == "fail":
        first = violations[0]
        return False, {
            **first,
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    return False, {
        "reason": "rollout weight sync: insufficient "
                  "evidence to settle the statement "
                  "(unknown, not a pass)",
        "kind": "insufficient_evidence",
        "missing_evidence": missing,
        "violations": [],
    }


def rollout_weight_sync_stats(record, model_revision,
                              tokenizer_revision,
                              sync_mode,
                              num_rollout_workers,
                              num_shards, weight_bytes,
                              max_staleness,
                              initial_version,
                              tolerance=1e-6):
    """Rollout weight sync arithmetic over a record,
    without a verdict: sync, shard record, and
    trajectory counts, admitted and dropped counts,
    final version per worker, largest and mean admitted
    staleness, total bytes transferred, and the
    violation and missing evidence counts. Raises
    ValueError for bad arguments; use
    ``verify_rollout_weight_sync`` for the named
    violations."""
    _, _, _, stats = _rollout_sync_verdict(
        record, model_revision, tokenizer_revision,
        sync_mode, num_rollout_workers, num_shards,
        weight_bytes, max_staleness, initial_version,
        tolerance)
    return stats


def rollout_weight_sync_contract(model_revision,
                                 tokenizer_revision,
                                 sync_mode,
                                 num_rollout_workers,
                                 num_shards, weight_bytes,
                                 max_staleness,
                                 initial_version,
                                 tolerance=1e-6,
                                 name="rollout_weight_sync"):
    """Contract for fn(spec, ...) -> weight sync record,
    where the output record must pass the rollout weight
    sync statement with full evidence; an unknown on
    thin evidence fails the contract, since check()
    passing on no evidence would prove nothing. The
    statement is snapshotted when the contract is built,
    so later mutation cannot rewrite it, and a
    self-contradicting statement raises ValueError there
    instead of failing every check later. The input must
    be a dict stating a positive worker count and shard
    count; that precondition is what lets check() shrink
    a counterexample without shrinking it into a
    malformed input that fails for the wrong reason."""
    _validate_rollout_sync_args(
        model_revision, tokenizer_revision, sync_mode,
        num_rollout_workers, num_shards, weight_bytes,
        max_staleness, initial_version, tolerance)
    snapshot = copy.deepcopy(
        (model_revision, tokenizer_revision, sync_mode,
         num_rollout_workers, num_shards, weight_bytes,
         max_staleness, initial_version, tolerance))

    def requires(spec, *rest):
        return isinstance(spec, dict) \
            and isinstance(
                spec.get("num_rollout_workers"), int) \
            and not isinstance(
                spec.get("num_rollout_workers"), bool) \
            and spec["num_rollout_workers"] >= 1 \
            and isinstance(spec.get("num_shards"), int) \
            and not isinstance(spec.get("num_shards"),
                               bool) \
            and spec["num_shards"] >= 1

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, dict):
            return False
        ok, _ = rollout_weight_sync_ok(result, *snapshot)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_rollout_weight_sync(record, model_revision,
                              tokenizer_revision,
                              sync_mode,
                              num_rollout_workers,
                              num_shards, weight_bytes,
                              max_staleness,
                              initial_version,
                              tolerance=1e-6):
    """Exact rollout weight sync check over a record you
    already have. Verdict TESTED is a pass with full
    evidence over these syncs and trajectories, FAILED
    names every violation in the counterexample, and
    UNKNOWN means the record states too little to settle
    the statement (no revision, mode, worker or shard
    count, weight bytes, staleness bound, initial
    version, syncs, trajectories, or summaries, a sync,
    shard, worker, or trajectory without its fields),
    with the missing evidence named instead of a pass
    dressed as proof."""
    verdict, violations, missing, stats = \
        _rollout_sync_verdict(
            record, model_revision, tokenizer_revision,
            sync_mode, num_rollout_workers, num_shards,
            weight_bytes, max_staleness, initial_version,
            tolerance)
    report = Report(
        function="check_rollout_weight_sync",
        verdict={"pass": Verdict.TESTED,
                 "fail": Verdict.FAILED,
                 "unknown": Verdict.UNKNOWN}[verdict],
        cases_run=stats["shard_records"]
        + stats["trajectories"])
    if verdict == "fail":
        report.counterexample = {
            **violations[0],
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    elif verdict == "unknown":
        report.counterexample = {
            "reason": "rollout weight sync: "
                      "insufficient evidence to settle "
                      "the statement (unknown, not a "
                      "pass)",
            "kind": "insufficient_evidence",
            "missing_evidence": missing,
        }
    report.notes.append(
        "exact over the record given, under the stated "
        "barrier or async pinned sync policy with exact "
        "staleness admission; whether the stated "
        "checksums are the checksums of the tensors that "
        "really moved, whether a worker really generated "
        "with the version it states, and whether the "
        "trainer really admitted the trajectories it "
        "states are outside what these numbers can "
        "settle, and later syncs are not covered")
    report.notes.append(
        f"rollout weight sync: mode={stats['sync_mode']} "
        f"workers={stats['num_rollout_workers']} "
        f"shards={stats['num_shards']} "
        f"syncs={stats['syncs']} "
        f"trajectories={stats['trajectories']} "
        f"admitted={stats['admitted_trajectories']} "
        f"dropped={stats['dropped_trajectories']} "
        f"final_version={stats['final_version']} "
        f"max_staleness="
        f"{stats['max_observed_staleness']} "
        f"violations={stats['violations']}")
    return report


# Gradient accumulation window contracts.
#
# Gradient accumulation runs several microbatches before
# one optimizer step, so the effective batch is larger
# than the batch that fits in memory. The arithmetic
# around it breaks quietly in ways a loss curve does not
# announce. Dividing each microbatch loss by the full
# accumulation count when the last window of an epoch
# holds fewer microbatches shrinks that step by exactly
# the missing fraction. Averaging microbatch means when
# microbatches carry different numbers of valid tokens
# (padding and masking make that the normal case) gives
# a short sequence the same vote as a long one, so the
# gradient is the gradient of a different objective
# than the token mean the run claims. Stepping the
# optimizer or the learning rate schedule per microbatch
# instead of per window multiplies the step count and
# walks the schedule ahead of the data. Clipping per
# microbatch instead of once on the accumulated gradient
# changes the direction, not just the length. Forgetting
# to zero gradients between windows carries the previous
# window into the next step. Each of those states a
# training run that did not happen, and every later
# comparison against that run inherits the error.
#
# The record is one accumulation run stating the model
# and tokenizer revisions, the normalization mode, the
# accumulation steps per window, the sequences per
# microbatch, the maximum sequence length, the base
# learning rate, the warmup steps, the maximum gradient
# norm, the initial optimizer step, the windows, and
# the summaries. Two normalization policies are stated
# exactly so they can be recomputed. Under "token_mean"
# a microbatch weight is its valid tokens over the
# window valid tokens, so the window loss is the token
# mean over the whole window however the tokens split
# across microbatches. Under "microbatch_mean" a
# microbatch weight is one over the microbatches in its
# window, so each microbatch mean votes equally. In
# both modes the denominator is the window that ran,
# never the stated accumulation count: a partial final
# window scales by its own microbatches and tokens, and
# a partial window anywhere but last is a violation,
# because a short window mid run is a dropped
# microbatch wearing a schedule. Gradients are zeroed
# before the first microbatch of a window and after the
# previous optimizer step, clipping runs once on the
# accumulated gradient after the last microbatch, with
# coefficient min(1, max norm over the stated norm),
# and the optimizer steps exactly once per window after
# clipping, at the learning rate the linear warmup
# schedule states for that optimizer step: base rate
# times min(1, (step + 1) over warmup steps), or the
# base rate when no warmup is stated. Microbatch and
# window ids and optimizer steps run consecutively from
# the stated initial step, microbatch intervals do not
# overlap, and the summaries (window and microbatch
# counts, optimizer steps, total valid tokens and
# sequences, partial windows, token mean loss over the
# run, final optimizer step, and effective batch
# sequences for a full window) recompute from the
# record. Loss normalization by sequence count with
# variable sequences per microbatch, gradient
# accumulation across data parallel ranks, and learning
# rate schedules past linear warmup are different
# policies and need a different contract; this one
# states the two modes above and checks a record
# against them.
#
# Verdicts name the evidence honestly. A record that
# breaks a stated rule is a violation, and every
# violation found is named, not just the first. Missing
# evidence (no revision, mode, accumulation count,
# geometry, learning rate, warmup, gradient norm bound,
# initial step, windows, or summaries, a window without
# its microbatches, zeroing, clipping, step, or rate, a
# microbatch without its tokens, loss, weight, or times)
# is unknown, not a pass. Malformed records (a window or
# microbatch id out of sequence, a bool where a count
# belongs, a negative loss or norm, a microbatch ending
# at or before it starts) fail, because a record that
# cannot be read is not thin evidence, it is wrong.
# Whether the stated loss sums came from the stated
# tokens, whether the gradients really accumulated
# without an early step, and whether the optimizer
# really stepped at the stated rate are outside what
# these numbers can settle; the report note says so.


def _validate_gradient_accumulation_args(
        model_revision, tokenizer_revision, normalization,
        accumulation_steps, sequences_per_microbatch,
        max_sequence_length, base_learning_rate,
        warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance):
    for label, value in (
            ("model_revision", model_revision),
            ("tokenizer_revision", tokenizer_revision)):
        if not _is_token(value):
            raise ValueError(
                f"{label} must be a non-empty string or "
                f"an int, got {value!r}; the record is "
                "pinned to it, so it has to name a "
                "revision")
    if normalization not in ("token_mean",
                             "microbatch_mean"):
        raise ValueError(
            "normalization must be 'token_mean' or "
            f"'microbatch_mean', got {normalization!r}; "
            "other loss normalizations are different "
            "policies and need a different contract")
    for label, value, floor in (
            ("accumulation_steps", accumulation_steps, 2),
            ("sequences_per_microbatch",
             sequences_per_microbatch, 1),
            ("max_sequence_length",
             max_sequence_length, 1),
            ("warmup_steps", warmup_steps, 0),
            ("initial_optimizer_step",
             initial_optimizer_step, 0)):
        if isinstance(value, bool) \
                or not isinstance(value, int) \
                or value < floor:
            raise ValueError(
                f"{label} must be an int of at least "
                f"{floor}, got {value!r}")
    for label, value in (
            ("base_learning_rate", base_learning_rate),
            ("max_grad_norm", max_grad_norm)):
        if not _pipeline_number_ok(value) or value <= 0:
            raise ValueError(
                f"{label} must be a positive finite "
                f"number, got {value!r}")
    if not _pipeline_number_ok(tolerance) \
            or tolerance < 0:
        raise ValueError(
            "tolerance must be a nonnegative finite "
            f"number, got {tolerance!r}")


def _gradient_accumulation_scan(
        record, model_revision, tokenizer_revision,
        normalization, accumulation_steps,
        sequences_per_microbatch, max_sequence_length,
        base_learning_rate, warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance):
    violations = []
    missing = []
    stats = {
        "normalization": normalization,
        "accumulation_steps": accumulation_steps,
        "windows": 0,
        "microbatches": 0,
        "optimizer_steps": 0,
        "total_valid_tokens": 0,
        "total_sequences": 0,
        "partial_windows": 0,
        "mean_loss": 0.0,
        "final_optimizer_step": initial_optimizer_step,
        "effective_batch_sequences":
            accumulation_steps
            * sequences_per_microbatch,
        "clipped_windows": 0,
        "max_grad_norm_before_clip": 0.0,
    }

    def violate(kind, reason, **fields):
        violations.append({"kind": kind, "reason": reason,
                           **fields})

    def miss(text):
        if text not in missing:
            missing.append(text)

    def is_int(value):
        return isinstance(value, int) \
            and not isinstance(value, bool)

    def close(actual, expected):
        return _pipeline_number_ok(actual) \
            and abs(float(actual) - float(expected)) \
            <= tolerance * max(1.0, abs(float(expected)))

    if not isinstance(record, dict):
        violate("malformed_record",
                "gradient accumulation record is not a "
                "dict, so nothing in it can be "
                "recomputed",
                record_type=type(record).__name__)
        return violations, missing, stats

    for field, wanted in (
            ("model_revision", model_revision),
            ("tokenizer_revision", tokenizer_revision),
            ("normalization", normalization),
            ("accumulation_steps", accumulation_steps),
            ("sequences_per_microbatch",
             sequences_per_microbatch),
            ("max_sequence_length", max_sequence_length),
            ("base_learning_rate", base_learning_rate),
            ("warmup_steps", warmup_steps),
            ("max_grad_norm", max_grad_norm),
            ("initial_optimizer_step",
             initial_optimizer_step)):
        if field not in record:
            miss(f"record does not state {field}")
        elif record[field] != wanted \
                or isinstance(record[field], bool):
            violate(f"{field}_mismatch",
                    f"record states {field} "
                    f"{record[field]!r}, not the stated "
                    f"{wanted!r}",
                    field=field,
                    expected=repr(wanted),
                    actual=repr(record[field]))
    for field in ("windows", "window_count",
                  "microbatch_count", "optimizer_steps",
                  "total_valid_tokens",
                  "total_sequences", "partial_windows",
                  "mean_loss", "final_optimizer_step",
                  "effective_batch_sequences"):
        if field not in record:
            miss(f"record does not state {field}")

    windows = record.get("windows")
    if windows is not None \
            and not isinstance(windows, list):
        violate("malformed_record",
                "windows is not a list, so the window "
                "order is not stated",
                windows_type=type(windows).__name__)
        windows = None
    if isinstance(windows, list) and not windows:
        miss("record states no windows, so no "
             "accumulation is evidenced")
        windows = None

    # Parsed window facts the summaries recompute from.
    # A window that cannot be read in full sets
    # windows_complete False, which suppresses the
    # summary checks that would otherwise turn thin
    # evidence into a second, misleading failure.
    windows_complete = windows is not None
    total_loss_sum = 0.0
    next_microbatch_id = 0
    previous_step_at = None
    previous_finish = None
    if windows is not None:
        stats["windows"] = len(windows)
        for index, window in enumerate(windows):
            if not isinstance(window, dict):
                windows_complete = False
                violate("malformed_window",
                        "a window is not a dict, so its "
                        "microbatches and step cannot "
                        "be recomputed",
                        window_index=index)
                continue
            fields = ("window_id", "optimizer_step",
                      "microbatches",
                      "gradient_zeroed_before",
                      "gradient_zeroed_at",
                      "grad_norm_before_clip",
                      "clip_coefficient",
                      "grad_norm_after_clip",
                      "clipped_at", "optimizer_stepped",
                      "optimizer_step_at",
                      "learning_rate",
                      "microbatch_count", "valid_tokens",
                      "weighted_loss", "partial")
            absent = [field for field in fields
                      if field not in window]
            for field in absent:
                windows_complete = False
                miss(f"window {index} does not state "
                     f"{field}")
            if absent:
                # Keep the microbatch sequence readable
                # for the next window, so thin evidence
                # here does not manufacture an id break
                # there.
                listed = window.get("microbatches")
                if isinstance(listed, list):
                    next_microbatch_id += len(listed)
                    stats["microbatches"] += len(listed)
                continue
            microbatches = window["microbatches"]
            if not isinstance(microbatches, list) \
                    or not microbatches:
                windows_complete = False
                violate("malformed_window",
                        "a window states no microbatch "
                        "list, so its accumulation "
                        "cannot be recomputed",
                        window_index=index)
                continue
            if not is_int(window["window_id"]) \
                    or window["window_id"] != index:
                violate("window_id_mismatch",
                        "a window id is not its place "
                        "in the run, so windows cannot "
                        "be tied to optimizer steps in "
                        "order",
                        window_index=index,
                        window_id=repr(
                            window["window_id"]))
            expected_step = initial_optimizer_step + index
            if not is_int(window["optimizer_step"]) \
                    or window["optimizer_step"] \
                    != expected_step:
                violate("optimizer_step_mismatch",
                        "a window states an optimizer "
                        "step that is not the next step "
                        "in sequence, so the step count "
                        "and the data disagree",
                        window_index=index,
                        expected=expected_step,
                        actual=repr(
                            window["optimizer_step"]))
            size = len(microbatches)
            stats["microbatches"] += size
            last = index == len(windows) - 1
            if size > accumulation_steps:
                violate("window_size_mismatch",
                        "a window holds more "
                        "microbatches than the stated "
                        "accumulation steps, so one "
                        "optimizer step covers more "
                        "data than the run states",
                        window_index=index, size=size,
                        accumulation_steps=
                        accumulation_steps)
            elif size < accumulation_steps and not last:
                violate("window_size_mismatch",
                        "a window before the last holds "
                        "fewer microbatches than the "
                        "stated accumulation steps, so "
                        "a microbatch was dropped or "
                        "the step ran early",
                        window_index=index, size=size,
                        accumulation_steps=
                        accumulation_steps)
            partial = size < accumulation_steps
            if partial:
                stats["partial_windows"] += 1
            if window["partial"] is not partial:
                violate("partial_flag_mismatch",
                        "a window states a partial flag "
                        "that disagrees with its "
                        "microbatch count against the "
                        "stated accumulation steps",
                        window_index=index, size=size,
                        partial=repr(window["partial"]))
            if window["microbatch_count"] != size \
                    or isinstance(
                        window["microbatch_count"], bool):
                violate(
                    "window_microbatch_count_mismatch",
                    "a window states a microbatch "
                    "count that is not the number of "
                    "microbatches it lists",
                    window_index=index, expected=size,
                    actual=repr(
                        window["microbatch_count"]))

            # Microbatches: parse first, judge second,
            # so the weights recompute from the whole
            # window rather than a prefix of it.
            parsed = []
            window_complete = True
            for position, entry in enumerate(
                    microbatches):
                if not isinstance(entry, dict):
                    window_complete = False
                    windows_complete = False
                    next_microbatch_id += 1
                    violate("malformed_microbatch",
                            "a microbatch is not a "
                            "dict, so its tokens and "
                            "loss cannot be recomputed",
                            window_index=index,
                            position=position)
                    continue
                entry_fields = (
                    "microbatch_id", "sequences",
                    "valid_tokens", "loss_sum",
                    "loss_mean", "weight",
                    "scaled_loss", "optimizer_stepped",
                    "clipped", "started_at",
                    "finished_at")
                entry_absent = [
                    field for field in entry_fields
                    if field not in entry]
                for field in entry_absent:
                    window_complete = False
                    windows_complete = False
                    miss(f"window {index} microbatch "
                         f"{position} does not state "
                         f"{field}")
                if entry_absent:
                    next_microbatch_id += 1
                    continue
                if not is_int(entry["microbatch_id"]) \
                        or entry["microbatch_id"] \
                        != next_microbatch_id:
                    violate("microbatch_id_mismatch",
                            "a microbatch id is not "
                            "the next id in sequence, "
                            "so a microbatch was "
                            "dropped, replayed, or "
                            "reordered",
                            window_index=index,
                            position=position,
                            expected=next_microbatch_id,
                            actual=repr(
                                entry["microbatch_id"]))
                next_microbatch_id += 1
                if entry["sequences"] \
                        != sequences_per_microbatch \
                        or isinstance(
                            entry["sequences"], bool):
                    violate("sequences_mismatch",
                            "a microbatch states a "
                            "sequence count other than "
                            "the stated geometry, so "
                            "the effective batch is "
                            "not the stated one",
                            window_index=index,
                            position=position,
                            expected=
                            sequences_per_microbatch,
                            actual=repr(
                                entry["sequences"]))
                valid = entry["valid_tokens"]
                if not is_int(valid) or valid < 1 \
                        or valid > \
                        sequences_per_microbatch \
                        * max_sequence_length:
                    violate("valid_tokens_out_of_range",
                            "a microbatch states valid "
                            "tokens outside one to "
                            "sequences times maximum "
                            "sequence length, so its "
                            "weight cannot be the "
                            "stated one",
                            window_index=index,
                            position=position,
                            valid_tokens=repr(valid))
                    window_complete = False
                    windows_complete = False
                    continue
                if not _pipeline_number_ok(
                        entry["loss_sum"]) \
                        or entry["loss_sum"] < 0 \
                        or not _pipeline_number_ok(
                            entry["started_at"]) \
                        or not _pipeline_number_ok(
                            entry["finished_at"]) \
                        or entry["started_at"] < 0 \
                        or entry["finished_at"] \
                        <= entry["started_at"]:
                    violate("malformed_microbatch",
                            "a microbatch states a "
                            "loss or times that cannot "
                            "be read",
                            window_index=index,
                            position=position,
                            loss_sum=repr(
                                entry["loss_sum"]),
                            started_at=repr(
                                entry["started_at"]),
                            finished_at=repr(
                                entry["finished_at"]))
                    window_complete = False
                    windows_complete = False
                    continue
                if previous_finish is not None \
                        and entry["started_at"] \
                        < previous_finish - tolerance:
                    violate("microbatch_time_overlap",
                            "a microbatch starts before "
                            "the previous microbatch "
                            "finished, so one device "
                            "states two accumulations "
                            "at once",
                            window_index=index,
                            position=position,
                            started_at=
                            entry["started_at"],
                            previous_finished_at=
                            previous_finish)
                previous_finish = max(
                    previous_finish or 0.0,
                    float(entry["finished_at"]))
                if entry["optimizer_stepped"] is not False:
                    violate("premature_optimizer_step",
                            "the optimizer stepped "
                            "inside a window, before "
                            "the accumulated gradient "
                            "was complete",
                            window_index=index,
                            position=position)
                if entry["clipped"] is not False:
                    violate("microbatch_clipped",
                            "a microbatch was clipped "
                            "on its own instead of "
                            "once on the accumulated "
                            "gradient, which changes "
                            "the update direction",
                            window_index=index,
                            position=position)
                parsed.append(entry)
            if not window_complete \
                    or len(parsed) != size:
                continue

            window_tokens = sum(
                entry["valid_tokens"] for entry in parsed)
            stats["total_valid_tokens"] += window_tokens
            stats["total_sequences"] += \
                size * sequences_per_microbatch
            total_loss_sum += sum(
                float(entry["loss_sum"])
                for entry in parsed)
            if window["valid_tokens"] != window_tokens \
                    or isinstance(
                        window["valid_tokens"], bool):
                violate("window_valid_tokens_mismatch",
                        "a window states valid tokens "
                        "that do not sum from its "
                        "microbatches",
                        window_index=index,
                        expected=window_tokens,
                        actual=repr(
                            window["valid_tokens"]))
            weight_sum = 0.0
            weighted_loss = 0.0
            for position, entry in enumerate(parsed):
                if normalization == "token_mean":
                    weight = entry["valid_tokens"] \
                        / window_tokens
                else:
                    weight = 1.0 / size
                loss_mean = float(entry["loss_sum"]) \
                    / entry["valid_tokens"]
                if not close(entry["loss_mean"],
                             loss_mean):
                    violate("loss_mean_mismatch",
                            "a microbatch states a "
                            "mean loss that is not "
                            "its loss sum over its "
                            "valid tokens",
                            window_index=index,
                            position=position,
                            expected=loss_mean,
                            actual=repr(
                                entry["loss_mean"]))
                if not close(entry["weight"], weight):
                    violate(
                        "microbatch_weight_mismatch",
                        "a microbatch weight is not "
                        "the stated normalization "
                        "over the window that ran, "
                        "so its gradient votes with "
                        "the wrong share",
                        window_index=index,
                        position=position,
                        expected=weight,
                        actual=repr(entry["weight"]))
                if _pipeline_number_ok(entry["weight"]):
                    weight_sum += float(entry["weight"])
                scaled = weight * loss_mean
                weighted_loss += scaled
                if not close(entry["scaled_loss"],
                             scaled):
                    violate("scaled_loss_mismatch",
                            "a microbatch scaled loss "
                            "is not its weight times "
                            "its mean loss under the "
                            "stated normalization",
                            window_index=index,
                            position=position,
                            expected=scaled,
                            actual=repr(
                                entry["scaled_loss"]))
            if not close(weight_sum, 1.0):
                violate("weight_sum_mismatch",
                        "the microbatch weights in a "
                        "window do not sum to one, so "
                        "the step is scaled by that "
                        "sum instead of the stated "
                        "normalization",
                        window_index=index,
                        weight_sum=weight_sum)
            if not close(window["weighted_loss"],
                         weighted_loss):
                violate("weighted_loss_mismatch",
                        "a window states a weighted "
                        "loss that does not recompute "
                        "from its microbatches under "
                        "the stated normalization",
                        window_index=index,
                        expected=weighted_loss,
                        actual=repr(
                            window["weighted_loss"]))

            first_start = float(parsed[0]["started_at"])
            last_finish = float(
                parsed[-1]["finished_at"])
            zeroed_at = window["gradient_zeroed_at"]
            if window["gradient_zeroed_before"] \
                    is not True \
                    or not _pipeline_number_ok(zeroed_at) \
                    or zeroed_at < 0 \
                    or zeroed_at > first_start + tolerance \
                    or (previous_step_at is not None
                        and zeroed_at
                        < previous_step_at - tolerance):
                violate("gradients_not_zeroed",
                        "gradients were not zeroed "
                        "after the previous step and "
                        "before this window, so the "
                        "previous window carries into "
                        "this step",
                        window_index=index,
                        gradient_zeroed_at=repr(zeroed_at),
                        first_microbatch_started_at=
                        first_start)
            norm_before = window["grad_norm_before_clip"]
            if not _pipeline_number_ok(norm_before) \
                    or norm_before < 0:
                violate("malformed_window",
                        "a window states a gradient "
                        "norm that cannot be read",
                        window_index=index,
                        grad_norm_before_clip=repr(
                            norm_before))
                windows_complete = False
                continue
            stats["max_grad_norm_before_clip"] = max(
                stats["max_grad_norm_before_clip"],
                float(norm_before))
            if norm_before > max_grad_norm:
                stats["clipped_windows"] += 1
            coefficient = 1.0 if norm_before == 0 else min(
                1.0, float(max_grad_norm)
                / float(norm_before))
            if not close(window["clip_coefficient"],
                         coefficient):
                violate("clip_coefficient_mismatch",
                        "a window clip coefficient is "
                        "not min(1, maximum norm over "
                        "the accumulated norm)",
                        window_index=index,
                        expected=coefficient,
                        actual=repr(
                            window["clip_coefficient"]))
            norm_after = float(norm_before) * coefficient
            if not close(window["grad_norm_after_clip"],
                         norm_after):
                violate("grad_norm_after_clip_mismatch",
                        "a window states a clipped "
                        "norm that is not the "
                        "accumulated norm times the "
                        "clip coefficient, so the "
                        "update length is not the "
                        "stated one",
                        window_index=index,
                        expected=norm_after,
                        actual=repr(
                            window["grad_norm_after_clip"]))
            clipped_at = window["clipped_at"]
            step_at = window["optimizer_step_at"]
            if not _pipeline_number_ok(clipped_at) \
                    or clipped_at < last_finish - tolerance \
                    or (_pipeline_number_ok(step_at)
                        and clipped_at
                        > step_at + tolerance):
                violate("clip_time_out_of_order",
                        "clipping did not run after "
                        "the last microbatch and "
                        "before the optimizer step, "
                        "so it clipped a partial "
                        "gradient",
                        window_index=index,
                        clipped_at=repr(clipped_at),
                        last_microbatch_finished_at=
                        last_finish)
            if window["optimizer_stepped"] is not True:
                violate("optimizer_not_stepped",
                        "a window accumulated "
                        "gradients and never stepped, "
                        "so its data trained nothing",
                        window_index=index)
            if not _pipeline_number_ok(step_at) \
                    or step_at < last_finish - tolerance:
                violate("optimizer_step_early",
                        "the optimizer step time is "
                        "before the last microbatch "
                        "finished, so the step used a "
                        "partial gradient",
                        window_index=index,
                        optimizer_step_at=repr(step_at),
                        last_microbatch_finished_at=
                        last_finish)
            elif previous_step_at is not None \
                    and step_at <= previous_step_at:
                violate("optimizer_step_early",
                        "an optimizer step time is "
                        "not after the previous "
                        "window step, so the steps "
                        "cannot be told apart",
                        window_index=index,
                        optimizer_step_at=step_at,
                        previous_step_at=
                        previous_step_at)
            if _pipeline_number_ok(step_at):
                previous_step_at = float(step_at)
                stats["optimizer_steps"] += 1
            if warmup_steps:
                rate = float(base_learning_rate) * min(
                    1.0, (expected_step + 1)
                    / warmup_steps)
            else:
                rate = float(base_learning_rate)
            if not close(window["learning_rate"], rate):
                violate("learning_rate_mismatch",
                        "a window learning rate is "
                        "not the stated warmup "
                        "schedule at its optimizer "
                        "step, so the schedule ran "
                        "per microbatch or per "
                        "something else",
                        window_index=index,
                        expected=rate,
                        actual=repr(
                            window["learning_rate"]))
        stats["final_optimizer_step"] = \
            initial_optimizer_step + stats["windows"]
        if stats["total_valid_tokens"]:
            stats["mean_loss"] = total_loss_sum \
                / stats["total_valid_tokens"]

    if windows_complete:
        for field, expected in (
                ("window_count", stats["windows"]),
                ("microbatch_count",
                 stats["microbatches"]),
                ("optimizer_steps",
                 stats["optimizer_steps"]),
                ("total_valid_tokens",
                 stats["total_valid_tokens"]),
                ("total_sequences",
                 stats["total_sequences"]),
                ("partial_windows",
                 stats["partial_windows"]),
                ("final_optimizer_step",
                 stats["final_optimizer_step"]),
                ("effective_batch_sequences",
                 stats["effective_batch_sequences"])):
            if field in record \
                    and (record[field] != expected
                         or isinstance(record[field],
                                       bool)):
                violate("summary_mismatch",
                        f"record states {field} "
                        f"{record[field]!r}, not the "
                        f"{expected!r} the windows "
                        "recompute to",
                        field=field, expected=expected,
                        actual=repr(record[field]))
        if "mean_loss" in record \
                and not close(record["mean_loss"],
                              stats["mean_loss"]):
            violate("summary_mismatch",
                    "record states a mean loss that "
                    "is not the total loss sum over "
                    "the total valid tokens",
                    field="mean_loss",
                    expected=stats["mean_loss"],
                    actual=repr(record["mean_loss"]))
    return violations, missing, stats


def _gradient_accumulation_verdict(
        record, model_revision, tokenizer_revision,
        normalization, accumulation_steps,
        sequences_per_microbatch, max_sequence_length,
        base_learning_rate, warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance):
    _validate_gradient_accumulation_args(
        model_revision, tokenizer_revision, normalization,
        accumulation_steps, sequences_per_microbatch,
        max_sequence_length, base_learning_rate,
        warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance)
    violations, missing, stats = \
        _gradient_accumulation_scan(
            record, model_revision, tokenizer_revision,
            normalization, accumulation_steps,
            sequences_per_microbatch, max_sequence_length,
            base_learning_rate, warmup_steps,
            max_grad_norm, initial_optimizer_step,
            tolerance)
    if violations:
        verdict = "fail"
    elif missing:
        verdict = "unknown"
    else:
        verdict = "pass"
    stats = {**stats,
             "violations": len(violations),
             "missing_evidence": list(missing)}
    return verdict, violations, missing, stats


def verify_gradient_accumulation(
        record, model_revision, tokenizer_revision,
        normalization, accumulation_steps,
        sequences_per_microbatch, max_sequence_length,
        base_learning_rate, warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance=1e-6):
    """Verify a gradient accumulation record, naming
    every violation found.

    Returns a dict with ``verdict`` (``"pass"``,
    ``"fail"``, or ``"unknown"`` on thin evidence),
    ``violations`` (one entry per broken rule, with the
    window and microbatch named), ``missing_evidence``
    (what the record does not state, which is why an
    unknown is not a pass), and ``stats``. The record
    states the model and tokenizer revisions, the
    normalization (``"token_mean"`` or
    ``"microbatch_mean"``), the accumulation steps, the
    sequences per microbatch, the maximum sequence
    length, the base learning rate, the warmup steps,
    the maximum gradient norm, the initial optimizer
    step, the windows with their microbatches, and the
    summaries. Weights must recompute under the stated
    normalization over the window that ran, a partial
    window is last only and scales by itself, gradients
    are zeroed before each window, clipping runs once
    on the accumulated gradient, the optimizer steps
    once per window at the warmup schedule rate for
    that step, and the summaries must recompute. Bad
    arguments (an unknown normalization, fewer than two
    accumulation steps, a nonpositive rate or norm
    bound) raise ValueError instead of stating
    nothing."""
    verdict, violations, missing, stats = \
        _gradient_accumulation_verdict(
            record, model_revision, tokenizer_revision,
            normalization, accumulation_steps,
            sequences_per_microbatch, max_sequence_length,
            base_learning_rate, warmup_steps,
            max_grad_norm, initial_optimizer_step,
            tolerance)
    return {"verdict": verdict,
            "violations": violations,
            "missing_evidence": missing,
            "stats": stats}


def gradient_accumulation_ok(
        record, model_revision, tokenizer_revision,
        normalization, accumulation_steps,
        sequences_per_microbatch, max_sequence_length,
        base_learning_rate, warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance=1e-6):
    """Predicate form: (True, None) only when the record
    passes with full evidence. A fail returns (False,
    counterexample) carrying every violation; an unknown
    on thin evidence also returns False, with the
    missing evidence named, because a contract that
    passes on no evidence proves nothing. Use
    ``verify_gradient_accumulation`` when pass, fail,
    and unknown must stay distinct."""
    verdict, violations, missing, stats = \
        _gradient_accumulation_verdict(
            record, model_revision, tokenizer_revision,
            normalization, accumulation_steps,
            sequences_per_microbatch, max_sequence_length,
            base_learning_rate, warmup_steps,
            max_grad_norm, initial_optimizer_step,
            tolerance)
    if verdict == "pass":
        return True, None
    if verdict == "fail":
        first = violations[0]
        return False, {
            **first,
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    return False, {
        "reason": "gradient accumulation: insufficient "
                  "evidence to settle the statement "
                  "(unknown, not a pass)",
        "kind": "insufficient_evidence",
        "missing_evidence": missing,
        "violations": [],
    }


def gradient_accumulation_stats(
        record, model_revision, tokenizer_revision,
        normalization, accumulation_steps,
        sequences_per_microbatch, max_sequence_length,
        base_learning_rate, warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance=1e-6):
    """Gradient accumulation arithmetic over a record,
    without a verdict: window and microbatch counts,
    optimizer steps, total valid tokens and sequences,
    partial and clipped window counts, token mean loss,
    final optimizer step, effective batch sequences,
    largest accumulated norm, and the violation and
    missing evidence counts. Raises ValueError for bad
    arguments; use ``verify_gradient_accumulation`` for
    the named violations."""
    _, _, _, stats = _gradient_accumulation_verdict(
        record, model_revision, tokenizer_revision,
        normalization, accumulation_steps,
        sequences_per_microbatch, max_sequence_length,
        base_learning_rate, warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance)
    return stats


def gradient_accumulation_contract(
        model_revision, tokenizer_revision,
        normalization, accumulation_steps,
        sequences_per_microbatch, max_sequence_length,
        base_learning_rate, warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance=1e-6,
        name="gradient_accumulation"):
    """Contract for fn(spec, ...) -> accumulation record,
    where the output record must pass the gradient
    accumulation statement with full evidence; an
    unknown on thin evidence fails the contract, since
    check() passing on no evidence would prove nothing.
    The statement is snapshotted when the contract is
    built, so later mutation cannot rewrite it, and a
    self-contradicting statement raises ValueError
    there instead of failing every check later. The
    input must be a dict stating at least two
    accumulation steps and a positive sequence count;
    that precondition is what lets check() shrink a
    counterexample without shrinking it into a malformed
    input that fails for the wrong reason."""
    _validate_gradient_accumulation_args(
        model_revision, tokenizer_revision, normalization,
        accumulation_steps, sequences_per_microbatch,
        max_sequence_length, base_learning_rate,
        warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance)
    snapshot = copy.deepcopy(
        (model_revision, tokenizer_revision,
         normalization, accumulation_steps,
         sequences_per_microbatch, max_sequence_length,
         base_learning_rate, warmup_steps, max_grad_norm,
         initial_optimizer_step, tolerance))

    def requires(spec, *rest):
        return isinstance(spec, dict) \
            and isinstance(
                spec.get("accumulation_steps"), int) \
            and not isinstance(
                spec.get("accumulation_steps"), bool) \
            and spec["accumulation_steps"] >= 2 \
            and isinstance(
                spec.get("sequences_per_microbatch"),
                int) \
            and not isinstance(
                spec.get("sequences_per_microbatch"),
                bool) \
            and spec["sequences_per_microbatch"] >= 1

    def ensures(*args):
        result = args[-1]
        if not isinstance(result, dict):
            return False
        ok, _ = gradient_accumulation_ok(result,
                                         *snapshot)
        return ok

    return Contract(requires=requires, ensures=ensures,
                    name=name)


def check_gradient_accumulation(
        record, model_revision, tokenizer_revision,
        normalization, accumulation_steps,
        sequences_per_microbatch, max_sequence_length,
        base_learning_rate, warmup_steps, max_grad_norm,
        initial_optimizer_step, tolerance=1e-6):
    """Exact gradient accumulation check over a record
    you already have. Verdict TESTED is a pass with
    full evidence over these windows, FAILED names
    every violation in the counterexample, and UNKNOWN
    means the record states too little to settle the
    statement (no revision, mode, accumulation count,
    geometry, rate, warmup, norm bound, initial step,
    windows, or summaries, a window or microbatch
    without its fields), with the missing evidence
    named instead of a pass dressed as proof."""
    verdict, violations, missing, stats = \
        _gradient_accumulation_verdict(
            record, model_revision, tokenizer_revision,
            normalization, accumulation_steps,
            sequences_per_microbatch, max_sequence_length,
            base_learning_rate, warmup_steps,
            max_grad_norm, initial_optimizer_step,
            tolerance)
    report = Report(
        function="check_gradient_accumulation",
        verdict={"pass": Verdict.TESTED,
                 "fail": Verdict.FAILED,
                 "unknown": Verdict.UNKNOWN}[verdict],
        cases_run=stats["microbatches"])
    if verdict == "fail":
        report.counterexample = {
            **violations[0],
            "violation_count": len(violations),
            "violations": violations,
            "missing_evidence": missing,
        }
    elif verdict == "unknown":
        report.counterexample = {
            "reason": "gradient accumulation: "
                      "insufficient evidence to settle "
                      "the statement (unknown, not a "
                      "pass)",
            "kind": "insufficient_evidence",
            "missing_evidence": missing,
        }
    report.notes.append(
        "exact over the record given, under the stated "
        "token mean or microbatch mean normalization "
        "with partial windows scaling by themselves; "
        "whether the stated loss sums came from the "
        "stated tokens, whether the gradients really "
        "accumulated without an early step, and whether "
        "the optimizer really stepped at the stated "
        "rate are outside what these numbers can "
        "settle, and later windows are not covered")
    report.notes.append(
        f"gradient accumulation: "
        f"normalization={stats['normalization']} "
        f"accumulation_steps="
        f"{stats['accumulation_steps']} "
        f"windows={stats['windows']} "
        f"microbatches={stats['microbatches']} "
        f"optimizer_steps={stats['optimizer_steps']} "
        f"partial_windows={stats['partial_windows']} "
        f"mean_loss={stats['mean_loss']:.6f} "
        f"violations={stats['violations']}")
    return report
