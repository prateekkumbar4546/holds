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
  and no feature column is an exact copy of the target.
- point in time: every feature was observed no later than the
  row's event time, less any stated lag, and no earlier than a
  stated maximum age. A feature built from tomorrow's data
  scores beautifully offline and cannot exist at serving time.
- join cardinality: a join stated as many-to-one really is, the
  output row count is predicted exactly before the join runs, and
  a joined result already produced has exactly the keys it should.
  A duplicated dimension key silently doubles every measure
  downstream; this is the check that names that key.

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


def leakage_free(rows, features, target, forbidden=(),
                 check_copies=True, min_copy_rows=20):
    """Feature list must exclude the target and forbidden columns,
    have no duplicates, name only columns that exist, and include
    no column that exactly copies the target on every row while the
    target varies. A copy under a new name is still the target.
    Copy detection needs at least ``min_copy_rows`` rows: on a
    handful of rows an innocent column can match the target by
    chance, and a checker that cries wolf gets switched off."""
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
                     check_copies=True, min_copy_rows=20):
    """Contract for fn(rows, ...) -> feature column names."""
    def ensures(*args):
        rows, features = args[0], args[-1]
        ok, _ = leakage_free(rows, features, target, forbidden,
                             check_copies, min_copy_rows)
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


def check_leakage(rows, features, target, forbidden=()) -> Report:
    """Exact leakage check over rows and a feature list."""
    rows = list(rows)
    ok, counterexample = leakage_free(rows, features, target, forbidden)
    return _direct_report(
        "check_leakage", ok, counterexample, len(rows),
        "exact copy detection only, and only with at least 20 "
        "rows; a transformed target (scaled, shifted, binned) "
        "is not caught")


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
