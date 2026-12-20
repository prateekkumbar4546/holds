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
