"""The holds task suite: 20 exact data-code components, each with
a contract, a reference implementation, seeded input generators,
and seeded faulty implementations.

A candidate is a mapping from task name to function. Scoring runs
check() against the task contract with the task seed and case
count, so every candidate faces the same inputs. A pass is verdict
TESTED (or PROVED_BOUNDED where a task states a domain); a fail
comes with a shrunk counterexample. The faulty implementations
exist to prove the contracts discriminate: a contract that passes
its own seeded faults is reported, not hidden.
"""
import datetime
import os
import statistics
import string
import sys
from dataclasses import dataclass, field

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "examples"))

from holds import Contract, contract, ints, lists_of_ints  # noqa: E402
from case_studies import (cap_value_cents, chunk_rows,  # noqa: E402
                          csv_round_trip, repair_quantiles)
from dataframe_contracts import (select_features, split_by_group,  # noqa: E402
                                 split_by_time)


@dataclass
class Task:
    name: str
    summary: str
    contract: Contract
    reference: object
    generators: list
    faults: dict = field(default_factory=dict)
    cases: int = 400
    seed: int = 11


# --- generators -------------------------------------------------------

def _rows(rng):
    return [{"id": i, "group": rng.randint(0, 4),
             "time": rng.randint(0, 99), "target": rng.randint(0, 1)}
            for i in range(rng.randint(0, 14))]


def _feature_rows(rng):
    return [{"a": rng.randint(0, 9), "b": rng.randint(0, 9),
             "target": rng.randint(0, 1), "row_id": i}
            for i in range(rng.randint(1, 5))]


def _pairs(rng, key_hi=3, val_lo=-50, val_hi=50):
    return [(rng.randint(0, key_hi), rng.randint(val_lo, val_hi))
            for _ in range(rng.randint(0, 10))]


def _maybe_none(rng):
    values = [rng.randint(0, 20) if rng.random() < 0.7 else None
              for _ in range(rng.randint(1, 9))]
    if all(v is None for v in values):
        values[0] = rng.randint(0, 20)
    return values


def _date(rng):
    return (rng.randint(2023, 2025), rng.randint(1, 12),
            rng.randint(1, 28))


def _csv_text(rng):
    alphabet = string.ascii_letters + ',"\r\n '
    return "".join(rng.choice(alphabet)
                   for _ in range(rng.randint(0, 12)))


def _table_rows(rng):
    return [[rng.randint(0, 9), rng.randint(0, 9)]
            for _ in range(rng.randint(0, 12))]


# --- reference components with contracts ------------------------------

@contract(
    requires=lambda total, n: total >= 0 and n >= 1,
    ensures=lambda total, n, r: len(r) == n and sum(r) == total
    and all(v >= 0 for v in r)
    and max(r) - min(r) <= 1
    and all(r[i] >= r[i + 1] for i in range(n - 1)),
)
def allocate_cents(total, n):
    """Split total cents into n parts as evenly as possible.
    Conservation plus a spread of at most one cent; remainder cents
    go to the earliest parts so the split is deterministic."""
    base, remainder = divmod(total, n)
    return [base + 1 if i < remainder else base for i in range(n)]


def _bps_bounds_ok(weights, r):
    total = sum(weights)
    if len(r) != len(weights) or sum(r) != 10_000:
        return False
    for w, share in zip(weights, r):
        lo = w * 10_000 // total
        hi = -(-w * 10_000 // total)
        if not lo <= share <= hi:
            return False
    return True


@contract(
    requires=lambda weights: len(weights) >= 1
    and all(w > 0 for w in weights),
    ensures=lambda weights, r: _bps_bounds_ok(weights, r),
)
def normalize_bps(weights):
    """Weights to basis points summing to exactly 10000, largest
    remainder method. Rounding each share on its own sums to 9999
    or 10001 often enough to matter in a report."""
    total = sum(weights)
    floors = [w * 10_000 // total for w in weights]
    leftover = 10_000 - sum(floors)
    order = sorted(range(len(weights)),
                   key=lambda i: (-(weights[i] * 10_000 % total), i))
    for i in order[:leftover]:
        floors[i] += 1
    return floors


@contract(
    ensures=lambda values, r: r == list(dict.fromkeys(values)),
)
def dedupe_first(values):
    """Unique values, first occurrence order kept."""
    return list(dict.fromkeys(values))


@contract(
    ensures=lambda values, r: len(r) == len(values)
    and all(r[i] == sum(values[:i + 1]) for i in range(len(values))),
)
def cumsum(values):
    """Running total, same length as the input."""
    out, running = [], 0
    for v in values:
        running += v
        out.append(running)
    return out


def _top_k_expected(scores, k):
    return sorted(range(len(scores)),
                  key=lambda i: (-scores[i], i))[:k]


@contract(
    requires=lambda scores, k: k >= 0,
    ensures=lambda scores, k, r: r == _top_k_expected(scores, k),
)
def top_k(scores, k):
    """Indices of the k highest scores, ties broken by lower index
    so the result is stable across runs and row orders."""
    return _top_k_expected(scores, k)


@contract(
    ensures=lambda scores, r: len(r) == len(scores) and all(
        r[i] == 1 + sum(1 for s in scores if s > scores[i])
        for i in range(len(scores))),
)
def rank_competition(scores):
    """Competition ranking: equal scores share a rank, the next
    rank skips. 1, 2, 2, 4, not dense 1, 2, 2, 3."""
    return [1 + sum(1 for s in scores if s > score) for score in scores]


def _groupby_expected(pairs):
    out = {}
    for key, amount in pairs:
        out[key] = out.get(key, 0) + amount
    return out


def _pairs_ok(pairs):
    return all(isinstance(pair, tuple) and len(pair) == 2
               for pair in pairs)


@contract(requires=_pairs_ok,
          ensures=lambda pairs, r: r == _groupby_expected(pairs))
def groupby_sum(pairs):
    """Sum amounts per key."""
    return _groupby_expected(pairs)


def _join_expected(left, right):
    return [(key, lval, rval)
            for key, lval in left
            for rkey, rval in right if rkey == key]


@contract(
    requires=lambda left, right: _pairs_ok(left) and _pairs_ok(right),
    ensures=lambda left, right, r: r == _join_expected(left, right))
def inner_join(left, right):
    """Inner join on key. Duplicate keys multiply rows, in left
    then right order; unmatched rows on either side disappear."""
    return _join_expected(left, right)


def _histogram_expected(values, width):
    if not values:
        return []
    counts = [0] * (max(values) // width + 1)
    for v in values:
        counts[v // width] += 1
    return counts


@contract(
    requires=lambda values, width: width >= 1
    and all(v >= 0 for v in values),
    ensures=lambda values, width, r:
    r == _histogram_expected(values, width),
)
def histogram_counts(values, width):
    """Counts per fixed-width bin starting at zero. The bin holding
    the maximum value exists, even when the maximum sits exactly
    on a bin edge."""
    return _histogram_expected(values, width)


def _date_ok(date, n):
    try:
        parsed = datetime.date(*date)
    except (TypeError, ValueError):
        return False
    return isinstance(n, int) and 1900 <= parsed.year <= 2100


@contract(
    requires=_date_ok,
    ensures=lambda date, n, r:
    (datetime.date(*r) - datetime.date(*date)).days == n,
)
def add_days(date, n):
    """Date tuple (year, month, day) shifted by n days, leap years
    and month lengths handled by the calendar, not by 30s."""
    shifted = datetime.date(*date) + datetime.timedelta(days=n)
    return (shifted.year, shifted.month, shifted.day)


@contract(
    requires=lambda values: any(v is not None for v in values),
    ensures=lambda values, r: len(r) == len(values)
    and all(r[i] == values[i] for i in range(len(values))
            if values[i] is not None)
    and all(v is not None for v in r)
    and all(r[i] == statistics.median_low(
        [v for v in values if v is not None])
        for i in range(len(values)) if values[i] is None),
)
def impute_median(values):
    """Fill missing values with the median of the present ones
    (low median, so the fill is a value that actually occurred).
    Present values are never touched."""
    fill = statistics.median_low([v for v in values if v is not None])
    return [fill if v is None else v for v in values]


@contract(
    requires=lambda old, new: old > 0,
    ensures=lambda old, new, r:
    r * old <= (new - old) * 10_000 < (r + 1) * old,
)
def pct_change_bps(old, new):
    """Percentage change in basis points, rounded down (floor),
    including for negative changes. Truncation toward zero is a
    different, quieter answer."""
    return (new - old) * 10_000 // old


def _latest_expected(rows):
    best = {}
    for row_id, time, value in rows:
        if row_id not in best or time >= best[row_id][0]:
            best[row_id] = (time, value)
    return {row_id: value for row_id, (time, value) in best.items()}


@contract(
    requires=lambda rows: all(isinstance(row, tuple)
                              and len(row) == 3 for row in rows),
    ensures=lambda rows, r: r == _latest_expected(rows))
def latest_per_id(rows):
    """Value of the latest row per id; on a time tie the later row
    in the input wins, matching an append-only event log."""
    return _latest_expected(rows)


# --- seeded faults ------------------------------------------------------
# Each fault is a plausible wrong implementation. The suite expects
# every one to be caught; a miss means the contract is too weak.

def _faults_cap():
    return {
        "rounds up": lambda e, b: -(-e * b // 10_000),
        "off by one": lambda e, b: e * b // 10_000 + 1,
    }


def _quant_sorts(p10, p50, p90):
    return tuple(sorted((max(0, p10), max(0, p50), max(0, p90))))


def _quant_swaps(p10, p50, p90):
    med = max(0, p50)
    return (min(max(0, p90), med), med, max(p10, med))


def _chunk_drops(rows, chunk):
    parts = [rows[i:i + chunk] for i in range(0, len(rows), chunk)]
    return parts[:-1] if len(parts) > 1 else parts


def _chunk_dupes(rows, chunk):
    parts, i = [], 0
    while i < len(rows):
        parts.append(rows[i:i + chunk])
        i += max(1, chunk - 1)
    return parts


def _csv_no_double(text):
    # Quotes when needed but never doubles inner quotes, then
    # decodes with a strict CSV reader. Fine until a quote shows up.
    import csv
    import io
    if any(ch in text for ch in ',"\r\n'):
        quoted = '"' + text + '"'
    else:
        quoted = text
    try:
        return next(csv.reader(io.StringIO(quoted)))[0]
    except (StopIteration, IndexError):
        return None


def _allocate_drops_remainder(total, n):
    return [total // n] * n


def _allocate_remainder_last(total, n):
    parts = [total // n] * n
    parts[-1] += total - sum(parts)
    return parts


def _bps_naive_round(weights):
    total = sum(weights)
    return [round(w * 10_000 / total) for w in weights]


def _bps_floor(weights):
    total = sum(weights)
    return [w * 10_000 // total for w in weights]


def _dedupe_sorted(values):
    return sorted(set(values))


def _dedupe_last(values):
    seen, out = set(), []
    for v in reversed(values):
        if v not in seen:
            seen.add(v)
            out.append(v)
    return out[::-1]


def _cumsum_shifted(values):
    out, running = [], 0
    for v in values:
        out.append(running)
        running += v
    return out


def _cumsum_drops_first(values):
    out, running = [], 0
    for v in values[1:]:
        running += v
        out.append(running)
    return out


def _top_k_ascending(scores, k):
    return sorted(range(len(scores)),
                  key=lambda i: (scores[i], i))[:k]


def _top_k_ties_reversed(scores, k):
    return sorted(range(len(scores)),
                  key=lambda i: (-scores[i], -i))[:k]


def _rank_dense(scores):
    distinct = sorted(set(scores), reverse=True)
    return [distinct.index(s) + 1 for s in scores]


def _rank_ordinal(scores):
    order = sorted(range(len(scores)), key=lambda i: -scores[i])
    ranks = [0] * len(scores)
    for rank, i in enumerate(order, start=1):
        ranks[i] = rank
    return ranks


def _groupby_last(pairs):
    return {key: amount for key, amount in pairs}


def _groupby_count(pairs):
    out = {}
    for key, _amount in pairs:
        out[key] = out.get(key, 0) + 1
    return out


def _join_left(left, right):
    out = []
    for key, lval in left:
        matches = [rval for rkey, rval in right if rkey == key]
        if matches:
            out.extend((key, lval, rval) for rval in matches)
        else:
            out.append((key, lval, None))
    return out


def _join_first_match(left, right):
    out = []
    for key, lval in left:
        for rkey, rval in right:
            if rkey == key:
                out.append((key, lval, rval))
                break
    return out


def _histogram_rounds(values, width):
    if not values:
        return []
    counts = [0] * (max(values) // width + 1)
    for v in values:
        idx = round(v / width)
        if idx < len(counts):
            counts[idx] += 1
    return counts


def _histogram_drops_max(values, width):
    if not values:
        return []
    counts = [0] * (max(values) // width)
    for v in values:
        if v // width < len(counts):
            counts[v // width] += 1
    return counts


def _add_days_30(date, n):
    year, month, day = date
    day += n
    while day > 30:
        day -= 30
        month += 1
        if month > 12:
            month = 1
            year += 1
    while day < 1:
        day += 30
        month -= 1
        if month < 1:
            month = 12
            year -= 1
    return (year, month, day)


def _add_days_clamp28(date, n):
    shifted = datetime.date(*date) + datetime.timedelta(days=n)
    return (shifted.year, shifted.month, min(shifted.day, 28))


def _impute_mean(values):
    present = [v for v in values if v is not None]
    fill = round(sum(present) / len(present))
    return [fill if v is None else v for v in values]


def _impute_zero(values):
    return [0 if v is None else v for v in values]


def _pct_truncates(old, new):
    num = (new - old) * 10_000
    return abs(num) // old * (1 if num >= 0 else -1)


def _pct_new_denominator(old, new):
    if new == 0:
        return 0
    return (new - old) * 10_000 // new


def _latest_first(rows):
    out = {}
    for row_id, _time, value in rows:
        out.setdefault(row_id, value)
    return out


def _latest_max_value(rows):
    out = {}
    for row_id, _time, value in rows:
        out[row_id] = max(out.get(row_id, value), value)
    return out


def _split_rowwise(rows, test_bps):
    test = [row for i, row in enumerate(rows) if i % 3 == 2]
    train = [row for i, row in enumerate(rows) if i % 3 != 2]
    return train, test


def _split_id_parity(rows, test_bps):
    train = [row for row in rows if row["id"] % 2 == 0]
    test = [row for row in rows if row["id"] % 2 == 1]
    return train, test


def _split_time_inclusive(rows, cutoff):
    train = [row for row in rows if row["time"] <= cutoff]
    test = [row for row in rows if row["time"] > cutoff]
    return train, test


def _split_alternating(rows, cutoff):
    train = [row for i, row in enumerate(rows) if i % 2 == 0]
    test = [row for i, row in enumerate(rows) if i % 2 == 1]
    return train, test


def _features_keep_target(rows, target, forbidden):
    if not rows:
        return []
    return [c for c in rows[0] if c not in set(forbidden)]


def _features_drop_first(rows, target, forbidden):
    cols = select_features.__wrapped__(rows, target, forbidden)
    return cols[1:]


# --- the suite ----------------------------------------------------------

TASKS = [
    Task("cap_value_cents",
         "Position cap in cents: never above the cap, maximal.",
         cap_value_cents.__contract__, cap_value_cents,
         [ints(0, 1_000_000), ints(0, 10_000)],
         _faults_cap()),
    Task("repair_quantiles",
         "Quantile repair: ordered, nonnegative, median anchored.",
         repair_quantiles.__contract__, repair_quantiles,
         [ints(-20, 120)] * 3,
         {"sorts, loses median": _quant_sorts,
          "swaps tails": _quant_swaps}),
    Task("chunk_rows",
         "Table chunking: every cell exactly once, in order.",
         chunk_rows.__contract__, chunk_rows,
         [_table_rows, ints(1, 5)],
         {"drops last chunk": _chunk_drops,
          "duplicates boundary": _chunk_dupes}),
    Task("csv_round_trip",
         "CSV field quoting round trip is identity.",
         csv_round_trip.__contract__, csv_round_trip,
         [_csv_text],
         {"does not double quotes": _csv_no_double,
          "strips whitespace": lambda text: text.strip()}),
    Task("allocate_cents",
         "Even cent allocation: conservation, spread at most 1.",
         allocate_cents.__contract__, allocate_cents,
         [ints(0, 10_000), ints(1, 12)],
         {"drops remainder": _allocate_drops_remainder,
          "remainder to last": _allocate_remainder_last}),
    Task("normalize_bps",
         "Weights to basis points summing to exactly 10000.",
         normalize_bps.__contract__, normalize_bps,
         [lambda rng: [rng.randint(1, 20)
                       for _ in range(rng.randint(1, 6))]],
         {"rounds each share": _bps_naive_round,
          "floors each share": _bps_floor}),
    Task("dedupe_first",
         "Unique values, first occurrence order.",
         dedupe_first.__contract__, dedupe_first,
         [lists_of_ints(0, 5, max_len=10)],
         {"sorted set": _dedupe_sorted,
          "keeps last occurrence": _dedupe_last}),
    Task("cumsum",
         "Running total, same length, exact prefixes.",
         cumsum.__contract__, cumsum,
         [lists_of_ints(-20, 20, max_len=10)],
         {"excludes current": _cumsum_shifted,
          "drops first": _cumsum_drops_first}),
    Task("top_k",
         "Top k indices, ties by lower index.",
         top_k.__contract__, top_k,
         [lists_of_ints(0, 5, max_len=10), ints(0, 6)],
         {"ascending": _top_k_ascending,
          "ties reversed": _top_k_ties_reversed}),
    Task("rank_competition",
         "Competition ranking with shared ranks and skips.",
         rank_competition.__contract__, rank_competition,
         [lists_of_ints(0, 5, max_len=10)],
         {"dense ranking": _rank_dense,
          "ordinal ranking": _rank_ordinal}),
    Task("groupby_sum",
         "Sum per key, negative amounts included.",
         groupby_sum.__contract__, groupby_sum,
         [lambda rng: _pairs(rng)],
         {"last wins": _groupby_last,
          "counts rows": _groupby_count}),
    Task("inner_join",
         "Inner join: duplicates multiply, unmatched drop.",
         inner_join.__contract__, inner_join,
         [lambda rng: _pairs(rng, key_hi=2, val_lo=0, val_hi=9),
          lambda rng: _pairs(rng, key_hi=2, val_lo=0, val_hi=9)],
         {"left join": _join_left,
          "first match only": _join_first_match}),
    Task("histogram_counts",
         "Fixed-width bin counts, maximum bin included.",
         histogram_counts.__contract__, histogram_counts,
         [lists_of_ints(0, 50, max_len=12), ints(1, 10)],
         {"rounds to nearest bin": _histogram_rounds,
          "drops maximum bin": _histogram_drops_max}),
    Task("add_days",
         "Calendar date shift across months and leap years.",
         add_days.__contract__, add_days,
         [_date, ints(-90, 90)],
         {"30-day months": _add_days_30,
          "clamps day to 28": _add_days_clamp28}),
    Task("impute_median",
         "Median fill for missing values, present untouched.",
         impute_median.__contract__, impute_median,
         [_maybe_none],
         {"mean fill": _impute_mean,
          "zero fill": _impute_zero}),
    Task("pct_change_bps",
         "Basis point change, floor rounding, sign included.",
         pct_change_bps.__contract__, pct_change_bps,
         [ints(1, 100_000), ints(0, 100_000)],
         {"truncates toward zero": _pct_truncates,
          "new value denominator": _pct_new_denominator}),
    Task("latest_per_id",
         "Latest row per id, ties to the later input row.",
         latest_per_id.__contract__, latest_per_id,
         [lambda rng: [(rng.randint(0, 3), rng.randint(0, 20),
                        rng.randint(0, 99))
                       for _ in range(rng.randint(0, 10))]],
         {"first wins": _latest_first,
          "max value wins": _latest_max_value}),
    Task("split_by_group",
         "Group split: no group on both sides, rows conserved.",
         split_by_group.__contract__, split_by_group,
         [_rows, ints(0, 10_000)],
         {"row-wise split": _split_rowwise,
          "id parity split": _split_id_parity}),
    Task("split_by_time",
         "Time split: train before cutoff, test from cutoff.",
         split_by_time.__contract__, split_by_time,
         [_rows, ints(0, 100)],
         {"boundary in train": _split_time_inclusive,
          "alternating split": _split_alternating}),
    Task("select_features",
         "Feature selection: no target, no forbidden, complete.",
         select_features.__contract__, select_features,
         [_feature_rows,
          lambda rng: rng.choice(["target", "a"]),
          lambda rng: rng.choice([(), ("row_id",), ("b", "row_id")])],
         {"keeps target": _features_keep_target,
          "drops first feature": _features_drop_first}),
]

TASKS_BY_NAME = {task.name: task for task in TASKS}
