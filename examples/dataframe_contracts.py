"""Dataframe contracts in use: splits, feature selection, joins,
deduplication, aggregation, distribution drift, and referential
integrity over plain dict rows, checked with holds.frames.

The split functions are ordinary code. The contract next to each
one is the part a reviewer reads: no id, group, or time leakage
across the split, and no target among the features.
"""
import zlib

from holds import (aggregation_contract, contract,
                   dedupe_contract, drift_contract,
                   foreign_key_contract, is_separated,
                   join_contract, leakage_free,
                   separation_contract)


def _group_bucket(group) -> int:
    # crc32, not hash(): the same group must land on the same side
    # in every process, or yesterday's test set is in today's train.
    return zlib.crc32(repr(group).encode()) % 10_000


@contract(
    requires=separation_contract(group_col="group").requires,
    ensures=separation_contract(group_col="group").ensures,
    name="split_by_group",
)
def split_by_group(rows: list, test_bps: int):
    """Split rows so a group is entirely in train or entirely in
    test. Row-wise random splitting puts the same customer, store,
    or patient on both sides and inflates every metric after it."""
    train, test = [], []
    for row in rows:
        side = test if _group_bucket(row["group"]) < test_bps else train
        side.append(row)
    return train, test


def _time_split_ensures(rows, cutoff, result):
    train, test = result
    ok, _ = is_separated(rows, train, test, time_col="time")
    return (ok
            and all(row["time"] < cutoff for row in train)
            and all(row["time"] >= cutoff for row in test))


@contract(
    requires=separation_contract(time_col="time").requires,
    ensures=_time_split_ensures,
    name="split_by_time",
)
def split_by_time(rows: list, cutoff: int):
    """Train strictly before the cutoff, test from the cutoff on.
    The boundary row belongs to test; putting it in train is how
    tomorrow leaks into a backtest."""
    train = [row for row in rows if row["time"] < cutoff]
    test = [row for row in rows if row["time"] >= cutoff]
    return train, test


def _features_ensures(rows, target, forbidden, result):
    ok, _ = leakage_free(rows, result, target, forbidden)
    if not ok:
        return False
    if not rows:
        return result == []
    # Completeness too: dropping a real feature silently is the
    # other way this function goes wrong.
    expected = [c for c in rows[0]
                if c != target and c not in set(forbidden)]
    return list(result) == expected


@contract(
    requires=lambda rows, target, forbidden: True,
    ensures=_features_ensures,
    name="select_features",
)
def select_features(rows: list, target: str, forbidden: tuple):
    """Feature columns in table order, minus the target and any
    forbidden columns (ids, post-outcome fields, and friends)."""
    if not rows:
        return []
    return [c for c in rows[0]
            if c != target and c not in set(forbidden)]


_attach = join_contract("customer_id", how="left",
                        expect="many_to_one",
                        name="attach_customer_tier")


@contract(requires=_attach.requires, ensures=_attach.ensures,
          name="attach_customer_tier")
def attach_customer_tier(orders: list, customers: list):
    """Left join orders to one customer row each. If the customer
    table ever grows a duplicate id, the contract fails at the
    join instead of doubling order totals downstream."""
    tiers = {row["customer_id"]: row["tier"] for row in customers}
    return [{**row, "tier": tiers.get(row["customer_id"])}
            for row in orders]


_dedupe = dedupe_contract("event_id", keep="first",
                          name="dedupe_events")


@contract(requires=_dedupe.requires, ensures=_dedupe.ensures,
          name="dedupe_events")
def dedupe_events(rows: list):
    """Keep the first copy of each event. Retries deliver the
    same event twice; keeping the last copy instead would let a
    late, mutated retry overwrite the original payload, and
    dropping a distinct event would lose it silently. The
    contract states all three, and check_idempotent(dedupe_events,
    rows) verifies a rerun changes nothing."""
    seen = set()
    out = []
    for row in rows:
        # repr, so 1 and True stay distinct events.
        if repr(row["event_id"]) not in seen:
            seen.add(repr(row["event_id"]))
            out.append(row)
    return out


_store_day = aggregation_contract(
    ["store", "day"],
    {"total_cents": ("amount_cents", "sum"),
     "orders": (None, "count")},
    name="aggregate_store_day")


@contract(requires=_store_day.requires, ensures=_store_day.ensures,
          name="aggregate_store_day")
def aggregate_store_day(rows: list):
    """Daily totals per store. The contract is the conservation
    statement a reviewer actually cares about: one row per store
    and day present in the input, totals that recompute exactly
    from the orders, and no group dropped by a stray filter or
    doubled by a join upstream. Money stays in integer cents, so
    the sum is exact and no tolerance is involved."""
    grouped = {}
    for row in rows:
        key = (row["store"], row["day"])
        entry = grouped.setdefault(
            key, {"store": row["store"], "day": row["day"],
                  "total_cents": 0, "orders": 0})
        entry["total_cents"] += row["amount_cents"]
        entry["orders"] += 1
    return list(grouped.values())


# A reference batch of delivery minutes, stated once. The drift
# contract snapshots it, so the bound below is against these
# rows even if this list is reused later.
REFERENCE_MINUTES = [{"minutes": value} for value in range(100)]

_minutes = drift_contract(
    REFERENCE_MINUTES, "minutes", max_psi=0.25,
    max_normalized_quantile_shift=1.0, name="publish_minutes")


@contract(requires=_minutes.requires, ensures=_minutes.ensures,
          name="publish_minutes")
def publish_minutes(rows: list):
    """Publish the minutes column of a scored batch. The schema
    can stay perfect while the distribution walks away: a unit
    change upstream, a filter dropping the slow tail. The
    contract states how far this batch may sit from the
    reference batch, in PSI and in quantile shift, and fails
    with the column and the evidence when it moves further.
    The thresholds are the contract, not a significance test."""
    return [{"minutes": row["minutes"]} for row in rows]


# The customer table orders must reference, stated once. The
# foreign key contract snapshots it, so the bound below is
# against these rows even if this list is reused later.
CUSTOMERS = [{"id": 10, "tier": "gold"},
             {"id": 20, "tier": "silver"},
             {"id": 30, "tier": "bronze"}]
ORDERS = [{"order_id": 1, "customer_id": 10},
          {"order_id": 2, "customer_id": 20},
          {"order_id": 3, "customer_id": 10},
          {"order_id": 4, "customer_id": 30}]

_orders = foreign_key_contract(
    CUSTOMERS, "customer_id", parent_key="id",
    allow_null=False, name="publish_orders")


def _publish_orders_ensures(rows, result):
    # Referential integrity alone accepts a publish step that
    # quietly drops orders, since the survivors still reference
    # real customers. Conservation is the other half: exactly
    # the input rows come out.
    return result == rows and _orders.ensures(rows, result)


@contract(requires=_orders.requires,
          ensures=_publish_orders_ensures,
          name="publish_orders")
def publish_orders(rows: list):
    """Publish orders that each reference a known customer. An
    order pointing at a deleted customer, or at an id cast to a
    string upstream, is an orphan: an inner join downstream
    would drop it without a word and the totals would quietly
    lose it. The contract fails at publish instead, naming the
    orphan key. allow_null=False states every order has a
    customer; a nullable reference would leave it True. The
    contract also requires the input rows back exactly, because
    referential integrity alone would accept quietly dropping
    orders whose customers do exist."""
    return [dict(row) for row in rows]
