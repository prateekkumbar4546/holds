"""Dataframe contracts in use: splits, feature selection, and
joins over plain dict rows, checked with holds.frames.

The split functions are ordinary code. The contract next to each
one is the part a reviewer reads: no id, group, or time leakage
across the split, and no target among the features.
"""
import zlib

from holds import (contract, is_separated, join_contract,
                   leakage_free, separation_contract)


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
