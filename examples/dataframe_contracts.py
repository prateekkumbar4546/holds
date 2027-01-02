"""Dataframe contracts in use: splits, feature selection, joins,
deduplication, aggregation, distribution drift, referential
integrity, reconciliation, freshness, value domains,
ordering, cross-field implication, intervals, monotonic
sequences, and cadence over plain dict rows, schema
evolution between two stated schema versions, as-of
joins matched to the latest eligible row, and rolling
windows over the stated previous rows of each group, and a
payment mix published only while its categories stay within
stated bounds of a reference batch, and next token candidates
truncated to their nucleus at a stated top_p and renormalized,
and a grammar constrained decoding trace whose mask runs
before sampling, and a LoRA adapter merged into a base
model at alpha over rank scaling, and speculative decoding
rounds whose acceptance, residual resampling, and bonus
token keep the output target distributed, and a paged
prefix cache whose shared blocks, reference counts, and
cache hits recompute from the live requests, and mixture
of experts routing whose top k assignments, renormalized
gate weights, capacity admission, and expert loads
recompute from the router probabilities, and a pipeline
parallel schedule whose bubble fraction and peak held
activations recompute from the stated stage times, and a
rollout weight sync whose shard deliveries, worker
applies, pinned trajectory versions, and staleness
admission recompute from the stated syncs, and gradient
accumulation windows whose microbatch weights, partial
window scaling, clipping, and optimizer steps recompute
from the stated windows, checked with holds.frames.

The split functions are ordinary code. The contract next to each
one is the part a reviewer reads: no id, group, or time leakage
across the split, and no target among the features.
"""
import math
import zlib

from holds import (aggregation_contract, as_of_join_contract,
                   constrained_decoding_contract,
                   cadence_contract, category_drift_contract,
                   contract, dedupe_contract, domain_contract,
                   drift_contract,
                   foreign_key_contract, freshness_contract,
                   implication_contract, interval_contract,
                   is_separated, monotonic_contract,
                   join_contract, leakage_free,
                   lag_contract, lora_merge_contract,
                   nucleus_contract, ordering_contract,
                   rolling_contract,
                   speculative_decoding_contract,
                   prefix_cache_contract,
                   moe_routing_contract,
                   pipeline_parallel_contract,
                   rollout_weight_sync_contract,
                   gradient_accumulation_contract,
                   reconciliation_contract,
                   schema_evolution_contract,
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


# The source ledger a load must agree with, stated once. The
# reconciliation contract snapshots it, so the bound below is
# against these rows even if this list is reused later.
LEDGER_ORDERS = [
    {"order_id": 1, "store": "a", "amount_cents": 100,
     "note": "first"},
    {"order_id": 2, "store": "a", "amount_cents": 50,
     "note": "second"},
    {"order_id": 3, "store": "b", "amount_cents": 200,
     "note": "third"},
    {"order_id": 4, "store": "b", "amount_cents": 25,
     "note": "fourth"},
]

_load = reconciliation_contract(
    LEDGER_ORDERS, "store", "amount_cents",
    compare_counts=True, name="load_orders")


def _load_orders_ensures(rows, result):
    # Reconciliation alone accepts a load step that copies the
    # ledger regardless of what it was handed. Conservation is
    # the other half: exactly the input order ids come out, in
    # order, so the rows reconciled are the rows that were given.
    return ([row["order_id"] for row in result]
            == [row["order_id"] for row in rows]
            and _load.ensures(rows, result))


@contract(requires=_load.requires, ensures=_load_orders_ensures,
          name="load_orders")
def load_orders(rows: list):
    """Load orders into the warehouse shape, dropping the note
    column. The contract is the reconciliation statement a
    reviewer actually cares about: per store, the loaded rows
    carry the same order count and the same amount total as the
    source ledger, exactly, with no tolerance stated. A load that
    drops a store, converts cents to dollars, or runs twice and
    duplicates the batch fails naming the store where the two
    tables part, instead of surfacing as a wrong total in a
    dashboard. Grand totals matching would not be enough: two
    stores with swapped amounts keep the grand total and fail
    here. Agreement is not correctness, though; a bug shared by
    the ledger export and the load would agree with itself."""
    return [{"order_id": row["order_id"], "store": row["store"],
             "amount_cents": row["amount_cents"]}
            for row in rows]


# An hourly store event feed, judged as of minute 1000. The
# freshness contract states the bound once: a row from each of
# stores a, b, and c within the last 60 minutes, and no row
# dated more than 5 minutes ahead, so honest clock skew passes
# and a future-dated row cannot make a stalled feed look fresh.
EVENT_AS_OF = 1000
EVENTS = [
    {"store": "a", "event_time": 800},
    {"store": "a", "event_time": 990},
    {"store": "b", "event_time": 960},
    {"store": "b", "event_time": 975},
    {"store": "c", "event_time": 1000},
]

_events = freshness_contract(
    "event_time", as_of=EVENT_AS_OF, max_age=60,
    group_cols="store", expected_groups=["a", "b", "c"],
    max_future_skew=5, name="publish_events")


def _publish_events_ensures(rows, result):
    # Freshness alone accepts a publish step that drops every
    # old row, or keeps only the latest row per store, since
    # the survivors are still fresh. Conservation is the other
    # half: exactly the input rows come out.
    return result == rows and _events.ensures(rows, result)


@contract(requires=_events.requires,
          ensures=_publish_events_ensures,
          name="publish_events")
def publish_events(rows: list):
    """Publish the store event feed only while it is fresh.
    The table as a whole can look current while one store has
    stopped reporting, because the other stores keep the
    latest row young; the contract states a latest row within
    60 minutes for each expected store, so a store that goes
    quiet fails naming that store instead of leaving its
    numbers silently incomplete downstream. An expected store
    with no rows at all fails as missing, and a row dated
    more than 5 minutes ahead of the stated time fails as
    clock skew, so one future-dated row cannot cover for a
    stalled feed. The as_of time is part of the contract: a
    recurring job builds the contract with each run's time,
    and the same rows judged an hour later are stale, which
    is the point. Freshness says nothing about whether the
    timestamps are truthful, or whether individual events
    went missing inside the hour; the contract also requires
    the input rows back exactly, because freshness alone
    would accept quietly dropping the old ones."""
    return [dict(row) for row in rows]


# Sensor readings with their domains stated once. The domain
# contract snapshots the spec, so the bounds below are the
# contract even if this dict is reused later.
READING_SPEC = {
    "temp_c": {"min": -40, "max": 60},
    "status": {"allowed": ["ok", "degraded", "offline"]},
    "battery_pct": {"min": 0, "max": 100,
                    "allow_null": True,
                    "max_null_fraction": 0.25},
    "sensor": {"pattern": r"[a-z]+-[0-9]+"},
}
READINGS = [
    {"sensor": "roof-1", "temp_c": 31.5, "status": "ok",
     "battery_pct": 87},
    {"sensor": "roof-2", "temp_c": 33.0, "status": "ok",
     "battery_pct": 64},
    {"sensor": "yard-1", "temp_c": 29.5, "status": "degraded",
     "battery_pct": None},
    {"sensor": "yard-2", "temp_c": 30.0, "status": "ok",
     "battery_pct": 92},
]

_readings = domain_contract(READING_SPEC, name="publish_readings")


def _publish_readings_ensures(rows, result):
    # Domain alone accepts a publish step that drops the rows
    # whose values break the rules, or clamps them into range,
    # since the survivors are in domain either way. Conservation
    # is the other half: exactly the input rows come out.
    return result == rows and _readings.ensures(rows, result)


@contract(requires=_readings.requires,
          ensures=_publish_readings_ensures,
          name="publish_readings")
def publish_readings(rows: list):
    """Publish sensor readings whose values sit in their stated
    domains. The schema can stay perfect while the values go
    impossible: a temperature that switched to Fahrenheit
    upstream, a status renamed by a deploy that no downstream
    branch handles, a battery column blanked by a broken
    enrichment. The contract states the range, the allowed
    states, the code shape, and how often battery may be
    missing, and fails naming the first row that breaks them.
    A reading inside its domain is not thereby right, since a
    swapped pair of in-range columns passes, and the contract
    also requires the input rows back exactly, because domain
    alone would accept quietly dropping the bad rows."""
    return [dict(row) for row in rows]


# Shipment lifecycle times in minutes, with the chain stated
# once. The ordering contract snapshots it, so the bound below
# is against this statement even if the list is reused later.
# A stage may be missing yet (one shipment is still in
# transit), and no two neighbouring stages may sit more than
# a week of minutes apart.
SHIPMENT_CHAIN = [{
    "columns": ["created_at", "paid_at", "shipped_at",
                "delivered_at"],
    "allow_null": True,
    "max_gap": 10_080,
}]
SHIPMENTS = [
    {"order_id": 1, "created_at": 0, "paid_at": 10,
     "shipped_at": 200, "delivered_at": 1_500},
    {"order_id": 2, "created_at": 30, "paid_at": 45,
     "shipped_at": 300, "delivered_at": 1_800},
    {"order_id": 3, "created_at": 60, "paid_at": 60,
     "shipped_at": 400, "delivered_at": None},
    {"order_id": 4, "created_at": 90, "paid_at": 120,
     "shipped_at": 500, "delivered_at": 2_100},
]

_shipments = ordering_contract(SHIPMENT_CHAIN,
                               name="publish_shipments")


def _publish_shipments_ensures(rows, result):
    # Ordering alone accepts a publish step that drops the
    # rows whose stages run backwards, or sorts each row's
    # stage times into order and destroys which stage was
    # which, since the survivors are ordered either way.
    # Conservation is the other half: exactly the input rows
    # come out.
    return result == rows and _shipments.ensures(rows, result)


@contract(requires=_shipments.requires,
          ensures=_publish_shipments_ensures,
          name="publish_shipments")
def publish_shipments(rows: list):
    """Publish shipments whose lifecycle runs in order. Every
    timestamp can sit inside its own domain while the row
    still describes an impossible sequence: delivered before
    shipped after a join picked up the wrong scan, paid
    before created because one source wrote local time and
    another wrote UTC, delivered a month after shipped
    because a stale scan landed late. Durations computed
    from such a row come out negative or absurd, and nothing
    downstream says why. The contract states the chain, that
    a stage may not have happened yet, and that neighbouring
    stages sit at most a week apart, and fails naming the
    first row and the two stages that part. Ordered is not
    thereby right, since every timestamp can be shifted
    together and stay ordered, and the contract also requires
    the input rows back exactly, because ordering alone
    would accept quietly dropping the impossible rows."""
    return [dict(row) for row in rows]


# Checkout rows with their cross-field rules stated once. The
# implication contract snapshots them, so the rules below are
# the contract even if the list is reused later. Every value
# here sits in a plausible domain on its own; what the rules
# state is which combinations may appear together.
CHECKOUT_RULES = [
    {"name": "delivered-has-times",
     "when": {"status": {"equals": "delivered"}},
     "then": {"shipped_at": {"is_null": False},
              "delivered_at": {"is_null": False}}},
    {"name": "refund-is-a-refund",
     "when": {"refund_cents": {"min": 1}},
     "then": {"status": {"in": ["refunded",
                                "partially_refunded"]},
              "refund_cents": {"lte_column": "paid_cents"}}},
    {"name": "discount-names-coupon",
     "when": {"discount_pct": {"min": 1}},
     "then": {"coupon_code": {"is_null": False}}},
    {"name": "cancelled-never-shipped",
     "when": {"status": {"equals": "cancelled"}},
     "then": {"shipped_at": {"is_null": True},
              "delivered_at": {"is_null": True}}},
]
CHECKOUTS = [
    {"order_id": 1, "status": "delivered", "paid_cents": 5_000,
     "refund_cents": 0, "discount_pct": 10,
     "coupon_code": "SAVE10", "shipped_at": 200,
     "delivered_at": 1_500},
    {"order_id": 2, "status": "partially_refunded",
     "paid_cents": 8_000, "refund_cents": 2_000,
     "discount_pct": 0, "coupon_code": None,
     "shipped_at": 300, "delivered_at": 1_800},
    {"order_id": 3, "status": "paid", "paid_cents": 3_000,
     "refund_cents": 0, "discount_pct": 0,
     "coupon_code": None, "shipped_at": None,
     "delivered_at": None},
    {"order_id": 4, "status": "cancelled", "paid_cents": 4_000,
     "refund_cents": 0, "discount_pct": 0,
     "coupon_code": None, "shipped_at": None,
     "delivered_at": None},
]

_checkouts = implication_contract(CHECKOUT_RULES,
                                  name="publish_checkouts")


def _publish_checkouts_ensures(rows, result):
    # Implication alone accepts a publish step that drops the
    # rows breaking a rule, or rewrites a status so the rule
    # stops triggering, since the survivors imply cleanly
    # either way. Conservation is the other half: exactly the
    # input rows come out.
    return result == rows and _checkouts.ensures(rows, result)


@contract(requires=_checkouts.requires,
          ensures=_publish_checkouts_ensures,
          name="publish_checkouts")
def publish_checkouts(rows: list):
    """Publish checkout rows whose fields agree with each
    other. Every column can sit in its own domain while the
    row contradicts itself: delivered with no delivery time
    after an enrichment blanked it, a refund larger than the
    amount paid after a currency conversion ran twice, a
    discount with no coupon after a join dropped the code.
    The contract states the combinations, delivered implies
    its times, a positive refund implies a refunded status
    and a refund no larger than the amount paid, a discount
    implies a coupon, cancelled implies never shipped, and
    fails naming the first row and the rule it breaks. The
    converse is not stated, so a delivery time present does
    not by itself make a row delivered, and the contract
    also requires the input rows back exactly, because
    implication alone would accept quietly dropping the
    impossible rows."""
    return [dict(row) for row in rows]


# Price periods per product, in days. Coverage is continuous
# (max_gap=0: each period starts where the one before ends) and
# the current price of each product is open-ended. Two prices in
# force on one day, or a day with no price at all, are the two
# ways this table breaks a join against orders.
PRICES = [
    {"product": "a", "price_cents": 1_000,
     "valid_from": 0, "valid_to": 100},
    {"product": "a", "price_cents": 1_100,
     "valid_from": 100, "valid_to": 200},
    {"product": "a", "price_cents": 1_200,
     "valid_from": 200, "valid_to": None},
    {"product": "b", "price_cents": 2_000,
     "valid_from": 0, "valid_to": 50},
    {"product": "b", "price_cents": 2_100,
     "valid_from": 50, "valid_to": None},
]

_prices = interval_contract("valid_from", "valid_to",
                            group_cols="product", max_gap=0,
                            allow_open_end=True,
                            name="publish_prices")


def _publish_prices_ensures(rows, result):
    # Non-overlap alone accepts a publish step that drops the
    # overlapping periods, or closes the current price early to
    # make room for a successor, since the survivors are
    # disjoint either way. Conservation is the other half:
    # exactly the input rows come out.
    return result == rows and _prices.ensures(rows, result)


@contract(requires=_prices.requires,
          ensures=_publish_prices_ensures,
          name="publish_prices")
def publish_prices(rows: list):
    """Publish price periods that claim each day at most once
    per product, with no day left unpriced. Every period can
    end after it starts while two periods overlap, after a
    price change was applied without closing the period before
    it, and an orders join then doubles those days or picks a
    price arbitrarily. A period starting late leaves a gap
    whose orders join to nothing and vanish from revenue. The
    contract states the group, continuous coverage, and the
    open-ended current price, and fails naming the product
    and the two rows that part. Disjoint is not thereby right,
    since every period can shift together and stay disjoint,
    and the contract also requires the input rows back
    exactly, because non-overlap alone would accept quietly
    dropping the overlapping periods."""
    return [dict(row) for row in rows]


# Meter readings per meter, in days. The cumulative counter
# only advances and the remaining quota only drains, each by
# at most 100 kWh a day. A counter reset, a unit change, or a
# quota refilled without a purchase are the ways this table
# breaks every increment and bill computed from it, while
# every reading stays plausible on its own.
METERS = [
    {"meter": "a", "day": 0, "cumulative_kwh": 1_000,
     "remaining_kwh": 500},
    {"meter": "a", "day": 1, "cumulative_kwh": 1_040,
     "remaining_kwh": 460},
    {"meter": "a", "day": 2, "cumulative_kwh": 1_075,
     "remaining_kwh": 425},
    {"meter": "b", "day": 0, "cumulative_kwh": 200,
     "remaining_kwh": 300},
    {"meter": "b", "day": 1, "cumulative_kwh": 230,
     "remaining_kwh": 270},
]
METER_VALUES = {"cumulative_kwh": "nondecreasing",
                "remaining_kwh": "nonincreasing"}

_meters = monotonic_contract(
    "day", METER_VALUES, group_cols="meter",
    max_step={"cumulative_kwh": 100, "remaining_kwh": 100},
    name="publish_meters")


def _publish_meters_ensures(rows, result):
    # Monotonic alone accepts a publish step that drops the
    # reversing readings, or rewrites a counter to match its
    # neighbours, since the survivors run one way either way.
    # Conservation is the other half: exactly the input rows
    # come out.
    return result == rows and _meters.ensures(rows, result)


@contract(requires=_meters.requires,
          ensures=_publish_meters_ensures,
          name="publish_meters")
def publish_meters(rows: list):
    """Publish meter readings whose counters only advance.
    The cumulative counter never resets and the remaining
    quota never refills, each step at most the stated bound,
    and the contract fails naming the meter and the two rows
    that part. Monotonic is not thereby right, since a counter
    can advance by the wrong amount every day and stay
    monotonic, and the contract also requires the input rows
    back exactly, because monotonic alone would accept
    quietly dropping the readings that reverse."""
    return [dict(row) for row in rows]


# Store heartbeats, in minutes. Each expected store reports
# every 15 minutes across the stated hour, never twice inside
# 5 minutes. A store that stalls and recovers still has a
# fresh latest row, so freshness alone cannot see the hole;
# the gap bound names it, the expected groups name a store
# that never reported, and the window names coverage that
# starts late or ends early.
HEARTBEATS = (
    [{"store": "a", "minute": m}
     for m in (0, 15, 30, 45, 60)]
    + [{"store": "b", "minute": m}
       for m in (0, 15, 30, 45, 60)])
HEARTBEAT_STORES = ["a", "b"]

_heartbeats = cadence_contract(
    "minute", 15, group_cols="store", min_gap=5,
    expected_groups=HEARTBEAT_STORES, window=(0, 60),
    name="publish_heartbeats")


def _publish_heartbeats_ensures(rows, result):
    # Cadence alone accepts a publish step that drops a
    # whole unexpected store, shifts every timestamp
    # together, or invents filler heartbeats to plug a
    # stall, since the survivors keep their gaps either way.
    # Conservation is the other half: exactly the input rows
    # come out.
    return result == rows and _heartbeats.ensures(rows, result)


@contract(requires=_heartbeats.requires,
          ensures=_publish_heartbeats_ensures,
          name="publish_heartbeats")
def publish_heartbeats(rows: list):
    """Publish store heartbeats that keep their cadence.
    Every timestamp can sit inside its own domain and the
    latest row can look fresh while a store stalled for
    half the hour and recovered, a retry published the same
    heartbeat twice, or a store never reported at all and
    the stores still sending covered for it in every total.
    The contract states the largest gap, the smallest gap,
    the expected stores, and the coverage window, and fails
    naming the store and the two rows that part. Regular is
    not thereby right, since heartbeats can arrive like
    clockwork carrying wrong values and every timestamp can
    shift together and keep its gaps, and the contract also
    requires the input rows back exactly, because cadence
    alone would accept invented filler rows plugging a
    stall."""
    return [dict(row) for row in rows]


# Order schema, version 1 to version 2. Version 2 adds an
# optional coupon code, adds a required currency with a stated
# default so readers of the new schema can fill it on old
# orders, and drops an optional legacy note nobody reads.
# That is full compatibility: readers on either version can
# read orders written under the other. Adding the currency
# without the default, renaming status, or narrowing a type
# would each break a direction, and the seeded-bug benchmark
# runs exactly those migrations.
ORDER_SCHEMA_V1 = {
    "order_id": int,
    "amount_cents": int,
    "status": str,
    "discount_pct": {"type": float, "required": False,
                     "nullable": True},
    "legacy_note": {"type": str, "required": False,
                    "nullable": True},
}
ORDER_SCHEMA_V2 = {
    "order_id": int,
    "amount_cents": int,
    "status": str,
    "discount_pct": {"type": float, "required": False,
                     "nullable": True},
    "coupon_code": {"type": str, "required": False,
                    "nullable": True},
    "currency": {"type": str, "default": "USD"},
}

_order_schema = schema_evolution_contract(
    ORDER_SCHEMA_V1, compatibility="full",
    name="publish_order_schema")


def _publish_order_schema_ensures(old_schema, result):
    # Compatibility alone accepts a migration that keeps every
    # field on paper while changing what a retained field
    # states, so the fields version 2 carries over must arrive
    # with their statements untouched. Dropping the optional
    # legacy note is the one stated removal.
    if not isinstance(result, dict):
        return False
    carried = {field: spec
               for field, spec in ORDER_SCHEMA_V1.items()
               if field != "legacy_note"}
    return (all(result.get(field) == spec
                for field, spec in carried.items())
            and _order_schema.ensures(old_schema, result))


@contract(requires=_order_schema.requires,
          ensures=_publish_order_schema_ensures,
          name="publish_order_schema")
def publish_order_schema(old_schema: dict):
    """Publish version 2 of the order schema, fully compatible
    with version 1: an optional coupon code added, a required
    currency added with the default readers fill on old
    orders, and the optional legacy note dropped. A required
    field added without a default breaks every reader of the
    new schema on old orders, a rename breaks both directions
    at once, and the contract fails naming each breaking
    change with its field. Compatible is not thereby correct,
    since the same name and type can change meaning between
    versions, and the contract also requires the carried
    fields to arrive with their statements untouched."""
    return {field: (dict(spec) if isinstance(spec, dict)
                    else spec)
            for field, spec in ORDER_SCHEMA_V2.items()}



# Orders priced from a price history, in days. Each order
# carries the latest price for its product effective at or
# before the order day, at most 30 days old; an order with no
# price that fresh carries nulls instead of a stale price
# dressed as a match. Picking the next price instead leaks a
# future price into the order, and picking the earliest price
# serves a stale one that still looks point in time correct;
# the seeded-bug benchmark runs both, plus a join that
# ignores the tolerance.
PRICE_ORDERS = [
    {"order_id": 1, "product": "a", "day": 100},
    {"order_id": 2, "product": "a", "day": 10},
    {"order_id": 3, "product": "b", "day": 50},
    {"order_id": 4, "product": "c", "day": 5},
]
PRICE_HISTORY = [
    {"product": "a", "effective_day": 0, "price_cents": 500},
    {"product": "a", "effective_day": 90, "price_cents": 700},
    {"product": "a", "effective_day": 120, "price_cents": 900},
    {"product": "b", "effective_day": 40, "price_cents": 300},
]

_price_orders = as_of_join_contract(
    "product", "day", "effective_day",
    value_cols="price_cents", tolerance=30,
    name="price_orders")


@contract(requires=_price_orders.requires,
          ensures=_price_orders.ensures,
          name="price_orders")
def price_orders(orders: list, prices: list):
    """Price each order from the price history as of its day:
    the latest price for the product effective at or before
    the order, at most 30 days old, nulls where no price is
    that fresh. The contract recomputes the expected match
    from both tables, so a future price, a stale price picked
    while a newer eligible one exists, a price past the
    tolerance, a dropped order, and a payload copied from
    another row all fail naming the order and the expected
    match. A correct match is not thereby a correct price,
    since the chosen history row can carry a wrong amount
    this join faithfully copies."""
    out = []
    for order in orders:
        eligible = [
            row for row in prices
            if row["product"] == order["product"]
            and row["effective_day"] <= order["day"]
            and order["day"] - row["effective_day"] <= 30]
        chosen = max(eligible,
                     key=lambda row: row["effective_day"],
                     default=None)
        out.append({
            **order,
            "effective_day": (None if chosen is None
                              else chosen["effective_day"]),
            "price_cents": (None if chosen is None
                            else chosen["price_cents"]),
        })
    return out



# Daily store sales, in cents. The feature is the sum of the
# previous three days for the same store, current day
# excluded, null until three days of history exist. A
# centered window trains on tomorrow, a window that ignores
# the store gives a new store the last store's history, and
# a warm-up filled with zero dresses no history as a full
# one; the seeded-bug benchmark runs all three.
SALES_DAYS = (
    [{"store": "a", "day": day, "amount_cents": amount}
     for day, amount in enumerate(
         (1000, 2000, 3000, 4000, 5000))]
    + [{"store": "b", "day": day, "amount_cents": amount}
       for day, amount in enumerate(
           (10000, 20000, 30000, 40000))])

_trailing_sales = rolling_contract(
    "amount_cents", "prev3_cents", 3, op="sum",
    group_cols="store", name="add_trailing_sales")


def _add_trailing_sales_ensures(rows, result):
    # Rolling alone judges the output against the values
    # the output itself carries, so a step that rewrites
    # the amounts and summarizes the rewrite would pass.
    # Conservation is the other half: the input rows come
    # back in order with their fields untouched, beside
    # the one stated feature column.
    if not isinstance(result, list) \
            or len(result) != len(rows):
        return False
    if any({key: row[key] for key in rows[0]} != rows[i]
           for i, row in enumerate(result)):
        return False
    return _trailing_sales.ensures(rows, result)


@contract(requires=_trailing_sales.requires,
          ensures=_add_trailing_sales_ensures,
          name="add_trailing_sales")
def add_trailing_sales(rows: list):
    """Add each store's previous three days of sales as a
    feature, current day excluded and warm-up days null.
    The same feature computed with a centered window, with
    the current day folded in, one day too wide, or with
    history borrowed across stores still looks plausible on
    every row and scores better offline than it can ever
    score live. The contract recomputes every window from
    the stated history and fails naming the row, the window
    rows, and the expected sum beside the actual one. A
    correct window is not thereby a correct feature, since
    the amounts summarized can be wrong and the rows can
    arrive out of day order, and the contract also requires
    the input rows back untouched beside the feature,
    because rolling alone would accept a rewrite of the
    amounts it summarizes."""
    history = {}
    out = []
    for row in rows:
        seen = history.setdefault(row["store"], [])
        out.append({**row, "prev3_cents": (
            sum(seen[-3:]) if len(seen) >= 3 else None)})
        seen.append(row["amount_cents"])
    return out


# The same daily store sales, carrying yesterday as a
# feature. Forgetting the shift copies today, which is the
# target wearing a feature name; shifting the wrong way
# copies tomorrow; one shared history gives store b store
# a's yesterday; and a warm-up filled with zero dresses no
# history as a day of no sales. The seeded-bug benchmark
# runs the first, third, and fourth.
_prev_day_sales = lag_contract(
    "amount_cents", "prev_day_cents", 1,
    group_cols="store", name="add_prev_day_sales")


def _add_prev_day_sales_ensures(rows, result):
    # Lag alone judges the output against the values the
    # output itself carries, so a step that rewrites the
    # amounts and lags the rewrite would pass. Conservation
    # is the other half, as in the rolling example above.
    if not isinstance(result, list) \
            or len(result) != len(rows):
        return False
    if any({key: row[key] for key in rows[i]} != rows[i]
           for i, row in enumerate(result)):
        return False
    return _prev_day_sales.ensures(rows, result)


@contract(requires=_prev_day_sales.requires,
          ensures=_add_prev_day_sales_ensures,
          name="add_prev_day_sales")
def add_prev_day_sales(rows: list):
    """Add each store's previous day of sales as a feature,
    first day per store null. The contract recomputes the
    source row for every output and fails naming the row,
    the source row, and the expected copy beside the
    actual one, so a forgotten shift, a shift the wrong
    way, and history borrowed across stores fail instead
    of scoring better offline than they can ever score
    live."""
    history = {}
    out = []
    for row in rows:
        seen = history.setdefault(row["store"], [])
        out.append({**row, "prev_day_cents": (
            seen[-1] if seen else None)})
        seen.append(row["amount_cents"])
    return out


# A reference batch of payment methods, stated once: half
# card, then cash, then wallet. The category drift contract
# snapshots it, so the bounds below are against these rows
# even if this list is reused later. Numeric drift cannot
# judge this column and a domain list cannot compare two
# batches, so a rename, a retired method, and a mix that
# walked would pass both.
REFERENCE_PAYMENTS = [{"pay": method} for method in (
    ["card"] * 50 + ["cash"] * 30 + ["wallet"] * 20)]

_payments = category_drift_contract(
    REFERENCE_PAYMENTS, "pay", max_unseen_fraction=0.0,
    max_vanished_fraction=0.05, max_total_variation=0.25,
    name="publish_payments")


@contract(requires=_payments.requires,
          ensures=_payments.ensures,
          name="publish_payments")
def publish_payments(rows: list):
    """Publish the payment method column of a scored batch.
    The schema can stay perfect while the labels move: an
    upstream rename invents a method no encoder was fitted
    on, a filter retires wallet and its segment reports
    read zero instead of missing, or the mix walks toward
    card with no label new or missing. The contract states
    how far this batch may sit from the reference batch,
    in unseen share, vanished share, and total variation
    distance, and fails with the column and the evidence
    when it moves further. The bounds are the contract,
    not a significance test."""
    return [{"pay": row["pay"]} for row in rows]


# Next token candidates for two prompts, probabilities summing
# to 1 per prompt. Nucleus truncation at top_p 0.9 keeps the
# smallest set of highest probability candidates reaching 0.9
# of the mass per prompt and renormalizes the kept values to
# sum to 1. Dropping the candidate that crosses 0.9 samples
# from less mass than stated, keeping one more samples from
# more, and forgetting to renormalize leaves the kept values
# summing to the kept mass, so a sampler or a logprob computed
# from them is biased with no error anywhere.
NEXT_TOKEN_CANDIDATES = [
    {"prompt": "prompt-1", "token": "the", "prob": 0.50},
    {"prompt": "prompt-1", "token": "a", "prob": 0.30},
    {"prompt": "prompt-1", "token": "one", "prob": 0.12},
    {"prompt": "prompt-1", "token": "this", "prob": 0.08},
    {"prompt": "prompt-2", "token": "yes", "prob": 0.45},
    {"prompt": "prompt-2", "token": "no", "prob": 0.45},
    {"prompt": "prompt-2", "token": "maybe", "prob": 0.10},
]

_nucleus = nucleus_contract(
    renormalized_col="renorm", group_col="prompt",
    top_p=0.9, name="truncate_nucleus")


def _truncate_nucleus_ensures(rows, result):
    # Nucleus alone judges the output against the
    # probabilities the output itself carries, so a step
    # that rewrites the probabilities and truncates the
    # rewrite would pass. Conservation is the other half,
    # as in the rolling and lag examples above.
    if not isinstance(result, list) \
            or len(result) != len(rows):
        return False
    if any({key: row[key] for key in rows[i]} != rows[i]
           for i, row in enumerate(result)):
        return False
    return _nucleus.ensures(rows, result)


@contract(requires=_nucleus.requires,
          ensures=_truncate_nucleus_ensures,
          name="truncate_nucleus")
def truncate_nucleus(rows: list):
    """Truncate each prompt's candidates to the nucleus at
    top_p 0.9 and renormalize. The contract recomputes the
    kept mass, the boundary candidate, and every
    renormalized value, so dropping the crossing candidate,
    keeping one candidate too many, keeping a low
    probability candidate over a higher one, and forgetting
    to renormalize fail naming the prompt and the masses
    instead of quietly sampling from a different
    distribution than the one stated."""
    kept_rows = set()
    prompts = {}
    for i, row in enumerate(rows):
        prompts.setdefault(row["prompt"], []).append(i)
    for indexes in prompts.values():
        mass = 0.0
        for i in sorted(indexes,
                        key=lambda j: -rows[j]["prob"]):
            if mass >= 0.9:
                break
            kept_rows.add(i)
            mass += rows[i]["prob"]
    kept_mass = {}
    for i in kept_rows:
        prompt = rows[i]["prompt"]
        kept_mass[prompt] = kept_mass.get(prompt, 0.0) \
            + rows[i]["prob"]
    return [{**row,
             "kept": i in kept_rows,
             "renorm": (row["prob"]
                        / kept_mass[row["prompt"]]
                        if i in kept_rows else 0.0)}
            for i, row in enumerate(rows)]


# A grammar constrained decoding trace for a small JSON
# object. The grammar states which tokens may continue each
# state; the mask forbids the rest before sampling, so a
# token the model prefers but the grammar forbids (the colon
# at the key step, the closing brace before a value) carries
# zero probability after masking however high its raw logit
# was. Temperature and top-p run after the mask. The mask is
# recomputed for every state and pinned to the schema
# version, forced tokens (the opening brace, the colon, EOS)
# carry logprob zero, and EOS is reachable from every state
# inside the token budget.
JSON_SCHEMA_VERSION = "json-v1"
JSON_MAX_TOKENS = 12
JSON_TRANSITIONS = {
    "start": {"{": "key_or_end"},
    "key_or_end": {'"name"': "colon_name",
                   '"age"': "colon_age",
                   "}": "end"},
    "colon_name": {":": "name_value"},
    "colon_age": {":": "age_value"},
    "name_value": {'"ada"': "comma_or_end",
                   '"grace"': "comma_or_end"},
    "age_value": {"36": "comma_or_end",
                  "41": "comma_or_end"},
    "comma_or_end": {",": "key_or_end", "}": "end"},
    "end": {"<eos>": "done"},
    "done": {},
}
JSON_STEPS = [
    {"state": "start", "allowed": ["{"],
     "sampled": "{",
     "raw_logits": {"{": 1.0, '"name"': 2.0, "}": 0.0}},
    {"state": "key_or_end",
     "allowed": ['"name"', '"age"', "}"],
     "sampled": '"name"',
     "raw_logits": {'"name"': 2.0, '"age"': 1.0,
                    "}": -1.0, ":": 5.0}},
    {"state": "colon_name", "allowed": [":"],
     "sampled": ":",
     "raw_logits": {":": 0.5, '"ada"': 3.0}},
    {"state": "name_value",
     "allowed": ['"ada"', '"grace"'],
     "sampled": '"ada"',
     "raw_logits": {'"ada"': 1.5, '"grace"': 0.5,
                    "}": 4.0}},
    {"state": "comma_or_end", "allowed": [",", "}"],
     "sampled": "}",
     "raw_logits": {",": 0.0, "}": 1.0,
                    '"age"': 2.5}},
    {"state": "end", "allowed": ["<eos>"],
     "sampled": "<eos>",
     "raw_logits": {"<eos>": 0.0, "{": 3.0}},
]

_constrained = constrained_decoding_contract(
    JSON_SCHEMA_VERSION, JSON_MAX_TOKENS,
    transitions=JSON_TRANSITIONS,
    name="apply_grammar_mask")


def _apply_grammar_mask_ensures(rows, result):
    # The constrained decoding contract judges the trace
    # it is handed, so a step that rewrites the state,
    # the allowed set, or the sampled token and then
    # masks the rewrite would pass. Conservation is the
    # other half, as in the nucleus example above.
    if not isinstance(result, list) \
            or len(result) != len(rows):
        return False
    if any({key: row[key] for key in rows[i]} != rows[i]
           for i, row in enumerate(result)):
        return False
    return _constrained.ensures(rows, result)


@contract(requires=_constrained.requires,
          ensures=_apply_grammar_mask_ensures,
          name="apply_grammar_mask")
def apply_grammar_mask(rows: list):
    """Apply the grammar mask before sampling and state
    the evidence: the pipeline order, the mask version
    pinned to the schema version, the state each mask was
    computed for, and the probabilities after masking, in
    which masked tokens carry zero however high their raw
    logit was. The contract fails naming each violation
    when the mask runs after sampling, temperature or
    top-p runs before the mask, the mask is stale or
    built for another schema version, a reachable state
    dead-ends or cannot reach EOS inside the budget, a
    masked token is sampled, or a forced token is counted
    at its unmasked logprob."""
    trace = []
    for row in rows:
        allowed = list(row["allowed"])
        weights = {token: math.exp(row["raw_logits"][token])
                   for token in allowed}
        total = sum(weights.values())
        probs = {token: (weights[token] / total
                         if token in weights else 0.0)
                 for token in row["raw_logits"]}
        trace.append({
            **row,
            "order": ["mask", "temperature", "top_p",
                      "sample"],
            "mask_version": JSON_SCHEMA_VERSION,
            "mask_state": row["state"],
            "probs": probs,
            "forced": len(allowed) == 1,
            "logprob": math.log(probs[row["sampled"]]),
            "next_state": JSON_TRANSITIONS[
                row["state"]][row["sampled"]],
        })
    return trace


# A LoRA adapter merged into a small base model. The adapter
# targets the query and value projections at rank 2 with alpha
# 4, so the scaling is 2. Merging folds scaling times B at A
# into each base weight and switches the adapter off, so
# serving applies the update once. Unmerging subtracts the
# same update and restores the base exactly. The record is
# pinned to the base model and tokenizer revisions the
# adapter was trained against, with dtype and device stated,
# so a merge into a newer checkpoint fails instead of
# serving weights that were never trained together.
LORA_BASE_REVISION = "base-v7"
LORA_TOKENIZER_REVISION = "tok-v3"
LORA_RANK = 2
LORA_ALPHA = 4
LORA_TARGET_MODULES = ["q_proj", "v_proj"]
LORA_DTYPE = "float32"
LORA_DEVICE = "cpu"
LORA_SPEC = {
    "base_model_revision": LORA_BASE_REVISION,
    "tokenizer_revision": LORA_TOKENIZER_REVISION,
    "rank": LORA_RANK,
    "alpha": LORA_ALPHA,
    "target_modules": list(LORA_TARGET_MODULES),
    "dtype": LORA_DTYPE,
    "device": LORA_DEVICE,
    "modules": [
        {"name": "q_proj",
         "base": [[1.0, 0.5], [0.0, 2.0]],
         "lora_a": [[0.1, -0.2], [0.3, 0.4]],
         "lora_b": [[1.0, 0.0], [0.5, -1.0]]},
        {"name": "v_proj",
         "base": [[0.25, -1.0], [1.5, 0.75]],
         "lora_a": [[-0.1, 0.2], [0.05, 0.1]],
         "lora_b": [[0.0, 2.0], [1.0, 0.5]]},
    ],
}

_lora = lora_merge_contract(
    LORA_BASE_REVISION, LORA_TOKENIZER_REVISION,
    LORA_RANK, LORA_ALPHA, LORA_TARGET_MODULES,
    LORA_DTYPE, LORA_DEVICE, name="merge_lora_adapter")


def _merge_lora_ensures(spec, result):
    # The merge contract judges the record it is handed,
    # so a merge that rewrites the base or adapter
    # weights and then merges the rewrite would pass.
    # Conservation of the input weights and stated
    # metadata is the other half, as in the examples
    # above.
    if not isinstance(result, dict):
        return False
    for field in ("base_model_revision",
                  "tokenizer_revision", "rank", "alpha",
                  "target_modules", "dtype", "device"):
        if result.get(field) != spec.get(field):
            return False
    given = {entry["name"]: entry
             for entry in spec["modules"]}
    produced = result.get("modules")
    if not isinstance(produced, list) \
            or len(produced) != len(given):
        return False
    for entry in produced:
        source = given.get(entry.get("name"))
        if source is None:
            return False
        for field in ("base", "lora_a", "lora_b"):
            if entry.get(field) != source[field]:
                return False
    return _lora.ensures(spec, result)


@contract(requires=_lora.requires,
          ensures=_merge_lora_ensures,
          name="merge_lora_adapter")
def merge_lora_adapter(spec: dict):
    """Merge a LoRA adapter into the base weights and
    state the evidence: the revisions, rank, alpha,
    scaling, target modules, dtype, and device, the
    merged weight as base plus alpha over rank times B
    at A, the unmerged weight restored to the base, and
    the adapter switched off so serving cannot apply
    the update twice. The contract fails naming each
    violation when the scaling is wrong, the merge is
    pinned to the wrong revision, unmerging does not
    restore the base, or the adapter stays active."""
    scaling = spec["alpha"] / spec["rank"]
    modules = []
    for entry in spec["modules"]:
        base = entry["base"]
        lora_a = entry["lora_a"]
        lora_b = entry["lora_b"]
        merged = [
            [base[i][j] + scaling * sum(
                lora_b[i][k] * lora_a[k][j]
                for k in range(spec["rank"]))
             for j in range(len(base[i]))]
            for i in range(len(base))]
        modules.append({
            "name": entry["name"],
            "base": [list(row) for row in base],
            "lora_a": [list(row) for row in lora_a],
            "lora_b": [list(row) for row in lora_b],
            "merged": merged,
            "unmerged": [list(row) for row in base],
        })
    return {
        "base_model_revision":
            spec["base_model_revision"],
        "tokenizer_revision":
            spec["tokenizer_revision"],
        "rank": spec["rank"],
        "alpha": spec["alpha"],
        "scaling": scaling,
        "target_modules": list(spec["target_modules"]),
        "dtype": spec["dtype"],
        "device": spec["device"],
        "merged": True,
        "adapter_active": False,
        "modules": modules,
    }


# Speculative decoding with a small draft model. The draft
# proposes three tokens per round and the target scores them in
# one pass. Round one accepts the first draft token, rejects the
# second because its uniform draw sits above min(1, p over q),
# resamples the replacement from the residual distribution, and
# discards the third draft token unexamined. Round two accepts
# all three and adds the bonus token the target pass already
# scored. Emitted tokens are the accepted prefix plus exactly
# one token per round, and positions run consecutively, so the
# output stays target distributed while the draft does the
# proposing.
SPEC_DRAFT_REVISION = "draft-v2"
SPEC_TARGET_REVISION = "target-v5"
SPEC_TOKENIZER_REVISION = "tok-v3"
SPEC_GAMMA = 3
SPEC_SPEC = {
    "draft_model_revision": SPEC_DRAFT_REVISION,
    "target_model_revision": SPEC_TARGET_REVISION,
    "tokenizer_revision": SPEC_TOKENIZER_REVISION,
    "gamma": SPEC_GAMMA,
    "rounds": [
        {"start_position": 10,
         "draft_tokens": [11, 12, 13],
         "steps": [
             {"draft_dist": {11: 0.5, 12: 0.5},
              "target_dist": {11: 0.6, 12: 0.4},
              "uniform": 0.9},
             {"draft_dist": {12: 0.8, 14: 0.2},
              "target_dist": {12: 0.2, 14: 0.8},
              "uniform": 0.5},
         ],
         "resample_uniform": 0.3,
         "bonus_target_dist": {18: 0.7, 19: 0.3},
         "bonus_uniform": 0.2},
        {"start_position": 12,
         "draft_tokens": [15, 16, 17],
         "steps": [
             {"draft_dist": {15: 0.4, 16: 0.6},
              "target_dist": {15: 0.5, 16: 0.5},
              "uniform": 0.9},
             {"draft_dist": {16: 0.5, 17: 0.5},
              "target_dist": {16: 0.4, 17: 0.6},
              "uniform": 0.5},
             {"draft_dist": {17: 0.3, 18: 0.7},
              "target_dist": {17: 0.6, 18: 0.4},
              "uniform": 0.99},
         ],
         "resample_uniform": 0.3,
         "bonus_target_dist": {18: 0.7, 19: 0.3},
         "bonus_uniform": 0.2},
    ],
}

_speculative = speculative_decoding_contract(
    SPEC_DRAFT_REVISION, SPEC_TARGET_REVISION,
    SPEC_TOKENIZER_REVISION, SPEC_GAMMA,
    name="run_speculative_decoding")


def _pick_from(dist, uniform):
    # Inverse cumulative distribution over tokens in repr
    # order, so the same uniform picks the same token in
    # every process.
    cumulative = 0.0
    chosen = None
    for token in sorted(dist, key=repr):
        chosen = token
        cumulative += dist[token]
        if uniform < cumulative:
            return token
    return chosen


def _speculative_ensures(spec, result):
    # The contract judges the trace it is handed, so a run
    # that rewrites the proposed tokens and then verifies
    # the rewrite would pass. Conservation of the stated
    # revisions, gamma, and draft tokens is the other half,
    # as in the examples above.
    if not isinstance(result, dict):
        return False
    for field in ("draft_model_revision",
                  "target_model_revision",
                  "tokenizer_revision", "gamma"):
        if result.get(field) != spec.get(field):
            return False
    given = spec.get("rounds") or []
    produced = result.get("rounds")
    if not isinstance(produced, list) \
            or len(produced) != len(given):
        return False
    for source, entry in zip(given, produced):
        if entry.get("draft_tokens") \
                != source.get("draft_tokens"):
            return False
        if entry.get("start_position") \
                != source.get("start_position"):
            return False
    return _speculative.ensures(spec, result)


@contract(requires=_speculative.requires,
          ensures=_speculative_ensures,
          name="run_speculative_decoding")
def run_speculative_decoding(spec: dict):
    """Run draft and target rounds and state the evidence:
    the revisions, sampling mode, and gamma, per round the
    start position and draft tokens, one step per examined
    draft token with both distributions, the uniform draw,
    and the accepted flag from min(1, p over q), the
    residual distribution and resampled token after a
    rejection, the bonus target distribution and bonus
    token when every draft token is accepted, and the
    emitted tokens as the accepted prefix plus one. The
    contract fails naming each violation when a rejection
    is accepted anyway, the replacement comes from outside
    the residual, a discarded token is emitted, or the
    bonus token is dropped."""
    rounds = []
    for source in spec["rounds"]:
        start = source["start_position"]
        draft_tokens = list(source["draft_tokens"])
        steps = []
        accepted_prefix = []
        entry = {"start_position": start,
                 "draft_tokens": draft_tokens}
        replacement = None
        for index, given in enumerate(source["steps"]):
            token = draft_tokens[index]
            draft_dist = dict(given["draft_dist"])
            target_dist = dict(given["target_dist"])
            uniform = given["uniform"]
            threshold = min(
                1.0,
                target_dist.get(token, 0.0)
                / draft_dist[token])
            accepted = uniform < threshold
            steps.append({
                "position": start + index,
                "draft_token": token,
                "draft_dist": draft_dist,
                "target_dist": target_dist,
                "uniform": uniform,
                "accepted": accepted,
            })
            if accepted:
                accepted_prefix.append(token)
                continue
            residual = {}
            mass = 0.0
            for cand in set(draft_dist) | set(target_dist):
                diff = target_dist.get(cand, 0.0) \
                    - draft_dist.get(cand, 0.0)
                if diff > 0:
                    residual[cand] = diff
                    mass += diff
            residual = {cand: prob / mass
                        for cand, prob in residual.items()}
            entry["residual_dist"] = residual
            replacement = _pick_from(
                residual, source["resample_uniform"])
            entry["resampled_token"] = replacement
            break
        if replacement is None:
            bonus_dist = dict(source["bonus_target_dist"])
            entry["bonus_target_dist"] = bonus_dist
            replacement = _pick_from(
                bonus_dist, source["bonus_uniform"])
            entry["bonus_token"] = replacement
        entry["steps"] = steps
        entry["emitted_tokens"] = accepted_prefix \
            + [replacement]
        rounds.append(entry)
    return {
        "draft_model_revision":
            spec["draft_model_revision"],
        "target_model_revision":
            spec["target_model_revision"],
        "tokenizer_revision": spec["tokenizer_revision"],
        "mode": "sampling",
        "gamma": spec["gamma"],
        "rounds": rounds,
    }


# Prefix (KV) cache with a shared system prompt. Three
# requests open with the same four tokens, two of them share
# the next four as well, and each ends with its own partial
# block. The builder stores each full prefix block once,
# keyed by its parent hash and tokens, counts references
# across the live requests, and flags a block as a cache hit
# only when it was already resident before the request
# started, so hits form a leading prefix and cached tokens
# recompute from them. Partial blocks are never shared and
# stay writable by their one request; full blocks are not
# writable, so a later append copies on write instead of
# writing into a shared prefix.
PREFIX_MODEL_REVISION = "model-v7"
PREFIX_TOKENIZER_REVISION = "tok-v3"
PREFIX_BLOCK_SIZE = 4
PREFIX_CAPACITY_BLOCKS = 16
PREFIX_SPEC = {
    "model_revision": PREFIX_MODEL_REVISION,
    "tokenizer_revision": PREFIX_TOKENIZER_REVISION,
    "block_size": PREFIX_BLOCK_SIZE,
    "capacity_blocks": PREFIX_CAPACITY_BLOCKS,
    "requests": [
        {"request_id": "req-1",
         "token_ids": [10, 11, 12, 13, 20, 21, 22, 23,
                       30, 31]},
        {"request_id": "req-2",
         "token_ids": [10, 11, 12, 13, 20, 21, 22, 23,
                       40, 41, 42]},
        {"request_id": "req-3",
         "token_ids": [10, 11, 12, 13, 50, 51]},
    ],
    "evictions": [],
}

_prefix_cache = prefix_cache_contract(
    PREFIX_MODEL_REVISION, PREFIX_TOKENIZER_REVISION,
    PREFIX_BLOCK_SIZE, PREFIX_CAPACITY_BLOCKS,
    name="build_prefix_cache")


def _prefix_ensures(spec, result):
    # The contract judges the snapshot it is handed, so a
    # builder that rewrites the requests and then audits the
    # rewrite would pass. Conservation of the stated
    # revisions, geometry, and request tokens is the other
    # half, as in the examples above.
    if not isinstance(result, dict):
        return False
    for field in ("model_revision", "tokenizer_revision",
                  "block_size", "capacity_blocks"):
        if result.get(field) != spec.get(field):
            return False
    given = spec.get("requests") or []
    produced = result.get("requests")
    if not isinstance(produced, list) \
            or len(produced) != len(given):
        return False
    for source, entry in zip(given, produced):
        if entry.get("request_id") \
                != source.get("request_id"):
            return False
        if entry.get("token_ids") \
                != source.get("token_ids"):
            return False
    return _prefix_cache.ensures(spec, result)


@contract(requires=_prefix_cache.requires,
          ensures=_prefix_ensures,
          name="build_prefix_cache")
def build_prefix_cache(spec: dict):
    """Allocate a paged prefix cache snapshot for the stated
    requests: each full block is stored once under its
    parent hash and tokens and shared by reference count, a
    block resident before a request started is flagged a
    cache hit, partial tail blocks stay private and
    writable, and cached and computed token counts state
    what the hits saved. The contract fails naming each
    violation when a prefix is stored twice, a reference
    count drifts from the live requests, a hit is claimed
    past a miss, or a block still in use is evicted."""
    block_size = spec["block_size"]
    blocks = []
    resident = {}
    requests = []
    for source in spec["requests"]:
        tokens = list(source["token_ids"])
        entries = []
        parent_hash = None
        leading_hits = 0
        still_leading = True
        for start in range(0, len(tokens), block_size):
            chunk = tokens[start:start + block_size]
            prefix_hash = zlib.crc32(
                repr((parent_hash, chunk)).encode())
            key = (parent_hash, tuple(chunk))
            # Only full blocks are resident for reuse; a
            # partial tail belongs to this request alone.
            if len(chunk) == block_size \
                    and key in resident:
                block = resident[key]
                hit = True
            else:
                block = {
                    "block_id": len(blocks),
                    "token_ids": list(chunk),
                    "ref_count": 0,
                    "prefix_hash": prefix_hash,
                    "parent_hash": parent_hash,
                    "writable": len(chunk) < block_size,
                }
                blocks.append(block)
                if len(chunk) == block_size:
                    resident[key] = block
                hit = False
            block["ref_count"] += 1
            if hit and still_leading:
                leading_hits += 1
            else:
                still_leading = False
            entries.append({"block_id": block["block_id"],
                            "cache_hit": hit})
            parent_hash = prefix_hash
        cached = leading_hits * block_size
        requests.append({
            "request_id": source["request_id"],
            "token_ids": tokens,
            "blocks": entries,
            "cached_tokens": cached,
            "computed_tokens": len(tokens) - cached,
        })
    return {
        "model_revision": spec["model_revision"],
        "tokenizer_revision": spec["tokenizer_revision"],
        "block_size": block_size,
        "capacity_blocks": spec["capacity_blocks"],
        "blocks": blocks,
        "requests": requests,
        "evictions": list(spec.get("evictions") or []),
    }


# Mixture of experts routing with a capacity limit. Eight
# tokens route to their top two of four experts at a
# capacity factor of 1.0, so each expert buffer holds four
# assignments. The first two experts are each chosen by
# five tokens, so the last assignment to each is dropped
# under admission in token order, while the other two
# experts admit everything routed to them. The builder
# renormalizes the selected router probabilities into gate
# weights, states each admitted assignment slot in its
# expert buffer and None for a dropped assignment, and
# states the admitted load per expert, the admitted and
# dropped counts, and the auxiliary load balancing loss
# recomputed from the assigned fractions and mean router
# probabilities.
MOE_MODEL_REVISION = "model-v7"
MOE_TOKENIZER_REVISION = "tok-v3"
MOE_NUM_EXPERTS = 4
MOE_TOP_K = 2
MOE_CAPACITY_FACTOR = 1.0
MOE_SPEC = {
    "model_revision": MOE_MODEL_REVISION,
    "tokenizer_revision": MOE_TOKENIZER_REVISION,
    "num_experts": MOE_NUM_EXPERTS,
    "top_k": MOE_TOP_K,
    "capacity_factor": MOE_CAPACITY_FACTOR,
    "tokens": [
        {"token_id": "tok-0",
         "router_probs": [0.55, 0.25, 0.12, 0.08]},
        {"token_id": "tok-1",
         "router_probs": [0.50, 0.30, 0.10, 0.10]},
        {"token_id": "tok-2",
         "router_probs": [0.45, 0.20, 0.25, 0.10]},
        {"token_id": "tok-3",
         "router_probs": [0.60, 0.15, 0.15, 0.10]},
        {"token_id": "tok-4",
         "router_probs": [0.40, 0.35, 0.15, 0.10]},
        {"token_id": "tok-5",
         "router_probs": [0.10, 0.20, 0.50, 0.20]},
        {"token_id": "tok-6",
         "router_probs": [0.10, 0.10, 0.30, 0.50]},
        {"token_id": "tok-7",
         "router_probs": [0.05, 0.15, 0.25, 0.55]},
    ],
}

_moe_routing = moe_routing_contract(
    MOE_MODEL_REVISION, MOE_TOKENIZER_REVISION,
    MOE_NUM_EXPERTS, MOE_TOP_K, MOE_CAPACITY_FACTOR,
    name="route_moe_tokens")


def _moe_ensures(spec, result):
    # The contract judges the batch it is handed, so a
    # router that rewrites the probabilities and then
    # audits the rewrite would pass. Conservation of the
    # stated revisions, geometry, token ids, and router
    # probabilities is the other half, as in the examples
    # above.
    if not isinstance(result, dict):
        return False
    for field in ("model_revision", "tokenizer_revision",
                  "num_experts", "top_k",
                  "capacity_factor"):
        if result.get(field) != spec.get(field):
            return False
    given = spec.get("tokens") or []
    produced = result.get("tokens")
    if not isinstance(produced, list) \
            or len(produced) != len(given):
        return False
    for source, entry in zip(given, produced):
        if entry.get("token_id") \
                != source.get("token_id"):
            return False
        if entry.get("router_probs") \
                != source.get("router_probs"):
            return False
    # The routing statement is the one the spec states,
    # so the same builder routes a top one batch or a
    # larger expert pool under its own stated geometry.
    statement = moe_routing_contract(
        spec["model_revision"],
        spec["tokenizer_revision"], spec["num_experts"],
        spec["top_k"], spec["capacity_factor"])
    return statement.ensures(spec, result)


@contract(requires=_moe_routing.requires,
          ensures=_moe_ensures,
          name="route_moe_tokens")
def route_moe_tokens(spec: dict):
    """Route a batch of tokens to their top k experts
    under capacity: assignments in descending router
    probability order, gate weights renormalized over the
    selected mass, admission in token order until each
    expert buffer fills and the rest dropped, with the
    expert loads, admitted and dropped counts, and
    auxiliary load balancing loss stated from the
    assignments. The contract fails naming each violation
    when a token routes outside its top k, a gate weight
    skips the renormalization, an expert admits past
    capacity, or a load summary hides an overloaded
    expert."""
    num_experts = spec["num_experts"]
    top_k = spec["top_k"]
    capacity_factor = spec["capacity_factor"]
    sources = spec["tokens"]
    exact = capacity_factor * len(sources) * top_k \
        / num_experts
    capacity = max(1, math.ceil(exact))
    loads = [0] * num_experts
    assigned = [0] * num_experts
    admitted_total = 0
    dropped_total = 0
    tokens = []
    for source in sources:
        probs = list(source["router_probs"])
        ranked = sorted(range(num_experts),
                        key=lambda expert: (
                            -probs[expert], expert))
        selected = ranked[:top_k]
        mass = sum(probs[expert] for expert in selected)
        assignments = []
        for expert in selected:
            assigned[expert] += 1
            if loads[expert] < capacity:
                slot = loads[expert]
                loads[expert] += 1
                admitted_total += 1
                admitted = True
            else:
                slot = None
                dropped_total += 1
                admitted = False
            assignments.append({
                "expert": expert,
                "weight": probs[expert] / mass,
                "admitted": admitted,
                "slot": slot,
            })
        tokens.append({
            "token_id": source["token_id"],
            "router_probs": probs,
            "assignments": assignments,
        })
    mean_probs = [
        sum(token["router_probs"][expert]
            for token in tokens) / len(tokens)
        for expert in range(num_experts)]
    aux_loss = num_experts * sum(
        (assigned[expert] / (len(tokens) * top_k))
        * mean_probs[expert]
        for expert in range(num_experts))
    return {
        "model_revision": spec["model_revision"],
        "tokenizer_revision": spec["tokenizer_revision"],
        "num_experts": num_experts,
        "top_k": top_k,
        "capacity_factor": capacity_factor,
        "capacity_per_expert": capacity,
        "tokens": tokens,
        "expert_loads": loads,
        "admitted_assignments": admitted_total,
        "dropped_assignments": dropped_total,
        "aux_loss": aux_loss,
    }


# Pipeline parallel schedule with a bubble that has to be
# stated honestly. Four stages stream eight microbatches
# under 1F1B: stage 0 warms up with four forwards, stage 3
# with one, and each stage then alternates one backward
# and one forward before its cooldown backwards, so the
# activations held per stage peak at the warmup count
# instead of at all eight microbatches the way a GPipe
# flush would hold them. The builder runs every event at
# the earliest time its stage order and its activation or
# gradient dependencies allow, then states the makespan,
# idle time, bubble fraction, utilization, peak in flight
# microbatches, peak activation bytes, warmup and
# cooldown counts, gradient scale, and optimizer step
# time recomputed from that trace.
PIPELINE_MODEL_REVISION = "model-v7"
PIPELINE_TOKENIZER_REVISION = "tok-v3"
PIPELINE_SCHEDULE = "1f1b"
PIPELINE_NUM_STAGES = 4
PIPELINE_NUM_MICROBATCHES = 8
PIPELINE_COMM_TIME = 0.5
PIPELINE_FORWARD_TIMES = [3.0, 2.0, 2.0, 1.0]
PIPELINE_BACKWARD_TIMES = [2.0, 2.0, 3.0, 2.0]
PIPELINE_ACTIVATION_BYTES = [1048576, 2097152, 2097152,
                             1048576]
PIPELINE_SPEC = {
    "model_revision": PIPELINE_MODEL_REVISION,
    "tokenizer_revision": PIPELINE_TOKENIZER_REVISION,
    "schedule": PIPELINE_SCHEDULE,
    "num_stages": PIPELINE_NUM_STAGES,
    "num_microbatches": PIPELINE_NUM_MICROBATCHES,
    "comm_time": PIPELINE_COMM_TIME,
    "forward_times": list(PIPELINE_FORWARD_TIMES),
    "backward_times": list(PIPELINE_BACKWARD_TIMES),
    "activation_bytes": list(PIPELINE_ACTIVATION_BYTES),
}

_pipeline_parallel = pipeline_parallel_contract(
    PIPELINE_MODEL_REVISION, PIPELINE_TOKENIZER_REVISION,
    PIPELINE_SCHEDULE, PIPELINE_NUM_STAGES,
    PIPELINE_NUM_MICROBATCHES, PIPELINE_COMM_TIME,
    PIPELINE_FORWARD_TIMES, PIPELINE_BACKWARD_TIMES,
    PIPELINE_ACTIVATION_BYTES,
    name="build_pipeline_schedule")


def _pipeline_ensures(spec, result):
    # The contract judges the trace it is handed, so a
    # builder that rewrites the stage times and then
    # audits the rewrite would pass. Conservation of the
    # stated revisions and geometry is the other half, as
    # in the examples above.
    if not isinstance(result, dict):
        return False
    for field in ("model_revision", "tokenizer_revision",
                  "schedule", "num_stages",
                  "num_microbatches", "comm_time",
                  "forward_times", "backward_times",
                  "activation_bytes"):
        if result.get(field) != spec.get(field):
            return False
    # The schedule statement is the one the spec states,
    # so the same builder runs a GPipe flush or a
    # different stage count under its own stated geometry.
    statement = pipeline_parallel_contract(
        spec["model_revision"], spec["tokenizer_revision"],
        spec["schedule"], spec["num_stages"],
        spec["num_microbatches"], spec["comm_time"],
        spec["forward_times"], spec["backward_times"],
        spec["activation_bytes"])
    return statement.ensures(spec, result)


@contract(requires=_pipeline_parallel.requires,
          ensures=_pipeline_ensures,
          name="build_pipeline_schedule")
def build_pipeline_schedule(spec: dict):
    """Build a GPipe or 1F1B pipeline schedule trace:
    events in the stated phase order per stage, each at
    the earliest start its stage and its activation or
    gradient dependencies allow, with the makespan, idle
    time, bubble fraction, utilization, peak in flight
    microbatches, peak activation bytes, warmup and
    cooldown counts, gradient scale, and optimizer step
    time stated from the trace. The contract fails naming
    each violation when a backward starts before its
    gradient arrives, a bubble or memory peak is stated
    below the schedule, or the optimizer steps before the
    last backward finishes."""
    schedule = spec["schedule"]
    num_stages = spec["num_stages"]
    num_microbatches = spec["num_microbatches"]
    comm_time = spec["comm_time"]
    forward_times = list(spec["forward_times"])
    backward_times = list(spec["backward_times"])
    activation_bytes = list(spec["activation_bytes"])
    sequences = []
    warmup = []
    for stage in range(num_stages):
        if schedule == "gpipe":
            count = num_microbatches
            sequence = (
                [("forward", microbatch)
                 for microbatch in range(num_microbatches)]
                + [("backward", microbatch)
                   for microbatch
                   in range(num_microbatches)])
        else:
            count = min(num_microbatches,
                        num_stages - stage)
            sequence = [("forward", microbatch)
                        for microbatch in range(count)]
            for index in range(num_microbatches - count):
                sequence.append(("backward", index))
                sequence.append(("forward", count + index))
            sequence.extend(
                ("backward", microbatch)
                for microbatch
                in range(num_microbatches - count,
                         num_microbatches))
        warmup.append(count)
        sequences.append(sequence)
    dependencies = {}
    for stage, sequence in enumerate(sequences):
        for position, (phase, microbatch) \
                in enumerate(sequence):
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
                deps.setdefault(
                    (stage, "forward", microbatch), 0.0)
                if stage < num_stages - 1:
                    deps[(stage + 1, "backward",
                          microbatch)] = float(comm_time)
            dependencies[(stage, phase, microbatch)] = deps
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
    events = [
        {"stage": stage, "microbatch": microbatch,
         "phase": phase, "start": start, "end": end}
        for (stage, phase, microbatch), (start, end)
        in sorted(times.items(),
                  key=lambda item: (item[1][0], item[0]))]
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
                (times[(stage, "backward",
                        microbatch)][1], -1))
        points.sort(key=lambda point: (point[0], point[1]))
        held = 0
        peak = 0
        for _when, delta in points:
            held += delta
            peak = max(peak, held)
        peak_inflight.append(peak)
    return {
        "model_revision": spec["model_revision"],
        "tokenizer_revision": spec["tokenizer_revision"],
        "schedule": schedule,
        "num_stages": num_stages,
        "num_microbatches": num_microbatches,
        "comm_time": comm_time,
        "forward_times": forward_times,
        "backward_times": backward_times,
        "activation_bytes": activation_bytes,
        "events": events,
        "makespan": makespan,
        "stage_idle_times": idle,
        "bubble_fraction": sum(idle)
        / (num_stages * makespan),
        "stage_utilizations": [
            busy[stage] / makespan
            for stage in range(num_stages)],
        "peak_inflight": peak_inflight,
        "peak_activation_bytes": [
            peak_inflight[stage]
            * activation_bytes[stage]
            for stage in range(num_stages)],
        "warmup_forwards": list(warmup),
        "cooldown_backwards": list(warmup),
        "gradient_scale": 1.0 / num_microbatches,
        "optimizer_step_time": max(
            times[(stage, "backward", microbatch)][1]
            for stage in range(num_stages)
            for microbatch in range(num_microbatches)),
    }


# Rollout weight sync for reinforcement learning
# post-training. Three rollout workers generate with
# policy version 10 while the trainer steps to 12 and
# then 15, each sync pushing four shards to every
# worker. Under the async pinned policy a trajectory
# that started before a sync finishes on the version it
# started with, and only trajectories starting after a
# worker applied the sync state the new version. One
# trajectory generated at version 10 is admitted at
# trainer step 13, past the stated staleness bound of
# two, so it is dropped and counted dropped. The
# builder states the syncs, shard deliveries, worker
# applies, trajectories, and summaries recomputed from
# them.
ROLLOUT_MODEL_REVISION = "model-v7"
ROLLOUT_TOKENIZER_REVISION = "tok-v3"
ROLLOUT_SYNC_MODE = "async_pinned"
ROLLOUT_NUM_WORKERS = 3
ROLLOUT_NUM_SHARDS = 4
ROLLOUT_WEIGHT_BYTES = 8000000
ROLLOUT_MAX_STALENESS = 2
ROLLOUT_INITIAL_VERSION = 10
ROLLOUT_SYNC_VERSIONS = [12, 15]
ROLLOUT_WEIGHT_SYNC_SPEC = {
    "model_revision": ROLLOUT_MODEL_REVISION,
    "tokenizer_revision": ROLLOUT_TOKENIZER_REVISION,
    "sync_mode": ROLLOUT_SYNC_MODE,
    "num_rollout_workers": ROLLOUT_NUM_WORKERS,
    "num_shards": ROLLOUT_NUM_SHARDS,
    "weight_bytes": ROLLOUT_WEIGHT_BYTES,
    "max_staleness": ROLLOUT_MAX_STALENESS,
    "initial_version": ROLLOUT_INITIAL_VERSION,
    "sync_versions": list(ROLLOUT_SYNC_VERSIONS),
}

_rollout_weight_sync = rollout_weight_sync_contract(
    ROLLOUT_MODEL_REVISION, ROLLOUT_TOKENIZER_REVISION,
    ROLLOUT_SYNC_MODE, ROLLOUT_NUM_WORKERS,
    ROLLOUT_NUM_SHARDS, ROLLOUT_WEIGHT_BYTES,
    ROLLOUT_MAX_STALENESS, ROLLOUT_INITIAL_VERSION,
    name="build_rollout_weight_sync")


def _rollout_sync_ensures(spec, result):
    # The contract judges the record it is handed, so a
    # builder that rewrites the geometry and then audits
    # the rewrite would pass. Conservation of the stated
    # revisions and geometry is the other half, as in
    # the examples above.
    if not isinstance(result, dict):
        return False
    for field in ("model_revision", "tokenizer_revision",
                  "sync_mode", "num_rollout_workers",
                  "num_shards", "weight_bytes",
                  "max_staleness", "initial_version"):
        if result.get(field) != spec.get(field):
            return False
    # The sync statement is the one the spec states, so
    # the same builder runs a barrier sync or a
    # different fleet size under its own stated
    # geometry.
    statement = rollout_weight_sync_contract(
        spec["model_revision"],
        spec["tokenizer_revision"], spec["sync_mode"],
        spec["num_rollout_workers"], spec["num_shards"],
        spec["weight_bytes"], spec["max_staleness"],
        spec["initial_version"])
    return statement.ensures(spec, result)


@contract(requires=_rollout_weight_sync.requires,
          ensures=_rollout_sync_ensures,
          name="build_rollout_weight_sync")
def build_rollout_weight_sync(spec: dict):
    """Build a rollout weight sync record: syncs chain
    from the initial version to each stated sync
    version, every worker receives every shard with the
    trainer checksum and applies after its last shard
    arrived, trajectories state the version their
    worker had applied when they started, and admission
    follows the staleness bound exactly, with the
    summaries stated from the record. The contract
    fails naming each violation when a worker applies
    before its shards complete, a trajectory claims a
    version before its worker applied it, or stale work
    is admitted past the bound."""
    num_workers = spec["num_rollout_workers"]
    num_shards = spec["num_shards"]
    weight_bytes = spec["weight_bytes"]
    max_staleness = spec["max_staleness"]
    shard_bytes = weight_bytes // num_shards
    versions = [spec["initial_version"]] \
        + list(spec["sync_versions"])
    syncs = []
    trajectories = []
    next_id = 0
    phase_start = 0.0
    for phase, version in enumerate(versions):
        # Two trajectories per worker in this phase,
        # admitted one and two trainer steps after
        # their policy version, capped by the stated
        # staleness bound.
        for worker in range(num_workers):
            for offset, lag in (
                    (0.0, min(1, max_staleness)),
                    (1.0, min(2, max_staleness))):
                trajectories.append({
                    "trajectory_id": next_id,
                    "worker": worker,
                    "policy_version": version,
                    "started_at": phase_start + offset,
                    "finished_at":
                        phase_start + offset + 3.0,
                    "trainer_step_at_admission":
                        version + lag,
                    "admitted": True,
                })
                next_id += 1
        if phase == 0:
            # One trajectory admitted past the bound,
            # stated dropped and counted dropped.
            trajectories.append({
                "trajectory_id": next_id,
                "worker": 0,
                "policy_version": version,
                "started_at": phase_start,
                "finished_at": phase_start + 2.0,
                "trainer_step_at_admission":
                    version + max_staleness + 1,
                "admitted": False,
            })
            next_id += 1
        if phase == len(versions) - 1:
            break
        target = versions[phase + 1]
        sync_start = phase_start + 4.0
        shards = []
        workers = []
        for worker in range(num_workers):
            last_arrival = sync_start
            for shard in range(num_shards):
                arrived = sync_start \
                    + 0.25 * (shard + 1) \
                    + 0.1 * worker
                last_arrival = max(last_arrival, arrived)
                shards.append({
                    "worker": worker,
                    "shard": shard,
                    "bytes": shard_bytes,
                    "checksum":
                        f"v{target}-shard{shard}",
                    "received_at": arrived,
                })
            workers.append({
                "worker": worker,
                "applied_version": target,
                "applied_at": last_arrival + 0.5,
                "checksum": f"v{target}-full",
            })
        completed = max(entry["applied_at"]
                        for entry in workers)
        syncs.append({
            "sync_id": phase,
            "from_version": version,
            "to_version": target,
            "trainer_checksum": f"v{target}-full",
            "trainer_shard_checksums": [
                f"v{target}-shard{shard}"
                for shard in range(num_shards)],
            "started_at": sync_start,
            "completed_at": completed,
            "shards": shards,
            "workers": workers,
        })
        if spec["sync_mode"] == "async_pinned":
            # A trajectory that started before the sync
            # finishes after it, pinned to the version
            # it started with.
            trajectories.append({
                "trajectory_id": next_id,
                "worker": 0,
                "policy_version": version,
                "started_at": sync_start - 1.0,
                "finished_at": completed + 1.3,
                "trainer_step_at_admission":
                    version + min(2, max_staleness),
                "admitted": True,
            })
            next_id += 1
        phase_start = completed + 0.3
    admitted = [entry for entry in trajectories
                if entry["admitted"]]
    staleness = [
        entry["trainer_step_at_admission"]
        - entry["policy_version"] for entry in admitted]
    return {
        "model_revision": spec["model_revision"],
        "tokenizer_revision":
            spec["tokenizer_revision"],
        "sync_mode": spec["sync_mode"],
        "num_rollout_workers": num_workers,
        "num_shards": num_shards,
        "weight_bytes": weight_bytes,
        "max_staleness": max_staleness,
        "initial_version": spec["initial_version"],
        "syncs": syncs,
        "trajectories": trajectories,
        "sync_count": len(syncs),
        "final_worker_versions":
            [versions[-1]] * num_workers,
        "admitted_trajectories": len(admitted),
        "dropped_trajectories":
            len(trajectories) - len(admitted),
        "max_observed_staleness":
            max(staleness) if staleness else 0,
        "mean_admitted_staleness":
            sum(staleness) / len(staleness)
            if staleness else 0.0,
        "total_bytes_transferred":
            len(syncs) * num_workers * weight_bytes,
    }


# Gradient accumulation windows. Four microbatches of
# eight sequences accumulate into one optimizer step,
# three full windows and a partial final window of two
# microbatches at the end of the epoch. Valid tokens
# vary per microbatch, as padding and masking make them
# do, so under the token mean normalization each
# microbatch votes with its share of the window tokens
# and the partial window scales by its own tokens, not
# by the full accumulation count. Gradients zero before
# each window, clipping runs once on the accumulated
# gradient (two windows clip, two do not), and the
# optimizer steps once per window at the warmup rate
# for that step. The builder states the windows, their
# microbatches, and the summaries recomputed from them.
GRAD_ACCUM_MODEL_REVISION = "model-v7"
GRAD_ACCUM_TOKENIZER_REVISION = "tok-v3"
GRAD_ACCUM_NORMALIZATION = "token_mean"
GRAD_ACCUM_STEPS = 4
GRAD_ACCUM_SEQUENCES = 8
GRAD_ACCUM_MAX_SEQUENCE_LENGTH = 512
GRAD_ACCUM_BASE_LEARNING_RATE = 0.002
GRAD_ACCUM_WARMUP_STEPS = 50
GRAD_ACCUM_MAX_GRAD_NORM = 1.0
GRAD_ACCUM_INITIAL_STEP = 40
GRAD_ACCUM_WINDOW_SIZES = [4, 4, 4, 2]
GRADIENT_ACCUMULATION_SPEC = {
    "model_revision": GRAD_ACCUM_MODEL_REVISION,
    "tokenizer_revision": GRAD_ACCUM_TOKENIZER_REVISION,
    "normalization": GRAD_ACCUM_NORMALIZATION,
    "accumulation_steps": GRAD_ACCUM_STEPS,
    "sequences_per_microbatch": GRAD_ACCUM_SEQUENCES,
    "max_sequence_length":
        GRAD_ACCUM_MAX_SEQUENCE_LENGTH,
    "base_learning_rate": GRAD_ACCUM_BASE_LEARNING_RATE,
    "warmup_steps": GRAD_ACCUM_WARMUP_STEPS,
    "max_grad_norm": GRAD_ACCUM_MAX_GRAD_NORM,
    "initial_optimizer_step": GRAD_ACCUM_INITIAL_STEP,
    "window_sizes": list(GRAD_ACCUM_WINDOW_SIZES),
}

_gradient_accumulation = gradient_accumulation_contract(
    GRAD_ACCUM_MODEL_REVISION,
    GRAD_ACCUM_TOKENIZER_REVISION,
    GRAD_ACCUM_NORMALIZATION, GRAD_ACCUM_STEPS,
    GRAD_ACCUM_SEQUENCES, GRAD_ACCUM_MAX_SEQUENCE_LENGTH,
    GRAD_ACCUM_BASE_LEARNING_RATE,
    GRAD_ACCUM_WARMUP_STEPS, GRAD_ACCUM_MAX_GRAD_NORM,
    GRAD_ACCUM_INITIAL_STEP,
    name="build_gradient_accumulation")


def _gradient_accumulation_ensures(spec, result):
    # The contract judges the record it is handed, so a
    # builder that rewrites the geometry and then audits
    # the rewrite would pass. Conservation of the stated
    # revisions and geometry is the other half, as in
    # the examples above.
    if not isinstance(result, dict):
        return False
    for field in ("model_revision", "tokenizer_revision",
                  "normalization", "accumulation_steps",
                  "sequences_per_microbatch",
                  "max_sequence_length",
                  "base_learning_rate", "warmup_steps",
                  "max_grad_norm",
                  "initial_optimizer_step"):
        if result.get(field) != spec.get(field):
            return False
    # The accumulation statement is the one the spec
    # states, so the same builder runs the microbatch
    # mean normalization or a different window geometry
    # under its own stated geometry.
    statement = gradient_accumulation_contract(
        spec["model_revision"],
        spec["tokenizer_revision"],
        spec["normalization"],
        spec["accumulation_steps"],
        spec["sequences_per_microbatch"],
        spec["max_sequence_length"],
        spec["base_learning_rate"],
        spec["warmup_steps"], spec["max_grad_norm"],
        spec["initial_optimizer_step"])
    return statement.ensures(spec, result)


@contract(requires=_gradient_accumulation.requires,
          ensures=_gradient_accumulation_ensures,
          name="build_gradient_accumulation")
def build_gradient_accumulation(spec: dict):
    """Build a gradient accumulation record: windows of
    the stated sizes accumulate microbatches whose
    weights follow the stated normalization over the
    window that ran, gradients zero before each window,
    clipping runs once on the accumulated gradient, and
    the optimizer steps once per window at the warmup
    rate, with the summaries stated from the record.
    The contract fails naming each violation when a
    partial window scales by the full accumulation
    count, the optimizer steps inside a window, or
    clipping is skipped or run per microbatch."""
    steps = spec["accumulation_steps"]
    sequences = spec["sequences_per_microbatch"]
    base_rate = spec["base_learning_rate"]
    warmup = spec["warmup_steps"]
    max_norm = spec["max_grad_norm"]
    initial_step = spec["initial_optimizer_step"]
    windows = []
    microbatch_id = 0
    cursor = 0.0
    total_tokens = 0
    total_loss_sum = 0.0
    norms = [1.6, 0.8, 2.5, 0.5]
    for index, size in enumerate(spec["window_sizes"]):
        zeroed_at = cursor
        entries = []
        for _ in range(size):
            valid = 2600 + (microbatch_id * 137) % 900
            # Valid tokens stay inside the stated
            # geometry however the spec sizes it.
            valid = min(
                valid,
                sequences
                * spec["max_sequence_length"])
            loss_mean = 2.4 - 0.03 * microbatch_id
            started = cursor + 0.1
            entries.append({
                "microbatch_id": microbatch_id,
                "sequences": sequences,
                "valid_tokens": valid,
                "loss_sum": loss_mean * valid,
                "loss_mean": loss_mean,
                "weight": 0.0,
                "scaled_loss": 0.0,
                "optimizer_stepped": False,
                "clipped": False,
                "started_at": started,
                "finished_at": started + 1.0,
            })
            cursor = started + 1.0
            microbatch_id += 1
        window_tokens = sum(
            entry["valid_tokens"] for entry in entries)
        weighted_loss = 0.0
        for entry in entries:
            if spec["normalization"] == "token_mean":
                weight = entry["valid_tokens"] \
                    / window_tokens
            else:
                weight = 1.0 / size
            entry["weight"] = weight
            entry["scaled_loss"] = \
                weight * entry["loss_mean"]
            weighted_loss += entry["scaled_loss"]
            total_loss_sum += entry["loss_sum"]
        total_tokens += window_tokens
        norm_before = norms[index % len(norms)] \
            * max_norm
        coefficient = min(1.0, max_norm / norm_before)
        clipped_at = cursor + 0.1
        step_at = clipped_at + 0.1
        step = initial_step + index
        if warmup:
            rate = base_rate * min(
                1.0, (step + 1) / warmup)
        else:
            rate = base_rate
        windows.append({
            "window_id": index,
            "optimizer_step": step,
            "microbatches": entries,
            "gradient_zeroed_before": True,
            "gradient_zeroed_at": zeroed_at,
            "grad_norm_before_clip": norm_before,
            "clip_coefficient": coefficient,
            "grad_norm_after_clip":
                norm_before * coefficient,
            "clipped_at": clipped_at,
            "optimizer_stepped": True,
            "optimizer_step_at": step_at,
            "learning_rate": rate,
            "microbatch_count": size,
            "valid_tokens": window_tokens,
            "weighted_loss": weighted_loss,
            "partial": size < steps,
        })
        cursor = step_at + 0.1
    microbatches = sum(spec["window_sizes"])
    return {
        "model_revision": spec["model_revision"],
        "tokenizer_revision":
            spec["tokenizer_revision"],
        "normalization": spec["normalization"],
        "accumulation_steps": steps,
        "sequences_per_microbatch": sequences,
        "max_sequence_length":
            spec["max_sequence_length"],
        "base_learning_rate": base_rate,
        "warmup_steps": warmup,
        "max_grad_norm": max_norm,
        "initial_optimizer_step": initial_step,
        "windows": windows,
        "window_count": len(windows),
        "microbatch_count": microbatches,
        "optimizer_steps": len(windows),
        "total_valid_tokens": total_tokens,
        "total_sequences": microbatches * sequences,
        "partial_windows": sum(
            1 for size in spec["window_sizes"]
            if size < steps),
        "mean_loss": total_loss_sum / total_tokens,
        "final_optimizer_step":
            initial_step + len(windows),
        "effective_batch_sequences": steps * sequences,
    }
