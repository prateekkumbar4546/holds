"""Seeded-bug benchmark: can contract checking catch plausible but
wrong implementations?

Eighty-four buggy variants: twelve of the case-study components,
each the kind of mistake a fast implementation makes (rounding
the wrong way, sorting away the median anchor, dropping a chunk
boundary row, and so on), three batch transforms that drift
away from a reference batch while keeping a perfect schema,
three order transforms that break referential integrity against
the customer table, three load transforms that stop
reconciling with the source ledger, three feed transforms
that stop being fresh as of the stated time, three reading
transforms that push values out of their stated domains while
keeping a perfect schema, and three shipment transforms whose
lifecycle stages run out of order while every timestamp stays
plausible on its own, three checkout transforms whose
fields contradict each other while every value stays plausible
on its own, three price transforms whose periods overlap or
leave a coverage gap while every period ends after it starts,
and three meter transforms whose counters reset, jump by a
unit change, or refill while every reading stays plausible
on its own, and three heartbeat transforms that stall and
recover, publish a retry twice, or drop a store entirely
while the latest row still looks fresh, and three schema
migrations that add a required field with no default, rename
a required field, or narrow a type while the new schema still
looks like the last one, and three as-of joins that pick a
future price, the earliest price instead of the latest
eligible one, or a price past its stated tolerance while
every joined timestamp stays plausible on its own, and
three rolling features that center the window on the
current day, borrow history across stores, or fill the
warm-up with zero while every value stays plausible on
its own, and three lag features that forget the shift and
copy the current day, borrow yesterday across stores, or
fill the warm-up with zero, and three payment batches that
rename a method upstream, drop a method entirely, or let
the mix walk toward one method while every label stays
plausible on its own, and three nucleus truncations that
drop the crossing candidate, keep one candidate too many,
or forget to renormalize while every kept probability
stays plausible on its own, and three constrained
decoding traces that sample before masking, reuse a
stale mask, or run a mask built for the previous schema
version while every sampled token stays plausible on
its own, and three LoRA merges that apply alpha instead
of alpha over rank, leave the adapter active after
merging so the update applies twice, or unmerge to the
merged weight instead of restoring the base, and three
speculative decoding traces that accept a rejected draft
token anyway, resample a rejection from outside the
residual distribution, or emit a draft token discarded
after a rejection, three prefix cache snapshots that
store a shared prefix twice, let a reference count drift
from the live requests, or evict a block still in use, and
three mixture of experts routing batches that admit an
assignment past expert capacity, state raw router
probabilities as gate weights without renormalizing, or
route a token to an expert outside its top k, and three
pipeline parallel traces that run a GPipe flush while
naming 1F1B, state a bubble fraction of zero over a
schedule full of idle time, or state half the peak held
activations the trace really holds, and three rollout
weight sync records that leave one worker on the old
version while the summary claims the fleet moved, admit
a trajectory past the staleness bound, or relabel a
trajectory with a version its worker had not applied
when it started, and three gradient accumulation
records that scale a partial final window by the full
accumulation count, step the optimizer inside a
window, or skip clipping on the accumulated gradient.
Each
variant is checked against the same contract as the correct
version. Detection means a concrete counterexample was found.

Run: PYTHONPATH=src:examples python3 benchmarks/seeded_bugs.py
Writes benchmarks/results.json and prints a table.
"""
import json
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..",
                                "examples"))

from holds import (Contract, check, check_as_of_join,
                   check_cadence, check_category_drift,
                   check_domain,
                   check_drift,
                   check_foreign_key, check_freshness,
                   check_implication, check_interval,
                   check_monotonic, check_ordering,
                   check_constrained_decoding,
                   check_lora_merge,
                   check_speculative_decoding,
                   check_prefix_cache,
                   check_moe_routing,
                   check_pipeline_parallel,
                   check_rollout_weight_sync,
                   check_gradient_accumulation,
                   check_lag, check_nucleus, check_reconciliation,
                   check_rolling,
                   check_schema_evolution, ints,
                   lists_of_ints,
                   prove_bounded)
from case_studies import cap_value_cents, repair_quantiles, chunk_rows
from dataframe_contracts import (CHECKOUT_RULES, CHECKOUTS,
                                 CUSTOMERS, EVENT_AS_OF,
                                 EVENTS, HEARTBEAT_STORES,
                                 HEARTBEATS, LEDGER_ORDERS,
                                 METER_VALUES,
                                 METERS, ORDERS,
                                 ORDER_SCHEMA_V1,
                                 PRICE_HISTORY,
                                 PRICE_ORDERS,
                                 PRICES,
                                 JSON_MAX_TOKENS,
                                 JSON_SCHEMA_VERSION,
                                 JSON_STEPS,
                                 JSON_TRANSITIONS,
                                 LORA_ALPHA,
                                 LORA_BASE_REVISION,
                                 LORA_DEVICE, LORA_DTYPE,
                                 LORA_RANK, LORA_SPEC,
                                 LORA_TARGET_MODULES,
                                 LORA_TOKENIZER_REVISION,
                                 NEXT_TOKEN_CANDIDATES,
                                 REFERENCE_PAYMENTS,
                                 READING_SPEC, READINGS,
                                 REFERENCE_MINUTES,
                                 SALES_DAYS,
                                 SHIPMENT_CHAIN, SHIPMENTS,
                                 add_prev_day_sales,
                                 apply_grammar_mask,
                                 add_trailing_sales,
                                 load_orders,
                                 publish_events,
                                 publish_minutes,
                                 publish_orders,
                                 publish_payments,
                                 publish_prices,
                                 publish_checkouts,
                                 publish_heartbeats,
                                 publish_meters,
                                 price_orders,
                                 publish_order_schema,
                                 publish_readings,
                                 publish_shipments,
                                 merge_lora_adapter,
                                 build_prefix_cache,
                                 route_moe_tokens,
                                 build_pipeline_schedule,
                                 build_rollout_weight_sync,
                                 build_gradient_accumulation,
                                 GRADIENT_ACCUMULATION_SPEC,
                                 GRAD_ACCUM_BASE_LEARNING_RATE,
                                 GRAD_ACCUM_INITIAL_STEP,
                                 GRAD_ACCUM_MAX_GRAD_NORM,
                                 GRAD_ACCUM_MAX_SEQUENCE_LENGTH,
                                 GRAD_ACCUM_MODEL_REVISION,
                                 GRAD_ACCUM_NORMALIZATION,
                                 GRAD_ACCUM_SEQUENCES,
                                 GRAD_ACCUM_STEPS,
                                 GRAD_ACCUM_TOKENIZER_REVISION,
                                 GRAD_ACCUM_WARMUP_STEPS,
                                 PIPELINE_ACTIVATION_BYTES,
                                 PIPELINE_BACKWARD_TIMES,
                                 PIPELINE_COMM_TIME,
                                 PIPELINE_FORWARD_TIMES,
                                 PIPELINE_MODEL_REVISION,
                                 PIPELINE_NUM_MICROBATCHES,
                                 PIPELINE_NUM_STAGES,
                                 PIPELINE_SCHEDULE,
                                 PIPELINE_SPEC,
                                 PIPELINE_TOKENIZER_REVISION,
                                 ROLLOUT_INITIAL_VERSION,
                                 ROLLOUT_MAX_STALENESS,
                                 ROLLOUT_MODEL_REVISION,
                                 ROLLOUT_NUM_SHARDS,
                                 ROLLOUT_NUM_WORKERS,
                                 ROLLOUT_SYNC_MODE,
                                 ROLLOUT_TOKENIZER_REVISION,
                                 ROLLOUT_WEIGHT_BYTES,
                                 ROLLOUT_WEIGHT_SYNC_SPEC,
                                 MOE_CAPACITY_FACTOR,
                                 MOE_MODEL_REVISION,
                                 MOE_NUM_EXPERTS, MOE_SPEC,
                                 MOE_TOKENIZER_REVISION,
                                 MOE_TOP_K,
                                 PREFIX_BLOCK_SIZE,
                                 PREFIX_CAPACITY_BLOCKS,
                                 PREFIX_MODEL_REVISION,
                                 PREFIX_SPEC,
                                 PREFIX_TOKENIZER_REVISION,
                                 run_speculative_decoding,
                                 SPEC_DRAFT_REVISION,
                                 SPEC_GAMMA, SPEC_SPEC,
                                 SPEC_TARGET_REVISION,
                                 SPEC_TOKENIZER_REVISION,
                                 truncate_nucleus)

CAP = cap_value_cents.__contract__
QUANT = repair_quantiles.__contract__
CHUNK = chunk_rows.__contract__
MINUTES = publish_minutes.__contract__
ORDERS_CONTRACT = publish_orders.__contract__
LOAD_CONTRACT = load_orders.__contract__
EVENTS_CONTRACT = publish_events.__contract__
READINGS_CONTRACT = publish_readings.__contract__
SHIPMENTS_CONTRACT = publish_shipments.__contract__
CHECKOUTS_CONTRACT = publish_checkouts.__contract__
PRICES_CONTRACT = publish_prices.__contract__
METERS_CONTRACT = publish_meters.__contract__
HEARTBEATS_CONTRACT = publish_heartbeats.__contract__
ORDER_SCHEMA_CONTRACT = publish_order_schema.__contract__
PRICE_ORDERS_CONTRACT = price_orders.__contract__
SALES_CONTRACT = add_trailing_sales.__contract__
PREV_DAY_CONTRACT = add_prev_day_sales.__contract__
PAYMENTS_CONTRACT = publish_payments.__contract__
NUCLEUS_CONTRACT = truncate_nucleus.__contract__
CONSTRAINED_CONTRACT = apply_grammar_mask.__contract__
LORA_CONTRACT = merge_lora_adapter.__contract__
SPEC_CONTRACT = run_speculative_decoding.__contract__
PREFIX_CONTRACT = build_prefix_cache.__contract__
MOE_CONTRACT = route_moe_tokens.__contract__
PIPELINE_CONTRACT = build_pipeline_schedule.__contract__
ROLLOUT_CONTRACT = build_rollout_weight_sync.__contract__
GRAD_ACCUM_CONTRACT = \
    build_gradient_accumulation.__contract__


def cap_rounds_up(equity, bps):
    return -(-equity * bps // 10_000)


def cap_off_by_one(equity, bps):
    return equity * bps // 10_000 + 1


def cap_float(equity, bps):
    return int(equity * (bps / 10_000))


def cap_ignores_bps(equity, bps):
    return equity // 4


def quant_sorts(p10, p50, p90):
    return tuple(sorted((max(0, p10), max(0, p50), max(0, p90))))


def quant_no_clamp(p10, p50, p90):
    med = p50
    return (min(p10, med), med, max(p90, med))


def quant_swaps_tails(p10, p50, p90):
    med = max(0, p50)
    return (min(max(0, p90), med), med, max(p10, med))


def quant_mean_anchor(p10, p50, p90):
    med = max(0, (p10 + p50 + p90) // 3)
    return (min(max(0, p10), med), med, max(p90, med))


def chunk_drops_last(rows, chunk):
    parts = [rows[i:i + chunk]
             for i in range(0, len(rows), chunk)]
    return parts[:-1] if len(parts) > 1 else parts


def chunk_off_by_one(rows, chunk):
    return [rows[i:i + chunk + 1]
            for i in range(0, len(rows), chunk + 1)]


def chunk_reverses(rows, chunk):
    return [rows[i:i + chunk]
            for i in range(0, len(rows), chunk)][::-1]


def chunk_duplicates_boundary(rows, chunk):
    parts = []
    i = 0
    while i < len(rows):
        parts.append(rows[i:i + chunk])
        i += max(1, chunk - 1)
    return parts



def minutes_shifted(rows):
    # A unit change upstream: every value moves, schema intact.
    return [{"minutes": row["minutes"] + 30} for row in rows]


def minutes_drops_slow_half(rows):
    # A filter quietly removes the slow tail of the batch.
    return sorted(rows, key=lambda row: row["minutes"])[:len(rows) // 2]


def minutes_replaced_by_median(rows):
    # A broken imputation fills the column with one value.
    return [{"minutes": 50} for _ in rows]


def drift_report(transform):
    # Drift faults are checked directly against the reference
    # batch, so the counterexample names the column and the PSI
    # instead of a shrunk input batch.
    return check_drift(REFERENCE_MINUTES,
                       transform([dict(row)
                                  for row in REFERENCE_MINUTES]),
                       "minutes", max_psi=0.25,
                       max_normalized_quantile_shift=1.0)


def orders_ids_cast_to_string(rows):
    # An upstream export cast the id column to text; "10" is
    # not customer 10, and an inner join would drop every order.
    return [{**row, "customer_id": str(row["customer_id"])}
            for row in rows]


def orders_for_deleted_customer(rows):
    # Orders arrive for a customer the customer table no longer
    # carries.
    return rows + [{"order_id": 5, "customer_id": 99}]


def orders_customer_blanked(rows):
    # A broken enrichment blanks the reference instead of
    # filling it.
    return [{**row, "customer_id": None} for row in rows]


def foreign_key_report(transform):
    # Referential faults are checked directly against the
    # customer table, so the counterexample names the orphan
    # key instead of a shrunk input batch.
    return check_foreign_key(
        transform([dict(row) for row in ORDERS]), CUSTOMERS,
        "customer_id", parent_key="id", allow_null=False)


def load_drops_a_store(rows):
    # A filter in the load quietly removes one store.
    return [row for row in rows if row["store"] != "b"]


def load_converts_cents_to_dollars(rows):
    # A unit change in the load: cents land as dollars.
    return [{**row, "amount_cents": row["amount_cents"] // 100}
            for row in rows]


def load_runs_twice(rows):
    # A retry appends the whole batch a second time.
    return rows + [dict(row) for row in rows]


def reconciliation_report(transform):
    # Load faults are checked directly against the source
    # ledger, so the counterexample names the store where the
    # two tables part instead of a shrunk input batch.
    return check_reconciliation(
        transform([dict(row) for row in LEDGER_ORDERS]),
        LEDGER_ORDERS, "store", "amount_cents",
        compare_counts=True)


def feed_drops_a_store(rows):
    # One store stops reporting; the other stores keep the
    # latest row young, so the table still looks fresh.
    return [row for row in rows if row["store"] != "c"]


def feed_stalls(rows):
    # The source stops sending and the publish step keeps
    # serving the last batch it received.
    return [{**row, "event_time": row["event_time"] - 120}
            for row in rows]


def feed_clock_runs_ahead(rows):
    # A clock ahead of the stated time dates rows into the
    # future, which would cover for a stalled feed.
    return [{**row, "event_time": row["event_time"] + 30}
            for row in rows]


def freshness_report(transform):
    # Feed faults are checked directly as of the stated time,
    # so the counterexample names the missing store, the stale
    # latest row, or the future-dated row.
    return check_freshness(
        transform([dict(row) for row in EVENTS]),
        "event_time", EVENT_AS_OF, 60, group_cols="store",
        expected_groups=["a", "b", "c"], max_future_skew=5)


def readings_temp_in_fahrenheit(rows):
    # A unit change upstream: Celsius readings land as
    # Fahrenheit, same column, same type, impossible values.
    return [{**row, "temp_c": row["temp_c"] * 9 / 5 + 32}
            for row in rows]


def readings_status_case_changed(rows):
    # A deploy renames the states; no downstream branch handles
    # the new spelling, and the schema still passes.
    return [{**row, "status": row["status"].upper()}
            for row in rows]


def readings_battery_blanked(rows):
    # A broken enrichment blanks the battery column instead of
    # filling it, far past the stated null fraction.
    return [{**row, "battery_pct": None} for row in rows]


def domain_report(transform):
    # Domain faults are checked directly against the stated
    # spec, so the counterexample names the row and column
    # instead of a shrunk input batch.
    return check_domain(
        transform([dict(row) for row in READINGS]), READING_SPEC)


def shipments_delivered_before_shipped(rows):
    # A join picks up the wrong scan: delivery lands before
    # the shipment it belongs to left.
    out = []
    for row in rows:
        row = dict(row)
        if row["delivered_at"] is not None:
            row["shipped_at"], row["delivered_at"] = (
                row["delivered_at"], row["shipped_at"])
        out.append(row)
    return out


def shipments_paid_before_created(rows):
    # One source writes local time and another writes UTC, so
    # payment lands hours before the order was created.
    return [{**row, "paid_at": row["paid_at"] - 1_000}
            for row in rows]


def shipments_delivered_a_month_late(rows):
    # A stale delivery scan lands late, a month after the
    # shipment left, far past the stated week between stages.
    return [{**row,
             "delivered_at": (None if row["delivered_at"] is None
                              else row["delivered_at"] + 50_000)}
            for row in rows]


def ordering_report(transform):
    # Shipment faults are checked directly against the stated
    # chain, so the counterexample names the row and the two
    # stages that part instead of a shrunk input batch.
    return check_ordering(
        transform([dict(row) for row in SHIPMENTS]),
        SHIPMENT_CHAIN)


def checkout_delivered_without_time(rows):
    # An enrichment blanks the delivery time; the status still
    # says delivered.
    return [{**row, "delivered_at": None}
            if row["status"] == "delivered" else row
            for row in rows]


def checkout_refund_above_paid(rows):
    # A currency conversion runs twice on the refund; the
    # refund now exceeds what was paid.
    return [{**row, "refund_cents": row["paid_cents"] * 2}
            if row["refund_cents"] else row
            for row in rows]


def checkout_discount_without_coupon(rows):
    # A join drops the coupon code; the discount stays.
    return [{**row, "coupon_code": None}
            if row["discount_pct"] else row
            for row in rows]


def implication_report(transform):
    # Implication faults are checked directly against the
    # stated rules, so the counterexample names the rule and
    # the row instead of a shrunk input batch.
    return check_implication(
        transform([dict(row) for row in CHECKOUTS]),
        CHECKOUT_RULES)


def prices_period_not_closed(rows):
    # A price change is applied without closing the period
    # before it; two prices are in force on the same days.
    return [{**row, "valid_to": 150}
            if row["product"] == "a"
            and row["valid_from"] == 0 else row
            for row in rows]


def prices_coverage_gap(rows):
    # The successor period starts late; orders in the gap join
    # to no price and vanish.
    return [{**row, "valid_from": 120}
            if row["product"] == "a"
            and row["valid_from"] == 100 else row
            for row in rows]


def prices_successor_after_open_end(rows):
    # A successor is added while the current price is still
    # open-ended; the group now has two current rows.
    return rows + [{"product": "a", "price_cents": 1_300,
                    "valid_from": 300, "valid_to": None}]


def interval_report(transform):
    # Price faults are checked directly against the stated
    # group and coverage, so the counterexample names the
    # product and the two rows that part instead of a shrunk
    # input batch.
    return check_interval(
        transform([dict(row) for row in PRICES]),
        "valid_from", "valid_to", group_cols="product",
        max_gap=0, allow_open_end=True)


def meters_counter_reset(rows):
    # The meter is replaced and its cumulative counter starts
    # near zero; the sequence runs backwards.
    return [{**row, "cumulative_kwh": 40}
            if row["meter"] == "a" and row["day"] == 2
            else row for row in rows]


def meters_unit_change_jump(rows):
    # Readings switch from kilowatt-hours to watt-hours; the
    # counter jumps a thousandfold in one day.
    return [{**row, "cumulative_kwh": row["cumulative_kwh"] * 1000}
            if row["meter"] == "a" and row["day"] == 2
            else row for row in rows]


def meters_quota_refilled(rows):
    # The remaining quota is topped up without a purchase on
    # record; a draining sequence runs backwards.
    return [{**row, "remaining_kwh": 480}
            if row["meter"] == "a" and row["day"] == 2
            else row for row in rows]


def monotonic_report(transform):
    # Meter faults are checked directly against the stated
    # directions and step bound, so the counterexample names
    # the meter and the two rows that part instead of a shrunk
    # input batch.
    return check_monotonic(
        transform([dict(row) for row in METERS]),
        "day", METER_VALUES, group_cols="meter",
        max_step={"cumulative_kwh": 100,
                  "remaining_kwh": 100})


def heartbeats_stall_and_recover(rows):
    # Store a stalls for half the hour, then recovers; its
    # latest row is fresh and only the gap names the hole.
    return [row for row in rows
            if not (row["store"] == "a"
                    and row["minute"] == 30)]


def heartbeats_retry_published_twice(rows):
    # A retry publishes the same heartbeat again; two events
    # for one store sit at the same minute.
    return rows + [{"store": "a", "minute": 30}]


def heartbeats_store_never_reports(rows):
    # Store b never reports; store a alone looks regular.
    return [row for row in rows if row["store"] == "a"]


def cadence_report(transform):
    # Heartbeat faults are checked directly against the
    # stated gaps, expected stores, and window, so the
    # counterexample names the store and the two rows that
    # part instead of a shrunk input batch.
    return check_cadence(
        transform([dict(row) for row in HEARTBEATS]),
        "minute", 15, group_cols="store", min_gap=5,
        expected_groups=HEARTBEAT_STORES, window=(0, 60))


def schema_adds_required_without_default(schema):
    # The migration adds a required currency and forgets the
    # default; readers of the new schema cannot read an order
    # written before the field existed.
    return {**schema, "currency": str}


def schema_renames_status(schema):
    # A tidy rename of a required field. It is a removal beside
    # an addition, so readers on either version break on data
    # written under the other.
    out = {field: spec for field, spec in schema.items()
           if field != "status"}
    out["order_status"] = str
    return out


def schema_narrows_discount(schema):
    # The discount becomes a whole percent; orders written
    # under the old schema carry fractional values a reader of
    # the new schema now rejects.
    return {**schema,
            "discount_pct": {"type": int, "required": False,
                             "nullable": True}}


def schema_evolution_report(transform):
    # Migration faults are checked directly against the old
    # schema, so the counterexample names each breaking change
    # with its field instead of a shrunk input schema.
    return check_schema_evolution(
        ORDER_SCHEMA_V1,
        transform(dict(ORDER_SCHEMA_V1)))


def _price_pick(orders, prices, pick, tolerance=30,
                latest=True):
    out = []
    for order in orders:
        eligible = [
            row for row in prices
            if row["product"] == order["product"]
            and pick(order, row)
            and (tolerance is None
                 or abs(order["day"] - row["effective_day"])
                 <= tolerance)]
        choose = max if latest else min
        chosen = choose(
            eligible,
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


def _future(order, row):
    return row["effective_day"] >= order["day"]


def prices_from_the_future(orders, prices):
    # A forward join where a backward one was stated: each
    # order carries the next price, which nobody knew on the
    # order day.
    return _price_pick(orders, prices, _future,
                       latest=False)


def prices_earliest_not_latest(orders, prices):
    # The first price ever effective for the product, stale
    # while a newer eligible price exists.
    out = []
    for order in orders:
        eligible = [
            row for row in prices
            if row["product"] == order["product"]
            and row["effective_day"] <= order["day"]]
        chosen = min(eligible,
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


def prices_ignore_tolerance(orders, prices):
    # The latest price however old, so an order long after
    # the last price change still carries that price as a
    # match instead of nulls.
    return _price_pick(
        orders, prices,
        lambda order, row: row["effective_day"]
        <= order["day"],
        tolerance=None)


# One order long after the last price change, so ignoring
# the tolerance has a row to get wrong.
AS_OF_ORDERS = PRICE_ORDERS + [
    {"order_id": 5, "product": "a", "day": 200}]


def as_of_report(transform):
    # As-of faults are checked directly against both tables,
    # so the counterexample names the order and the expected
    # match instead of a shrunk input pair.
    orders = [dict(row) for row in AS_OF_ORDERS]
    prices = [dict(row) for row in PRICE_HISTORY]
    return check_as_of_join(
        orders, prices, transform(orders, prices),
        "product", "day", "effective_day",
        value_cols="price_cents", tolerance=30)


def sales_centered_window(rows):
    # Yesterday, today, and tomorrow summed, so the feature
    # trains on a day that has not happened at serving
    # time. Every value is a real three day sum.
    by_store = {}
    for row in rows:
        by_store.setdefault(row["store"], []).append(row)
    out = []
    for row in rows:
        group = by_store[row["store"]]
        pos = group.index(row)
        window = group[max(0, pos - 1):pos + 2]
        out.append({**row, "prev3_cents": (
            sum(entry["amount_cents"] for entry in window)
            if len(window) == 3 else None)})
    return out


def sales_history_ignores_store(rows):
    # One history for the whole table, so store b warms up
    # on store a's last days instead of its own.
    history = []
    out = []
    for row in rows:
        out.append({**row, "prev3_cents": (
            sum(history[-3:]) if len(history) >= 3
            else None)})
        history.append(row["amount_cents"])
    return out


def sales_warmup_filled_zero(rows):
    # The correct window, with warm-up nulls filled with
    # zero so no history reads as a full history of no
    # sales.
    return [{**row, "prev3_cents": (
        0 if row["prev3_cents"] is None
        else row["prev3_cents"])}
        for row in add_trailing_sales(rows)]


def sales_forgotten_shift(rows):
    # Yesterday's feature carrying today's amount: the
    # target wearing a feature name.
    return [{**row, "prev_day_cents": row["amount_cents"]}
            for row in rows]


def sales_yesterday_ignores_store(rows):
    # One history for the whole table, so store b's first
    # day carries store a's last day as its yesterday.
    history = []
    out = []
    for row in rows:
        out.append({**row, "prev_day_cents": (
            history[-1] if history else None)})
        history.append(row["amount_cents"])
    return out


def sales_lag_warmup_filled_zero(rows):
    # The correct lag, with warm-up nulls filled with zero
    # so no history reads as a day of no sales.
    return [{**row, "prev_day_cents": (
        0 if row["prev_day_cents"] is None
        else row["prev_day_cents"])}
        for row in add_prev_day_sales(rows)]


def payments_method_renamed(rows):
    # Wallet renamed upstream. Every value is a plausible
    # string and the schema passes; no encoder fitted on
    # the reference batch has a column for it.
    return [{"pay": "WALLET" if row["pay"] == "wallet"
             else row["pay"]} for row in rows]


def payments_method_dropped(rows):
    # A filter drops wallet entirely. The survivors keep
    # plausible shares and its segment reports read zero
    # instead of missing.
    return [dict(row) for row in rows
            if row["pay"] != "wallet"]


def payments_mix_walked(rows):
    # No label new, none missing: all but the first cash
    # and wallet rows are relabelled card, so the mix
    # walks while every label stays familiar.
    seen = set()
    out = []
    for row in rows:
        if row["pay"] != "card" and row["pay"] in seen:
            out.append({"pay": "card"})
        else:
            seen.add(row["pay"])
            out.append(dict(row))
    return out


def payments_report(transform):
    rows = [dict(row) for row in REFERENCE_PAYMENTS]
    return check_category_drift(
        REFERENCE_PAYMENTS, transform(rows), "pay",
        max_unseen_fraction=0.0,
        max_vanished_fraction=0.05,
        max_total_variation=0.25)


def nucleus_crossing_dropped(rows):
    # The candidate that crosses top_p is excluded, so
    # prompt-1 keeps 0.8 of the mass at a stated 0.9.
    out = truncate_nucleus(rows)
    out[2]["kept"] = False
    out[2]["renorm"] = 0.0
    return out


def nucleus_one_too_many(rows):
    # Every candidate kept, renormalization redone, so
    # only minimality names the extra tail candidate.
    out = truncate_nucleus(rows)
    for row in out:
        if row["prompt"] == "prompt-1":
            row["kept"] = True
            row["renorm"] = row["prob"]
    return out


def nucleus_forgets_renorm(rows):
    # The kept set is right and the kept values still sum
    # to the kept mass instead of 1.
    return [{**row, "renorm": (row["prob"] if row["kept"]
                               else 0.0)}
            for row in truncate_nucleus(rows)]


def nucleus_report(transform):
    rows = [dict(row) for row in NEXT_TOKEN_CANDIDATES]
    return check_nucleus(
        transform(rows), renormalized_col="renorm",
        group_col="prompt", top_p=0.9)


def constrained_mask_after_sampling(rows):
    # Sampling runs before the mask, so the token was
    # drawn from the unmasked distribution.
    out = apply_grammar_mask(rows)
    out[1]["order"] = ["temperature", "sample", "mask"]
    return out


def constrained_stale_mask(rows):
    # The mask computed for the colon state is reused at
    # the value state instead of being recomputed.
    out = apply_grammar_mask(rows)
    out[3]["mask_state"] = out[2]["state"]
    return out


def constrained_version_drift(rows):
    # The mask was built for the previous schema version.
    out = apply_grammar_mask(rows)
    for row in out:
        row["mask_version"] = "json-v0"
    return out


def constrained_report(transform):
    rows = [dict(row) for row in JSON_STEPS]
    return check_constrained_decoding(
        transform(rows), JSON_SCHEMA_VERSION,
        JSON_MAX_TOKENS, transitions=JSON_TRANSITIONS)


def lora_wrong_scaling(spec):
    # Alpha applied as the multiplier instead of alpha
    # over rank, so the update lands twice as large.
    out = merge_lora_adapter(spec)
    for entry in out["modules"]:
        for i, row in enumerate(entry["merged"]):
            for j in range(len(row)):
                update = row[j] - entry["base"][i][j]
                row[j] = entry["base"][i][j] + 2 * update
    return out


def lora_adapter_still_active(spec):
    # Merged and still live, so serving applies the
    # update twice.
    out = merge_lora_adapter(spec)
    out["adapter_active"] = True
    return out


def lora_unmerge_keeps_merged(spec):
    # Unmerging returns the merged weight, so the base
    # is never restored.
    out = merge_lora_adapter(spec)
    for entry in out["modules"]:
        entry["unmerged"] = [list(row) for row in
                             entry["merged"]]
    return out


def lora_report(transform):
    import copy
    return check_lora_merge(
        transform(copy.deepcopy(LORA_SPEC)),
        LORA_BASE_REVISION, LORA_TOKENIZER_REVISION,
        LORA_RANK, LORA_ALPHA, LORA_TARGET_MODULES,
        LORA_DTYPE, LORA_DEVICE)


def spec_accepts_rejection(spec):
    # The rejected draft token is accepted anyway, so
    # that position follows the draft distribution.
    out = run_speculative_decoding(spec)
    out["rounds"][0]["steps"][1]["accepted"] = True
    return out


def spec_resamples_outside_residual(spec):
    # The replacement is the rejected token itself, which
    # the residual distribution gives probability zero.
    out = run_speculative_decoding(spec)
    out["rounds"][0]["resampled_token"] = 12
    out["rounds"][0]["emitted_tokens"] = [11, 12]
    return out


def spec_emits_discarded(spec):
    # A draft token proposed after the rejection is
    # emitted even though its prefix never happened.
    out = run_speculative_decoding(spec)
    out["rounds"][0]["emitted_tokens"] = [11, 14, 13]
    return out


def spec_report(transform):
    import copy
    return check_speculative_decoding(
        transform(copy.deepcopy(SPEC_SPEC)),
        SPEC_DRAFT_REVISION, SPEC_TARGET_REVISION,
        SPEC_TOKENIZER_REVISION, SPEC_GAMMA)


def prefix_stores_prefix_twice(spec):
    # The shared first block is stored again under a new
    # id, so the prefix the cache exists to share is held
    # twice and its reference count is split.
    import copy
    out = build_prefix_cache(spec)
    extra = copy.deepcopy(out["blocks"][0])
    extra["block_id"] = 99
    extra["ref_count"] = 0
    out["blocks"].append(extra)
    return out


def prefix_ref_count_drifts(spec):
    # The shared block count is one above the live
    # references, so it can never be evicted.
    out = build_prefix_cache(spec)
    out["blocks"][0]["ref_count"] += 1
    return out


def prefix_evicts_in_use(spec):
    # A block every live request reads is evicted.
    out = build_prefix_cache(spec)
    out["evictions"] = [{"block_id": 0, "ref_count": 0}]
    return out


def prefix_report(transform):
    import copy
    return check_prefix_cache(
        transform(copy.deepcopy(PREFIX_SPEC)),
        PREFIX_MODEL_REVISION, PREFIX_TOKENIZER_REVISION,
        PREFIX_BLOCK_SIZE, PREFIX_CAPACITY_BLOCKS)


def moe_admits_past_capacity(spec):
    # The fifth assignment to an expert buffer of four is
    # admitted anyway, overrunning the fixed size buffer
    # the capacity exists to bound.
    out = route_moe_tokens(spec)
    assignment = out["tokens"][4]["assignments"][0]
    assignment["admitted"] = True
    assignment["slot"] = 4
    return out


def moe_weights_not_renormalized(spec):
    # Gate weights are the raw router probabilities, so
    # each expert contribution is shrunk by the mass the
    # unselected experts held.
    out = route_moe_tokens(spec)
    for token in out["tokens"]:
        for assignment in token["assignments"]:
            assignment["weight"] = token["router_probs"][
                assignment["expert"]]
    return out


def moe_routes_outside_top_k(spec):
    # The first token second assignment goes to its least
    # likely expert instead of its second most likely.
    out = route_moe_tokens(spec)
    out["tokens"][0]["assignments"][1]["expert"] = 3
    return out


def moe_report(transform):
    import copy
    return check_moe_routing(
        transform(copy.deepcopy(MOE_SPEC)),
        MOE_MODEL_REVISION, MOE_TOKENIZER_REVISION,
        MOE_NUM_EXPERTS, MOE_TOP_K, MOE_CAPACITY_FACTOR)


def pipeline_flush_labelled_1f1b(spec):
    # A GPipe flush holds every microbatch activation on
    # stage 0, but the trace names 1F1B, whose warmup
    # bound is four.
    out = build_pipeline_schedule(
        {**spec, "schedule": "gpipe"})
    out["schedule"] = "1f1b"
    return out


def pipeline_bubble_hidden(spec):
    # The bubble fraction is stated as zero over a
    # schedule where the slowest stage is idle for more
    # than half the makespan.
    out = build_pipeline_schedule(spec)
    out["bubble_fraction"] = 0.0
    return out


def pipeline_peak_memory_halved(spec):
    # Peak held activations and their bytes are stated
    # at half the trace values, so the memory plan is
    # made against half the real peak.
    out = build_pipeline_schedule(spec)
    out["peak_inflight"] = [
        max(0, peak // 2) for peak in out["peak_inflight"]]
    out["peak_activation_bytes"] = [
        peak_bytes // 2
        for peak_bytes in out["peak_activation_bytes"]]
    return out


def pipeline_report(transform):
    import copy
    return check_pipeline_parallel(
        transform(copy.deepcopy(PIPELINE_SPEC)),
        PIPELINE_MODEL_REVISION,
        PIPELINE_TOKENIZER_REVISION, PIPELINE_SCHEDULE,
        PIPELINE_NUM_STAGES, PIPELINE_NUM_MICROBATCHES,
        PIPELINE_COMM_TIME, PIPELINE_FORWARD_TIMES,
        PIPELINE_BACKWARD_TIMES, PIPELINE_ACTIVATION_BYTES)


def rollout_partial_apply(spec):
    # One worker never moves to the new version, while
    # the final version summary still claims it did.
    out = build_rollout_weight_sync(spec)
    sync = out["syncs"][-1]
    sync["workers"][-1]["applied_version"] = \
        sync["from_version"]
    return out


def rollout_admits_stale(spec):
    # The trajectory past the staleness bound is
    # admitted to the batch anyway.
    out = build_rollout_weight_sync(spec)
    for entry in out["trajectories"]:
        if not entry["admitted"]:
            entry["admitted"] = True
    return out


def rollout_relabels_trajectory(spec):
    # A trajectory that started before the first sync
    # is relabelled with the version its worker applied
    # only after it started.
    out = build_rollout_weight_sync(spec)
    for entry in out["trajectories"]:
        if entry["policy_version"] \
                == spec["initial_version"] \
                and entry["started_at"] == 3.0:
            entry["policy_version"] = \
                out["syncs"][0]["to_version"]
    return out


def rollout_report(transform):
    import copy
    return check_rollout_weight_sync(
        transform(copy.deepcopy(ROLLOUT_WEIGHT_SYNC_SPEC)),
        ROLLOUT_MODEL_REVISION,
        ROLLOUT_TOKENIZER_REVISION, ROLLOUT_SYNC_MODE,
        ROLLOUT_NUM_WORKERS, ROLLOUT_NUM_SHARDS,
        ROLLOUT_WEIGHT_BYTES, ROLLOUT_MAX_STALENESS,
        ROLLOUT_INITIAL_VERSION)


def grad_accum_partial_scaled_by_full(spec):
    # The partial final window scales by the full
    # accumulation count, shrinking its step by the
    # missing fraction.
    out = build_gradient_accumulation(spec)
    window = out["windows"][-1]
    factor = len(window["microbatches"]) \
        / spec["accumulation_steps"]
    for entry in window["microbatches"]:
        entry["weight"] *= factor
        entry["scaled_loss"] *= factor
    return out


def grad_accum_steps_inside_window(spec):
    # The optimizer steps after the second microbatch,
    # before the accumulated gradient is complete.
    out = build_gradient_accumulation(spec)
    out["windows"][0]["microbatches"][1][
        "optimizer_stepped"] = True
    return out


def grad_accum_skips_clipping(spec):
    # Clipping is skipped on a window whose accumulated
    # norm sits past the stated bound.
    out = build_gradient_accumulation(spec)
    window = out["windows"][0]
    window["clip_coefficient"] = 1.0
    window["grad_norm_after_clip"] = \
        window["grad_norm_before_clip"]
    return out


def grad_accum_report(transform):
    import copy
    return check_gradient_accumulation(
        transform(copy.deepcopy(
            GRADIENT_ACCUMULATION_SPEC)),
        GRAD_ACCUM_MODEL_REVISION,
        GRAD_ACCUM_TOKENIZER_REVISION,
        GRAD_ACCUM_NORMALIZATION, GRAD_ACCUM_STEPS,
        GRAD_ACCUM_SEQUENCES,
        GRAD_ACCUM_MAX_SEQUENCE_LENGTH,
        GRAD_ACCUM_BASE_LEARNING_RATE,
        GRAD_ACCUM_WARMUP_STEPS, GRAD_ACCUM_MAX_GRAD_NORM,
        GRAD_ACCUM_INITIAL_STEP)


def lag_report(transform):
    rows = [dict(row) for row in SALES_DAYS]
    return check_lag(
        transform(rows), "amount_cents", "prev_day_cents",
        1, group_cols="store")


def rolling_report(transform):
    # Rolling faults are checked directly against the rows,
    # so the counterexample names the row and the expected
    # window instead of a shrunk input.
    rows = [dict(row) for row in SALES_DAYS]
    return check_rolling(
        transform(rows), "amount_cents", "prev3_cents", 3,
        op="sum", group_cols="store")


VARIANTS = [
    ("cap rounds up", cap_rounds_up, CAP,
     lambda: prove_bounded(cap_rounds_up,
                           [range(0, 500), range(0, 10_001, 37)],
                           contract=CAP)),
    ("cap off by one", cap_off_by_one, CAP,
     lambda: prove_bounded(cap_off_by_one,
                           [range(0, 500), range(0, 10_001, 37)],
                           contract=CAP)),
    ("cap via float", cap_float, CAP,
     lambda: check(cap_float,
                   [ints(0, 10**15), ints(0, 10_000)],
                   cases=2000, seed=7, contract=CAP)),
    ("cap ignores bps", cap_ignores_bps, CAP,
     lambda: prove_bounded(cap_ignores_bps,
                           [range(0, 500), range(0, 10_001, 37)],
                           contract=CAP)),
    ("quantile sorts, loses median", quant_sorts, QUANT,
     lambda: prove_bounded(quant_sorts,
                           [range(-5, 60, 3)] * 3, contract=QUANT)),
    ("quantile no clamp", quant_no_clamp, QUANT,
     lambda: prove_bounded(quant_no_clamp,
                           [range(-5, 60, 3)] * 3, contract=QUANT)),
    ("quantile swaps tails", quant_swaps_tails, QUANT,
     lambda: prove_bounded(quant_swaps_tails,
                           [range(-5, 60, 3)] * 3, contract=QUANT)),
    ("quantile mean anchor", quant_mean_anchor, QUANT,
     lambda: prove_bounded(quant_mean_anchor,
                           [range(-5, 60, 3)] * 3, contract=QUANT)),
    ("chunk drops last", chunk_drops_last, CHUNK,
     lambda: check(chunk_drops_last,
                   [lambda rng: [[rng.randint(0, 9)]
                                 for _ in range(rng.randint(0, 9))],
                    ints(1, 4)],
                   cases=500, seed=3, contract=CHUNK)),
    ("chunk off by one", chunk_off_by_one, CHUNK,
     lambda: check(chunk_off_by_one,
                   [lambda rng: [[rng.randint(0, 9)]
                                 for _ in range(rng.randint(0, 9))],
                    ints(1, 4)],
                   cases=500, seed=3, contract=CHUNK)),
    ("chunk reverses order", chunk_reverses, CHUNK,
     lambda: check(chunk_reverses,
                   [lambda rng: [[rng.randint(0, 9)]
                                 for _ in range(rng.randint(0, 9))],
                    ints(1, 4)],
                   cases=500, seed=3, contract=CHUNK)),
    ("chunk duplicates boundary", chunk_duplicates_boundary, CHUNK,
     lambda: check(chunk_duplicates_boundary,
                   [lambda rng: [[rng.randint(0, 9)]
                                 for _ in range(rng.randint(0, 9))],
                    ints(1, 4)],
                   cases=500, seed=3, contract=CHUNK)),
    ("minutes shifted by a unit change", minutes_shifted, MINUTES,
     lambda: drift_report(minutes_shifted)),
    ("minutes drops the slow half", minutes_drops_slow_half,
     MINUTES, lambda: drift_report(minutes_drops_slow_half)),
    ("minutes replaced by the median",
     minutes_replaced_by_median, MINUTES,
     lambda: drift_report(minutes_replaced_by_median)),
    ("order ids cast to string", orders_ids_cast_to_string,
     ORDERS_CONTRACT,
     lambda: foreign_key_report(orders_ids_cast_to_string)),
    ("orders for a deleted customer",
     orders_for_deleted_customer, ORDERS_CONTRACT,
     lambda: foreign_key_report(orders_for_deleted_customer)),
    ("order customer blanked", orders_customer_blanked,
     ORDERS_CONTRACT,
     lambda: foreign_key_report(orders_customer_blanked)),
    ("load drops a store", load_drops_a_store, LOAD_CONTRACT,
     lambda: reconciliation_report(load_drops_a_store)),
    ("load converts cents to dollars",
     load_converts_cents_to_dollars, LOAD_CONTRACT,
     lambda: reconciliation_report(
         load_converts_cents_to_dollars)),
    ("load runs twice, batch duplicated", load_runs_twice,
     LOAD_CONTRACT,
     lambda: reconciliation_report(load_runs_twice)),
    ("feed drops a store", feed_drops_a_store,
     EVENTS_CONTRACT,
     lambda: freshness_report(feed_drops_a_store)),
    ("feed stalls, data goes stale", feed_stalls,
     EVENTS_CONTRACT,
     lambda: freshness_report(feed_stalls)),
    ("feed clock runs ahead", feed_clock_runs_ahead,
     EVENTS_CONTRACT,
     lambda: freshness_report(feed_clock_runs_ahead)),
    ("readings temp in fahrenheit",
     readings_temp_in_fahrenheit, READINGS_CONTRACT,
     lambda: domain_report(readings_temp_in_fahrenheit)),
    ("readings status case changed",
     readings_status_case_changed, READINGS_CONTRACT,
     lambda: domain_report(readings_status_case_changed)),
    ("readings battery blanked", readings_battery_blanked,
     READINGS_CONTRACT,
     lambda: domain_report(readings_battery_blanked)),
    ("shipments delivered before shipped",
     shipments_delivered_before_shipped, SHIPMENTS_CONTRACT,
     lambda: ordering_report(
         shipments_delivered_before_shipped)),
    ("shipments paid before created",
     shipments_paid_before_created, SHIPMENTS_CONTRACT,
     lambda: ordering_report(shipments_paid_before_created)),
    ("shipments delivered a month late",
     shipments_delivered_a_month_late, SHIPMENTS_CONTRACT,
     lambda: ordering_report(
         shipments_delivered_a_month_late)),
    ("checkout delivered without a delivery time",
     checkout_delivered_without_time, CHECKOUTS_CONTRACT,
     lambda: implication_report(
         checkout_delivered_without_time)),
    ("checkout refund above amount paid",
     checkout_refund_above_paid, CHECKOUTS_CONTRACT,
     lambda: implication_report(checkout_refund_above_paid)),
    ("checkout discount without a coupon",
     checkout_discount_without_coupon, CHECKOUTS_CONTRACT,
     lambda: implication_report(
         checkout_discount_without_coupon)),
    ("prices period not closed",
     prices_period_not_closed, PRICES_CONTRACT,
     lambda: interval_report(prices_period_not_closed)),
    ("prices coverage gap",
     prices_coverage_gap, PRICES_CONTRACT,
     lambda: interval_report(prices_coverage_gap)),
    ("prices successor after open end",
     prices_successor_after_open_end, PRICES_CONTRACT,
     lambda: interval_report(
         prices_successor_after_open_end)),
    ("meters counter reset",
     meters_counter_reset, METERS_CONTRACT,
     lambda: monotonic_report(meters_counter_reset)),
    ("meters unit change jump",
     meters_unit_change_jump, METERS_CONTRACT,
     lambda: monotonic_report(meters_unit_change_jump)),
    ("meters quota refilled",
     meters_quota_refilled, METERS_CONTRACT,
     lambda: monotonic_report(meters_quota_refilled)),
    ("heartbeats stall and recover",
     heartbeats_stall_and_recover, HEARTBEATS_CONTRACT,
     lambda: cadence_report(heartbeats_stall_and_recover)),
    ("heartbeats retry published twice",
     heartbeats_retry_published_twice, HEARTBEATS_CONTRACT,
     lambda: cadence_report(
         heartbeats_retry_published_twice)),
    ("heartbeats store never reports",
     heartbeats_store_never_reports, HEARTBEATS_CONTRACT,
     lambda: cadence_report(heartbeats_store_never_reports)),
    ("schema adds required, no default",
     schema_adds_required_without_default,
     ORDER_SCHEMA_CONTRACT,
     lambda: schema_evolution_report(
         schema_adds_required_without_default)),
    ("schema renames required field",
     schema_renames_status, ORDER_SCHEMA_CONTRACT,
     lambda: schema_evolution_report(schema_renames_status)),
    ("schema narrows a type",
     schema_narrows_discount, ORDER_SCHEMA_CONTRACT,
     lambda: schema_evolution_report(
         schema_narrows_discount)),
    ("prices from the future", prices_from_the_future,
     PRICE_ORDERS_CONTRACT,
     lambda: as_of_report(prices_from_the_future)),
    ("prices earliest, not latest",
     prices_earliest_not_latest, PRICE_ORDERS_CONTRACT,
     lambda: as_of_report(prices_earliest_not_latest)),
    ("prices ignore tolerance", prices_ignore_tolerance,
     PRICE_ORDERS_CONTRACT,
     lambda: as_of_report(prices_ignore_tolerance)),
    ("sales window centered", sales_centered_window,
     SALES_CONTRACT,
     lambda: rolling_report(sales_centered_window)),
    ("sales history ignores store",
     sales_history_ignores_store, SALES_CONTRACT,
     lambda: rolling_report(sales_history_ignores_store)),
    ("sales warm-up filled zero",
     sales_warmup_filled_zero, SALES_CONTRACT,
     lambda: rolling_report(sales_warmup_filled_zero)),
    ("sales forgotten shift",
     sales_forgotten_shift, PREV_DAY_CONTRACT,
     lambda: lag_report(sales_forgotten_shift)),
    ("sales yesterday ignores store",
     sales_yesterday_ignores_store, PREV_DAY_CONTRACT,
     lambda: lag_report(sales_yesterday_ignores_store)),
    ("sales lag warm-up filled zero",
     sales_lag_warmup_filled_zero, PREV_DAY_CONTRACT,
     lambda: lag_report(sales_lag_warmup_filled_zero)),
    ("payments method renamed",
     payments_method_renamed, PAYMENTS_CONTRACT,
     lambda: payments_report(payments_method_renamed)),
    ("payments method dropped",
     payments_method_dropped, PAYMENTS_CONTRACT,
     lambda: payments_report(payments_method_dropped)),
    ("payments mix walked",
     payments_mix_walked, PAYMENTS_CONTRACT,
     lambda: payments_report(payments_mix_walked)),
    ("nucleus crossing dropped",
     nucleus_crossing_dropped, NUCLEUS_CONTRACT,
     lambda: nucleus_report(nucleus_crossing_dropped)),
    ("nucleus one candidate too many",
     nucleus_one_too_many, NUCLEUS_CONTRACT,
     lambda: nucleus_report(nucleus_one_too_many)),
    ("nucleus forgets renormalization",
     nucleus_forgets_renorm, NUCLEUS_CONTRACT,
     lambda: nucleus_report(nucleus_forgets_renorm)),
    ("constrained mask after sampling",
     constrained_mask_after_sampling,
     CONSTRAINED_CONTRACT,
     lambda: constrained_report(
         constrained_mask_after_sampling)),
    ("constrained stale mask",
     constrained_stale_mask, CONSTRAINED_CONTRACT,
     lambda: constrained_report(
         constrained_stale_mask)),
    ("constrained mask version drift",
     constrained_version_drift, CONSTRAINED_CONTRACT,
     lambda: constrained_report(
         constrained_version_drift)),
    ("lora wrong scaling", lora_wrong_scaling,
     LORA_CONTRACT,
     lambda: lora_report(lora_wrong_scaling)),
    ("lora adapter still active",
     lora_adapter_still_active, LORA_CONTRACT,
     lambda: lora_report(lora_adapter_still_active)),
    ("lora unmerge keeps merged",
     lora_unmerge_keeps_merged, LORA_CONTRACT,
     lambda: lora_report(lora_unmerge_keeps_merged)),
    ("speculative accepts rejection",
     spec_accepts_rejection, SPEC_CONTRACT,
     lambda: spec_report(spec_accepts_rejection)),
    ("speculative resamples outside residual",
     spec_resamples_outside_residual, SPEC_CONTRACT,
     lambda: spec_report(
         spec_resamples_outside_residual)),
    ("speculative emits discarded token",
     spec_emits_discarded, SPEC_CONTRACT,
     lambda: spec_report(spec_emits_discarded)),
    ("prefix stores prefix twice",
     prefix_stores_prefix_twice, PREFIX_CONTRACT,
     lambda: prefix_report(prefix_stores_prefix_twice)),
    ("prefix ref count drifts",
     prefix_ref_count_drifts, PREFIX_CONTRACT,
     lambda: prefix_report(prefix_ref_count_drifts)),
    ("prefix evicts in use",
     prefix_evicts_in_use, PREFIX_CONTRACT,
     lambda: prefix_report(prefix_evicts_in_use)),
    ("moe admits past capacity",
     moe_admits_past_capacity, MOE_CONTRACT,
     lambda: moe_report(moe_admits_past_capacity)),
    ("moe weights not renormalized",
     moe_weights_not_renormalized, MOE_CONTRACT,
     lambda: moe_report(moe_weights_not_renormalized)),
    ("moe routes outside top k",
     moe_routes_outside_top_k, MOE_CONTRACT,
     lambda: moe_report(moe_routes_outside_top_k)),
    ("pipeline flush labelled 1f1b",
     pipeline_flush_labelled_1f1b, PIPELINE_CONTRACT,
     lambda: pipeline_report(
         pipeline_flush_labelled_1f1b)),
    ("pipeline bubble hidden",
     pipeline_bubble_hidden, PIPELINE_CONTRACT,
     lambda: pipeline_report(pipeline_bubble_hidden)),
    ("pipeline peak memory halved",
     pipeline_peak_memory_halved, PIPELINE_CONTRACT,
     lambda: pipeline_report(
         pipeline_peak_memory_halved)),
    ("rollout worker left behind",
     rollout_partial_apply, ROLLOUT_CONTRACT,
     lambda: rollout_report(rollout_partial_apply)),
    ("rollout admits stale work",
     rollout_admits_stale, ROLLOUT_CONTRACT,
     lambda: rollout_report(rollout_admits_stale)),
    ("rollout relabels trajectory",
     rollout_relabels_trajectory, ROLLOUT_CONTRACT,
     lambda: rollout_report(
         rollout_relabels_trajectory)),
    ("grad accum partial scaled by full",
     grad_accum_partial_scaled_by_full,
     GRAD_ACCUM_CONTRACT,
     lambda: grad_accum_report(
         grad_accum_partial_scaled_by_full)),
    ("grad accum steps inside window",
     grad_accum_steps_inside_window,
     GRAD_ACCUM_CONTRACT,
     lambda: grad_accum_report(
         grad_accum_steps_inside_window)),
    ("grad accum skips clipping",
     grad_accum_skips_clipping, GRAD_ACCUM_CONTRACT,
     lambda: grad_accum_report(
         grad_accum_skips_clipping)),
]


def main():
    rows = []
    for name, fn, _c, run in VARIANTS:
        report = run()
        detected = str(report.verdict) == "FAILED"
        rows.append({
            "variant": name,
            "detected": detected,
            "verdict": str(report.verdict),
            "cases_run": report.cases_run,
            "counterexample": report.counterexample,
        })
        print(f"{name:32s} {'CAUGHT' if detected else 'MISSED'} "
              f"cases={report.cases_run}")
    caught = sum(r["detected"] for r in rows)
    print(f"\n{caught}/{len(rows)} seeded bugs caught")
    out = os.path.join(os.path.dirname(__file__), "results.json")
    with open(out, "w") as fh:
        json.dump({"caught": caught, "total": len(rows),
                   "variants": rows}, fh, indent=2)
    return 0 if caught == len(rows) else 1


if __name__ == "__main__":
    raise SystemExit(main())
