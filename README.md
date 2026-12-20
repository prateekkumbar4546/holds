# holds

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

## Seeded-bug benchmark

`benchmarks/seeded_bugs.py` runs twelve plausible but wrong
implementations against the same contracts: rounding the wrong
way, float money math, sorting away the median anchor, dropping a
chunk boundary, and similar. Current result: 12 of 12 caught, each
with a concrete counterexample. Results in
`benchmarks/results.json`.

One honest note from building it: the first quantile contract
(ordered, nonnegative, median anchored) missed a tail-swapping
implementation, because that implementation satisfies the weak
contract. The fix was a stronger contract, not more test cases.
That is the whole point of writing the contract down where it can
be argued with.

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
```

## Roadmap

- SMT backend for unbounded integer arithmetic where a solver is
  available, with the same evidence-graded verdicts.
- Contracts for dataframe shaped data: schema, leakage, and
  train/test separation invariants.
- Shrinking for strings and nested structures.
- A public task suite for evaluating generated data code against
  contracts, with a leaderboard that reports counterexamples.

## License

MIT.
