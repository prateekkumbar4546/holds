# Prove the contract, not the code: evidence-graded verification for Python data pipelines

Preprint manuscript, December 2026. Approved for preprint publication; DOI pending upload. Numbers below are from v0.2.0.

## Abstract

Data pipelines increasingly contain code that was generated faster
than it can be reviewed line by line. We argue the reviewable
artifact should be a short contract, a requires/ensures pair, and
that checking an implementation against its contract should return
an evidence-graded verdict rather than a pass. We present `holds`,
a standard-library-only Python library with four verdicts:
PROVED_BOUNDED (exhaustive over a stated domain), TESTED (seeded
counterexample search with shrinking), FAILED (a concrete shrunk
counterexample), and VACUOUS (the contract accepts perturbed wrong
outputs and therefore proves nothing). On four exact components
from data work, a position cap, delivery-time quantile repair,
table row chunking, and a CSV field round trip, contracts are
proved over bounded domains or tested with stated seeds. On a
seeded-bug benchmark of twelve plausible but wrong
implementations, all twelve are caught with counterexamples. We
also report a failure of our own first contract, which a
tail-swapping implementation satisfied, and the strengthening it
forced. The claim is modest by design: exact components of data
pipelines can carry machine checked contracts today, on a laptop,
with the strength of evidence printed on every result.

## 1. The acceptance interface problem

Reviewer attention is the scarce resource. A contract is short,
declarative, and arguable. An implementation is long and
plausible. Moving sign-off from the implementation to the
contract, and delegating the checking to machines, is the same
move verified languages make at systems scale. Data work needs a
version that runs in Python, in CI, without a proof toolchain.

## 2. Evidence-graded verdicts

Pass/fail hides the difference between a proof, a search, and a
vacuous statement. The four verdicts keep those apart:

- PROVED_BOUNDED states its domain size. The reader can judge
  whether the domain covers the cases that matter.
- TESTED states seed and case count, so a miss is reproducible
  and a pass is quantified.
- FAILED returns a shrunk counterexample, small enough to debug.
- VACUOUS is detected by perturbation: if wrong outputs satisfy
  ensures, the contract is the bug.

## 3. Case studies

Position cap (integer cents, basis points): maximality plus cap
compliance is a two-sided contract that rounding bugs violate in
exactly one direction. Delivery-time quantile repair: ordering,
nonnegativity, median anchoring, and exact tails. Table chunking:
cell conservation, the invariant document extraction depends on
when batches are exported. CSV field round trip: identity under
quoting, including commas, quotes, and line breaks.

## 4. Seeded-bug benchmark

Twelve variants, each a realistic mistake: rounding up, off by
one, float money math, ignoring a parameter, sorting away the
median anchor, missing a clamp, swapping tails, anchoring on the
mean, dropping the last chunk, chunking off by one, reversing
chunk order, duplicating boundary rows. Result: 12 of 12 caught.
The benchmark is a starting point, not a leaderboard claim. Its
value is that every detection ships a counterexample.

## 5. Where contracts stop

Coverage and calibration are statistical. A conformal interval
either covers at the stated rate over a distribution or it does
not; no per-call contract can state that. The honest split is
exact contracts for exact components, evaluation with held-out
data for statistical claims, and reports that never blur the two.
Future work: an SMT backend for unbounded integer arithmetic, and
leakage checks beyond exact target copies with false-positive
rates stated.

Version 0.2 adds two of the items earlier drafts listed as future
work. Dataframe invariants (schema, leakage, train/test
separation with no shared group or time overlap) ship as contracts
over plain dict rows. A public task suite of 20 exact components
scores any candidate mapping against the same contracts, seeds,
and case counts, and publishes a counterexample leaderboard
generated from real runs: reference implementations pass 20 of 20
tasks at 400 seeded cases each, and 40 of 40 seeded faulty
implementations are caught. The leaderboard candidates are seeded
and labeled as such; no external submissions exist yet, so the
suite currently demonstrates discrimination, not ranking.

## 6. Limitations

Bounded proof does not scale to large domains; the library
refuses domains over a stated cap instead of hanging. Random
search is only as good as its generators. Contracts can be wrong
in ways perturbation does not detect, for example stating the
wrong business rule precisely. That last failure is at least
visible: the wrong rule is written down where it can be argued
with, which is more than a plausible implementation offers.
