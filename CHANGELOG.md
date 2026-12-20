# Changelog

## 0.2.0

- Dataframe contracts in `holds.frames`: train/test separation
  (no shared id or group, rows conserved, strict time order),
  schema with bool-is-not-int, and target leakage including exact
  target copies. Predicates, contract factories for `check()`,
  and direct checkers for rows you already have.
- Task suite in `suite/`: 20 exact data-code tasks with contracts,
  reference implementations, seeded generators, and 40 seeded
  faulty implementations. Reference implementations pass 20/20
  tasks at 400 seeded cases each; all 40 seeded faults are caught
  with counterexamples.
- Counterexample leaderboard generated from real runs by
  `suite/run_suite.py` into `suite/leaderboard.md`, with the
  seeded candidates labeled as seeded. No external submissions
  yet.
- Demo in `examples/demo.py`: one of each verdict plus a leaking
  split, output reproduced in the README from a real run.
- Vacuity probe now perturbs dict and string results too.

## 0.1.0

- Contracts for Python data code: runtime enforcement,
  `prove_bounded` exhaustive proof over a stated domain, `check`
  seeded counterexample search with shrinking, and a vacuity probe.
  Evidence-graded verdicts: PROVED_BOUNDED, TESTED, FAILED,
  VACUOUS.
- Four case studies and a seeded-bug benchmark, 12 of 12 caught.
