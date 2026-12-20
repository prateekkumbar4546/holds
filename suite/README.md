# Task suite

20 exact data-code tasks. Each task in `tasks.py` has a name, a
one-line summary, a contract, a reference implementation, seeded
input generators, and two seeded faulty implementations.

## Scoring a candidate

A candidate is a mapping from task name to function. Every
candidate faces the same seed and case count per task, so scores
are comparable and counterexamples are reproducible.

```python
import sys
sys.path.insert(0, "suite")
from run_suite import score_candidate

candidate = {
    "cap_value_cents": my_cap_function,
    # ... one function per task name; missing tasks score MISSING
}
result = score_candidate(candidate)
print(result["passed"], "/", result["total"])
for row in result["tasks"]:
    if row["verdict"] == "FAILED":
        print(row["task"], row["counterexample"])
```

A task passes on verdict TESTED or PROVED_BOUNDED. A fail carries
a shrunk counterexample: the smallest input found that breaks the
contract, ready to paste into a debugger.

## The leaderboard

`python3 suite/run_suite.py` regenerates `leaderboard.md` and
`results.json` from real runs and exits nonzero if a reference
implementation fails or a seeded fault is missed, because either
means a contract is wrong.

The two candidates on the leaderboard ship with the suite: the
reference implementations, and a bundle built from the first
seeded fault of each task. They show the suite discriminates.
There are no external submissions yet. If you score a candidate
of your own, the numbers above are the ones to beat, and the
counterexamples are the point: a score without them would hide
exactly what a contract is for.
