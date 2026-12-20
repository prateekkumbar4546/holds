# Contributing

Issues and pull requests are welcome.

- Every new checker needs a test that fails without it.
- Verdicts must never overstate evidence. A bounded proof states
  its domain. Random search states its seed and case count.
- Case studies should be exact components from real data work,
  with the contract written so a reviewer can argue with it.
- Run the tests and the seeded-bug benchmark before opening a
  pull request:

```sh
PYTHONPATH=src:examples python3 -m unittest discover -s tests
PYTHONPATH=src:examples python3 benchmarks/seeded_bugs.py
python3 suite/run_suite.py
```
