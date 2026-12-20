"""Demo: one of each verdict, plus a leaking split caught.

Run: PYTHONPATH=src:examples python3 examples/demo.py
"""
import os
import sys

sys.path.insert(0, os.path.join(os.path.dirname(__file__), "..", "src"))
sys.path.insert(0, os.path.dirname(__file__))

from holds import check, check_separation, contract, ints, prove_bounded
from case_studies import cap_value_cents


def rounds_up(equity_cents, cap_bps):
    return -(-equity_cents * cap_bps // 10_000)


@contract(ensures=lambda x, r: True)
def anything_goes(x):
    return x + 1


def main():
    proved = prove_bounded(cap_value_cents,
                           [range(0, 500), range(0, 10_001, 37)])
    print(proved.summary())

    failed = check(rounds_up, [ints(0, 100_000), ints(0, 10_000)],
                   cases=500, seed=1,
                   contract=cap_value_cents.__contract__)
    print(failed.summary())

    vacuous = check(anything_goes, [ints(0, 100)], cases=100, seed=0)
    print(vacuous.summary())

    train = [{"id": 1, "group": "store-a", "time": 10},
             {"id": 2, "group": "store-b", "time": 11}]
    test = [{"id": 3, "group": "store-a", "time": 12}]
    leaking = check_separation(train, test, group_col="group")
    print(leaking.summary())


if __name__ == "__main__":
    main()
