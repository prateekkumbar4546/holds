"""Contracts for Python data code: prove within bounds, or find the
counterexample.

The idea is simple. A function carries a short contract: what it
requires of its inputs and what it ensures about its output. Review
the contract, not the implementation. Then this library either

- proves the contract by exhaustive search over a stated bounded
  domain (verdict PROVED_BOUNDED, with the domain size in the report),
- tests it with seeded random search plus shrinking
  (verdict TESTED, with the case count and seed),
- finds a concrete counterexample (verdict FAILED), or
- shows the contract is vacuous, meaning it accepts perturbed wrong
  outputs and therefore proves nothing (verdict VACUOUS).

No verdict overstates the evidence. A bounded proof is a proof over
that domain only. Random testing is testing, not proof. The report
says which one you got, every time.

Standard library only. Runs on a laptop.
"""
from .core import (
    Contract,
    ContractViolation,
    Verdict,
    Report,
    contract,
    check,
    prove_bounded,
    ints,
    floats,
    lists_of_ints,
)

__version__ = "0.1.0"
__all__ = [
    "Contract",
    "ContractViolation",
    "Verdict",
    "Report",
    "contract",
    "check",
    "prove_bounded",
    "ints",
    "floats",
    "lists_of_ints",
    "__version__",
]
