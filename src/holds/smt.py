"""Optional SMT backend: unbounded integer proofs via Z3.

Bounded proof is honest but bounded. For exact integer components
(money caps, rounding, allocation) the interesting claim is often
for all inputs, and an SMT solver can settle that where the
arithmetic fits its theories. This module is optional: it needs
``z3-solver`` installed (``pip install holds[smt]``) and nothing
else in the library depends on it.

You state the component symbolically. ``variables`` names the
integer inputs. ``impl`` maps the variable dict to a Z3 expression
for the result, ``requires`` to the precondition, and ``ensures``
takes the variables plus the result expression. Import ``z3``
yourself for ``And``/``Or``/``If``; plain Python operators on the
variables build expressions.

    import z3
    from holds.smt import prove_smt

    report = prove_smt(
        "cap_value_cents",
        variables=["equity_cents", "cap_bps"],
        impl=lambda v: v["equity_cents"] * v["cap_bps"] / 10_000,
        requires=lambda v: z3.And(v["equity_cents"] >= 0,
                                  v["cap_bps"] >= 0,
                                  v["cap_bps"] <= 10_000),
        ensures=lambda v, r: z3.And(
            r >= 0,
            r * 10_000 <= v["equity_cents"] * v["cap_bps"],
            (r + 1) * 10_000 > v["equity_cents"] * v["cap_bps"]),
    )
    # PROVED_SMT: no counterexample exists, over all integers
    # satisfying requires. Note Z3 integer division floors toward
    # negative infinity only for nonnegative operands here; state
    # requires so the symbolic impl matches the Python one.

Verdicts stay evidence graded. PROVED_SMT means the solver proved
requires implies ensures for every integer input, which is only as
good as the symbolic statement matching the real code. FAILED
carries concrete model values you can paste into the Python
function. VACUOUS means requires is unsatisfiable, so the proof
would have been about nothing. UNKNOWN means the solver timed out
or could not decide; it is reported, never rounded up to a pass.
"""
from __future__ import annotations

import time
from typing import Callable, Optional, Sequence

from .core import Report, Verdict


def _load_z3():
    try:
        import z3
    except ImportError as exc:
        raise ImportError(
            "holds.smt needs z3-solver: pip install 'holds[smt]' "
            "(or pip install z3-solver)") from exc
    return z3


def prove_smt(name: str, variables: Sequence[str],
              impl: Callable, ensures: Callable,
              requires: Optional[Callable] = None,
              timeout_ms: int = 30_000) -> Report:
    """Prove requires => ensures(impl) over all integer inputs.

    ``impl`` and ``requires`` take a dict of Z3 Int variables keyed
    by ``variables``; ``ensures`` takes that dict and the result
    expression. Raises ImportError if z3-solver is not installed.
    """
    z3 = _load_z3()
    if not variables or len(set(variables)) != len(variables):
        raise ValueError("variables must be non-empty and unique")
    vars_ = {n: z3.Int(n) for n in variables}
    start = time.perf_counter()
    report = Report(function=name, verdict=Verdict.UNKNOWN)

    pre = requires(vars_) if requires is not None else z3.BoolVal(True)

    # A proof from an impossible precondition proves nothing.
    probe = z3.Solver()
    probe.set("timeout", timeout_ms)
    probe.add(pre)
    probe_result = probe.check()
    if probe_result == z3.unsat:
        report.verdict = Verdict.VACUOUS
        report.notes.append(
            "requires is unsatisfiable; no input can meet it, so "
            "the contract proves nothing")
        report.seconds = time.perf_counter() - start
        return report
    if probe_result != z3.sat:
        report.notes.append(
            "solver could not decide whether requires is "
            "satisfiable within the timeout")
        report.seconds = time.perf_counter() - start
        return report

    solver = z3.Solver()
    solver.set("timeout", timeout_ms)
    solver.add(pre)
    solver.add(z3.Not(ensures(vars_, impl(vars_))))
    result = solver.check()
    if result == z3.unsat:
        report.verdict = Verdict.PROVED_SMT
        report.notes.append(
            "no counterexample over all integers satisfying "
            "requires, as stated symbolically; the symbolic impl "
            "must match the Python code for this to transfer")
    elif result == z3.sat:
        model = solver.model()
        values = {n: str(model.eval(vars_[n], model_completion=True))
                  for n in variables}
        report.verdict = Verdict.FAILED
        report.counterexample = {"args": values}
        report.notes.append(
            "solver model values; paste them into the Python "
            "function to reproduce")
    else:
        report.notes.append(
            f"solver returned unknown within {timeout_ms} ms; "
            "no verdict claimed")
    report.seconds = time.perf_counter() - start
    return report
