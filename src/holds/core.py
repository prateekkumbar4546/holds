"""Core contract checking: enforcement, counterexample search with
shrinking, bounded exhaustive proof, and non-vacuity probing."""
from __future__ import annotations

import enum
import functools
import itertools
import json
import random
import time
from dataclasses import dataclass, field
from typing import Any, Callable, Iterable, Optional, Sequence


class ContractViolation(AssertionError):
    """Raised when a requires or ensures clause fails at runtime."""


class Verdict(enum.Enum):
    PROVED_BOUNDED = "PROVED_BOUNDED"
    PROVED_SMT = "PROVED_SMT"
    TESTED = "TESTED"
    FAILED = "FAILED"
    VACUOUS = "VACUOUS"
    UNKNOWN = "UNKNOWN"

    def __str__(self) -> str:
        return self.value


@dataclass
class Contract:
    """A requires/ensures pair.

    requires(*args) -> bool: precondition on inputs.
    ensures(*args, result) -> bool: postcondition relating inputs
    and output. Both should be short enough to review in one read.
    """

    requires: Optional[Callable[..., bool]] = None
    ensures: Optional[Callable[..., bool]] = None
    name: str = ""

    def precondition_holds(self, args: tuple) -> bool:
        if self.requires is None:
            return True
        try:
            return bool(self.requires(*args))
        except Exception:
            return False

    def postcondition_holds(self, args: tuple, result: Any) -> bool:
        if self.ensures is None:
            return True
        try:
            return bool(self.ensures(*args, result))
        except Exception:
            return False


def contract(requires=None, ensures=None, name=""):
    """Decorator: enforce a contract at runtime and attach it as
    ``fn.__contract__`` so check() and prove_bounded() can find it."""

    def decorate(fn):
        c = Contract(requires=requires, ensures=ensures,
                     name=name or fn.__name__)

        @functools.wraps(fn)
        def wrapper(*args, **kwargs):
            if kwargs:
                raise TypeError("contracted functions take positional "
                                "arguments only")
            if not c.precondition_holds(args):
                raise ContractViolation(
                    f"{c.name}: requires failed for args={args!r}")
            result = fn(*args)
            if not c.postcondition_holds(args, result):
                raise ContractViolation(
                    f"{c.name}: ensures failed for args={args!r} "
                    f"result={result!r}")
            return result

        wrapper.__contract__ = c
        wrapper.__wrapped__ = fn
        return wrapper

    return decorate


@dataclass
class Report:
    function: str
    verdict: Verdict
    cases_run: int = 0
    cases_skipped_precondition: int = 0
    domain_size: Optional[int] = None
    seed: Optional[int] = None
    counterexample: Optional[dict] = None
    vacuity: Optional[dict] = None
    seconds: float = 0.0
    notes: list = field(default_factory=list)

    def to_dict(self) -> dict:
        return {
            "function": self.function,
            "verdict": str(self.verdict),
            "cases_run": self.cases_run,
            "cases_skipped_precondition":
                self.cases_skipped_precondition,
            "domain_size": self.domain_size,
            "seed": self.seed,
            "counterexample": self.counterexample,
            "vacuity": self.vacuity,
            "seconds": round(self.seconds, 4),
            "notes": self.notes,
        }

    def to_json(self) -> str:
        return json.dumps(self.to_dict(), indent=2, default=repr)

    def summary(self) -> str:
        parts = [f"{self.function}: {self.verdict}",
                 f"cases={self.cases_run}"]
        if self.domain_size is not None:
            parts.append(f"domain={self.domain_size}")
        if self.seed is not None:
            parts.append(f"seed={self.seed}")
        if self.counterexample:
            parts.append(f"counterexample={self.counterexample}")
        return " ".join(parts)


# --- input generators -------------------------------------------------
# A generator is a callable(rng) -> value. Domains for bounded proof
# are plain sequences of values per argument.

def ints(lo: int, hi: int) -> Callable[[random.Random], int]:
    """Random integers in [lo, hi], biased toward boundaries."""
    def gen(rng: random.Random) -> int:
        edge = [lo, hi, 0, 1, -1, lo + 1, hi - 1]
        edge = [e for e in edge if lo <= e <= hi]
        if edge and rng.random() < 0.3:
            return rng.choice(edge)
        return rng.randint(lo, hi)
    return gen


def floats(lo: float, hi: float) -> Callable[[random.Random], float]:
    def gen(rng: random.Random) -> float:
        edge = [e for e in (lo, hi, 0.0) if lo <= e <= hi]
        if edge and rng.random() < 0.2:
            return rng.choice(edge)
        return rng.uniform(lo, hi)
    return gen


def lists_of_ints(lo: int, hi: int, max_len: int = 8):
    inner = ints(lo, hi)

    def gen(rng: random.Random) -> list:
        n = rng.randint(0, max_len)
        return [inner(rng) for _ in range(n)]
    return gen


def bools() -> Callable[[random.Random], bool]:
    """Random booleans from the supplied RNG."""
    def gen(rng: random.Random) -> bool:
        return bool(rng.getrandbits(1))
    return gen


def strings(
        max_len: int = 8, alphabet: str = "abcdefghijklmnopqrstuvwxyz",
) -> Callable[[random.Random], str]:
    """Random strings of length 0 to max_len, biased toward short
    strings and length boundaries. An empty alphabet yields only
    the empty string."""
    if max_len < 0:
        raise ValueError("max_len must be non-negative")
    edges = sorted({0, min(1, max_len), min(2, max_len), max_len})

    def gen(rng: random.Random) -> str:
        if not alphabet or max_len == 0:
            return ""
        n = (rng.choice(edges) if rng.random() < 0.3
             else rng.randint(0, max_len))
        return "".join(rng.choice(alphabet) for _ in range(n))
    return gen


# --- shrinking --------------------------------------------------------

def _shrink_candidates(value: Any) -> Iterable[Any]:
    if isinstance(value, bool):
        return
    if isinstance(value, int):
        for cand in (0, 1, -1, value // 2):
            if cand != value and abs(cand) < abs(value):
                yield cand
        if abs(value) > 1:
            yield value - (1 if value > 0 else -1)
    elif isinstance(value, float):
        for cand in (0.0, value / 2.0):
            if cand != value:
                yield cand
    elif isinstance(value, (list, tuple)):
        if value:
            yield type(value)()
            yield value[: len(value) // 2]
            for i in range(len(value)):
                yield value[:i] + value[i + 1:]
            for i, item in enumerate(value):
                for cand in _shrink_candidates(item):
                    yield value[:i] + [cand] + value[i + 1:] \
                        if isinstance(value, list) else \
                        value[:i] + (cand,) + value[i + 1:]
    elif isinstance(value, str):
        if value:
            yield ""
            yield value[: len(value) // 2]
            for i in range(len(value)):
                yield value[:i] + value[i + 1:]
            for i, ch in enumerate(value):
                if ch != "a":
                    yield value[:i] + "a" + value[i + 1:]
    elif isinstance(value, dict):
        if value:
            yield {}
            for key in list(value):
                yield {k: v for k, v in value.items() if k != key}
            for key, item in value.items():
                for cand in _shrink_candidates(item):
                    shrunk = dict(value)
                    shrunk[key] = cand
                    yield shrunk


def _fails(fn, c: Contract, args: tuple) -> tuple:
    """Return (True, bad result) if args is a counterexample, else
    (False, None). The flag is separate from the result because a
    bad result can itself be None, and a sentinel collision there
    would turn a counterexample into a pass. Uses the unwrapped
    function so enforcement does not mask it."""
    raw = getattr(fn, "__wrapped__", fn)
    if not c.precondition_holds(args):
        return False, None
    try:
        result = raw(*args)
    except Exception as exc:  # a crash inside the domain is a failure
        return True, f"<raised {type(exc).__name__}: {exc}>"
    if not c.postcondition_holds(args, result):
        return True, result
    return False, None


def _shrink(fn, c: Contract, args: tuple) -> tuple:
    improved = True
    rounds = 0
    while improved and rounds < 200:
        improved = False
        rounds += 1
        for i, value in enumerate(args):
            for cand in _shrink_candidates(value):
                trial = args[:i] + (cand,) + args[i + 1:]
                if _fails(fn, c, trial)[0]:
                    args = trial
                    improved = True
                    break
            if improved:
                break
    return args


# --- non-vacuity probe ------------------------------------------------

def _perturb(result: Any) -> Iterable[Any]:
    if isinstance(result, bool):
        yield not result
    elif isinstance(result, int):
        yield result + 1
        yield result - 1
        yield 0
    elif isinstance(result, float):
        yield result + 1.0
        yield result - 1.0
        yield 0.0
    elif isinstance(result, (list, tuple)):
        yield type(result)()
        if result:
            yield result[:-1]
            yield result + result[:1]
            if isinstance(result[0], dict) and result[0]:
                # Row-shaped results: dropping or adding a column
                # is the wrong output a schema contract must reject,
                # even though a shorter list of valid rows passes.
                first = dict(result[0])
                first.pop(next(iter(first)))
                yield type(result)([first]) + result[1:] \
                    if isinstance(result, list) else \
                    (first,) + result[1:]
                extra = dict(result[0])
                extra["__unexpected__"] = 0
                yield type(result)([extra]) + result[1:] \
                    if isinstance(result, list) else \
                    (extra,) + result[1:]
    elif isinstance(result, dict):
        yield {}
        if result:
            key = next(iter(result))
            yield {k: v for k, v in result.items() if k != key}
            bumped = dict(result)
            if isinstance(bumped[key], int) and not isinstance(
                    bumped[key], bool):
                bumped[key] = bumped[key] + 1
                yield bumped
    elif isinstance(result, str):
        yield result + "x"
        yield ""
    elif result is None:
        yield 0
        yield ""


def _vacuity_probe(fn, c: Contract, samples: list) -> dict:
    """A contract that accepts perturbed wrong outputs proves
    nothing. Count how many perturbations it wrongly accepts."""
    raw = getattr(fn, "__wrapped__", fn)
    tried = accepted = 0
    for args in samples[:50]:
        if not c.precondition_holds(args):
            continue
        try:
            result = raw(*args)
        except Exception:
            continue
        for wrong in _perturb(result):
            if wrong == result:
                continue
            tried += 1
            if c.postcondition_holds(args, wrong):
                accepted += 1
    return {"perturbations_tried": tried,
            "perturbations_accepted": accepted}


# --- the two checks ---------------------------------------------------

def _get_contract(fn, given: Optional[Contract]) -> Contract:
    if given is not None:
        return given
    c = getattr(fn, "__contract__", None)
    if c is None:
        raise TypeError("pass contract= or decorate with @contract")
    return c


def check(fn, generators: Sequence[Callable], cases: int = 1000,
          seed: int = 0, contract: Optional[Contract] = None) -> Report:
    """Seeded random counterexample search with shrinking.

    Verdict TESTED means no counterexample in `cases` tries. It is
    evidence, not proof, and the report says so by construction.
    """
    c = _get_contract(fn, contract)
    rng = random.Random(seed)
    start = time.perf_counter()
    report = Report(function=c.name or fn.__name__,
                    verdict=Verdict.TESTED, seed=seed)
    samples = []
    for _ in range(cases):
        args = tuple(g(rng) for g in generators)
        if not c.precondition_holds(args):
            report.cases_skipped_precondition += 1
            continue
        report.cases_run += 1
        if len(samples) < 50:
            samples.append(args)
        failed, _ = _fails(fn, c, args)
        if failed:
            small = _shrink(fn, c, args)
            report.verdict = Verdict.FAILED
            report.counterexample = {
                "args": repr(small),
                "result": repr(_fails(fn, c, small)[1]),
                "original_args": repr(args),
            }
            report.seconds = time.perf_counter() - start
            return report
    report.vacuity = _vacuity_probe(fn, c, samples)
    if (report.vacuity["perturbations_tried"] > 0
            and report.vacuity["perturbations_accepted"]
            == report.vacuity["perturbations_tried"]):
        report.verdict = Verdict.VACUOUS
        report.notes.append(
            "ensures accepts every perturbed wrong output tried; "
            "the contract as written proves nothing")
    report.seconds = time.perf_counter() - start
    return report


def prove_bounded(fn, domains: Sequence[Sequence[Any]],
                  contract: Optional[Contract] = None,
                  max_domain: int = 2_000_000) -> Report:
    """Exhaustive proof over the Cartesian product of `domains`.

    Verdict PROVED_BOUNDED is a real proof over that stated domain,
    and only that domain. The domain size is in the report so the
    claim can be checked, not trusted.
    """
    c = _get_contract(fn, contract)
    domain_size = 1
    for d in domains:
        domain_size *= len(d)
    if domain_size > max_domain:
        raise ValueError(
            f"domain size {domain_size} exceeds max_domain "
            f"{max_domain}; shrink the domain or use check()")
    start = time.perf_counter()
    report = Report(function=c.name or fn.__name__,
                    verdict=Verdict.PROVED_BOUNDED,
                    domain_size=domain_size)
    samples = []
    for args in itertools.product(*domains):
        if not c.precondition_holds(args):
            report.cases_skipped_precondition += 1
            continue
        report.cases_run += 1
        if len(samples) < 50:
            samples.append(args)
        failed, bad = _fails(fn, c, args)
        if failed:
            report.verdict = Verdict.FAILED
            report.counterexample = {"args": repr(args),
                                     "result": repr(bad)}
            report.seconds = time.perf_counter() - start
            return report
    report.vacuity = _vacuity_probe(fn, c, samples)
    if (report.vacuity["perturbations_tried"] > 0
            and report.vacuity["perturbations_accepted"]
            == report.vacuity["perturbations_tried"]):
        report.verdict = Verdict.VACUOUS
        report.notes.append(
            "exhaustive over the domain, but ensures accepts every "
            "perturbed wrong output; the contract proves nothing")
    report.seconds = time.perf_counter() - start
    return report
