"""Case studies: contracts on exact components from data work.

1. Position cap: rounding must never exceed the cap, and the result
   must be maximal (one cent more would exceed it).
2. Quantile repair: predicted delivery-time quantiles must come out
   ordered p10 <= p50 <= p90 and nonnegative, whatever the model said.
3. Table cell conservation: splitting extracted table rows into
   chunks must neither lose nor duplicate a cell.
4. CSV field round trip: quoting then decoding returns the original.

Each ships with the contract next to the code, so the contract is
the thing a reviewer reads.
"""
from holds import contract


@contract(
    requires=lambda equity_cents, cap_bps: equity_cents >= 0
    and 0 <= cap_bps <= 10_000,
    ensures=lambda equity_cents, cap_bps, r:
    0 <= r
    and r * 10_000 <= equity_cents * cap_bps
    and (r + 1) * 10_000 > equity_cents * cap_bps,
)
def cap_value_cents(equity_cents: int, cap_bps: int) -> int:
    """Largest position value within a percentage cap, in cents.
    Rounded down so rounding never exceeds the cap, and maximal."""
    return equity_cents * cap_bps // 10_000


@contract(
    requires=lambda p10, p50, p90: True,
    ensures=lambda p10, p50, p90, r:
    0 <= r[0] <= r[1] <= r[2]
    and r[1] == max(0, p50)
    and r[0] == min(max(0, p10), max(0, p50))
    and r[2] == max(p90, max(0, p50)),
)
def repair_quantiles(p10: int, p50: int, p90: int) -> tuple:
    """Repair model quantile output (minutes, integer) so the
    interval is ordered and nonnegative. The median is kept as the
    anchor, clamped at zero; the tails move, the median does not."""
    med = max(0, p50)
    lo = min(max(0, p10), med)
    hi = max(p90, med)
    return (lo, med, hi)


@contract(
    requires=lambda rows, chunk: chunk >= 1,
    ensures=lambda rows, chunk, r:
    [cell for part in r for row in part for cell in row]
    == [cell for row in rows for cell in row]
    and all(1 <= len(part) <= chunk for part in r),
)
def chunk_rows(rows: list, chunk: int) -> list:
    """Split extracted table rows into chunks for batch export.
    Conservation contract: every cell exactly once, in order."""
    return [rows[i:i + chunk] for i in range(0, len(rows), chunk)]


def _quote_field(text: str) -> str:
    if any(ch in text for ch in ',"\r\n'):
        return '"' + text.replace('"', '""') + '"'
    return text


def _decode_field(text: str):
    if not text.startswith('"'):
        if any(ch in text for ch in ',"\r\n'):
            return None
        return text
    if len(text) < 2 or not text.endswith('"'):
        return None
    inner = text[1:-1]
    out = []
    i = 0
    while i < len(inner):
        if inner[i] == '"':
            if i + 1 < len(inner) and inner[i + 1] == '"':
                out.append('"')
                i += 2
            else:
                return None
        else:
            out.append(inner[i])
            i += 1
    return "".join(out)


@contract(
    requires=lambda text: isinstance(text, str),
    ensures=lambda text, r: r == text,
)
def csv_round_trip(text: str) -> str:
    """Quote one CSV field and decode it back. Identity contract."""
    return _decode_field(_quote_field(text))
