"""Saved accumulators and saved mixed slips, read back only.

Uses the existing readers and graders unchanged: ``accumulator.load_slips`` + ``accumulator.grade`` and
``mixed_slip_store.load`` + ``mixed_slip.settle``. Nothing here saves, removes or edits a slip, and a storage error is
reported, never hidden or worked around.
"""

from __future__ import annotations

from pathlib import Path

from nba_edge import accumulator as A
from nba_edge import mixed_slip as M


def load(db_path: Path | None = None, load_accumulators=None, load_mixed=None) -> dict:
    out = {"accumulators": [], "mixed": [], "errors": {}}
    try:
        out["accumulators"] = A.grade((load_accumulators or A.load_slips)(), db_path)
    except Exception as exc:  # noqa: BLE001 - storage not configured or unreachable
        out["errors"]["accumulators"] = f"{type(exc).__name__}: {exc}"
    try:
        if load_mixed is None:
            from nba_edge import mixed_slip_store as S
            load_mixed = S.load
        out["mixed"] = M.settle(load_mixed(), db_path)
    except Exception as exc:  # noqa: BLE001
        out["errors"]["mixed"] = f"{type(exc).__name__}: {exc}"
    return out


def latest(saved: dict) -> tuple[str, dict] | None:
    """('accumulator' | 'mixed slip', record) for the most recently saved slip of either kind."""
    items = [("accumulator", s) for s in saved.get("accumulators", [])] + \
            [("mixed slip", s) for s in saved.get("mixed", [])]
    if not items:
        return None
    return max(items, key=lambda x: str(x[1].get("created_at") or ""))


def walkthrough(kind: str, slip: dict) -> list[str]:
    """One line per leg, as saved: match, selection, kick-off (Ghana time), probability and price at saving, and the
    app's provisional result."""
    lines = []
    for i, leg in enumerate(slip.get("legs", []), 1):
        prob = leg.get("prob", leg.get("model_prob"))
        price = leg.get("price", leg.get("reference_price"))
        sb = leg.get("sportybet_odds")
        bits = [f"{i}. {leg.get('match')} - {leg.get('slip_outcome') or leg.get('market')}",
                f"kick-off {M.kickoff_gh(leg.get('t'))} (Ghana time)"]
        if prob is not None:
            bits.append(f"system probability when saved {float(prob):.1%}")
        if price is not None:
            bits.append(f"stored reference price {float(price):.2f}")
        if sb is not None:
            bits.append(f"SportyBet odds you entered {float(sb):.2f}")
        bits.append(f"result: {leg.get('status', 'pending')} (provisional, from the app's stored scores)")
        lines.append(" · ".join(bits))
    return lines
