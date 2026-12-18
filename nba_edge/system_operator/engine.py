"""The operator in one call: request text -> clarification, proposal, list, or a read-only view of saved slips."""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import parser as P
from nba_edge.system_operator import proposal as PR
from nba_edge.system_operator import saved as SV

READ_ONLY = ("Read-only: the operator retrieves and filters predictions the NBA Edge engines already made. It does not "
             "create predictions, save slips, change records or place bets.")
STATUS_TEXT = {"verified": "Verified", "verified_with_disclosures": "Verified, with disclosures",
               "failed": "Failed validation: do not use until the flagged problems are resolved",
               "empty": "No qualifying selections"}


@dataclass
class Result:
    kind: str                              # clarification | proposal | list | saved | walkthrough
    request: str
    interpretation: list[str] = field(default_factory=list)
    clarification: str | None = None
    notes: list[str] = field(default_factory=list)
    proposal: PR.Proposal | None = None
    saved: dict | None = None
    walkthrough: list[str] | None = None
    walkthrough_title: str | None = None


def run(text: str, now=None, db_path: Path | None = None, pool_fn=None, saved_loaders: dict | None = None
        ) -> Result:
    parsed = P.parse(text)
    interp = C.describe(parsed.constraints) if parsed.constraints is not None and \
        parsed.constraints.intent in ("proposal", "list") else []
    if not parsed.ok:
        return Result("clarification", parsed.text, interp, parsed.clarification, parsed.notes)
    c = parsed.constraints
    if c.intent in ("saved", "walkthrough"):
        saved = SV.load(db_path, **(saved_loaders or {}))
        res = Result(c.intent, parsed.text, [], None, parsed.notes, saved=saved)
        if c.intent == "walkthrough":
            last = SV.latest(saved)
            unread = [("mixed slips" if what == "mixed" else "accumulators") for what in saved.get("errors", {})]
            if last is None and unread:
                res.walkthrough = []
                res.walkthrough_title = (f"No walkthrough available: saved {' and '.join(unread)} could not be read, "
                                         "so it is not known whether a saved slip exists.")
            elif last is None:
                res.walkthrough = []
                res.walkthrough_title = "No saved accumulator or mixed slip was found."
            else:
                kind, slip = last
                res.walkthrough = SV.walkthrough(kind, slip)
                res.walkthrough_title = (f"Your latest saved {kind}"
                                         f"{(': ' + slip['name']) if slip.get('name') else ''}, saved "
                                         f"{str(slip.get('created_at', ''))[:16].replace('T', ' ')} UTC "
                                         f"({len(slip.get('legs', []))} legs, {slip.get('status', 'pending')})")
                if unread:
                    res.walkthrough.append(f"Note: saved {' and '.join(unread)} could not be read, so this may not be "
                                           "your most recent saved slip.")
        return res
    prop = PR.build(c, now=now, db_path=db_path, pool_fn=pool_fn)
    return Result(c.intent, parsed.text, interp, None, parsed.notes, proposal=prop)


def exclusion_summary(p: PR.Proposal, examples: int = 3) -> list[dict]:
    """[{reason, count, examples}] in a fixed reason order."""
    if p.excluded.empty:
        return []
    out = []
    for code in PR.REASON_ORDER:
        g = p.excluded[p.excluded["reason_code"] == code]
        if g.empty:
            continue
        ex = [f"{r['match']} - {r['market']}" for r in g.head(examples).to_dict("records")]
        out.append({"code": code, "reason": PR.REASON_LABELS.get(code, code), "count": len(g), "examples": ex,
                    "first": g["reason"].iloc[0]})
    return out


def headline(p: PR.Proposal) -> str:
    c = p.constraints
    n = len(p.selected)
    what = "selection" if n == 1 else "selections"
    if p.pool_rows == 0:
        return "The system has no upcoming selections in this window yet, so there is nothing to retrieve."
    if n == 0:
        return (f"None of the {p.pool_rows} pool selections in {p.window.label} passes your filters. Nothing was "
                "invented to fill the gap.")
    head = f"{n} {what} retrieved from the system pool for {p.window.label}"
    if c.count is not None:
        head += f" ({n} of {c.count} requested)"
    price = p.combined.get("independent_price")
    if c.intent == "proposal":
        head += f"; combined odds {price:.2f}" if price else "; combined odds not available (unpriced selection)"
    return head + "."


def selected_table(p: PR.Proposal) -> pd.DataFrame:
    s = p.selected
    from nba_edge.mixed_slip import kickoff_gh
    return pd.DataFrame({
        "Pool rank": s["rank"], "Prediction ID": s["prediction_id"], "Source": s["source_table"],
        "Sport": s["sport"].replace({"Soccer": "Football"}), "Competition": s["competition"], "Fixture": s["match"],
        "Kick-off (Accra)": [kickoff_gh(t) for t in s["t"]], "Market / system selection": s["market"],
        "System probability": s["prob"], "NBA raw probability": s["nba_raw_prob"],
        "Reference odds": s["price"], "Price source": s["price_source"].where(s["price"].notna(), "no stored price"),
        "Confidence": s["confidence"].fillna("not stored"), "Confidence basis": s["confidence_basis"],
        "Model version": s["model_version"], "Predicted at": s["created_at"], "Why it passed": s["why"]})
