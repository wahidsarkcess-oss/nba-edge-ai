"""The operator in one call: request text -> clarification, proposal, list, or a read-only view of saved slips."""

from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nba_edge import sportybet_names as N
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import knowledge as K
from nba_edge.system_operator import names as NM
from nba_edge.system_operator import parser as P
from nba_edge.system_operator import proposal as PR
from nba_edge.system_operator import saved as SV

API = 7   # interface version; must equal freshness.EXPECTED_API (see freshness.py)
SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

READ_ONLY = ("Read-only: the operator retrieves and filters predictions the NBA Edge engines already made. It does not "
             "create predictions, save slips, change records or place bets.")
STATUS_TEXT = {"verified": "Verified", "verified_with_disclosures": "Verified, with disclosures",
               "failed": "Failed validation: do not use until the flagged problems are resolved",
               "empty": "No qualifying selections"}


@dataclass
class Result:
    kind: str                              # clarification | proposal | list | saved | walkthrough | answer
    request: str
    interpretation: list[str] = field(default_factory=list)
    clarification: str | None = None
    notes: list[str] = field(default_factory=list)
    proposal: PR.Proposal | None = None
    saved: dict | None = None
    walkthrough: list[str] | None = None
    walkthrough_title: str | None = None
    saved_filter: str | None = None        # the details of a request for a particular saved slip, in words
    saved_status: str | None = None        # latest | match | none | ambiguous | empty (saved.select)
    saved_matches: list = field(default_factory=list)   # [(kind, slip)]: matches or the closest slips, to choose from
    answer: K.Answer | None = None         # a question about the app (results, accuracy, data, models, pages)


def run(text: str, now=None, db_path: Path | None = None, pool_fn=None, saved_loaders: dict | None = None
        ) -> Result:
    # questions about the app ("how accurate are NBA picks?", "why did my last acca lose?") are answered from stored
    # records; anything else goes to the request parser exactly as before
    names = NM.catalog(NM.stored_teams(db_path))
    kn = K.answer(text, now=now, db_path=db_path, saved_loaders=saved_loaders, pool_fn=pool_fn, names=names)
    if kn is not None:
        return Result("answer", str(text).strip(), answer=kn)
    parsed = P.parse(text, names)
    interp = C.describe(parsed.constraints) if parsed.constraints is not None and \
        parsed.constraints.intent in ("proposal", "list") else []
    if not parsed.ok:
        return Result("clarification", parsed.text, interp, parsed.clarification, parsed.notes)
    c = parsed.constraints
    if c.intent in ("saved", "walkthrough"):
        saved = SV.load(db_path, **(saved_loaders or {}))
        res = Result(c.intent, parsed.text, [], None, parsed.notes, saved=saved)
        q = c.saved_query
        sel = SV.select(saved, q, now=now)
        res.saved_status = sel.status
        if q is not None and q.specific:
            res.saved_filter = sel.criteria
            res.saved_matches = sel.candidates
        if c.intent == "saved":
            if q is not None and q.specific:
                _filter_listing(res, sel)
            return res
        _walkthrough(res, sel)
        return res
    prop = PR.build(c, now=now, db_path=db_path, pool_fn=pool_fn)
    return Result(c.intent, parsed.text, interp, None, parsed.notes, proposal=prop)


def _unread_note(sel: SV.Selection, what: str) -> str | None:
    if not sel.unread:
        return None
    return f"Note: saved {' and '.join(sel.unread)} could not be read, so {what}"


def _filter_listing(res: Result, sel: SV.Selection) -> None:
    """A listing for particular saved slips shows only the slips that fit every detail (none when none fit)."""
    if sel.latest_of_kind:                       # "my saved mixed slips": every slip of that type
        keep = sel.candidates
    else:
        keep = [sel.item] if sel.status == "match" else (sel.candidates if sel.status == "ambiguous" else [])
    ids = {id(slip) for _kind, slip in keep}
    res.saved = {**res.saved, "accumulators": [s for s in res.saved.get("accumulators", []) if id(s) in ids],
                 "mixed": [s for s in res.saved.get("mixed", []) if id(s) in ids]}
    res.saved_matches = sel.candidates if sel.status == "none" else []
    res.notes = [*res.notes, f"Showing only saved slips that match your request: {sel.criteria}."]
    if sel.unreadable_times:
        res.notes.append(f"{sel.unreadable_times} saved slip(s) have no readable save time and could not be checked "
                         "against the date or time you gave.")
    note = _unread_note(sel, "a matching slip may be among them.")
    if note:
        res.notes.append(note)


def _walkthrough(res: Result, sel: SV.Selection) -> None:
    res.walkthrough = []
    if sel.status in ("latest", "empty") and (not res.saved_filter or sel.latest_of_kind):
        what = (sel.kind or "accumulator or mixed slip") if sel.latest_of_kind else "accumulator or mixed slip"
        if sel.item is None and sel.unread:
            res.walkthrough_title = (f"No walkthrough available: saved {' and '.join(sel.unread)} could not be read, "
                                     "so it is not known whether a saved slip exists.")
        elif sel.item is None:
            res.walkthrough_title = f"No saved {what} was found."
        else:
            kind, slip = sel.item
            res.walkthrough = SV.walkthrough(kind, slip)
            res.walkthrough_title = (f"Your latest saved {kind}"
                                     f"{(': ' + slip['name']) if slip.get('name') else ''}, saved "
                                     f"{str(slip.get('created_at', ''))[:16].replace('T', ' ')} UTC "
                                     f"({len(slip.get('legs', []))} legs, {slip.get('status', 'pending')})")
            if sel.unread:
                res.walkthrough.append(f"Note: saved {' and '.join(sel.unread)} could not be read, so this may not be "
                                       "your most recent saved slip.")
        return
    # a particular saved slip was asked for: show it only if it fits every detail; otherwise say so and ask
    extra = []
    if sel.unreadable_times:
        extra.append(f"{sel.unreadable_times} saved slip(s) have no readable save time and could not be checked "
                     "against the date or time you gave.")
    if sel.status == "match":
        kind, slip = sel.item
        res.walkthrough = SV.walkthrough(kind, slip)
        res.walkthrough_title = (f"Saved {kind} matching your request ({sel.criteria}): "
                                 f"{slip.get('name') or slip.get('booking_code') or slip.get('id')}, saved "
                                 f"{str(slip.get('created_at', ''))[:16].replace('T', ' ')} UTC "
                                 f"({len(slip.get('legs', []))} legs, {slip.get('status', 'pending')})")
        note = _unread_note(sel, "another slip matching your request may exist.")
        res.walkthrough += [*extra, *([note] if note else [])]
        return
    if sel.status == "ambiguous":
        kind, first = sel.candidates[0]
        example = (f"mixed slip with booking code {first['booking_code']}" if kind == "mixed slip" and
                   first.get("booking_code") else f"{kind} with ID {first.get('id', '...')}")
        res.walkthrough_title = (f"{len(sel.candidates)} saved slips match your request ({sel.criteria}). Which one "
                                 "do you mean? Add the time or the ID shown below, for example 'Walk me through the "
                                 f"{example}'.")
        res.saved_matches = sel.candidates
    elif sel.status == "empty" and not sel.unread:
        res.walkthrough_title = (f"No saved accumulator or mixed slip was found, so none matches your request "
                                 f"({sel.criteria}).")
    else:
        what = "matches your request" if not sel.unread else "that could be read matches your request"
        res.walkthrough_title = (f"No saved slip {what} ({sel.criteria}). Nothing else was shown in its place. "
                                 "Please check the date, time or number of legs"
                                 + (" (the closest saved slips are listed below)." if sel.candidates else "."))
        res.saved_matches = sel.candidates
    note = _unread_note(sel, "a matching slip may be among them.")
    res.walkthrough += [*extra, *([note] if note else [])]


def exclusion_summary(p: PR.Proposal, examples: int = 3) -> list[dict]:
    """[{reason, count, examples}] in a fixed reason order."""
    if p.excluded.empty:
        return []
    out = []
    for code in PR.REASON_ORDER:
        g = p.excluded[p.excluded["reason_code"] == code]
        if g.empty:
            continue
        ex = [f"{r['match']} - {r['market']}" for r in N.rows(g.head(examples)).to_dict("records")]
        out.append({"code": code, "reason": PR.REASON_LABELS.get(code, code), "count": len(g), "examples": ex,
                    "first": g["reason"].iloc[0]})
    return out


def _wanted(c: C.Constraints) -> str:
    """The names of a request in a few words: "Premier League", "Everton", "the teams and leagues you named"."""
    said = [f"{NM.league_label(x).split(' - ')[-1]} ({NM.COUNTRY[x]})" for x in c.leagues] + [NM.short(t) for t in c.teams] + \
        [f"{NM.short(a)} vs {NM.short(b)}" for a, b in c.matches]
    return " or ".join(said) if len(said) <= 3 else "matching"


def headline(p: PR.Proposal) -> str:
    c = p.constraints
    n = len(p.selected)
    what = "selection" if n == 1 else "selections"
    if p.pool_rows == 0:
        return "The system has no upcoming selections in this window yet, so there is nothing to retrieve."
    if n == 0 and c.named:
        return f"No {_wanted(c)} pick qualifies for {p.window.label}. No other team or league was used instead."
    if n == 0 and c.clock is not None:      # the pool's own number counts the whole day
        return f"No selection qualifies for {p.window.label}. Nothing was invented to fill the gap."
    if n == 0:
        return (f"None of the {p.pool_rows} pool selections in {p.window.label} passes your filters. Nothing was "
                "invented to fill the gap.")
    head = f"{n} {what} retrieved from the system pool for {p.window.label}"
    if c.count is not None:
        head += f" ({n} of {c.count} requested)"
    price = p.combined.get("independent_price")
    if c.reach_odds is not None:
        head += f"; worth odds of about {p.combined['worth']:.2f} together ({c.reach_odds:g} asked for)"
    elif c.intent == "proposal":
        head += f"; combined odds {price:.2f}" if price else "; combined odds not available (unpriced selection)"
    return head + "."


def selected_table(p: PR.Proposal) -> pd.DataFrame:
    """Every detail of the selections: match, pick, chance and odds first, where each one comes from last."""
    s = N.rows(p.selected)                     # team and league names as on SportyBet
    from nba_edge.mixed_slip import kickoff_gh
    return pd.DataFrame({
        "Fixture": s["match"], "Market / system selection": s["market"], "System probability": s["prob"],
        "Reference odds": s["price"], "Kick-off (Accra)": [kickoff_gh(t) for t in s["t"]],
        "Competition": s["competition"], "Sport": s["sport"].replace(C.SPORT_LABEL),
        "Confidence": s["confidence"].fillna("not stored"),
        "Price source": s["price_source"].where(s["price"].notna(), "no stored price"), "Why it passed": s["why"],
        "NBA raw probability": s["nba_raw_prob"], "Confidence basis": s["confidence_basis"], "Pool rank": s["rank"],
        "Prediction ID": s["prediction_id"], "Source": s["source_table"], "Model version": s["model_version"],
        "Predicted at": s["created_at"]})
