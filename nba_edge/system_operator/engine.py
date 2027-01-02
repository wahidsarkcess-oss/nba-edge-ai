"""The operator in one call: request text -> clarification, proposal, list, or a read-only view of saved slips."""

from __future__ import annotations

import hashlib
import math
import re
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nba_edge import accumulator as A
from nba_edge import sportybet_names as N
from nba_edge.system_operator import changes as CH
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import knowledge as K
from nba_edge.system_operator import names as NM
from nba_edge.system_operator import parser as P
from nba_edge.system_operator import proposal as PR
from nba_edge.system_operator import ready as RY  # noqa: F401 - the page reads it from here
from nba_edge.system_operator import saved as SV

API = 7   # interface version; must equal freshness.EXPECTED_API (see freshness.py)
SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

LONGEST = 2000                             # letters of a request: far more than one needs, and still read at once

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
    if len(said := str(text or "").strip()) > LONGEST:
        return Result("clarification", said, clarification=f"That is too long for a request. Please say it in fewer words, for example '{P.EXAMPLES[0]}'.")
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


# ---------------------------------------------------------------- a list that the user goes on changing
ROW = ["key", "match_key", "sport", "competition", "match", "t", "market", "side", "prob", "price"]
TRAIL = 30                                 # so many changes can be taken back


def talk_about(request: str, res: Result) -> dict | None:
    """What the page keeps of a list so that it can be changed (``change``), as plain data. None when it is no list of picks."""
    if res.proposal is None:
        return None
    asked = res.proposal.constraints.to_dict()
    return {"request": request, "base": asked, "constraints": asked, "rows": [], "found": 0, "history": [],
            "said": [], "ask": None, "pending": None, "new": []}


def drawn(p: PR.Proposal, show: int | None = None) -> dict:
    """The picks as the page draws them, for what it keeps: the numbers in a change are their places. ``show``: how many, if the user has
    asked for more than the page lists at once (``constraints.listed``)."""
    return {"rows": p.selected.head(show or C.listed(p.constraints))[ROW].to_dict("records"), "found": len(p.selected)}


def again(talk: dict, now=None, db_path: Path | None = None, pool_fn=None) -> Result:
    """The list as changed so far, retrieved again from the current predictions. ``constraints.ConstraintError`` when what the page
    kept cannot be read, for example after an update of the app."""
    c = C.from_dict(talk["constraints"])
    if not talk["history"]:
        return run(talk["request"], now=now, db_path=db_path, pool_fn=pool_fn)
    return Result(c.intent, talk["request"], C.describe(c), proposal=PR.build(c, now=now, db_path=db_path, pool_fn=pool_fn))


def change(talk: dict, text: str, now=None, db_path: Path | None = None, pool_fn=None) -> tuple[Result, dict]:
    """A change to a list: what to show, and what the page keeps from now on. Several wishes in one text are followed in turn, all of them
    or none. The list stays as it was, and the reason is given, when a wish cannot be read, when no pick would be left, or when it asks
    for new picks and none qualifies."""
    where = {"now": now, "db_path": db_path, "pool_fn": pool_fn}
    names = NM.catalog(NM.stored_teams(db_path))
    plain = {**talk, "said": [], "ask": None, "pending": None, "new": []}

    def stays(ask: str | None, pending: dict | None = None, said: tuple = ()) -> tuple[Result, dict]:
        return again(talk, **where), {**plain, "ask": ask, "pending": pending, "said": list(said)}

    steps = CH.steps(text, talk["pending"])
    at, done, said, p = plain, [], [], None      # the list, the changes and what to say of them, as far as the wishes were followed
    for i, step in enumerate(steps):
        c, rows, past = C.from_dict(at["constraints"]), at["rows"], at["history"]
        ch = CH.read(step, c, rows, names, talk["pending"] if len(steps) == 1 else None, talk["rows"])
        if ch.action == "keep":                  # "don't remove Madrid", "great"
            continue
        if ch.action is not None:                # undo, reset
            if not past:
                return stays("This is the list as you first asked for it, so there is nothing to take back.")
            at = {**at, "constraints": past[-1]["constraints"], "history": past[:-1]} if ch.action == "undo" else \
                {**at, "constraints": talk["base"], "history": []}
            said.append(f"Back to the list before '{past[-1]['text']}'." if ch.action == "undo" else
                        "Back to the list as you first asked for it.")
            res = again(at, **where)
            if len(steps) == 1:
                return res, {**at, "said": said}
            p, at = res.proposal, {**at, **drawn(res.proposal)}
            continue
        asks = CH.is_question(step)
        if (ch.unread or asks or step.endswith("?")) and K.answer(step, **where, names=names) is not None:
            return stays("That is a question about the app, not a change to this list. Please ask it in the box at the top.")
        if asks:
            return stays(f"That reads like a question, so nothing was changed. {CH.HINT}")
        if ch.same and i < len(steps) - 1 + bool(done):
            continue
        if ch.constraints is None:
            if ch.unread and len(steps) == 1:    # in the user's own words
                ch.ask = re.sub(re.escape(f"'{step}'"), lambda _m: f"'{' '.join(text.split())}'", ch.ask, count=1, flags=re.IGNORECASE)
            return stays(ch.ask, CH.within(ch.pending, steps, i))
        p = PR.build(ch.constraints, **where)
        got = p.selected[ROW].to_dict("records")
        hint = " ".join(["", *p.why[:2]]) if p.why else CH.widen_hint(ch.constraints)
        if rows and not got:
            return stays(ch.none or f"No pick qualifies then, so the list stays as it was.{hint}")
        if rows and ch.new and not {r["key"] for r in got} - {r["key"] for r in rows}:
            return stays(f"No other {ch.of + ' ' if ch.of else ''}pick qualifies{' to take the place' if ch.swap else ''}, so the list stays "
                         f"as it was.{' ' + ch.only_out if ch.only_out else ''}{hint}")
        if ch.beats is not None and (worth := math.prod(A.worth(p.selected))) <= ch.beats:
            n = len(got)
            return stays(f"Only {n} pick{'s' * (n != 1)} that fit{'s' * (n == 1)} {'is' if n == 1 else 'are'} worth odds of "
                         f"{ch.constraints.min_odds:.2f} or more, about {worth:,.2f}{' together' * (n > 1)}. This list is worth about "
                         f"{ch.beats:,.2f}, so it stays as it was. More picks pay more too: say for example '2 more'.")
        said += [*ch.said, ch.to_fill] if ch.to_fill and len(steps) == 1 else ch.said
        done.append(ch)
        at = {**at, "constraints": ch.constraints.to_dict(), **drawn(p)}
    if p is None:
        return stays(None, said=("Nothing was changed.",))
    own = " ".join(text.split())                 # an answer ("3 and 4") says too little by itself, so the change that it completes is kept
    words = (" and ".join(steps) if len(steps) > 1 else ch.text) if talk["pending"] else own
    return _news(talk, at, done, said, p, words if len(words) <= 60 else f"{words[:57].rstrip()}...")


def _news(talk: dict, at: dict, done: list[CH.Change], said: list[str], p: PR.Proposal, text: str) -> tuple[Result, dict]:
    """The changed list, with what is new in it and what is gone."""
    c, rows, got = p.constraints, talk["rows"], p.selected[ROW].to_dict("records")
    had = {r["key"] for r in rows}
    new = [r for r in got if r["key"] not in had]
    said = list(dict.fromkeys([*said, *_left(c, C.from_dict(talk["constraints"]), p, rows, got)]))
    of = f"{done[-1].of} " if done and done[-1].of else ""
    if c.count is None and c.reach_odds is None:
        said.append(f"The list has {len(got):,} pick{'s' * (len(got) != 1)} now" + (f", {talk['found']:,} before." if talk["found"] else "."))
        new = []
    elif new and len(new) == len(got) and rows:
        said.append("All picks are new." if len(got) > 1 else "The pick is new.")
        new = []
    elif new:
        said.append(f"New: {_few([f'{x['match']}, {x['market']}' for x in N.rows(pd.DataFrame(new)).to_dict('records')])}.")
        if 0 < len(new) < sum(ch.new for ch in done):
            said.append(f"No other {of}pick qualifies.")
        than, low = next((ch.than for ch in done if ch.than is not None and ch.swap), None), min(float(r["prob"]) for r in new)
        if than is not None and f"{low:.0%}" != f"{than:.0%}" and low < than:            # the likelier ones were in the list already
            said.append(f"The new pick is less likely than the one it replaces: {low:.0%} instead of {than:.0%}." if len(new) == 1 else
                        f"The new picks are less likely than those they replace: from {low:.0%} instead of {than:.0%}.")
    elif len(got) == len(rows):
        said.append("The picks stay the same. The change counts for new ones too.")
    return Result(c.intent, talk["request"], C.describe(c), proposal=p), \
        {**talk, "constraints": c.to_dict(), "said": said, "ask": None, "pending": None, "new": [r["key"] for r in new],
         "history": [*talk["history"], {"text": text, "constraints": talk["constraints"]}][-TRAIL:]}


LIMITS = {"below_min_prob": ("min_prob",), **dict.fromkeys(("no_price", "below_min_odds", "above_max_odds", "low_odds", "below_min_worth",
                                                            "above_max_worth"), ("min_odds", "max_odds"))}


def _left(c: C.Constraints, before: C.Constraints, p: PR.Proposal, rows: list[dict], got: list[dict]) -> list[str]:
    """What to say of the picks that are no longer in the list: with the reason when they should have stayed (their match has started,
    say), else by name. Those that the change itself named are left to it."""
    named, there = {key for key, _name in c.not_matches}, {r["match_key"] for r in got}
    gone = [r for r in rows if r["match_key"] not in there and r["match_key"] not in named]
    limits = {code for code, names in LIMITS.items() if any(getattr(c, x) != getattr(before, x) for x in names)}
    reasons: dict[str, list[str]] = {}
    wished = set()                            # out because of the limit that was asked for: no news
    for r in gone:
        if r["key"] in c.keep:
            why = p.excluded[p.excluded["key"] == r["key"]]
            if len(why) and why["reason_code"].iloc[0] in limits:
                wished.add(r["key"])
                continue
            reasons.setdefault(why["reason"].iloc[0] if len(why) else "It has started." if pd.Timestamp(r["t"]) <= p.now else
                               "The app has no pick for it any more.", []).append(N.row(r)["match"])
    out = [f"{_few(names)} {'is' if len(names) == 1 else 'are'} out: "
           + (why if len(names) == 1 else re.sub(r"\bit\b(?=\.| any more)", "them", why).replace("It has started.", "They have started."))
           for why, names in list(reasons.items())[:3]]
    if more := sum(map(len, list(reasons.values())[3:])):
        out.append(f"{more} more {'is' if more == 1 else 'are'} out. The reasons are under 'Excluded' below.")
    others = list(dict.fromkeys(N.row(r)["match"] for r in gone if r["key"] not in c.keep or r["key"] in wished))
    if others and (c.count is not None or c.reach_odds is not None) and {r["key"] for r in rows} & {r["key"] for r in got}:
        out.append(f"Out: {_few(others)}.")
    return out


def _few(names: list[str]) -> str:
    return "; ".join(names[:3]) + (f" and {len(names) - 3} more" if len(names) > 3 else "")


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
        head += f"; worth odds of about {p.combined['worth']:,.2f} together ({c.reach_odds:g} asked for)"
    elif c.intent == "proposal":
        head += f"; combined odds {price:,.2f}" if price else "; combined odds not available (unpriced selection)"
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
