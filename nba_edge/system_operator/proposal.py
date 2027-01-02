"""Proposal: the user's filters applied to the existing pool, in the Accumulator Builder's order, and checked.

Selection rule (approved in review, and the only one): walk the pool from its first row to its last, in the order
``retrieval.load_pool`` gives (strong football favourites to win, then the highest existing probability). A row
qualifies when it passes every filter, traces to its stored prediction record and passes the mandatory checks
(``_mandatory``: the existing fixture, start-time and settlement checks and the mixed slip's blocking leg rules). A row
that fails a mandatory check is excluded with the exact reason and the next
qualifying row takes its place. For an accumulator ("proposal"), and for any request for a number of selections, only
the first qualifying row of each fixture is kept (``fixture_ids``); a prediction search without a number ("list")
keeps every qualifying row, several markets of one match included. The result is the first N qualifying rows after
that (all of them when no N is given). With numbers per group ("2 over 1.5 and 2 BTTS", "3 NBA and 3 football") a
qualifying row is kept only while its group is short of its number, and with a limit per market ("from different
markets") only while its market is under the limit; the walk is the same, so each group holds its own first qualifying
rows and a group that falls short is reported, never filled from another. There is no scoring, no re-ordering and no
search over
combinations. "10 odds" without a number of selections (``Constraints.reach_odds``) is the same walk: it ends with the
selection at which the ones taken are worth that much together.

A list that the user changes ("2 more", "add Arsenal", "replace number 3": ``changes``) is walked the same way, with its own
picks first (``Constraints.keep``), so that what the user did not mention stays; each still has to qualify. A kind of pick
that the user adds (``Constraints.including``) is taken up to its number, the other places go to every pick that fits.

A request for a number of selections starts at the Accumulator Builder's smallest odds unless the user says otherwise
(``Constraints.starts_at``), judged as the Builder does (``accumulator.worth``: the stored price or 1 / the chance, for
football goals the lower of the two). An odds limit of the user's own is judged by the stored price; without one a
football selection counts with 1 / its chance where ``Constraints.price_required`` allows it. That figure only decides
whether a selection is kept: it is named as such in the reasons and never shown as a price.

Combined odds (accumulators only) are a target that is reported as met or not met; the selections are
never changed to reach it, and a shortfall in the number of selections is reported, never filled.

Every pool row the operator looked at and did not use is returned with the reason. Checks reuse the existing
engines: ``accumulator.combine`` (combined figures), ``acc_quality.check_legs`` (fixture, start time, settlement,
freshness) and ``mixed_slip.build`` / ``validate`` (supported sports, duplicates, expired legs). Combined odds are
also recomputed independently from the selected decimal prices and must agree with ``combine``.
"""

from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nba_edge import acc_quality as Q
from nba_edge import accumulator as A
from nba_edge import sportybet_names as N
from nba_edge.leagues import playable
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import hours as H
from nba_edge.system_operator import names as NM
from nba_edge.system_operator import retrieval as R

SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

REASONS = {
    "sport_not_requested": "Sport not requested.",
    "name_not_requested": "Not a team or league you named.",
    "name_left_out": "A team or league you left out.",
    "match_left_out": "A match you took out of this list.",
    "other_side": "A win for the other team: you asked for {team}.",
    "unsupported_sport": "{sport} is not supported by the operator (NBA, college basketball and football with a draw estimate "
                         "only).",
    "no_record_screener": "Goals-screener estimate with no saved goals prediction yet (goals predictions are saved "
                          "about 36 hours before kick-off), so it cannot be traced.",
    "outside_dates": "Kicks off outside the requested dates.",
    "outside_hours": "Kicks off at {when}, not within {hours} (Ghana time).",
    "kicked_off": "Kick-off has passed or its time is unreadable.",
    "invalid_prob": "The system probability is missing or invalid.",
    "below_min_prob": "System probability {prob:.1%} is below the {lim:.0%} minimum.",
    "market_not_requested": "Market not requested.",
    "market_left_out": "A market you left out.",
    "probably_locked": "SportyBet probably locks this winner: its price is under {lim:.2f} or not known.",
    "no_record": "No stored prediction record was found for this selection.",
    "record_settled": "The stored prediction is already settled.",
    "record_mismatch": "Does not match its stored prediction record ({detail}).",
    "invalid_price": "The stored price is not a valid decimal price above 1.00.",
    "no_price": "No stored price, so the requested odds filters cannot be applied to it.",
    "below_min_odds": "Odds {price:.2f} are below the {lim:.2f} minimum.",
    "above_max_odds": "Odds {price:.2f} are above the {lim:.2f} maximum.",
    "low_odds": "Worth {price:.2f}, less than the {lim:.2f} the operator starts at. Say 'any odds' to include it.",
    "below_min_worth": "No stored price, and its {prob:.1%} chance is worth {price:.2f}, below the {lim:.2f} minimum.",
    "above_max_worth": "No stored price, and its {prob:.1%} chance is worth {price:.2f}, above the {lim:.2f} maximum.",
    "failed_check": "Failed a mandatory check: {detail}",
    "checks_unavailable": "The mandatory fixture, start-time and settlement checks could not run ({detail}), so it "
                          "cannot be offered.",
    "same_match": "A higher-ranked selection from the same match was kept (one selection per match).",
    "beyond_count": "Qualifies, but the first {lim} qualifying selections were already taken.",
    "odds_reached": "Qualifies, but the selections before it are worth odds of {lim:g} already.",
    "group_full": "Qualifies, but the {lim} {group} selection(s) you asked for were already taken.",
    "market_limit": "Qualifies, but {lim} selection(s) from {group} were already taken (your limit per market).",
}
REASON_ORDER = list(REASONS)
# Short, complete group labels for the exclusion summary (REASONS holds the per-selection text, some of it templated).
REASON_LABELS = {
    "sport_not_requested": "Sport not requested",
    "name_not_requested": "Not a team or league you named",
    "name_left_out": "A team or league you left out",
    "match_left_out": "A match you took out of this list",
    "other_side": "A win for the other team",
    "unsupported_sport": "Sport not supported by the operator",
    "no_record_screener": "Goals-screener estimate with no saved goals prediction yet",
    "outside_dates": "Kicks off outside the requested dates",
    "outside_hours": "Kicks off outside the time of day you asked for",
    "kicked_off": "Kick-off has passed or its time is unreadable",
    "invalid_prob": "System probability missing or invalid",
    "below_min_prob": "System probability below the requested minimum",
    "market_not_requested": "Market not requested",
    "market_left_out": "A market you left out",
    "probably_locked": "A college winner that SportyBet probably locks",
    "no_record": "No stored prediction record",
    "record_settled": "Stored prediction already settled",
    "record_mismatch": "Does not match its stored prediction record",
    "invalid_price": "Stored price is not a valid decimal price",
    "no_price": "No stored price, so the requested odds filters cannot be applied to it",
    "below_min_odds": "Odds below the requested minimum",
    "above_max_odds": "Odds above the requested maximum",
    "low_odds": "Worth less than the odds the operator starts at (say 'any odds' to include them)",
    "below_min_worth": "No stored price, and worth less than the requested minimum by its chance",
    "above_max_worth": "No stored price, and worth more than the requested maximum by its chance",
    "failed_check": "Failed a mandatory check",
    "checks_unavailable": "Mandatory checks could not run",
    "same_match": "A higher-ranked selection from the same match was kept",
    "beyond_count": "Qualifies, but the requested number of selections was already reached",
    "odds_reached": "Qualifies, but the odds you asked for were already reached",
    "group_full": "Qualifies, but the number asked for its sport or market was already reached",
    "market_limit": "Qualifies, but the limit per market was already reached",
}
CHECK_FAILS = ("fixture", "start_time", "settlement")      # acc_quality checks that make a leg unusable
SAVED_WHEN = "Predictions are saved 24 to 36 hours before the start."
PRICE_NOTE = ("Odds are stored reference prices from the app's free feeds (NBA: best stored pre-tip-off moneyline "
              "across bookmakers; football and college winners: the price stored with the prediction). They are NOT live "
              "SportyBet odds. "
              "Check every price on SportyBet yourself.")


@dataclass
class Proposal:
    constraints: C.Constraints
    window: R.Window
    now: pd.Timestamp
    pool_rows: int
    selected: pd.DataFrame
    qualifying: int
    excluded: pd.DataFrame
    combined: dict
    checks: list[dict]
    status: str                               # verified | verified_with_disclosures | failed | empty
    unmet: list[str] = field(default_factory=list)
    disclosures: list[str] = field(default_factory=list)
    leg_checks: pd.DataFrame | None = None
    why: list[str] = field(default_factory=list)      # of ``unmet``: why a team, league or market asked for has no pick


def _price(x) -> tuple[float | None, bool]:
    """(price, valid). Missing -> (None, True); present but not a finite decimal above 1.00 -> (None, False)."""
    if x is None or (isinstance(x, float) and math.isnan(x)) or (not isinstance(x, (int, float)) and pd.isna(x)):
        return None, True
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None, False
    return (f, True) if math.isfinite(f) and f > 1.0 else (None, False)


def _prob(x) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) and 0.0 <= f <= 1.0 else None


def _reason(code: str, **kw) -> str:
    try:
        return REASONS[code].format(**kw)
    except (KeyError, ValueError, IndexError):
        return REASONS[code].split("{")[0].strip()


def _outside_odds(c: C.Constraints, r: dict, price: float | None, worth: float) -> tuple[str, dict] | None:
    """The odds limit a selection breaks, as (reason code, its numbers), or None. ``worth``: see ``accumulator.worth``."""
    counts, unpriced = (worth, True) if price is None else (price, False)
    kw = {"price": counts, "prob": r["prob"]}
    if c.starts_at is not None:
        if worth < c.starts_at and r.get("side") not in c.free_sides:
            return "low_odds", {**kw, "price": worth, "lim": c.starts_at}
    elif c.min_odds is not None and counts < c.min_odds:
        return "below_min_worth" if unpriced else "below_min_odds", {**kw, "lim": c.min_odds}
    if c.max_odds is not None and counts > c.max_odds:
        return "above_max_worth" if unpriced else "above_max_odds", {**kw, "lim": c.max_odds}
    return None


def _other_side(c: C.Constraints, r: dict) -> str | None:
    """The team asked for when a match-winner row picks its opponent ("Arsenal to win"), or None."""
    if not c.teams or "win" not in c.markets or (side := NM.side_team(r)) is None:
        return None
    mine = [t for t in c.teams if NM.plays(t, r)]
    if not mine or any(NM.words(NM.split_team(t)[1]) == NM.words(side) for t in mine):
        return None
    return NM.short(mine[0])


def _named_without(c: C.Constraints, take: list[dict], excluded: list[dict], now_ts, w: R.Window,
                   db_path) -> list[str]:
    """One sentence for each team, league or match named that has no selection in the result, with the reason."""
    out = []
    several = [c.leagues] if len(c.leagues) > 3 else [(k,) for k in c.leagues]       # "English legs": one answer for all
    added = [k.split("&") for k, _n in c.including]
    several += [tuple(p[7:].split("+")) for parts in added for p in parts if p.startswith("league:")]
    teams = list(dict.fromkeys((*c.teams, *(p[5:] for parts in added for p in parts if p.startswith("team:")))))
    groups = [("league", ks, (lambda r, ks=ks: str(r["key"]).partition(":")[0] in ks)) for ks in several]
    groups += [("team", t, (lambda r, t=t: NM.plays(t, r))) for t in teams]
    groups += [("match", m, (lambda r, m=m: NM.plays(m[0], r) and NM.plays(m[1], r))) for m in c.matches]
    empty = [g for g in groups if not any(g[2](r) for r in take)]
    for kind, x, fits in empty[:6]:
        label = f"The {len(x)} leagues you named" if len(x) > 1 and kind == "league" else \
            NM.league_label(x[0]) if kind == "league" else NM.short(x) if kind == "team" else \
            f"{NM.short(x[0])} vs {NM.short(x[1])}"
        out.append(f"{label}: {_why_none(c, kind, x, [e for e in excluded if fits(e)], now_ts, w, db_path)}")
    return out


def _why_none(c: C.Constraints, kind: str, x, dropped: list[dict], now_ts, w: R.Window, db_path) -> str:
    if c.markets:                                             # a pick of another market would not have answered the request
        dropped = [e for e in dropped if c.wants(e["sport"], e["side"])]
    by = {code: [e for e in dropped if e["reason_code"] == code] for code in {e["reason_code"] for e in dropped}}
    if "beyond_count" in by or "group_full" in by or "odds_reached" in by:
        return ("its picks rank below the ones shown. For a number of each, ask for example '3 Premier League and 2 La Liga legs'.")
    if "low_odds" in by:
        n = len(by["low_odds"])
        return f"{n} pick{'s' if n > 1 else ''} worth less than {c.starts_at:.2f}. Add 'any odds' to your request to see {'them' if n > 1 else 'it'}."
    if "below_min_prob" in by:
        best = max(by["below_min_prob"], key=lambda e: e["prob"])
        r = N.row(best)
        least = max(C.MIN_PROB_RANGE[0], math.floor(best["prob"] * 20) / 20)
        ask = f" Add 'at least {least:.0%}' to your request to see it." if best["prob"] >= C.MIN_PROB_RANGE[0] else ""
        return (f"no pick reaches the {c.min_prob:.0%} minimum. The most likely is {r['match']}, {r['market']}, at "
                f"{best['prob']:.0%}.{ask}")
    if "other_side" in by:
        r = N.row(by["other_side"][0])
        return f"the system's pick in {r['match']} is {r['market']}, at {r['prob']:.0%}."
    waiting = by.pop("no_record_screener", [])
    by.pop("outside_dates", None)
    if other_hours := by.pop("outside_hours", None):
        if not by:
            return f"no match at {H.text(c.clock)}. The next one is {_when(min(other_hours, key=lambda e: e['t']))}."
    if by:
        code = max(by, key=lambda k: len(by[k]))
        return f"nothing qualifies ({REASON_LABELS[code][0].lower()}{REASON_LABELS[code][1:]})."
    teams = [] if kind == "league" else [x] if kind == "team" else list(x)
    coming = R.upcoming(x if kind == "league" else (), teams, now_ts.to_pydatetime(), db_path)
    if kind == "match" and len(coming):
        coming = coming[[NM.plays(x[0], r) and NM.plays(x[1], r) for r in coming.to_dict("records")]]
    if coming.empty:
        return "no upcoming match in the app's fixtures, which reach about a month ahead." if not waiting else \
            f"no saved prediction yet. {SAVED_WHEN}"
    when = _when(coming.iloc[0].to_dict())
    inside = coming[(coming["t"] >= w.start) & (coming["t"] < w.end)]
    inside = inside[[R.on_time(c, t) for t in inside["t"]]]
    if inside.empty:
        return f"no match in these dates. The next one is {when}."
    how = f"There are {len(inside)} matches in these dates, the first is" if len(inside) > 1 else "The match is"
    return f"no saved prediction yet. {how} {when}. {SAVED_WHEN}"


# the reasons of rows that were never looked at closer: another sport, team, day or time
NOT_IN_TIME = frozenset({"unsupported_sport", "sport_not_requested", "name_not_requested", "name_left_out", "match_left_out",
                         "other_side", "no_record_screener", "kicked_off", "outside_dates", "outside_hours"})


def _asked_for(c: C.Constraints, pool: pd.DataFrame, now_ts: pd.Timestamp, w: R.Window, db_path, drop) -> tuple[list[dict], int]:
    """The rows of the pool that pass the request's cheap filters, in pool order, and how many of them are college winners that
    SportyBet probably locks. Every other row goes to ``drop(row, reason code, ...)``."""
    kept = []
    one_per_match = one_selection_per_match(c)
    college = "NCAAB" in c.sports or any(C.kind_sport(k) in ("NCAAB", None) for k, _n in c.including)
    locked = playable.shut(pool, db_path).tolist() if college and len(pool) else [False] * len(pool)
    shown_locked = 0
    for r, probably_locked in zip(pool.to_dict("records"), locked, strict=True):
        sport = r.get("sport")
        if sport not in C.ALL_SPORTS:
            # other pool sports, and football stored without a draw estimate (arrives under the competition's name)
            drop(r, "unsupported_sport", sport=sport)
            continue
        extra = c.extra(r) if c.including else []      # wanted for itself: the filters below that it does not fit are not for it
        if sport not in c.sports and not extra:
            drop(r, "sport_not_requested")
            continue
        if (refusal := c.name_refusal_of(r, extra)) is not None:
            drop(r, refusal)
            continue
        if not extra and (other := _other_side(c, r)):
            drop(r, "other_side", team=other)
            continue
        if r.get("source") not in R.TRACEABLE_SOURCES:
            drop(r, "no_record_screener")
            continue
        t = R._ts(r.get("t"))
        if t is None or t <= now_ts:
            drop(r, "kicked_off")
            continue
        if not R.on_time(c, t):                # before the dates: the window of a day is only as long as its hours
            drop(r, "outside_hours", when=f"{t.tz_convert(A.GH):%H:%M}", hours=H.text(c.clock))
            continue
        if not (w.start <= t < w.end):
            drop(r, "outside_dates")
            continue
        p = _prob(r.get("prob"))
        if p is None:
            drop(r, "invalid_prob")
            continue
        least = c.least_prob(sport, r.get("side"))
        if p < least:
            drop(r, "below_min_prob", prob=math.floor(p * 1000 + 1e-6) / 1000, lim=least)      # 79.96% is not "80.0%"
            continue
        wants = c.wants(sport, r.get("side"))
        if c.leaves_out(sport, r.get("side")) or not (wants or extra):
            drop(r, "market_not_requested" if not wants else "market_left_out")
            continue
        if probably_locked and one_per_match:      # a slip needs picks that can be placed; an open search shows them, and says so
            drop(r, "probably_locked", lim=playable.SHORTEST)
            continue
        shown_locked += probably_locked
        if not _price(r.get("price"))[1]:
            drop(r, "invalid_price")
            continue
        kept.append(r if not c.including else
                    {**r, "_extra": extra, "_plain": sport in c.sports and c.name_refusal(r) is None and wants
                     and not _other_side(c, r)})
    return kept, shown_locked


def _refused_price(c: C.Constraints, r: dict, worth: float) -> tuple[str, dict] | None:
    """The reason a row's odds do not suit the request, or None."""
    price, _valid = _price(r.get("price"))
    if price is None and c.price_required(r["sport"]):
        return "no_price", {}
    return _outside_odds(c, r, price, worth)


def likely(c: C.Constraints, pool: pd.DataFrame, now=None, db_path: Path | None = None) -> list[dict]:
    """What ``build`` would probably take for a request without numbers per group, from the pool alone: the same filters and
    order, but no look at the stored records and no checks. Quick enough to try many requests before one is offered
    (``ready``); it is never shown as a result."""
    c = C.validate(c)
    now_ts = pd.Timestamp(R._utc(now))
    w = R.window(c, now_ts.to_pydatetime())
    near = A.favourites_first(pool[(pool["t"] >= w.start) & (pool["t"] < w.end)]) if len(pool) else pool
    rows, _locked = _asked_for(c, near, now_ts, w, db_path, lambda *_a, **_kw: None)
    out, used, together = [], set(), 1.0
    for r, worth in zip(rows, A.worth(pd.DataFrame(rows)) if rows else [], strict=True):
        if len(out) == (c.count or C.MAX_LEGS) or c.reach_odds is not None and together >= c.reach_odds:
            break
        if _refused_price(c, r, worth) is None and not used & (ids := fixture_ids(r)):
            used |= ids
            together *= worth
            out.append({**r, "worth": worth})
    return out


def build(c: C.Constraints, now=None, db_path: Path | None = None, pool_fn=None) -> Proposal:
    c = C.validate(c)
    now_ts = pd.Timestamp(R._utc(now))
    w = R.window(c, now_ts.to_pydatetime())
    pool = R.load_pool(w, now_ts.to_pydatetime(), db_path, pool_fn)
    excluded: list[dict] = []

    def drop(r: dict, code: str, **kw) -> None:
        excluded.append({"rank": r["rank"], "key": r["key"], "sport": r.get("sport"), "match": r.get("match"),
                         "market": r.get("market"), "t": r.get("t"), "prob": r.get("prob"), "price": r.get("price"),
                         "side": r.get("side"), "reason_code": code, "reason": _reason(code, **kw)})

    # ---- cheap filters, in pool order
    stage1, shown_locked = _asked_for(c, pool, now_ts, w, db_path, drop)
    one_per_match = one_selection_per_match(c)

    # ---- traceability to the stored prediction record
    traces = R.trace(pd.DataFrame(stage1), db_path) if stage1 else []
    worths = A.worth(pd.DataFrame(stage1)).tolist() if stage1 else []
    candidates = []
    for r, tr, worth in zip(stage1, traces, worths, strict=True):
        if not tr.get("ok"):
            drop(r, tr.get("reason", "no_record"), detail=tr.get("detail", "unknown difference"))
            continue
        if (broken := _refused_price(c, r, worth)) is not None:
            drop(r, broken[0], **broken[1])
            continue
        candidates.append({**r, "price": _price(r.get("price"))[0], "worth": worth, "_trace": tr})

    # ---- mandatory checks on every candidate, before any is taken: a failing leg never enters the result and the
    # next qualifying leg in pool order takes its place
    failures = _mandatory(candidates, now_ts, db_path)
    accumulator = c.intent == "proposal"
    qualifying, used = [], set()
    quota = dict(c.name_counts or c.market_counts)
    in_group, group_label = (C.name_group, C.name_group_label) if c.name_counts else \
        ((lambda k, r: C.in_group(k, r.get("sport"), r.get("side"))), C.group_label)
    include = dict(c.including)
    others = (c.count or 0) - sum(include.values())      # the places for every pick that fits the request
    per_group: dict[str, int] = {}
    stay = set(c.keep)                         # a list being changed: its own picks come first, then the next in order
    for r in sorted(candidates, key=lambda r: r["key"] not in stay) if stay else candidates:
        fail = failures.get(r["key"])
        if fail is not None:
            drop(r, fail[0], detail=fail[1])
            continue
        ids = fixture_ids(r)
        if one_per_match and used & ids:      # a higher-ranked selection of this fixture was already kept
            drop(r, "same_match")
            continue
        if include:
            group = next((k for k in r["_extra"] if per_group.get(k, 0) < include[k]), None)
            if group is None and not (r["_plain"] and per_group.get("", 0) < others):
                drop(r, *(("beyond_count",) if r["_plain"] else ("group_full",)), group=C.kind_label((r["_extra"] or [""])[0])
                     if not r["_plain"] else "", lim=c.count if r["_plain"] else include[r["_extra"][0]])
                continue
            per_group[group or ""] = per_group.get(group or "", 0) + 1
        elif quota:
            group = next((k for k in quota if in_group(k, r) and per_group.get(k, 0) < quota[k]), None) or \
                next((k for k in quota if in_group(k, r)), None)
            if group is None:                 # every requested market is a group; another market is never used
                drop(r, "market_not_requested")
                continue
            if per_group.get(group, 0) >= quota[group]:
                drop(r, "group_full", lim=quota[group], group=group_label(group))
                continue
            per_group[group] = per_group.get(group, 0) + 1
        elif c.max_per_market is not None:
            group = C.market_group(r.get("sport"), r.get("side"))
            if per_group.get(group, 0) >= c.max_per_market:
                drop(r, "market_limit", lim=c.max_per_market, group=group)
                continue
            per_group[group] = per_group.get(group, 0) + 1
        used |= ids
        qualifying.append(r)

    n_take = len(qualifying) if c.count is None else c.count
    if c.reach_odds is not None:               # "10 odds": as many as it takes, one after the other
        together, n_take = 1.0, 0
        while n_take < min(len(qualifying), C.MAX_LEGS) and together < c.reach_odds:
            together *= qualifying[n_take]["worth"]
            n_take += 1
    take = sorted(qualifying[:n_take], key=lambda r: r["rank"])
    full = c.reach_odds is not None and len(take) == C.MAX_LEGS and together < c.reach_odds
    for r in qualifying[len(take):]:
        drop(r, *(("odds_reached",) if c.reach_odds is not None and not full else ("beyond_count",)),
             lim=c.count or (C.MAX_LEGS if full else c.reach_odds))
    selected = _selected_frame(take, c, w)
    combined = _combined(selected, c)
    if c.reach_odds is not None:
        combined["worth"] = together if take else None
    unmet, disclosures = [], []
    if c.count is not None and len(take) < c.count:
        unmet.append(f"You asked for {c.count} selections; only {len(take)} qualif"
                     f"{'ies' if len(take) == 1 else 'y'} under your filters. No selections were added to make up "
                     "the difference.")
    if c.reach_odds is not None and take and together < c.reach_odds:
        more = [x for x, open_ in (("more days ('the next 5 days')", c.scope != "window" or c.days < C.MAX_DAYS),
                                   ("a lower minimum chance ('at least 60%')", c.min_prob > 0.60)) if open_]
        unmet.append(f"{'This selection is' if len(take) == 1 else f'These {len(take)} selections are'} worth odds of about "
                     f"{together:.2f}{' together' * (len(take) > 1)}, not {c.reach_odds:g}. "
                     + (f"{C.MAX_LEGS} is the most an accumulator can have." if full else
                        "No other selection qualifies under your filters."
                        + (f" {' or '.join(more)[0].upper()}{' or '.join(more)[1:]} can give more." if more else "")))
    if c.clock is not None and not take:
        if w.start >= w.end:
            unmet.append("That time has passed for today. Say 'tomorrow' or give another time.")
        elif not c.named and all(e["reason_code"] in NOT_IN_TIME for e in excluded):
            other = [e for e in excluded if e["reason_code"] in ("outside_dates", "outside_hours")]
            unmet.append("The app has no prediction yet for a match that starts then." + (
                f" The nearest one is {_when(min(other, key=lambda e: (max(w.start - e['t'], e['t'] - w.end), e['t'])))}."
                if other else ""))
    if c.teams and c.count is not None and 0 < len(take) < c.count and any(e["reason_code"] == "same_match" for e in excluded):
        unmet.append(f"A number of picks holds one per match. For every pick on a match, say 'Show me {NM.short(c.teams[0])} "
                     "predictions'.")
    low = sum(1 for e in excluded if e["reason_code"] == "low_odds")
    if low and c.count is not None and len(take) < c.count:
        unmet.append(f"{low} selection{'s' if low != 1 else ''} worth less than {c.starts_at:.2f} "
                     f"{'were' if low != 1 else 'was'} left out. Say 'any odds' to include {'them' if low != 1 else 'it'}.")
    label = C.kind_label if include else group_label
    short = [(k, n, per_group.get(k, 0)) for k, n in (include or quota).items() if per_group.get(k, 0) < n]
    if short:
        unmet.append("Short of the number you asked for: " + "; ".join(
            f"{label(k)} {got} of {n}" for k, n, got in short) + ". No selection from another "
                     + ("kind" if include else "team or league" if c.name_counts else "sport or market") + " was used instead.")
    if c.max_per_market is not None and c.count is not None and len(take) < c.count:
        unmet.append(f"Only {len(per_group)} market(s) have a qualifying selection under a limit of "
                     f"{c.max_per_market} per market. A higher limit (for example 'at most 2 per market') or a lower "
                     "minimum probability can give more.")
    asked = dict.fromkeys((*c.markets, *(p for k, _n in c.including for p in k.split("&") if p in C.MARKETS)))
    none = [m for m in asked if not any(C.has_market(m, r.get("sport"), r.get("side")) for r in take)]
    why = []
    if any(m in C.POINTS for m in none):
        why.append("No college over/under pick qualifies. A game has one once its prediction is saved (24 to 36 hours before "
                   "the start) and a bookmaker has given a line.")
    goals_none = [C.MARKET_LABEL[m] for m in none if m not in C.POINTS and set(C.MARKETS[m]) <= C.GOALS_SIDES]
    if goals_none:
        why.append(f"No saved {', '.join(goals_none)} prediction qualifies. Goals predictions are saved about 36 "
                   "hours before kick-off; fixtures further ahead have only goals-screener estimates, which cannot "
                   "be traced. No other market was used instead.")
    why += _named_without(c, take, excluded, now_ts, w, db_path)
    unmet += [*why, *combined.pop("_unmet")]
    checks, leg_checks = _checks(selected, pool, c, w, now_ts, db_path, combined, disclosures)
    n_screener = sum(1 for e in excluded if e["reason_code"] == "no_record_screener")
    if n_screener:
        disclosures.append(f"{n_screener} goals-screener estimate(s) were left out: no goals prediction has been "
                           "saved for them yet (saved about 36 hours before kick-off), so there is no record to trace.")
    if len(selected):
        disclosures.append(PRICE_NOTE)
    if (selected["sport"] == "NBA").any() if len(selected) else False:
        disclosures.append("NBA probability is the pool's chance adjusted for the model's live record; the raw model "
                           "chance is shown beside it. Neither is changed by the operator.")
    if selected["price"].isna().any() if len(selected) else False:
        n = int(selected["price"].isna().sum())
        disclosures.append(f"{n} selection(s) have no stored price" + (", so the combined odds cannot be calculated."
                                                                       if accumulator else ".")
                           + (" The minimum odds were judged by what the chance is worth; bookmakers usually pay a "
                              "little less than that." if c.min_odds is not None else ""))
    if (selected["sport"] == "Soccer").any() if len(selected) else False:
        disclosures.append("Football confidence is the Prediction Terminal's label for the match pick (strong 65%+, "
                           "moderate 55-65%, lean 45-55%, toss-up below 45%), not a rating of the selection itself. "
                           "NBA confidence is the label stored with the NBA prediction.")
    if any(C.has_market("points", r.get("sport"), r.get("side")) for r in take):
        disclosures.append(f"A college over/under takes the side of the app's own total, {playable.STEP} points on the safe side of "
                           "the bookmaker's line. Its chance is read from that line, and no price is stored for it. SportyBet "
                           "may show another line: take the nearest on the safe side.")
    if shown_locked and any(e.get("sport") == "NCAAB" for e in take):
        unmet.append("SportyBet probably locks some of these college winners: their price is under "
                     f"{playable.SHORTEST:.2f} or not known. College over/under picks stay open.")
    if (selected["source_table"] == "goals_predictions").any() if len(selected) else False:
        disclosures.append("Goals selections are the goals screener's estimates as saved about 36 hours before "
                           "kick-off (the league's recent rate adjusted for the screens passed); they have no "
                           "confidence label.")
    n_failed = sum(1 for e in excluded if e["reason_code"] in ("failed_check", "checks_unavailable"))
    if n_failed:
        disclosures.append(f"{n_failed} selection(s) failed a mandatory check and were left out (see Excluded); the "
                           "next qualifying selections in the system's order were used instead.")
    if any(ch["status"] == "fail" for ch in checks):
        status = "failed"
    elif selected.empty:
        status = "empty"
    elif unmet or any(ch["status"] == "warn" for ch in checks):
        status = "verified_with_disclosures"
    else:
        status = "verified"
    ex = pd.DataFrame(excluded, columns=["rank", "key", "sport", "match", "market", "t", "prob", "price",
                                         "reason_code", "reason"]).sort_values("rank", kind="stable")
    return Proposal(c, w, now_ts, len(pool), selected, len(qualifying), ex.reset_index(drop=True), combined, checks,
                    status, unmet, disclosures, leg_checks, why)


SEL_COLS = ["rank", "key", "prediction_id", "source_table", "sport", "competition", "match", "match_key", "t", "market",
            "side", "prob", "nba_raw_prob", "stored_prob", "price", "price_source", "price_bookmaker",
            "price_captured_at", "price_quote_id", A.LOWEST, "confidence", "confidence_basis", "model_version", "created_at",
            "source", "why"]


def one_selection_per_match(c: C.Constraints) -> bool:
    """Accumulators, and any request for a number of selections ("show me 20 football selections"), hold one
    selection per match. An open prediction search without a count keeps every qualifying market of a match."""
    return c.intent == "proposal" or c.count is not None


def _when(e: dict) -> str:
    """A match and its start: "Arsenal vs Fulham, Fri 18 Dec 15:00 (Ghana time)"."""
    from nba_edge.mixed_slip import kickoff_gh
    r = N.row(e)
    return f"{r['match']}, {kickoff_gh(r['t'])} (Ghana time)"


def fixture_ids(r) -> set:
    """What identifies a selection's fixture: its pool ``match_key`` (league and game id) and, when the match label
    names both teams, (sport, competition, home, away, scheduled date) with normalised names. Selections sharing either
    are the same match; the same teams in another competition or on another date are a different match."""
    ids = {("key", r.get("match_key"))}
    pair = Q.teams(r.get("sport"), r.get("match"))
    t = R._ts(r.get("t"))
    if pair is not None and t is not None:
        ids.add(("fixture", r.get("sport"), Q._norm(r.get("competition") or ""), Q._norm(pair[0]), Q._norm(pair[1]),
                 t.date().isoformat()))
    return ids


def _selected_frame(rows: list[dict], c: C.Constraints, w: R.Window) -> pd.DataFrame:
    out = []
    for r in rows:
        tr = r["_trace"]
        why = [f"#{r['rank']} in the system's own pool order",
               f"traced to stored prediction #{tr['prediction_id']} ({tr['table']})",
               f"system probability {r['prob']:.1%} >= {c.least_prob(r['sport'], r['side']):.0%} minimum",
               f"kicks off within {w.label}"]
        if r["price"] is not None:
            why.append(f"price {r['price']:.2f} traced to {tr['price_source']}")
        if c.starts_at is not None and r["side"] in c.free_sides:
            why.append("on a goals line you named, so shown whatever it pays")
        elif r["price"] is not None and (c.min_odds is not None or c.max_odds is not None):
            why.append(f"odds {r['price']:.2f} within {C._range(c.min_odds, c.max_odds)}")
        elif c.min_odds is not None or c.max_odds is not None:
            why.append(f"no stored price: its chance is worth {r['worth']:.2f} (limit: {C._range(c.min_odds, c.max_odds)})")
        why.append("passed the fixture, start-time, settlement and mixed-slip leg checks")
        if c.intent == "proposal":
            why.append("highest-ranked qualifying selection of its match")
        out.append({"rank": r["rank"], "key": r["key"], "prediction_id": tr["prediction_id"],
                    "source_table": tr["table"], "sport": r["sport"], "competition": r.get("competition"),
                    "match": r["match"], "match_key": r["match_key"], "t": R._ts(r["t"]), "market": r["market"],
                    "side": r["side"], "prob": float(r["prob"]),
                    "price_bookmaker": (tr.get("price_ref") or {}).get("bookmaker"),
                    "price_captured_at": (tr.get("price_ref") or {}).get("captured_at"),
                    "price_quote_id": (tr.get("price_ref") or {}).get("quote_id"),
                    A.LOWEST: r.get(A.LOWEST),                    # shown beside the pick; it never decides anything
                    "confidence_basis": tr.get("confidence_basis"),
                    "nba_raw_prob": tr.get("raw_prob") if r["sport"] == "NBA" else None,
                    "stored_prob": tr.get("stored_prob"), "price": r["price"], "price_source": tr.get("price_source"),
                    "confidence": tr.get("confidence"), "model_version": tr.get("model_version"),
                    "created_at": tr.get("created_at"), "source": r.get("source"), "why": "; ".join(why)})
    df = pd.DataFrame(out, columns=SEL_COLS)
    for col in ("price", A.LOWEST):
        df[col] = pd.to_numeric(df[col], errors="coerce")
    return df


def _combined(sel: pd.DataFrame, c: C.Constraints) -> dict:
    """Combined figures from ``accumulator.combine``, an independent product of the selected decimal prices, and the
    combined-odds target status."""
    out = {"legs": len(sel), "engine": None, "prob": None, "price": None, "independent_price": None,
           "independent_prob": None, "agree": None, "target": None, "worth": None, "_unmet": []}
    if c.intent != "proposal":
        return out                     # a prediction search is not an accumulator: no combined figures
    if sel.empty:
        if c.min_combined_odds is not None or c.max_combined_odds is not None:
            out["target"] = "not_met"
            out["_unmet"].append("The combined odds target cannot be met: no selection qualifies.")
        return out
    legs = sel[["key", "match_key", "sport", "competition", "match", "t", "market", "side", "prob", "price",
                "source"]].copy()
    engine = A.combine(legs)
    out["engine"] = engine
    out["prob"], out["price"] = engine.get("prob"), engine.get("price")
    out["independent_prob"] = math.prod(float(p) for p in sel["prob"])
    priced = sel["price"].notna().all()
    out["independent_price"] = math.prod(float(p) for p in sel["price"]) if priced else None
    agree_prob = math.isclose(out["independent_prob"], out["prob"], rel_tol=1e-9, abs_tol=1e-12)
    agree_price = (out["price"] is None and out["independent_price"] is None) or (
        out["price"] is not None and out["independent_price"] is not None
        and math.isclose(out["independent_price"], out["price"], rel_tol=1e-9))
    out["agree"] = bool(agree_prob and agree_price)
    lo, hi = c.min_combined_odds, c.max_combined_odds
    if lo is not None or hi is not None:
        price = out["independent_price"]
        if price is None:
            out["target"] = "unknown"
            out["_unmet"].append("The combined odds target cannot be checked: a selection has no stored price.")
        elif (lo is not None and price < lo) or (hi is not None and price > hi):
            out["target"] = "not_met"
            want = C._range(lo, hi)
            out["_unmet"].append(f"Combined odds {price:.2f} do not meet the target ({want}). The selections were not "
                                 "changed to reach it.")
        else:
            out["target"] = "met"
    return out


def _check(name: str, status: str, note: str) -> dict:
    return {"check": name, "status": status, "note": note}


def _checks(sel, pool, c, w, now_ts, db_path, combined, disclosures):
    checks = []
    if sel.empty:
        checks.append(_check("Selections available", "warn", "No pool selection passes the filters."))
        return checks, None
    pool_keys = set(pool["key"])
    checks.append(_check("Exists in the system pool", "pass" if set(sel["key"]) <= pool_keys else "fail",
                         "Every selection is a row of the Accumulator Builder's pool."))
    traced = sel["prediction_id"].notna().all()
    checks.append(_check("Traceable prediction record", "pass" if traced else "fail",
                         "Every selection has a stored prediction ID that matches its probability, side and kick-off."))
    in_window = sel["t"].between(w.start, w.end, inclusive="left").all()
    checks.append(_check("Within requested dates", "pass" if in_window else "fail", f"All kick-offs in {w.label}."))
    if c.clock is not None:
        on_time = all(R.on_time(c, t) for t in sel["t"])
        checks.append(_check("Within the time of day", "pass" if on_time else "fail",
                             f"Every kick-off is at {H.text(c.clock)} Ghana time."))
    upcoming = (sel["t"] > now_ts).all()
    checks.append(_check("Not kicked off", "pass" if upcoming else "fail", "No selection has started."))
    unpriced = sel["price"].isna()
    n = int(unpriced.sum())
    if any(c.price_required(s) for s in sel["sport"]):
        needed = unpriced & sel["sport"].map(c.price_required).astype(bool)
        ok = not needed.any() and (sel.loc[~unpriced, "price"] > 1).all()
        checks.append(_check("Odds present and valid", "pass" if ok else "fail",
                             "Every selection has a stored decimal price above 1.00." if n == 0 else
                             f"{n} selection(s) have no stored price."))
    else:
        how = ("the minimum odds were judged by what the chance is worth" if c.min_odds is not None else
               "no odds filter was requested")
        checks.append(_check("Odds present and valid", "pass" if n == 0 else "warn",
                             "Every selection has a stored price." if n == 0 else
                             f"{n} selection(s) have no stored price ({how})."))
    if c.min_odds is not None or c.max_odds is not None:
        counts = sel["price"].where(~unpriced, (1 / sel["prob"]).round(2))
        least = A.worth(sel).where(~sel["side"].isin(c.free_sides), math.inf) if c.starts_at is not None else counts
        ok = (c.min_odds is None or (least >= c.min_odds).all()) and (c.max_odds is None or (counts <= c.max_odds).all())
        checks.append(_check("Individual odds limits", "pass" if ok else "fail",
                             f"Every {'selection counts with' if n or c.starts_at is not None else 'price is'} "
                             f"{C._range(c.min_odds, c.max_odds)}"
                             + (", except the goals lines you named." if c.starts_at is not None and c.free_sides
                                else ".")))
    if c.count is not None:
        checks.append(_check("Selection count", "pass" if len(sel) == c.count else "warn",
                             f"{len(sel)} of {c.count} requested."))
    if c.reach_odds is not None:
        worth = math.prod(A.worth(sel))
        ok = math.isclose(worth, combined["worth"], rel_tol=1e-9)
        checks.append(_check("Odds to reach", "fail" if not ok else "pass" if worth >= c.reach_odds else "warn",
                             f"The selections are worth about {worth:.2f} together ({c.reach_odds:g} asked for): the stored "
                             "price of each, or 1 / its chance."))
    if c.named or c.not_leagues or c.not_teams or c.not_matches:
        ok = all(c.name_refusal_of(r, c.extra(r)) is None for r in sel.to_dict("records"))
        checks.append(_check("Teams and leagues", "pass" if ok else "fail", "Every selection fits the names in your request."))
    accumulator = c.intent == "proposal"
    if one_selection_per_match(c):
        seen, dup = set(), False
        for r in sel.to_dict("records"):
            ids = fixture_ids(r)
            dup = dup or bool(seen & ids)
            seen |= ids
        checks.append(_check("One selection per match", "fail" if dup else "pass", "No match appears twice."))
    sports_ok = sel["sport"].isin(C.ALL_SPORTS).all()
    checks.append(_check("Supported sports only", "pass" if sports_ok else "fail",
                         "NBA, football and college basketball only."))
    if accumulator:
        checks.append(_check("Combined odds arithmetic", "pass" if combined.get("agree") else "fail",
                             "accumulator.combine agrees with an independent product of the selected prices."
                             if combined.get("agree") else "accumulator.combine and the independent product disagree."))
    # existing mixed-slip rules (duplicates, expired legs, unsupported sports or markets): accumulators only, since a
    # prediction search may hold several markets of one match
    if accumulator:
        try:
            from nba_edge import mixed_slip as M
            slip, missing = M.build(list(sel["key"]), pool)
            v = M.validate(slip, now=now_ts.to_pydatetime())
            blocking = v[v["blocking"]]
            ok = blocking.empty and not missing
            checks.append(_check("Mixed-slip rules", "pass" if ok else "fail",
                                 "Passes the mixed slip's leg rules (SportyBet odds not entered: reference prices "
                                 "only)." if ok else
                                 "; ".join(f"{r['match']}: {r['message']}"
                                           for r in N.rows(blocking).to_dict("records"))))
        except Exception as exc:  # noqa: BLE001 - reported, never hidden
            checks.append(_check("Mixed-slip rules", "warn", f"Could not run ({type(exc).__name__})."))
    # the leg checks run again on the final result: an independent re-check of the mandatory checks (failing legs
    # were already excluded before selection) and the source of the freshness disclosures
    leg_checks = None
    try:
        from nba_edge import acc_quality as Q
        leg_checks, _pairs = Q.check_legs(sel[LEG_COLS], now=now_ts.to_pydatetime(), db_path=db_path)
        fails, warns = [], []
        named = dict(zip(sel["key"], N.rows(sel)["match"]))                # team names as on SportyBet
        for r in leg_checks.to_dict("records"):
            m = named[r["key"]]
            for k in CHECK_FAILS:
                if r[k] == "fail":
                    fails.append(f"{m}: {r[f'{k}_note']}")
            for k in ("prediction_freshness", "odds_freshness", "fixture", "start_time"):
                if r[k] == "warn":
                    warns.append(f"{m}: {r[f'{k}_note']}")
        checks.append(_check("Fixture, start time and settlement", "fail" if fails else "pass",
                             "; ".join(fails) if fails else "Every fixture is scheduled, upcoming and unsettled."))
        checks.append(_check("Data freshness", "warn" if warns else "pass",
                             "; ".join(warns) if warns else "Predictions and prices are within the freshness limits."))
        if warns:
            disclosures.append("Some data is stale or has moved: " + "; ".join(warns))
    except Exception as exc:  # noqa: BLE001 - reported, never hidden
        checks.append(_check("Leg quality checks", "warn", f"Could not run ({type(exc).__name__}: {exc})."))
        disclosures.append("The fixture and freshness checks could not run, so freshness is unverified.")
    return checks, leg_checks


MIXED_BLOCKING = ("malformed_leg", "unsupported_sport", "unsupported_soccer_pick", "unsupported_market",
                  "kickoff_unknown", "expired")


def _mandatory(cands: list[dict], now_ts: pd.Timestamp, db_path) -> dict[str, tuple[str, str]]:
    """{leg key: (reason code, detail)} for candidates that fail a mandatory check. Mandatory: the existing leg
    checks ``fixture``, ``start_time`` and ``settlement`` (``acc_quality.check_legs``) and the mixed slip's blocking
    leg rules (``mixed_slip.validate``: incomplete leg, unsupported sport or market, unknown or passed kick-off).
    Duplicate matches are handled by the one-per-match rule instead. If the checks cannot run, every candidate fails
    (closed, never open)."""
    if not cands:
        return {}
    from nba_edge import acc_quality as Q
    from nba_edge import mixed_slip as M
    legs = pd.DataFrame([{k: r.get(k) for k in LEG_COLS} for r in cands], columns=LEG_COLS)
    out: dict[str, tuple[str, str]] = {}
    try:
        checked, _pairs = Q.check_legs(legs, now=now_ts.to_pydatetime(), db_path=db_path)
        slip, _missing = M.build(list(legs["key"]), legs)
        v = M.validate(slip, now=now_ts.to_pydatetime())
    except Exception as exc:  # noqa: BLE001 - fail closed
        why = f"{type(exc).__name__}: {exc}"
        return {r["key"]: ("checks_unavailable", why) for r in cands}
    for r in checked.to_dict("records"):
        notes = [r[f"{k}_note"] for k in CHECK_FAILS if r[k] == "fail"]
        if notes:
            out[r["key"]] = ("failed_check", " ".join(notes))
    for r in v.to_dict("records"):
        if r["status"] in MIXED_BLOCKING and r["key"] not in out:
            out[r["key"]] = ("failed_check", r["message"])
    return out


LEG_COLS = ["key", "match_key", "sport", "competition", "match", "t", "market", "side", "prob", "price", "source"]
