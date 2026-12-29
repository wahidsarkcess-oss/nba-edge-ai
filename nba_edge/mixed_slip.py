"""Mixed SportyBet slip, phase 1 core: one combined basketball + football slip from the legs picked in the Accumulator
Builder. Basketball is the NBA and college basketball.

Input is the Accumulation output exactly as it exists: the keys in ``st.session_state["acc_legs"]`` and the rows of
``accumulator.pool(days)`` they point to (columns ``accumulator.COLS``). Nothing is scanned, predicted or selected
here; the days window and the minimum probability stay where they are (the Accumulator Builder page). Combined
figures come from ``accumulator.combine`` and results from ``accumulator.grade``, which are reused, not copied.

Two kinds of price, never mixed up:
  reference_price  the price the app stored with the leg (ESPN's odds provider, a US bookmaker, or the best stored
                   NBA moneyline). A REFERENCE only - never SportyBet's odds.
  sportybet_odds   odds the user read on SportyBet and typed in. Only these count as SportyBet odds.

Each leg is described in plain words (market to find, outcome to pick) and, for the copy-ready checklist, in the
words SportyBet Ghana's public pages showed on 2026-12-15, and its app for a college game on 2026-12-23
(``sportybet_wording``). SportyBet's event / market /
outcome ids are not known to the app (there is no official interface, and SportyBet's terms forbid robots on its
site, so nothing here reads SportyBet's pages or calls its servers), so nothing here claims them, and a
leg whose market has no description is flagged, never swapped for another market. Booking codes are never generated
or simulated: ``normalize_booking_code`` only catches obvious paste mistakes in a code the user copied from SportyBet;
SportyBet's code format is not documented, so a stored code is always marked as not verified. No network requests.

Fail-safe rules: a leg that is incomplete, has no readable kick-off time, or has odds that are not a finite decimal
price above 1.00 is flagged and blocks the slip; it is never marked ready. Kick-off times without a time zone are
read as UTC (as the pipeline stores them). A reference price that is not a finite price above 1.00 is ignored.
"""

from __future__ import annotations

import json
import math
import os
import uuid
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from urllib.parse import quote
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge import accumulator as A
from nba_edge import football_markets as F
from nba_edge import sportybet_names as N
from nba_edge.bookmaker import SportyBetGhanaManual
from nba_edge.db import read_sql
from nba_edge.leagues import LEAGUES, playable

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
GH = ZoneInfo("Africa/Accra")
PROVIDER = SportyBetGhanaManual()

# Accumulation sport -> SportyBet sport. Other sports in the pool (NFL, NHL) are kept on the slip but flagged as
# unsupported, so nothing disappears silently.
SPORTS = {"NBA": "Basketball", "NCAAB": "Basketball", "Soccer": "Football"}
# soccer competitions' short names: a soccer prediction stored without a draw probability arrives under one of these
_SOCCER_SHORTS = frozenset(c.get("short") for c in LEAGUES.values() if c.get("three_way"))

_RESULT, _DC = "Match result 1X2 (90 minutes)", "Double chance (90 minutes)"
# side -> (market to find, outcome to pick); {home} / {away} are filled with the team names
SOCCER_MARKETS = {
    "home": (_RESULT, "Home: {home}"),
    "draw": (_RESULT, "Draw"),
    "away": (_RESULT, "Away: {away}"),
    "dc1x": (_DC, "1X: {home} or draw"),
    "dc12": (_DC, "12: {home} or {away}"),
    "dcx2": (_DC, "X2: draw or {away}"),
    "o05": ("Total goals over/under 0.5 (90 minutes)", "Over 0.5"),
    "o15": ("Total goals over/under 1.5 (90 minutes)", "Over 1.5"),
    "o25": ("Total goals over/under 2.5 (90 minutes)", "Over 2.5"),
    "u35": ("Total goals over/under 3.5 (90 minutes)", "Under 3.5"),
    "u45": ("Total goals over/under 4.5 (90 minutes)", "Under 4.5"),
    "u55": ("Total goals over/under 5.5 (90 minutes)", "Under 5.5"),
    "btts": ("Both teams to score (90 minutes)", "Yes"),
    "h1o05": ("1st half total goals over/under 0.5", "Over 0.5"),
}
# basketball picks count overtime (graded on the final score); college Over/Unders are written out in ``describe``
NBA_MARKETS = {
    "home": ("Winner, including overtime", "Home: {home}"),
    "away": ("Winner, including overtime", "Away: {away}"),
}

# SportyBet Ghana's own wording, read on its public (signed-out) pages on 2026-12-15: the market heading on a game's
# page and the button to tap under it. Used for the checklist below so each leg can be found by what SportyBet shows.
# SportyBet can rename things at any time; nothing here is fetched from SportyBet or checked against it.
SPORTYBET_WORDING_CHECKED, COLLEGE_WORDING_CHECKED = "2026-12-15", "2026-12-23"
SB_SOCCER = {
    "home": ("1X2", "Home"), "draw": ("1X2", "Draw"), "away": ("1X2", "Away"),
    "dc1x": ("Double Chance", "Home or Draw"), "dc12": ("Double Chance", "Home or Away"),
    "dcx2": ("Double Chance", "Draw or Away"),
    "o05": ("Over/Under", "Over 0.5"), "o15": ("Over/Under", "Over 1.5"), "o25": ("Over/Under", "Over 2.5"),
    "u35": ("Over/Under", "Under 3.5"), "u45": ("Over/Under", "Under 4.5"), "u55": ("Over/Under", "Under 5.5"),
    "btts": ("GG/NG", "Yes"),
    "h1o05": ("1st Half - Over/Under", "Over 0.5"),
}
# the markets of ``football_markets`` have the names of the user's own list. Nobody has compared those with SportyBet's pages
NAME_UNCHECKED = " (SportyBet may name it differently)"
SB_NBA = {"home": ("Winner (incl. overtime)", "Home"), "away": ("Winner (incl. overtime)", "Away")}
# SportyBet's headings under Basketball. The college one, its winner market and its Over/Under market were seen in
# SportyBet's app on Dec 23 2026.
SB_BASKETBALL = {"NBA": "USA NBA", "NCAAB": "USA - NCAA, Regular Season"}

# SportyBet Ghana loads a shared slip from a booking code in its betslip ("Booking Code" box, then "Load"). Links of
# this form appear in SportyBet Ghana's own posts; the app has not opened one, so the link is offered as a shortcut
# and the code is always shown for pasting by hand.
SPORTYBET_GH = "https://www.sportybet.com/gh/"
LOAD_LINK_VERIFIED = False

MIXED_COLS = ["key", "match_key", "sport", "sportybet_sport", "competition", "match", "t", "market", "side",
              "model_prob", "reference_price", "slip_market", "slip_outcome", "supported", "unsupported_reason",
              "malformed_fields", "sb_match", "sb_where", "sb_market", "sb_pick"]

# validation statuses, in order of precedence; the first that applies is the leg's status
MESSAGES = {
    "malformed_leg": "This leg is incomplete (missing or invalid: {fields}). Remove it and pick it again.",
    "unsupported_sport": "{sport} is not supported on the mixed slip yet (NBA, college basketball and football only).",
    "unsupported_soccer_pick": "This {sport} match has no draw estimate, so it can't go on the slip. Remove it.",
    "unsupported_market": "This market has no SportyBet description yet. It is not replaced by another market.",
    "duplicate_match": "Another leg is from the same match. Keep only one.",
    "kickoff_unknown": "Kick-off time is missing or unreadable, so this leg can't be marked ready. Remove it.",
    "expired": "Kick-off has passed. Remove this leg.",
    "not_found": "Marked as not found on SportyBet. Remove this leg.",
    "invalid_odds": "SportyBet odds must be a finite number above 1.00.",
    "odds_missing": "Enter SportyBet's odds for this leg.",
    "odds_changed": "SportyBet odds {sportybet:.2f} differ from the reference price {reference:.2f} ({change:+.1%}).",
    "ok": "Ready.",
}
BLOCKING = frozenset({"malformed_leg", "unsupported_sport", "unsupported_soccer_pick", "unsupported_market",
                      "duplicate_match", "kickoff_unknown", "expired", "not_found", "invalid_odds"})
ODDS_TOLERANCE = 0.05   # relative difference between SportyBet odds and the reference price before it is flagged

# booking codes: SportyBet does not document its format, so only obvious paste mistakes are refused
BOOKING_CODE_FORMAT_VERIFIED = False
BOOKING_CODE_NOTE = ("Entered by you from SportyBet. Not checked with SportyBet: its booking-code format is not "
                     "documented, so only obvious paste mistakes are caught.")
MADE_BY = "Booking Codes"          # the page that makes codes, for a slip that comes from there
MADE_NOTE = "Made on Booking Codes, through Manage Bet Codes. The app has not checked it with SportyBet itself."
BOOKING_CODE_MAX = 64


def _text(v) -> str | None:
    return v.strip() if isinstance(v, str) and v.strip() else None


def _number(v) -> float | None:
    """A finite float, or None for missing / non-numeric / NaN / infinite / boolean input."""
    if v is None or isinstance(v, bool):
        return None
    try:
        x = float(v)
    except (TypeError, ValueError):
        return None
    return x if math.isfinite(x) else None


def _prob(v) -> float | None:
    x = _number(v)
    return x if x is not None and 0.0 <= x <= 1.0 else None


def _reference(v) -> float | None:
    """The stored reference price if it is a usable decimal price (finite, above 1.00); otherwise None."""
    x = _number(v)
    return x if x is not None and x > 1.0 else None


def _kickoff(t) -> pd.Timestamp | None:
    """Kick-off as a UTC timestamp; None when missing or unreadable. Times without a time zone are read as UTC."""
    if t is None:
        return None
    try:
        ts = pd.Timestamp(t)
    except (TypeError, ValueError, OverflowError):
        return None
    if pd.isna(ts):
        return None
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts.tz_convert("UTC")


def _teams(sport: str, match: str) -> tuple[str, str]:
    """(home, away) from the pool's match label: soccer "Home vs Away", other sports "Away @ Home"."""
    if sport == "Soccer" and " vs " in match:
        home, away = match.split(" vs ", 1)
        return home, away
    if " @ " in match:
        away, home = match.split(" @ ", 1)
        return home, away
    return "home team", "away team"


def describe(sport: str, side: str, match: str, neutral: bool = False) -> tuple[str | None, str | None, str | None]:
    """(market to find, outcome to pick, unsupported reason) for one leg. Unknown combinations are not guessed. The
    winner of a game on a ``neutral`` court is named without Home or Away, see ``sportybet_wording``."""
    if sport not in SPORTS:
        return None, None, "unsupported_soccer_pick" if sport in _SOCCER_SHORTS else "unsupported_sport"
    if sport == "NCAAB" and (points := A.points_line(side)):
        pick = f"{points[0].title()} {points[1]:g}"
        return f"Total points over/under {points[1]:g}, including overtime", pick, None
    table = SOCCER_MARKETS if sport == "Soccer" else NBA_MARKETS
    if sport == "Soccer" and F.known(side):
        return *F.describe(side, match), None
    if side not in table:
        return None, None, "unsupported_market"
    home, away = _teams(sport, match)
    market, outcome = table[side]
    if neutral and side in ("home", "away"):
        outcome = f"{{{side}}}"
    return market, outcome.format(home=home, away=away), None


def sportybet_match(sport: str | None, match: str | None) -> str | None:
    """The game as SportyBet lists it: home team first, "Home vs Away" (the pool writes NBA games "Away @ Home")."""
    if not match:
        return None
    if sport != "Soccer" and " @ " in match:
        away, home = match.split(" @ ", 1)
        return f"{home} vs {away}"
    return match


def sportybet_wording(sport: str | None, side: str | None, match: str | None,
                      competition: str | None = None, neutral: bool = False
                      ) -> tuple[str | None, str | None, str | None]:
    """(where to look, market heading, button to tap) in SportyBet's own words, or (None, None, None) for a leg the
    slip does not support. Home and Away carry the team's name. On a ``neutral`` court the name comes first and the text
    says when the button is Home: SportyBet had New Mexico as Home against Boise State on Dec 23 2026, ESPN as Away, and
    its winner buttons show no names."""
    table = SB_SOCCER if sport == "Soccer" else SB_NBA if sport in SB_BASKETBALL else {}
    if sport == "NCAAB" and (points := A.points_line(side)):
        table = {side: (playable.MARKET, f"{points[0].title()} {points[1]:g}")}
    if sport == "Soccer" and match and F.known(side):
        _, pick = F.describe(side, match)
        return f"Football > {competition or 'its league'}", f"{F.MARKETS[side].name}{NAME_UNCHECKED}", pick
    if side not in table or not match:
        return None, None, None
    home, away = _teams(sport, match)
    market, pick = table[side]
    if team := {"Home": home, "Away": away}.get(pick):
        pick = f"{team} (neutral court: Home if SportyBet lists them first, else Away)" if neutral else f"{pick} ({team})"
    where = (f"Football > {competition or 'its league'}" if sport == "Soccer" else
             f"Basketball > {SB_BASKETBALL[sport]}")
    return where, market, pick


def kickoff_sportybet(t) -> str:
    """Kick-off the way SportyBet Ghana writes it (Ghana time, GMT), e.g. 'Saturday 19/12 12:30'."""
    ts = _kickoff(t)
    if ts is None:
        return "Kick-off time unknown"
    return ts.tz_convert(GH).strftime("%A %d/%m %H:%M")


def checklist_text(legs: pd.DataFrame) -> str:
    """A copy-ready list of the legs to add on SportyBet, in SportyBet's own words, one block per leg in pick order.
    SportyBet odds the user typed are shown when present. Legs without SportyBet wording are left out (they are
    blocked on the slip anyway)."""
    blocks = []
    rows = [r for r in legs.to_dict(orient="records") if _text(r.get("sb_market"))]   # NaN or None: no wording
    for i, r in enumerate(rows, 1):
        odds = _number(r.get("sportybet_odds"))
        price = f" @ {odds:.2f}" if odds is not None and odds > 1.0 else ""
        blocks.append(f"{i}. {r['sb_match']}\n"
                      f"   {kickoff_sportybet(r.get('t'))} | {r['sb_where']}\n"
                      f"   {r['sb_market']}: {r['sb_pick']}{price}")
    if not blocks:
        return ""
    head = f"NBA Edge AI slip for SportyBet Ghana ({len(blocks)} leg{'s' if len(blocks) != 1 else ''})"
    return head + "\n\n" + "\n".join(blocks)


def booking_code_link(code: str | None) -> str:
    """SportyBet Ghana's address with the booking code to load (the code itself is never created here). Raises
    ValueError for an obvious paste mistake, like ``normalize_booking_code``."""
    return f"{SPORTYBET_GH}?shareCode={quote(normalize_booking_code(code), safe='')}"


def build(acc_legs: Iterable[str] | None, pool: pd.DataFrame | None) -> tuple[pd.DataFrame, list[str]]:
    """The mixed slip for the legs picked in the Accumulator Builder.

    ``acc_legs`` is the list of keys the page keeps in ``st.session_state["acc_legs"]``; ``pool`` is the matching
    ``accumulator.pool(days)`` table. Neither is modified. Returns the slip legs (columns ``MIXED_COLS``, in the order
    picked) and the picked keys that are no longer in the pool (kicked off or out of the window). An incomplete leg
    is kept and flagged ``malformed_leg``; it never raises and is never dropped silently.
    """
    picked = list(dict.fromkeys(acc_legs or []))
    by_key: dict = {}
    if pool is not None and not pool.empty and "key" in pool.columns:
        for r in pool.to_dict(orient="records"):
            by_key.setdefault(r.get("key"), r)
    missing = [k for k in picked if k not in by_key]
    rows = []
    for k in (k for k in picked if k in by_key):
        r = by_key[k]
        fields = {c: _text(r.get(c)) for c in ("match_key", "sport", "match", "side")}
        fields["prob"] = _prob(r.get("prob"))
        bad, neutral = [c for c, v in fields.items() if v is None], r.get("neutral") == 1
        if bad:
            market, outcome, reason = None, None, "malformed_leg"
        else:
            market, outcome, reason = describe(fields["sport"], fields["side"], fields["match"], neutral)
        t = _kickoff(r.get("t"))
        sb = N.row({c: fields[c] for c in ("match_key", "match")} | {"competition": _text(r.get("competition"))})
        where, sb_market, sb_pick = (None, None, None) if reason else sportybet_wording(
            fields["sport"], fields["side"], sb["match"], sb["competition"], neutral)
        rows.append({"key": k, "match_key": fields["match_key"], "sport": fields["sport"],
                     "sportybet_sport": SPORTS.get(fields["sport"]), "competition": _text(r.get("competition")),
                     "match": fields["match"], "t": pd.NaT if t is None else t, "market": _text(r.get("market")),
                     "side": fields["side"], "model_prob": fields["prob"],
                     "reference_price": _reference(r.get("price")), "slip_market": market, "slip_outcome": outcome,
                     "supported": reason is None, "unsupported_reason": reason,
                     "malformed_fields": ", ".join(bad) if bad else None,
                     "sb_match": sportybet_match(fields["sport"], sb["match"]) if sb_market else None,
                     "sb_where": where, "sb_market": sb_market, "sb_pick": sb_pick})
    return pd.DataFrame(rows, columns=MIXED_COLS), missing


def kickoff_gh(t) -> str:
    """Kick-off in Ghana time, e.g. 'Sat Dec 12 20:00'; 'Kick-off time unknown' when missing or unreadable."""
    ts = _kickoff(t)
    if ts is None:
        return "Kick-off time unknown"
    return ts.tz_convert(GH).strftime("%a %b %d %H:%M").replace(" 0", " ")


def _odds(value) -> tuple[float | None, bool]:
    """(odds, valid). No input (None or blank text) is (None, True). Anything else that is not a finite decimal
    price above 1.00 - text, zero, negative, 1.00, NaN, infinity, a boolean - is invalid."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, True
    x = _number(value)
    return (x, True) if x is not None and x > 1.0 else (None, False)


def validate(legs: pd.DataFrame, sportybet_odds: Mapping[str, object] | None = None, now: datetime | None = None,
             not_found: Iterable[str] = (), tolerance: float = ODDS_TOLERANCE) -> pd.DataFrame:
    """Each slip leg with the SportyBet odds the user entered, a status, a message and whether it blocks the slip.

    ``sportybet_odds`` maps leg key -> odds typed from SportyBet; ``not_found`` holds keys the user could not find
    on SportyBet. Nothing is looked up at SportyBet and no market or outcome is ever substituted. The stored
    ``reference_price`` is never changed. ``now`` without a time zone is read as UTC.
    """
    now_utc = _kickoff(now if now is not None else datetime.now(UTC))
    if now_utc is None:
        raise ValueError("now must be a valid date and time.")
    entered = dict(sportybet_odds or {})
    missing_on_site = set(not_found)
    out = legs.copy()
    dup = out["match_key"].duplicated(keep=False) if len(out) else pd.Series(dtype=bool)
    odds_col, status_col, msg_col = [], [], []
    for i, r in enumerate(out.to_dict(orient="records")):
        odds, valid = _odds(entered.get(r["key"]))
        ref = _reference(r.get("reference_price"))
        kick = _kickoff(r.get("t"))
        fill = {"sport": r.get("sport"), "fields": r.get("malformed_fields") or "unknown"}
        if not r.get("supported"):
            status = r.get("unsupported_reason") if r.get("unsupported_reason") in MESSAGES else "malformed_leg"
        elif bool(dup.iloc[i]):
            status = "duplicate_match"
        elif kick is None:
            status = "kickoff_unknown"
        elif kick <= now_utc:
            status = "expired"
        elif r["key"] in missing_on_site:
            status = "not_found"
        elif not valid:
            status = "invalid_odds"
        elif odds is None:
            status = "odds_missing"
        elif ref is not None and abs(odds - ref) / ref > tolerance:
            status = "odds_changed"
            fill |= {"sportybet": odds, "reference": ref, "change": odds / ref - 1}
        else:
            status = "ok"
        odds_col.append(odds)
        status_col.append(status)
        msg_col.append(MESSAGES[status].format(**fill))
    out["sportybet_odds"] = pd.Series(odds_col, index=out.index, dtype="float64")
    out["status"] = pd.Series(status_col, index=out.index, dtype="object")
    out["message"] = pd.Series(msg_col, index=out.index, dtype="object")
    out["blocking"] = out["status"].isin(BLOCKING)
    return out


def _combined(legs: pd.DataFrame, price_col: str) -> dict:
    return A.combine(pd.DataFrame({"match_key": legs["match_key"], "prob": legs["model_prob"],
                                   "price": pd.to_numeric(legs[price_col], errors="coerce")}))


def summary(validated: pd.DataFrame) -> dict:
    """Counts and combined figures over the legs that do not block the slip.

    model_prob        product of the model probabilities (assumes independent legs, as the Accumulator Builder does)
    reference_price   product of the stored reference prices, when every usable leg has one (not SportyBet's)
    sportybet_odds    product of the SportyBet odds the user entered, when every usable leg has them
    ready             at least one leg, no leg blocks the slip and every leg has SportyBet odds
    """
    usable = validated[~validated["blocking"]]
    out = {"legs": len(validated), "usable": len(usable), "blocked": int(validated["blocking"].sum()),
           "odds_missing": int((validated["status"] == "odds_missing").sum()),
           "odds_changed": int((validated["status"] == "odds_changed").sum()),
           "model_prob": None, "reference_price": None, "sportybet_odds": None,
           "booking_supported": PROVIDER.capabilities.creates_booking_codes, "limitation": PROVIDER.limitation}
    if usable.empty:
        out["ready"] = False
        return out
    ref, sb = _combined(usable, "reference_price"), _combined(usable, "sportybet_odds")
    out |= {"model_prob": ref["prob"], "reference_price": ref["price"], "sportybet_odds": sb["price"]}
    out["ready"] = out["blocked"] == 0 and out["odds_missing"] == 0
    return out


def normalize_booking_code(code: str | None) -> str:
    """A booking code the user pasted from SportyBet, with surrounding spaces removed. Never generates one.

    SportyBet's code format is not documented, so the code is otherwise kept exactly as pasted; only obvious paste
    mistakes are refused (nothing pasted, spaces or line breaks inside, hidden characters, or a very long text).
    Passing this check does not mean SportyBet knows the code."""
    s = code.strip() if isinstance(code, str) else ""
    if not s:
        raise ValueError("Paste the booking code from SportyBet.")
    if len(s) > BOOKING_CODE_MAX or any(ch.isspace() or not ch.isprintable() for ch in s):
        raise ValueError("That doesn't look like one booking code. Paste it exactly as SportyBet shows it.")
    return s


def new_record(validated: pd.DataFrame, booking_code: str, stake: float | None = None,
               now: datetime | None = None, combined: str | float | None = None) -> dict:
    """A mixed-slip tracking record (kept apart from the NBA and soccer prediction histories and from saved
    accumulators). Refuses a slip with blocking legs or with legs missing SportyBet odds; stores the reference and
    SportyBet prices separately and marks the booking code as not verified with SportyBet.

    ``combined``: the odds of a code that the app itself has made (Booking Codes). They come with the code, so a leg may
    then be without its own SportyBet odds; every other check stays."""
    if validated.empty:
        raise ValueError("The slip has no legs.")
    if validated["blocking"].any():
        bad = validated.loc[validated["blocking"], "match"].fillna("an incomplete leg").tolist()
        raise ValueError(f"Fix or remove these legs first: {', '.join(bad)}.")
    s = summary(validated)
    if combined is not None:
        s["sportybet_odds"], valid = _odds(combined)
        if not valid or s["sportybet_odds"] is None:
            raise ValueError("The combined odds of this code can't be read.")
    elif not s["ready"]:
        raise ValueError("Enter SportyBet's odds for every leg before saving the slip.")
    code = normalize_booking_code(booking_code)
    if stake is not None:
        stake = _number(stake)
        if stake is None or stake <= 0:
            raise ValueError("The stake must be a positive amount.")
    now = now or datetime.now(UTC)

    legs = [{"key": r["key"], "match_key": r["match_key"], "sport": r["sport"], "competition": r["competition"],
             "match": r["match"], "t": _kickoff(r["t"]).isoformat(), "market": r["market"], "side": r["side"],
             "slip_market": r["slip_market"], "slip_outcome": r["slip_outcome"], "model_prob": float(r["model_prob"]),
             "reference_price": _reference(r["reference_price"]), "sportybet_odds": _number(r["sportybet_odds"])}
            for r in validated.to_dict(orient="records")]
    made = {} if combined is None else {"made_by": MADE_BY}
    return {"id": uuid.uuid4().hex[:12], "bookmaker": PROVIDER.name, "booking_code": code, **made,
            "booking_code_verified": BOOKING_CODE_FORMAT_VERIFIED, "booking_code_note": MADE_NOTE if made else BOOKING_CODE_NOTE,
            "created_at": now.isoformat(timespec="seconds"), "stake": stake, "legs": legs,
            "model_prob": s["model_prob"], "reference_price": s["reference_price"],
            "sportybet_odds": s["sportybet_odds"], "actual_return": None}


# ---------------------------------------------------------------- saving and reading records back
_RECORD_KEYS = ("id", "bookmaker", "booking_code", "created_at", "legs")
_LEG_KEYS = ("key", "match_key", "side")


def dumps_records(records: Iterable[dict]) -> str:
    """Records as strict JSON (no NaN or infinity), ready to store."""
    return json.dumps(list(records), allow_nan=False, ensure_ascii=False)


def _reject_constant(name: str):
    raise ValueError(f"Saved mixed slips contain an invalid number ({name}).")


def loads_records(text: str | None) -> list[dict]:
    """Records read back from ``dumps_records`` output. Refuses non-JSON numbers (NaN, infinity) and records or
    legs missing the fields that results and tracking need, rather than loading them half-formed."""
    if text is None or not str(text).strip():
        return []
    data = json.loads(text, parse_constant=_reject_constant)
    if not isinstance(data, list):
        raise ValueError("Saved mixed slips must be a list.")  # noqa: TRY004 - one error type for bad saved data
    for i, rec in enumerate(data, 1):
        if not isinstance(rec, dict) or any(k not in rec for k in _RECORD_KEYS) or not isinstance(rec["legs"], list):
            raise ValueError(f"Saved mixed slip {i} is incomplete.")
        if any(not isinstance(leg, dict) or any(not _text(leg.get(k)) for k in _LEG_KEYS) for leg in rec["legs"]):
            raise ValueError(f"Saved mixed slip {i} has an incomplete leg.")
    return data


def settle(records: list[dict], db_path: Path | None = None) -> list[dict]:
    """Each record with leg and slip status from ``accumulator.grade`` (stored final scores), plus return and
    profit/loss.

    return_source: "entered" when the user recorded the actual return; "estimated" = stake x SportyBet odds for a slip
    whose every leg won; a lost slip returns 0. Slips with void legs, void slips and pending slips get no estimate
    (the bookmaker's void rules are not verified): enter the actual return.
    """
    out = []
    for s in A.grade(records, db_path):
        stake, actual = _number(s.get("stake")), s.get("actual_return")
        ret, source = None, None
        if actual is not None and _number(actual) is not None:
            ret, source = _number(actual), "entered"
        elif s["status"] == "lost" and stake:
            ret, source = 0.0, "estimated"
        elif (s["status"] == "won" and stake and _number(s.get("sportybet_odds"))
              and all(x["status"] == "won" for x in s["legs"])):
            ret, source = stake * _number(s["sportybet_odds"]), "estimated"
        profit = ret - stake if ret is not None and stake else None
        out.append({**s, "return": ret, "return_source": source, "profit": profit})
    return out


# ---------------------------------------------------------------- results to the phone (phase 4)
# One message per saved slip once every leg has a result, sent by the pipeline (nba_edge.cloud.job) and recorded in
# notification_log under "mixed_slip:<id>" so it is sent once. The result is the app's own provisional grading; the
# booking code and money amounts stay out of the message.
_ICON = {"won": "✅", "lost": "❌", "void": "↩️"}
VOID_MESSAGE = ("A leg is void (for example a cup game decided in extra time), so SportyBet may settle this slip "
                "differently.")
PROVISIONAL_MESSAGE = ("Provisional: this is the app's own grading from its stored final scores. SportyBet's "
                       "settlement decides the real result, so check the slip there.")


def message_key(record: dict) -> str:
    return f"mixed_slip:{record['id']}"


def settled_messages(records: list[dict], db_path: Path | None = None) -> list[tuple[str, str, str]]:
    """(title, body, notification key) for saved mixed slips whose every leg has a result and that were not reported
    yet. Removed slips are skipped. Nothing is written here; the caller records what it sent."""
    live = [r for r in records if not r.get("removed_at")]
    done = [s for s in settle(live, db_path) if s["status"] in _ICON]
    if not done:
        return []
    keys = [message_key(s) for s in done]
    sent = set(read_sql(f"SELECT key FROM notification_log WHERE key IN ({','.join('?' * len(keys))})",
                        tuple(keys), path=db_path)["key"])
    out = []
    for s, k in zip(done, keys):
        if k in sent:
            continue
        odds = _number(s.get("sportybet_odds"))
        price = f" @ {odds:.2f}" if odds else ""
        void_leg = any(x["status"] == "void" for x in s["legs"])
        title = (f"🧾 Mixed SportyBet slip {s['status'].upper()} (provisional), "
                 f"{s['legs_won']}/{len(s['legs'])} legs won{price}")
        lines = [f"{_ICON.get(x['status'], '·')} {x.get('match')} - {x.get('slip_outcome') or x.get('market')}"
                 for x in map(N.row, s["legs"])]
        notes = ([VOID_MESSAGE] if void_leg else []) + [
            f"Saved {kickoff_gh(s.get('created_at'))} Ghana time. {PROVISIONAL_MESSAGE}", "_Informational only._"]
        out.append((title, "\n".join(lines) + "\n\n" + "\n\n".join(notes), k))
    return out
