"""Mixed SportyBet slip, phase 1 core: one combined NBA + football slip from the legs picked in the Accumulator Builder.

Input is the Accumulation output exactly as it exists: the keys in ``st.session_state["acc_legs"]`` and the rows of
``accumulator.pool(days)`` they point to (columns ``accumulator.COLS``). Nothing is scanned, predicted or selected
here; the days window and the minimum probability stay where they are (the Accumulator Builder page). Combined
figures come from ``accumulator.combine`` and results from ``accumulator.grade``, which are reused, not copied.

Two kinds of price, never mixed up:
  reference_price  the price the app stored with the leg (ESPN's odds provider, a US bookmaker, or the best stored
                   NBA moneyline). A REFERENCE only - never SportyBet's odds.
  sportybet_odds   odds the user read on SportyBet and typed in. Only these count as SportyBet odds.

Each leg is described in plain words (market to find, outcome to pick). SportyBet's exact market wording and its
event / market / outcome ids are not verified (there is no official interface), so nothing here claims them, and a
leg whose market has no description is flagged, never swapped for another market. Booking codes are never generated
or simulated: ``normalize_booking_code`` only checks a code the user pasted from SportyBet. No network requests.
"""

from __future__ import annotations

import math
import re
import uuid
from collections.abc import Iterable, Mapping
from datetime import UTC, datetime
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge import accumulator as A
from nba_edge.bookmaker import SportyBetGhanaManual

GH = ZoneInfo("Africa/Accra")
PROVIDER = SportyBetGhanaManual()

# Accumulation sport -> SportyBet sport. Other sports in the pool (NFL, NHL, college basketball) are kept on the
# slip but flagged as unsupported, so nothing disappears silently.
SPORTS = {"NBA": "Basketball", "Soccer": "Football"}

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
# the NBA model picks the game winner including overtime (graded on the final score)
NBA_MARKETS = {
    "home": ("Winner, including overtime", "Home: {home}"),
    "away": ("Winner, including overtime", "Away: {away}"),
}

MIXED_COLS = ["key", "match_key", "sport", "sportybet_sport", "competition", "match", "t", "market", "side",
              "model_prob", "reference_price", "slip_market", "slip_outcome", "supported", "unsupported_reason"]

# validation statuses, in order of precedence; the first that applies is the leg's status
MESSAGES = {
    "unsupported_sport": "{sport} is not supported on the mixed slip yet (NBA and football only).",
    "unsupported_market": "This market has no SportyBet description yet. It is not replaced by another market.",
    "duplicate_match": "Another leg is from the same match. Keep only one.",
    "expired": "Kick-off has passed. Remove this leg.",
    "not_found": "Marked as not found on SportyBet. Remove this leg.",
    "invalid_odds": "SportyBet odds must be a number above 1.00.",
    "odds_missing": "Enter SportyBet's odds for this leg.",
    "odds_changed": "SportyBet odds {sportybet:.2f} differ from the reference price {reference:.2f} ({change:+.1%}).",
    "ok": "Ready.",
}
BLOCKING = frozenset({"unsupported_sport", "unsupported_market", "duplicate_match", "expired", "not_found",
                      "invalid_odds"})
ODDS_TOLERANCE = 0.05   # relative difference between SportyBet odds and the reference price before it is flagged


def _teams(sport: str, match: str) -> tuple[str, str]:
    """(home, away) from the pool's match label: soccer "Home vs Away", other sports "Away @ Home"."""
    if sport == "Soccer" and " vs " in match:
        home, away = match.split(" vs ", 1)
        return home, away
    if " @ " in match:
        away, home = match.split(" @ ", 1)
        return home, away
    return "home team", "away team"


def describe(sport: str, side: str, match: str) -> tuple[str | None, str | None, str | None]:
    """(market to find, outcome to pick, unsupported reason) for one leg. Unknown combinations are not guessed."""
    if sport not in SPORTS:
        return None, None, "unsupported_sport"
    table = SOCCER_MARKETS if sport == "Soccer" else NBA_MARKETS
    if side not in table:
        return None, None, "unsupported_market"
    home, away = _teams(sport, match)
    market, outcome = table[side]
    return market, outcome.format(home=home, away=away), None


def build(acc_legs: Iterable[str], pool: pd.DataFrame) -> tuple[pd.DataFrame, list[str]]:
    """The mixed slip for the legs picked in the Accumulator Builder.

    ``acc_legs`` is the list of keys the page keeps in ``st.session_state["acc_legs"]``; ``pool`` is the matching
    ``accumulator.pool(days)`` table. Returns the slip legs (columns ``MIXED_COLS``, in the order picked) and the
    picked keys that are no longer in the pool (kicked off or out of the window).
    """
    picked = list(dict.fromkeys(acc_legs or []))
    allp = pool.drop_duplicates("key").set_index("key") if not pool.empty else pd.DataFrame(columns=A.COLS[1:])
    missing = [k for k in picked if k not in allp.index]
    rows = []
    for k in (k for k in picked if k in allp.index):
        r = allp.loc[k]
        market, outcome, reason = describe(r["sport"], r["side"], r["match"])
        price = pd.to_numeric(r["price"], errors="coerce")
        rows.append({"key": k, "match_key": r["match_key"], "sport": r["sport"],
                     "sportybet_sport": SPORTS.get(r["sport"]), "competition": r["competition"], "match": r["match"],
                     "t": pd.Timestamp(r["t"]), "market": r["market"], "side": r["side"],
                     "model_prob": float(r["prob"]), "reference_price": None if pd.isna(price) else float(price),
                     "slip_market": market, "slip_outcome": outcome, "supported": reason is None,
                     "unsupported_reason": reason})
    return pd.DataFrame(rows, columns=MIXED_COLS), missing


def kickoff_gh(t) -> str:
    """Kick-off in Ghana time, e.g. 'Sat Dec 12 20:00'."""
    return pd.Timestamp(t).tz_convert(GH).strftime("%a %b %d %H:%M").replace(" 0", " ")


def _odds(value) -> tuple[float | None, bool]:
    """(odds, valid). Missing input is (None, True); anything that is not a decimal price above 1.00 is invalid."""
    if value is None or (isinstance(value, str) and not value.strip()):
        return None, True
    try:
        x = float(value)
    except (TypeError, ValueError):
        return None, False
    if math.isnan(x):
        return None, True
    return (x, True) if x > 1.0 else (None, False)


def validate(legs: pd.DataFrame, sportybet_odds: Mapping[str, object] | None = None, now: datetime | None = None,
             not_found: Iterable[str] = (), tolerance: float = ODDS_TOLERANCE) -> pd.DataFrame:
    """Each slip leg with the SportyBet odds the user entered, a status, a message and whether it blocks the slip.

    ``sportybet_odds`` maps leg key -> odds typed from SportyBet; ``not_found`` holds keys the user could not find
    on SportyBet. Nothing is looked up at SportyBet and no market or outcome is ever substituted.
    """
    now = pd.Timestamp(now or datetime.now(UTC))
    entered = dict(sportybet_odds or {})
    missing_on_site = set(not_found)
    out = legs.copy()
    dup = out["match_key"].duplicated(keep=False) if len(out) else pd.Series(dtype=bool)
    odds_col, status_col, msg_col = [], [], []
    for i, r in enumerate(out.to_dict(orient="records")):
        odds, valid = _odds(entered.get(r["key"]))
        ref = r["reference_price"]
        fill = {"sport": r["sport"]}
        if not r["supported"]:
            status = r["unsupported_reason"]
        elif bool(dup.iloc[i]):
            status = "duplicate_match"
        elif pd.Timestamp(r["t"]) <= now:
            status = "expired"
        elif r["key"] in missing_on_site:
            status = "not_found"
        elif not valid:
            status = "invalid_odds"
        elif odds is None:
            status = "odds_missing"
        elif ref is not None and not pd.isna(ref) and abs(odds - ref) / ref > tolerance:
            status = "odds_changed"
            fill |= {"sportybet": odds, "reference": ref, "change": odds / ref - 1}
        else:
            status = "ok"
        odds_col.append(odds)
        status_col.append(status)
        msg_col.append(MESSAGES[status].format(**fill))
    out["sportybet_odds"] = pd.Series(odds_col, index=out.index, dtype="float64")
    out["status"] = status_col
    out["message"] = msg_col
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
    ready             every leg is usable and has SportyBet odds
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


_CODE = re.compile(r"[A-Z0-9]{5,12}")


def normalize_booking_code(code: str | None) -> str:
    """A booking code the user pasted from SportyBet, upper-cased and stripped of spaces. Never generates one."""
    s = re.sub(r"\s+", "", str(code or "")).upper()
    if not _CODE.fullmatch(s):
        raise ValueError("Paste the booking code exactly as SportyBet shows it (5-12 letters and digits).")
    return s


def new_record(validated: pd.DataFrame, booking_code: str, stake: float | None = None,
               now: datetime | None = None) -> dict:
    """A mixed-slip tracking record (kept apart from the NBA and soccer prediction histories and from saved
    accumulators). Refuses a slip with blocking legs; stores the reference and SportyBet prices separately."""
    if validated.empty:
        raise ValueError("The slip has no legs.")
    if validated["blocking"].any():
        bad = validated.loc[validated["blocking"], "match"].tolist()
        raise ValueError(f"Fix or remove these legs first: {', '.join(bad)}.")
    code = normalize_booking_code(booking_code)
    if stake is not None:
        stake = float(stake)
        if not math.isfinite(stake) or stake <= 0:
            raise ValueError("The stake must be a positive amount.")
    s = summary(validated)
    now = now or datetime.now(UTC)

    def _num(v):
        return None if v is None or pd.isna(v) else float(v)

    legs = [{"key": r["key"], "match_key": r["match_key"], "sport": r["sport"], "competition": r["competition"],
             "match": r["match"], "t": pd.Timestamp(r["t"]).isoformat(), "market": r["market"], "side": r["side"],
             "slip_market": r["slip_market"], "slip_outcome": r["slip_outcome"], "model_prob": float(r["model_prob"]),
             "reference_price": _num(r["reference_price"]), "sportybet_odds": _num(r["sportybet_odds"])}
            for r in validated.to_dict(orient="records")]
    return {"id": uuid.uuid4().hex[:12], "bookmaker": PROVIDER.name, "booking_code": code,
            "created_at": now.isoformat(timespec="seconds"), "stake": stake, "legs": legs,
            "model_prob": s["model_prob"], "reference_price": s["reference_price"],
            "sportybet_odds": s["sportybet_odds"], "actual_return": None}


def settle(records: list[dict], db_path: Path | None = None) -> list[dict]:
    """Each record with leg and slip status from ``accumulator.grade`` (stored final scores), plus return and
    profit/loss.

    return_source: "entered" when the user recorded the actual return; "estimated" = stake x SportyBet odds for a slip
    whose every leg won; a lost slip returns 0. Slips with void legs, void slips and pending slips get no estimate
    (the bookmaker's void rules are not verified): enter the actual return.
    """
    out = []
    for s in A.grade(records, db_path):
        stake, actual = s.get("stake"), s.get("actual_return")
        ret, source = None, None
        if actual is not None:
            ret, source = float(actual), "entered"
        elif s["status"] == "lost" and stake:
            ret, source = 0.0, "estimated"
        elif (s["status"] == "won" and stake and s.get("sportybet_odds")
              and all(x["status"] == "won" for x in s["legs"])):
            ret, source = float(stake) * float(s["sportybet_odds"]), "estimated"
        profit = ret - float(stake) if ret is not None and stake else None
        out.append({**s, "return": ret, "return_source": source, "profit": profit})
    return out
