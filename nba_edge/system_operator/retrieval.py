"""Retrieval: the Accumulator Builder's own pool, the requested date window in Africa/Accra time, and a trace of every
leg back to the stored prediction record it came from.

The pool is ``accumulator.pool(days)`` in the Accumulator Builder's own order (``accumulator.favourites_first``: strong
football favourites to win, then the highest probability first, then kick-off). Nothing is added to it or re-scored
here. Tracing reads the same tables the pool reads (``predictions`` for NBA, ``league_predictions`` for football result /
double chance), keeps
the latest record per game as the pool does, and checks that the leg still matches it:

  * NBA: the stored record's chance, adjusted for the model's live record by the pool's own function
    (``accumulator._nba_shown_prob``), must give the leg's probability and picked side. Both the adjusted chance
    (what the pool shows) and the raw model chance are returned; neither is changed. A price must be the best of the
    latest stored pre-tip-off moneyline quotes for that side (as ``accumulator._nba_prices`` chooses it), and the
    exact stored quote (bookmaker, capture time, quote id) is returned.
  * football: the leg's probability must be the stored record's home / draw / away chance (or the double-chance sum
    the pool forms from them), and a stored price must be the record's own price for that outcome. The confidence
    label is the Prediction Terminal's (``terminal._football_confidence`` on the match pick).

A price that cannot be traced makes the leg a record mismatch: it is excluded, never shown with an unexplained price.

  * football goals markets (source "goals record"): the leg's probability, price and kick-off must be the saved goals
    prediction's (``goals_predictions``, the latest per fixture and market, as the pool reads it).

  * college basketball: the winner must be the stored record's pick with its chance and price. An over/under is worked out
    again from the stored record and the bookmaker's line (``leagues.playable``, as the pool does) and must come out as the
    same side, line and chance; it never has a price.

Goals-screener legs without a saved goals prediction (source "goals screener": fixtures beyond the ~36-hour saving
horizon) are estimates computed from match data when the screener runs, so they are never traced and the operator
excludes them. Read-only: SELECT statements only.
"""

from __future__ import annotations

import hashlib
import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge import accumulator as A
from nba_edge.db import read_sql
from nba_edge.leagues import playable
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import hours as H
from nba_edge.system_operator import names as NM

SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

TOL = 1e-9
# pool sources whose legs are traced to a stored record; anything else (the live goals screener) is never offered
TRACEABLE_SOURCES = frozenset({"model", "goals record"})


def _utc(now) -> datetime:
    now = now or datetime.now(UTC)
    if now.tzinfo is None:
        now = now.replace(tzinfo=UTC)
    return now.astimezone(UTC)


@dataclass(frozen=True)
class Window:
    start: pd.Timestamp        # UTC, inclusive lower bound for kick-off (never before now)
    end: pd.Timestamp          # UTC, exclusive upper bound
    pool_days: int             # days passed to accumulator.pool (1-5)
    label: str
    tz: str


def window(c: C.Constraints, now=None, tz: str | None = None) -> Window:
    """The kick-off window for the request. "today" / "tomorrow" are calendar days in ``tz`` (Africa/Accra): from
    local midnight to the next local midnight, whatever the 5-day default. Otherwise now -> now + days, as in the
    Accumulator Builder. A time of day (``c.clock``) narrows a day to its hours; one that goes past midnight ("tonight")
    belongs to the day it begins on and ends in the early hours of the next. With several days ``on_time`` tells the hours."""
    tz = tz or c.timezone
    z = ZoneInfo(tz)
    now = _utc(now)
    hours = f", {H.text(c.clock)}" if c.clock is not None else ""
    if c.scope in ("today", "tomorrow"):
        day = now.astimezone(z).date() + timedelta(days=1 if c.scope == "tomorrow" else 0)

        def at(minute: int, later: int = 0) -> datetime:
            midnight = datetime.combine(day + timedelta(days=later), datetime.min.time(), tzinfo=z)
            return (midnight + timedelta(minutes=minute)).astimezone(UTC)
        a, b = c.clock or (0, H.DAY)
        past_midnight, name = b < a, c.scope
        if c.scope == "today" and not past_midnight and b <= H.NIGHT_ENDS and at(b) <= now:
            day, name = day + timedelta(days=1), "the coming night"      # "after midnight", said during the day
        # early in the morning "tonight" is what is left of this night too
        lo, hi = at(0 if past_midnight and c.scope == "today" else a), at(b, past_midnight)
        start = max(lo, now)
        days = max(1, min(C.MAX_DAYS, math.ceil((hi - now).total_seconds() / 86400)))
        label = f"{name}{hours} ({day:%a %d %b}, {tz} time)"
        return Window(pd.Timestamp(start), pd.Timestamp(hi), days, label, tz)
    end = now + timedelta(days=c.days)
    return Window(pd.Timestamp(now), pd.Timestamp(end), c.days, f"the next {c.days} day(s) from now{hours}", tz)


def on_time(c: C.Constraints, t: pd.Timestamp, tz: str | None = None) -> bool:
    """Whether a kick-off falls in the time of day asked for."""
    local = t.tz_convert(ZoneInfo(tz or c.timezone))
    return H.contains(c.clock, local.hour * 60 + local.minute)


def load_pool(w: Window, now=None, db_path: Path | None = None, pool_fn=None) -> pd.DataFrame:
    """The existing pool for the window's day count in the Builder's order, with ``rank``: each row's 1-based position in
    that order. ``pool_fn(days)`` may stand in for ``accumulator.pool`` (the page passes its cached copy)."""
    p = pool_fn(w.pool_days) if pool_fn is not None else A.pool(w.pool_days, now=_utc(now), db_path=db_path)
    p = A.favourites_first(p).reset_index(drop=True).copy()
    p.insert(0, "rank", range(1, len(p) + 1))
    return p


def upcoming(leagues=(), teams=(), now=None, db_path: Path | None = None) -> pd.DataFrame:
    """The stored matches still to be played of some leagues or teams (``names``), soonest first: match, t. They have no
    prediction of their own here; they say when one can be expected. Read-only; empty when they cannot be read."""
    now = f"{_utc(now):%Y-%m-%dT%H:%M}"
    parts = []
    try:
        football = [t for t in teams if NM.sport_of(t) == "Soccer"]
        if leagues or football:
            wanted = set(leagues) if not football else set(NM.SOCCER)
            g = read_sql(f"SELECT league, game_id, home_name, away_name, tipoff_utc FROM league_games WHERE league IN "
                         f"({','.join('?' * len(wanted))}) AND status = 'scheduled' AND tipoff_utc > ? ORDER BY tipoff_utc",
                         (*sorted(wanted), now), path=db_path)
            g = g.assign(match=g["home_name"] + " vs " + g["away_name"], match_key=g["league"] + ":" + g["game_id"].astype(str))
            parts.append(g)
        if len(football) < len(teams):
            g = read_sql("SELECT game_id, home_team, away_team, tipoff_utc FROM fixtures WHERE status = 'scheduled' AND "
                         "tipoff_utc > ? ORDER BY tipoff_utc", (now,), path=db_path)
            parts.append(g.assign(match=g["away_team"] + " @ " + g["home_team"], match_key="nba:" + g["game_id"].astype(str),
                                  sport="NBA"))
    except Exception:  # noqa: BLE001 - only a hint: without it the message is shorter
        return pd.DataFrame(columns=["match", "match_key", "t"])
    if not parts:
        return pd.DataFrame(columns=["match", "match_key", "t"])
    g = pd.concat(parts, ignore_index=True)
    if len(g) and teams:
        g = g[[any(NM.plays(t, r) for t in teams) for r in g.to_dict("records")]]
    t = pd.to_datetime(g["tipoff_utc"], utc=True, errors="coerce", format="mixed") if len(g) else pd.Series(dtype="datetime64[ns, UTC]")
    return g.assign(t=t).dropna(subset=["t"]).sort_values("t", kind="stable").reset_index(drop=True)


def split_key(key) -> tuple[str, str, str]:
    from nba_edge.acc_quality import _split_key
    return _split_key(key)


def _side_prob_soccer(rec: dict, side: str) -> float | None:
    try:
        h, d = float(rec["home_win_prob"]), float(rec["draw_prob"])
    except (TypeError, ValueError, KeyError):
        return None
    if any(map(math.isnan, (h, d))):
        return None
    a = 1 - h - d
    return {"home": h, "draw": d, "away": a, "dc1x": h + d, "dc12": h + a, "dcx2": d + a}.get(side)


def _num(x) -> float | None:
    try:
        f = float(x)
    except (TypeError, ValueError):
        return None
    return f if math.isfinite(f) else None


def _ts(x) -> pd.Timestamp | None:
    try:
        t = pd.Timestamp(x)
    except (TypeError, ValueError):
        return None
    if pd.isna(t):
        return None
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def trace(legs: pd.DataFrame, db_path: Path | None = None) -> list[dict]:
    """One trace per row of ``legs``, in the same order (never keyed by leg key, so a row can only ever be judged
    against its own values). A trace has ``ok``, ``reason`` (when not ok) and the record's fields: ``prediction_id``,
    ``table``, ``model_version``, ``created_at``, ``stored_prob`` (the side's chance as stored), ``raw_prob`` (NBA:
    the model's chance before the live-record adjustment), ``adjusted_prob`` (NBA: the pool's adjusted chance),
    ``confidence``, ``confidence_basis``, ``price_source`` and ``price_ref`` (where the leg's price is stored:
    NBA, the exact stored bookmaker quote; football, the prediction record's own price column)."""
    out: list[dict] = []
    if legs is None or legs.empty:
        return out
    keys = [(r["key"], *split_key(r["key"])) for r in legs.to_dict("records")]
    nba_ids = sorted({g for _, lg, g, _ in keys if lg == "nba" and g})
    lg_ids = sorted({g for _, lg, g, _ in keys if lg and lg != "nba" and g})
    nba, lgp, quotes, gp = {}, {}, None, {}
    goal_ids = sorted({g for (_, lg, g, _), r in zip(keys, legs.to_dict("records"), strict=True)
                       if r.get("source") == "goals record" and g})
    if nba_ids:
        q = ",".join("?" * len(nba_ids))
        p = read_sql(f"SELECT * FROM predictions WHERE game_id IN ({q}) ORDER BY prediction_id", tuple(nba_ids),
                     path=db_path)
        nba = {r["game_id"]: r for r in p.drop_duplicates("game_id", keep="last").to_dict("records")}
        quotes = nba_quotes(nba_ids, db_path)
    if lg_ids:
        q = ",".join("?" * len(lg_ids))
        p = read_sql(f"SELECT * FROM league_predictions WHERE game_id IN ({q}) ORDER BY prediction_id",
                     tuple(lg_ids), path=db_path)
        lgp = {(r["league"], str(r["game_id"])): r
               for r in p.drop_duplicates(["league", "game_id"], keep="last").to_dict("records")}
    if goal_ids:
        q = ",".join("?" * len(goal_ids))
        p = read_sql(f"SELECT * FROM goals_predictions WHERE game_id IN ({q}) ORDER BY goals_prediction_id",
                     tuple(goal_ids), path=db_path)
        gp = {(r["league"], str(r["game_id"]), r["market"]): r
              for r in p.drop_duplicates(["league", "game_id", "market"], keep="last").to_dict("records")}
    points = _points([r for (league, _g), r in lgp.items() if league in playable.LEAGUES], db_path)
    for leg in legs.to_dict("records"):
        lg, gid, code = split_key(leg["key"])
        if leg.get("source") == "goals record":
            out.append(_trace_goals(leg, gp.get((lg, gid, code))))
            continue
        if leg.get("source") != "model":
            out.append({"ok": False, "reason": "no_record_screener"})
            continue
        if lg in playable.LEAGUES:
            out.append(_trace_college(leg, lgp.get((lg, gid)), code, points.get((lg, gid))))
            continue
        out.append(_trace_nba(leg, nba.get(gid), db_path, quotes) if lg == "nba" else
                   _trace_league(leg, lgp.get((lg, gid)), code))
    return out


def _points(records: list[dict], db_path) -> dict[tuple[str, str], dict]:
    """{(league, game id): the over/under worked out from its record}, by the pool's own rule."""
    out = {}
    for league in {r["league"] for r in records}:
        p = playable.add(pd.DataFrame([r for r in records if r["league"] == league]), db_path)
        out |= {(league, str(r["game_id"])): r for r in p.to_dict("records")}
    return out


def _common(leg: dict, rec: dict | None, table: str, id_col: str = "prediction_id") -> dict | None:
    if rec is None:
        return {"ok": False, "reason": "no_record"}
    if pd.notna(rec.get("settled_at")) and rec.get("settled_at") not in (None, ""):
        return {"ok": False, "reason": "record_settled", "prediction_id": int(rec[id_col])}
    t_rec, t_leg = _ts(rec.get("tipoff_utc")), _ts(leg.get("t"))
    if t_rec is None or t_leg is None or t_rec != t_leg:
        return {"ok": False, "reason": "record_mismatch", "prediction_id": int(rec[id_col]),
                "detail": "kick-off time differs from the stored record"}
    return None


def _trace_goals(leg: dict, rec: dict | None) -> dict:
    """A goals leg against its saved goals prediction: the probability must be the saved estimate and a price the
    price saved with it. Goals markets have no confidence label (the Terminal labels match results only)."""
    bad = _common(leg, rec, "goals_predictions", "goals_prediction_id")
    if bad:
        return bad
    pid = int(rec["goals_prediction_id"])
    passes = _num(rec.get("passes"))
    basis = (f"goals screener estimate saved {str(rec.get('created_at'))[:16]} UTC; "
             + (f"{int(passes)}/6 screens passed" if passes is not None else "too little recent form for the screens"))
    base = {"prediction_id": pid, "table": "goals_predictions", "model_version": rec.get("model_version"),
            "created_at": rec.get("created_at"), "stored_prob": _num(rec.get("prob")), "raw_prob": None,
            "adjusted_prob": None, "confidence": None, "confidence_basis": basis,
            "price_source": "no price stored with the goals prediction", "price_ref": None}
    expect = base["stored_prob"]
    if expect is None or _num(leg.get("prob")) is None or abs(float(leg["prob"]) - expect) > TOL:
        return {**base, "ok": False, "reason": "record_mismatch", "detail": "probability differs from the record"}
    leg_price, rec_price = _num(leg.get("price")), _num(rec.get("price"))
    if leg_price is not None:
        if rec_price is None or abs(rec_price - leg_price) > TOL:
            return {**base, "ok": False, "reason": "record_mismatch", "detail": "price differs from the record"}
        prov = rec.get("odds_provider") or "provider not stored"
        base["price_ref"] = {"bookmaker": rec.get("odds_provider"), "captured_at": rec.get("created_at"),
                             "column": "goals_predictions.price", "prediction_id": pid}
        base["price_source"] = (f"{prov} total-goals price stored with goals prediction #{pid} at "
                                f"{str(rec.get('created_at'))[:16]} UTC")
    elif rec_price is not None:
        return {**base, "ok": False, "reason": "record_mismatch", "detail": "price differs from the record"}
    return {**base, "ok": True}


def nba_quotes(game_ids: list[str], db_path) -> pd.DataFrame | None:
    """The stored NBA moneyline quotes the pool's NBA prices are chosen from, filtered exactly as
    ``accumulator._nba_prices`` filters them (pre-tip-off moneyline, the latest quote per game, bookmaker and side).
    None when the odds tables cannot be read."""
    try:
        from nba_edge.markets.ingest import load_quotes
        q = load_quotes(db_path)
    except Exception:  # noqa: BLE001 - reported per leg as an untraceable price
        return None
    if q.empty:
        return q
    q = q[(q["market_key"] == "moneyline") & (q["pre_tipoff"] == 1) & q["effective_game_id"].isin(game_ids)]
    return q.sort_values("captured_at_utc").drop_duplicates(["effective_game_id", "bookmaker", "selection"],
                                                            keep="last")


def _nba_price_ref(game_id: str, side: str, price: float, quotes: pd.DataFrame | None) -> dict | None:
    """The stored quote that gives this NBA leg its price: among the latest quotes per bookmaker for the side, the
    best one (the pool takes the maximum) with exactly this price. None when no stored quote has it."""
    if quotes is None or quotes.empty:
        return None
    q = quotes[(quotes["effective_game_id"] == game_id) & (quotes["selection"] == side)]
    if q.empty:
        return None
    best = float(q["decimal_odds"].max())
    if abs(best - price) > TOL:
        return None
    r = q[(q["decimal_odds"] - best).abs() <= TOL].sort_values(["captured_at_utc", "quote_id"]).iloc[-1]
    return {"bookmaker": r.get("bookmaker"), "captured_at": r.get("captured_at_utc"),
            "quote_id": int(r["quote_id"]), "snapshot_id": int(r["sid"]) if pd.notna(r.get("sid")) else None,
            "provider": r.get("provider")}


def _trace_nba(leg: dict, rec: dict | None, db_path, quotes: pd.DataFrame | None = None) -> dict:
    bad = _common(leg, rec, "predictions")
    if bad:
        return bad
    stored_home = float(rec["home_win_prob"])
    try:
        details = json.loads(rec.get("details_json") or "{}")
    except (TypeError, ValueError):
        details = {}
    raw_home = _num(details.get("raw_home_win_prob")) if isinstance(details, dict) else None
    raw_home = stored_home if raw_home is None else raw_home
    shown_home = A._nba_shown_prob(rec, db_path)          # the pool's own adjustment, reused
    home = leg.get("side") == "home"
    adjusted = shown_home if home else 1 - shown_home
    base = {"prediction_id": int(rec["prediction_id"]), "table": "predictions",
            "model_version": rec.get("model_version"), "created_at": rec.get("created_at"),
            "stored_prob": stored_home if home else 1 - stored_home, "raw_prob": raw_home if home else 1 - raw_home,
            "adjusted_prob": adjusted, "confidence": rec.get("uncertainty") or None,
            "confidence_basis": "stored with the NBA prediction",
            "price_source": "best stored pre-tip-off moneyline across bookmakers (stored NBA odds)", "price_ref": None}
    if (shown_home >= 0.5) != home:
        return {**base, "ok": False, "reason": "record_mismatch", "detail": "picked side differs from the record"}
    if _num(leg.get("prob")) is None or abs(float(leg["prob"]) - adjusted) > TOL:
        return {**base, "ok": False, "reason": "record_mismatch", "detail": "probability differs from the record"}
    leg_price = _num(leg.get("price"))
    if leg_price is not None:
        ref = _nba_price_ref(str(rec["game_id"]), leg.get("side"), leg_price, quotes)
        if ref is None:
            return {**base, "ok": False, "reason": "record_mismatch",
                    "detail": "price not found among the stored NBA bookmaker quotes"}
        base["price_ref"] = ref
        base["price_source"] = (f"{ref['bookmaker']} moneyline, captured {str(ref['captured_at'])[:16]} UTC "
                                f"(stored quote #{ref['quote_id']}); best stored pre-tip-off price")
    return {**base, "ok": True}


def _trace_league(leg: dict, rec: dict | None, code: str) -> dict:
    bad = _common(leg, rec, "league_predictions")
    if bad:
        return bad
    expect = _side_prob_soccer(rec, code)
    label, basis = _football_confidence(rec)
    base = {"prediction_id": int(rec["prediction_id"]), "table": "league_predictions",
            "model_version": rec.get("model_version"), "created_at": rec.get("created_at"), "stored_prob": expect,
            "raw_prob": None, "adjusted_prob": None, "confidence": label, "confidence_basis": basis,
            "price_source": (f"price stored with the prediction ({rec.get('odds_provider') or 'provider not stored'})"),
            "price_ref": None}
    if expect is None or _num(leg.get("prob")) is None or abs(float(leg["prob"]) - expect) > TOL:
        return {**base, "ok": False, "reason": "record_mismatch", "detail": "probability differs from the record"}
    price_col = {"home": "ml_home", "draw": "ml_draw", "away": "ml_away"}.get(code)
    leg_price = _num(leg.get("price"))
    if leg_price is not None:
        rec_price = _num(rec.get(price_col)) if price_col else None
        if rec_price is None or abs(rec_price - leg_price) > TOL:
            return {**base, "ok": False, "reason": "record_mismatch", "detail": "price differs from the record"}
        base["price_ref"] = {"bookmaker": rec.get("odds_provider"), "captured_at": rec.get("created_at"),
                             "column": f"league_predictions.{price_col}", "prediction_id": int(rec["prediction_id"])}
        base["price_source"] = (f"{rec.get('odds_provider') or 'provider not stored'} price stored with prediction "
                                f"#{int(rec['prediction_id'])} ({price_col}) at {str(rec.get('created_at'))[:16]} UTC")
    return {**base, "ok": True}


def _trace_college(leg: dict, rec: dict | None, code: str, points: dict | None) -> dict:
    """A college leg against its stored prediction: the winner that the record picks, or the over/under that comes out of the
    record and the bookmaker's line again."""
    bad = _common(leg, rec, "league_predictions")
    if bad:
        return bad
    pid, book = int(rec["prediction_id"]), rec.get("odds_provider") or "provider not stored"
    base = {"prediction_id": pid, "table": "league_predictions", "model_version": rec.get("model_version"),
            "created_at": rec.get("created_at"), "stored_prob": None, "raw_prob": None, "adjusted_prob": None,
            "confidence": None, "confidence_basis": None, "price_source": f"price stored with the prediction ({book})",
            "price_ref": None}

    def differs(what: str) -> dict:
        return {**base, "ok": False, "reason": "record_mismatch", "detail": what}
    prob, price = _num(leg.get("prob")), _num(leg.get("price"))
    if code == "points":
        play = (points or {}).get("play")
        base["price_source"] = "no price is stored for college over/unders"
        if not isinstance(play, str) or play.lower().replace(" ", "") != leg.get("side"):
            return differs("the over/under differs from the one the record gives")
        base["stored_prob"] = expect = _num(points["play_prob"])
        base["confidence_basis"] = (f"chance read from the bookmaker's total of {points['main_line']:g} ({points['book']}); the "
                                    f"pick is {playable.STEP} points on its safe side")
        if expect is None or prob is None or abs(prob - expect) > TOL:
            return differs("probability differs from the record")
        return {**base, "ok": True} if price is None else differs("price differs from the record")
    home = _num(rec.get("home_win_prob"))
    if home is None or leg.get("side") != ("home" if home >= 0.5 else "away"):
        return differs("picked side differs from the record")
    base["stored_prob"] = expect = home if home >= 0.5 else 1 - home
    if prob is None or abs(prob - expect) > TOL:
        return differs("probability differs from the record")
    col = f"ml_{leg['side']}"
    if price is not None:
        stored = _num(rec.get(col))
        if stored is None or abs(stored - price) > TOL:
            return differs("price differs from the record")
        base["price_ref"] = {"bookmaker": rec.get("odds_provider"), "captured_at": rec.get("created_at"),
                             "column": f"league_predictions.{col}", "prediction_id": pid}
        base["price_source"] = f"{book} price stored with prediction #{pid} ({col}) at {str(rec.get('created_at'))[:16]} UTC"
    return {**base, "ok": True}


def _football_confidence(rec: dict) -> tuple[str | None, str | None]:
    """The Prediction Terminal's football confidence label, computed exactly as ``terminal.football_predictions``
    does: from the chance of the match pick (the most likely of home / draw / away), not from this selection's own
    chance. Returns (label, what it is based on)."""
    from nba_edge.terminal import _football_confidence as label_for
    h, d = _num(rec.get("home_win_prob")), _num(rec.get("draw_prob"))
    if h is None:
        return None, None
    probs = {"home": h, "draw": d if d is not None else -1, "away": 1 - h - (d or 0.0)}
    best = max(probs, key=probs.get)
    name = {"home": rec.get("home_name"), "away": rec.get("away_name"), "draw": "Draw"}[best]
    return label_for(probs[best]), f"Terminal label for the match pick ({name}, {probs[best]:.0%})"
