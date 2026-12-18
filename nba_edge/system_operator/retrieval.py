"""Retrieval: the Accumulator Builder's own pool, the requested date window in Africa/Accra time, and a trace of every
leg back to the stored prediction record it came from.

The pool is ``accumulator.pool(days)`` exactly as the Accumulator Builder uses it (same rows, same order: highest
probability first, then kick-off). Nothing is added to it, re-scored or re-ordered here. Tracing reads the same
tables the pool reads (``predictions`` for NBA, ``league_predictions`` for football result / double chance), keeps
the latest record per game as the pool does, and checks that the leg still matches it:

  * NBA: the stored record's chance, adjusted for the model's live record by the pool's own function
    (``accumulator._nba_shown_prob``), must give the leg's probability and picked side. Both the adjusted chance
    (what the pool shows) and the raw model chance are returned; neither is changed.
  * football: the leg's probability must be the stored record's home / draw / away chance (or the double-chance sum
    the pool forms from them), and a stored price must be the record's own price for that outcome.

Goals-screener legs have no stored prediction record (they are estimates computed from match data when the screener
runs), so they are never traced and the operator excludes them. Read-only: SELECT statements only.
"""

from __future__ import annotations

import json
import math
from dataclasses import dataclass
from datetime import UTC, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge import accumulator as A
from nba_edge.db import read_sql
from nba_edge.system_operator import constraints as C

TOL = 1e-9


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
    local midnight to the next local midnight, whatever the 5-day default. Otherwise now -> now + days, exactly the
    Accumulator Builder's window."""
    tz = tz or c.timezone
    z = ZoneInfo(tz)
    now = _utc(now)
    if c.scope in ("today", "tomorrow"):
        day = now.astimezone(z).date() + timedelta(days=1 if c.scope == "tomorrow" else 0)
        lo = datetime(day.year, day.month, day.day, tzinfo=z).astimezone(UTC)
        hi = datetime.combine(day + timedelta(days=1), datetime.min.time(), tzinfo=z).astimezone(UTC)
        start = max(lo, now)
        days = max(1, min(C.MAX_DAYS, math.ceil((hi - now).total_seconds() / 86400)))
        label = f"{c.scope} ({day:%a %d %b}, {tz} time)"
        return Window(pd.Timestamp(start), pd.Timestamp(hi), days, label, tz)
    end = now + timedelta(days=c.days)
    return Window(pd.Timestamp(now), pd.Timestamp(end), c.days, f"the next {c.days} day(s) from now", tz)


def load_pool(w: Window, now=None, db_path: Path | None = None, pool_fn=None) -> pd.DataFrame:
    """The existing pool for the window's day count, with ``rank``: each row's 1-based position in the pool's own
    order. ``pool_fn(days)`` may stand in for ``accumulator.pool`` (the page passes its cached copy)."""
    p = pool_fn(w.pool_days) if pool_fn is not None else A.pool(w.pool_days, now=_utc(now), db_path=db_path)
    p = p.reset_index(drop=True).copy()
    p.insert(0, "rank", range(1, len(p) + 1))
    return p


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
    ``confidence``, ``price_source``."""
    out: list[dict] = []
    if legs is None or legs.empty:
        return out
    keys = [(r["key"], *split_key(r["key"])) for r in legs.to_dict("records")]
    nba_ids = sorted({g for _, lg, g, _ in keys if lg == "nba" and g})
    lg_ids = sorted({g for _, lg, g, _ in keys if lg and lg != "nba" and g})
    nba, lgp = {}, {}
    if nba_ids:
        q = ",".join("?" * len(nba_ids))
        p = read_sql(f"SELECT * FROM predictions WHERE game_id IN ({q}) ORDER BY prediction_id", tuple(nba_ids),
                     path=db_path)
        nba = {r["game_id"]: r for r in p.drop_duplicates("game_id", keep="last").to_dict("records")}
    if lg_ids:
        q = ",".join("?" * len(lg_ids))
        p = read_sql(f"SELECT * FROM league_predictions WHERE game_id IN ({q}) ORDER BY prediction_id",
                     tuple(lg_ids), path=db_path)
        lgp = {(r["league"], str(r["game_id"])): r
               for r in p.drop_duplicates(["league", "game_id"], keep="last").to_dict("records")}
    for leg in legs.to_dict("records"):
        lg, gid, code = split_key(leg["key"])
        if leg.get("source") != "model":
            out.append({"ok": False, "reason": "no_record_screener"})
            continue
        out.append(_trace_nba(leg, nba.get(gid), db_path) if lg == "nba" else
                   _trace_league(leg, lgp.get((lg, gid)), code))
    return out


def _common(leg: dict, rec: dict | None, table: str) -> dict | None:
    if rec is None:
        return {"ok": False, "reason": "no_record"}
    if pd.notna(rec.get("settled_at")) and rec.get("settled_at") not in (None, ""):
        return {"ok": False, "reason": "record_settled", "prediction_id": int(rec["prediction_id"])}
    t_rec, t_leg = _ts(rec.get("tipoff_utc")), _ts(leg.get("t"))
    if t_rec is None or t_leg is None or t_rec != t_leg:
        return {"ok": False, "reason": "record_mismatch", "prediction_id": int(rec["prediction_id"]),
                "detail": "kick-off time differs from the stored record"}
    return None


def _trace_nba(leg: dict, rec: dict | None, db_path) -> dict:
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
            "price_source": "best stored pre-tip-off moneyline across bookmakers (stored NBA odds)"}
    if (shown_home >= 0.5) != home:
        return {**base, "ok": False, "reason": "record_mismatch", "detail": "picked side differs from the record"}
    if _num(leg.get("prob")) is None or abs(float(leg["prob"]) - adjusted) > TOL:
        return {**base, "ok": False, "reason": "record_mismatch", "detail": "probability differs from the record"}
    return {**base, "ok": True}


def _trace_league(leg: dict, rec: dict | None, code: str) -> dict:
    bad = _common(leg, rec, "league_predictions")
    if bad:
        return bad
    expect = _side_prob_soccer(rec, code)
    base = {"prediction_id": int(rec["prediction_id"]), "table": "league_predictions",
            "model_version": rec.get("model_version"), "created_at": rec.get("created_at"), "stored_prob": expect,
            "raw_prob": None, "adjusted_prob": None, "confidence": None,
            "price_source": (f"price stored with the prediction ({rec.get('odds_provider') or 'provider not stored'})")}
    if expect is None or _num(leg.get("prob")) is None or abs(float(leg["prob"]) - expect) > TOL:
        return {**base, "ok": False, "reason": "record_mismatch", "detail": "probability differs from the record"}
    price_col = {"home": "ml_home", "draw": "ml_draw", "away": "ml_away"}.get(code)
    leg_price = _num(leg.get("price"))
    if leg_price is not None:
        rec_price = _num(rec.get(price_col)) if price_col else None
        if rec_price is None or abs(rec_price - leg_price) > TOL:
            return {**base, "ok": False, "reason": "record_mismatch", "detail": "price differs from the record"}
    return {**base, "ok": True}
