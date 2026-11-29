"""ESPN public scoreboard for any league in ``LEAGUES``: fixtures, results and (for upcoming games) odds."""

from __future__ import annotations

import time as _time
from datetime import date, timedelta

import requests

from nba_edge.leagues import LEAGUES

BASE = "https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard"
STATUS = {"STATUS_FINAL": "final", "STATUS_SCHEDULED": "scheduled", "STATUS_IN_PROGRESS": "live",
          "STATUS_HALFTIME": "live", "STATUS_END_PERIOD": "live", "STATUS_POSTPONED": "postponed",
          "STATUS_CANCELED": "cancelled", "STATUS_SUSPENDED": "postponed", "STATUS_DELAYED": "scheduled"}


def season_of(league: str, d: date) -> int:
    """Season label = the calendar year the season ends in (2025-26 -> 2026)."""
    return d.year + 1 if d.month >= LEAGUES[league]["season_start_month"] else d.year


def _float(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def _american_to_decimal(x) -> float | None:
    """'+195' -> 2.95, '-238' -> 1.42, 'EVEN' -> 2.0; 'OFF', blanks and junk -> None."""
    if x is None:
        return None
    t = str(x).strip().upper()
    if t in ("EVEN", "EV"):
        return 2.0
    v = _float(t.replace("+", ""))
    if v is None or abs(v) < 100:
        return None
    return round(1 + v / 100 if v > 0 else 1 + 100 / abs(v), 4)


def parse_event(league: str, ev: dict) -> dict | None:
    """One ESPN event -> a flat game row; None when it is not a two-team game."""
    comp = (ev.get("competitions") or [{}])[0]
    teams = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    if set(teams) != {"home", "away"}:
        return None
    h, a = teams["home"], teams["away"]
    st = STATUS.get(((comp.get("status") or ev.get("status") or {}).get("type") or {}).get("name"), "scheduled")
    final = st == "final"
    row = {
        "league": league, "game_id": str(ev["id"]), "tipoff_utc": ev.get("date"),
        "home_id": str(h["team"]["id"]), "home_name": h["team"].get("displayName"),
        "home_abbr": h["team"].get("abbreviation"),
        "away_id": str(a["team"]["id"]), "away_name": a["team"].get("displayName"),
        "away_abbr": a["team"].get("abbreviation"),
        "neutral": int(bool(comp.get("neutralSite"))), "status": st,
        "home_score": _float(h.get("score")) if final else None,
        "away_score": _float(a.get("score")) if final else None,
        "spread_home": None, "total_line": None, "ml_home": None, "ml_away": None, "odds_provider": None,
    }
    odds = (comp.get("odds") or [None])[0]
    if odds:
        row["odds_provider"] = (odds.get("provider") or {}).get("name")
        row["total_line"] = _float(odds.get("overUnder"))
        row["spread_home"] = _float(odds.get("spread"))   # home team's side: -8.5 = home favoured by 8.5
        ml = odds.get("moneyline") or {}
        for side in ("home", "away"):
            m = ml.get(side) or {}
            price = (m.get("close") or {}).get("odds") or (m.get("open") or {}).get("odds")
            if price is None:   # older payload shape
                price = (odds.get(f"{side}TeamOdds") or {}).get("moneyLine")
            row[f"ml_{side}"] = _american_to_decimal(price)
    return row


def fetch_day(league: str, d: date, session: requests.Session | None = None, timeout: int = 30) -> list[dict]:
    cfg = LEAGUES[league]
    params = {"dates": d.strftime("%Y%m%d"), **cfg["espn_params"]}
    s = session or requests
    r = s.get(BASE.format(path=cfg["espn_path"]), params=params, timeout=timeout,
              headers={"User-Agent": "nba-edge-ai/0.4"})
    r.raise_for_status()
    rows = [parse_event(league, ev) for ev in r.json().get("events") or []]
    return [x | {"game_date": d.isoformat(), "season": season_of(league, d)} for x in rows if x]


def fetch_range(league: str, start: date, end: date, pause: float = 0.15, log=print) -> list[dict]:
    """Every game from ``start`` to ``end`` (inclusive), one request per day."""
    out, d = [], start
    with requests.Session() as s:
        while d <= end:
            for attempt in range(3):
                try:
                    out += fetch_day(league, d, s)
                    break
                except requests.RequestException as exc:
                    if attempt == 2:
                        log(f"{league} {d}: failed ({type(exc).__name__})")
                    _time.sleep(1 + attempt)
            d += timedelta(days=1)
            _time.sleep(pause)
    return out
