"""ESPN public scoreboard for any league in ``LEAGUES``: fixtures, results and (for upcoming games) odds."""

from __future__ import annotations

import time as _time
from datetime import date, datetime, timedelta

import requests

from nba_edge.leagues import LEAGUES

BASE = "https://site.api.espn.com/apis/site/v2/sports/{path}/scoreboard"
STATUS = {"STATUS_FINAL": "final", "STATUS_SCHEDULED": "scheduled", "STATUS_IN_PROGRESS": "live",
          "STATUS_HALFTIME": "live", "STATUS_END_PERIOD": "live", "STATUS_POSTPONED": "postponed",
          "STATUS_CANCELED": "cancelled", "STATUS_SUSPENDED": "postponed", "STATUS_DELAYED": "scheduled",
          # soccer
          "STATUS_FULL_TIME": "final", "STATUS_FIRST_HALF": "live", "STATUS_SECOND_HALF": "live",
          "STATUS_EXTRA_TIME": "live", "STATUS_SHOOTOUT": "live", "STATUS_ABANDONED": "cancelled",
          "STATUS_FORFEIT": "cancelled",
          # decided after extra time / penalties: 1X2 markets settle on 90 minutes, so these are kept apart
          "STATUS_FINAL_AET": "final_et", "STATUS_FINAL_PEN": "final_et"}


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
        "spread_home": None, "total_line": None, "ml_home": None, "ml_away": None, "ml_draw": None,
        "odds_provider": None, "total_over": None, "total_under": None,
        "time_tbd": comp.get("timeValid") is False,   # the day is known, the time is ESPN's stand-in (not stored)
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
        d = ml.get("draw") or {}
        draw = ((d.get("close") or {}).get("odds") or (d.get("open") or {}).get("odds")
                or (odds.get("drawOdds") or {}).get("moneyLine"))
        row["ml_draw"] = _american_to_decimal(draw)   # soccer three-way moneyline
        tot = odds.get("total") or {}
        for side in ("over", "under"):   # prices at the main total line (overUnder)
            s = tot.get(side) or {}
            row[f"total_{side}"] = _american_to_decimal((s.get("close") or {}).get("odds") or (s.get("open") or {}).get("odds"))
        # the feed's own opening prices (kept beside the row for the odds history; not stored in league_games)
        for side in ("home", "away", "draw"):
            row[f"open_ml_{side}"] = _american_to_decimal(((ml.get(side) or {}).get("open") or {}).get("odds"))
        for side in ("over", "under"):
            row[f"open_total_{side}"] = _american_to_decimal(((tot.get(side) or {}).get("open") or {}).get("odds"))
        row["open_total_line"] = _open_total_line(tot)
    return row


def _open_total_line(tot: dict):
    line = ((tot.get("over") or {}).get("open") or {}).get("line")
    try:
        return float(str(line).lstrip("ouOU")) if line not in (None, "") else None
    except ValueError:
        return None


def fetch_month(league: str, year: int, month: int, session: requests.Session | None = None,
                timeout: int = 60) -> list[dict]:
    """Every game in a calendar month in one request (leagues with ``month_queries``, e.g. soccer)."""
    from zoneinfo import ZoneInfo
    cfg = LEAGUES[league]
    s = session or requests
    r = s.get(BASE.format(path=cfg["espn_path"]), params={"dates": f"{year}{month:02d}", "limit": "500"},
              timeout=timeout, headers={"User-Agent": "nba-edge-ai/0.4"})
    r.raise_for_status()
    out = []
    for ev in r.json().get("events") or []:
        row = parse_event(league, ev)
        if row and row["tipoff_utc"]:
            d = datetime.fromisoformat(str(row["tipoff_utc"]).replace("Z", "+00:00")).astimezone(
                ZoneInfo("America/New_York")).date()
            out.append(row | {"game_date": d.isoformat(), "season": season_of(league, d)})
    return out


def fetch_day(league: str, d: date, session: requests.Session | None = None, timeout: int = 30) -> list[dict]:
    cfg = LEAGUES[league]
    params = {"dates": d.strftime("%Y%m%d"), **cfg["espn_params"]}
    s = session or requests
    r = s.get(BASE.format(path=cfg["espn_path"]), params=params, timeout=timeout,
              headers={"User-Agent": "nba-edge-ai/0.4"})
    r.raise_for_status()
    out = []
    types = cfg.get("season_types")
    for ev in r.json().get("events") or []:
        if types and (ev.get("season") or {}).get("type") not in types:
            continue   # e.g. NFL preseason
        if {c.get("team", {}).get("abbreviation") for c in (ev.get("competitions") or [{}])[0].get("competitors") or []} \
                & {"AFC", "NFC"}:
            continue   # all-star game (Pro Bowl)
        row = parse_event(league, ev)
        if row:
            out.append(row | probable_goalies(ev) | {"game_date": d.isoformat(), "season": season_of(league, d)})
    return out


def fetch_range(league: str, start: date, end: date, pause: float = 0.15, log=print) -> list[dict]:
    """Every game from ``start`` to ``end`` (inclusive): one request per day, or per month for leagues with
    ``month_queries`` (only used for spans of more than two weeks: backfills and the fixtures of the next month)."""
    if LEAGUES[league].get("month_queries") and (end - start).days > 14:
        out, (y, m) = [], (start.year, start.month)
        with requests.Session() as s:
            while (y, m) <= (end.year, end.month):
                for attempt in range(3):
                    try:
                        out += [r for r in fetch_month(league, y, m, s) if start.isoformat() <= r["game_date"]
                                <= end.isoformat()]
                        break
                    except requests.RequestException as exc:
                        if attempt == 2:
                            log(f"{league} {y}-{m:02d}: failed ({type(exc).__name__})")
                        _time.sleep(1 + attempt)
                y, m = (y + 1, 1) if m == 12 else (y, m + 1)
                _time.sleep(pause)
        return out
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


SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/{path}/summary"


def _int(x):
    v = _float(x)
    return None if v is None else int(v)


def parse_hockey_summary(game_id: str, d: dict) -> dict | None:
    """Shots, shootout goals and the main goalie (most time on ice) per side from an NHL game summary."""
    box = d.get("boxscore") or {}
    sides = {}
    comps = ((d.get("header") or {}).get("competitions") or [{}])[0].get("competitors") or []
    side_of = {str(c.get("team", {}).get("id")): c.get("homeAway") for c in comps}
    for t in box.get("teams") or []:
        side = side_of.get(str(t["team"]["id"]))
        if side:
            st = {x.get("name"): x.get("displayValue") for x in t.get("statistics") or []}
            sides[side] = {"shots": _int(st.get("shotsTotal")), "so": _int(st.get("shootoutGoals")) or 0}
    for team in box.get("players") or []:
        side = side_of.get(str(team["team"]["id"]))
        if not side or side not in sides:
            continue
        for grp in team.get("statistics") or []:
            if grp.get("name") != "goalies":
                continue
            lab = grp.get("labels") or []
            best = None
            for a in grp.get("athletes") or []:
                s = dict(zip(lab, a.get("stats") or []))
                mins = sum(float(x) * m for x, m in zip(str(s.get("TOI", "0:00")).split(":"), (60, 1))) / 60 \
                    if ":" in str(s.get("TOI", "")) else 0.0
                if best is None or mins > best[0]:
                    best = (mins, str(a["athlete"]["id"]), a["athlete"].get("displayName"), _int(s.get("SA")),
                            _int(s.get("GA")))
            if best:
                sides[side] |= {"goalie_id": best[1], "goalie": best[2], "goalie_sa": best[3], "goalie_ga": best[4]}
    if set(sides) != {"home", "away"}:
        return None
    row = {"game_id": str(game_id)}
    for side in ("home", "away"):
        for k in ("shots", "so", "goalie_id", "goalie", "goalie_sa", "goalie_ga"):
            row[f"{side}_{k}"] = sides[side].get(k)
    return row


def fetch_summary(league: str, game_id: str, session: requests.Session | None = None, timeout: int = 30) -> dict:
    s = session or requests
    r = s.get(SUMMARY.format(path=LEAGUES[league]["espn_path"]), params={"event": game_id}, timeout=timeout,
              headers={"User-Agent": "nba-edge-ai/0.4"})
    r.raise_for_status()
    return r.json()


def parse_halftime(d: dict) -> tuple[float, float] | None:
    """(home, away) first-half goals from a soccer game summary (linescores[0] of each side)."""
    comps = ((d.get("header") or {}).get("competitions") or [{}])[0].get("competitors") or []
    out = {}
    for c in comps:
        ls = c.get("linescores") or []
        if not ls:
            return None
        out[c.get("homeAway")] = _float(ls[0].get("displayValue", ls[0].get("value")))
    if set(out) != {"home", "away"} or None in out.values():
        return None
    return out["home"], out["away"]


def probable_goalies(ev: dict) -> dict:
    """{"home_goalie_id", "home_goalie", "away_goalie_id", "away_goalie"} from scoreboard probables (hockey)."""
    out = {}
    for c in ((ev.get("competitions") or [{}])[0].get("competitors") or []):
        for pr in c.get("probables") or []:
            if pr.get("name") == "probableStartingGoalie" and pr.get("athlete"):
                out[f"{c.get('homeAway')}_goalie_id"] = str(pr["athlete"].get("id"))
                out[f"{c.get('homeAway')}_goalie"] = pr["athlete"].get("displayName")
    return out
