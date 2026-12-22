"""Live matches: in-game chances from the live score and clock, on free data only.

NBA: the pregame points model (``nba_edge.points``) gives an expected margin and total for the whole game. In play,
the part of the game still to come is assumed to follow the pregame expectation scaled by the time left, with
its spread shrinking with the square root of the time left (the usual random-walk view of a basketball score):

    final margin ~ Normal(current margin + expected margin x share left, sd_margin x sqrt(share left))

Football: the Dixon-Coles ratings (``nba_edge.leagues.dixon_coles``) give expected goals for 90 minutes. The goals
still to come are Poisson with those rates times the share of goals usually scored after the current minute, and
are added to the current score. 1X2 and goal lines settle on 90 minutes, so extra time is not priced.

Live scores come from the free NBA live scoreboard and ESPN's public scoreboard (both already used by the app).
No odds feed, nothing paid, nothing placed: chances are shown for information only.
"""

from __future__ import annotations

import re
from math import erf, sqrt

import numpy as np
import pandas as pd

REG_SECONDS = 4 * 12 * 60       # NBA regulation
QUARTER_SECONDS = 12 * 60
OT_SECONDS = 5 * 60
UNSEEN_SPREAD = 1.04            # NBA margins on unseen games spread ~4% wider than the fit says (14.7 vs 14.2)
SECOND_HALF_SHARE = 0.57        # share of football goals scored after half-time (stored games: about 57%)


def _phi(x: float) -> float:
    return 0.5 * (1 + erf(x / sqrt(2)))


# ---------------------------------------------------------------- NBA
def clock_seconds(clock) -> float | None:
    """'PT05M23.00S', '5:23', '05:23.4' or a number of seconds -> seconds left in the period."""
    if clock is None or (isinstance(clock, float) and np.isnan(clock)):
        return None
    if isinstance(clock, int | float):
        return float(clock)
    s = str(clock).strip()
    m = re.fullmatch(r"PT(?:(\d+)M)?(?:([\d.]+)S)?", s)
    if m:
        return float(m.group(1) or 0) * 60 + float(m.group(2) or 0)
    m = re.fullmatch(r"(\d+):([\d.]+)", s)
    if m:
        return float(m.group(1)) * 60 + float(m.group(2))
    return None


def nba_share_left(period: int, clock_secs: float) -> float:
    """Share of a 48-minute game still to play (overtime counts as its own minutes)."""
    period = max(int(period or 1), 1)
    clock_secs = max(float(clock_secs or 0), 0.0)
    if period <= 4:
        left = (4 - period) * QUARTER_SECONDS + min(clock_secs, QUARTER_SECONDS)
    else:
        left = min(clock_secs, OT_SECONDS)
    return left / REG_SECONDS


def nba_live(pre_margin: float, pre_total: float, sd_margin: float, sd_total: float, home_score: float,
             away_score: float, period: int, clock_secs: float) -> dict:
    """Home win chance, expected final margin and total, and the spread of the total still to come."""
    share = nba_share_left(period, clock_secs)
    diff = float(home_score) - float(away_score)
    exp_margin = diff + pre_margin * share
    sd_m = sd_margin * sqrt(share)
    if sd_m <= 1e-9:
        win = 1.0 if diff > 0 else 0.0 if diff < 0 else 0.5
    else:
        win = _phi(exp_margin / sd_m)
    now_total = float(home_score) + float(away_score)
    return {"share_left": share, "home_win": win, "exp_margin": exp_margin,
            "exp_total": now_total + pre_total * share, "sd_total_left": sd_total * sqrt(share),
            "now_total": now_total}


def over_chance(exp_total: float, sd_left: float, line: float, now_total: float) -> float:
    """Chance the final total ends above ``line``."""
    if now_total > line:
        return 1.0
    if sd_left <= 1e-9:
        return 1.0 if exp_total > line else 0.0
    return 1 - _phi((line - exp_total) / sd_left)


# ---------------------------------------------------------------- football
def football_share_left(minute: float, second_half: float = SECOND_HALF_SHARE, half: int | None = None) -> float:
    """Share of a match's goals usually still to come after ``minute`` (stoppage time counts as the half's end)."""
    first_half = 1 - second_half
    m = max(float(minute or 0), 0.0)
    if half == 1 or (half is None and m < 45):
        return first_half * max(45 - min(m, 45), 0) / 45 + second_half
    return second_half * max(90 - min(max(m, 45), 90), 0) / 45


def football_grid(lh: float, la: float, home_goals: int, away_goals: int, share_left: float,
                  max_more: int = 10) -> np.ndarray:
    """Final-score grid: the current score plus Poisson goals still to come."""
    from nba_edge.leagues.dixon_coles import score_grid
    rest = score_grid(max(lh * share_left, 1e-9), max(la * share_left, 1e-9), 0.0, max_more)
    hg, ag = int(home_goals), int(away_goals)
    n = max(hg, ag) + rest.shape[0]
    out = np.zeros((n, n))
    out[hg:hg + rest.shape[0], ag:ag + rest.shape[1]] = rest
    return out / out.sum()


def football_live(lh: float, la: float, home_goals: int, away_goals: int, minute: float,
                  half: int | None = None, second_half: float = SECOND_HALF_SHARE) -> dict:
    from nba_edge.leagues.dixon_coles import markets
    share = football_share_left(minute, second_half, half)
    m = markets(football_grid(lh, la, home_goals, away_goals, share))
    return {"share_left": share, **{k: m[k] for k in ("home", "draw", "away", "over_1.5", "over_2.5", "over_3.5",
                                                         "btts_yes", "exp_home_goals", "exp_away_goals")}}


def second_half_share(db_path=None, min_games: int = 200) -> float:
    """Share of goals scored after half-time in every stored football game with a half-time score."""
    from nba_edge.db import read_sql
    try:
        d = read_sql("""SELECT h.home_ht, h.away_ht, g.home_score, g.away_score FROM league_halftime h
                        JOIN league_games g ON g.league = h.league AND g.game_id = h.game_id
                        WHERE g.status = 'final'""", path=db_path)
    except Exception:  # noqa: BLE001 - table missing in an old database
        return SECOND_HALF_SHARE
    d = d.dropna()
    total = float((d["home_score"] + d["away_score"]).sum())
    if len(d) < min_games or total <= 0:
        return SECOND_HALF_SHARE
    return float(1 - (d["home_ht"] + d["away_ht"]).sum() / total)


# ---------------------------------------------------------------- live feeds (free)
def parse_nba_scoreboard(sb: dict) -> pd.DataFrame:
    """Games in progress from the NBA live scoreboard (``nba_api.live`` ScoreBoard dict)."""
    rows = []
    for g in (sb.get("scoreboard") or {}).get("games") or []:
        if int(g.get("gameStatus") or 0) != 2:
            continue
        h, a = g.get("homeTeam") or {}, g.get("awayTeam") or {}
        rows.append({"game_id": str(g.get("gameId")), "home_team_id": h.get("teamId"),
                     "away_team_id": a.get("teamId"), "home_team": h.get("teamTricode"),
                     "away_team": a.get("teamTricode"), "home_score": float(h.get("score") or 0),
                     "away_score": float(a.get("score") or 0), "period": int(g.get("period") or 1),
                     "clock_secs": clock_seconds(g.get("gameClock")) or 0.0,
                     "status_text": str(g.get("gameStatusText") or "").strip()})
    return pd.DataFrame(rows)


def fetch_nba(timeout: int = 10) -> pd.DataFrame:
    from nba_api.live.nba.endpoints import scoreboard
    return parse_nba_scoreboard(scoreboard.ScoreBoard(timeout=timeout).get_dict())


def parse_espn_live(league: str, payload: dict) -> pd.DataFrame:
    """Football games in progress from an ESPN scoreboard payload."""
    rows = []
    for ev in payload.get("events") or []:
        comp = (ev.get("competitions") or [{}])[0]
        st = comp.get("status") or ev.get("status") or {}
        typ = st.get("type") or {}
        if typ.get("state") != "in":
            continue
        name = typ.get("name")
        if name in ("STATUS_EXTRA_TIME", "STATUS_SHOOTOUT", "STATUS_END_OF_REGULATION"):
            continue                     # 90-minute markets are already settled
        teams = {c.get("homeAway"): c for c in comp.get("competitors") or []}
        if set(teams) != {"home", "away"}:
            continue
        h, a = teams["home"], teams["away"]
        half = 2 if name == "STATUS_HALFTIME" else int(st.get("period") or 1)
        minute = 45.0 if name == "STATUS_HALFTIME" else float(st.get("clock") or 0) / 60
        rows.append({"league": league, "game_id": str(ev.get("id")), "home_id": str(h["team"]["id"]),
                     "away_id": str(a["team"]["id"]), "home_name": h["team"].get("displayName"),
                     "away_name": a["team"].get("displayName"), "home_goals": int(float(h.get("score") or 0)),
                     "away_goals": int(float(a.get("score") or 0)), "minute": minute, "half": half,
                     "clock_text": st.get("displayClock") or typ.get("shortDetail") or "",
                     "neutral": int(bool(comp.get("neutralSite")))})
    return pd.DataFrame(rows)


def fetch_football(league: str, timeout: int = 10) -> pd.DataFrame:
    import requests

    from nba_edge.leagues import LEAGUES
    from nba_edge.leagues.espn import BASE
    cfg = LEAGUES[league]
    r = requests.get(BASE.format(path=cfg["espn_path"]), params=cfg.get("espn_params") or {}, timeout=timeout,
                     headers={"User-Agent": "nba-edge-ai/0.4"})
    r.raise_for_status()
    return parse_espn_live(league, r.json())


def leagues_in_play(db_path=None, now=None, hours: float = 2.5) -> list[str]:
    """Football leagues with a stored game that kicked off in the last ``hours`` and isn't marked final."""
    from nba_edge.db import read_sql
    from nba_edge.leagues import LEAGUES
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    try:
        g = read_sql("SELECT league, tipoff_utc, status FROM league_games WHERE status != 'final'", path=db_path)
    except Exception:  # noqa: BLE001
        return []
    if g.empty:
        return []
    t = pd.to_datetime(g["tipoff_utc"], utc=True, errors="coerce")
    g = g[(t <= now) & (t >= now - pd.Timedelta(hours=hours))]
    return sorted(x for x in g["league"].unique() if LEAGUES.get(x, {}).get("three_way"))


def nba_in_play(db_path=None, now=None, hours: float = 3.5) -> bool:
    """Is a stored NBA game tipped off in the last ``hours`` and not yet final? (Avoids needless requests.)"""
    from nba_edge.db import read_sql
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    try:
        f = read_sql("SELECT tipoff_utc, status FROM fixtures WHERE status != 'final'", path=db_path)
    except Exception:  # noqa: BLE001
        return False
    if f.empty:
        return False
    t = pd.to_datetime(f["tipoff_utc"], utc=True, errors="coerce")
    return bool(((t <= now) & (t >= now - pd.Timedelta(hours=hours))).any())


# ---------------------------------------------------------------- putting it together
def nba_table(live: pd.DataFrame, fit) -> pd.DataFrame:
    """One row per live NBA game with the in-game chances (``fit`` is a ``points.PointsFit``)."""
    rows = []
    for r in live.itertuples():
        known = fit is not None and fit.known(r.home_team_id) and fit.known(r.away_team_id)
        base = {"game_id": r.game_id, "Game": f"{r.away_team} @ {r.home_team}",
                "Score": f"{int(r.away_score)}-{int(r.home_score)}", "Clock": r.status_text}
        if not known:
            rows.append(base | {"Home win": None, "Expected final": "-", "Expected total": None,
                                "sd_total_left": None, "now_total": r.home_score + r.away_score})
            continue
        hp, ap = fit.predict(r.home_team_id, r.away_team_id)
        x = nba_live(hp - ap, hp + ap, fit.sd_margin * UNSEEN_SPREAD, fit.sd_total * UNSEEN_SPREAD, r.home_score, r.away_score, r.period,
                     r.clock_secs)
        fh = (x["exp_total"] + x["exp_margin"]) / 2
        fa = x["exp_total"] - fh
        rows.append(base | {"Home win": x["home_win"], "Expected final": f"{fa:.0f}-{fh:.0f}",
                            "Expected total": x["exp_total"], "sd_total_left": x["sd_total_left"],
                            "now_total": x["now_total"]})
    return pd.DataFrame(rows)


def football_table(live: pd.DataFrame, fits: dict, second_half: float = SECOND_HALF_SHARE) -> pd.DataFrame:
    """One row per live football game; ``fits`` maps league -> Dixon-Coles fit (or None)."""
    from nba_edge import sportybet_names as N
    rows = []
    for r in live.itertuples():
        f = fits.get(r.league)
        base = {"League": N.competition(r.league),            # team and league names as on SportyBet
                "Game": f"{N.team(r.league, r.home_name)} vs {N.team(r.league, r.away_name)}",
                "Score": f"{r.home_goals}-{r.away_goals}",
                "Minute": r.clock_text}
        if f is None or not (f.known(r.home_id) and f.known(r.away_id)):
            rows.append(base | dict.fromkeys(("Home", "Draw", "Away", "Over 2.5", "Both score")))
            continue
        lh, la = f.rates(r.home_id, r.away_id, int(r.neutral or 0))
        x = football_live(lh, la, r.home_goals, r.away_goals, r.minute, r.half, second_half)
        rows.append(base | {"Home": x["home"], "Draw": x["draw"], "Away": x["away"], "Over 2.5": x["over_2.5"],
                            "Both score": x["btts_yes"]})
    return pd.DataFrame(rows)
