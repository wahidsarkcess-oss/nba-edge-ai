"""Corners, cards, shots, goal minutes and players of football matches: stored after a match, and what to expect before one.

After a match   ``save`` keeps the facts of its summary (``match_facts``). The football update asks for that summary anyway to know the half-time
                score (``daily.fetch_halftime``), so new matches need no extra request; ``missing`` lists earlier ones, which are added a few
                at a time until every league has the last ``DAYS`` days.
Before a match  ``predict`` works out the numbers behind ``stats_markets`` for every match that has a result prediction, once, and stores them
                with their date. They are never changed afterwards.
"""

from __future__ import annotations

import json
import os
import zlib
from collections.abc import Iterable
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import match_facts as A
from nba_edge import stats_model as M
from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.leagues import SOCCER, model

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
VERSION = "match-stats-v1"
DAYS = 400                 # matches older than this don't count for the ratings
OLDER_PER_CYCLE = 40       # earlier matches that one update adds per league
TEAM_GAMES = 5             # a team needs this many matches with known numbers
SEEN, SURE = 20, 0.9       # a kind of number is offered in a league where it was complete in 90% of its last matches (at least 20)
LAST = 40
OFFSIDES = 0.75            # one match in twenty has no offside at all, which looks the same as not counted
NEEDS = {"times": (), "feet": (), "players": (), "offsides": (), "corner_order": ("corners",), "cards": ("bookings", "yellow", "red")}   # else: itself


# ---------------------------------------------------------------- after a match
def pack(facts: dict) -> bytes:
    return zlib.compress(json.dumps(facts, separators=(",", ":"), ensure_ascii=False).encode())


def unpack(blob) -> dict:
    return json.loads(zlib.decompress(blob))


def save(league: str, summaries: dict[str, dict], db_path: Path | None = None) -> int:
    """Keep the facts of these match summaries, {game id: summary}. One that says nothing is kept as empty, so it is not asked for again."""
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    rows = []
    for i, s in summaries.items():
        if s:
            f = A.small(s) or {}
            rows.append((league, i, pack(f), json.dumps(counted(f)), stamp))
    if rows:
        with get_connection(db_path) as conn:
            conn.executemany("INSERT OR REPLACE INTO match_facts VALUES (?,?,?,?,?)", rows)
    return len(rows)


def missing(league: str, db_path: Path | None = None, limit: int = OLDER_PER_CYCLE, now: datetime | None = None) -> list[str]:
    """Finished matches of the last ``DAYS`` days without stored facts, the newest first."""
    since = ((now or datetime.now(UTC)) - timedelta(days=DAYS)).date().isoformat()
    return read_sql("""SELECT g.game_id FROM league_games g LEFT JOIN match_facts f ON f.league = g.league AND f.game_id = g.game_id
                       WHERE g.league = ? AND g.status = 'final' AND g.game_date >= ? AND f.game_id IS NULL
                       ORDER BY g.game_date DESC, g.game_id DESC LIMIT ?""", (league, since, limit), path=db_path)["game_id"].tolist()


_GAME = "g.league, g.game_id, g.game_date, g.season, g.home_id, g.away_id, g.neutral, g.home_score, g.away_score, f.facts"


def _read(where: str, params: tuple, db_path: Path | None) -> list[dict]:
    r = read_sql(f"SELECT {_GAME} FROM match_facts f JOIN league_games g ON g.league = f.league AND g.game_id = f.game_id WHERE g.status = 'final' AND "
                 f"g.home_score IS NOT NULL AND {where} ORDER BY g.game_date, g.game_id", params, path=db_path)
    return [x | {"facts": unpack(x["facts"])} for x in r.to_dict("records")]


def facts_of(games: Iterable[tuple[str, str]], db_path: Path | None = None) -> dict[tuple[str, str], dict]:
    """{(league, game id): facts} of these matches, as far as they are stored."""
    ids = sorted({i for _, i in games})
    if not ids:
        return {}
    r = read_sql(f"SELECT league, game_id, facts FROM match_facts WHERE game_id IN ({','.join('?' * len(ids))})", tuple(ids), path=db_path)
    return {(x.league, x.game_id): unpack(x.facts) for x in r.itertuples(index=False)}


# ---------------------------------------------------------------- before a match
def counted(facts: dict) -> dict[str, tuple[int, int] | None]:
    return {k: A.count(facts, k) for k in M.COUNTED}


def frame(games: list[dict]) -> pd.DataFrame:
    """The counts of these matches (``counts`` or else ``facts``) as columns h_corners, a_corners and so on; unknown ones are missing."""
    rows = []
    for g in games:
        n = {k: v or (np.nan, np.nan) for k, v in (json.loads(g["counts"]) if g.get("counts") else counted(g["facts"])).items()}
        rows.append({k: g[k] for k in ("league", "season", "home_id", "away_id", "neutral")} | {"date": pd.Timestamp(g["game_date"]), "status": "final"}
                    | {f"h_{k}": v[0] for k, v in n.items()} | {f"a_{k}": v[1] for k, v in n.items()})
    d = pd.DataFrame(rows)
    return d.assign(neutral=d["neutral"].fillna(0)) if rows else d


class Teams:
    """The ratings of a league's teams before one day, for every kind of count."""

    def __init__(self, d: pd.DataFrame, day: pd.Timestamp, season: int, levels: M.Levels, league: str):
        d = d[(d["date"] < day) & (d["date"] >= day - pd.Timedelta(days=DAYS))] if len(d) else d
        self.fits, self.usual, self.games, self.levels, self.league = {}, {}, {}, levels, league
        for k in M.COUNTED:
            p = d.dropna(subset=[f"h_{k}"]) if len(d) else d
            if len(p) < M.LEAGUE_GAMES:
                continue
            self.usual[k] = float(p[f"h_{k}"].mean()), float(p[f"a_{k}"].mean())
            self.games[k] = pd.concat([p["home_id"], p["away_id"]]).value_counts().to_dict()
            self.fits[k] = model.fit(p, day, season, M.RATINGS.get(k, M.RATING), (f"h_{k}", f"a_{k}"))

    def expect(self, home: str, away: str, neutral: int, home_goals: float, away_goals: float) -> dict[str, list[float]]:
        """{kind: [home, away]} for the kinds that both teams have enough matches of."""
        out = {}
        for k, (lh, la) in self.usual.items():
            if min(self.games[k].get(home, 0), self.games[k].get(away, 0)) < TEAM_GAMES or not self.fits.get(k):
                continue
            x = self.fits[k].predict(home, away, neutral, M.RATING)
            now = self.levels.team(k, self.league)
            out[k] = [v * now for v in M.expected(k, x["pred_home_pts"], x["pred_away_pts"], lh, la, home_goals, away_goals)]
        return out


def checked(games: list[dict]) -> list[str]:
    """Which kinds of results the last matches of a league had complete, so that a pick can be graded."""
    late = games[-LAST:]
    if len(late) < SEEN:
        return []
    from nba_edge.stats_markets import After
    a = [After(g["facts"], g["home_score"], g["away_score"]) for g in late]
    known = {"times": lambda x: x.goals is not None, "feet": lambda x: x.goals is not None and all(z[5] or z[3] == "GO" for z in x.goals),
             "corners": lambda x: x.count("corners") is not None, "corner_order": lambda x: x.corners is not None,
             "cards": lambda x: x.cards is not None, "shots": lambda x: x.count("shots") is not None, "sot": lambda x: x.count("sot") is not None,
             "penalties": lambda x: x.penalties is not None, "players": lambda x: bool(x.players) and x.count("shots") is not None}
    out = [k for k, f in known.items() if np.mean([bool(f(x)) for x in a]) >= SURE]
    if "players" in out and np.mean([x.count("offsides") is not None for x in a]) >= OFFSIDES:
        out.append("offsides")
    return out


def did(game: dict) -> dict[str, tuple[dict, list]]:
    """{"home": (rows of the team's players, goals of the match), "away": ...} of a finished match with player numbers, else empty."""
    rows = A.players(game["facts"])
    if not rows or A.count(game["facts"], "shots") is None:
        return {}
    goals = A.goals(game["facts"], game["home_score"], game["away_score"]) or []
    if A.count(game["facts"], "offsides") is None:
        rows = {i: M.without_offsides(p) for i, p in rows.items()}
    return {side: ({i: p for i, p in rows.items() if p[2] == side}, goals) for side in A.SIDES}


def squad(team: str, before: str, db_path: Path | None = None) -> list[tuple[dict, list]]:
    """``did`` of the team in its last matches of any competition, the oldest first."""
    r = read_sql(f"SELECT {_GAME} FROM league_games g JOIN match_facts f ON f.league = g.league AND f.game_id = g.game_id WHERE g.status = 'final' AND "
                 "g.home_score IS NOT NULL AND (g.home_id = ? OR g.away_id = ?) AND g.game_date < ? ORDER BY g.game_date DESC, g.game_id DESC LIMIT ?",
                 (team, team, before, M.KEEP + 10), path=db_path)
    out = [x for g in r.to_dict("records") if (x := did(g | {"facts": unpack(g["facts"])}).get("home" if g["home_id"] == team else "away"))]
    return out[:M.KEEP][::-1]


def people(history: list[tuple[dict, list]], side: str, goals_for: float, goals_against: float, levels: M.Levels) -> list[dict]:
    """The regular starters of one team with what to expect from each after a start."""
    out = []
    for i, rows in M.regular([x for x, _ in history]).items():
        where = M.position(rows)
        out.append({"id": i, "name": rows[-1][1] or "Unknown", "side": side, "pos": where}
                   | {k: round(v, 4) for k, v in (M.player(rows, where, goals_for, goals_against, levels) | M.scored_with((g for _, g in history), i, where)).items()})
    return out


def penalty_rates(games: list[dict]) -> list[float]:
    """[penalties awarded, penalties scored] per match in a league, pulled towards what is usual everywhere."""
    seen = [x for g in games if (x := A.penalties(g["facts"], g["home_score"], g["away_score"]))]
    return M.penalties(seen)


def numbers(teams: Teams, can: list[str], penalties: list[float], home: str, away: str, neutral: int, home_goals: float, away_goals: float,
            squads: dict[str, list], more_goals: float = 1.0) -> dict:
    """The numbers behind ``stats_markets`` for one match. ``squads``: {"home": ``squad`` of the home team, "away": ...}. ``more_goals``: see
    ``goals_level``."""
    goals = max(float(home_goals), M.FEW_GOALS), max(float(away_goals), M.FEW_GOALS)
    x: dict = {k: [round(v, 4) for v in n] for k, n in teams.expect(home, away, neutral, *goals).items()}
    x["more_goals"] = round(more_goals, 4)
    if "penalties" in can:
        x["penalties"] = [round(v, 4) for v in penalties]
    x["checked"] = [k for k in can if all(n in x for n in NEEDS.get(k, (k,)))]
    if "players" in can:
        x["players"] = [p for side, own, other in (("home", *goals), ("away", *goals[::-1])) for p in people(squads[side], side, own, other, teams.levels)]
    return x


def recent(before: str, db_path: Path | None = None) -> pd.DataFrame:
    """``frame`` of the stored matches of every league in the ``DAYS`` days before a day."""
    since = (pd.Timestamp(before) - pd.Timedelta(days=DAYS)).date().isoformat()
    r = read_sql("SELECT g.league, g.game_date, g.season, g.home_id, g.away_id, g.neutral, f.counts FROM match_facts f JOIN league_games g ON g.league = f.league "
                 "AND g.game_id = f.game_id WHERE g.status = 'final' AND g.game_date >= ? AND g.game_date < ?", (since, before), path=db_path)
    return frame(r.to_dict("records"))


def goals_level(scored: float, expected: float) -> float:
    """How many goals fell lately for every one that the result predictions expected, in all leagues together. The goal times use it, because
    the predictions follow a change of the whole game slowly."""
    return min(max(scored / expected, 0.85), 1.15) if expected > 500 else 1.0


def _goals_level(before: str, db_path: Path | None) -> float:
    since = (pd.Timestamp(before) - pd.Timedelta(days=M.LATELY_DAYS)).date().isoformat()
    r = read_sql("SELECT SUM(home_score + away_score) scored, SUM(pred_home_pts + pred_away_pts) expected FROM league_predictions WHERE settled_at IS NOT NULL "
                 f"AND game_date >= ? AND game_date < ? AND league IN ({','.join('?' * len(SOCCER))})", (since, before, *SOCCER), path=db_path)
    scored, expected = r.iloc[0].fillna(0)
    return goals_level(float(scored), float(expected))


def predict(league: str, db_path: Path | None = None, now: datetime | None = None) -> int:
    """Store the numbers for every upcoming match with a result prediction that has none yet. Returns how many were stored."""
    init_db(db_path)
    now = now or datetime.now(UTC)
    todo = read_sql("""SELECT p.game_id, p.pred_home_pts, p.pred_away_pts, g.game_date, g.season, g.home_id, g.away_id, g.neutral
                       FROM league_predictions p JOIN league_games g ON g.league = p.league AND g.game_id = p.game_id
                       WHERE p.league = ? AND g.status = 'scheduled' AND g.tipoff_utc > ? AND p.pred_home_pts IS NOT NULL
                         AND NOT EXISTS (SELECT 1 FROM match_stats_predictions s WHERE s.league = p.league AND s.game_id = p.game_id)
                       ORDER BY p.prediction_id""", (league, now.strftime("%Y-%m-%dT%H:%M")), path=db_path)
    todo = todo.drop_duplicates("game_id", keep="last")
    if todo.empty:
        return 0
    since = (now - timedelta(days=DAYS + 5)).date().isoformat()
    games = _read("g.league = ? AND g.game_date >= ?", (league, since), db_path)
    can = checked(games)
    if not can:                                                           # not enough stored yet: asked again at the next update
        return 0
    d, rows, stamp = frame(games), [], now.isoformat(timespec="seconds")
    penalties = penalty_rates(games)
    for (day, season), some in todo.groupby(["game_date", "season"]):
        teams = Teams(d, pd.Timestamp(day), int(season), M.Levels(recent(day, db_path), pd.Timestamp(day)), league)
        more = _goals_level(day, db_path)
        for r in some.itertuples():
            x = numbers(teams, can, penalties, r.home_id, r.away_id, int(r.neutral or 0), r.pred_home_pts, r.pred_away_pts,
                        {side: squad(team, day, db_path) if "players" in can else [] for side, team in (("home", r.home_id), ("away", r.away_id))}, more)
            rows.append((league, r.game_id, stamp, VERSION, json.dumps(x, separators=(",", ":"), ensure_ascii=False)))
    with get_connection(db_path) as conn:
        return conn.executemany("INSERT OR IGNORE INTO match_stats_predictions VALUES (?,?,?,?,?)", rows).rowcount


def saved(match_keys: Iterable[str], db_path: Path | None = None) -> dict[str, dict]:
    """{match key: the stored numbers} of these matches."""
    ids = sorted({k.partition(":")[2] for k in match_keys})
    if not ids:
        return {}
    try:
        r = read_sql(f"SELECT league, game_id, numbers FROM match_stats_predictions WHERE game_id IN ({','.join('?' * len(ids))})", tuple(ids), path=db_path)
    except Exception:  # noqa: BLE001 - a database without the table has none of these markets
        return {}
    return {f"{x.league}:{x.game_id}": json.loads(x.numbers) for x in r.itertuples(index=False)}
