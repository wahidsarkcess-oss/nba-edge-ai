"""Saved slips followed live: the score of every leg now, and whether the leg is winning.

Read-only. The slips are the saved accumulators and mixed SportyBet slips, graded as on their own pages from the stored
final scores. A leg whose game has kicked off and has no stored result yet gets its score from ESPN's free scoreboard, one
request per competition and day (the app reads the same boards for its fixtures and results). Nothing is predicted, saved,
changed or sent here, and nothing talks to SportyBet.

How a leg is judged
  game over  the app's own grading rules (``accumulator._leg_status``) on the board's final score. Football picks count
             the score after 90 minutes. After extra time that score is counted from the board's list of goals; when the
             list is incomplete, the leg gets no result here.
  in play    "won" or "lost" once nothing later in the game can change it (Over 1.5 with two goals, Under 3.5 with four);
             else "winning" when it would win with the score as it is, and "behind" when it would not. An Over/Under on
             points is judged by the pace: the points so far, if the rest of regulation went on like that. In tennis the sets
             count, and the games of the set that is being played when the sets are level.
"""

from __future__ import annotations

import math
import os
import re
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge import accumulator as A
from nba_edge import more_football as F
from nba_edge import mixed_slip as M
from nba_edge import sportybet_names as N
from nba_edge.leagues import LEAGUES, TENNIS, tennis
from nba_edge.leagues.espn import BASE, STATUS

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
ET = ZoneInfo("America/New_York")
WON, WINNING, BEHIND, LOST, VOID, WAITING, UNKNOWN = "won", "winning", "behind", "lost", "void", "waiting", "unknown"
AFTERWARDS = "checked after the match, once its corners, cards, shots and scorers are in"
LABEL = {WON: "Won", WINNING: "Winning", BEHIND: "Not yet", LOST: "Lost", VOID: "Void", WAITING: "Not started",
         UNKNOWN: "Waiting"}
NBA_PATH = "basketball/nba"
CLOCKS = {"nba": (4, 12), "ncaab": (2, 20), "nfl": (4, 15), "nhl": (3, 20)}      # periods of regulation, minutes in each
EARLY = pd.Timedelta(minutes=10)      # a board is asked from this long before the kick-off...
LATEST = pd.Timedelta(days=3)         # ...until this long after it; later only a stored result counts
SHOWN_AFTER = pd.Timedelta(hours=24)  # a settled slip stays on the page this long after the game that decided it kicked off
OPEN_AFTER = pd.Timedelta(days=7)     # and one without a result this long after its last kick-off
PACE_FROM = 0.1                       # the pace of a basketball game means nothing before a tenth of it is played
OFF = {"postponed": "postponed", "cancelled": "called off", "final_et": "went to extra time, SportyBet counts 90 minutes",
       **{k: f"{tennis.OFF[k]}, SportyBet has its own rule for it" for k in ("retired", "defaulted")},
       "walkover": tennis.OFF["walkover"]}


# ---------------------------------------------------------------- the slips
def _when(t) -> pd.Timestamp | None:
    ts = pd.to_datetime(t, utc=True, errors="coerce")
    return None if pd.isna(ts) else ts


def saved(db_path: Path | None = None) -> tuple[list[dict], list[str]]:
    """Every saved slip, graded from the stored final scores, and what could not be read."""
    from nba_edge import mixed_slip_store as S
    out, errors = [], []
    try:
        out += [{"title": s["name"], "odds": s.get("price"), **s} for s in A.grade(A.load_slips(), db_path)]
    except Exception as exc:  # noqa: BLE001 - storage not configured (local run) or unreachable
        errors.append(f"Saved accumulators can't be read right now ({type(exc).__name__}: {exc}).")
    try:
        mixed = [r for r in S.load() if not r.get("removed_at")]
        out += [{"title": f"Booking code {s['booking_code']}", "odds": s.get("sportybet_odds"), **s}
                for s in M.settle(mixed, db_path)]
    except Exception as exc:  # noqa: BLE001 - as above
        errors.append(f"Saved SportyBet slips can't be read right now ({type(exc).__name__}: {exc}).")
    return out, errors


def _game_of(leg: dict) -> tuple[str, str]:
    league, game_id = str(leg["key"]).split(":")[:2]
    return league, game_id


def stored_games(slips: list[dict], db_path: Path | None = None) -> dict[tuple[str, str], dict]:
    """The stored fixture of every leg: {(league, game id): start, status, score and, for the NBA, the team codes}."""
    from nba_edge.db import read_sql
    ids = {_game_of(leg) for s in slips for leg in s["legs"]}
    out = {}
    for nba in (True, False):
        some = sorted({g for lg, g in ids if (lg == "nba") == nba})
        if not some:
            continue
        table, more = ("fixtures", "home_team, away_team") if nba else ("league_games", "league")
        df = read_sql(f"SELECT game_id, tipoff_utc, status, home_score, away_score, {more} FROM {table} "
                      f"WHERE game_id IN ({','.join('?' * len(some))})", tuple(some), path=db_path)
        for r in df.to_dict("records"):
            key = (r.get("league") or "nba", str(r["game_id"]))
            if key in ids:
                out[key] = {**r, "start": _when(r["tipoff_utc"])}
    return out


def start_of(leg: dict, games: dict) -> pd.Timestamp | None:
    """The kick-off: the stored fixture's, which follows a match that is moved, else the one saved with the leg."""
    return (games.get(_game_of(leg)) or {}).get("start") or _when(leg.get("t"))


def _end(legs: list[tuple[str, pd.Timestamp | None]]) -> pd.Timestamp | None:
    """The kick-off that decides a slip, from (state, kick-off) of its legs: the first lost leg's, else the last one."""
    lost = [t for state, t in legs if state == LOST and t is not None]
    return min(lost) if lost else max((t for _, t in legs if t is not None), default=None)


def current(slips: list[dict], games: dict, now: pd.Timestamp) -> list[dict]:
    """The slips worth following: the open ones, and for a day those that were just decided."""
    out = []
    for s in slips:
        end = _end([(leg.get("status"), start_of(leg, games)) for leg in s["legs"]])
        if end is not None and end >= now - (OPEN_AFTER if s.get("status") == "pending" else SHOWN_AFTER):
            out.append(s)
    return out


# ---------------------------------------------------------------- the boards
def wanted(slips: list[dict], games: dict, now: pd.Timestamp) -> list[tuple[str, str]]:
    """The boards to ask, as (league, day): one for every game that has started and has no stored result."""
    out = set()
    for s in slips:
        for leg in s["legs"]:
            league, start = _game_of(leg)[0], start_of(leg, games)
            if (leg.get("status", "pending") == "pending" and (league == "nba" or league in LEAGUES) and start is not None
                    and start - EARLY <= now <= start + LATEST):
                out.add((league, start.tz_convert(ET).strftime("%Y%m%d")))       # ESPN counts days as in New York
    return sorted(out)


def _number(x) -> float:
    try:
        return float(x or 0)
    except (TypeError, ValueError):
        return 0.0


def _football(comp: dict, st: dict, name: str, live: bool, game: dict) -> dict:
    """The clock, the score after 90 minutes and the goals of the first half (None: the feed does not say)."""
    period = int(st.get("period") or 1)
    extra = period > 2 or name in ("STATUS_EXTRA_TIME", "STATUS_SHOOTOUT", "STATUS_FINAL_AET", "STATUS_FINAL_PEN",
                                   "STATUS_END_OF_REGULATION", "STATUS_HALFTIME_ET", "STATUS_END_OF_EXTRATIME")
    goals = [(str((g.get("team") or {}).get("id")), _number((g.get("clock") or {}).get("value")))
             for g in comp.get("details") or [] if g.get("scoringPlay") and not g.get("shootout")]
    total = game["home"] + game["away"]
    listed = len(goals) == total                 # stoppage time counts as the 45th or the 90th minute in the feed
    ids = {c.get("homeAway"): str((c.get("team") or {}).get("id")) for c in comp.get("competitors") or []}
    after_90 = {side: float(sum(team == i and at <= 90 * 60 for team, at in goals)) for side, i in ids.items()}
    halves = {side: float(sum(team == i and at <= 45 * 60 for team, at in goals)) for side, i in ids.items()}
    by_side = ((game["home"], game["away"]) if live and (period == 1 or name == "STATUS_HALFTIME") else (0.0, 0.0) if total == 0 else
               (halves["home"], halves["away"]) if listed else None)
    first = (total if live and (period == 1 or name == "STATUS_HALFTIME") else 0.0 if total == 0 else
             float(sum(at <= 45 * 60 for _, at in goals)) if listed else None)
    clock = (("penalties" if name in ("STATUS_SHOOTOUT", "STATUS_FINAL_PEN") else "extra time") if extra else
             "half-time" if name == "STATUS_HALFTIME" else str(st.get("displayClock") or "in play") if live else "full time")
    return {"clock": clock, "extra": extra, "half_over": period > 1 or name == "STATUS_HALFTIME", "first_half": first,
            "first_half_by_side": by_side,
            "after_90": (game["home"], game["away"]) if not extra else (after_90["home"], after_90["away"]) if listed else None}


def _american(league: str, st: dict, name: str, live: bool) -> dict:
    """The clock in words, and the share of regulation played (None in overtime)."""
    periods, minutes = CLOCKS[league]
    period = max(int(st.get("period") or 1), 1)
    left = min(_number(st.get("clock")), minutes * 60)
    over = period > periods
    if not live:
        return {"clock": "after overtime" if over else "final", "share": None}
    part = ("overtime" if over else f"Q{period}" if periods == 4 else
            f"{('1st', '2nd', '3rd')[period - 1]} {'half' if periods == 2 else 'period'}")
    clock = "half-time" if name == "STATUS_HALFTIME" else f"end of {part}" if name == "STATUS_END_PERIOD" else \
        f"{part} {st.get('displayClock') or ''}".strip()
    return {"clock": clock, "share": None if over else (period - left / (minutes * 60)) / periods}


def read_event(league: str, ev: dict) -> tuple[str, dict] | None:
    """(game id, game) of one entry of ESPN's board. An NBA game's id is its two team codes, home first: the app's own NBA
    game numbers are not ESPN's."""
    comp = (ev.get("competitions") or [{}])[0]
    teams = {c.get("homeAway"): c for c in comp.get("competitors") or []}
    if set(teams) != {"home", "away"}:
        return None
    st = comp.get("status") or ev.get("status") or {}
    typ = st.get("type") or {}
    name, live = typ.get("name") or "", typ.get("state") == "in"
    game = {"status": STATUS.get(name, "live" if live else "scheduled"), "name": name, "start": _when(ev.get("date")),
            "home": _number(teams["home"].get("score")), "away": _number(teams["away"].get("score"))}
    live = live and game["status"] not in ("postponed", "cancelled")         # such as a match that was interrupted
    if live:
        game["status"] = "live"
    game["live"] = live
    if LEAGUES.get(league, {}).get("three_way"):
        game |= _football(comp, st, name, live, game)
    else:
        game |= _american(league, st, name, live)
    if game["status"] in ("scheduled", "postponed", "cancelled"):
        game["clock"] = ""
    if league != "nba":
        return str(ev.get("id")), game
    from nba_edge.teams import tricode_for
    codes = [tricode_for(t.get("displayName"), t.get("abbreviation")) for t in (teams[s]["team"] for s in ("home", "away"))]
    return "-".join(map(str, codes)), game


def board(league: str, day: str, timeout: int = 10) -> dict[str, dict]:
    """Every game of one competition on one day: {game id: game}."""
    import requests
    cfg = LEAGUES.get(league) or {"espn_path": NBA_PATH}
    r = requests.get(BASE.format(path=cfg["espn_path"]), params={"dates": day, **(cfg.get("espn_params") or {})},
                     timeout=timeout, headers={"User-Agent": "nba-edge-ai/0.4"})
    r.raise_for_status()
    if league in TENNIS:
        return tennis.board(league, r.json())
    return dict(x for ev in r.json().get("events") or [] if (x := read_event(league, ev)))


def boards(asked: list[tuple[str, str]]) -> dict[tuple[str, str], dict | None]:
    """The boards asked for, at the same time; None for one that could not be read."""
    def one(pair):
        try:
            return board(*pair)
        except Exception:  # noqa: BLE001 - the page says that this score is missing
            return None
    if not asked:
        return {}
    with ThreadPoolExecutor(min(8, len(asked))) as ex:
        return dict(zip(asked, ex.map(one, asked)))


# ---------------------------------------------------------------- judging a leg
def _n(count: float, unit: str) -> str:
    return f"{count:.0f} {unit}{'' if count == 1 else 's'}"


def total_line(side) -> tuple[str, float] | None:
    """("over", 1.5) for "o15", ("under", 141.5) for "under141.5"; None for a pick that is not on the total."""
    m = re.fullmatch(r"([ou])(\d)5", str(side))
    return ("over" if m[1] == "o" else "under", int(m[2]) + 0.5) if m else A.points_line(side)


def _total(over: bool, line: float, now: float, unit: str, share: float | None) -> tuple[str, str]:
    if now > line:
        return (WON if over else LOST), f"{_n(now, unit)} already"
    more = math.floor(line - now) + 1 if over else max(math.ceil(line - now) - 1, 0)
    text = (f"{more} more {unit}{'' if more == 1 else 's'} {'needed' if over else 'allowed'}" if more else
            f"no more {unit}s allowed")
    pace = now / share if share and share >= PACE_FROM else None                 # football has no share: goals keep no pace
    if pace is not None:
        text += f", at this pace {pace:.0f}"
    return (WINNING if ((pace or now) > line) == over else BEHIND), text


def _result(side: str, home: float, away: float, unit: str, draws: bool) -> tuple[str, str]:
    lead = {"home": home - away, "dc1x": home - away, "away": away - home, "dcx2": away - home}.get(side, abs(home - away))
    gap = _n(abs(lead), unit)
    if side == "draw":
        return (WINNING, "level") if lead == 0 else (BEHIND, f"{gap} apart, must end level")
    if side == "dc12":
        return (WINNING, f"{gap} apart") if lead else (BEHIND, "level, must not end level")
    if lead > 0:
        return WINNING, f"{gap} ahead"
    if lead < 0:
        return BEHIND, f"{gap} behind"
    return (WINNING, "level is enough") if side.startswith("dc") else (BEHIND, "level, must win" if draws else "level")


def _tennis(side: str, game: dict) -> tuple[str, str]:
    """A tennis match in play: the sets won so far, and the games of this set when the sets are level."""
    sets, games = game["home"] - game["away"], (game["games"] or (0, 0))[0] - (game["games"] or (0, 0))[1]
    if side == "away":
        sets, games = -sets, -games
    note = (f"{_n(abs(sets), 'set')} {'ahead' if sets > 0 else 'behind'}" if sets else
            f"level in sets, {'ahead' if games > 0 else 'behind'} in this one" if games else "level")
    return (WINNING if (sets or games) > 0 else BEHIND), note


def _other_market(side: str, home: float, away: float, game: dict) -> tuple[str, str]:
    """A market of ``football_markets`` during the match: decided once no goal can change it, else as the score stands. Corners, cards, shots,
    goal times and players are not in the live scores."""
    if F.source(side) == F.STATS:
        return UNKNOWN, AFTERWARDS
    state, can_change = F.now(side, home, away, game.get("first_half_by_side"), bool(game["half_over"]))
    if state == "pending":
        return UNKNOWN, "the first half's goals are not known yet"
    if not can_change:
        return {"won": (WON, "nothing can change that"), "lost": (LOST, "no longer possible")}.get(state, (VOID, "the stake comes back"))
    return {"won": (WINNING, "wins with this score"), "lost": (BEHIND, "not with this score"),
            "void": (BEHIND, "the stake would come back with this score")}[state]


def judge(leg: dict, game: dict) -> tuple[str, str]:
    """(state, what the leg still needs) from one game of a board."""
    league, game_id = _game_of(leg)
    side, status = leg.get("side"), game["status"]
    if status in ("postponed", "cancelled"):
        return VOID, "postponed or interrupted, SportyBet may wait for it" if status == "postponed" else "called off"
    if status in OFF and league in TENNIS:
        return VOID, OFF[status]
    football = bool(LEAGUES.get(league, {}).get("three_way"))
    score = game["after_90"] if football else (game["home"], game["away"])
    if score is None:
        return UNKNOWN, "went to extra time, SportyBet counts 90 minutes"
    home, away = score
    first = game.get("first_half")
    if not game["live"] or game.get("extra"):          # decided: the same rules as for a stored final score
        sides = game.get("first_half_by_side") or (None, None)
        done = {"status": "final", "home_score": home, "away_score": away, "home_ht": sides[0], "away_ht": sides[1]}
        state = A._leg_status(leg, {(league, game_id): done}, {} if first is None else {(league, game_id): first},
                              {game_id: done})
        return (state, f"{home:.0f}–{away:.0f} after 90 minutes" if game.get("extra") else "") if state != "pending" else \
            (UNKNOWN, AFTERWARDS if F.source(side) == F.STATS else "the first half's goals are not known yet")
    if league in TENNIS:
        return _tennis(side, game)
    if side == "h1o05":
        if first is None:
            return UNKNOWN, "the first half's goals are not known yet"
        if first >= 1:
            return WON, "scored in the first half"
        return (LOST, "no goal in the first half") if game["half_over"] else (BEHIND, "a goal needed before half-time")
    if football and F.known(side):
        return _other_market(side, home, away, game)
    if side == "btts":
        names = str(N.row(leg).get("match") or "").split(" vs ")
        missing = [x for x, goals in zip(names if len(names) == 2 else ("the home team", "the away team"), score) if not goals]
        return (WON, "both have scored") if not missing else \
            (BEHIND, "both must still score" if len(missing) == 2 else f"{missing[0]} must still score")
    unit = "goal" if football or league == "nhl" else "point"
    if line := total_line(side):
        return _total(line[0] == "over", line[1], home + away, unit, game.get("share"))
    if side in ("home", "away", "draw", "dc1x", "dc12", "dcx2"):
        return _result(side, home, away, unit, football)
    return UNKNOWN, ""


# ---------------------------------------------------------------- putting it together
def _score(home, away) -> str:
    return f"{home:.0f}–{away:.0f}" if home is not None and away is not None and pd.notna(home) and pd.notna(away) else ""


def _leg_now(leg: dict, games: dict, live: dict, now: pd.Timestamp) -> dict:
    league, game_id = _game_of(leg)
    stored, start = games.get((league, game_id)) or {}, start_of(leg, games)
    out = {**N.row(leg), "start": start, "state": UNKNOWN, "score": "", "clock": "", "note": "", "live": False}
    status = leg.get("status", "pending")
    if status in (WON, LOST, VOID):                      # a stored result
        over = "full time" if LEAGUES.get(league, {}).get("three_way") else "final"
        return out | {"state": status, "score": _score(stored.get("home_score"), stored.get("away_score")), "clock": over,
                      "note": OFF.get(stored.get("status"), "")}
    asked = (league, start.tz_convert(ET).strftime("%Y%m%d")) if start is not None else None
    game = (live.get(asked) or {}).get(f"{stored.get('home_team')}-{stored.get('away_team')}" if league == "nba" else game_id)
    if game is None and (start is None or start <= now):
        return out | {"note": "waiting for the result" if asked not in live else "the score can't be read right now"
                      if live[asked] is None else "not on the live score list, it may have been moved"}
    if game is None or game["status"] == "scheduled":
        late = "waiting for its court" if league in TENNIS else "about to start"
        return out | {"state": WAITING, "note": "" if start is None or start > now else late}
    state, note = judge(leg, game)
    return out | {"state": state, "note": note, "live": game["live"], "clock": game["clock"],
                  "score": "" if state == VOID else _score(game["home"], game["away"])}


def _whole(states: list[str]) -> str:
    """"lost" with the first lost leg, "won" or "void" once every leg is decided, else "open"."""
    if LOST in states:
        return LOST
    if all(s in (WON, VOID) for s in states):
        return WON if WON in states else VOID
    return "open"


def _rank(x: dict) -> tuple:
    """What matters now comes first: the leg that lost the slip, the games in play, those without a result, the next to
    start; the legs that are over come last."""
    place = 0 if x["state"] == LOST else 1 if x["live"] else {UNKNOWN: 2, WAITING: 3}.get(x["state"], 4)
    return place, x["start"] or pd.Timestamp.max.tz_localize("UTC")


def follow(slips: list[dict], games: dict, live: dict, now: pd.Timestamp) -> list[dict]:
    """The slips with every leg as it stands now: first the open ones, those with a game in play on top and then the next to
    start; after them the slips that are lost or won, the latest first."""
    out = []
    for s in slips:
        legs = sorted((_leg_now(leg, games, live, now) for leg in s["legs"]), key=_rank)
        states = [x["state"] for x in legs]
        ahead = [x["start"] for x in legs if x["state"] == WAITING and x["start"] is not None]
        out.append({**s, "legs": legs, "state": _whole(states), "playing": any(x["live"] for x in legs),
                    "next": min(ahead) if ahead else None, "counts": {k: states.count(k) for k in LABEL if k in states}})

    def order(s: dict) -> tuple:
        done = s["state"] != "open"
        end = _end([(x["state"], x["start"]) for x in s["legs"]]) if done or s["next"] is None else None
        return done, not s["playing"], -end.timestamp() if end is not None else s["next"].timestamp() if s["next"] else 0.0
    return sorted(out, key=order)


def in_words(counts: dict[str, int]) -> str:
    """"2 won, 1 winning, 1 not yet, 3 to start"."""
    words = {WAITING: "to start", UNKNOWN: "without a result"}
    return ", ".join(f"{n} {words.get(k, LABEL[k].lower())}" for k, n in counts.items())
