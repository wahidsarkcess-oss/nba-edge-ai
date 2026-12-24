"""Tennis, ATP (men) and WTA (women): each player's chance to win, from ratings that only know earlier matches.

How a chance is made
  rating  every player has one overall rating and one per surface (hard, clay, grass). After a match the winner takes points
          from the loser: more for a surprise, more for a clear win, and more while a player is still new.
  chance  comes from the difference of the two ratings, 70% overall and 30% on the surface of the match. A rating fades
          towards the average after a break of more than 30 days. Best of five sets (men at the four majors) helps the
          stronger player.
  days    a match is predicted from the matches of the days before it, in UTC.
  shown   only when both players have at least ``MIN_MATCHES`` finished matches in the two years before.

The settings were chosen on 2019-2024 and then tested once on 2025 and 2026 (docs/audit/11_TENNIS.md). The ratings start from
``tennis_start.csv``, the state after every match from 2019 to the date in its first line (``scripts/tennis_ratings.py``
writes it and repeats the test); later matches come from the app's own database.

What is stored
  ``league_games``       one row per match with both players known. "home" is the player with the lower ESPN number: tennis
                         has no home side, and this order can't change. The score is the sets won. The game's id holds the
                         two players, so a match whose player was replaced is another match and the old one is called off.
  ``tennis_matches``     what else a match needs: tournament, round, surface, best of 3 or 5, the winner, the games won, and
                         whether the start time is known (before the order of play is out, ESPN gives the day only)
  ``league_predictions`` one prediction per match, saved up to 36 hours before the start (while the time is not known: from 12
                         hours before the day) and never changed
A match that ended by retirement counts for the ratings, but not for the record: most bookmakers void it. ESPN's free board
has no tennis odds, so no price is stored and no edge over a bookmaker can be claimed.
"""

from __future__ import annotations

import csv
import math
import re
import time
import unicodedata
from collections import deque
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge import sportybet_names as N
from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.leagues import LEAGUES, daily, espn, store

START_FILE = Path(__file__).with_name("tennis_start.csv")
ET = ZoneInfo("America/New_York")
EPOCH = date(2019, 1, 1)                  # days are counted from here
SURFACES = ("hard", "clay", "grass")
EVENTS = {"atp": "mens-singles", "wta": "womens-singles"}      # both boards list men and women when they play together

# the settings, as tested
NEW = 1500.0                              # a new player's rating
STEP, SLOWER, HEAD = 150.0, 0.3, 5        # points at stake: STEP / (matches + HEAD) ** SLOWER
MARGIN = 3.0                              # a clear win moves the ratings more
ON_SURFACE = 0.3                          # the surface's share of a rating
FADE, PAUSE = 1.2, 30                     # after PAUSE days without a match a rating fades by FADE a year
# how much a rating difference says, and how much more in a match of best of five
WEIGHT = {"atp": (0.72587374, 0.33067811), "wta": (0.79891788, 0.0)}
MIN_MATCHES, WINDOW = 10, 730             # finished matches both players need, in this many days
TWICE = 8                                 # the feed lists some matches under two numbers: the same games within these days

# the city decides the surface; everything else is a hard court
_CLAY = """Rome Madrid Charleston Hamburg Buenos_Aires Barcelona Monte-Carlo Monte_Carlo Palermo Rio_de_Janeiro Santiago
Colina Parma Strasbourg Bucharest Munich Bastad Gstaad Umag Geneva Rabat Kitzbuhel Marrakech Houston Iasi Estoril Bogota
Valencia Saint-Malo Saint_Malo Cordoba Makarska Cali Contrexeville Lausanne Bari La_Bisbal_d'Emporda Ljubljana Montreux
Marbella Montevideo Karlsruhe Tolentino San_Luis_Potosi Quito Florianopolis Bol Tucuman Foggia Curitiba Gdynia Sopo Lleida
Vic Reus Santa_Cruz Nuremberg Anning Jurmala Lugano Sardinia Cagliari Dubrovnik Grado Banja_Luka San_Sebastian Brescia
Rende Lisboa Targu_Mures Sibiu Modena Santiago_de_Queretaro"""
_GRASS = "Eastbourne 's-Hertogenbosch s-Hertogenbosch Halle Berlin Birmingham Nottingham Newport Bad_Homburg Ilkley Gaiba"
CLAY, GRASS = set(_CLAY.split()), set(_GRASS.split())


def surface(place: str | None, tournament: str, day: date) -> str:
    """The surface of a tournament, from its city. Some cities have two tournaments on different surfaces."""
    city = "".join(c for c in unicodedata.normalize("NFD", str(place or "").split(",")[0]) if unicodedata.category(c) != "Mn")
    city, y, m = city.strip().replace(" ", "_"), day.year, day.month
    if city in GRASS:
        return "grass"
    if city in CLAY:
        return "clay"
    clay, grass = {
        "Paris": ("French" in tournament or m in (5, 6, 7, 8), False), "London": (False, m in (6, 7)),
        "Stuttgart": (m != 6, m == 6), "Mallorca": (m not in (6, 7), m in (6, 7)), "Lyon": (m == 5, False),
        "Budapest": (m in (4, 7, 9), False), "Prague": (y <= 2020, False), "Belgrade": (m in (4, 5, 7), False),
        "Warsaw": (y == 2022, False), "Antalya": (m not in (1, 6), m == 6), "Florence": (m == 5, False),
        "Sao_Paulo": (m in (2, 3), False),
        **dict.fromkeys(("Oeiras", "Rouen", "Linz", "Istanbul", "Huzhou"), (m in (4, 5), False)),
    }.get("Paris" if city.lower() == "paris" else city, (False, False))
    return "grass" if grass else "clay" if clay else "hard"


def day_number(t) -> int:
    """Days since ``EPOCH`` of a time, in UTC."""
    return (pd.Timestamp(t).tz_convert("UTC").date() - EPOCH).days


# the picks of the test by their chance: how many, how likely they were said to be, and how many of them won
TESTED = {"50 to 60%": (6035, .549, .547), "60 to 70%": (4811, .647, .639), "70 to 80%": (3021, .744, .751),
          "80% or more": (1674, .860, .855)}


# ---------------------------------------------------------------- ratings
class Ratings:
    """The ratings of one tour; matches must be added in the order they were played."""

    def __init__(self):
        self.overall: dict[str, list] = {}                    # player -> [rating, matches]
        self.on: dict[tuple[str, str], list] = {}             # (player, surface) -> [rating, matches]
        self.last: dict[str, int] = {}                        # the day of the last match
        self.finished: dict[str, deque] = {}                  # the days of the last MIN_MATCHES finished matches
        self._seen: dict[tuple, int] = {}

    def rating(self, player: str, on: str, day: int) -> float:
        """The rating for a match on this surface and day."""
        r = self.overall.get(player, (NEW, 0))[0]
        s, matches = self.on.get((player, on), (NEW, 0))
        x = (1 - ON_SURFACE) * r + ON_SURFACE * (s if matches else r)
        if player in self.last:
            x = NEW + (x - NEW) * math.exp(-FADE * max(0, day - self.last[player] - PAUSE) / 365)
        return x

    def known(self, player: str, day: int) -> bool:
        """At least ``MIN_MATCHES`` finished matches in the ``WINDOW`` days before."""
        days = self.finished.get(player, ())
        return len(days) == MIN_MATCHES and days[0] >= day - WINDOW

    def add(self, day: int, on: str, a: str, b: str, a_won: bool, games: tuple[int, int], finished: bool = True) -> None:
        """One match that has a winner; ``finished=False`` for one that ended by retirement."""
        total = sum(games)
        share = abs(games[0] - games[1]) / total if total else 0.0
        stake = STEP * (1 + MARGIN * (share - 0.2))
        ra, rb = (self.overall.setdefault(p, [NEW, 0]) for p in (a, b))
        self._move(ra, rb, a_won, stake)
        sa, sb = (self.on.setdefault((p, on), [NEW, 0]) for p in (a, b))
        for s, r in ((sa, ra), (sb, rb)):
            if not s[1] and r[1] > 1:                         # the first match on a surface starts from the overall rating
                s[0] = r[0]
        self._move(sa, sb, a_won, stake)
        self.last[a] = self.last[b] = day
        if finished:
            for p in (a, b):
                self.finished.setdefault(p, deque(maxlen=MIN_MATCHES)).append(day)

    @staticmethod
    def _move(a: list, b: list, a_won: bool, stake: float) -> None:
        miss = a_won - 1 / (1 + 10 ** ((b[0] - a[0]) / 400))
        a[0], b[0] = a[0] + stake / (a[1] + HEAD) ** SLOWER * miss, b[0] - stake / (b[1] + HEAD) ** SLOWER * miss
        a[1] += 1
        b[1] += 1

    def twice(self, t: pd.Timestamp, a: str, b: str, games: tuple[int, int]) -> bool:
        """Whether this finished match was added before under another number: the same two players and the same games."""
        key = (*sorted((a, b)), *sorted(games))
        if key in self._seen and (t - self._seen[key]).days < TWICE:
            return True
        self._seen[key] = t
        return False


def chance(league: str, difference: float, best_of: int = 3) -> float:
    """The chance of the player whose rating is ``difference`` higher."""
    base, five = WEIGHT[league]
    return 1 / (1 + math.exp(-difference * math.log(10) / 400 * (base + (five if best_of == 5 else 0))))


def start_ratings(league: str, path: Path = START_FILE) -> tuple[Ratings, int]:
    """The ratings after every match up to the day in the file's first line, and that day."""
    out = Ratings()
    with open(path, encoding="utf-8", newline="") as f:
        rows = csv.reader(f)
        until = (date.fromisoformat(next(rows)[1]) - EPOCH).days
        next(rows)
        for tour, player, rating, n, last, days, *on in rows:
            if tour != league:
                continue
            out.overall[player], out.last[player] = [float(rating), int(n)], int(last)
            out.finished[player] = deque((int(d) for d in days.split()), maxlen=MIN_MATCHES)
            for name, r, m in zip(SURFACES, on[::2], on[1::2]):
                if int(m):
                    out.on[player, name] = [float(r), int(m)]
    return out, until


# ---------------------------------------------------------------- ESPN's board
STATUS = {"STATUS_FINAL": "final", "STATUS_RETIRED": "retired", "STATUS_DEFAULTED": "defaulted",
          "STATUS_WALKOVER": "walkover", "STATUS_CANCELED": "cancelled", "STATUS_SCHEDULED": "scheduled"}
# no result, so a pick is void: most bookmakers do the same, but each has its own rule for a player who gives up
OFF = {"retired": "a player gave up", "defaulted": "a player was disqualified", "walkover": "not played",
       "cancelled": "called off"}
NOBODY = (None, "", "TBD", "Bye", "BYE")                      # a player who is not known yet
DETAILS = ("event_id", "event", "round", "place", "surface", "best_of", "winner", "home_games", "away_games", "time_known")


def sets_of(home: dict, away: dict) -> list[tuple[int, int]]:
    """The games of every set so far, (home, away)."""
    pairs = ((x.get("value"), y.get("value")) for x, y in zip(home.get("linescores") or [], away.get("linescores") or []))
    return [(int(x), int(y)) for x, y in pairs if x is not None and y is not None]


def _won(sets: list[tuple[int, int]]) -> tuple[int, int]:
    """How many of these sets each player won."""
    return sum(x > y for x, y in sets), sum(y > x for x, y in sets)


def in_order(match: dict) -> tuple[dict, dict] | None:
    """The two players of a match as (home, away): the lower ESPN number first. None while one of them is not known."""
    players = match.get("competitors") or []
    if len(players) != 2 or any((p.get("athlete") or {}).get("displayName") in NOBODY for p in players):
        return None
    home, away = sorted(players, key=lambda p: (len(str(p["id"])), str(p["id"])))
    return None if home["id"] == away["id"] else (home, away)


def game_id(match: dict, home: dict, away: dict) -> str:
    return f"{match['id']}-{home['id']}-{away['id']}"


def read(league: str, event: dict, match: dict) -> dict | None:
    """One match as a row of ``league_games`` together with its ``DETAILS``; None while a player is not known."""
    if not (players := in_order(match)) or not match.get("date"):
        return None
    home, away = players
    kind = (match.get("status") or {}).get("type") or {}
    status = STATUS.get(kind.get("name")) or ("live" if kind.get("state") == "in" else "scheduled")
    flags = [p.get("winner") is True for p in players]
    sets, t = sets_of(home, away), pd.Timestamp(match["date"])
    name, turn = event.get("name") or "", (match.get("round") or {}).get("displayName") or ""
    place = (match.get("venue") or {}).get("fullName") or (event.get("venue") or {}).get("displayName") or ""
    five = league == "atp" and event.get("major") is True and not turn.startswith("Qual") and "Olymp" not in name
    row = {"league": league, "game_id": game_id(match, home, away), "season": t.year, "tipoff_utc": match["date"],
           "game_date": t.tz_convert(ET).date().isoformat(), "neutral": 1, "status": status,
           "home_score": None, "away_score": None, "event_id": str(event.get("id")), "event": name, "round": turn,
           "place": place, "surface": surface(place, name, t.date()), "best_of": 5 if five else 3,
           "winner": None if flags[0] == flags[1] else "home" if flags[0] else "away",
           "home_games": sum(x for x, _ in sets), "away_games": sum(y for _, y in sets),
           "time_known": int(match.get("timeValid") is not False)}
    for side, p in (("home", home), ("away", away)):
        name = p["athlete"]["displayName"]
        row |= {f"{side}_id": str(p["id"]), f"{side}_name": name, f"{side}_abbr": p["athlete"].get("shortName") or name}
    won = _won(sets)
    if status == "final" and won[0] != won[1]:                # level: a set is missing in the feed, so this is no result
        row |= {"home_score": float(won[0]), "away_score": float(won[1])}
    return row


def board(league: str, answer: dict) -> dict[str, dict]:
    """The matches of an answer as they stand now, for the Live Slips: {id: status, live, start, the sets won as the score,
    the clock in words, and the games of the set that is being played}."""
    out = {}
    for event, match in singles(league, answer):
        if row := read(league, event, match):
            sets, live, games = sets_of(*in_order(match)), row["status"] == "live", None
            if live and sets and max(sets[-1]) < 7 and not (max(sets[-1]) == 6 and min(sets[-1]) < 5):
                games = sets.pop()
            home, away = _won(sets)
            clock = "final" if row["status"] == "final" else f"set {len(sets) + 1}" if live else ""
            out[row["game_id"]] = {"status": row["status"], "live": live, "start": pd.Timestamp(row["tipoff_utc"]),
                                   "home": float(home), "away": float(away), "games": games,
                                   "clock": f"{clock}, {games[0]}–{games[1]}" if games else clock}
    return out


def fetch(league: str, days: list[date], pause: float = 0.15) -> tuple[list[dict], dict[str, dict]]:
    """Every match of the tournaments played on these days (one answer holds a tournament's whole draw), and what each
    tournament lists: {tournament: {match number: the app's id, None while a player is not known}}."""
    import requests
    rows, listed = {}, {}
    with requests.Session() as s:
        for i, day in enumerate(days):
            for attempt in range(3):
                try:
                    r = s.get(espn.BASE.format(path=LEAGUES[league]["espn_path"]), params={"dates": day.strftime("%Y%m%d")},
                              timeout=20, headers={"User-Agent": "nba-edge-ai/0.4"})
                    r.raise_for_status()
                    break
                except requests.RequestException:
                    if attempt == 2:
                        raise
                    time.sleep(1 + attempt)
            for event, match in singles(league, r.json()):
                row = read(league, event, match)
                listed.setdefault(str(event.get("id")), {})[str(match.get("id"))] = row and row["game_id"]
                if row:
                    rows[row["game_id"]] = row
            if i + 1 < len(days):
                time.sleep(pause)
    return list(rows.values()), listed


def singles(league: str, answer: dict):
    """(tournament, match) for every singles match of the tour in an answer of the board."""
    for event in answer.get("events") or []:
        for group in event.get("groupings") or []:
            if (group.get("grouping") or {}).get("slug") == EVENTS[league]:
                for match in group.get("competitions") or []:
                    yield event, match


# ---------------------------------------------------------------- the daily cycle
AHEAD, STRIDE = 2, 3       # days looked ahead; every tournament lasts longer than STRIDE days: every third day finds it
NO_TIME_YET = 12           # hours before the listed day from which a match is predicted that still has no start time


def _days(first: date, last: date) -> list[date]:
    return [*(first + timedelta(days=i) for i in range(0, (last - first).days, STRIDE)), last]


def refresh(league: str, db_path: Path | None = None, now: datetime | None = None, get=fetch) -> int:
    """Store the matches of every tournament since the last refresh that worked (the first one starts at the ratings file)
    up to ``AHEAD`` days from now, and call off those that are no longer played. An error of the feed is raised: the
    pipeline reports it, and the next run asks again from the same day."""
    init_db(db_path)
    now, key = now or datetime.now(UTC), f"tennis_seen:{league}"
    today = now.astimezone(ET).date()
    seen = read_sql("SELECT value FROM schema_meta WHERE key = ?", (key,), path=db_path)["value"]
    first = date.fromisoformat(seen.iloc[0]) if len(seen) else EPOCH + timedelta(days=start_ratings(league)[1])
    rows, listed = get(league, _days(min(first, today) - timedelta(days=1), today + timedelta(days=AHEAD)))
    store.upsert_games(rows, db_path)
    stamp = now.isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        cols = ["league", "game_id", *DETAILS, "updated_at"]
        conn.executemany(f"INSERT OR REPLACE INTO tennis_matches({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                         [(league, r["game_id"], *(r[c] for c in DETAILS), stamp) for r in rows])
        conn.executemany("UPDATE league_games SET status = 'cancelled', updated_at = ? WHERE league = ? AND game_id = ?",
                         [(stamp, league, g) for g in _gone(conn, league, listed, now)])
        conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)", (key, today.isoformat()))
    return len(rows)


def _gone(conn, league: str, listed: dict[str, dict], now: datetime) -> list[str]:
    """Open matches that their tournament does not list any more: a player was replaced or, a day after the start, it was
    taken out."""
    out = []
    for gid, start, event in conn.execute(
            "SELECT g.game_id, g.tipoff_utc, t.event_id FROM league_games g JOIN tennis_matches t ON t.league = g.league AND "
            "t.game_id = g.game_id WHERE g.league = ? AND g.status IN ('scheduled', 'live')", (league,)).fetchall():
        here, number = listed.get(event), gid.split("-")[0]
        if here and (here[number] != gid if number in here else pd.Timestamp(start) < now - timedelta(days=1)):
            out.append(gid)
    return out


def matches(league: str, db_path: Path | None = None) -> list[dict]:
    """Every stored match of a tour with its details, in the order they are played."""
    init_db(db_path)
    d = read_sql(f"SELECT g.*, {', '.join(f't.{c}' for c in DETAILS)} FROM league_games g JOIN tennis_matches t ON "
                 "t.league = g.league AND t.game_id = g.game_id WHERE g.league = ?", (league,), path=db_path)
    if d.empty:
        return []
    d["t"] = pd.to_datetime(d["tipoff_utc"], utc=True)
    return [r | {"day": day_number(r["t"])} for r in d.sort_values(["t", "game_id"]).to_dict("records")]


def add_match(ratings: Ratings, m: dict) -> None:
    """A stored match, if it changes the ratings: played to the end or given up, and not listed a second time."""
    games = (int(m["home_games"] or 0), int(m["away_games"] or 0))
    if m["winner"] not in ("home", "away") or m["status"] not in ("final", "retired"):
        return
    finished = m["status"] == "final"
    if not (finished and ratings.twice(m["t"], m["home_id"], m["away_id"], games)):
        ratings.add(m["day"], m["surface"], m["home_id"], m["away_id"], m["winner"] == "home", games, finished)


def predict(league: str, db_path: Path | None = None, now: datetime | None = None) -> int:
    """Save a prediction for every match that starts within the horizon, once its two players are known. A match with a player
    the ratings know too little about gets none."""
    now = now or datetime.now(UTC)
    rows, version = matches(league, db_path), daily.MODEL_VERSION[league]
    have = set(read_sql("SELECT game_id FROM league_predictions WHERE league = ? AND model_version = ?", (league, version),
                        path=db_path)["game_id"])
    until_start = {1: daily.horizon_hours(), 0: NO_TIME_YET}
    coming = [m for m in rows if m["status"] == "scheduled" and m["t"] > now]
    todo = [m for m in coming if m["t"] <= now + timedelta(hours=until_start[m["time_known"]]) and m["game_id"] not in have]
    if not todo:
        return 0
    pairs = {frozenset((m["home_id"], m["away_id"])) for m in coming if m["game_id"] in have}
    (ratings, until), at, out = start_ratings(league), 0, []
    played = [m for m in rows if m["day"] > until]
    for m in todo:
        while at < len(played) and played[at]["day"] < m["day"]:          # only the days before
            add_match(ratings, played[at])
            at += 1
        both, pair = (m["home_id"], m["away_id"]), frozenset((m["home_id"], m["away_id"]))
        if pair in pairs or not all(ratings.known(p, m["day"]) for p in both):       # a pair twice: listed under two numbers
            continue
        pairs.add(pair)
        a, b = (ratings.rating(p, m["surface"], m["day"]) for p in both)
        out.append({**{c: m.get(c) for c in daily.PRED_COLS if c in m}, "created_at": now.isoformat(timespec="seconds"),
                    "model_version": version, "home_win_prob": chance(league, a - b, m["best_of"]),
                    "home_games": ratings.overall[both[0]][1], "away_games": ratings.overall[both[1]][1]})
    return daily.save_predictions(out, db_path)


def picks(db_path: Path | None = None) -> pd.DataFrame:
    """Every saved prediction of both tours beside its match as it stands now, in the order of the start times: ``t``, the
    match's ``status`` and ``DETAILS``, and the pick, which is the likelier player: ``side`` (home / away), ``pick`` and
    ``other`` (names) and ``prob``. ``correct`` is 1 or 0 once the match is over, and empty after a retirement."""
    init_db(db_path)
    d = read_sql("SELECT p.prediction_id, p.league, p.game_id, p.created_at, p.home_name, p.away_name, p.home_win_prob, "
                 "p.home_games AS home_matches, p.away_games AS away_matches, p.settled_at, p.correct, g.game_date, "
                 f"g.tipoff_utc, g.status, g.home_score, g.away_score, {', '.join(f't.{c}' for c in DETAILS)} "
                 "FROM league_predictions p JOIN league_games g ON g.league = p.league AND g.game_id = p.game_id "
                 "JOIN tennis_matches t ON t.league = p.league AND t.game_id = p.game_id ORDER BY p.prediction_id",
                 path=db_path)
    d = d.drop_duplicates(["league", "game_id"], keep="last")
    home = d["home_win_prob"] >= 0.5
    d = d.assign(t=pd.to_datetime(d["tipoff_utc"], utc=True), side=home.map({True: "home", False: "away"}),
                 pick=d["home_name"].where(home, d["away_name"]), other=d["away_name"].where(home, d["home_name"]),
                 prob=d["home_win_prob"].where(home, 1 - d["home_win_prob"]))
    return d.sort_values(["t", "prediction_id"]).reset_index(drop=True)


def state(r: dict, now=None) -> str:
    """How a match of ``picks`` stands: "upcoming", "started", "won" or "lost" (the pick), or one of ``OFF``."""
    now = now or datetime.now(UTC)
    if r["status"] in OFF:
        return r["status"]
    if pd.notna(r["correct"]):
        return "won" if r["correct"] else "lost"
    late = r["t"] if r["time_known"] else r["t"] + pd.Timedelta(days=3)      # a first round can take three days
    return "upcoming" if r["status"] == "scheduled" and late > now else "started"


def sets(r: dict) -> str:
    """'2-1', the sets the pick won first; empty without a result."""
    if pd.isna(r["home_score"]) or r["status"] != "final":
        return ""
    a, b = ("home", "away") if r["side"] == "home" else ("away", "home")
    return f"{r[f'{a}_score']:.0f}-{r[f'{b}_score']:.0f}"


def _word(name: str) -> str:
    """What to type to find a player: the last longer part of the name, usually the surname, without accents."""
    plain = N.plain(name)
    return next((x for x in reversed(re.split(r"[\s-]+", plain)) if len(x) > 3), plain)


def directions(r: dict) -> str:
    """'On SportyBet: search "Alcaraz" or "Sinner", then the winner of the match, then Carlos Alcaraz.' SportyBet's own
    words for this bet were not seen yet."""
    names = r["home_name"], r["away_name"]
    return N.find(r["league"], " vs ".join(names), "the winner of the match", r["pick"], words=list(map(_word, names)))


def tournament(league: str, event) -> str:
    """'Brisbane International (men)': the tournament without its sponsor ("... presented by ANZ"), and the tour."""
    sponsor = r"(?i) (?:(?:presented |powered )?by|presentado por|présenté par) "
    name = re.split(sponsor, str(event or "Tennis"), maxsplit=1)[0]
    return f"{name.strip()} ({'men' if league == 'atp' else 'women'})"


# ---------------------------------------------------------------- the phone
PHONE_FROM = (6, 15)              # Ghana hours: the first run after each may send a message
PHONE_TOP = 10
SURE, LEAST_ODDS = 0.60, 1.25     # a pick in it is at least this likely and worth at least these odds (1 / chance)


def phone_message(now: datetime | None = None, db_path: Path | None = None) -> tuple[str, str, list[str]] | None:
    """(title, body, notification keys) with the surest picks for the matches until 6:00 tomorrow in Ghana that were not sent
    yet; None when there is none. The second message of a day is for Australia and Asia: they play at night in Ghana, and
    their start times come out during the day before."""
    now = pd.Timestamp(now or datetime.now(UTC)).tz_convert("Africa/Accra")
    turn = sum(now.hour >= h for h in PHONE_FROM)
    slot = f"tennis:{now:%Y-%m-%d}:{turn}"
    if not turn or len(read_sql("SELECT 1 FROM notification_log WHERE key = ?", (slot,), path=db_path)):
        return None
    p, end = picks(db_path), now.normalize() + pd.Timedelta(days=1, hours=PHONE_FROM[0])
    p = p[(p["status"] == "scheduled") & (p["time_known"] == 1) & (p["t"] > now) & (p["t"] <= end)
          & (p["prob"] >= SURE) & ((1 / p["prob"]).round(2) >= LEAST_ODDS)]
    p = p.assign(key="tennis:" + p["league"] + ":" + p["game_id"])
    sent = set(read_sql("SELECT key FROM notification_log WHERE key LIKE 'tennis:%'", path=db_path)["key"])
    p = p[~p["key"].isin(sent)].sort_values("prob", ascending=False, kind="stable")
    if p.empty:
        return None
    top = p.head(PHONE_TOP)
    lines = [f"{r['home_name']} vs {r['away_name']}  \n"
             f"👉 {r['pick']} to win: {r['prob']:.0%} likely, fair odds {1 / r['prob']:.2f}  \n"
             f"{r['t'].tz_convert(now.tz):%a %H:%M} · {tournament(r['league'], r['event'])}" for r in top.to_dict("records")]
    more = f" {len(p) - len(top)} more are in the app." if len(p) > len(top) else ""
    body = [f"The surest first. Take a pick only when SportyBet pays more than its fair odds.{more}", *lines,
            ("Times are Ghana time, and a match can start later than planned. If a player gives up, the app counts the pick "
             "as void; SportyBet has its own rule. Informational only - not betting advice.")]
    title = f"{len(top)} tennis pick{'s' if len(top) > 1 else ''} · {now:%a} {now.day} {now:%b}"
    return title, "\n\n".join(body), [slot, *top["key"]]


def cycle(league: str, db_path: Path | None = None, now: datetime | None = None, get=fetch) -> dict:
    """One pipeline pass for a tour: matches and results, then the record, then the predictions."""
    now = now or datetime.now(UTC)
    return {"refreshed": refresh(league, db_path, now, get), "settled": daily.settle(league, db_path, now),
            "predicted": predict(league, db_path, now)}
