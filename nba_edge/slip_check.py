"""Check a slip from anywhere: which of the app's matches its picks are, and the chance that the app has for each of them. Read-only.

``slip_text.read`` says what the pasted text has. Here each match is looked for among the stored ones, by both of its teams
(``Fixtures``), and each pick gets the number that the app already has for it (``number``). Nothing is predicted here:

* "app"   the app's own chance from ``accumulator.pool``, the table behind every page. Under 2.5 is the other side of Over 2.5, so its
          chance is what is left of it.
* "odds"  where the app has none of its own: what other bookmakers' stored odds stand for without their margin (``price_check``), and for
          a college total the bookmaker's line, read as in ``leagues.playable``.
* nothing the pick has no number, and the page says why. No other market is taken instead.

In doubt there is no number: a word beside a team that the app can't place, two matches that fit, a match of another day, a women's or a
youth side. Nothing is saved or sent, and no bookmaker is asked.
"""

from __future__ import annotations

import math
import os
import re
from collections import defaultdict
from collections.abc import Callable, Iterable
from dataclasses import dataclass
from datetime import date, datetime, timedelta
from functools import lru_cache
from pathlib import Path

import pandas as pd
from scipy.stats import norm

from nba_edge import accumulator as A
from nba_edge import price_check as C
from nba_edge import slip_text as T
from nba_edge import sportybet_names as N
from nba_edge.booking import matching as BM
from nba_edge.db import read_sql
from nba_edge.leagues import LEAGUES, TENNIS, playable
from nba_edge.teams import _ABBR_ALIASES, NBA_TEAMS

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
BACK, AHEAD = timedelta(days=3), timedelta(days=31)      # the matches that are looked at: from the last days to as far as the Builder goes
WEAK, USUAL = 0.50, 0.70                                  # no page offers a pick below the first; the Builder's slider starts at the second
APP, ODDS = "app", "odds"                                 # where a number comes from (see above)
FAR = 0.10                                                # the app and the bookmakers this far apart: both numbers are shown
SOON = timedelta(hours=20)                                # by then the app has worked out everything that it can for a match

# how a pick stands
OPEN, STARTED, WON, LOST, VOID, ENDED = "open", "started", "won", "lost", "void", "ended"
UNREAD, UNKNOWN, WHICH, DAY = "unread", "unknown", "which", "day"      # the words, the match, several matches fit, only on another day

Team = tuple[str, str]                                    # (the app's key of its league, its stored name; an NBA team's code)


# ---------------------------------------------------------------- the stored matches
@dataclass(frozen=True)
class Game:
    league: str
    game_id: str
    home: str                           # as stored
    away: str
    t: pd.Timestamp
    status: str = "scheduled"
    home_score: float | None = None
    away_score: float | None = None
    total_line: float | None = None     # the bookmaker's Over/Under line, for college games
    timed: bool = True                  # False: only the day is known, as for some tennis matches

    @property
    def key(self) -> str:
        return f"{self.league}:{self.game_id}"

    @property
    def sport(self) -> str:
        """As the pool calls it."""
        has = LEAGUES.get(self.league, {})
        return "NBA" if self.league == "nba" else "Soccer" if has.get("three_way") else has.get("sport") or has.get("short", self.league)

    @property
    def teams(self) -> tuple[str, str]:
        """Home and away as SportyBet writes them."""
        return tuple(shown(self.league, x) for x in (self.home, self.away))

    @property
    def match(self) -> str:
        return " vs ".join(self.teams)

    @property
    def competition(self) -> str:
        return "NBA" if self.league == "nba" else N.competition(self.league)


def shown(league: str, name: str) -> str:
    """A stored team as SportyBet writes it."""
    return N.nba(name) if league == "nba" else N.team(league, name) if LEAGUES.get(league, {}).get("three_way") else name


def _float(x) -> float | None:
    return None if x is None or pd.isna(x) else float(x)


def games(now: datetime, db_path: Path | None = None) -> list[Game]:
    """Every stored match from ``BACK`` to ``AHEAD``, whatever its status is."""
    span = tuple((now + d).strftime("%Y-%m-%dT%H:%M") for d in (-BACK, AHEAD))
    what = "tipoff_utc, status, home_score, away_score"
    g = read_sql(f"SELECT league, game_id, home_name AS home, away_name AS away, total_line, {what} FROM league_games "
                 "WHERE tipoff_utc BETWEEN ? AND ?", span, path=db_path)
    f = read_sql(f"SELECT 'nba' AS league, game_id, home_team AS home, away_team AS away, {what} FROM fixtures "
                 "WHERE tipoff_utc BETWEEN ? AND ?", span, path=db_path)
    try:
        days = read_sql("SELECT league, game_id FROM tennis_matches WHERE time_known = 0", path=db_path)
    except Exception:  # noqa: BLE001 - a database from before tennis has no such table
        days = pd.DataFrame(columns=["league", "game_id"])
    untimed = set(zip(days["league"], days["game_id"].astype(str), strict=True))
    out = []
    for r in [*g.to_dict("records"), *f.to_dict("records")]:
        t = pd.to_datetime(r["tipoff_utc"], utc=True, errors="coerce")
        if pd.isna(t) or not all(isinstance(r[x], str) and r[x].strip() for x in ("home", "away")) or (
                r["league"] != "nba" and r["league"] not in LEAGUES):
            continue
        out.append(Game(r["league"], str(r["game_id"]), r["home"], r["away"], t, str(r["status"]), _float(r["home_score"]),
                        _float(r["away_score"]), _float(r.get("total_line")), (r["league"], str(r["game_id"])) not in untimed))
    return out


def names(db_path: Path | None = None) -> list[Team]:
    """Every team and player that the app has stored a match of, and the NBA's teams."""
    df = read_sql("SELECT DISTINCT league, home_name FROM league_games WHERE home_name IS NOT NULL", path=db_path)
    return [*zip(df["league"].astype(str), df["home_name"].astype(str), strict=True), *(("nba", code) for code in NBA_TEAMS)]


# ---------------------------------------------------------------- the names that people write
# words for women's, youth, second and computer teams, and for sports that the app doesn't have: anywhere in a text
NOT_FIRST = re.compile(r"\b(women'?s?|ladies|femenin\w+|feminin\w+|frauen|reserves?|youth|u-?(?:1[6-9]|2[0-3])|srl|simulated|cyber\w*|"
                       r"virtual|under[- ]?(?:1[6-9]|2[0-3])(?!\.)|e-?(?:soccer|football|basketball|sports?)|futsal|euroleague|eurocup|"
                       r"handball|volleyball|baseball|rugby|cricket|table tennis)\b", re.IGNORECASE)
# more names for some clubs, only word for word
_ALSO = {"middlesbrough": "boro", "wolverhampton wanderers": "wolves", "southampton": "saints", "kilmarnock": "killie",
         "ac milan": "ac mailand", "le havre ac": "hac", "racing santander": "racing",
         "red star belgrade": "red star, crvena zvezda", "atalanta": "atalanta bc", "genoa": "genoa cfc", "real betis": "betis sevilla",
         "espanyol": "espanyol barcelona, espanyol de barcelona", "deportivo": "dep la coruna", "rb leipzig": "rasenballsport leipzig",
         "lille": "losc lille", "lyon": "olympique lyon, ol lyon", "marseille": "ol marseille", "braga": "sp braga, sporting braga",
         "sporting cp": "sporting lisboa, sporting clube de portugal"}


def _words(text: str) -> frozenset[str]:
    return frozenset(w for x in text.split() for w in BM.words(x))


# words beside a club's name that can't make it another club's: its city, its year, how it calls itself
_SAFE = _words("04 05 29 1846 1860 1899 1900 1904 1905 1907 1908 1909 1910 balompie calcio osc sco acf sl jk sfc bsc kulubu london turin "
               "rome bergamo pamplona piraeus salonika jeddah riyadh glasgow lisbon lisboa istanbul")
# and those that can, unless the other team of the match fits too
_MORE = _words("olympique stade sporting sport deportivo atletico athletic racing football futbol futebol club spor real bayer borussia "
               "san sebastian")
# words that are no name if nothing else is there
_NO_NAME = _words("united city town county rovers albion wanderers athletic atletico real sporting sport racing deportivo club union stade "
                  "olympique dynamo dinamo lokomotiv")
_COUNTRY = frozenset("eng sco wal esp ita ger deu fra por ned bel tur gre den nor swe rus gha nga rsa egy mar ksa jpn chn usa mex bra arg "
                     "col chi per ecu par bol ven uru aut sui pol cze cro srb rou bul ukr isr cyp".split())
_FIRST_FC = re.compile(r"^1\. ?(?=(?:FC|FSV|FFC)\b)")         # "1. FC Köln" is FC Köln


@lru_cache(maxsize=1)
def _nicknames() -> dict[BM.Name, list[tuple[str, str]]]:
    """{words of a club's name: [(its league, a nickname)]}, those that the AI System Operator knows too."""
    from nba_edge.system_operator.names import _TEAM_NAMES, split_team
    out = defaultdict(list)
    for team, said in _TEAM_NAMES.items():
        league, name = split_team(team)
        out[(name,) if league == "nba" else BM.words(name)] += [(league, x.strip()) for x in said.split(",") if x.strip()]
    return dict(out)


def _official(team: Team) -> tuple[str, ...]:
    """The names of a stored team: ESPN's and SportyBet's."""
    league, name = team
    if league == "nba":
        return tuple(dict.fromkeys((NBA_TEAMS.get(name, name), N.nba(name))))
    return tuple(dict.fromkeys((name, N.team(league, name)))) if LEAGUES.get(league, {}).get("three_way") else (name,)


def _bare(team: Team) -> tuple[str, ...]:
    """A team of the American leagues without its city. "Rangers" are one of the NHL and Glasgow's, "Kings" one of the NBA and the NHL."""
    league, name = team
    return (NBA_TEAMS.get(name, name).replace("Trail Blazers", "Blazers").rpartition(" ")[2],) if league in ("nba", "nhl", "nfl") else ()


def _nick(team: Team) -> tuple[str, ...]:
    """What people call it: a team of the American leagues by ``_bare``, one of the NBA also by its city or its code."""
    from nba_edge.system_operator.names import COUNTRY, CUPS
    league, name = team
    if league == "nba":
        city, _, nick = NBA_TEAMS.get(name, name).replace("Trail Blazers", "Blazers").rpartition(" ")
        said = [x for _, x in _nicknames().get((name,), ()) if (name, x) != ("BKN", "new york")]
        short = [f"{x} {nick}" for x in (name, *_ABBR_ALIASES) if _ABBR_ALIASES.get(x, x) == name]
        return tuple(filter(None, (nick, city, name, *short, *said)))
    if not LEAGUES.get(league, {}).get("three_way"):
        return _bare(team)
    more = [x for home, x in _nicknames().get(BM.words(name), ()) if COUNTRY.get(home) == COUNTRY.get(league) or league in CUPS]
    return (*more, *filter(None, _ALSO.get(N.plain(name).lower(), "").split(", ")))


def _place(league: str) -> str:
    """The country of a league; a cup is a place of its own."""
    from nba_edge.system_operator.names import COUNTRY
    return COUNTRY.get(league) or league


def _player(stored: BM.Name, said: BM.Name) -> bool:
    """Whether this is the player: "Alcaraz", "C. Alcaraz" and "Alcaraz C." are Carlos Alcaraz, "Carlos" alone is not."""
    long = [w for w in said if len(w) > 1]
    return bool(long) and bool(set(long) & set(stored[1:] or stored)) and set(long) <= set(stored) and all(
        any(w[0] == x for w in stored) for x in said if len(x) == 1)


class Fixtures:
    """The stored matches, found by the two names that a slip has for them."""

    def __init__(self, stored: Iterable[Game], known: Iterable[Team] = ()):
        self.games = tuple(stored)
        self._of: dict[Team, list[Game]] = defaultdict(list)
        for g in self.games:
            for name in (g.home, g.away):
                self._of[g.league, name].append(g)
        self._names = {team: _official(team) for team in {*known, *self._of}}
        self._forms = {team: self._all_forms(said) for team, said in self._names.items()}
        self._exact = {team: {*forms, *filter(None, map(BM.words, _nick(team)))} for team, forms in self._forms.items()}
        self._plain = {team: {N.plain(x).lower() for x in (*said, *_bare(team))} for team, said in self._names.items()}
        self._begins: dict[str, set[Team]] = defaultdict(set)      # the first two letters of a word, or initials -> teams
        for team, forms in self._exact.items():
            for form in forms:
                for i, w in enumerate(form):
                    self._begins[w[:2]].add(team)
                    if w[0] == "u" and len(w) > 4:                  # UConn is Connecticut
                        self._begins[w[1:3]].add(team)
                    for j in range(i + 2, len(form) + 1):
                        self._begins["".join(x[0] for x in form[i:j])].add(team)
                self._begins[f"u{form[0][0]}"].add(team)
        self._found: dict[str, frozenset[Team]] = {}

    @staticmethod
    def _all_forms(said: tuple[str, ...]) -> tuple[BM.Name, ...]:
        forms = [w for w in map(BM.words, said) if w]
        return tuple(dict.fromkeys((*forms, tuple(dict.fromkeys(w for form in forms for w in form))))) or (("?",),)

    def names_of(self, team: Team) -> tuple[str, ...]:
        """What the slip may call this team: its names and its nicknames."""
        return (*self._names.get(team, ()), *_nick(team))

    @staticmethod
    def _said(name: str) -> tuple[str, BM.Name]:
        """(the first letter of a word left out, the other words): "B. Dortmund" is ("b", ("dortmund",))."""
        said = BM.words(_FIRST_FC.sub("", name))
        return (said[0], said[1:]) if len(said) > 1 and len(said[0]) == 1 and not said[0].isdigit() else ("", said)

    def fits(self, name: str) -> frozenset[Team]:
        """The teams that this name can stand for. Word for word it is one club's, and then no other's of that country."""
        if name not in self._found:
            self._found[name] = self._fits(name)
        return self._found[name]

    def _fits(self, name: str) -> frozenset[Team]:
        whole, (letter, said) = BM.words(name), self._said(name)
        if not said or len(said) > 7:
            return frozenset()
        maybe = set().union(*(self._begins.get(x, ()) for w in said for x in {w[:2], w, w.rstrip("u")}))
        players = {team for team in maybe if team[0] in TENNIS}
        out = {team for team in maybe - players if N.plain(name).lower() in self._plain[team]}       # "Paris FC" is not PSG, "Paris" can be
        out |= self._others({team for team in maybe - players if said in self._exact[team]}, out)
        if not set(said) <= _NO_NAME:
            words = " ".join(said) if letter else _FIRST_FC.sub("", name)
            out |= self._others({x for x in maybe - players if BM.same_team(self._names[x], words, x[0])}, out)
        if letter:
            out = {x for x in out if any(w[0] == letter and w not in said for form in self._exact[x] for w in form)}
        return frozenset(out | {x for x in players if _player(self._forms[x][0], whole)})

    def _others(self, teams: set[Team], better: set[Team]) -> set[Team]:
        """Those of these teams whose country has no team that fits better, or only the same club in another competition."""
        taken = defaultdict(set)
        for team in better:
            taken[_place(team[0])].update(self._forms[team])
        return {x for x in teams if (have := taken.get(_place(x[0]))) is None or have & set(self._forms[x])}

    def strange(self, team: Team, name: str, other: Team | None, tight: bool = False) -> str:
        """The first word beside this team's name that can't be explained, so that the text may mean something else. ``other``: the team it
        plays. ``tight``: the pick stands right beside the name."""
        said = self._said(name)[1]
        if team[0] in TENNIS or said in self._exact[team]:
            return ""
        loose = team[0] not in ("nba", "ncaab", "nations")
        rival = {w for form in self._exact.get(other, ()) for w in form} if other else set()
        for w in min((BM._compare(form, said, loose)[2] for form in self._forms[team]), key=len):
            if w in _SAFE or w in _COUNTRY and name.lower().rstrip(" )").endswith(w):
                continue
            if tight or other is None or w in rival or w not in _MORE:
                return w
        return ""

    def between(self, home: str, away: str) -> list[tuple[Game, bool]]:
        """The matches of two teams, each with True if the text has them the other way round. If several fit, those whose names have no
        word too many, and are those of the text word for word, come before the others."""
        ours, theirs = self.fits(home), self.fits(away)
        found: dict[tuple[int, int], list[tuple[Game, bool]]] = defaultdict(list)
        for team in ours:
            for g in self._of.get(team, ()):
                one, two = (g.league, g.home), (g.league, g.away)
                other = two if team == one else one
                if other in theirs:
                    odd = bool(self.strange(team, home, other)) + bool(self.strange(other, away, team))
                    same = (self._said(home)[1] in self._exact[team]) + (self._said(away)[1] in self._exact[other])
                    found[-odd, same].append((g, team != one))
        return found[max(found)] if found else []

    def match(self, home: str, away: str) -> bool:
        """For ``slip_text.read``: whether these are the names of a match, with no word too many."""
        for g, turned in self.between(home, away):
            one, two = (g.league, g.away if turned else g.home), (g.league, g.home if turned else g.away)
            if not self.strange(one, home, two) and not self.strange(two, away, one):
                return True
        return False

    def _alone(self, name: str) -> set[Team]:
        if name.strip().upper() in NBA_TEAMS:                      # "MIN", "WAS" and "DEN" are words too
            return set()
        mine = {team for team in self.fits(name) if not self.strange(team, name, None)}
        return ({team for team in mine if N.plain(name).lower() in self._plain[team]} or
                {team for team in mine if self._said(name)[1] in self._exact[team]} or mine)

    def also(self, team: Team, name: str) -> str:
        """Another club of the same country that this name can stand for: "Madrid" is Real Madrid and Atletico Madrid."""
        for x in sorted(self.fits(name) - {team}):
            if _place(x[0]) == _place(team[0]) and not set(self._forms[x]) & set(self._forms[team]) and not self.strange(x, name, None):
                if not any(set(a) <= set(b) or set(b) <= set(a) for a in self._forms[x] for b in self._forms[team]) or x[0] == team[0]:
                    return shown(*x)
        return ""

    def team(self, name: str) -> bool:
        """For ``slip_text.read``: whether this is the name of a team, with no word too many."""
        return bool(self._alone(name))

    def known(self, name: str) -> bool:
        """Whether the app knows a team of this name, whatever it plays."""
        return any(not self.strange(team, name, ("", "")) for team in self.fits(name))

    def of(self, name: str) -> list[tuple[Game, bool]]:
        """The matches of one team, each with True if it plays away."""
        return [(g, (g.league, g.home) != team) for team in self._alone(name) for g in self._of.get(team, ())]


# ---------------------------------------------------------------- one pick
@dataclass(frozen=True)
class Checked:
    leg: T.Leg
    state: str
    game: Game | None = None
    side: str = ""                      # the pick, as ``slip_text`` writes it, for the teams as the app has them
    prob: float | None = None
    source: str = ""                    # APP or ODDS
    market: float | None = None         # what the bookmakers' odds say, if the number is the app's and FAR from it
    row: dict | None = None             # the pool's row of this pick: it can go into the Builder
    why: str = ""                       # no number: the reason
    notes: tuple[str, ...] = ()         # what the user should look at
    better: dict | None = None          # the app's strongest pick of this match, if it is likelier

    @property
    def level(self) -> str:
        """"weak", "doubtful" or "good"; empty without a number."""
        return "" if self.prob is None else "weak" if self.prob < WEAK else "doubtful" if self.prob < USUAL else "good"


_TURNED = {"home": "away", "away": "home", "dc1x": "dcx2", "dcx2": "dc1x"}
RESULTS = ("home", "draw", "away", "dc1x", "dc12", "dcx2")
# the pool's side of a football pick, and of the pick that is its other side
_SAME = {**{x: x for x in (*RESULTS, "btts")}, "over0.5": "o05", "over1.5": "o15", "over2.5": "o25", "under3.5": "u35", "under4.5": "u45",
         "under5.5": "u55", "h1over0.5": "h1o05"}
_REST = {"under0.5": "o05", "under1.5": "o15", "under2.5": "o25", "over3.5": "u35", "over4.5": "u45", "over5.5": "u55", "nobtts": "btts",
         "h1under0.5": "h1o05"}
_LINE = re.compile(r"(h1)?(over|under)(\d+\.5)")


def words(side: str, game: Game | None = None, leg: T.Leg | None = None) -> str:
    """The pick in words: "Everton or draw (X2)"."""
    home, away = game.teams if game else (leg.home, leg.away or "the other team") if leg else ("Home", "Away")
    if m := _LINE.fullmatch(side):
        unit = "" if game and game.sport != "Soccer" else " goals"
        return f"{m[2].title()} {m[3]}{unit or ' points'}{' in the first half' if m[1] else ''}"
    return {"home": f"{home} to win", "away": f"{away} to win", "draw": "Draw", "dc1x": f"{home} or draw (1X)",
            "dcx2": f"{away} or draw (X2)", "dc12": "No draw (12)", "btts": "Both teams to score",
            "nobtts": "Both teams to score: No"}.get(side, "")


@dataclass(frozen=True)
class Numbers:
    """The numbers that the app has, by match: the pool's rows, and the games with bookmakers' odds (``price_check``)."""
    pool: dict[str, dict[str, dict]]
    odds: dict[str, dict]

    @classmethod
    def of(cls, pool: pd.DataFrame, football: pd.DataFrame | None = None, nba: pd.DataFrame | None = None) -> Numbers:
        rows: dict[str, dict[str, dict]] = defaultdict(dict)
        for r in pool.to_dict("records"):
            rows[r["match_key"]][str(r["key"]).rpartition(":")[2]] = r
        odds = {} if football is None else {f"{r['league']}:{r['game_id']}": r for r in football.to_dict("records")}
        return cls(dict(rows), odds | ({} if nba is None else {f"nba:{r['game_id']}": r for r in nba.to_dict("records")}))


def _app(game: Game, side: str, rows: dict[str, dict]) -> tuple[float, dict | None] | None:
    """The app's own chance of a pick, and the pool's row if it is one of the app's picks."""
    if game.sport == "Soccer":
        if side in _SAME:
            r = rows.get(_SAME[side])
            return r and (float(r["prob"]), r)
        r = rows.get(_REST.get(side, ""))
        return r and (1 - float(r["prob"]), None)
    if side in ("home", "away"):
        r = rows.get("pick")
        return r and ((float(r["prob"]), r) if r["side"] == side else (1 - float(r["prob"]), None))
    r, m = rows.get("points"), _LINE.fullmatch(side)
    points = A.points_line(r["side"]) if r else None
    if not (points and m and not m[1] and points[1] == float(m[3])):
        return None
    return (float(r["prob"]), r) if points[0] == m[2] else (1 - float(r["prob"]), None)


def _market(game: Game, side: str, g: dict | None) -> float | None:
    """The chance of a pick that the bookmakers' stored odds stand for."""
    m = _LINE.fullmatch(side)
    if game.sport == "NCAAB":
        if not m or m[1] or not game.total_line:
            return None
        over = float(norm.cdf((game.total_line - float(m[3])) / playable.SD_TOTAL))
        return over if m[2] == "over" else 1 - over
    if not g or m and m[1]:
        return None

    def has(what: str) -> bool:
        return g.get(what) is not None and pd.notna(g[what])
    if m:
        kind = {"Soccer": ("Goals over/under", "goals"), "NBA": ("Total points", "total_mu")}.get(game.sport)
        return C.chance(kind[0], g, m[2], float(m[3]))[0] if kind and has(kind[1]) else None
    if game.sport == "NBA":
        return C.chance("Winner", g, side)[0] if side in ("home", "away") and has("p_home") else None
    parts = {"dc1x": "home_draw", "dc12": "home_away", "dcx2": "draw_away"}.get(side, side)
    return C.chance("Match result", g, parts)[0] if side in RESULTS and has("p_home") else None


def number(game: Game, side: str, numbers: Numbers, now: datetime) -> tuple[float | None, str, float | None, dict | None, str]:
    """(chance, its source, the bookmakers' chance if it is FAR from the app's, the pool's row, why there is no number)."""
    own, market = _app(game, side, numbers.pool.get(game.key, {})), _market(game, side, numbers.odds.get(game.key))
    if own:
        return own[0], APP, market if market is not None and abs(market - own[0]) >= FAR else None, own[1], ""
    if market is not None:
        return market, ODDS, None, None, ""
    football, line, soon = game.sport == "Soccer", _LINE.fullmatch(side), game.t - pd.Timestamp(now) < SOON
    if football and side in (*_SAME, *_REST) or not football and side in ("home", "away"):
        why = ("The app has no number for this match." if soon or football and side not in RESULTS else
               "Not yet: the app works out who wins about a day and a half before kick-off.")
    elif line and game.sport in ("NBA", "NCAAB") and not line[1]:
        why = ("The app has no bookmaker's line for this game." if soon else
               "Not yet: this needs the bookmakers' lines, which usually come the day before the game.")
    else:
        why = "The app has no number for this kind of pick."
    return None, "", None, None, why


def _result(game: Game, side: str, halftime: Callable[[Game], float | None]) -> str:
    """WON, LOST or VOID for a match that is over, by the app's own rules (``accumulator._leg_status``); ENDED if that can't be told."""
    code, other = _SAME.get(side), False
    if game.sport == "Soccer" and code is None:
        code, other = _REST.get(side), True
    if game.sport != "Soccer":
        code, line = side if side in ("home", "away") else None, _LINE.fullmatch(side)
        if line and not line[1] and game.sport != "Tennis" and None not in (game.home_score, game.away_score):       # sets are no games
            return WON if (game.home_score + game.away_score > float(line[3])) == (line[2] == "over") else LOST
    if code is None:
        return ENDED
    stored = {"status": game.status, "home_score": game.home_score, "away_score": game.away_score}
    first = halftime(game) if code == "h1o05" else None
    at = game.league, game.game_id
    said = A._leg_status({"key": f"{game.key}:{code}", "side": code}, {at: stored}, {} if first is None else {at: first},
                         {game.game_id: stored})
    return {"won": LOST if other else WON, "lost": WON if other else LOST, "void": VOID}.get(said, ENDED)


def _no_halftime(game: Game) -> float | None:
    return None


def halftimes(db_path: Path | None = None) -> Callable[[Game], float | None]:
    """The goals of a match's first half, if they are stored."""
    def look(game: Game) -> float | None:
        r = read_sql("SELECT home_ht + away_ht AS h1 FROM league_halftime WHERE league = ? AND game_id = ?",
                     (game.league, game.game_id), path=db_path)
        return None if r.empty else _float(r["h1"].iloc[0])
    return look


def _date(day: date) -> str:
    return f"{day:%a %b} {day.day}"


def _day(t: pd.Timestamp) -> str:
    return _date(t.tz_convert(A.GH))


def _choose(leg: T.Leg, found: list[tuple[Game, bool]], now: datetime) -> tuple[Game | None, bool, str, Game | None]:
    """(match, turned, problem, the next one of the same teams): the one that the slip means. Its day decides; without a day it is the
    next match of these teams."""
    if not found:
        return None, False, UNKNOWN, None
    said = pd.Timestamp(leg.day, tz=A.GH) + timedelta(minutes=leg.minute or 0) if leg.day else None

    def days_off(x: tuple[Game, bool]) -> int:
        return abs((x[0].t.tz_convert(A.GH).date() - said.date()).days)
    if said is not None:
        fewest = min(map(days_off, found))
        near = sorted((x for x in found if days_off(x) == fewest), key=lambda x: abs(x[0].t - said) if leg.minute is not None else x[0].t)
        if fewest > 1:
            return *near[0], DAY, None
    else:
        near = sorted((x for x in found if x[0].status == "scheduled" and x[0].t > now), key=lambda x: x[0].t) or sorted(
            found, key=lambda x: x[0].t, reverse=True)

    def who(x: tuple[Game, bool]) -> tuple:
        g, turned = x
        return g.sport, frozenset((g.home, g.away)) if leg.away else g.away if turned else g.home
    if len(set(map(who, near))) > 1:
        return None, False, WHICH, None
    return *near[0], "", near[1][0] if said is None and leg.away and len(near) > 1 and near[1][0].t > now else None


def _unclear(leg: T.Leg, strange: str) -> str:
    """Why a pick was not read."""
    if strange:
        return (f"The app can't tell what \"{strange}\" beside the team means. It can be another bet, or the women's, youth or second team "
                "of the club.")
    return {T.NONE: "There is no pick beside this match.",
            T.ORDER: "It isn't clear which pick belongs to which match. Write each pick on the line of its match."}.get(
                leg.problem, f"The app has no number for \"{leg.said}\"." if leg.said else "The pick isn't clear.")


def one(leg: T.Leg, fixtures: Fixtures, numbers: Numbers, now: datetime,
        halftime: Callable[[Game], float | None] = _no_halftime) -> Checked:
    """One pick of the slip: its match, how it stands, and its number."""
    found = fixtures.between(leg.home, leg.away) if leg.away else fixtures.of(leg.home)
    game, turned, problem, again = _choose(leg, found, now)
    if problem == UNKNOWN:
        both = [x for x in (leg.home, leg.away) if x]
        new = " and ".join(f"\"{x}\"" for x in both if not fixtures.known(x))
        return Checked(leg, UNKNOWN, why=f"The app doesn't know {new}. It may not cover the competition, or your slip writes the name in "
                       "another way." if new else f"The app has no match of {' and '.join(both)} in the coming month.")
    if problem == WHICH:
        fit = sorted({f"{g.match} ({g.competition})" for g, _ in found})
        return Checked(leg, WHICH, why=f"More than one match fits: {'; '.join(fit[:3])}. Write both teams in full, and the day.")
    if problem == DAY:
        return Checked(leg, DAY, game, why=f"Your slip says {_date(leg.day)}, but the app has {game.match} on {_day(game.t)}. That is "
                                           "another match, so there is no number.")
    ours = (game.league, game.away if turned else game.home), (game.league, game.home if turned else game.away)
    strange = fixtures.strange(ours[0], leg.home, ours[1] if leg.away else None, leg.tight)
    if leg.away and not strange:
        strange = fixtures.strange(ours[1], leg.away, ours[0], leg.tight)
    side = leg.pick
    if not side and leg.problem == T.WORDS and leg.away:                # "Tottenham to win" on a slip that writes "Spurs"
        said = {T.read_pick(leg.said, a, b) for a in fixtures.names_of(ours[0]) for b in fixtures.names_of(ours[1])} - {""}
        side = said.pop() if len(said) == 1 else ""
    if strange or not side:
        ahead = not strange and game.status == "scheduled" and game.t > now
        return Checked(leg, UNREAD, game, why=_unclear(leg, strange), better=_better(game, None, numbers) if ahead else None)
    side = _TURNED.get(side, side) if turned else side
    notes = _notes(leg, game, turned, now, again)
    for name, team in zip((leg.home, leg.away), ours, strict=True):
        if name and (other := fixtures.also(team, name)):
            notes = (f"\"{name}\" can also be {other}. The app took {shown(*team)}.", *notes)
    if game.status in A.NO_RESULT and game.status != "final_et":
        off = {"postponed": "This match was moved.", "cancelled": "This match was called off."}
        return Checked(leg, VOID, game, side, notes=notes, why=off.get(game.status, "This match has no result."))
    if game.status in ("final", "final_et"):
        return Checked(leg, _result(game, side, halftime), game, side, notes=notes)
    if game.status != "scheduled" or game.timed and game.t <= now:
        return Checked(leg, STARTED, game, side, notes=notes, why="This match has started. The app's chances are for before the kick-off.")
    prob, source, market, row, why = number(game, side, numbers, now)
    return Checked(leg, OPEN, game, side, prob, source, market, row, why, notes, _better(game, prob, numbers))


def _notes(leg: T.Leg, game: Game, turned: bool, now: datetime, again: Game | None) -> tuple[str, ...]:
    """What may show that the slip means another match."""
    out, start = [], game.t.tz_convert(A.GH)
    named = set(BM.words(leg.said)) & {w for x in (leg.home, leg.away) for w in BM.words(x)}
    if turned and leg.away and leg.pick in _TURNED and not named:
        out.append(f"The app has {game.teams[0]} at home. The pick was read for {leg.home}, the first team on your slip.")
    said = pd.Timestamp(leg.day or start.date(), tz=A.GH) + timedelta(minutes=leg.minute or 0)
    if leg.day and start.date() != said.date():
        out.append(f"Your slip says {_date(leg.day)}, the app has {_day(game.t)}. Check that it is the same match.")
    elif leg.minute is not None and game.timed and abs((start - said).total_seconds()) > 5400:
        out.append(f"Your slip says {said:%H:%M}, the app has {start:%H:%M}. Check that it is the same match.")
    if again:
        out.append(f"These teams meet again on {_day(again.t)}. If your slip means that match, write its day.")
    elif not leg.day and game.t - pd.Timestamp(now) > timedelta(days=3):
        out.append(f"Your slip has no day. This is the next match of {'these teams' if leg.away else leg.home} in the app.")
    return tuple(out)


def _better(game: Game, prob: float | None, numbers: Numbers) -> dict | None:
    """The app's likeliest pick of the match that pays something (``accumulator.MIN_ODDS``), if it is likelier than this one."""
    rows = pd.DataFrame(numbers.pool.get(game.key, {}).values())
    if rows.empty or prob is not None and prob >= USUAL:
        return None
    rows = rows[(A.worth(rows) >= A.MIN_ODDS) & (rows["prob"] >= WEAK) & (rows["prob"] > (prob or 0))]
    return rows.sort_values("prob", ascending=False, kind="stable").iloc[0].to_dict() if len(rows) else None


# ---------------------------------------------------------------- the whole slip
@dataclass(frozen=True)
class Report:
    slip: T.Slip
    legs: tuple[Checked, ...]
    other_side: str = ""                # a word for women's, youth or simulated matches in the text

    def __len__(self) -> int:
        return len(self.legs)


def check(text: str, fixtures: Fixtures, numbers: Numbers, now: datetime,
          halftime: Callable[[Game], float | None] = _no_halftime) -> Report:
    """Read a pasted slip and look up every pick."""
    slip = T.read(text, fixtures.match, fixtures.team, pd.Timestamp(now).tz_convert(A.GH).date())
    said = NOT_FIRST.search(text[:T.LONGEST])
    return Report(slip, tuple(one(leg, fixtures, numbers, now, halftime) for leg in slip.legs), said[0] if said else "")


@dataclass(frozen=True)
class Total:
    prob: float | None                  # that every pick wins; None if that can't be told
    at_most: float | None               # and then: it can't be higher than this
    why: str = ""
    odds: float | None = None           # of the slip, as it says or as its picks multiply
    weakest: int | None = None          # which pick is the least likely
    without: float | None = None        # the chance of the others together

    @property
    def fair(self) -> float | None:
        """The odds at which such a slip would just pay for itself."""
        return 1 / self.prob if self.prob else None


def together(legs: Iterable[Checked], grid_fn: Callable | None = None) -> tuple[float | None, float | None, str]:
    """(the chance that all of these win, the highest it can be, why the first is not known). Picks of different matches count as
    independent, those of one football match go through the app's score model where it can link them (``linked_legs``)."""
    legs = [x for x in legs if x.state != VOID]
    if any(x.state == LOST for x in legs):
        return 0.0, 0.0, ""
    by_match: dict[str, list[Checked]] = defaultdict(list)
    unknown = [x for x in legs if x.state != WON and x.prob is None]
    for x in legs:
        if x.state == OPEN and x.prob is not None:
            by_match[x.game.key].append(x)
    if not by_match:
        return (1.0, 1.0, "") if not unknown and legs else (None, None, "None of the picks has a number.")
    prob, most, apart = 1.0, 1.0, False
    for key, same in by_match.items():
        same = list({x.side: x for x in same}.values())                  # the same pick twice is one
        most *= min(x.prob for x in same)
        if len(same) == 1:
            prob *= same[0].prob
            continue
        rows = pd.DataFrame([{"match_key": key, "match": x.game.match, "sport": x.game.sport, "side": (x.row or {}).get("side"),
                              "prob": x.prob, "price": None} for x in same])
        try:
            linked = A.combine(rows, grid_fn)["prob"]
            prob, most = prob * linked, most / min(x.prob for x in same) * linked
        except ValueError:
            apart = True
    if unknown or apart:
        said = f"{len(unknown)} of the {len(legs)} picks {'has' if len(unknown) == 1 else 'have'} no number" if unknown else \
            "two picks are of one match and depend on each other"
        return None, most, f"{said[0].upper()}{said[1:]}, so the chance of the whole slip can't be told."
    return prob, prob, ""


def total(report: Report, grid_fn: Callable | None = None) -> Total:
    """The slip as a whole."""
    prob, most, why = together(report.legs, grid_fn)
    given = [x.leg.odds for x in report.legs]
    odds = report.slip.odds
    if odds is None and given and all(given) and len({x.game.key if x.game else i for i, x in enumerate(report.legs)}) == len(given):
        odds = math.prod(given)
    open_ = [i for i, x in enumerate(report.legs) if x.state == OPEN and x.prob is not None]
    weakest = min(open_, key=lambda i: report.legs[i].prob) if len(open_) > 1 else None
    without = None
    if weakest is not None and prob:
        without = together([x for i, x in enumerate(report.legs) if i != weakest], grid_fn)[0]
    return Total(prob, most, why, odds, weakest, without)


def picks(report: Report) -> pd.DataFrame:
    """The picks of the slip that are the app's own too, as rows of the pool in the order of the slip: they can go into the Builder."""
    rows = {x.row["key"]: x.row for x in report.legs if x.state == OPEN and x.row}
    return pd.DataFrame(rows.values())


def safer(report: Report) -> pd.DataFrame:
    """The same matches, each with one pick of the app: the slip's own if it is ``USUAL`` or likelier, or if the app has none that is
    likelier; else the app's likeliest (``_better``)."""
    rows: dict[str, dict] = {}
    for x in report.legs:
        if x.state not in (OPEN, UNREAD):
            continue
        r = x.better if x.better else x.row
        if r and r["prob"] >= WEAK and r["prob"] > rows.get(x.game.key, {"prob": 0})["prob"]:
            rows[x.game.key] = r
    return pd.DataFrame(rows.values())
