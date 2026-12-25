"""Finding a match in the accumulator pool, for the Booking Codes page: search, sport, competition, days and pages.

The pool (``accumulator.pool``) is the only source, and its rows are shown as they are: nothing is predicted, rated or looked up
at a bookmaker here, so a match in this list is no fixture that a bookmaker has confirmed. ``booking.workflow`` does that later.

The pool has a row for every selection, so a football match comes eight times or more. Here every match is listed once, under the
pool's own ``match_key``, with those of its selections that were found. Days are days in Ghana.
"""

from __future__ import annotations

import re
from collections.abc import Iterable, Iterator
from datetime import datetime
from itertools import product

import pandas as pd

from nba_edge import accumulator as A
from nba_edge import sportybet_names as N
from nba_edge.search import norm

SIZES = (40, 80, 120)                                                        # matches on one page
ANY_DAY = "All available"
DAYS = {"Today": 1, "Next 3 days": 3, "Next 7 days": 7, ANY_DAY: None}       # how many days in Ghana, today being the first
_SPORTS = {"Soccer": "Football", "NCAAB": "College basketball"}              # the others are shown as they are stored
_BETWEEN = re.compile(r"[\s/@|–—-]+")                                         # what stands between two words: "Arsenal-Chelsea"
_SIDES = ("over", "under")
_LINE = re.compile(r"\d+ \d+")                                               # "2.5", as _plain() writes it
_RESULTS = (["to", "win"], ["win"], ["or", "draw"])                          # what follows the name of a team in a pick
_HALF_DAY = pd.Timedelta(hours=12)
_NOBODY = {"", "tbd", "tba", "to be decided", "to be determined"}            # a team that is not known yet, as _plain() writes it
_UNNAMED = {"match": "", "competition": "", "market": ""}


def sport_name(sport: str) -> str:
    """The name to show for one of the pool's sports."""
    return _SPORTS.get(sport, sport)


def _plain(text) -> str:
    return norm(N.plain(str(text)))


def shown(rows: pd.DataFrame) -> pd.DataFrame:
    """Selections of the pool with the names the app shows. A name that is missing is empty."""
    rows = rows.fillna(_UNNAMED)
    return N.rows(rows).assign(t=pd.to_datetime(rows["t"], utc=True))


def listed(pool: pd.DataFrame, lowest: float) -> pd.DataFrame:
    """The pool's selections with a chance of ``lowest`` or more, the soonest match first and in a match the likeliest selection
    first. Names are those the app shows. ``text`` is what the search looks at, with these names and the stored ones: the teams, "#",
    the competition and the sport, "~", the selection. A match that the pool has under two keys (see ``same``) is listed once, or
    twice if it has two kick-offs."""
    rows = pool.drop_duplicates("key")
    rows = rows[rows["prob"] >= lowest].fillna(_UNNAMED)
    out = shown(rows)
    about = [out["match"], rows["match"], out["competition"], rows["competition"], rows["sport"].map(sport_name),
             out["market"], rows["market"]]
    plain = {x: _plain(x) for column in about for x in column.unique()}              # a match and a league come many times
    text = ["{} | {} # {} | {} | {} ~ {} | {}".format(*(plain[x] for x in r)) for r in zip(*about, strict=True)]
    out = out.assign(text=pd.Series(text, index=out.index, dtype="str"))
    out = out.sort_values(["t", "competition", "match", "match_key", "prob"], ascending=[True, True, True, True, False])
    once, of = out.drop_duplicates("match_key"), same(rows)
    again = once.assign(match=[of[k][0] for k in once["match_key"]]).duplicated(["match", "t"])
    return out[~out["match_key"].isin(once.loc[again, "match_key"])].reset_index(drop=True)


def _teams(shown: str, stored: str) -> list[set[str]]:
    """What the home team and the away team of a match are called: by the app, and in the pool, which writes "Away @ Home" for some
    sports. Nothing for a match without two names."""
    names = [shown.split(" vs "), stored.split(" @ ")[::-1] if " @ " in stored else stored.split(" vs ")]
    return [set(map(_plain, team)) - _NOBODY for team in zip(*names, strict=True)] if all(len(x) == 2 for x in names) else []


def same(pool: pd.DataFrame) -> dict[str, list[str]]:
    """{match key: the match keys of that match}, nearly always only its own. A code can have only one pick of a match, also of one
    that the pool has under two keys. That is so if the same two teams of a sport play within half a day, by the names that are shown
    or by the stored ones, or if a team has two matches of a competition with the same kick-off: the other team is then spelled in two
    ways. A team's name alone says nothing across competitions, because England and Chile both have an Everton. A selection can have
    another kick-off than the rest of its match (see ``accumulator``), so every one counts."""
    rows = pool.drop_duplicates(["match_key", "t"])
    of, latest = {k: [k] for k in rows["match_key"]}, {}
    for r in shown(rows).assign(stored=rows["match"].fillna("")).sort_values("t").itertuples():
        teams, league = _teams(r.match, r.stored), r.match_key.partition(":")[0]
        pairs = [(r.sport, frozenset(two)) for two in product(*teams) if len(set(two)) == 2]
        for about in [*pairs, *((league, r.t, name) for team in teams for name in team)]:
            other, t = latest.get(about, (r.match_key, r.t))
            if of[other] is not of[r.match_key] and r.t - t < _HALF_DAY:      # later than that they meet again
                of[other] += of[r.match_key]
                of.update(dict.fromkeys(of[r.match_key], of[other]))
            latest[about] = r.match_key, r.t
    return of


def until(days: int | None, now: datetime) -> pd.Timestamp | None:
    """The end of the last of so many days in Ghana, today being the first; None for all days."""
    return None if days is None else pd.Timestamp(now).tz_convert(A.GH).normalize() + pd.Timedelta(days=days)


def last_day(days: int, now: datetime) -> str:
    """That last day, in words: "Sun Dec 27"."""
    day = until(days, now) - pd.Timedelta(days=1)
    return f"{day:%a %b} {day.day}"


def _wanted(words: str) -> Iterator[str]:
    """What to look for in ``text``, for each word of a search. A side and its line belong to the selection and are looked for only
    there, so that "under 2.5" does not find Sunderland's Over 2.5. The team of a result does too: "Celtics to win" is not the other
    team. Any other word can be a part of any name."""
    parts = [x for x in map(_plain, _BETWEEN.split(words)) if x]
    for i, word in enumerate(parts):
        side = parts[i - 1] + " " if i and parts[i - 1] in _SIDES else ""
        if word in _SIDES:
            yield rf"~.*\b{word}\b"
        elif _LINE.fullmatch(word):
            yield rf"~.*\b{side}{word}\b"
        elif word.isdigit() and side:
            yield rf"~.*\b{side}{word}"                       # "over 14" may become "over 141.5"
        elif word.isdigit() and len(word) == 1:
            yield rf"^[^~]*\b{word}"                          # "Ligue 1" is not every match with an Over 1.5
        elif any(parts[i + 1:i + 1 + len(x)] == x for x in _RESULTS):
            yield rf"#.*{word}"
        else:
            yield rf"\b{word}" if word[0].isdigit() else word


def find(rows: pd.DataFrame, now: datetime, words: str = "", competitions: Iterable[str] = (), days: int | None = None) -> pd.DataFrame:
    """Those of the ``listed`` selections that have not started and fit every filter and every word (see ``_wanted``); capitals, accents
    and punctuation don't matter."""
    fits = rows["t"] > pd.Timestamp(now)
    if (end := until(days, now)) is not None:
        fits &= rows["t"] < end
    if competitions := list(competitions):
        fits &= rows["competition"].isin(competitions)
    for what in _wanted(words):
        fits &= rows["text"].str.contains(what)
    return rows[fits]


def pages(matches: int, size: int) -> int:
    return max(1, -(-matches // size))


def page(rows: pd.DataFrame, number: int, size: int) -> dict[str, list[dict]]:
    """{match key: its found selections} for one page of matches, counted from 1."""
    keys = rows["match_key"].drop_duplicates().iloc[(number - 1) * size:number * size]
    out: dict[str, list[dict]] = {k: [] for k in keys}
    for r in rows[rows["match_key"].isin(out)].to_dict("records"):
        out[r["match_key"]].append(r)
    return out
