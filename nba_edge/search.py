"""App-wide search: pages by name or purpose, NBA teams by name, nickname or code, and the stored predictions of
any team or tennis player whose name matches. Pure functions over the navigation list and stored rows (read-only;
nothing is predicted, scored or saved here)."""

from __future__ import annotations

import re
import unicodedata
from collections.abc import Iterable, Mapping

import pandas as pd

from nba_edge import sportybet_names as N

MIN_CHARS = 2
MAX_PAGES = 8


def norm(s) -> str:
    """Lower case, accents removed, punctuation as spaces: 'Atlético  Madrid!' -> 'atletico madrid'."""
    s = unicodedata.normalize("NFKD", str(s or "")).encode("ascii", "ignore").decode()
    return " ".join(re.sub(r"[^a-z0-9]+", " ", s.lower()).split())


def _tokens(query: str) -> list[str]:
    return norm(query).split()


def _prefix_hit(token: str, words: list[str]) -> bool:
    return any(w.startswith(token) for w in words)


def pages(query: str, nav: Iterable[Mapping[str, str]], limit: int = MAX_PAGES) -> list[dict]:
    """Pages whose title, section or description has a word starting with every word of the query, best first:
    a title that starts with the query, then title words, then section, then description."""
    tokens = _tokens(query)
    if len(norm(query)) < MIN_CHARS:
        return []
    scored = []
    for order, page in enumerate(nav):
        fields = [(norm(page.get("title")).split(), 3), (norm(page.get("section")).split(), 2),
                  (norm(page.get("help")).split(), 1)]
        score = 0
        for t in tokens:
            best = max((w for words, w in fields if _prefix_hit(t, words)), default=0)
            if not best:
                break
            score += best
        else:
            if norm(page.get("title")).startswith(norm(query)):
                score += 10
            scored.append((-score, order, dict(page)))
    seen, out = set(), []
    for _, _, page in sorted(scored, key=lambda x: (x[0], x[1])):
        if page.get("path") not in seen:   # a page listed in two centres appears once
            seen.add(page.get("path"))
            out.append(page)
    return out[:limit]


def nba_teams(query: str, names: Mapping[str, str]) -> list[str]:
    """NBA tricodes matching the query: the exact code ('lal'), or every word starting a word of the full name
    ('lakers', 'los angeles', 'golden st')."""
    q = norm(query)
    if len(q) < MIN_CHARS:
        return []
    tokens = q.split()
    out = []
    for code, name in names.items():
        words = norm(name).split()
        if q == code.lower() or all(_prefix_hit(t, words) for t in tokens):
            out.append(code)
    return out


def tennis(query: str, rows: pd.DataFrame, now: pd.Timestamp) -> pd.DataFrame:
    """Tennis picks (``leagues.tennis.picks``) of the matches whose players' names have a word starting with every word of
    the query ('alcaraz', 'jannik sin', 'zverev vs de jong'): the matches to come first, then the latest."""
    tokens = [t for t in _tokens(query) if t not in ("vs", "v")]
    if rows.empty or not tokens or len(norm(query)) < MIN_CHARS:
        return rows.iloc[0:0]
    p = rows[[all(_prefix_hit(t, norm(f"{a} {b}").split()) for t in tokens) for a, b in zip(rows["home_name"], rows["away_name"])]]
    ahead = p["t"] > now
    return pd.concat([p[ahead].sort_values("t", kind="stable"), p[~ahead].sort_values("t", ascending=False, kind="stable")])


def predictions(query: str, rows: pd.DataFrame, codes: Iterable[str] = ()) -> pd.DataFrame:
    """Stored prediction rows for the query: NBA games of the matched team codes, and any game (football too)
    whose home or away name contains the query; football teams are found under ESPN's name and SportyBet's.
    Upcoming games first (soonest first), then settled ones (latest first). The rows are returned unchanged."""
    q = norm(query)
    if rows is None or rows.empty or len(q) < MIN_CHARS:
        return rows.iloc[0:0] if rows is not None else pd.DataFrame()
    codes = set(codes)
    hit = pd.Series(False, index=rows.index)
    for named in (rows, N.rows(rows)):
        for side in ("home", "away"):
            hit |= named[side].map(norm).str.contains(q, regex=False)
    if codes:
        nba = rows["sport"] == "NBA"
        hit |= nba & (rows["home"].isin(codes) | rows["away"].isin(codes))
    found = rows[hit]
    settled = found["status"] == "settled"
    return pd.concat([found[~settled].sort_values("start_utc", kind="stable"),
                      found[settled].sort_values("start_utc", ascending=False, kind="stable")])
