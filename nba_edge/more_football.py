"""The football markets beyond the list of picks, in one place for the rest of the app: those that follow from the goals of a match
(``football_markets``) and those on corners, cards, shots, goal times and players (``stats_markets``).

A row for the lists carries where its chance comes from: ``football_markets.SOURCE`` or ``STATS``."""

from __future__ import annotations

import os
from collections.abc import Iterable
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import football_markets as G
from nba_edge import stats_markets as S

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
STATS = "match numbers"
GROUPS = G.GROUPS + S.GROUPS
can_link, masks, matches, now = G.can_link, G.masks, G.matches, G.now       # only those that follow from the final score can join another leg
# or be followed during the match


def known(side) -> bool:
    """Whether this is one of these markets."""
    return G.known(side) or S.known(side)


def source(side: str) -> str:
    return STATS if S.known(side) else G.SOURCE


def name(side: str) -> str:
    """The market, as the user's own list of SportyBet's markets calls it."""
    return S.of(side).name if S.known(side) else G.MARKETS[side].name


def group(side: str) -> str:
    return S.of(side).group if S.known(side) else G.MARKETS[side].group


def player(side: str) -> str | None:
    """The player that a pick is about, if it is about one."""
    p = S.parse(side)
    return p[2] if p else None


def describe(side: str, match: str) -> tuple[str, str]:
    """(market to find, outcome to pick) of a pick in plain words."""
    if not S.known(side):
        return G.describe(side, match)
    home, _, away = (match or "").partition(" vs ")
    return S.describe(side, home or "home team", away or "away team")


def result(side: str, home, away, first: tuple | None = None, facts: dict | None = None) -> str:
    """"won", "lost", "void" or "pending", from the score after 90 minutes, the score at half-time and the match's own numbers."""
    return S.result(side, home, away, facts) if S.known(side) else G.result(side, home, away, first)


def picks(match_keys: Iterable[str], pool: pd.DataFrame, db_path: Path | None = None, goals: bool = True, stats: bool = True) -> pd.DataFrame:
    """Every one of these markets of the matches as rows like those of the ``pool``, without a price; only the ones from ``goals`` or from the
    match's ``stats`` if the other is off."""
    from nba_edge.accumulator import COLS
    keys = list(dict.fromkeys(match_keys))
    out = [G.picks(keys, pool, db_path)] if goals else []
    if stats:
        out.append(pd.DataFrame(_stats(keys, pool, db_path), columns=COLS))
    out = [x for x in out if len(x)]
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=COLS)


def _stats(keys: list[str], pool: pd.DataFrame, db_path: Path | None) -> list[dict]:
    from nba_edge.leagues import match_stats
    numbers = match_stats.saved(keys, db_path)
    rows = []
    for key, r, grid, shown in G.grids([k for k in keys if k in numbers], pool, db_path):
        home, _, away = str(r["match"]).partition(" vs ")
        for code, (label, p) in S.offers(S.Before(numbers[key], grid, G.first_half_share(grid, shown.get("h1o05")))).items():
            rows.append({"key": f"{key}:{code}", "match_key": key, "sport": "Soccer", "competition": r["competition"], "match": r["match"], "t": r["t"],
                         "market": label.replace("{home}", home).replace("{away}", away), "side": code, "prob": p, "price": np.nan, "source": STATS})
    return rows


def with_picked(pool: pd.DataFrame, keys: Iterable[str], db_path: Path | None = None) -> pd.DataFrame:
    """The ``pool`` with those of the picked ``keys`` that are such markets, at its end. Without any it is the same table."""
    keys = [k for k in dict.fromkeys(keys) if isinstance(k, str)]
    pool = G.with_picked(pool, keys, db_path)
    have = set(pool["key"]) if len(pool) else set()
    asked = [k for k in keys if k not in have and S.known(k.rpartition(":")[2])]
    return G.append(pool, picks([k.rpartition(":")[0] for k in asked], pool, db_path, goals=False), asked) if asked else pool
