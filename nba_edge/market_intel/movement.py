"""Market movement and bookmaker disagreement for one NBA game (read-only, one bookmaker at a time).

Per bookmaker x market x selection:
    opening        the feed's own opening price where the payload carries one (ESPN "open", the NBA feed's
                   opening_odds); attributed to the provider, not verified by us
    earliest       the first price we captured
    current        the latest price captured before tipoff (for a finished game this is the closing price)
    line move      for spreads and totals the line can move; a price change at a different line is not
                   like-for-like, so the line is shown beside every price
Across bookmakers at the latest pre-tipoff prices: the range of margin-free probabilities at the most common
line ("disagreement"), and the model's probability beside the consensus.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nba_edge.markets.ingest import load_quotes
from nba_edge.markets.movement import feed_opening
from nba_edge.markets.odds_math import market_summary

TRACKED = {"moneyline": ("home", "away"), "spread": ("home", "away"), "total": ("over", "under")}


def _snaps(qb: pd.DataFrame, market: str) -> list[dict]:
    out = []
    for sid, d in qb[qb["market_key"] == market].groupby("sid"):
        sels = {r.selection: {"decimal_odds": float(r.decimal_odds), "line": r.line} for r in d.itertuples()}
        out.append({"sid": int(sid), "at": str(d["captured_at_utc"].iloc[0]), "quotes": sels,
                    "summary": market_summary(market, sels)})
    return sorted(out, key=lambda s: (s["at"], s["sid"]))


def _fair(s: dict, sel: str):
    nv = s["summary"].get("no_vig")
    return nv.get(sel) if nv else None


def book_movement(game_id: str, db_path: Path | None = None, quotes: pd.DataFrame | None = None) -> pd.DataFrame:
    q = load_quotes(db_path, game_id) if quotes is None else quotes
    if q.empty:
        return pd.DataFrame()
    q = q[q["pre_tipoff"] == 1]
    rows = []
    for book, qb in q.groupby("bookmaker"):
        opening = feed_opening(db_path, sorted(int(x) for x in qb["sid"].unique()))
        for market, sels in TRACKED.items():
            snaps = _snaps(qb, market)
            for sel in sels:
                ss = [s for s in snaps if sel in s["quotes"]]
                if not ss:
                    continue
                first, last = ss[0], ss[-1]
                f, l_ = first["quotes"][sel], last["quotes"][sel]
                op = opening.get((market, sel))
                moved = len(ss) >= 2
                fa, fb = _fair(first, sel), _fair(last, sel)
                rows.append({
                    "bookmaker": book, "market": market, "selection": sel, "snapshots": len(ss),
                    "opening_odds": op[0] if op else None, "opening_line": op[1] if op else None,
                    "earliest_odds": f["decimal_odds"], "earliest_line": f["line"], "earliest_at": first["at"],
                    "current_odds": l_["decimal_odds"], "current_line": l_["line"], "current_at": last["at"],
                    "price_change": (l_["decimal_odds"] - f["decimal_odds"]) if moved else None,
                    "line_move": ((l_["line"] - f["line"]) if moved and f["line"] is not None
                                  and l_["line"] is not None else None),
                    "fair_change_pp": ((fb - fa) * 100 if moved and fa is not None and fb is not None
                                       and f["line"] == l_["line"] else None),
                    "opening_to_current_line": ((l_["line"] - op[1]) if op and op[1] is not None
                                                and l_["line"] is not None else None),
                })
    return pd.DataFrame(rows)


def disagreement(moves: pd.DataFrame, game_id: str, db_path: Path | None = None,
                 quotes: pd.DataFrame | None = None, model: dict | None = None) -> pd.DataFrame:
    """Range of margin-free probabilities across bookmakers at their latest pre-tipoff price, at the most
    common line. ``model`` maps (market, selection, line) -> probability where available."""
    q = load_quotes(db_path, game_id) if quotes is None else quotes
    if q.empty:
        return pd.DataFrame()
    q = q[q["pre_tipoff"] == 1]
    out = []
    for market, sels in TRACKED.items():
        latest = []
        for book, qb in q.groupby("bookmaker"):
            ss = [s for s in _snaps(qb, market) if s["summary"].get("no_vig")]
            if ss:
                latest.append((book, ss[-1]))
        if not latest:
            continue
        lines = pd.Series([s["summary"].get("line") for _, s in latest])
        modal = lines.mode().iloc[0] if lines.notna().any() else None
        same = [(b, s) for b, s in latest if s["summary"].get("line") == modal or modal is None]
        sel = sels[0]
        fairs = [s["summary"]["no_vig"][sel] for _, s in same]
        m = (model or {}).get((market, sel, modal))
        out.append({"market": market, "selection": sel, "line": modal, "books": len(same),
                    "fair_min": min(fairs), "fair_max": max(fairs), "fair_median": float(pd.Series(fairs).median()),
                    "spread_pp": (max(fairs) - min(fairs)) * 100, "model_prob": m,
                    "model_minus_consensus_pp": (m - float(pd.Series(fairs).median())) * 100 if m is not None else None,
                    "other_lines": int(len(latest) - len(same))})
    return pd.DataFrame(out)
