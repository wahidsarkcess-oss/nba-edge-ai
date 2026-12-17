"""Market movement per bookmaker (never mixing bookmakers).

For each fixture x market x bookmaker x selection:
    earliest captured price    first snapshot WE captured (not necessarily the market's opening price)
    feed-reported opening      the provider's own ``opening_odds`` / ``opening_spread`` field, shown only
                               when the raw payload contains it (attributed to the provider, unverified)
    latest pregame price       last snapshot captured before tipoff
    decision-time / closing    as selected by the time-aligned engine for a given prediction
Price change, % change, implied-probability change, and no-vig change (when both sides exist in both
snapshots). For spreads the line is reported alongside the price: a price move at a different line is
not like-for-like.
"""

from __future__ import annotations

import json
from pathlib import Path

import pandas as pd

from nba_edge.db import read_sql
from nba_edge.markets.ingest import load_quotes
from nba_edge.markets.odds_math import market_summary

TRACKED = (("moneyline", "home"), ("moneyline", "away"), ("spread", "home"), ("spread", "away"))


def _snap_table(q: pd.DataFrame, market: str) -> list[dict]:
    snaps = []
    for sid, d in q[q["market_key"] == market].groupby("sid"):
        sels = {r.selection: {"decimal_odds": float(r.decimal_odds), "line": r.line} for r in d.itertuples()}
        snaps.append({"snapshot_id": int(sid), "captured_at_utc": d["captured_at_utc"].iloc[0], "quotes": sels,
                      "summary": market_summary(market, sels)})
    return sorted(snaps, key=lambda s: (s["captured_at_utc"], s["snapshot_id"]))


def feed_opening(db_path: Path | None, snapshot_ids: list[int]) -> dict:
    """{(market_key, selection): (opening_odds, opening_line)} from the provider's raw payload, if present."""
    if not snapshot_ids:
        return {}
    raw = read_sql(f"SELECT raw_payload FROM odds_snapshots WHERE snapshot_id IN ({','.join('?' * len(snapshot_ids))}) "
                   "ORDER BY captured_at_utc", tuple(snapshot_ids), path=db_path)
    names = {"2way": "moneyline", "spread": "spread"}
    out = {}
    for payload in raw["raw_payload"]:
        try:
            p = json.loads(payload)
        except ValueError:
            continue
        if not isinstance(p, dict):
            continue
        for key, val in _espn_opening(p).items():   # ESPN's own "open" price (shape differs from the NBA feed)
            out.setdefault(key, val)
        for m in p.get("markets") or []:
            mk = names.get(m.get("name"))
            for o in m.get("outcomes") or []:
                if mk and o.get("opening_odds") not in (None, "") and (mk, o.get("type")) not in out:
                    try:
                        out[(mk, o.get("type"))] = (float(o["opening_odds"]),
                                                    float(o["opening_spread"]) if o.get("opening_spread") is not None
                                                    else None)
                    except (TypeError, ValueError):
                        pass
    return out


ESPN_MARKETS = {"moneyline": ("moneyline", ("home", "away")), "pointSpread": ("spread", ("home", "away")),
                "total": ("total", ("over", "under"))}


def _espn_line(text) -> float | None:
    try:
        return float(str(text).lstrip("ouOU+"))
    except (TypeError, ValueError):
        return None


def _espn_opening(p: dict) -> dict:
    """{(market, selection): (decimal_odds, line)} from an ESPN odds payload's ``open`` prices (attributed to
    ESPN / its bookmaker, unverified)."""
    from nba_edge.markets.providers.espn import american_to_decimal
    out = {}
    for name, (mk, sels) in ESPN_MARKETS.items():
        block = p.get(name)
        if not isinstance(block, dict):
            continue
        for sel in sels:
            op = (block.get(sel) or {}).get("open") if isinstance(block.get(sel), dict) else None
            if not isinstance(op, dict):
                continue
            dec = american_to_decimal(op.get("odds"))
            if dec:
                out[(mk, sel)] = (dec, _espn_line(op.get("line")) if op.get("line") not in (None, "") else None)
    return out


def movement_table(game_id: str, db_path: Path | None = None, pre_tipoff_only: bool = True,
                   decision: dict | None = None, closing: dict | None = None) -> pd.DataFrame:
    """One row per bookmaker x tracked (market, selection). ``decision`` / ``closing`` map
    bookmaker -> snapshot_id chosen by the time-aligned engine (optional)."""
    q = load_quotes(db_path, game_id)
    if q.empty:
        return pd.DataFrame()
    if pre_tipoff_only:
        q = q[q["pre_tipoff"] == 1]
    rows = []
    for book, qb in q.groupby("bookmaker"):
        opening = feed_opening(db_path, sorted(qb["sid"].unique().tolist()))
        for market, sel in TRACKED:
            snaps = _snap_table(qb, market)
            snaps = [s for s in snaps if sel in s["quotes"]]
            if not snaps:
                continue
            first, last = snaps[0], snaps[-1]
            f, l_ = first["quotes"][sel], last["quotes"][sel]
            nv0 = first["summary"]["no_vig"][sel] if first["summary"]["no_vig"] else None
            nv1 = last["summary"]["no_vig"][sel] if last["summary"]["no_vig"] else None

            def pick(choice):
                sid = (choice or {}).get(book)
                s = next((x for x in snaps if x["snapshot_id"] == sid), None)
                return (s["quotes"][sel]["decimal_odds"], s["captured_at_utc"]) if s else (None, None)
            d_odds, d_ts = pick(decision)
            c_odds, c_ts = pick(closing)
            op = opening.get((market, sel))
            moved = len(snaps) >= 2
            rows.append({
                "bookmaker": book, "market": market, "selection": sel, "snapshots": len(snaps),
                "feed_opening_odds": op[0] if op else None, "feed_opening_line": op[1] if op else None,
                "earliest_captured_odds": f["decimal_odds"], "earliest_line": f["line"],
                "earliest_captured_at_utc": first["captured_at_utc"],
                "latest_pregame_odds": l_["decimal_odds"], "latest_line": l_["line"],
                "latest_captured_at_utc": last["captured_at_utc"],
                "decision_odds": d_odds, "decision_captured_at_utc": d_ts,
                "closing_odds": c_odds, "closing_captured_at_utc": c_ts,
                # movement needs two observations; one snapshot is "not observed", not "no movement"
                "price_change": (l_["decimal_odds"] - f["decimal_odds"]) if moved else None,
                "price_change_pct": ((l_["decimal_odds"] / f["decimal_odds"] - 1) * 100) if moved else None,
                "implied_prob_change_pp": ((1 / l_["decimal_odds"] - 1 / f["decimal_odds"]) * 100) if moved else None,
                "no_vig_change_pp": ((nv1 - nv0) * 100 if moved and nv0 is not None and nv1 is not None else None),
                "line_changed": (f["line"] != l_["line"]) if (market == "spread" and moved) else None,
            })
    return pd.DataFrame(rows)


def price_history(game_id: str, db_path: Path | None = None, pre_tipoff_only: bool = True) -> pd.DataFrame:
    q = load_quotes(db_path, game_id)
    if pre_tipoff_only and not q.empty:
        q = q[q["pre_tipoff"] == 1]
    return q
