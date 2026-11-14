"""Read-only comparison of saved model predictions with bookmaker moneyline prices.

* Predictions are only SELECTed - never regenerated or updated.
* Only equivalent markets are compared: the model's P(home team wins the game) with the game
  moneyline. Spread / totals / first-half markets are never compared with it.
* Only odds captured BEFORE tipoff are used, from the latest pre-tipoff snapshot of each bookmaker.
* A probability difference is descriptive. It is not a betting recommendation or guaranteed value.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nba_edge.db import read_sql
from nba_edge.markets import config
from nba_edge.markets.ingest import load_quotes
from nba_edge.markets.markets import MODEL_COMPARABLE
from nba_edge.markets.odds_math import market_summary

MARKET = MODEL_COMPARABLE["home_win_prob"]  # 'moneyline'


def latest_market_by_bookmaker(quotes: pd.DataFrame, market_key: str, pre_tipoff_only: bool = True) -> list[dict]:
    """Latest snapshot per bookmaker for one game and market, with its summary."""
    q = quotes[quotes["market_key"] == market_key]
    if pre_tipoff_only:
        q = q[q["pre_tipoff"] == 1]
    out = []
    for book, d in q.groupby("bookmaker"):
        last_sid = d.sort_values(["captured_at_utc", "sid"])["sid"].iloc[-1]
        snap = d[d["sid"] == last_sid]
        sels = {r.selection: {"decimal_odds": r.decimal_odds, "line": r.line} for r in snap.itertuples()}
        out.append({"bookmaker": book, "snapshot_id": int(last_sid), "captured_at_utc": snap["captured_at_utc"].iloc[0],
                    "provider": snap["provider"].iloc[0], "quotes": sels, "summary": market_summary(market_key, sels)})
    return out


def model_vs_market(db_path: Path | None = None) -> pd.DataFrame:
    preds = read_sql("SELECT prediction_id, game_id, game_date, tipoff_utc, model_version, model_kind, home_team, "
                     "away_team, home_win_prob, created_at, settled_at FROM predictions WHERE game_id IS NOT NULL "
                     "ORDER BY prediction_id", path=db_path)
    rows = []
    stale_after = pd.Timedelta(minutes=config.stale_minutes())
    now = pd.Timestamp.now(tz="UTC")
    for p in preds.itertuples():
        quotes = load_quotes(db_path, p.game_id)
        books = latest_market_by_bookmaker(quotes, MARKET) if not quotes.empty else []
        base = {"prediction_id": p.prediction_id, "game_id": p.game_id, "game_date": p.game_date,
                "matchup": f"{p.away_team} @ {p.home_team}", "model_version": p.model_version,
                "model_kind": p.model_kind, "model_home_prob": p.home_win_prob, "market": MARKET}
        if not books:
            n_post = int((quotes["pre_tipoff"] == 0).sum()) if not quotes.empty else 0
            rows.append({**base, "bookmaker": None, "note": "no pre-tipoff moneyline odds"
                         + (f" ({n_post} post-tipoff quotes ignored)" if n_post else "")})
            continue
        for b in books:
            s = b["summary"]
            implied = s["implied"].get("home")
            novig = s["no_vig"]["home"] if s["no_vig"] else None
            age = now - pd.Timestamp(b["captured_at_utc"])
            rows.append({**base, "bookmaker": b["bookmaker"], "provider": b["provider"],
                         "captured_at_utc": b["captured_at_utc"], "home_odds": b["quotes"].get("home", {}).get("decimal_odds"),
                         "away_odds": b["quotes"].get("away", {}).get("decimal_odds"),
                         "implied_home_prob": implied, "no_vig_home_prob": novig, "overround": s["overround"],
                         "diff_pp_vs_no_vig": (p.home_win_prob - novig) * 100 if novig is not None else None,
                         "market_status": s["status"], "stale": age > stale_after,
                         "odds_after_prediction": pd.Timestamp(b["captured_at_utc"]) > pd.Timestamp(p.created_at),
                         "note": s["problem"] or ""})
    return pd.DataFrame(rows)
