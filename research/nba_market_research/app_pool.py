"""The app's own settled NBA predictions by market, and a read-only label for the picks it already makes.

``label_pool`` is a prototype for the proposal: it takes the table of ``nba_edge.accumulator.pool`` as it is, adds columns and changes nothing.
It never adds, removes, reorders or re-rates a pick.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats

POOL_COLUMNS = ("key", "match_key", "sport", "competition", "match", "t", "market", "side", "prob", "price", "source")
MIN_PRICED, MIN_SEASONS = 1000, 5
NO_BET, WATCH, SUPPORTED, NOT_COVERED = "NO BET", "WATCH", "SUPPORTED", "not covered"


def settled(db: Path) -> pd.DataFrame:
    c = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    return pd.read_sql("SELECT * FROM market_settlements WHERE status = 'settled' ORDER BY game_date, game_id", c)


def by_market(s: pd.DataFrame) -> pd.DataFrame:
    s = s.copy()
    s["r"] = s.result.map({"win": 1.0, "loss": 0.0, "push": 0.5})
    s["o"] = s.decimal_odds.where(s.units.notna())
    names = {("legacy", "moneyline"): "Winner, model v004", ("legacy", "spread"): "Handicap, model v004", ("legacy", "total"): "Total, model v004", ("v2", "total"): "Total, model m001"}
    s["name"] = [names.get(k, " ".join(k)) for k in zip(s.source, s.market)]
    rows = []

    def put(name, cut, d):
        k = d.r.notna()
        if k.any():
            x = d[k]
            rows.append({"predictions": name, "cut": cut} | stats.summary(x.r, x.o, x.game_date.to_numpy(), reps=2000) | {"mean_stated_chance": float(x.model_prob.mean()), "mean_clv": float(x.clv.mean()), "clv_known": int(x.clv.notna().sum())})

    for n, d in s.groupby("name", sort=False):
        d = d[(d.source != "v2") | (d.tier != "NO BET")]
        put(n, "all", d)
        if "Winner" in n:
            put(n, "pick is the bookmaker's favourite (price under 2.00)", d[d.o < 2])
            put(n, "pick is the bookmaker's underdog (price 2.00 or more)", d[d.o >= 2])
            for lo, hi in ((0.5, 0.6), (0.6, 0.7), (0.7, 0.8), (0.8, 1.01)):
                put(n, f"stated chance {lo:.0%} to {min(hi, 1):.0%}", d[(d.model_prob >= lo) & (d.model_prob < hi)])
    return pd.DataFrame(rows)


def evidence(summary: pd.DataFrame) -> dict:
    """{rule: label} from the research table. SUPPORTED needs a profit whose whole 95% range is above zero at stored prices, on enough bets and
    seasons, after the correction for many tests. WATCH: the range includes zero. Everything else, and everything without prices: NO BET."""
    out = {}
    for r in summary.to_dict("records"):
        enough = (r.get("priced") or 0) >= MIN_PRICED and (r.get("seasons_with_price") or 0) >= MIN_SEASONS
        if r["basis"] != "price" or not enough or not np.isfinite(r.get("roi", np.nan)):
            out[r["key"]] = NO_BET
        elif r["roi_lo"] > 0 and r["p_adjusted"] < 0.05:
            out[r["key"]] = SUPPORTED
        else:
            out[r["key"]] = WATCH if r["roi_hi"] > 0 else NO_BET
    return out


def label_pool(pool: pd.DataFrame, labels: dict) -> pd.DataFrame:
    """The same rows in the same order with ``evidence`` and ``evidence_why``. Only NBA winners are covered; other sports get no opinion."""
    missing = [c for c in POOL_COLUMNS if c not in pool]
    if missing:
        raise ValueError(f"not a pool table, missing {missing}")
    lab, why = [], []
    for sport, side, price in zip(pool.sport, pool.side, pool.price):
        if sport != "NBA" or side not in ("home", "away"):
            lab.append(NOT_COVERED)
            why.append("")
            continue
        if price is None or not np.isfinite(float(price)) or float(price) <= 1:
            lab.append(NO_BET)
            why.append("no price stored, so it can't be judged")
            continue
        rule = "winner_favourite" if float(price) < 2 else "winner_underdog"
        lab.append(labels.get(rule, NO_BET))
        why.append({NO_BET: "this kind of pick lost money since 2013-14", WATCH: "no proven profit since 2013-14", SUPPORTED: "held up since 2013-14"}[lab[-1]])
    return pool.assign(evidence=lab, evidence_why=why)


def main(db: Path, out: Path) -> None:
    d = by_market(settled(db))
    d.to_csv(out / "app_predictions_by_market.csv", index=False)
    e = evidence(pd.read_csv(out / "market_summary.csv"))
    (out / "market_evidence.json").write_text(json.dumps(e, indent=1))
    print(d[["predictions", "cut", "selections", "wins", "losses", "win_pct", "priced", "avg_odds", "profit_units", "roi", "roi_lo", "roi_hi", "mean_stated_chance", "mean_clv"]].round(3).to_string())
    print({k: v for k, v in e.items() if v != NO_BET})


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--db", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    v = a.parse_args()
    main(v.db, v.out)
