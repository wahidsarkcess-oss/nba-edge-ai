"""Trial: does the Dixon-Coles score model estimate Both Teams to Score better than the goals screener?

Read-only. For every three-way football competition, games from ``--since`` on are predicted in weekly blocks:
the score model is fitted on games before the block, and the screener's estimate (league rate plus the screen
adjustment) already uses only earlier games. Both are scored on the same games (Brier and log loss), with a
paired bootstrap on the difference. Nothing is changed in the app.

Usage: python scripts/btts_trial.py --db nba_edge.db --since 2026-08-01 --out btts_trial.json
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def score(y, p) -> dict:
    y, p = np.asarray(y, float), np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return {"brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))}


def run(db: Path, since: str, block_days: int = 7) -> dict:
    from nba_edge.leagues import LEAGUES, dixon_coles as dc, goals
    from nba_edge.leagues.store import load_games
    rows = []
    for league, conf in LEAGUES.items():
        if not conf.get("three_way"):
            continue
        scr = goals.screen_league(league, db)
        if scr.empty:
            continue
        g = load_games(league, db, finals_only=True).dropna(subset=["home_score", "away_score"])
        g = g.assign(neutral=g["neutral"].fillna(0).astype(int))
        test = g[g["game_date"] >= since]
        if test.empty:
            continue
        start = pd.Timestamp(test["game_date"].min())
        end = pd.Timestamp(test["game_date"].max())
        for b in pd.date_range(start, end, freq=f"{block_days}D"):
            blk = test[(pd.to_datetime(test["game_date"]) >= b)
                       & (pd.to_datetime(test["game_date"]) < b + pd.Timedelta(days=block_days))]
            if blk.empty:
                continue
            f = dc.fit(g, b)
            if f is None:
                continue
            for r in blk.itertuples():
                if not (f.known(r.home_id) and f.known(r.away_id)):
                    continue
                grid = f.grid(r.home_id, r.away_id, int(r.neutral))
                rows.append({"league": league, "game_id": r.game_id, "game_date": r.game_date,
                             "p_dc": float(grid[1:, 1:].sum()),
                             "y": int(r.home_score > 0 and r.away_score > 0)})
        print(league, len(rows), flush=True)
    d = pd.DataFrame(rows)
    scr_all = goals.screen(db_path=db)[["league", "game_id", "p_btts", "btts_mean", "passes"]]
    d = d.merge(scr_all, on=["league", "game_id"], how="inner").dropna(subset=["p_btts", "p_dc"])
    out = {"games": int(len(d)), "leagues": int(d["league"].nunique()), "since": since,
           "through": str(d["game_date"].max()), "actual_rate": float(d["y"].mean()),
           "screener": score(d["y"], d["p_btts"]), "score_model": score(d["y"], d["p_dc"]),
           "league_rate": score(d["y"], d["btts_mean"]),
           "mean_estimate": {"screener": float(d["p_btts"].mean()), "score_model": float(d["p_dc"].mean())}}
    diff = (d["p_dc"] - d["y"]) ** 2 - (d["p_btts"] - d["y"]) ** 2
    rng = np.random.default_rng(11)
    boots = [float(rng.choice(diff.to_numpy(), len(diff)).mean()) for _ in range(2000)]
    out["brier_diff_score_model_minus_screener"] = {"mean": float(diff.mean()),
                                                    "ci95": [float(np.percentile(boots, 2.5)),
                                                             float(np.percentile(boots, 97.5))]}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", required=True, type=Path)
    ap.add_argument("--since", default="2026-08-01")
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args(argv)
    res = run(a.db, a.since)
    text = json.dumps(res, indent=2)
    print(text)
    if a.out:
        a.out.write_text(text)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
