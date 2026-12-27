"""Backtest of every rule: overall, by season, phase, stage, recency, price, line, match conditions and team. Writes CSV files."""
from __future__ import annotations

import argparse
from dataclasses import asdict
from pathlib import Path

import numpy as np
import pandas as pd

from . import stats
from .rules import evaluate

PRICE_BANDS = [(1.10, 1.30), (1.30, 1.50), (1.50, 1.80), (1.80, 2.10), (2.10, 2.50), (2.50, 99)]


def context(g: pd.DataFrame) -> pd.DataFrame:
    """What was known before each game: rest, form of the schedule, the stage of the season and the size of the lines."""
    long = pd.concat([g[["game_id", "date", "season", s]].rename(columns={s: "team"}).assign(side=s) for s in ("home", "away")])
    long = long.sort_values(["team", "date"])
    long["rest"] = long.groupby(["team", "season"]).date.diff().dt.days - 1
    r = long.pivot(index="game_id", columns="side", values="rest").reindex(g.game_id)
    c = pd.DataFrame({"game_id": g.game_id.to_numpy(), "rest_home": r.home.to_numpy(), "rest_away": r.away.to_numpy()}, index=g.index)
    m = g.date.dt.month
    c["stage"] = np.select([g.phase != "regular", m.isin([10, 11, 12]), m.isin([1, 2])], ["playoffs and play-in", "early (Oct-Dec)", "middle (Jan-Feb)"],
                           "late (Mar onwards)")
    # the two seasons that Covid moved: by the share of the team's games instead of the month
    moved = g.season.isin(["2019-20", "2020-21"]) & (g.phase == "regular")
    rank = g[moved].groupby("season").cumcount() / g[moved].groupby("season").game_id.transform("size")
    c.loc[rank.index, "stage"] = np.select([rank < 0.38, rank < 0.75], ["early (Oct-Dec)", "middle (Jan-Feb)"], "late (Mar onwards)")
    s = g.sp.abs()
    c["favourite"] = np.select([g.sp < 0, g.sp > 0], ["home favourite", "away favourite"], None)
    c["handicap_size"] = pd.cut(s, [-0.1, 3, 6, 9.5, 60], labels=["0-3 (close)", "3.5-6", "6.5-9.5", "10+ (strong favourite)"]).astype(object)
    c["total_size"] = pd.cut(g.tot, [0, 204.5, 214.5, 224.5, 234.5, 400], labels=["under 205", "205-214.5", "215-224.5", "225-234.5", "235+"]).astype(object)
    b2h, b2a = c.rest_home == 0, c.rest_away == 0
    c["back_to_back"] = np.select([b2h & b2a, b2h, b2a], ["both teams", "home team only", "away team only"], "neither")
    d = c.rest_home - c.rest_away
    c["rest"] = np.select([c.rest_home.isna() | c.rest_away.isna(), d >= 2, d <= -2, d == 0], ["first game", "home rested 2+ days more", "away rested 2+ days more",
                                                                                                "same rest"], "one day apart")
    c["neutral"] = np.where(g.neutral, "neutral court", "home court")
    return c


def breakdowns(g, ctx, rules, res, odds) -> pd.DataFrame:
    rows = []
    day = g.date.to_numpy()

    def put(rule, dim, bucket, mask):
        m = np.asarray(mask) & res[rule.key].notna().to_numpy()
        if m.any():
            rows.append({"rule": rule.key, "dimension": dim, "bucket": bucket} | stats.summary(res[rule.key].to_numpy()[m], odds[rule.key].to_numpy()[m], day[m]))

    masks = [("season", v, (g.season == v).to_numpy()) for v in g.season.unique()]
    masks += [("phase", v, (g.phase == v).to_numpy()) for v in ("regular", "playoffs", "play-in")]
    for dim in ("stage", "favourite", "handicap_size", "total_size", "back_to_back", "rest", "neutral"):
        masks += [(dim, v, (ctx[dim] == v).to_numpy()) for v in ctx[dim].dropna().unique()]
    masks += [("team playing", t, ((g.home == t) | (g.away == t)).to_numpy()) for t in sorted(g.home.unique())]
    for rule in rules:
        for dim, b, m in masks:
            put(rule, dim, b, m)
        o = odds[rule.key]
        if rule.basis == "price":
            for lo, hi in PRICE_BANDS:
                put(rule, "price", f"{lo:.2f}-{hi - 0.01:.2f}" if hi < 99 else "2.50+", ((o.round(4) >= lo) & (o.round(4) < hi)).to_numpy())
        have = np.flatnonzero(res[rule.key].notna())
        for n in (5, 10, 20, 50, 100):
            m = np.zeros(len(g), bool)
            m[have[-n:]] = True
            put(rule, "last games", f"last {n}", m)
    return pd.DataFrame(rows)


def main(games: Path, out: Path) -> None:
    g = pd.read_parquet(games)
    rules, res, odds = evaluate(g)
    ctx = context(g)
    out.mkdir(parents=True, exist_ok=True)
    day = g.date.to_numpy()
    rows = []
    for r in rules:
        k = res[r.key].notna()
        s = stats.summary(res[r.key], odds[r.key], day, reps=2000)
        per = pd.DataFrame({"s": g.season[k], "r": res[r.key][k]})
        per = per[per.r != 0.5].groupby("s").r.agg(["mean", "size"])
        per = per[per["size"] >= 100]
        s |= {"first_game": str(g.date[k].min().date()), "last_game": str(g.date[k].max().date()), "seasons": int(per.shape[0]),
              "season_win_low": per["mean"].min(), "season_win_high": per["mean"].max(), "season_win_sd": per["mean"].std(),
              "season_sd_expected_by_chance": float(np.sqrt((per["mean"].mean() * (1 - per["mean"].mean()) / per["size"]).mean()))}
        pr = pd.DataFrame({"s": g.season, "p": np.where(res[r.key] == 1, odds[r.key] - 1, np.where(res[r.key] == 0.5, 0, -1))})[odds[r.key].notna() & k]
        if len(pr):
            y = pr.groupby("s").p.agg(["mean", "size"])
            y = y[y["size"] >= 100]
            s |= {"seasons_with_price": len(y), "seasons_in_profit": int((y["mean"] > 0).sum()), "worst_season_roi": y["mean"].min(), "best_season_roi": y["mean"].max()}
        rows.append(asdict(r) | s)
    o = pd.DataFrame(rows)
    o["p_adjusted"] = stats.bh(o.p_value)
    o.to_csv(out / "market_summary.csv", index=False)
    breakdowns(g, ctx, rules, res, odds).to_csv(out / "market_breakdowns.csv", index=False)
    res.assign(game_id=g.game_id).to_parquet(out / "_results.parquet")
    odds.assign(game_id=g.game_id).to_parquet(out / "_odds.parquet")
    ctx.to_parquet(out / "_context.parquet")
    print(o[["key", "basis", "selections", "win_pct", "win_lo", "win_hi", "avg_odds", "roi", "roi_lo", "roi_hi", "seasons_in_profit", "seasons_with_price", "season_win_low",
             "season_win_high"]].round(3).to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--games", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    v = a.parse_args()
    main(v.games, v.out)
