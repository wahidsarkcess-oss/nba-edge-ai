"""Does anything that looked good hold up? Opening lines, walk-forward choice, overfitting, calibration and a search through conditions."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import settle as S
from . import stats

MIN_TRAIN, MIN_CELL = 3, 300


def money(res, odds):
    return pd.DataFrame({c: S.profit(res[c], odds[c]) for c in res.columns if odds[c].notna().any()}, index=res.index)


def opening(g: pd.DataFrame) -> pd.DataFrame:
    """The same blind rules at the opening line (2013-14 to 2021-22), and how far the line then moved their way until the close."""
    o = g[g.sp_open.notna() & g.tot_open.notna()]
    day, a = o.date.to_numpy(), S.ASSUMED
    fav = np.where(o.sp_open < 0, 1, np.where(o.sp_open > 0, 0, np.nan))
    h, aw, T = o.hs.to_numpy(), o.as_.to_numpy(), (o.hs + o.as_).to_numpy()
    home, away = S.handicap(h, aw, o.sp_open), S.handicap(aw, h, -o.sp_open)
    move = (o.sp_open - o.sp).to_numpy()                       # above 0: the home team's opening handicap was the better one
    rows = []
    for name, r, clv in (("handicap_favourite", np.where(fav == 1, home, np.where(fav == 0, away, np.nan)), np.where(fav == 1, move, np.where(fav == 0, -move, np.nan))),
                         ("handicap_underdog", np.where(fav == 1, away, np.where(fav == 0, home, np.nan)), np.where(fav == 1, -move, np.where(fav == 0, move, np.nan))),
                         ("handicap_home", home, move), ("handicap_away", away, -move),
                         ("total_over", S.total(T, o.tot_open, True), (o.tot - o.tot_open).to_numpy()),
                         ("total_under", S.total(T, o.tot_open, False), (o.tot_open - o.tot).to_numpy())):
        s = stats.summary(r, np.where(np.isnan(r), np.nan, a), day, reps=2000)
        rows.append({"rule": name, "at": "opening line, -110 assumed"} | s | {"points_better_than_the_close": float(np.nanmean(clv))})
        b = clv >= 1.5
        k = stats.summary(np.where(b, r, np.nan), np.where(b, a, np.nan), day, reps=2000)
        rows.append({"rule": name, "at": "only when the opening line beat the close by 1.5+ points (known afterwards only)"} | k
                    | {"points_better_than_the_close": float(np.nanmean(clv[b]))})
    return pd.DataFrame(rows)


def walk_forward(g, p: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Each season the rule with the best return so far is played, chosen on earlier seasons only."""
    s = g.season
    seasons = list(s.unique())
    y = p.groupby(s).mean().loc[seasons]
    n = p.notna().groupby(s).sum().loc[seasons]
    rows, bets = [], []
    for i in range(MIN_TRAIN, len(seasons)):
        past = p[s.isin(seasons[:i])]
        usable = past.notna().sum() >= 1000
        best = past.mean()[usable & (n.loc[seasons[i]] >= 100)].idxmax()
        x = p.loc[s == seasons[i], best].dropna()
        bets.append(x)
        rows.append({"season": seasons[i], "rule_chosen": best, "return_before": past[best].mean(), "bets": len(x), "return_in_season": x.mean()})
    b = pd.concat(bets)
    lo, hi, _ = stats.boot_roi(b.to_numpy(), g.date.loc[b.index].to_numpy())
    full = [c for c in p if (n[c] >= 100).sum() == len(seasons)]
    return pd.DataFrame(rows), {"walk_forward_bets": len(b), "walk_forward_return": float(b.mean()), "walk_forward_range": [lo, hi],
                                "overfitting": stats.pbo(y[full].to_numpy())}


def calibration(g) -> pd.DataFrame:
    """The bookmaker's chance without its margin against what happened, for the favourite."""
    k = g.mlh.notna() & (g.mlh != g.mla)
    x = g[k]
    f = S.fair(x.mlh, x.mla)
    fav = np.maximum(f, 1 - f)
    won = np.where(f > 0.5, x.hs > x.as_, x.as_ > x.hs).astype(float)
    price = np.minimum(x.mlh, x.mla)
    b = pd.cut(fav, [0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 0.85, 0.9, 1.0])
    d = pd.DataFrame({"b": b, "f": fav, "w": won, "p": np.where(won == 1, price - 1, -1.0), "dog": np.where(won == 1, -1.0, np.maximum(x.mlh, x.mla) - 1)})
    r = d.groupby("b", observed=True).agg(games=("w", "size"), stated=("f", "mean"), happened=("w", "mean"), return_favourite=("p", "mean"), return_underdog=("dog", "mean"))
    r[["lo", "hi"]] = [stats.wilson(a * n, n) for a, n in zip(r.happened, r.games)]
    return r.reset_index(names="favourite_chance").astype({"favourite_chance": str})


def search(g, ctx, p: pd.DataFrame) -> tuple[pd.DataFrame, dict]:
    """Every priced rule in every condition known before the game: found on 2013-14 to 2020-21, tried on 2021-22 onwards."""
    keep = ["winner_favourite", "winner_underdog", "winner_home", "winner_away", "handicap_favourite", "handicap_underdog", "handicap_home", "handicap_away",
            "total_over", "total_under"]
    first = (g.season_end <= 2021).to_numpy()
    dims = {d: ctx[d] for d in ("stage", "favourite", "handicap_size", "total_size", "back_to_back", "rest", "neutral")}
    dims["home team"], dims["away team"] = g.home, g.away
    cells = [(d, v, (x == v).to_numpy()) for d, x in dims.items() for v in x.dropna().unique()]
    pairs = [(f"{a[0]} + {b[0]}", f"{a[1]} + {b[1]}", a[2] & b[2]) for i, a in enumerate(cells) for b in cells[i + 1:]
             if a[0] != b[0] and "team" not in a[0].split() and "team" not in b[0].split()]
    day, rows = g.date.to_numpy(), []
    for rule in keep:
        v = p[rule].to_numpy()
        ok = ~np.isnan(v)
        for d, b, m in cells + pairs:
            t, o = m & ok & first, m & ok & ~first
            if t.sum() >= MIN_CELL:
                rows.append({"rule": rule, "condition": d, "value": b, "bets_until_2021": int(t.sum()), "return_until_2021": v[t].mean(), "p_value": stats.p_above(v[t], day[t]),
                             "bets_after": int(o.sum()), "return_after": v[o].mean() if o.any() else np.nan, "p_after": stats.p_above(v[o], day[o]) if o.sum() >= 30 else np.nan})
    r = pd.DataFrame(rows)
    r["p_adjusted"] = stats.bh(r.p_value)
    up = r[r.return_until_2021 > 0]
    u5 = r[(r.p_value < 0.05)]
    info = {"cells_tested": len(r), "in_profit_until_2021": len(up), "of_these_still_in_profit_after": int((up.return_after > 0).sum()),
            "mean_return_after_of_those": float(np.average(up.return_after.fillna(0), weights=up.bets_after)),
            "p_below_0.05_unadjusted": len(u5), "expected_by_chance": round(0.05 * len(r), 1), "p_below_0.05_adjusted": int((r.p_adjusted < 0.05).sum()),
            "unadjusted_finds_still_in_profit_after": int((u5.return_after > 0).sum()),
            "correlation_of_the_two_periods": float(np.corrcoef(r.return_until_2021, r.return_after.fillna(r.return_after.mean()))[0, 1])}
    return r.sort_values("p_value"), info


def main(games: Path, out: Path) -> None:
    g = pd.read_parquet(games)
    res, odds, ctx = (pd.read_parquet(out / f"_{n}.parquet") for n in ("results", "odds", "context"))
    p = money(res.drop(columns="game_id"), odds.drop(columns="game_id"))
    op = opening(g)
    wf, info = walk_forward(g, p)
    cal = calibration(g)
    sr, si = search(g, ctx, p)
    for n, d in (("opening_line_backtest", op), ("walk_forward", wf), ("calibration_winner", cal), ("condition_search", sr)):
        d.to_csv(out / f"{n}.csv", index=False)
    info["condition_search"] = si
    (out / "validation.json").write_text(json.dumps(info, indent=1))
    print(op[["rule", "at", "selections", "win_pct", "roi", "roi_lo", "roi_hi", "points_better_than_the_close"]].round(3).to_string())
    print(wf.round(3).to_string(), "\n", json.dumps(info, indent=1), "\n", cal.round(3).to_string(), "\n", sr.head(15).round(4).to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--games", type=Path, required=True)
    a.add_argument("--out", type=Path, required=True)
    v = a.parse_args()
    main(v.games, v.out)
