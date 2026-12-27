"""The only real SportyBet prices there are: 28 NBA games of 16-18 Dec 2026, read by the app through OddsPapi before tip-off.

They are far too few to show which market won. They do show what each market costs: the margin, and the hit rate a price needs. That is set
against how often the same kind of bet landed since 2013-14. The result is an estimate at the prices of three days, not a historical return.
"""
from __future__ import annotations

import argparse
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from . import settle as S
from . import stats


def load(db: Path) -> pd.DataFrame:
    c = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    q = pd.read_sql("SELECT q.*, f.home_score, f.away_score, f.home_team, f.away_team, f.game_date FROM sharp_quotes q JOIN fixtures f USING(game_id) "
                    "WHERE q.bookmaker IN ('sportybet','pinnacle','betway') AND q.quoted_at_utc < q.tipoff_utc", c)
    ids = set(q[q.bookmaker == "sportybet"].game_id)
    q = q[q.game_id.isin(ids)].copy()
    # the feed files team totals under "total": no NBA game has a line under 170, no team one above it
    q.loc[(q.market == "total") & (q.line < 170), "market"] = "team total"
    q["margin"] = S.margin(q.first_odds, q.second_odds)
    return q


def main_line(d: pd.DataFrame) -> pd.DataFrame:
    """The line of each game whose two prices are closest: the bookmaker's main one."""
    return d.assign(gap=(1 / d.first_odds - 1 / d.second_odds).abs()).sort_values(["game_id", "gap"]).drop_duplicates("game_id")


def ladder(q: pd.DataFrame, g: pd.DataFrame) -> pd.DataFrame:
    """Average SportyBet price of a line that is d points easier than the main one, and how often that bet landed in the games ``g``."""
    rows = []
    miss = (g.hs - g.as_ + g.sp) * np.sign(-g.sp)                            # favourite's margin against the closing handicap
    miss = miss[g.sp != 0].dropna()
    tm = (g.hs + g.as_ - g.tot).dropna()
    sp, to = q[(q.bookmaker == "sportybet") & (q.market == "spread")], q[(q.bookmaker == "sportybet") & (q.market == "total")]
    mains = main_line(sp).set_index("game_id").line, main_line(to).set_index("game_id").line
    for d in (0, 2, 3, 4, 5, 6, 7, 8, 10, 12, 15):
        for name, data, main in (("handicap", sp, mains[0]), ("total", to, mains[1])):
            x = data.assign(main=data.game_id.map(main))
            if name == "handicap":
                fh = x.main < 0                                             # line is the home handicap, first price the home team's
                fav = x[(x.line == x.main + np.where(fh, d, -d))]
                dog = x[(x.line == x.main + np.where(fh, -d, d))]
                pick = {"Favourite": (np.where(fav.main < 0, fav.first_odds, fav.second_odds), miss),
                        "Underdog": (np.where(dog.main < 0, dog.second_odds, dog.first_odds), -miss)}
            else:
                pick = {"Over": (x[x.line == x.main - d].first_odds.to_numpy(), tm), "Under": (x[x.line == x.main + d].second_odds.to_numpy(), -tm)}
            for side, (price, r) in pick.items():
                if len(price) < 10:
                    continue
                w, l = (r > -d).sum(), (r < -d).sum()
                lo, hi = stats.wilson(w, w + l)
                o = float(np.mean(price))
                rows.append({"market": name, "side": side, "points_easier": d, "sportybet_games": len(price), "sportybet_avg_price": o,
                             "hit_rate_needed": float(np.mean(1 / np.asarray(price))), "games": int(w + l), "hit_rate": w / (w + l), "hit_lo": lo, "hit_hi": hi,
                             "estimated_return": w / (w + l) * o - 1, "estimated_return_lo": lo * o - 1, "estimated_return_hi": hi * o - 1})
    return pd.DataFrame(rows)


def against_pinnacle(q: pd.DataFrame) -> pd.DataFrame:
    """What one unit returns on average at the SportyBet or Betway price if Pinnacle's price without its margin is right (same line)."""
    p = q[q.bookmaker == "pinnacle"].copy()
    p["fair1"] = S.fair(p.first_odds, p.second_odds)
    p["k"] = p.line.fillna(0)
    out = []
    for b in ("sportybet", "betway"):
        x = q[q.bookmaker == b].assign(k=lambda d: d.line.fillna(0))
        m = x.merge(p[["game_id", "market", "k", "fair1"]], on=["game_id", "market", "k"])
        for price, f in ((m.first_odds, m.fair1), (m.second_odds, 1 - m.fair1)):
            out.append(pd.DataFrame({"bookmaker": b, "market": m.market, "game_id": m.game_id, "price": price, "fair": f, "value": price * f - 1}))
    return pd.concat(out, ignore_index=True)


def results(q: pd.DataFrame) -> pd.DataFrame:
    """The blind rules at SportyBet's own prices, on the few games there are."""
    b = q[q.bookmaker == "sportybet"].dropna(subset=["home_score", "away_score"])
    rows = []

    def put(market, pick, r, o, d):
        rows.append({"market": market, "pick": pick} | stats.summary(np.asarray(r, float), np.asarray(o, float), d.to_numpy(), reps=0))

    w = b[b.market == "moneyline"].sort_values(["game_date", "game_id"])
    hw = (w.home_score > w.away_score).astype(float)
    f = w.first_odds < w.second_odds
    put("Winner (incl. overtime)", "Favourite", np.where(f, hw, 1 - hw), np.where(f, w.first_odds, w.second_odds), w.game_date)
    put("Winner (incl. overtime)", "Underdog", np.where(f, 1 - hw, hw), np.where(f, w.second_odds, w.first_odds), w.game_date)
    put("Winner (incl. overtime)", "Home team", hw, w.first_odds, w.game_date)
    put("Winner (incl. overtime)", "Away team", 1 - hw, w.second_odds, w.game_date)
    s = main_line(b[b.market == "spread"]).sort_values(["game_date", "game_id"])
    h, a = S.handicap(s.home_score, s.away_score, s.line), S.handicap(s.away_score, s.home_score, -s.line)
    f = s.line < 0
    put("Handicap (incl. overtime)", "Favourite, main line", np.where(f, h, a), np.where(f, s.first_odds, s.second_odds), s.game_date)
    put("Handicap (incl. overtime)", "Underdog, main line", np.where(f, a, h), np.where(f, s.second_odds, s.first_odds), s.game_date)
    t = main_line(b[b.market == "total"]).sort_values(["game_date", "game_id"])
    put("Over/Under (incl. overtime)", "Over, main line", S.total(t.home_score + t.away_score, t.line, True), t.first_odds, t.game_date)
    put("Over/Under (incl. overtime)", "Under, main line", S.total(t.home_score + t.away_score, t.line, False), t.second_odds, t.game_date)
    return pd.DataFrame(rows)


def main(db: Path, games: Path, out: Path) -> None:
    q, g = load(db), pd.read_parquet(games)
    cover = q.groupby(["bookmaker", "market"]).agg(prices=("game_id", "size"), games=("game_id", "nunique"), first=("quoted_at_utc", "min"),
                                                   last=("quoted_at_utc", "max")).reset_index()
    mains = [q[q.market == "moneyline"]] + [d for m in ("spread", "total") for _, x in q[q.market == m].groupby("bookmaker") for d in [main_line(x)]]
    mg = pd.concat(mains).groupby(["bookmaker", "market"]).margin.agg(["mean", "min", "max", "size"]).reset_index()
    all_lines = q.groupby(["bookmaker", "market"]).margin.agg(["mean", "size"]).reset_index()
    # the misses around the closing handicap have grown from 11.8 points (2013-14) to 14.1 (2026-27), so only recent seasons are like today's games
    lad = pd.concat([ladder(q, g[g.season_end >= e]).assign(history=n) for n, e in (("since 2013-14", 2014), ("since 2023-24", 2024))], ignore_index=True)
    val, res = against_pinnacle(q), results(q)
    v = val.assign(band=pd.cut(val.price, [1, 1.3, 1.5, 1.8, 2.1, 2.5, 99], right=False, labels=["1.01-1.29", "1.30-1.49", "1.50-1.79", "1.80-2.09", "2.10-2.49", "2.50+"]))
    vb = v.groupby(["bookmaker", "market", "band"], observed=True).value.agg(["mean", "size", lambda s: (s > 0).mean()]).reset_index()
    vb.columns = ["bookmaker", "market", "band", "mean_value", "prices", "share_above_fair"]
    vt = v.groupby(["bookmaker", "market"]).value.agg(["mean", "size"]).reset_index()
    for n, d in (("sportybet_coverage", cover), ("sportybet_margins_main_line", mg), ("sportybet_margins_all_lines", all_lines), ("sportybet_price_ladder", lad),
                 ("sportybet_vs_pinnacle", vb), ("sportybet_results_28_games", res)):
        d.to_csv(out / f"{n}.csv", index=False)
        print(f"\n== {n}\n", d.round(3).to_string())
    print(vt.round(4).to_string())
    (out / "sportybet_summary.json").write_text(json.dumps({"value_vs_pinnacle": vt.round(4).to_dict("records")}, indent=1))


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    for n in ("db", "games", "out"):
        a.add_argument(f"--{n}", type=Path, required=True)
    v = a.parse_args()
    main(v.db, v.games, v.out)
