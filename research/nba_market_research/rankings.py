"""Rankings A to G and the coverage table, from the finished backtests. Nothing is ranked on money that has no stored price or line."""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import pandas as pd

from . import catalogue

BASIS = {"price": "other bookmakers' closing prices", "line": "other bookmakers' closing lines, -110 (1.909) assumed", "derived": "results only, at a line worked out from the full-game line",
         "result": "results only"}
SHOW = ["rank", "market", "pick", "sporty_id", "settlement", "selections", "wins", "losses", "pushes_voids", "win_pct", "win_lo", "win_hi", "break_even_price", "avg_odds", "roi", "roi_lo", "roi_hi",
        "period", "coverage", "reliability"]


def reliability(r) -> str:
    if r["basis"] == "price":
        return "High for the hit rate and the loss at these prices. Not SportyBet's prices."
    if r["basis"] == "line":
        return "High for the hit rate. The money figure assumes 1.909."
    if r["basis"] == "derived":
        return "The hit rate holds for this worked-out line only. No price, so no profit can be claimed."
    return "High for the hit rate. No price, so no profit can be claimed."


def main(out: Path) -> None:
    s = pd.read_csv(out / "market_summary.csv")
    s["period"] = s.first_game.str[:7] + " to " + s.last_game.str[:7]
    total = s.selections.max()
    s["coverage"] = [f"{n / total:.0%} of {total:,} games; {BASIS[b]}" for n, b in zip(s.selections, s.basis)]
    s["break_even_price"] = 1 / s.win_pct
    s["reliability"] = s.apply(reliability, axis=1)
    rk = {}

    def add(name, d, note):
        d = d.reset_index(drop=True)
        d.insert(0, "rank", d.index + 1)
        rk[name] = {"note": note, "rows": d}

    yes_no = s[~s.safer]
    add("A1 highest winning percentage, main lines and plain outcomes", yes_no.sort_values("win_pct", ascending=False).head(20)[SHOW[1:]],
        "Blind rules over every game. A high rate is no profit: the price has to be above the break-even price.")
    add("A2 highest winning percentage, easier lines", s[s.safer].sort_values("win_pct", ascending=False)[SHOW[1:]],
        "Lines 3 to 15 points easier than the main one. The bookmaker pays less for exactly that.")
    add("B1 long-term return at stored prices", s[s.basis == "price"].sort_values("roi", ascending=False)[SHOW[1:]], "Only the winner market has stored prices back to 2013. Every blind rule lost.")
    add("B2 long-term return at real lines, 1.909 assumed", s[s.basis == "line"].sort_values("roi", ascending=False)[SHOW[1:]], "Real closing lines without stored prices.")
    c = s[(s.seasons >= 9) & (s.win_pct > 0.5) & ~s.safer].copy()
    c["season_spread_vs_chance"] = c.season_win_sd / c.season_sd_expected_by_chance
    add("C most consistent across seasons", c.sort_values("season_win_sd").head(20)[["market", "pick", "sporty_id", "settlement", "selections", "wins", "losses", "pushes_voids", "win_pct", "win_lo", "win_hi",
        "seasons", "season_win_low", "season_win_high", "season_win_sd", "season_spread_vs_chance", "seasons_in_profit", "seasons_with_price", "avg_odds", "roi", "period", "coverage", "reliability"]],
        "Smallest swing of the yearly hit rate, for rules that won more often than not. About 1 means no more swing than luck gives.")
    lad = pd.read_csv(out / "sportybet_price_ladder.csv")
    lad = lad[(lad.history == "since 2023-24")].sort_values("estimated_return", ascending=False)
    add("D1 estimated return at SportyBet's prices of 16-18 Dec 2026", lad.drop(columns="history"), "Hit rate of the seasons since 2023-24 at SportyBet's average price in 28 games. An estimate, not a record.")
    add("D2 real results at SportyBet's prices", pd.read_csv(out / "sportybet_results_28_games.csv").sort_values("roi", ascending=False), "24 to 28 games on three days. Far too few to rank anything.")
    e = s[s.basis.isin(["price", "line"])].copy()
    e["drawdown_per_100_bets"] = 100 * e.max_drawdown / e.priced
    add("E lowest variance", e.sort_values("sd_per_bet")[["market", "pick", "sporty_id", "selections", "wins", "losses", "pushes_voids", "win_pct", "win_lo", "win_hi", "avg_odds", "roi", "sd_per_bet", "max_drawdown",
        "drawdown_per_100_bets", "longest_loss_run", "longest_win_run", "return_over_drawdown", "period", "coverage", "reliability"]], "Swing of one bet in units. A steady rule that loses is still a losing rule.")
    a = pd.read_csv(out / "app_predictions_by_market.csv")
    add("F the app's own predictions so far", a[a["cut"] == "all"].sort_values("roi", ascending=False), "Settled games since Nov 2026 at the prices the app stored. No market has made money yet.")
    g = s[s.basis.isin(["derived", "result"])]
    add("G not enough evidence, avoid", g.sort_values(["group", "market", "pick"])[["group", *SHOW[1:]]], "No historical price was found for any of these, so whether they pay is unknown.")
    (out / "rankings").mkdir(exist_ok=True)
    js = {}
    for name, v in rk.items():
        v["rows"].to_csv(out / "rankings" / f"ranking_{name.split()[0]}.csv", index=False)
        js[name] = {"note": v["note"], "rows": json.loads(v["rows"].to_json(orient="records", double_precision=5))}
    (out / "rankings.json").write_text(json.dumps(js, indent=1))
    keys, t = list(s.key), catalogue.table()
    by = s.set_index("key")
    pl = pd.read_csv(out / "player_markets.csv").set_index("market")
    n = []
    for r in t.to_dict("records"):
        if r["rules"].startswith("player:"):
            m = [x.removeprefix("player:") for x in r["rules"].split("|")]
            n.append((int(pl.loc[m].selections.max()), f"{pl.loc[m].first_game.min()[:7]} to {pl.loc[m].last_game.max()[:7]}", ""))
            continue
        ks = catalogue.rules_of(r, keys)
        n.append((int(by.loc[ks].selections.max()), by.loc[ks].first_game.min()[:7] + " to " + by.loc[ks].last_game.max()[:7], " ".join(ks)) if ks else (0, "", ""))
    t["results_tested"], t["results_period"], t["rules"] = zip(*n)
    t.to_csv(out / "sportybet_market_catalogue.csv", index=False)
    used = {k for x in t.rules for k in x.split()}
    print("rules without a market:", [k for k in keys if k not in used])
    print(t[["market", "sportybet_number", "class", "results_tested", "price_history"]].to_string())
    for name in ("A1 highest winning percentage, main lines and plain outcomes", "C most consistent across seasons", "E lowest variance"):
        print(name, "\n", rk[name]["rows"].drop(columns=["reliability", "coverage"], errors="ignore").round(3).to_string())


if __name__ == "__main__":
    a = argparse.ArgumentParser()
    a.add_argument("--out", type=Path, required=True)
    main(a.parse_args().out)
