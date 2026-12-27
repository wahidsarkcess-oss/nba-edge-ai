"""Player markets: results only. No free archive of player lines or prices was found, so the line is worked out from the player's own last ten
games (their median). That is not a bookmaker's line, and nothing here says that a player market pays."""
from __future__ import annotations

import argparse
from pathlib import Path

import numpy as np
import pandas as pd

from . import settle as S
from . import stats
from .dataset import SEASONS, season_name

STATS = {"points": "Player points", "rebounds": "Player rebounds", "assists": "Player assists", "threes": "Player 3-point field goals", "steals": "Player steals",
         "blocks": "Player blocks", "pra": "Player points + rebounds + assists"}
IDS = {"points": "768", "assists": "770", "rebounds": "772"}
MINUTES = 20


def load(root: Path, games: pd.DataFrame) -> pd.DataFrame:
    p = pd.concat([pd.read_parquet(root / f"nba/player_box/parquet/player_box_{y}.parquet", columns=["game_id", "season", "athlete_id", "minutes", "points", "rebounds", "assists",
                   "three_point_field_goals_made", "steals", "blocks"]) for y in SEASONS], ignore_index=True)
    p = p[p.game_id.isin(games.game_id)].rename(columns={"three_point_field_goals_made": "threes"})
    p["date"] = p.game_id.map(games.set_index("game_id").date)
    p["pra"] = p.points + p.rebounds + p.assists
    p = p[p.minutes > 0].sort_values(["athlete_id", "date", "game_id"]).reset_index(drop=True)
    by = p.groupby("athlete_id", sort=False)
    p["m10"] = by.minutes.transform(lambda s: s.shift().rolling(10).mean())
    for k in STATS:
        p[f"{k}_line"] = by[k].transform(lambda s: s.shift().rolling(10).median())
    return p[p.m10 >= MINUTES]


def main(root: Path, games: Path, out: Path) -> None:
    g = pd.read_parquet(games)
    p = load(root, g).sort_values(["date", "game_id"])
    p["season_name"] = p.season.map(season_name)
    rows, per = [], []
    for k, name in STATS.items():
        q = p[p[f"{k}_line"] > 0]
        for over in (True, False):
            r = S.total(q[k], q[f"{k}_line"], over)
            base = {"market": name, "pick": "Over" if over else "Under", "sporty_id": IDS.get(k, "not seen"), "line": "median of the player's last 10 games (not a bookmaker's line)"}
            s = stats.summary(r, np.full(len(r), np.nan), q.date.to_numpy())
            y = pd.DataFrame({"s": q.season_name, "r": r}).query("r != 0.5").groupby("s").r.agg(["mean", "size"])
            rows.append(base | s | {"season_win_low": y["mean"].min(), "season_win_high": y["mean"].max(), "seasons": len(y), "first_game": str(q.date.min().date()), "last_game": str(q.date.max().date())})
            per += [{"market": name, "pick": base["pick"], "season": i, "decided": int(v["size"]), "win_pct": v["mean"]} for i, v in y.iterrows()]
    d = pd.DataFrame(rows)
    d.to_csv(out / "player_markets.csv", index=False)
    pd.DataFrame(per).to_csv(out / "player_markets_by_season.csv", index=False)
    print(d[["market", "pick", "selections", "wins", "losses", "pushes_voids", "win_pct", "win_lo", "win_hi", "season_win_low", "season_win_high"]].round(3).to_string())


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for n in ("hoopr", "games", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    v = ap.parse_args()
    main(v.hoopr, v.games, v.out)
