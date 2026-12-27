"""Which team numbers, known before a game, go with its result, and which of them the bookmaker's line had missed.

Two different questions. A factor can explain who wins and still be worth nothing, because it is already in the line. So every factor is
measured against the result itself and against the miss of the closing line (result minus line). No factor uses the game it is about: every
average ends with the team's previous game. The absence figures are the exception and are marked: the list of who sits out is final only
shortly before tip-off.
"""
from __future__ import annotations

import argparse
import json
from pathlib import Path

import numpy as np
import pandas as pd

from . import settle as S
from . import stats
from .dataset import SEASONS, ESPN, TRI

HALF_LIFE = 12          # games
CITY = {"ATL": (33.76, -84.40), "BOS": (42.37, -71.06), "BKN": (40.68, -73.97), "CHA": (35.23, -80.84), "CHI": (41.88, -87.67), "CLE": (41.50, -81.69),
        "DAL": (32.79, -96.81), "DEN": (39.75, -105.01), "DET": (42.34, -83.06), "GSW": (37.77, -122.39), "HOU": (29.75, -95.36), "IND": (39.76, -86.16),
        "LAC": (34.0, -118.3), "LAL": (34.04, -118.27), "MEM": (35.14, -90.05), "MIA": (25.78, -80.19), "MIL": (43.05, -87.92), "MIN": (44.98, -93.28),
        "NOP": (29.95, -90.08), "NYK": (40.75, -73.99), "OKC": (35.46, -97.52), "ORL": (28.54, -81.38), "PHI": (39.90, -75.17), "PHX": (33.45, -112.07),
        "POR": (45.53, -122.67), "SAC": (38.58, -121.50), "SAS": (29.43, -98.44), "TOR": (43.64, -79.38), "UTA": (40.77, -111.90), "WAS": (38.90, -77.02)}
MARGIN = {"net_rating": "Net rating", "off_rating": "Offensive rating (points per possession)", "def_rating": "Defensive rating", "efg": "Effective field goal %", "ts": "True shooting %", "tov": "Turnover %",
          "orb": "Offensive rebound %", "drb": "Defensive rebound %", "ftr": "Free-throw rate", "venue_margin": "Own record at home / on the road",
          "rest": "Rest days (up to 3)", "b2b": "Second night of a back-to-back", "km": "Kilometres travelled since the last game", "pts_sd": "Scoring consistency (spread of points)",
          "starters_changed": "Starters changed since the last game *", "minutes_out": "Share of recent minutes that sit out *", "usage_out": "Share of recent shots that sit out *"}
TOTAL = {"pace": "Pace", "off_rating": "Offensive ratings", "def_rating": "Defensive ratings", "efg": "Effective field goal %", "ts": "True shooting %", "tov": "Turnover %", "orb": "Offensive rebound %",
         "ftr": "Free-throw rate", "rest": "Rest days (up to 3)", "b2b": "Back-to-backs", "km": "Kilometres travelled", "pts_sd": "Scoring consistency (spread of points)",
         "minutes_out": "Share of recent minutes that sit out *", "usage_out": "Share of recent shots that sit out *"}
LATE = {"starters_changed", "minutes_out", "usage_out"}


def _km(a, b):
    (x1, y1), (x2, y2) = np.radians(a).T, np.radians(b).T
    h = np.sin((x2 - x1) / 2) ** 2 + np.cos(x1) * np.cos(x2) * np.sin((y2 - y1) / 2) ** 2
    return 12742 * np.arcsin(np.sqrt(h))


def team_table(root: Path, g: pd.DataFrame) -> pd.DataFrame:
    t = pd.concat([pd.read_parquet(root / f"nba/team_box/parquet/team_box_{y}.parquet") for y in SEASONS], ignore_index=True)
    t["team"] = t.team_abbreviation.replace(ESPN)
    t = t[t.game_id.isin(g.game_id) & t.team.isin(TRI)].drop_duplicates(["game_id", "team"])
    o = t[["game_id", "team", "field_goals_made", "field_goals_attempted", "free_throws_attempted", "offensive_rebounds", "defensive_rebounds", "total_turnovers", "team_score"]]
    x = t.merge(o, on="game_id", suffixes=("", "_o"))
    x = x[x.team != x.team_o].copy()
    fga, fta, orb, tov = x.field_goals_attempted, x.free_throws_attempted, x.offensive_rebounds, x.total_turnovers
    poss = 0.5 * (fga + 0.44 * fta - orb + tov + x.field_goals_attempted_o + 0.44 * x.free_throws_attempted_o - x.offensive_rebounds_o + x.total_turnovers_o)
    poss = poss.where(poss.between(60, 160))
    x["off_rating"], x["def_rating"] = 100 * x.team_score / poss, 100 * x.team_score_o / poss
    x["net_rating"] = x.off_rating - x.def_rating
    x["efg"] = (x.field_goals_made + 0.5 * x.three_point_field_goals_made) / fga
    x["ts"] = x.team_score / (2 * (fga + 0.44 * fta))
    x["tov"], x["ftr"] = tov / poss, fta / fga
    x["orb"], x["drb"] = orb / (orb + x.defensive_rebounds_o), x.defensive_rebounds / (x.defensive_rebounds + x.offensive_rebounds_o)
    k = g.set_index("game_id")
    x["date"], x["season"], x["is_home"] = x.game_id.map(k.date), x.game_id.map(k.season), x.game_id.map(k.home) == x.team
    x["host"] = x.game_id.map(k.home)
    x["pace"] = poss * 48 / (48 + 5 * (x.game_id.map(k.periods).clip(4, 8) - 4))
    x["margin"] = x.team_score - x.team_score_o
    return x.sort_values(["team", "date", "game_id"])


def absences(root: Path, games) -> pd.DataFrame:
    p = pd.concat([pd.read_parquet(root / f"nba/player_box/parquet/player_box_{y}.parquet", columns=["game_id", "game_date", "athlete_id", "team_abbreviation", "minutes",
                                                                                                     "field_goals_attempted", "starter"]) for y in SEASONS], ignore_index=True)
    p["team"] = p.team_abbreviation.replace(ESPN)
    p = p[p.game_id.isin(set(games)) & p.team.isin(TRI)].sort_values(["game_date", "game_id"])
    out = []
    for team, t in p.groupby("team", sort=False):
        order = t.game_id.drop_duplicates().to_numpy()
        m = t.pivot_table(index="game_id", columns="athlete_id", values="minutes", aggfunc="max").reindex(order).fillna(0)
        f = t.pivot_table(index="game_id", columns="athlete_id", values="field_goals_attempted", aggfunc="max").reindex(index=order, columns=m.columns).fillna(0)
        st = t.pivot_table(index="game_id", columns="athlete_id", values="starter", aggfunc="max").reindex(index=order, columns=m.columns).fillna(0).astype(float)
        pm, pf = m.rolling(10, min_periods=5).mean().shift(), f.rolling(10, min_periods=5).mean().shift()
        off = m == 0
        out.append(pd.DataFrame({"game_id": order, "team": team, "minutes_out": ((pm * off).sum(axis=1) / pm.sum(axis=1)).to_numpy(), "usage_out": ((pf * off).sum(axis=1) / pf.sum(axis=1)).to_numpy(),
                                 "starters_changed": ((st - st.shift()).clip(lower=0).sum(axis=1)).where(st.shift().notna().any(axis=1)).to_numpy()}))
    return pd.concat(out, ignore_index=True)


def features(root: Path, g: pd.DataFrame) -> tuple[pd.DataFrame, pd.DataFrame]:
    """(per game: home minus away, per game: home plus away). ``shift`` keeps the game itself out of every average."""
    x = team_table(root, g)
    by = x.groupby("team", sort=False)
    f = x[["game_id", "team", "is_home"]].copy()
    for c in ("off_rating", "def_rating", "net_rating", "efg", "ts", "tov", "ftr", "orb", "drb", "pace"):
        f[c] = by[c].transform(lambda s: s.shift().ewm(halflife=HALF_LIFE, min_periods=10).mean())
    f["pts_sd"] = by.team_score.transform(lambda s: s.shift().rolling(20, min_periods=10).std())
    f["venue_margin"] = x.groupby(["team", "is_home"], sort=False).margin.transform(lambda s: s.shift().ewm(halflife=HALF_LIFE, min_periods=5).mean())
    gap = x.groupby(["team", "season"], sort=False).date.diff().dt.days - 1
    f["rest"], f["b2b"] = gap.clip(0, 3).fillna(3), (gap == 0).astype(float)
    here, prev = np.array([CITY[h] for h in x.host]), by.host.shift()
    last = np.array([CITY[p] if isinstance(p, str) else CITY[h] for p, h in zip(prev, x.host)])
    f["km"] = np.where(gap.isna(), 0.0, _km(last, here))
    f = f.merge(absences(root, g.game_id), on=["game_id", "team"], how="left")
    a, b = f[f.is_home].set_index("game_id").drop(columns=["team", "is_home"]), f[~f.is_home].set_index("game_id").drop(columns=["team", "is_home"])
    b = b.reindex(a.index)
    return (a - b).reindex(g.game_id), (a + b).reindex(g.game_id)


def links(F: pd.DataFrame, names: dict, target: np.ndarray, miss: np.ndarray, day) -> pd.DataFrame:
    rows = []
    for c, label in names.items():
        z = F[c].to_numpy(float)
        k = ~np.isnan(z) & ~np.isnan(target) & ~np.isnan(miss)
        s = (z[k] - z[k].mean()) / z[k].std()
        r1, r2 = np.corrcoef(s, target[k])[0, 1], np.corrcoef(s, miss[k])[0, 1]
        v = s * (miss[k] - miss[k].mean())
        p = 2 * min(stats.p_above(v, day[k]), 1 - stats.p_above(v, day[k]))
        rows.append({"factor": label, "known_before_the_bet": "only near tip-off" if c in LATE else "yes", "games": int(k.sum()), "link_with_result": r1, "link_with_miss_of_the_line": r2,
                     "points_missed_per_typical_step": float(v.mean()), "p_value": p})
    d = pd.DataFrame(rows)
    d["p_adjusted"] = stats.bh(d.p_value)
    return d.sort_values("link_with_result", key=np.abs, ascending=False)


def walk(F: pd.DataFrame, cols: list[str], miss: np.ndarray, season_end, day, cuts, first=2017) -> tuple[list[dict], dict]:
    """Ridge regression of the line's miss on all factors, fitted on earlier seasons only, then bet at -110 where it disagrees with the line."""
    X = F[cols].to_numpy(float)
    ok = ~np.isnan(X).any(axis=1) & ~np.isnan(miss)
    pred = np.full(len(X), np.nan)
    for e in sorted(set(season_end)):
        if e < first:
            continue
        a, b = ok & (season_end < e), ok & (season_end == e)
        m, s = X[a].mean(0), X[a].std(0)
        A = (X[a] - m) / s
        w = np.linalg.solve(A.T @ A + 200 * np.eye(len(cols)), A.T @ (miss[a] - miss[a].mean()))
        pred[b] = (X[b] - m) / s @ w + miss[a].mean()
    k = ~np.isnan(pred)
    r2 = 1 - ((miss[k] - pred[k]) ** 2).sum() / (miss[k] ** 2).sum()
    rows = []
    for c in cuts:
        u = k & (np.abs(pred) > c)
        r = S._sign(np.sign(pred[u]) * miss[u], np.ones(u.sum(), bool))
        s = stats.summary(r, np.full(u.sum(), S.ASSUMED), day[u], reps=2000)
        rows.append({"disagreement_in_points": f"more than {c}"} | {x: s.get(x, np.nan) for x in ("selections", "wins", "losses", "pushes_voids", "win_pct", "win_lo", "win_hi", "roi", "roi_lo", "roi_hi")})
    return rows, {"games": int(k.sum()), "share_of_the_miss_explained_out_of_sample": float(r2)}


def main(root: Path, games: Path, out: Path) -> None:
    g = pd.read_parquet(games)
    D, T = features(root, g)
    day, e = g.date.to_numpy(), g.season_end.to_numpy()
    m, tt = (g.hs - g.as_).to_numpy(), (g.hs + g.as_).to_numpy()
    a = links(D, MARGIN, m, m + g.sp.to_numpy(), day).assign(market="winner and handicap (home minus away)")
    b = links(T, TOTAL, tt, tt - g.tot.to_numpy(), day).assign(market="total (both teams together)")
    pd.concat([a, b]).to_csv(out / "factor_links.csv", index=False)
    rows, info = [], {}
    for name, F, names, miss in (("handicap", D, MARGIN, m + g.sp.to_numpy()), ("total", T, TOTAL, tt - g.tot.to_numpy())):
        for late in (False, True):
            cols = [c for c in names if late or c not in LATE]
            r, i = walk(F, cols, miss, e, day, (0, 1, 2, 3))
            tag = "with the absences known near tip-off" if late else "only what is known the day before"
            rows += [{"market": name, "information": tag} | x for x in r]
            info[f"{name}, {tag}"] = i
    w = pd.DataFrame(rows)
    w.to_csv(out / "factor_walk_forward.csv", index=False)
    (out / "factors.json").write_text(json.dumps(info, indent=1))
    print(a.round(4).to_string(), "\n", b.round(4).to_string(), "\n", w.round(3).to_string(), "\n", json.dumps(info, indent=1))


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for n in ("hoopr", "games", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    v = ap.parse_args()
    main(v.hoopr, v.games, v.out)
