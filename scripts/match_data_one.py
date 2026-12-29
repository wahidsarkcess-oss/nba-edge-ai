"""First look at the loaded matches (only those before July 2026: the later ones are kept for the final test)."""
import gzip
import json
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
warnings.filterwarnings("ignore")
from nba_edge.leagues import SOCCER, model as M

STATS = ["corners", "yellow", "red", "shots", "sot", "fouls", "offsides", "saves", "pens", "pengoals"]
APART = "2026-07-01"
pd.set_option("display.width", 250, "display.max_columns", 50, "display.max_rows", 200)


def load(path):
    rows = []
    for x in map(json.loads, gzip.open(path, "rt")):
        r = {k: x[k] for k in ("lg", "id", "day", "h", "a", "hs", "as", "neutral", "com")}
        for s in ("home", "away"):
            t = x["team"].get(s)
            r |= {f"{s[0]}_{k}": v for k, v in zip(STATS, t or [None] * 10)}
        r["n_corner"], r["n_ev"] = len(x["corner"]), len(x["ev"])
        r["x"] = x
        rows.append(r)
    d = pd.DataFrame(rows)
    d["date"] = pd.to_datetime(d["day"])
    d["season"] = d["date"].dt.year + (d["date"].dt.month >= 7)
    d["status"] = "final"
    d["home_id"], d["away_id"], d["neutral"] = d["h"], d["a"], d["neutral"].fillna(0).astype(int)
    return d.sort_values("date").reset_index(drop=True)


def walk(job):
    g, stats, alphas = job
    out = []
    start = g["date"].min() + pd.Timedelta(days=100)
    for week, b in g[g["date"] >= start].groupby((g["date"] - start).dt.days // 7):
        d0 = b["date"].min()
        past = g[(g["date"] < d0) & (g["date"] >= d0 - pd.Timedelta(days=400))]
        for s in stats:
            p = past.dropna(subset=[f"h_{s}"])
            if len(p) < 60:
                continue
            row = {"i": b.index, "stat": s, "lh": p[f"h_{s}"].mean(), "la": p[f"a_{s}"].mean()}
            for al in alphas:
                f = M.fit(p, d0, int(b["season"].iloc[0]), M.Params(half_life=200, prior_weight=1.0, alpha=al), (f"h_{s}", f"a_{s}"))
                pr = [f.predict(r.home_id, r.away_id, r.neutral, M.Params()) for r in b.itertuples()]
                row[f"h{al}"], row[f"a{al}"] = [x["pred_home_pts"] for x in pr], [x["pred_away_pts"] for x in pr]
            out.append(pd.DataFrame(row))
    return pd.concat(out) if out else pd.DataFrame()


def dev(y, m):
    m = np.maximum(m, .05)
    return 2 * np.mean(np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / m), 0) - (y - m))


def main():
    d = load(sys.argv[2])
    print(len(d), "matches", d["day"].min(), d["day"].max(), "| kept apart:", (d["day"] >= APART).sum())
    d = d[d["day"] < APART].reset_index(drop=True)
    q = d.groupby("lg").agg(n=("id", "size"), stats=("h_corners", lambda x: x.notna().mean()), com=("com", lambda x: (x > 40).mean()), ev=("n_ev", lambda x: (x > 0).mean()))
    ok = d[d["h_corners"].notna() & (d["n_corner"] > 0)]
    q["cornerlines"] = d.assign(o=d["n_corner"] > 0).groupby("lg")["o"].mean()
    q["same"] = ok.assign(s=ok["n_corner"] == ok["h_corners"] + ok["a_corners"]).groupby("lg")["s"].mean()
    goals = []
    for r in d.itertuples():
        g = [e for e in r.x["ev"] if e[2][0] == "G"]
        own = [e for e in g if e[2] == "GO"]
        goals.append((len(g) == r.hs + d.at[r.Index, "as"],
                      sum(e[3] == "home" for e in g) == r.hs, bool(own), sum(e[2] == "Y" for e in r.x["ev"]) == (r.h_yellow or 0) + (r.a_yellow or 0) if pd.notna(r.h_yellow) else np.nan,
                      sum(e[2] == "R" for e in r.x["ev"]) == (r.h_red or 0) + (r.a_red or 0) if pd.notna(r.h_red) else np.nan))
    d[["goals_ok", "side_ok", "own", "yellow_ok", "red_ok"]] = goals
    for c in ("goals_ok", "side_ok", "yellow_ok", "red_ok"):
        q[c] = d.groupby("lg")[c].mean()
    print(q.round(2).to_string(), flush=True)
    print("own goals: side matches the score", d[d["own"].astype(bool)]["side_ok"].mean())
    s = d[[f"{t}_{k}" for k in STATS for t in "ha"]].astype(float)
    print(pd.DataFrame({"mean": s.mean(), "var": s.var()}).T.round(2).to_string())
    ev = pd.DataFrame([(e[0], e[1], e[2], e[3], r.lg) for r in d[d["goals_ok"].astype(bool)].itertuples() for e in r.x["ev"]], columns=["t", "period", "kind", "side", "lg"])
    g = ev[ev["kind"].str[0] == "G"]
    print("goal minute shares, 5-minute steps:", (np.histogram(np.minimum(g["t"], 5400), np.arange(0, 5401, 300))[0] / len(g)).round(4).tolist())
    print("goal period:", g["period"].value_counts(normalize=True).round(4).to_dict(), "kinds", g["kind"].value_counts(normalize=True).round(4).to_dict())
    print("yellow half shares", ev[ev["kind"] == "Y"]["period"].value_counts(normalize=True).round(4).to_dict(), "red", ev[ev["kind"] == "R"]["period"].value_counts(normalize=True).round(4).to_dict())
    co = [c for r in ok.itertuples() for c in r.x["corner"]]
    print("corner period", pd.Series([c[1] for c in co]).value_counts(normalize=True).round(4).to_dict())
    print("clock of the last first-half goals:", g[(g["period"] == 1)]["t"].quantile([.9, .97, .99, 1]).tolist(), "second:", g[(g["period"] == 2)]["t"].quantile([0, .01, .97, .99, 1]).tolist())
    al = (3, 10, 30)
    stats = ["corners", "yellow", "shots", "sot", "fouls", "offsides", "red"]
    with ProcessPoolExecutor(4) as ex:
        w = pd.concat(ex.map(walk, [(x.drop(columns="x"), stats, al) for _, x in d.groupby("lg") if len(x) > 150]))
    for s, x in w.groupby("stat"):
        yh, ya = d.loc[x["i"], f"h_{s}"].to_numpy(float), d.loc[x["i"], f"a_{s}"].to_numpy(float)
        k = ~np.isnan(yh)
        res = {n: round(dev(yh[k], x[a].to_numpy()[k]) + dev(ya[k], x[b].to_numpy()[k]), 4) for n, a, b in
               [("league", "lh", "la"), *((f"alpha{v}", f"h{v}", f"a{v}") for v in al)]}
        mh, ma = x["h10"].to_numpy()[k], x["a10"].to_numpy()[k]
        tot, m = (yh + ya)[k], mh + ma
        print(s, k.sum(), "deviance", res, "| total: mean", tot.mean().round(2), "stated", m.mean().round(2), "size", round(float((m ** 2).mean() / max(((tot - m) ** 2).mean() - m.mean(), 1e-6)), 1),
              "corr home/away residual", np.corrcoef(yh[k] - mh, ya[k] - ma)[0, 1].round(3), "slope of total", (np.polyfit(m, tot, 1).round(2).tolist() if tot.std() else None))


if __name__ == "__main__":
    print("=====BEGIN")
    main()
    print("=====END")
