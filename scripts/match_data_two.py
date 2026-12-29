"""Second look, still only at matches before July 2026: goal minutes, order, own goals, penalties, corners in their order, players."""
import sys
import warnings
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
from match_data_one import APART, load

from nba_edge import counts as C
from nba_edge import football_markets as F
from nba_edge import goal_times as T
from nba_edge import match_facts as A
from nba_edge.leagues import goals as G
from nba_edge.leagues import model as M
from nba_edge.leagues import store

SHOWN = ("o05", "o15", "o25", "u35", "u45", "u55", "btts")


def grids(job):
    lg, db = job
    games = M.prepare(store.load_games(lg, db))
    done = games[games["status"].eq("final")].dropna(subset=["home_score", "away_score"]).sort_values("date")
    if len(done) < 300:
        return []
    said, p, start, out = G.screen_league(lg, db).set_index("game_id"), M.params_for(lg), done["date"].iloc[int(len(done) * .3)], []
    t = done[done["date"] >= start]
    for _, week in t.groupby([(t["date"] - start).dt.days // 7, "season"]):
        fit = M.fit(done, week["date"].min(), int(week["season"].iloc[0]), p)
        for r in week.itertuples():
            x = fit.predict(r.home_id, r.away_id, int(r.neutral or 0), p)
            if not x["known"]:
                continue
            row = said.loc[r.game_id]
            shown = {k: row[f"p_{k}"] for k in SHOWN} | {"home": x["home_win_prob"], "draw": x["draw_prob"], "away": 1 - x["home_win_prob"] - x["draw_prob"]}
            g = F.grid(x["pred_home_pts"], x["pred_away_pts"], shown)
            if g is not None:
                k = np.arange(11)
                out.append((lg, r.game_id, g, F.first_half_share(g, row["p_h1o05"]), float(g.sum(1) @ k), float(g.sum(0) @ k)))
    return out


def judge(name, p, y, groups=10):
    p, y = np.asarray(p, float), np.asarray(y, float)
    i = np.array_split(np.argsort(p, kind="stable"), groups)
    base = y.mean() * (1 - y.mean())
    off, gap, better = y.mean() - p.mean(), np.mean([abs(p[x].mean() - y[x].mean()) for x in i]), 1 - ((p - y) ** 2).mean() / max(base, 1e-9)
    ok = abs(off) <= .03 and gap <= .03 and better >= -.005
    print(f"{name:34} n {len(p):6} stated {100 * p.mean():5.1f} won {100 * y.mean():5.1f} off {100 * off:5.1f} grouped {100 * gap:4.1f} better {100 * better:6.2f} {'' if ok else 'FAILS'}")


def goal_times(d):
    t = np.array([(e[0], e[1]) for x in d["x"] for e in x["ev"] if e[2][0] == "G" and e[0] is not None and e[1] in (1, 2)])
    one, two = t[t[:, 1] == 1][:, 0], t[t[:, 1] == 2][:, 0]
    print("by minute", np.bincount(np.r_[one, two].astype(int)).tolist(), "first-half part", (t[:, 1] == 1).mean().round(4))
    T.SHAPE = {1: tuple(np.histogram(one, [-1, 10.5, 15.5, 30.5, 1e9])[0] / len(one)), 2: tuple(np.histogram(two, [-1, 60.5, 75.5, 1e9])[0] / len(two))}
    print("shape", T.SHAPE, "own goals per goal", np.mean([e[2] == "GO" for x in d["x"] for e in x["ev"] if e[2][0] == "G"]).round(4))
    rows = defaultdict(lambda: ([], []))

    def add(name, p, y):
        rows[name][0].append(p)
        rows[name][1].append(bool(y))
    for r in d.itertuples():
        g, share = r.grid, r.share
        goals = A.goals(r.x, r.hs, r.as_)
        order, at = [x[2] for x in goals], [T.interval(x[0], x[1]) for x in goals]
        n, s, h, a = T.totals(g), T.shares(share), g.sum(1), g.sum(0)
        first, none = float((g * T.first_table(11)).sum()), float(g[0, 0])
        add("first goal home", first, order[:1] == ["home"])
        add("first goal away", 1 - first - none, order[:1] == ["away"])
        add("last goal home", first, order[-1:] == ["home"])
        add("last goal away", 1 - first - none, order[-1:] == ["away"])
        for name, limit in (("0-10", 10), ("1-15", 15), ("1-30", 30)):
            add(f"goal {name}", T.at_least(n, s[name]), any(x[0] <= limit and x[1] == 1 for x in goals))
        for q in T.INTERVALS:
            add(f"goal {q}", T.at_least(n, s[q]), q in at)
            add(f"2 goals {q}", T.at_least(n, s[q], 2), at.count(q) > 1)
            add(f"home {q}", T.at_least(h, s[q]), any(x == q and o == "home" for x, o in zip(at, order)))
            add(f"away {q}", T.at_least(a, s[q]), any(x == q and o == "away" for x, o in zip(at, order)))
        for k in (1, 2, 3):
            for q, p in T.nth_goal(n, k, share).items():
                add(f"goal {k} in {q}", p, (at[k - 1] if len(at) >= k else "none") == q)
        runs = T.longest_runs(order)
        for run in (2, 3):
            th, ta, tn = T.streak_table(11, run)
            add(f"{run} in a row home", (g * th).sum(), runs["home"] >= run)
            add(f"{run} in a row away", (g * ta).sum(), runs["away"] >= run)
            add(f"{run} in a row any", (g * tn).sum(), max(runs.values()) >= run)
        behind = np.cumsum([1 if o == "home" else -1 for o in order]) if order else np.array([0])
        r.stats["hneverdown"].append((behind.min() >= 0 and behind[-1] > 0))
        add("own goal", 1 - np.exp(-.0298 * (n @ np.arange(len(n)))), any(x[3] == "GO" for x in goals))
    for k, (p, y) in rows.items():
        judge(k, p, y)


def glm(X, y):
    """Poisson regression with a log link."""
    b = np.zeros(X.shape[1])
    b[0] = np.log(y.mean())
    f = lambda b: (np.exp(np.clip(X @ b, -20, 6)).sum() - y @ (X @ b)) / len(y)  # noqa: E731
    j = lambda b: X.T @ (np.exp(np.clip(X @ b, -20, 6)) - y) / len(y)  # noqa: E731
    return minimize(f, b, jac=j, method="BFGS").x


NAMES = ["goals", "assists", "shots", "sot", "fouls", "offsides", "saves", "yellow", "red", "own"]


def players(d):
    """One row per appearance of a regular: his record before the match, and what he did."""
    hist, team, rows, pos = defaultdict(lambda: deque(maxlen=30)), defaultdict(lambda: deque(maxlen=6)), [], defaultdict(lambda: np.ones(11))
    for r in d.itertuples():
        for side, t, mine, other in (("home", r.h, r.mu_h, r.mu_a), ("away", r.a, r.mu_a, r.mu_h)):
            pl = [p for p in r.x["pl"] if p[2] == side]
            if len(pl) < 11:
                continue
            for p in pl:
                h, where = hist[p[0]], ("G" if p[4] == "G" else "D" if (p[4] or "")[:1] in ("D", "C", "L", "R") and "M" not in (p[4] or "") else "F" if "F" in (p[4] or "") or "S" == p[4] else "M")
                v = np.array([x or 0 for x in p[5:15]], float)
                if len(h) >= 8 and sum(p[0] in m for m in team[t]) >= 4 and np.isfinite(mine):
                    a, base = np.array([x[1] for x in h]), pos[where]
                    rate = (a.sum(0) + 10 * base[:10] / base[10]) / (len(h) + 10)
                    rows.append((r.Index, r.lg, r.day, p[0], p[1], where, p[3], np.mean([x[0] for x in h]), mine, other, *rate, *v))
            for p in pl:
                where = "G" if p[4] == "G" else "D" if (p[4] or "")[:1] in ("D", "C", "L", "R") and "M" not in (p[4] or "") else "F" if "F" in (p[4] or "") or "S" == p[4] else "M"
                v = np.array([x or 0 for x in p[5:15]], float)
                hist[p[0]].append((p[3], v))
                pos[where] = pos[where] + np.r_[v, 1]
            team[t].append({p[0] for p in pl})
    return pd.DataFrame(rows, columns=["i", "lg", "day", "pid", "name", "pos", "start", "starts", "mine", "other", *[f"r_{x}" for x in NAMES], *[f"y_{x}" for x in NAMES]])


def tail(m, size, k):
    """P(count >= k) of a negative binomial."""
    j = np.arange(k)[:, None]
    p = np.exp(gammaln(j + size) - gammaln(size) - gammaln(j + 1) + size * np.log(size / (size + m)) + j * np.log(m / (size + m)))
    return 1 - p.sum(0)


def look_at_players(P):
    print(len(P), "appearances of regulars;", P["pid"].nunique(), "players; positions", P["pos"].value_counts().to_dict(), "started", P["start"].mean().round(3))
    P["day"] = pd.to_datetime(P["day"])
    cut = P["day"].quantile(.5)
    for s, ks in (("goals", (1, 2)), ("assists", (1,)), ("shots", (1, 2, 3)), ("sot", (1, 2)), ("fouls", (1, 2, 3)), ("offsides", (1,)), ("yellow", (1,)), ("saves", (2, 3, 4, 5))):
        q = P[(P["pos"] == "G") == (s == "saves")]
        X = np.column_stack([np.ones(len(q)), np.log(q[f"r_{s}"] + 1e-4), np.log(q["mine"]), np.log(q["other"]), q["starts"]])
        y, early = q[f"y_{s}"].to_numpy(float), (q["day"] < cut).to_numpy()
        b = glm(X[early], y[early])
        m = np.exp(X @ b)
        size = max((m[early] ** 2).mean() / max(((y[early] - m[early]) ** 2).mean() - m[early].mean(), 1e-4), .5)
        print(s, "weights", b.round(2).tolist(), "size", round(size, 1))
        for k in ks:
            judge(f"  player {s} {k}+", tail(m[~early], size, k), y[~early] >= k)
            top = m[~early] >= np.quantile(m[~early], .9)
            judge(f"  player {s} {k}+ (top tenth)", tail(m[~early][top], size, k), y[~early][top] >= k, 5)


def corner_order(d):
    """Given how many corners each team had: who took the first and last one, races and halves."""
    o = [A.corner_order(x) for x in d["x"]]
    print("corner order known", pd.Series([q is not None for q in o]).groupby(d["lg"].to_numpy()).mean().round(2)[lambda x: x > 0].to_dict())
    d = d.assign(o=o)[[q is not None for q in o]]
    h, a = d["h_corners"].to_numpy(int), d["a_corners"].to_numpy(int)
    seq = d["o"].tolist()
    print(len(d), "matches with every corner listed; first-half part", np.mean([c[1] == 1 for x in d["x"] for c in x["corner"]]).round(4),
          "home", np.mean([c[1] == 1 for x in d["x"] for c in x["corner"] if c[2] == "home"]).round(4))
    judge("first corner home", h / (h + a), [s[0] == "home" for s in seq])
    judge("last corner home", h / (h + a), [s[-1] == "home" for s in seq])
    for to in (3, 5, 7, 9):
        w = C.race(to, 40)[0]
        judge(f"race to {to} home, counts known", w[h, a], [next((o for i, o in enumerate(s) if s[:i + 1].count(o) == to), "") == "home" for s in seq])
    first = np.array([sum(c[1] == 1 for c in x["corner"]) for x in d["x"]])
    n = h + a
    print("spread of the first-half part against a binomial:", (((first - .46 * n) ** 2) / (n * .46 * .54)).mean().round(3))


def main():
    db, d = Path(sys.argv[1]), load(sys.argv[2])
    d = d[d["day"] < APART].reset_index(drop=True)
    with ProcessPoolExecutor(4) as ex:
        got = {(x[0], x[1]): x[2:] for part in ex.map(grids, [(lg, db) for lg in d["lg"].unique()]) for x in part}
    at = [got.get((lg, i)) for lg, i in zip(d["lg"], d["id"])]
    d["grid"], d["share"], d["mu_h"], d["mu_a"] = zip(*[x or (None, np.nan, np.nan, np.nan) for x in at])
    d = d.rename(columns={"as": "as_"})
    fine = [r.grid is not None and A.goals(r.x, r.hs, r.as_) is not None for r in d.itertuples()]
    print("matches with every goal", np.mean([A.goals(r.x, r.hs, r.as_) is not None for r in d.itertuples()]))
    q = [(A.goals(r.x, r.hs, r.as_), r.x["ht"]) for r in d.itertuples()]
    q = [(sum(e[1] == 1 for e in g), float(h["home"][0]) + float(h["away"][0]), len(g)) for g, h in q if g and h.get("home") and h.get("away") and h["home"][0] and h["away"][0]]
    q = np.array(q)
    print("first-half part by events and by half-time scores", q[:, 0].sum() / q[:, 2].sum(), q[:, 1].sum() / q[:, 2].sum(), "same", (q[:, 0] == q[:, 1]).mean(), len(q))
    print("other events", Counter(k for x in d["x"] for k in x["kinds"]).most_common(20))
    never = defaultdict(list)
    goal_times(d[fine].assign(stats=[never] * sum(fine)))
    print("home wins and is never behind:", np.mean(never["hneverdown"]).round(4))
    pens = d[d["h_pens"].notna()]
    print("penalties by box score", (pens["h_pens"] + pens["a_pens"]).mean().round(4), "by events", np.mean([sum(e[2] in ("GP", "PM") for e in x["ev"]) for x in pens["x"]]).round(4),
          "same", np.mean([sum(e[2] in ("GP", "PM") for e in x["ev"]) == h + a for x, h, a in zip(pens["x"], pens["h_pens"], pens["a_pens"])]).round(4),
          "any", ((pens["h_pens"] + pens["a_pens"]) > 0).mean().round(4), "scored any", ((pens["h_pengoals"] + pens["a_pengoals"]) > 0).mean().round(4))
    print(pens.assign(y=(pens["h_pens"] + pens["a_pens"]) > 0).groupby("lg")["y"].agg(["size", "mean"]).round(3).T.to_string())
    corner_order(d)
    look_at_players(players(d))


if __name__ == "__main__":
    print("=====BEGIN")
    main()
    print("=====END")
