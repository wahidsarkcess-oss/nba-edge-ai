"""Players, only at matches before July 2026: what a regular starter does in the matches that he starts (SportyBet gives the stake back when he
doesn't). The weights come from the first part, the judging from the second."""
import sys
import warnings
from collections import Counter, defaultdict, deque
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
from match_data_one import APART, load
from match_data_two import glm, grids, judge

from nba_edge import goal_times as T
from nba_edge import match_facts as A
from nba_edge.stats_model import FEET as USUAL
from nba_edge.stats_model import KEEP, RATED, count_tail, did, position, rates, regular, scored_with, without_offsides

SPLIT = "2025-11-01"
FEET = {"header": "h", "right": "r", "left": "l"}


def rows_of(d):
    base, rows, used = defaultdict(lambda: np.zeros(len(RATED) + 1)), [], Counter()
    flagged = defaultdict(lambda: np.zeros(2))
    seen, how = defaultdict(lambda: deque(maxlen=KEEP)), defaultdict(lambda: deque(maxlen=KEEP))
    feet = defaultdict(Counter)
    for r in d.itertuples():                                  # the usual shares by position, from the first part only
        if r.day < SPLIT and (g := A.goals(r.x, r.hs, r.as_)):
            who = A.players(r.x)
            for z in g if all(q[5] or q[3] == "GO" for q in g) else []:
                if z[3] != "GO" and z[5] and z[4] and z[4][0] in who:
                    feet[position([who[z[4][0]]])][z[5]] += 1
    for k, v in feet.items():
        USUAL[k] = tuple(round(v[m] / sum(v.values()), 3) for m in "hrl")
    print("FEET", {k: (USUAL[k], sum(v.values())) for k, v in feet.items()})
    for r in d.itertuples():
        f = r.x
        if A.count(f, "shots") is None or not (who := A.players(f)):
            continue
        flags = A.count(f, "offsides") is not None
        who = who if flags else {i: without_offsides(p) for i, p in who.items()}
        g, c = A.goals(f, r.hs, r.as_), A.cards(f)
        scored = [x for x in g or [] if x[3] != "GO"]
        on = {}
        if len(f["shot"]) and A.corner_order(f) is not None:
            for x in f["shot"]:
                if x[4] and ("On Target" in x[4] or x[4].startswith(("Goal", "Penalty - S"))):
                    on.setdefault((x[2], x[3]), []).append(x[1])
        for side, t, own, other in (("home", r.h, r.mu_h, r.mu_a), ("away", r.a, r.mu_a, r.mu_h)):
            if np.isfinite(own):
                for i, mine in regular(seen[t]).items():
                    if i not in who or not who[i][3]:
                        continue
                    p, pos = who[i], position(mine)
                    a = base[pos].copy()
                    a[RATED.index("offsides")] = flagged[pos][0] / max(flagged[pos][1], 1) * a[-1]
                    x = {"day": r.day, "lg": r.lg, "pos": pos, "n": len(mine), "own": own, "other": other, "home": side == "home", "i": r.Index, "side": side}
                    x |= {f"r_{k}": v for k, v in zip(RATED, rates(mine, a[:-1] / max(a[-1], 1)))}
                    x |= {f"y_{k}": did(p, k) if flags or k != "offsides" else np.nan for k in RATED} | {"minutes_known": g is not None, "cards_known": c is not None}
                    x |= {f"f_{k}": v for k, v in scored_with(how[t], i, pos).items()}
                    if g is not None:
                        his = [z for z in scored if z[4] and z[4][0] == i]
                        x |= {"y_first": bool(g) and g[0][3] != "GO" and g[0][4][:1] == [i], "y_last": bool(g) and g[-1][3] != "GO" and g[-1][4][:1] == [i],
                              "y_h1": any(z[1] == 1 for z in his), "y_h2": any(z[1] == 2 for z in his), "y_ten": any(z[1] == 1 and z[0] <= 10 for z in his),
                              "y_fk": any(z[3] == "GF" for z in his), "his": len(his), "feet": all(z[5] or z[3] == "GO" for z in g)}
                        x |= {f"y_{k}": any(z[5] == v for z in his) for k, v in FEET.items()}
                    if c is not None:
                        x |= {"y_booked1": bool(c) and c[0][3] == i, "cards": len(c)}
                    if on:
                        h = on.get((side, p[1]), [])
                        x |= {"sot_same": len(h) == p[A.DID["sot"]], "y_sot1": h.count(1), "y_sot2": h.count(2)}
                    rows.append(x)
            team = {i: p for i, p in who.items() if p[2] == side}
            seen[t].append(team)
            how[t].append(g or [])
            for p in team.values():
                used[p[4]] += p[3]
                if p[3]:
                    base[position([p])] += np.r_[[did(p, k) for k in RATED], 1]
                    if flags:
                        flagged[position([p])] += np.r_[did(p, "offsides"), 1]
    print("BASE offsides", {k: round(v[0] / v[1], 4) for k, v in flagged.items()})
    print("positions of starters", dict(used.most_common(40)))
    print("BASE", {k: (v[:-1] / v[-1]).round(4).tolist() for k, v in base.items()}, {k: int(v[-1]) for k, v in base.items()})
    return pd.DataFrame(rows)


def main():
    db, d = Path(sys.argv[1]), load(sys.argv[2])
    d = d[d["day"] < APART].reset_index(drop=True).rename(columns={"as": "as_"})
    with ProcessPoolExecutor(4) as ex:
        got = {(x[0], x[1]): x[2:] for part in ex.map(grids, [(lg, db) for lg in d["lg"].unique()]) for x in part}
    at = [got.get((lg, i)) for lg, i in zip(d["lg"], d["id"])]
    d["grid"], d["share"], d["mu_h"], d["mu_a"] = zip(*[x or (None, np.nan, np.nan, np.nan) for x in at])
    P = rows_of(d)
    print(len(P), "starts of regulars", P["pos"].value_counts().to_dict())
    first = {i: float((g * T.first_table(11)).sum()) for i, g in d["grid"].items() if g is not None}
    P["f"] = [first[i] if s == "home" else 1 - first[i] - d.at[i, "grid"][0, 0] for i, s in zip(P["i"], P["side"])]
    P["team"] = [float(d.at[i, "grid"].sum(1 if s == "home" else 0) @ np.arange(11)) for i, s in zip(P["i"], P["side"])]
    e = (P["day"] < SPLIT).to_numpy()
    X = lambda k, q=slice(None): np.column_stack([np.ones(len(P)), np.log(P[f"r_{k}"] + 1e-3), np.log(P["own"]), np.log(P["other"])])[q]  # noqa: E731
    mean, SZ, SA, MA = {}, {}, {}, {}
    for k in RATED:
        y = P[f"y_{k}"].to_numpy(float)
        ok = np.isfinite(y) & ((P["pos"] == "G").to_numpy() == (k == "saves"))
        w = glm(X(k, ok & e), y[ok & e])
        m = np.exp(X(k) @ w)
        size = float(np.clip((m[ok & e] ** 2).mean() / max(((y[ok & e] - m[ok & e]) ** 2).mean() - m[ok & e].mean(), 1e-6), .3, 1000))
        wa = glm(X(k, ok), y[ok])                             # for the app: from both parts
        ma = np.exp(X(k) @ wa)
        sa = float(np.clip((ma[ok] ** 2).mean() / max(((y[ok] - ma[ok]) ** 2).mean() - ma[ok].mean(), 1e-6), .3, 1000))
        print(f"ALL PLAYER_WEIGHTS {k!r}: {tuple(wa.round(3).tolist())} SIZE {sa:.2f}")
        SZ[k], SA[k], MA[k] = size, sa, ma
        mean[k] = np.where(ok | (P["pos"] != "G").to_numpy() & (k != "saves"), m, np.nan)
        print(f"## {k} weights {w.round(3).tolist()} size {size:.2f}")
        for n in {"goals": (1, 2), "assists": (1,), "shots": (1, 2, 3, 4), "sot": (1, 2, 3), "fouls": (1, 2, 3), "offsides": (1, 2), "saves": (1, 2, 3, 4, 5, 6), "card": (1,)}[k]:
            t, q = count_tail(m, size, n), ok & ~e
            judge(f"{k} {n}+", t[q], y[q] >= n)
            top = q & (t >= np.quantile(t[q], .9))
            judge(f"{k} {n}+ (top tenth)", t[top], y[top] >= n, 5)
    g, a, out = mean["goals"], mean["assists"], (P["pos"] != "G").to_numpy() & np.isfinite(mean["goals"])
    k = out & P["minutes_known"].to_numpy() & (P["his"] == P["y_goals"]).to_numpy()
    print("scorers the same in both sources", (P["his"] == P["y_goals"])[P["minutes_known"]].mean())

    def line(name, p, y, ok, groups=10, factor=True):
        """One factor from the first part, judged on the second."""
        y = np.asarray(y, float)
        c = y[ok & e].sum() / p[ok & e].sum() if factor else 1.0
        print(f"ALL FACTOR {name}: {y[ok].sum() / p[ok].sum():.4f}")
        judge(f"{name} x{c:.3f}", (p * c)[ok & ~e], y[ok & ~e], groups)
        top = ok & ~e & (p >= np.quantile(p[ok & ~e], .95))
        judge(f"{name} (top twentieth)", (p * c)[top], y[top], 5)
    def part(name, what, y, ok, own=1.0):
        """The part of his goals (or shots on target) that makes the average right, from the first part, judged on the second."""
        y = np.asarray(y, float)
        def fit(m, size, some):
            lo, hi = 1e-4, 1.5
            for _ in range(40):
                mid = (lo + hi) / 2
                lo, hi = (mid, hi) if count_tail((m * own)[some] * mid, size, 1).mean() < y[some].mean() else (lo, mid)
            return lo
        q = fit(mean[what], SZ[what], ok & e)
        print(f"ALL FACTOR {name}: {fit(MA[what], SA[what], ok):.4f}")
        p = count_tail(mean[what] * own * q, SZ[what], 1)
        judge(f"{name} q{q:.3f}", p[ok & ~e], y[ok & ~e])
        top = ok & ~e & (p >= np.quantile(p[ok & ~e], .95))
        judge(f"{name} (top twentieth)", p[top], y[top], 5)
        return p

    line("first scorer", P["f"].to_numpy() * g / P["team"].to_numpy(), P["y_first"], k)
    line("last scorer", P["f"].to_numpy() * g / P["team"].to_numpy(), P["y_last"], k)
    p1, p2 = part("h1", "goals", P["y_h1"].eq(True), k), part("h2", "goals", P["y_h2"].eq(True), k)
    part("ten", "goals", P["y_ten"].eq(True), k)
    line("both", p1 * p2, P["y_h1"].eq(True) & P["y_h2"].eq(True), k)
    q = [1 - np.exp(-(g + a) * v) for v in np.arange(.8, 1.2, .005)]
    y = (P["y_goals"] > 0) | (P["y_assists"] > 0)
    v = int(np.argmin([abs(z[out & e].mean() - y[out & e].mean()) for z in q]))
    print("ALL FACTOR or:", .8 + .005 * v)
    judge("score or assist", q[v][out & ~e], y[out & ~e])
    line("and", count_tail(g, SZ["goals"], 1) * count_tail(a, SZ["assists"], 1), (P["y_goals"] > 0) & (P["y_assists"] > 0), out)
    part("freekick", "goals", P["y_fk"].eq(True), k)
    kf = k & P["feet"].eq(True).to_numpy()
    print("matches with the foot of every goal", P["feet"][k].eq(True).groupby(P["lg"][k]).mean().round(2)[lambda x: x > 0].to_dict())
    for f in FEET:
        part(f, "goals", P[f"y_{f}"].eq(True), kf, P[f"f_{f}"].to_numpy())
    print("foot known for scorers", P.loc[k & (P["y_goals"] > 0), "feet"].mean())
    c = P["cards_known"].to_numpy() & (P["pos"] != "G").to_numpy()
    o = 4.2 - mean["card"]
    line("first booked", (1 - np.exp(-mean["card"])) * (1 - np.exp(-o)) / o, P["y_booked1"], c)
    s = P["sot_same"].eq(True).to_numpy() & out if "sot_same" in P else np.zeros(len(P), bool)
    print("shots on target the same in commentary and numbers", P["sot_same"].dropna().mean() if "sot_same" in P else None, s.sum())
    if s.sum() > 1000:
        q1, q2 = part("sot1", "sot", P["y_sot1"] > 0, s), part("sot2", "sot", P["y_sot2"] > 0, s)
        line("each", q1 * q2, (P["y_sot1"] > 0) & (P["y_sot2"] > 0), s)

if __name__ == "__main__":
    print("=====BEGIN")
    main()
    print("=====END")
