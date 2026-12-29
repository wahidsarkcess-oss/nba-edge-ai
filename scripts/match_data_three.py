"""Third look, only at matches before July 2026: corners, cards and shots as counts. The weights come from the first part, the judging from the second."""
import sys
import warnings
from concurrent.futures import ProcessPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd
from scipy.optimize import minimize
from scipy.special import betaln, gammaln

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
warnings.filterwarnings("ignore")
from match_data_one import APART, load, walk
from match_data_two import glm, grids, judge

from nba_edge import counts as C
from nba_edge import match_facts as A

SPLIT = "2025-11-01"
LINES = {"corners": (7, 13, 2, 8), "yellow": (1, 7, 0, 4), "bookings": (1, 8, 0, 5), "shots": (18, 31, 7, 18), "sot": (5, 12, 1, 7), "red": (0, 2, 0, 1)}


def spreads(yh, ya, mh, ma):
    """The two spreads of ``counts.joint`` that fit best."""
    t, m, q = yh + ya, mh + ma, mh / (mh + ma)
    nb = lambda s: -np.mean(gammaln(t + s) - gammaln(s) + s * np.log(s / (s + m)) + t * np.log(m / (s + m)))  # noqa: E731
    bb = lambda k: -np.mean(betaln(yh + q * k, ya + (1 - q) * k) - betaln(q * k, (1 - q) * k))  # noqa: E731
    size, tie = [float(np.exp(minimize(lambda x: f(np.exp(x[0])), [np.log(a)], method="Nelder-Mead").x[0])) for f, a in ((nb, 30.), (bb, 30.))]
    even, tie, size = 0.0, min(tie, 1e4), min(size, 1e4)
    if tie > 500:
        best = {}
        for e in np.arange(0, 1.6, .1):                       # the split alone, given the total
            ll = 0.0
            for u in np.unique(t[t > 0]):
                k = t == u
                h = np.arange(u + 1)[None]
                w = gammaln(u + 1) - gammaln(h + 1) - gammaln(u - h + 1) + h * np.log(q[k])[:, None] + (u - h) * np.log(1 - q[k])[:, None] - e * (h - q[k][:, None] * u) ** 2 / u
                ll += (np.take_along_axis(w, yh[k].astype(int)[:, None], 1)[:, 0] - np.log(np.exp(w).sum(1))).sum()
            best[e] = ll
        even = float(max(best, key=best.get))
    return size, tie, even


def main():
    db, d = Path(sys.argv[1]), load(sys.argv[2])
    d = d[d["day"] < APART].reset_index(drop=True)
    box = d["h_yellow"] + d["a_yellow"], d["h_red"] + d["a_red"]
    for s in ("corners", "shots", "sot", "yellow", "red", "bookings"):
        c = [A.count(x, s) or (np.nan, np.nan) for x in d["x"]]
        d[f"h_{s}"], d[f"a_{s}"] = zip(*c)
    print("known", d.groupby("lg")[["h_corners", "h_shots", "h_yellow"]].agg(lambda x: round(x.notna().mean(), 2)).T.to_string())
    for s, b in zip(("yellow", "red"), box):
        print(s, "box score less ours", (b - d[f"h_{s}"] - d[f"a_{s}"]).value_counts(normalize=True).round(4).head(6).to_dict())
    with ProcessPoolExecutor(4) as ex:
        w = pd.concat(ex.map(walk, [(x.drop(columns="x"), list(LINES), (10, 30)) for _, x in d.groupby("lg") if x["h_corners"].notna().sum() > 100]))
        got = {(x[0], x[1]): x[4:] for part in ex.map(grids, [(lg, db) for lg in w["i"].map(d["lg"]).unique()]) for x in part}
    mu = np.array([got.get((lg, i), (np.nan, np.nan)) for lg, i in zip(d["lg"], d["id"])], float)
    for s, (lo, hi, tlo, thi) in LINES.items():
        x = w[w["stat"] == s]
        x = x.assign(h=x["h30" if s == "red" else "h10"], a=x["a30" if s == "red" else "a10"])
        i = x["i"].to_numpy()
        yh, ya, gh, ga = d.loc[i, f"h_{s}"].to_numpy(float), d.loc[i, f"a_{s}"].to_numpy(float), *mu[i].T
        ok = np.isfinite(yh + ya + gh + ga)
        i, yh, ya, gh, ga, x = i[ok], yh[ok], ya[ok], gh[ok], ga[ok], x[ok]
        early = (d.loc[i, "day"] < SPLIT).to_numpy()
        f = lambda own, other, lg, a, b, home: np.column_stack([np.ones(len(a)), np.log(np.maximum(own, .02)), np.log(np.maximum(other, .02)), np.log(lg), np.log(a), np.log(b), np.full(len(a), home)])  # noqa: E731
        Xh, Xa = f(x["h"], x["a"], x["lh"], gh, ga, 1.), f(x["a"], x["h"], x["la"], ga, gh, 0.)
        w_ = glm(np.vstack([Xh[early], Xa[early]]), np.r_[yh[early], ya[early]])
        mh, ma = np.exp(Xh @ w_), np.exp(Xa @ w_)
        size, tie, even = spreads(yh[early], ya[early], mh[early], ma[early])
        full_w = glm(np.vstack([Xh, Xa]), np.r_[yh, ya])
        print(f"ALL {s} TEAM_WEIGHTS {tuple(full_w.round(3).tolist())} SPREAD {tuple(round(v, 2) for v in spreads(yh, ya, np.exp(Xh @ full_w), np.exp(Xa @ full_w)))}")
        print(f"## {s} n {early.sum()} + {(~early).sum()} weights {w_.round(3).tolist()} size {size:.1f} tie {tie:.1f} even {even:.1f}")
        n = {"corners": 26, "yellow": 16, "bookings": 22, "shots": 60, "sot": 30, "red": 8}[s]
        J = np.array([C.joint(a, b, size, tie, even, n) for a, b in zip(mh[~early], ma[~early])])
        Yh, Ya = yh[~early], ya[~early]
        h, a = np.indices((n + 1, n + 1))
        P = lambda m: (J * m).sum((1, 2))  # noqa: E731
        for v in range(lo, hi + 1, 2 if s == "shots" else 1):
            judge(f"{s} total over {v}.5", P(h + a > v), Yh + Ya > v)
        for v in range(tlo, thi + 1, 2 if s == "shots" else 1):
            judge(f"{s} home over {v}.5", P(h > v), Yh > v)
            judge(f"{s} away over {v}.5", P(a > v), Ya > v)
        for v in () if s in ("shots", "sot", "red", "yellow") else (-3.5, -2.5, -1.5, -.5, .5, 1.5, 2.5, 3.5):
            judge(f"{s} home {v:+}", P(h - a + v > 0), Yh - Ya + v > 0)
        judge(f"{s} level", P(h == a), Yh == Ya)
        judge(f"{s} both", P((h > 0) & (a > 0)), (Yh > 0) & (Ya > 0))
        if s in ("corners", "yellow", "bookings"):
            for v in range(lo - 1, hi + 1):
                judge(f"{s} exactly {v}", P(h + a == v), Yh + Ya == v)
            first = np.array([A.count(z, s, 1) or (np.nan, np.nan) for z in d.loc[i, "x"]], float)
            full = np.isfinite(first).all(1)
            order = [A.corner_order(z) or [] for z in d.loc[i, "x"]] if s == "corners" else None
            share = first[early & full].sum() / (yh + ya)[early & full].sum()
            zero = (first[early & full].sum(1) == 0).mean()        # how much the matches differ, from those without one in the first half
            tot = (yh + ya)[early & full]
            off = min(np.arange(0, .25, .01), key=lambda v: abs((((1 - share - v) ** tot + (1 - share + v) ** tot) / 2).mean() - zero))
            tz = (yh + ya)[full]
            all_share = first[full].sum() / tz.sum()
            all_off = min(np.arange(0, .25, .01), key=lambda v: abs((((1 - all_share - v) ** tz + (1 - all_share + v) ** tz) / 2).mean() - (first[full].sum(1) == 0).mean()))
            print(f"ALL {s} FIRST_HALF ({all_share:.3f}, {all_off:.2f}) used {off:.2f}")
            u = full[~early]
            print(f"{s} first-half share {share:.4f}, matches {full.sum()}")
            one, F1 = np.array([C.thin(q, share, off) for q in J[u]]), first[~early][u]
            two, F2 = np.array([C.thin(q, 1 - share, off) for q in J[u]]), np.column_stack([Yh, Ya])[u] - F1
            for t, K, Z in (("1st half", one, F1), ("2nd half", two, F2)):
                Q = lambda m: (K * m).sum((1, 2))  # noqa: E731, B023
                for v in range(1 if s == "corners" else 0, 8 if s == "corners" else 5):
                    judge(f"{s} {t} over {v}.5", Q(h + a > v), Z.sum(1) > v)
                for v in range(0, 5 if s == "corners" else 3):
                    judge(f"{s} {t} home over {v}.5", Q(h > v), Z[:, 0] > v)
                    judge(f"{s} {t} away over {v}.5", Q(a > v), Z[:, 1] > v)
            if order:
                o, K = [q for q, e in zip(order, early) if not e], J
                o = [q for q, z in zip(o, u) if z]
                ft = np.where(h + a > 0, h / np.maximum(h + a, 1), 0)
                judge("first corner home", (K[u] * ft).sum((1, 2)), [q[0] == "home" for q in o])
                judge("last corner home", (K[u] * ft).sum((1, 2)), [q[-1] == "home" for q in o])
                for to in (3, 5, 7, 9):
                    r = [next((z for k, z in enumerate(q) if q[:k + 1].count(z) == to), "none") for q in o]
                    for t, m in zip(("home", "away"), C.race(to, n)):
                        judge(f"race to {to} {t}", (K[u] * m).sum((1, 2)), [z == t for z in r])
        if s in ("yellow", "bookings"):
            z = [A.cards(x) for x in d.loc[i[~early], "x"]]
            ft = np.where(h + a > 0, h / np.maximum(h + a, 1), 0)
            fa = np.where(h + a > 0, a / np.maximum(h + a, 1), 0)
            for t, m in (("home", ft), ("away", fa)):
                judge(f"first card {t} ({s})", P(m), [bool(q) and q[0][2] == t for q in z])
                judge(f"last card {t} ({s})", P(m), [bool(q) and q[-1][2] == t for q in z])


if __name__ == "__main__":
    print("=====BEGIN")
    main()
    print("=====END")
