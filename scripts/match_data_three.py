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

SPLIT = "2025-11-01"
LINES = {"corners": (7, 13, 2, 8), "yellow": (1, 7, 0, 4), "book": (1, 8, 0, 5), "shots": (18, 31, 7, 18), "sot": (5, 12, 1, 7), "red": (0, 2, 0, 1)}


def spreads(yh, ya, mh, ma):
    """The two spreads of ``counts.joint`` that fit best."""
    t, m, q = yh + ya, mh + ma, mh / (mh + ma)
    nb = lambda s: -np.mean(gammaln(t + s) - gammaln(s) + s * np.log(s / (s + m)) + t * np.log(m / (s + m)))  # noqa: E731
    bb = lambda k: -np.mean(betaln(yh + q * k, ya + (1 - q) * k) - betaln(q * k, (1 - q) * k))  # noqa: E731
    return [float(np.exp(minimize(lambda x: f(np.exp(x[0])), [np.log(a)], method="Nelder-Mead").x[0])) for f, a in ((nb, 30.), (bb, 30.))]


def bookings(x):
    """[home, away]: a yellow counts one and a red two, and a second yellow does not count. Also the yellows and reds, and those of the first half."""
    out = {k: [0, 0] for k in ("book", "book1", "yellow", "yellow1", "red", "twice")}
    for s, side in enumerate(("home", "away")):
        seen = set()
        for e in sorted((e for e in x["ev"] if e[2] in "YR" and e[3] == side), key=lambda e: (e[1] or 0, e[0] or 0, e[2])):
            who, first = (e[4] or [None])[0], e[1] == 1
            if e[2] == "Y" and who in seen and who is not None:
                out["twice"][s] += 1
                continue
            seen |= {who} if e[2] == "Y" else set()
            for k, v in (("book", 2 if e[2] == "R" else 1), ("yellow" if e[2] == "Y" else "red", 1)):
                out[k][s] += v
                if first and k + "1" in out:
                    out[k + "1"][s] += v
    return out


def main():
    db, d = Path(sys.argv[1]), load(sys.argv[2])
    d = d[d["day"] < APART].reset_index(drop=True)
    b = [bookings(x) if any(e[2] in "YR" for e in x["ev"]) else None for x in d["x"]]
    for k in ("book", "book1", "yellow1", "twice"):
        d[f"h_{k}"], d[f"a_{k}"] = [x[k][0] if x else np.nan for x in b], [x[k][1] if x else np.nan for x in b]
    ey, er = [sum(x["yellow"]) if x else np.nan for x in b], [sum(x["red"]) if x else np.nan for x in b]
    box, boxr = d["h_yellow"] + d["a_yellow"], d["h_red"] + d["a_red"]
    k = box.notna() & pd.Series(ey).notna()
    diff = (box - ey)[k]
    print("yellows by box score less those of the events", diff.value_counts(normalize=True).round(4).head(7).to_dict())
    print("the same where nobody got two", diff[(d["h_twice"] + d["a_twice"])[k] == 0].value_counts(normalize=True).round(4).head(6).to_dict())
    print("where one did", diff[(d["h_twice"] + d["a_twice"])[k] > 0].value_counts(normalize=True).round(4).head(6).to_dict(), "reds then", (boxr - er)[k][(d["h_twice"] + d["a_twice"])[k] > 0].value_counts(normalize=True).round(3).head(4).to_dict())
    print("no card at all by events though the box has some", (pd.Series(ey).isna() & (box > 0)).groupby(d["lg"]).mean().round(3)[lambda x: x > .02].to_dict())
    print("box shows zero corners for both", (d["h_corners"] + d["a_corners"]).eq(0).groupby(d["lg"]).mean().round(3)[lambda x: x > 0].to_dict(), "zero shots", (d["h_shots"] + d["a_shots"]).eq(0).groupby(d["lg"]).mean().round(3)[lambda x: x > 0].to_dict())
    with ProcessPoolExecutor(4) as ex:
        w = pd.concat(ex.map(walk, [(x.drop(columns="x"), list(LINES), (10,)) for _, x in d.groupby("lg") if x["h_corners"].notna().sum() > 100]))
        got = {(x[0], x[1]): x[4:] for part in ex.map(grids, [(lg, db) for lg in w["i"].map(d["lg"]).unique()]) for x in part}
    mu = np.array([got.get((lg, i), (np.nan, np.nan)) for lg, i in zip(d["lg"], d["id"])], float)
    for s, (lo, hi, tlo, thi) in LINES.items():
        x = w[w["stat"] == s]
        i = x["i"].to_numpy()
        yh, ya, gh, ga = d.loc[i, f"h_{s}"].to_numpy(float), d.loc[i, f"a_{s}"].to_numpy(float), *mu[i].T
        ok = np.isfinite(yh + ya + gh + ga)
        i, yh, ya, gh, ga, x = i[ok], yh[ok], ya[ok], gh[ok], ga[ok], x[ok]
        early = (d.loc[i, "day"] < SPLIT).to_numpy()
        f = lambda own, other, lg, a, b, home: np.column_stack([np.ones(len(a)), np.log(np.maximum(own, .02)), np.log(np.maximum(other, .02)), np.log(lg), np.log(a), np.log(b), np.full(len(a), home)])  # noqa: E731
        Xh, Xa = f(x["h10"], x["a10"], x["lh"], gh, ga, 1.), f(x["a10"], x["h10"], x["la"], ga, gh, 0.)
        w_ = glm(np.vstack([Xh[early], Xa[early]]), np.r_[yh[early], ya[early]])
        mh, ma = np.exp(Xh @ w_), np.exp(Xa @ w_)
        size, tie = spreads(yh[early], ya[early], mh[early], ma[early])
        size, tie = min(size, 1e4), min(tie, 1e4)
        print(f"## {s} n {early.sum()} + {(~early).sum()} weights {w_.round(3).tolist()} size {size:.1f} tie {tie:.1f}")
        n = {"corners": 26, "yellow": 16, "book": 22, "shots": 60, "sot": 30, "red": 8}[s]
        J = np.array([C.joint(a, b, size, tie, n) for a, b in zip(mh[~early], ma[~early])])
        Yh, Ya = yh[~early], ya[~early]
        h, a = np.indices((n + 1, n + 1))
        P = lambda m: (J * m).sum((1, 2))  # noqa: E731
        for v in range(lo, hi + 1, 2 if s == "shots" else 1):
            judge(f"{s} total over {v}.5", P(h + a > v), Yh + Ya > v)
        for v in range(tlo, thi + 1, 2 if s == "shots" else 1):
            judge(f"{s} home over {v}.5", P(h > v), Yh > v)
            judge(f"{s} away over {v}.5", P(a > v), Ya > v)
        for v in (-3.5, -2.5, -1.5, -.5, .5, 1.5, 2.5, 3.5):
            judge(f"{s} home {v:+}", P(h - a + v > 0), Yh - Ya + v > 0)
        judge(f"{s} level", P(h == a), Yh == Ya)
        judge(f"{s} both", P((h > 0) & (a > 0)), (Yh > 0) & (Ya > 0))
        if s in ("corners", "yellow", "book"):
            for v in range(lo - 1, hi + 1):
                judge(f"{s} exactly {v}", P(h + a == v), Yh + Ya == v)
            if s == "corners":
                full = np.array([len(z["corner"]) == p + q and p + q > 0 and all(None not in c for c in z["corner"]) for z, p, q in zip(d.loc[i, "x"], yh, ya)])
                first = np.array([[sum(c[1] == 1 and c[2] == t for c in z["corner"]) for t in ("home", "away")] for z in d.loc[i, "x"]], float)
                order = [[c[2] for c in sorted(z["corner"], key=lambda c: (c[1], c[0]))] if u else [] for z, u in zip(d.loc[i, "x"], full)]
            else:
                full = np.ones(len(i), bool)
                first = d.loc[i, [f"h_{s}1", f"a_{s}1"]].to_numpy(float)
                full = np.isfinite(first).all(1) & (first[:, 0] <= yh) & (first[:, 1] <= ya)
                order = None
            share = first[early & full].sum() / (yh + ya)[early & full].sum()
            u = full[~early]
            print(f"{s} first-half share {share:.4f}, matches {full.sum()}")
            one, F1 = np.array([C.thin(q, share) for q in J[u]]), first[~early][u]
            two, F2 = np.array([C.thin(q, 1 - share) for q in J[u]]), np.column_stack([Yh, Ya])[u] - F1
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
        if s in ("yellow", "book"):
            z = [sorted((e for e in x["ev"] if e[2] in "YR"), key=lambda e: (e[1] or 0, e[0] or 0)) for x in d.loc[i[~early], "x"]]
            ft = np.where(h + a > 0, h / np.maximum(h + a, 1), 0)
            fa = np.where(h + a > 0, a / np.maximum(h + a, 1), 0)
            for t, m in (("home", ft), ("away", fa)):
                judge(f"first card {t} ({s})", P(m), [bool(q) and q[0][3] == t for q in z])
                judge(f"last card {t} ({s})", P(m), [bool(q) and q[-1][3] == t for q in z])


if __name__ == "__main__":
    print("=====BEGIN")
    main()
    print("=====END")
