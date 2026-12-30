"""How the matches changed by month, up to October 2026."""
import sys
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
sys.path.insert(0, str(Path(__file__).resolve().parent))
from football_stats_backtest import load

from nba_edge import match_facts as A

rows = []
for g in load(Path(sys.argv[2])):
    if g["game_date"] >= "2026-11-01":
        continue
    f, r = g["facts"], {"lg": g["league"], "month": g["game_date"][:7], "goals": g["home_score"] + g["away_score"]}
    for k in ("corners", "shots", "sot", "bookings", "yellow", "red", "fouls", "offsides", "saves", "penalties"):
        n = A.count(f, k) if k in ("corners", "shots", "sot", "bookings", "yellow", "red") else (A._box(f, k) if A.count(f, "shots") else None)
        r[k] = sum(n) if n else np.nan
    n = A.count(f, "corners", 1)
    r["corners1"] = sum(n) / max(sum(A.count(f, "corners")), 1) if n else np.nan
    n = A.count(f, "bookings", 1)
    r["cards1"] = sum(n) / sum(A.count(f, "bookings")) if n and sum(A.count(f, "bookings")) else np.nan
    q = A.goals(f, g["home_score"], g["away_score"])
    if q is not None and f["ev"]:
        r["pen_ev"], r["pen_goal"] = sum(e[2] in ("GP", "PM") for e in f["ev"]), sum(e[2] == "GP" for e in f["ev"])
        for name, lo, hi in (("g10", 0, 10), ("g15", 10, 15), ("g30", 15, 30), ("g45", 30, 45), ("g60", 45, 60), ("g75", 60, 75), ("g90", 75, 99)):
            r[name] = sum(lo < x[0] <= hi for x in q)
        r["own"] = sum(x[3] == "GO" for x in q)
    rows.append(r)
d = pd.DataFrame(rows)
print("=====BEGIN")
pd.set_option("display.width", 300, "display.max_columns", 50, "display.max_rows", 200)
m = d.drop(columns="lg").groupby("month").mean()
s = m[[c for c in m if c[0] == "g" and c != "goals"]]
print(m.drop(columns=s.columns).round(3).to_string())
print(s.div(s.sum(1), axis=0).round(3).to_string())
d["new"], d["old"] = d["month"].ge("2026-07"), d["month"].between("2025-07", "2025-10")
w = d[d["new"] | d["old"]].groupby(["lg", "new"])[["shots", "sot", "corners", "bookings", "offsides", "saves", "goals"]].mean().unstack()
print(pd.DataFrame({k: (w[k][True] / w[k][False]).round(2) for k in ("shots", "sot", "corners", "bookings", "offsides", "saves", "goals")}).join(d[d["new"]].groupby("lg").size().rename("n")).to_string())
print("=====END")
