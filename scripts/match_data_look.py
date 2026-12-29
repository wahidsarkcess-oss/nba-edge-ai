import gzip
import json
import sys
from collections import Counter

import requests

sys.path.insert(0, ".")
from nba_edge.leagues import LEAGUES
from nba_edge import match_facts as A

print("=====BEGIN")
c, bad, gap = Counter(), [], Counter()
for x in map(json.loads, gzip.open(sys.argv[2], "rt")):
    t = A._box(x, "corners")
    if x["corner"] and t:
        n = Counter(z[2] for z in x["corner"])
        ok = (n["home"], n["away"]) == t
        c[x["day"][:7], ok] += 1
        if not ok:
            gap[n["home"] + n["away"] + n[None] - sum(t), n["home"] - t[0]] += 1
            if len(bad) < 4000 and x["lg"] in ("epl", "serie_a", "laliga"):
                bad.append((x["lg"], x["id"], x["day"], t, dict(n)))
m = sorted({k[0] for k in c})
print({k: round(c[k, True] / (c[k, True] + c[k, False]), 2) for k in m})
print(gap.most_common(25))
for lg, i, day, t, n in bad[:3] + bad[-3:]:
    d = requests.get("https://site.api.espn.com/apis/site/v2/sports/{}/summary".format(LEAGUES[lg]["espn_path"]), params={"event": i}, headers={"User-Agent": "nba-edge-ai/0.4"}, timeout=40).json()
    print(lg, i, day, "box", t, "ours", n, [(q["homeAway"], q["team"]["displayName"]) for q in d["header"]["competitions"][0]["competitors"]])
    print("  box teams", [(q["team"]["id"], q["team"]["displayName"], [s["displayValue"] for s in q["statistics"] if s["name"] == "wonCorners"]) for q in d["boxscore"]["teams"]], [q["team"]["id"] for q in d["header"]["competitions"][0]["competitors"]])
    for z in [z for z in d["commentary"] if z.get("text", "").startswith("Corner")]:
        p = z.get("play") or {}
        print("  ", (z.get("time") or {}).get("displayValue"), z["text"][:60], "|", (p.get("team") or {}).get("displayName"), (p.get("period") or {}).get("number"), z.get("sequence"))
print("=====END")
