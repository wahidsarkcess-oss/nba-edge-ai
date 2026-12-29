import gzip
import json
import sys
from collections import Counter

import requests

print("=====BEGIN")
c, k = Counter(), 0
for x in map(json.loads, gzip.open(sys.argv[2], "rt")):
    if x["corner"] and x["team"].get("home"):
        t = [x["team"][s][0] for s in ("home", "away")]
        n = Counter(z[2] for z in x["corner"])
        c["none" if n[None] else "same" if [n["home"], n["away"]] == t else "swapped" if [n["away"], n["home"]] == t else "other"] += 1
        if k < 12 and x["lg"] in ("epl", "serie_a"):
            k += 1
            print(x["lg"], x["id"], t, dict(n), x["corner"][:3], x["shot"][:2])
            last = x["id"]
print(c)
d = requests.get("https://site.api.espn.com/apis/site/v2/sports/soccer/eng.1/summary", params={"event": last}, headers={"User-Agent": "nba-edge-ai/0.4"}, timeout=40).json()
print(json.dumps([z for z in d["commentary"] if z.get("text", "").startswith("Corner")][:2])[:1500])
print("=====END")
