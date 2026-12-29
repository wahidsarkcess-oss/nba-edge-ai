"""Print a few parts of ESPN match summaries, to see how they are built."""
import json
import sys
from pathlib import Path

import requests

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from nba_edge.leagues import LEAGUES

S = "https://site.api.espn.com/apis/site/v2/sports/{}/{}"
print("=====BEGIN")
for lg in ("epl", "denmark"):
    path = LEAGUES[lg]["espn_path"]
    ev = [e for e in requests.get(S.format(path, "scoreboard"), params={"dates": "202611", "limit": 300}, timeout=40).json()["events"]
          if e["status"]["type"]["completed"]]
    ev = max(ev[:40], key=lambda e: sum(int(c["score"]) for c in e["competitions"][0]["competitors"]))
    d = requests.get(S.format(path, "summary"), params={"event": ev["id"]}, timeout=40).json()
    print(lg, ev["id"], {k: len(json.dumps(v)) for k, v in d.items()})
    for e in [e for e in d["keyEvents"] if any(x in e["type"]["text"] for x in ("Goal", "Card", "Penalty"))][:5]:
        print("KEY", json.dumps(e)[:1100])
    for w in ("Corner", "Attempt saved", "Goal!", "Attempt missed", "Penalty"):
        for c in [c for c in d.get("commentary") or [] if c["text"].startswith(w)][:1]:
            print("COM", json.dumps(c)[:1300])
    p = d["rosters"][0]
    print("ROSTER", {k: v for k, v in p.items() if k not in ("roster", "team")}, json.dumps({**p["roster"][0], "athlete": {k: v for k, v in p["roster"][0]["athlete"].items() if k != "links"}})[:2600])
    print("SUB", json.dumps([x for x in p["roster"] if x.get("subbedIn")][:1])[:900])
    print("BOX", json.dumps(d["boxscore"]["teams"][0]["statistics"][:3]))
    print("DETAIL", json.dumps(ev["competitions"][0].get("details", [])[:2])[:1500])
print("=====END")
