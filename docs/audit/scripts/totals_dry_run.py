"""Promote/rollback dry run on COPIES only.
Usage: cp data/db/nba_edge.db D/db.db; cp -r artifacts/market_models D/mm; PYTHONPATH=. python docs/audit/scripts/totals_dry_run.py D"""
import hashlib, json, os, subprocess, sys
from datetime import UTC, datetime
import pandas as pd
import sys
S=sys.argv[1].rstrip('/')+'/'   # folder with throwaway copies: db.db and mm/
env={**os.environ,"NBA_EDGE_DB_PATH":S+"db.db","NBA_EDGE_MARKET_MODELS_DIR":S+"mm","PYTHONPATH":"."}
os.environ.update(env)
from nba_edge.db import read_sql
from nba_edge.ml import promotion as pr
from nba_edge.market_predict import market_assignments
from pathlib import Path
DB=Path(S+"db.db")
V='m001_20261206-083520'
def h(df): return hashlib.sha256(pd.util.hash_pandas_object(df.reset_index(drop=True).astype(str),index=False).values.tobytes()).hexdigest()[:16]
def fingerprint():
    from nba_edge.performance import build_ledger
    from nba_edge.ml.predict import predict_matchup as predict_game
    now=datetime(2026,12,6,9,0,tzinfo=UTC)
    lg=build_ledger(DB,now=now)
    fx=read_sql("select * from fixtures where status='scheduled' order by tipoff_utc limit 3",path=DB)
    v4=[predict_game(int(r.home_team_id),int(r.away_team_id),str(r.game_date),db_path=DB) for r in fx.itertuples()]
    return {"legacy_registry":hashlib.sha256(open('artifacts/models/registry.json','rb').read()).hexdigest()[:16],
            "predictions_table":h(read_sql("select * from predictions order by prediction_id",path=DB)),
            "market_predictions_rows":len(read_sql("select * from market_predictions",path=DB)),
            "ledger_legacy_rows":h(lg[lg.source=="legacy"].drop(columns=[c for c in lg.columns if c in ("age","as_of")],errors="ignore")),
            "ledger_legacy_ml_spread":h(lg[(lg.source=="legacy")&lg.market.isin(["moneyline","spread"])]),
            "ledger_v2_rows":int((lg.source=="v2").sum()),
            "v004_ml_spread_outputs":[(round(p["home_win_prob"],12),round(p["pred_margin"],9)) for p in v4],
            "overall_champion":pr.load_registry()["champion"],
            "assignments":market_assignments()}
before=fingerprint(); print("BEFORE",json.dumps(before))
r=subprocess.run([sys.executable,"-m","nba_edge.ml.cli","markets","promote","--market","total","--version",V],env=env,capture_output=True,text=True)
print("PROMOTE exit",r.returncode, r.stdout.strip().splitlines()[-2:], r.stderr[-300:])
reg=pr.load_registry(); print("REGISTRY after promote:",json.dumps({k:reg.get(k) for k in ("champion","market_champions")}), "history:",[ (x.get("market"),x["from"],x["to"]) for x in reg["history"]])
for mk in ("moneyline","spread","total"): print("  serves",mk,"->",pr.market_champion(mk))
after=fingerprint(); print("AFTER ",json.dumps(after))
print("UNCHANGED (ml/spread/legacy):",{k:before[k]==after[k] for k in ("legacy_registry","predictions_table","ledger_legacy_rows","ledger_legacy_ml_spread","v004_ml_spread_outputs","overall_champion")})
# serve one game through the v2 path against the copy
from nba_edge.market_predict import predict_markets
fx=read_sql("select * from fixtures where status='scheduled' order by tipoff_utc limit 1",path=DB).iloc[0].to_dict()
try:
    res=predict_markets(fx,DB,record=True)
    print("PREDICT:",res.get("error") or [(m["market"],round(m["pred_value"],2),m["tier"]) for m in res["markets"]], res.get("versions"))
except Exception as e: print("PREDICT exception",type(e).__name__,e)
print("market_predictions on copy:",read_sql("select market,model_version from market_predictions",path=DB).values.tolist())
r=subprocess.run([sys.executable,"-m","nba_edge.ml.cli","markets","rollback","--market","total"],env=env,capture_output=True,text=True)
print("ROLLBACK exit",r.returncode,r.stdout.strip(),r.stderr[-300:])
reg=pr.load_registry(); print("REGISTRY after rollback:",json.dumps({k:reg.get(k) for k in ("champion","market_champions")}),"assignments:",market_assignments())
print("history:",[(x.get("market"),x["from"],x["to"]) for x in reg["history"]])
