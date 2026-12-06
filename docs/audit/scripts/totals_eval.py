"""Totals-only promotion evidence (docs/audit/03_TOTALS_PROMOTION.md). Run: PYTHONPATH=. python docs/audit/scripts/totals_eval.py"""
import json, sys, numpy as np, pandas as pd
from nba_edge.ml import promotion as pr
from nba_edge.ml.totals_eval import live_totals_frame, market_totals_comparison, legacy_total_sigma
SP='artifacts/backtests/totals_promotion_'
V='m001_20261206-083520'
wf=pd.read_csv('artifacts/backtests/walkforward_20261206-081407_fair_predictions.csv')
ev=json.load(open('artifacts/backtests/walkforward_20261206-081407.json'))
_,meta=pr.load_market_bundle(V)
v4=json.load(open('artifacts/models/v004_20261113-233844/metadata.json'))
out={"config_mismatch":pr.config_mismatch(meta["config"],ev["market_config"]),"m001_seasons":meta["seasons"],
     "m001_data_through":meta.get("data_through")}
# chronology of walk-forward
out["folds"]=ev.get("folds")
live=live_totals_frame(V)
out["live_dates"]=[str(live.game_date.min()),str(live.game_date.max())]; out["live_seasons"]=sorted(live.season.unique())
assert pd.to_datetime(live.game_date).min()>pd.to_datetime(meta["data_through"])
for ch in ("legacy_served","legacy_lineup","legacy_pregame"):
    out[f"gate_vs_{ch}"]=pr.evaluate_totals_challenger(wf,ch,"v2",live=live if ch=="legacy_served" else None)
# extra descriptive: per fold MAE/RMSE/bias for each model
rows=[]
for f,g in wf.groupby("fold"):
    for mdl in ("v2","legacy_served","legacy_lineup"):
        e=g[f"total_{mdl}"]-g.total
        rows.append({"fold":f,"model":mdl,"mae":e.abs().mean(),"rmse":np.sqrt((e**2).mean()),"bias":e.mean()})
out["per_fold"]=rows
# RMSE bootstrap (MSE diff)
t=wf.total.to_numpy(); d=(wf.total_v2-t)**2-(wf.total_legacy_served-t)**2
rng=np.random.default_rng(0); b=d.to_numpy()[rng.integers(0,len(d),(2000,len(d)))].mean(1)
out["mse_diff"]={"diff":float(d.mean()),"ci":[float(np.quantile(b,.025)),float(np.quantile(b,.975))],"p_better":float((b<0).mean())}
# v2 with its own built-in sigma at proxy line (all 4 folds)
from scipy.stats import norm
line=pr.proxy_total_line(wf.rt_exp_total); y=(wf.total>line).astype(float)
p=1-norm.cdf((line-wf.total_v2)/wf.sigma_total); 
out["v2_builtin_sigma_proxy"]={"n":len(wf),"brier":float(np.mean((p-y)**2)),"log_loss":float(pr._ll(y.to_numpy(),p).mean()),"ece":pr._ece(y.to_numpy(),np.asarray(p)),
   "coverage80":float(np.mean(np.abs(wf.total-wf.total_v2)<=norm.ppf(.9)*wf.sigma_total))}
# live block
lt=live.total
out["live_metrics"]={m:{"n":len(live),"mae":float((live[c]-lt).abs().mean()),"rmse":float(np.sqrt(((live[c]-lt)**2).mean())),"bias":float((live[c]-lt).mean())}
                    for m,c in (("m001","total_challenger"),("v004_recorded","total_champion"))}
sig=legacy_total_sigma(v4); out["v004_sigma"]=sig
out["m001_sigma"]=float(live.sigma_challenger.iloc[0])
mk=market_totals_comparison(live,sig)
G,B=mk.pop("games"),mk.pop("bets"); out["market"]=mk
G.to_csv(SP+"totals_market_games.csv",index=False); B.to_csv(SP+"totals_market_bets.csv",index=False); live.to_csv(SP+"totals_live.csv",index=False)
# CLV/line diagnostics on decision vs closing line availability
out["closing_line_available"]=int(G.closing_line.notna().sum())
json.dump(out,open(SP+"totals_eval.json","w"),indent=1,default=lambda o: o.tolist() if hasattr(o,"tolist") else str(o))
def strip(x):
    if isinstance(x,dict): return {k:strip(v) for k,v in x.items() if k not in ("p","y")}
    return x
print(json.dumps(strip(out),indent=1,default=lambda o: o.tolist() if hasattr(o,"tolist") else str(o)))
