"""Independent, read-only reproduction of the totals evidence (docs/audit/04_TOTALS_READINESS.md section 2)."""
import json, sqlite3, joblib, numpy as np, pandas as pd
from scipy.stats import norm
R=np.random.default_rng(12345)
def boot(d,n=4000): b=d[R.integers(0,len(d),(n,len(d)))].mean(1); return d.mean(),np.quantile(b,.025),np.quantile(b,.975),(b<0).mean()
# ---- A: walk-forward from saved evidence
wf=pd.read_csv('artifacts/backtests/walkforward_20261206-081407_fair_predictions.csv')
assert wf.game_id.is_unique and len(wf)==4920
# actual totals cross-checked against raw team_games
c=sqlite3.connect('file:data/db/nba_edge.db?mode=ro',uri=True)
tg=pd.read_sql("select game_id, sum(pts) tot, count(*) n from team_games group by game_id",c)
tg['game_id']=tg.game_id.astype(str).str.lstrip('0'); wf['gid']=wf.game_id.astype(str).str.lstrip('0')
x=wf.merge(tg,left_on='gid',right_on='game_id',how='left')
print("A actual totals match raw team_games:", int((x.tot==x.total).sum()),"/",len(wf), "missing",int(x.tot.isna().sum()))
for ch in ("legacy_served","legacy_lineup"):
    e1=(wf.total_v2-wf.total).to_numpy(); e0=(wf[f"total_{ch}"]-wf.total).to_numpy()
    m,lo,hi,p=boot(np.abs(e1)-np.abs(e0))
    print(f"A vs {ch}: MAE {np.abs(e1).mean():.3f} vs {np.abs(e0).mean():.3f} diff {m:+.3f} CI[{lo:+.3f},{hi:+.3f}] P={p:.3f} | RMSE {np.sqrt((e1**2).mean()):.3f} vs {np.sqrt((e0**2).mean()):.3f} | bias {e1.mean():+.2f} vs {e0.mean():+.2f}")
for f,g in wf.groupby('fold'):
    m,lo,hi,p=boot((np.abs(g.total_v2-g.total)-np.abs(g.total_legacy_served-g.total)).to_numpy())
    print(f"   {f}: {m:+.3f} [{lo:+.3f},{hi:+.3f}] P(better)={p:.2f}")
# O/U at proxy line, prior-fold sigma, written independently
folds=sorted(wf.fold.unique()); ou={}
for mdl in ("v2","legacy_served"):
    sd={f:np.std(wf.total[wf.fold==f]-wf[f"total_{mdl}"][wf.fold==f],ddof=1) for f in folds}
    rows=wf[wf.fold!=folds[0]].copy(); s=rows.fold.map({folds[i]:sd[folds[i-1]] for i in range(1,len(folds))})
    line=np.round(rows.rt_exp_total*2)/2; line=np.where(line%1==0,line+0.5,line)
    p=np.clip(norm.sf(line,rows[f"total_{mdl}"],s),1e-6,1-1e-6); y=(rows.total>line).astype(float).to_numpy()
    bins=np.minimum((p*10).astype(int),9); ece=sum(abs(y[bins==b].mean()-p[bins==b].mean())*(bins==b).sum() for b in range(10) if (bins==b).any())/len(p)
    ou[mdl]=(len(p),np.mean((p-y)**2),-np.mean(y*np.log(p)+(1-y)*np.log(1-p)),ece)
    print(f"A O/U {mdl}: n={ou[mdl][0]} brier={ou[mdl][1]:.4f} logloss={ou[mdl][2]:.4f} ece={ou[mdl][3]:.3f}")
# ---- B: live, from raw records
meta=json.load(open('artifacts/market_models/m001_20261206-083520/metadata.json'))
pr=pd.read_sql("""select p.prediction_id,p.game_id,p.created_at,coalesce(f.tipoff_utc,p.tipoff_utc) tip,p.pred_total,p.model_version
                  from predictions p left join fixtures f on f.game_id=p.game_id""",c)
print("B raw v004 records:",len(pr),"versions",pr.model_version.unique().tolist(),
      "created before tipoff:",int((pd.to_datetime(pr.created_at,utc=True)<pd.to_datetime(pr.tip,utc=True)).sum()))
pr=pr.sort_values('prediction_id').drop_duplicates('game_id')
from nba_edge.features import load_team_games
from nba_edge.ml.matchups import build_matchups
from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
from nba_edge.ml.market_models import build_dataset, raw_predictions
from nba_edge.ml.ratings import RatingParams
b=joblib.load('artifacts/market_models/m001_20261206-083520/bundle.joblib')
T=load_team_games(None); M,_=build_matchups(T)
d=build_dataset(T,RatingParams(**b["rating_params"]),matchups=M,lineup_table=compute_lineup_table(T,load_player_rows(None)))
d=d[(pd.to_datetime(d.game_date)>pd.to_datetime(meta["data_through"]))&d.home_win.notna()].reset_index(drop=True)
assert not set(d.season)&set(meta["seasons"])
o=b["combiner"].apply(raw_predictions(b["models"],d[b["feature_columns"]]))
d["m001"]=o["pred_total"].to_numpy()
j=d.merge(pr,on="game_id"); j=j.merge(tg.rename(columns={'game_id':'gid'}),left_on=j.game_id.astype(str).str.lstrip('0'),right_on='gid')
assert (j.tot==j.total).all()
e1=(j.m001-j.total).to_numpy(); e0=(j.pred_total-j.total).to_numpy(); m,lo,hi,p=boot(np.abs(e1)-np.abs(e0))
print(f"B live n={len(j)} dates {j.game_date.min()}..{j.game_date.max()}: MAE {np.abs(e1).mean():.3f} vs {np.abs(e0).mean():.3f} diff {m:+.3f} CI[{lo:+.3f},{hi:+.3f}] P(worse)={1-p:.3f} bias {e1.mean():+.2f} vs {e0.mean():+.2f}")
saved=pd.read_csv('artifacts/backtests/totals_promotion_totals_live.csv')
saved['game_id']=saved.game_id.astype(str).str.zfill(10); jj=j[['game_id','m001','pred_total']].copy(); jj['game_id']=jj.game_id.astype(str).str.zfill(10); k=saved.merge(jj,on='game_id'); print('matched',len(k))
print("B saved-vs-recomputed max abs diff m001:",float((k.total_challenger-k.m001).abs().max()),"v004:",float((k.total_champion-k.pred_total).abs().max()))
