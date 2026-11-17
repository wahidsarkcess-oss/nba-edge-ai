import altair as alt
import pandas as pd
import streamlit as st

from nba_edge.ml.backtest import list_backtests, load_backtest, run_backtest
from nba_edge.ml.config import MODEL_LABELS, TrainingConfig
from nba_edge.ml.lineup import lineup_coverage
from nba_edge.ml.training import InsufficientDataError
from nba_edge.ml.tuning import latest_selected_params
from nba_edge.ui import data as D
from nba_edge.config import view_only

LABELS = {**MODEL_LABELS, "baseline_home_rate": "Baseline · home win rate", "baseline_elo": "Baseline · Elo",
          "baseline_historical_average": "Baseline · historical average",
          "baseline_last_season_average": "Baseline · last-season average"}

DB = D.db_key()
a = D.audit(DB, D.fingerprint(DB))
st.caption("Rolling-origin (expanding window) backtests: for each test season, models are trained on all earlier "
           "seasons, ensemble weights are fitted on the season immediately before it, and the test season is "
           "scored once. This shows how stable performance is across different historical periods.")

with st.container(border=True):
    max_folds = max(len(a.get("complete_seasons", [])) - 2, 1)
    with st.container(horizontal=True, vertical_alignment="bottom"):
        if max_folds > 1:
            folds = st.slider("Most recent folds to run", 1, max_folds, min(4, max_folds), key="bt_folds",
                              disabled=not a["ready"], width=360)
        else:                                    # a slider needs min < max; with too little history only 1 fold
            folds = 1
            st.caption("Folds to run: 1 (not enough complete seasons for more).")
        trees = st.select_slider("Trees / rounds", [100, 200, 300], value=200, key="bt_trees",
                                 disabled=not a["ready"])
        bt_lineup = st.toggle("Lineup features", key="bt_lineup", disabled=not lineup_coverage()["ready"])
        bt_tuned = st.toggle("Tuned parameters", key="bt_tuned", disabled=not latest_selected_params())
        run = st.button("Run backtest", type="primary", icon=":material/history:", key="btn_backtest",
                        disabled=view_only() or (not a["ready"]))
    st.caption("Each fold re-runs the full training protocol (≈1 minute per fold on this dataset).")
    if not a["ready"]:
        st.error("  \n".join(a["blocking"]), title="Backtesting is blocked by the data audit", icon=":material/block:")

if run:
    bar = st.progress(0.0, text="Starting…")
    try:
        r = run_backtest(cfg=TrainingConfig(n_estimators=trees, lineup_features=bool(bt_lineup),
                                            model_params=latest_selected_params() if bt_tuned else {}),
                         max_folds=folds,
                         progress=lambda f, m: bar.progress(min(max(f, 0.0), 1.0), text=m))
        st.session_state.bt_latest = r["path"]
        st.success(f"Backtest saved: {r['path']}", icon=":material/check_circle:")
    except (InsufficientDataError, ValueError) as exc:
        st.error(str(exc), icon=":material/error:")
    bar.empty()

runs = list_backtests()
if not runs:
    st.caption("No backtests yet.")
    st.stop()

pick = st.selectbox("Saved backtest", runs, format_func=lambda p: p.stem.replace("backtest_", "Run "),
                    key="bt_pick", width=360)
bt = load_backtest(pick)
cls, sc = bt["classification"], bt["scores"]
cls["label"] = cls["model"].map(lambda k: LABELS.get(k, k))
sc["label"] = sc["model"].map(lambda k: LABELS.get(k, k))
st.caption(f"{len(bt['folds'])} folds · test seasons {', '.join(f['test_season'] for f in bt['folds'])} · "
           f"lineup features: {bt['config'].get('lineup_features', False)} · tuned: "
           f"{', '.join(bt['config'].get('model_params') or {}) or 'no'} · created {bt['created_at']}")

st.subheader("Classification across folds", divider="orange")
agg = (cls.groupby("label")[["accuracy", "log_loss", "brier", "roc_auc"]]
       .agg(["mean", "std"]).round(4))
agg.columns = [f"{m}_{s}" for m, s in agg.columns]
agg = agg.sort_values("log_loss_mean").reset_index()
wins = cls.pivot_table(index="fold", columns="model", values="log_loss")
if "ensemble" in wins and "baseline_elo" in wins:
    beat = int((wins["ensemble"] < wins["baseline_elo"]).sum())
    st.info(f"Ensemble log loss beat the Elo baseline in {beat} of {len(wins)} folds.", icon=":material/insights:")
st.dataframe(agg, hide_index=True, width="stretch", alt="Mean and standard deviation of metrics across folds",
             column_config={"accuracy_mean": st.column_config.NumberColumn("Accuracy (mean)", format="percent"),
                            "accuracy_std": st.column_config.NumberColumn("± sd", format="%.3f"),
                            "log_loss_mean": st.column_config.NumberColumn("Log loss (mean) ↓", format="%.4f"),
                            "brier_mean": st.column_config.NumberColumn("Brier (mean) ↓", format="%.4f"),
                            "roc_auc_mean": st.column_config.NumberColumn("ROC-AUC (mean)", format="%.3f")})

metric = st.segmented_control("Metric", ["log_loss", "accuracy", "brier", "roc_auc"], default="log_loss",
                              key="bt_metric")
if metric:
    st.altair_chart(alt.Chart(cls).mark_line(point=True).encode(
        x=alt.X("test_season:N", title="Test season"),
        y=alt.Y(f"{metric}:Q", scale=alt.Scale(zero=False), title=metric.replace("_", " ")),
        color=alt.Color("label:N", legend=alt.Legend(orient="bottom", title=None, columns=4)),
        tooltip=["label", "test_season", alt.Tooltip(f"{metric}:Q", format=".4f"), "n_train", "n_test"]),
        height=360, alt=f"{metric} by backtest fold")

st.subheader("Score prediction across folds", divider="orange")
c1, c2 = st.columns(2, gap="medium")
with c1:
    st.altair_chart(alt.Chart(sc).mark_line(point=True).encode(
        x=alt.X("test_season:N", title="Test season"), y=alt.Y("total_mae:Q", scale=alt.Scale(zero=False),
                                                               title="Total points MAE"),
        color=alt.Color("label:N", legend=alt.Legend(orient="bottom", title=None, columns=2)),
        tooltip=["label", "test_season", alt.Tooltip("total_mae:Q", format=".2f")]),
        height=320, alt="Total points MAE by fold")
with c2:
    sagg = sc.groupby("label")[["home_mae", "away_mae", "total_mae", "margin_mae", "winner_accuracy"]].mean() \
        .sort_values("total_mae").reset_index()
    st.dataframe(sagg, hide_index=True, width="stretch", alt="Mean score metrics across folds",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                ("home_mae", "away_mae", "total_mae", "margin_mae")} |
                 {"winner_accuracy": st.column_config.NumberColumn(format="percent")})

with st.expander("Ensemble weights per fold (fitted on each fold's validation season)", icon=":material/tune:"):
    st.dataframe(bt["weights"], hide_index=True, width="stretch", alt="Ensemble weights per fold")
