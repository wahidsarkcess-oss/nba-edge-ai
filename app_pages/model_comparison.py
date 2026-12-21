import altair as alt
import pandas as pd
import streamlit as st

from nba_edge.ml import registry
from nba_edge.ml.config import MODEL_LABELS
from nba_edge.ml.matchups import describe_matchup_feature
from nba_edge.ui import data as D
from nba_edge.ui import palette as P

LABELS = {**MODEL_LABELS, "baseline_home_rate": "Baseline · home win rate", "baseline_elo": "Baseline · Elo",
          "baseline_historical_average": "Baseline · historical average",
          "baseline_last_season_average": "Baseline · last-season average"}

versions = registry.list_versions()
if not versions:
    st.info("Train a model in the Model Training Center to see evaluation results.", title="No trained models",
            icon=":material/model_training:")
    st.page_link("app_pages/model_training.py", label="Open Model Training Center", icon=":material/arrow_forward:")
    st.stop()

ids = [v["version"] for v in versions]
active = registry.active_version()
version = st.selectbox("Model version", ids, index=ids.index(active) if active in ids else 0, key="cmp_version",
                       width=360)
meta = D.model_metadata(version)
sp = meta["split"]

# ---------------------------------------------------------------- research version comparison
research = [v for v in versions if v["kind"] == "research"]
if len(research) > 1:
    with st.expander("Compare research versions (same held-out test season only)", icon=":material/compare_arrows:",
                     expanded=True):
        rows = []
        for v in research:
            mv = D.model_metadata(v["version"])
            e, b = mv["test_metrics"]["ensemble"], mv["test_metrics"]["baseline_elo"]
            rows.append({"version": v["version"], "test_season": mv["split"]["test_season"],
                         "lineup": mv["config"].get("lineup_features", False),
                         "tuned": ", ".join(mv["config"].get("model_params") or {}) or "no",
                         "accuracy": e["accuracy"], "log_loss": e["log_loss"], "brier": e["brier"],
                         "roc_auc": e["roc_auc"], "elo_log_loss": b["log_loss"],
                         "total_mae": mv["test_metrics"]["scores"]["ensemble"]["total_mae"]})
        cmp_df = pd.DataFrame(rows)
        st.dataframe(cmp_df, hide_index=True, width="stretch", alt="Research version comparison",
                     column_config={"accuracy": st.column_config.NumberColumn(format="percent"),
                                    **{c: st.column_config.NumberColumn(format="%.4f")
                                       for c in ("log_loss", "brier", "roc_auc", "elo_log_loss")},
                                    "total_mae": st.column_config.NumberColumn("Total MAE", format="%.2f"),
                                    "lineup": st.column_config.CheckboxColumn("Lineup")})
        if cmp_df["test_season"].nunique() > 1:
            st.caption("Rows with different test seasons are not directly comparable.")

if meta.get("kind") == "production":
    st.info("Production models are fitted on every completed season, so there is no untouched test season. "
            "Shown: the out-of-sample pass on the latest completed season (models fitted on earlier seasons only, "
            "before the final refit) and the held-out results of the reference research model.",
            icon=":material/info:")
    vm = meta["validation_metrics"]
    rows = [{"model": LABELS.get(k, k), **{m: v.get(m) for m in ("accuracy", "roc_auc", "log_loss", "brier")},
             "weight": meta["class_weights"].get(k)} for k, v in vm.items() if k != "scores"]
    st.subheader(f"Out-of-sample pass · {sp['validation_season']}", divider="orange")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", alt="Production out-of-sample metrics",
                 column_config={"accuracy": st.column_config.NumberColumn(format="percent"),
                                **{c: st.column_config.NumberColumn(format="%.4f") for c in ("roc_auc", "log_loss", "brier")},
                                "weight": st.column_config.ProgressColumn("Ensemble weight", min_value=0.0, max_value=1.0,
                                                                          format="%.2f")})
    st.caption("The ensemble row is in-sample for its weights (fitted on this season).")
    sc = vm.get("scores", {})
    st.dataframe(pd.DataFrame([{"model": LABELS.get(k, k), "home_mae": v["home"]["mae"], "away_mae": v["away"]["mae"],
                                "total_mae": v["total_mae"], "margin_mae": v["margin_mae"]} for k, v in sc.items()]),
                 hide_index=True, width="stretch", alt="Production score metrics")
    q = meta.get("residual_quantiles") or {}
    if q.get("total"):
        st.markdown(f"**Score interval residuals** ({q['n']:,} games, {q['source']}): 80% total-points interval "
                    f"{q['total']['0.10']:+.1f} / {q['total']['0.90']:+.1f} around the projection.")
    ref = meta.get("reference_evaluation")
    if ref:
        e = ref["test_metrics"]["ensemble"]
        st.subheader(f"Reference held-out evaluation · {ref['version']}", divider="gray")
        st.markdown(f"Test season {ref['split']['test_season']}: accuracy {e['accuracy']:.1%}, log loss "
                    f"{e['log_loss']:.4f}, Brier {e['brier']:.4f} (Elo {ref['test_metrics']['baseline_elo']['log_loss']:.4f}).")
    st.stop()
st.caption(f"Trained on {sp['train_seasons'][0]} → {sp['train_seasons'][-1]} "
           f"({meta['n_games']['train']:,} games) · validation {sp['validation_season']} "
           f"({meta['n_games']['validation']:,}) · test {sp['test_season']} ({meta['n_games']['test']:,} games, "
           "never used for fitting, calibration or weighting).")

# ---------------------------------------------------------------- classification
st.subheader(f"Home-win classification · test season {sp['test_season']}", divider="orange")
rows = []
for k, v in meta["test_metrics"].items():
    if k == "scores":
        continue
    rows.append({"model": LABELS.get(k, k), "key": k, **{m: v.get(m) for m in
                ("accuracy", "precision", "recall", "f1", "roc_auc", "log_loss", "brier", "ece")},
                 "weight": meta["class_weights"].get(k)})
cls = pd.DataFrame(rows)
best_ll = cls["log_loss"].min()
st.dataframe(
    cls.drop(columns="key"), hide_index=True, width="stretch", alt="Test-season classification metrics",
    column_config={
        "accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
        "precision": st.column_config.NumberColumn("Precision", format="%.3f"),
        "recall": st.column_config.NumberColumn("Recall", format="%.3f"),
        "f1": st.column_config.NumberColumn("F1", format="%.3f"),
        "roc_auc": st.column_config.NumberColumn("ROC-AUC", format="%.3f"),
        "log_loss": st.column_config.NumberColumn("Log loss ↓", format="%.4f"),
        "brier": st.column_config.NumberColumn("Brier ↓", format="%.4f"),
        "ece": st.column_config.NumberColumn("Calib. error ↓", format="%.3f",
                                             help="Expected calibration error over 10 probability bins"),
        "weight": st.column_config.ProgressColumn("Ensemble weight", min_value=0.0, max_value=1.0, format="%.2f"),
    },
)
ens, elo = meta["test_metrics"]["ensemble"], meta["test_metrics"]["baseline_elo"]
delta_ll = ens["log_loss"] - elo["log_loss"]
verdict = ("lower (better) than" if delta_ll < -0.002 else "higher (worse) than" if delta_ll > 0.002
           else "about the same as")
st.info(f"Ensemble test log loss is {ens['log_loss']:.4f}, {verdict} the Elo baseline ({elo['log_loss']:.4f}); "
        f"accuracy {ens['accuracy']:.1%} vs {elo['accuracy']:.1%}. Always-pick-home baseline accuracy: "
        f"{meta['test_metrics']['baseline_home_rate']['accuracy']:.1%}. Judge models on out-of-sample log loss / "
        "Brier against these baselines, not on training fit.", icon=":material/insights:")

with st.expander("Validation-season metrics (used for model weighting)", icon=":material/rule:"):
    vrows = [{"model": LABELS.get(k, k), **{m: v.get(m) for m in ("accuracy", "roc_auc", "log_loss", "brier")}}
             for k, v in meta["validation_metrics"].items() if k != "scores"]
    st.dataframe(pd.DataFrame(vrows), hide_index=True, width="stretch", alt="Validation metrics")
    st.caption("The ensemble's validation numbers are in-sample for its weights and are shown for reference only.")
    st.json(meta.get("calibration_info", {}), expanded=False)

c1, c2 = st.columns(2, gap="medium")
with c1:
    with st.container(border=True):
        st.markdown("**Calibration (reliability) on the test season**")
        cal = pd.concat([pd.DataFrame(v).assign(model=LABELS.get(k, k)) for k, v in meta["calibration"].items()])
        pick = st.pills("Models", sorted(cal["model"].unique()), selection_mode="multi",
                        default=[LABELS["ensemble"], LABELS["baseline_elo"]], key="cal_models")
        cal = cal[cal["model"].isin(pick or [])]
        diag = alt.Chart(pd.DataFrame({"x": [0, 1], "y": [0, 1]})).mark_line(strokeDash=[4, 4], color=P.RULE) \
            .encode(x="x:Q", y="y:Q")
        pts = alt.Chart(cal).mark_line(point=True).encode(
            x=alt.X("mean_predicted:Q", title="Mean predicted home-win probability", scale=alt.Scale(domain=[0, 1])),
            y=alt.Y("observed:Q", title="Observed home-win rate", scale=alt.Scale(domain=[0, 1])),
            color=alt.Color("model:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=["model", alt.Tooltip("mean_predicted:Q", format=".2f"), alt.Tooltip("observed:Q", format=".2f"),
                     "count"])
        st.altair_chart(diag + pts, height=340, alt="Calibration curve")
with c2:
    with st.container(border=True):
        st.markdown("**Feature importance** (final fit)")
        imp_models = [k for k in meta["feature_importance"]]
        im = st.segmented_control("Model", imp_models, default="xgboost" if "xgboost" in imp_models else None,
                                  format_func=lambda k: LABELS.get(k, k), key="imp_model")
        if im:
            imp = pd.Series(meta["feature_importance"][im]).head(15).reset_index()
            imp.columns = ["feature", "importance"]
            imp["description"] = imp["feature"].map(describe_matchup_feature)
            st.altair_chart(alt.Chart(imp).mark_bar(color=P.GOLD).encode(
                x=alt.X("importance:Q", title="Importance" + (" (|coef|, standardised)" if im ==
                                                               "logistic_regression" else "")),
                y=alt.Y("feature:N", sort="-x", title=None),
                tooltip=["feature", "description", alt.Tooltip("importance:Q", format=".4f")]),
                height=340, alt="Feature importance")

# ---------------------------------------------------------------- regression
st.subheader(f"Score prediction · test season {sp['test_season']}", divider="orange")
srows = []
for k, v in meta["test_metrics"]["scores"].items():
    srows.append({"model": LABELS.get(k, k), "home_mae": v["home"]["mae"], "home_rmse": v["home"]["rmse"],
                  "home_r2": v["home"]["r2"], "away_mae": v["away"]["mae"], "away_rmse": v["away"]["rmse"],
                  "away_r2": v["away"]["r2"], "total_mae": v["total_mae"], "total_bias": v["total_bias"],
                  "margin_mae": v["margin_mae"], "winner_accuracy": v["winner_accuracy"]})
fmt = {c: st.column_config.NumberColumn(format="%.2f") for c in
       ("home_mae", "home_rmse", "away_mae", "away_rmse", "total_mae", "total_bias", "margin_mae")}
fmt.update({c: st.column_config.NumberColumn(format="%.3f") for c in ("home_r2", "away_r2")})
fmt["winner_accuracy"] = st.column_config.NumberColumn("Winner from scores", format="percent")
st.dataframe(pd.DataFrame(srows), hide_index=True, width="stretch", column_config=fmt,
             alt="Test-season score prediction metrics")
st.caption("MAE/RMSE in points. Total bias = mean(predicted total − actual total). "
           "R² is relative to predicting the test-season mean.")

pred = D.test_predictions(version)
if not pred.empty:
    pred = pred.assign(actual_total=pred["home_pts"] + pred["away_pts"],
                       pred_total=pred["pred_home_pts"] + pred["pred_away_pts"])
    pred["total_error"] = pred["pred_total"] - pred["actual_total"]
    long = pd.concat([
        pred[["home_pts", "pred_home_pts"]].set_axis(["actual", "predicted"], axis=1).assign(side="Home"),
        pred[["away_pts", "pred_away_pts"]].set_axis(["actual", "predicted"], axis=1).assign(side="Away"),
    ])
    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown("**Actual vs predicted points** (ensemble)")
            lo, hi = float(long[["actual", "predicted"]].min().min()) - 3, float(long[["actual", "predicted"]].max().max()) + 3
            diag = alt.Chart(pd.DataFrame({"x": [lo, hi], "y": [lo, hi]})).mark_line(
                strokeDash=[4, 4], color=P.RULE).encode(x="x:Q", y="y:Q")
            sc = alt.Chart(long).mark_circle(size=18, opacity=0.45).encode(
                x=alt.X("predicted:Q", scale=alt.Scale(domain=[lo, hi]), title="Predicted"),
                y=alt.Y("actual:Q", scale=alt.Scale(domain=[lo, hi]), title="Actual"),
                color=alt.Color("side:N", legend=alt.Legend(orient="bottom", title=None)))
            st.altair_chart(diag + sc, height=340, alt="Actual versus predicted points")
    with c2:
        with st.container(border=True):
            st.markdown("**Total-points prediction error** (predicted − actual)")
            st.altair_chart(alt.Chart(pred).mark_bar(color=P.BLUE).encode(
                x=alt.X("total_error:Q", bin=alt.Bin(step=5), title="Error (points)"),
                y=alt.Y("count():Q", title="Games")), height=340, alt="Histogram of total points error")
