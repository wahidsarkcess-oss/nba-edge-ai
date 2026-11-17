"""Prediction confidence panel (read-only), shared by the Model vs Market Totals and Prediction Confidence pages."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nba_edge.totals import confidence as K
from nba_edge.totals import market_config as mc
from nba_edge.totals import model_market as MM

CONF_COLOR = {K.HIGH: "#1a9e6f", K.MEDIUM: "#d08700", K.LOW: "#d1342f", K.INSUFFICIENT: "#8a8a8a"}
COLUMNS = ["Match", "Projected total", "80% interval", "Model", "Confidence", "Evidence basis", "Why",
           "Historical evidence", "Prospective evidence", "Market evidence", "Data freshness", "Main warnings"]


@st.cache_data(show_spinner="Assessing prediction confidence…", ttl=60)
def _confidence(db: str, threshold: float) -> pd.DataFrame:
    return K.assess_all(db, MM.compare(db, threshold=threshold)["comparisons"])


def _method_text(cfg: K.ConfidenceConfig) -> str:
    return (
        "- **Interval (model-level)** – the 80% interval comes from the model's historical errors, so its width is "
        "the same for every prediction of a version. It is compared with the spread of all game totals; it is not a "
        "per-prediction uncertainty measure and never raises confidence on its own.\n"
        "- **Historical performance** – out-of-sample evaluation of the *exact* model version (not training fit): "
        "MAE, RMSE, bias, sample size and season. The model must beat **every** simple baseline "
        f"({', '.join(K.SIMPLE_BASELINES)}) with {cfg.cluster}-clustered 95% intervals (Student-t critical values, at "
        f"least {cfg.min_clusters} {cfg.cluster}s). Fitted models ({', '.join(K.NOT_SIMPLE)}) are not part of this "
        "comparison, so no claim of superiority over all models is made. The bias warning appears only when the bias "
        "is significant with clustered standard errors.\n"
        "- **Sample sizes (cluster-aware)** – games in the same week share the scoring environment, so their errors "
        "are correlated. Every minimum is the independent-games requirement multiplied by the design effect measured "
        "on the model's own evaluation season (never below 1).\n"
        "- **Interval method** – the stored coverage figure tests the *method* one season ahead (earlier-season "
        "residuals applied to the next season). The intervals stored with predictions use the latest season's "
        "residuals and have no out-of-sample coverage of their own until enough settled predictions exist; "
        "prospective coverage is then shown and tested, using only predictions with a valid stored interval.\n"
        "- **Data freshness** – the results check recorded when the prediction was made.\n"
        "- **Prospective record** – settled predictions of the same version whose results were available *before* "
        "the prediction was made (never tipoff time, never the prediction's own game). Its MAE is compared with the "
        "historical MAE using cluster-robust standard errors for both: a significant increase is a weakness (LOW); a "
        "confidence-interval upper bound below the non-inferiority margin "
        f"({cfg.prospective_precision:.0%} of the historical MAE) is required for HIGH; anything in between is "
        "inconclusive, and the smallest degradation that could be detected is shown.\n"
        "- **Market evidence** – only the decision-time evidence stored with the prediction, re-checked "
        "independently (verified bookmaker, explicit timestamps, observed no later than the prediction and at most "
        f"{mc.decision_max_age_minutes()} minutes before it, before tipoff, one exact line with valid prices, and a "
        "referenced snapshot of the same fixture that was stored before the prediction and matches the entry); odds "
        "imported later never count. "
        f"Otherwise \"{K.MARKET_UNAVAILABLE}\"\n\n"
        "**INSUFFICIENT DATA**: no exact-version evaluation, too small a sample or too few weeks, changed evidence "
        "files or no recorded freshness. **LOW**: any measured weakness. **HIGH**: no weakness *and* valid stored "
        "market evidence *and* prospective non-inferiority on an adequate sample with assessed interval coverage – "
        "meaning no large degradation has been detected, not that future performance is guaranteed. **MEDIUM**: "
        "otherwise; the explanation lists the evidence available and the evidence missing. Missing evidence never "
        "raises confidence.")


def render(db: str, threshold: float) -> None:
    st.caption("Confidence describes how much measured evidence supports each projection. It is not a probability "
               "of any result, not a guarantee of future performance and not betting advice.")
    try:
        cfg = K.ConfidenceConfig.from_env()               # weaker-than-safeguard settings are refused here
        age_note = mc.decision_age_note()
        conf = _confidence(db, threshold)
    except ValueError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    notes = ([f"Non-default confidence settings active (stricter than the defaults): {'; '.join(cfg.non_default())}."]
             if cfg.non_default() else []) + ([age_note] if age_note else [])
    for n in notes:
        st.warning(n, icon=":material/tune:")
    if conf.empty:
        st.info("No stored projections to assess.", icon=":material/verified:")
        return
    with st.container(horizontal=True):
        for c in (K.HIGH, K.MEDIUM, K.LOW, K.INSUFFICIENT):
            st.metric(c.title(), int((conf["classification"] == c).sum()), border=True)
        has_mk = ~conf["market"].astype(str).str.startswith(("Market evidence unavailable", "stored market"))
        st.metric("With valid market evidence", int(has_mk.sum()), border=True, icon=":material/storefront:")
    ct = conf.assign(model=conf["source"].map(MM.SOURCES) + " · " + conf["model_version"],
                     warnings_short=conf["warnings"].apply(lambda w: "; ".join(w[:2]) if w else ""))
    ct = ct.sort_values(["source", "prediction_id"], ascending=[False, False]).rename(columns={
        "matchup": "Match", "pred_total": "Projected total", "interval": "80% interval", "model": "Model",
        "classification": "Confidence", "evidence_basis": "Evidence basis", "explanation": "Why",
        "warnings_short": "Main warnings", "historical_evidence": "Historical evidence",
        "prospective_evidence": "Prospective evidence", "freshness": "Data freshness", "market": "Market evidence"})
    st.dataframe(ct[COLUMNS].style.map(lambda v: f"color: {CONF_COLOR.get(v, '')}; font-weight: 700",
                                       subset=["Confidence"]),
                 hide_index=True, width="stretch", alt="Prediction confidence",
                 column_config={"Projected total": st.column_config.NumberColumn(format="%.1f")})
    with st.expander("How confidence is calculated"):
        st.markdown(_method_text(cfg))
        th = conf.dropna(subset=["eval_n"]).drop_duplicates("model_version")
        if th.empty:
            st.caption("No exact-version evaluation evidence is available for the stored projections, so no "
                       "thresholds could be derived.")
            return
        st.caption("Thresholds derived from each model's own evaluation data and inflated by its week-cluster design "
                   "effect (configurable: NBA_EDGE_CONF_Z, NBA_EDGE_CONF_EVAL_PRECISION, "
                   "NBA_EDGE_CONF_PROSPECTIVE_PRECISION, NBA_EDGE_CONF_MIN_CHECK, NBA_EDGE_CONF_CLUSTER, "
                   "NBA_EDGE_CONF_MIN_CLUSTERS, NBA_EDGE_CONF_POWER). An empty prospective minimum means the historical "
                   "MAE is too imprecise for a non-inferiority test.")
        st.dataframe(pd.DataFrame([{
            "Model version": r["model_version"], "Evaluation games": r["eval_n"], "Season": r["eval_period"],
            "Clusters": r.get("eval_clusters"), "MAE": r["eval_mae"], "RMSE": r["eval_rmse"], "Bias": r["eval_bias"],
            "Bias SE (clustered)": r["eval_bias_se"], "Design effect": r["thresholds"].get("design_effect"),
            "Min evaluation games": r["thresholds"]["min_eval_games"],
            "Min prospective games": r["thresholds"]["min_prospective_games"],
            "Non-inferiority margin": r["thresholds"].get("noninferiority_margin"),
            "Coverage tolerance": r["thresholds"].get("coverage_tolerance")} for r in th.to_dict("records")]),
            hide_index=True, width="stretch", alt="Derived confidence thresholds",
            column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                           ("MAE", "RMSE", "Bias", "Bias SE (clustered)", "Design effect", "Non-inferiority margin",
                            "Coverage tolerance")})
