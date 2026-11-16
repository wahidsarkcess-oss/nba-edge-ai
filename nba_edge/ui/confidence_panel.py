"""Prediction confidence panel (read-only), shared by the Model vs Market Totals and Prediction Confidence pages."""

from __future__ import annotations

import pandas as pd
import streamlit as st

from nba_edge.totals import confidence as K
from nba_edge.totals import model_market as MM

CONF_COLOR = {K.HIGH: "#1a9e6f", K.MEDIUM: "#d08700", K.LOW: "#d1342f", K.INSUFFICIENT: "#8a8a8a"}


@st.cache_data(show_spinner="Assessing prediction confidence…", ttl=60)
def _confidence(db: str, threshold: float) -> pd.DataFrame:
    return K.assess_all(db, MM.compare(db, threshold=threshold)["comparisons"])


def render(db: str, threshold: float) -> None:
    st.caption("Confidence describes how much measured evidence supports each projection. It is not a probability "
               "of any result, not a guarantee of future performance and not betting advice.")
    try:
        cfg = K.ConfidenceConfig.from_env()
        conf = _confidence(db, threshold)
    except ValueError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    if conf.empty:
        st.info("No stored projections to assess.", icon=":material/verified:")
        return
    with st.container(horizontal=True):
        for c in (K.HIGH, K.MEDIUM, K.LOW, K.INSUFFICIENT):
            st.metric(c.title(), int((conf["classification"] == c).sum()), border=True)
    ct = conf.assign(model=conf["source"].map(MM.SOURCES) + " · " + conf["model_version"],
                     warnings_short=conf["warnings"].apply(lambda w: "; ".join(w[:2]) if w else ""))
    ct = ct.sort_values(["source", "prediction_id"], ascending=[False, False]).rename(columns={
        "matchup": "Match", "pred_total": "Projected total", "interval": "80% interval", "model": "Model",
        "classification": "Confidence", "evidence_basis": "Evidence basis", "explanation": "Why",
        "warnings_short": "Main warnings", "eval_n": "Evaluation games", "freshness": "Data freshness",
        "market": "Market evidence"})
    st.dataframe(ct[["Match", "Projected total", "80% interval", "Model", "Confidence", "Evidence basis", "Why",
                     "Main warnings", "Evaluation games", "Data freshness", "Market evidence"]]
                 .style.map(lambda v: f"color: {CONF_COLOR.get(v, '')}; font-weight: 700", subset=["Confidence"]),
                 hide_index=True, width="stretch", alt="Prediction confidence",
                 column_config={"Projected total": st.column_config.NumberColumn(format="%.1f"),
                                "Evaluation games": st.column_config.NumberColumn(format="%d")})
    with st.expander("How confidence is calculated"):
        st.markdown(
            "- **Interval (model-level)** – the 80% interval comes from the model's historical errors, so its width "
            "is the same for every prediction of a version. It is compared with the spread of all game totals; it "
            "is not a per-prediction uncertainty measure and never raises confidence on its own.\n"
            "- **Historical performance** – out-of-sample evaluation of the *exact* model version (not training "
            "fit): MAE, RMSE, bias, sample size and season. The model must beat **every** simple baseline "
            f"({', '.join(K.SIMPLE_BASELINES)}) with {cfg.cluster}-clustered 95% intervals. Fitted models "
            f"({', '.join(K.NOT_SIMPLE)}) are not part of this comparison, so no claim of superiority over all "
            "models is made. The bias warning appears only when the bias is significant with clustered standard "
            "errors.\n"
            "- **Interval method** – the stored coverage figure tests the *method* one season ahead (earlier-season "
            "residuals applied to the next season). The intervals stored with predictions use the latest season's "
            "residuals and have no out-of-sample coverage of their own until enough settled predictions exist; "
            "prospective coverage is then shown and tested.\n"
            "- **Data freshness** – the results check recorded when the prediction was made.\n"
            "- **Prospective record** – settled predictions of the same version whose results were available "
            "*before* the prediction was made (never tipoff time, never the prediction's own game).\n"
            "- **Market evidence** – only the decision-time evidence stored with the prediction; odds imported later "
            f"never count. Otherwise \"{K.MARKET_UNAVAILABLE}\"\n\n"
            "**INSUFFICIENT DATA**: no exact-version evaluation, too small a sample, changed evidence files or no "
            "recorded freshness. **LOW**: any measured weakness. **HIGH**: no weakness *and* stored market evidence "
            "*and* an adequate, consistent prospective record – meaning no large degradation has been detected, not "
            "that future performance is guaranteed. **MEDIUM**: otherwise; the evidence basis says what is missing "
            "(for example *historical evidence only*). Missing evidence never raises confidence.")
        th = conf.dropna(subset=["eval_n"]).drop_duplicates("model_version")
        if th.empty:
            st.caption("No exact-version evaluation evidence is available for the stored projections, so no "
                       "thresholds could be derived.")
            return
        st.caption("Thresholds derived from each model's own evaluation data (z, precision targets, minimum check "
                   "size and clustering are configurable: NBA_EDGE_CONF_Z, NBA_EDGE_CONF_EVAL_PRECISION, "
                   "NBA_EDGE_CONF_PROSPECTIVE_PRECISION, NBA_EDGE_CONF_MIN_CHECK, NBA_EDGE_CONF_CLUSTER).")
        st.dataframe(pd.DataFrame([{
            "Model version": r["model_version"], "Evaluation games": r["eval_n"], "Season": r["eval_period"],
            "MAE": r["eval_mae"], "RMSE": r["eval_rmse"], "Bias": r["eval_bias"],
            "Bias SE (clustered)": r["eval_bias_se"], "Min evaluation games": r["thresholds"]["min_eval_games"],
            "Min prospective games": r["thresholds"]["min_prospective_games"],
            "Coverage tolerance": r["thresholds"].get("coverage_tolerance")} for r in th.to_dict("records")]),
            hide_index=True, width="stretch", alt="Derived confidence thresholds",
            column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                           ("MAE", "RMSE", "Bias", "Bias SE (clustered)", "Coverage tolerance")})
