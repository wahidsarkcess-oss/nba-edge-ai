import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.markets.market_backtest import run_market_backtest

st.caption("Model versus market on genuinely time-aligned history only: saved predictions with a verified final "
           "result AND bookmaker odds that existed when the prediction was made. Saved probabilities are used "
           "unchanged; nothing is retrained.")
st.info("Three different things are kept apart: **historical out-of-sample model evaluation** (Model Comparison / "
        "Backtesting Lab), **live saved-prediction performance** (Performance Monitoring) and **this historical "
        "model-versus-market comparison**. Their numbers cover different games and must not be combined.",
        icon=":material/call_split:")

bt = run_market_backtest()
with st.container(horizontal=True):
    st.metric("Saved predictions", bt["predictions"], border=True)
    st.metric("Excluded: no verified result", bt["excluded_missing_results"], border=True)
    st.metric("Excluded: no decision-time odds", bt["excluded_missing_decision_odds"], border=True)
    st.metric("Valid comparisons", bt["valid_comparisons"], border=True)

if bt["valid_comparisons"] == 0:
    st.warning("No valid time-aligned comparisons yet. Every settled prediction was made before any odds were "
               "captured, so there is no evidence either way about the model versus the market. Refresh odds before "
               "predicting to build this sample.", icon=":material/hourglass_empty:")
else:
    if bt["small_sample"]:
        st.warning(f"Only {bt['valid_comparisons']} comparisons (fewer than {bt['min_sample']}): differences are "
                   "anecdotal and could easily be noise.", icon=":material/warning:")
    m, k = bt["model"], bt["market"]
    st.dataframe(pd.DataFrame([
        {"source": "Model (saved probability)", "accuracy": m["accuracy"], "log_loss": m["log_loss"], "brier": m["brier"]},
        {"source": "Market (median no-vig at decision time)", "accuracy": k["accuracy"], "log_loss": k["log_loss"],
         "brier": k["brier"]}]), hide_index=True, width="stretch", alt="Model versus market metrics",
        column_config={"accuracy": st.column_config.NumberColumn(format="percent"),
                       "log_loss": st.column_config.NumberColumn("Log loss ↓", format="%.4f"),
                       "brier": st.column_config.NumberColumn("Brier ↓", format="%.4f")})
    c1, c2 = st.columns(2)
    c1.markdown("**Model calibration**")
    c1.dataframe(pd.DataFrame(bt["calibration_model"]), hide_index=True, width="stretch", alt="Model calibration")
    c2.markdown("**Market calibration**")
    c2.dataframe(pd.DataFrame(bt["calibration_market"]), hide_index=True, width="stretch", alt="Market calibration")
    rows = bt["rows"].assign(**{c: bt["rows"][c].map(N.nba) for c in ("home_team", "away_team")})
    st.dataframe(rows, hide_index=True, width="stretch", alt="Comparison rows")

st.subheader("Closing-line probability movement", divider="gray")
cl = bt.get("closing_line")
if cl:
    st.markdown(f"{cl['pairs']} bookmaker pairs (decision snapshot vs a later closing snapshot): mean no-vig move "
                f"{cl['mean_move_pp']:+.2f} pp; share moving toward the model: "
                + (f"{cl['share_moving_toward_model']:.0%}" if cl["share_moving_toward_model"] is not None else "—"))
else:
    st.caption("Unavailable: needs a decision-time snapshot and a different closing snapshot from the same bookmaker.")

st.subheader("Closing benchmark (not tradable)", divider="gray")
cb = bt.get("closing_benchmark")
if cb:
    st.caption("Closing prices were not available at prediction time; this compares information, not a strategy.")
    st.dataframe(pd.DataFrame([{"source": "Model", **{x: cb["model"][x] for x in ("accuracy", "log_loss", "brier")}},
                               {"source": "Closing market", **{x: cb["closing_market"][x]
                                                               for x in ("accuracy", "log_loss", "brier")}}]),
                 hide_index=True, width="stretch", alt="Closing benchmark")
else:
    st.caption("Unavailable: no settled prediction has a valid closing price yet.")
st.caption("No profit simulation is shown: without decision-time prices for settled games any staking result "
           "would be empty or anecdotal.")
