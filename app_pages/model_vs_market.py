import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.markets.intelligence import LABEL, build_alignment
from nba_edge.ui import ghana

st.warning("**Informational only - not a betting recommendation.** A model-market disagreement is not evidence of "
           "value: bookmaker prices include a margin, react to information the model does not have (late injury "
           "news, lineups), and the model's live record is still tiny.", icon=":material/info:")
st.caption("Saved predictions (never recalculated) against moneyline prices, each tied to a specific snapshot. "
           "Decision-time = odds available when the prediction was made; Closing = last pre-tipoff price; "
           "Post-prediction = captured after the prediction (the model did not see it). No-vig is an approximation.")

res = build_alignment()
a, av = res["assessments"], res["availability"]
with st.container(horizontal=True, vertical_alignment="bottom"):
    ctypes = st.pills("Comparison type", list(LABEL), default=list(LABEL), format_func=LABEL.get,
                      selection_mode="multi", key="mvm_types")
if a.empty:
    st.info("No model-vs-market comparisons yet. Decision-time odds unavailable for every saved prediction.",
            icon=":material/info:")
else:
    view = a[(a["selection"] == "home") & a["comparison_type"].isin(ctypes or [])].copy()
    preds = res["predictions"].set_index("prediction_id")
    view["game"] = view["prediction_id"].map(
        lambda i: N.home_first(f"{preds.loc[i, 'away_team']} @ {preds.loc[i, 'home_team']}"))
    view["model_pick"] = view.apply(lambda r: N.nba(
        preds.loc[r["prediction_id"], "home_team" if r["model_probability"] >= 0.5 else "away_team"]), axis=1)
    view["game_date_et"] = view["prediction_id"].map(preds["game_date"])
    view["comparison"] = view["comparison_type"].map(LABEL)
    for c in ("odds_captured_at_utc", "prediction_created_at_utc"):
        view[c] = ghana.times(view[c])
    st.dataframe(view[["prediction_id", "game_date_et", "game", "model_pick", "model_probability", "bookmaker",
                       "decimal_odds", "implied_probability", "no_vig_probability", "prob_diff_pp", "expected_value",
                       "disagreement_class", "comparison", "odds_captured_at_utc", "prediction_created_at_utc",
                       "model_version", "snapshot_id"]],
                 hide_index=True, width="stretch", height=480, alt="Model versus market",
                 column_config={"game_date_et": "US game date",
                                "model_probability": st.column_config.NumberColumn("Model P(home)", format="%.3f"),
                                "implied_probability": st.column_config.NumberColumn("Implied P(home)", format="%.3f"),
                                "no_vig_probability": st.column_config.NumberColumn("No-vig P(home)", format="%.3f"),
                                "prob_diff_pp": st.column_config.NumberColumn("Model − no-vig (pp)", format="%+.1f"),
                                "expected_value": st.column_config.NumberColumn("EV/unit (home)", format="%+.3f"),
                                "decimal_odds": st.column_config.NumberColumn("Home odds", format="%.3f"),
                                "disagreement_class": "Model-market disagreement",
                                "odds_captured_at_utc": "Odds captured (Ghana)",
                                "prediction_created_at_utc": "Predicted (Ghana)"})
missing = av[(av["comparison_type"] == "decision") & ~av["available"]]["prediction_id"].nunique() if len(av) else 0
st.caption(f"Decision-time odds unavailable for {missing} of {res['predictions'].shape[0]} saved predictions.")
