"""Prediction Terminal - Model Intelligence: champion against challenger, historical accuracy, Brier score and log
loss, calibration, score prediction errors and drift. Everything is computed from settled stored predictions."""

import pandas as pd
import streamlit as st

from nba_edge import terminal as T
from nba_edge.active_models import short_version
from nba_edge.ui import intel as UI
from nba_edge.ui import terminal_view as V

db = V.key()
nba, fb = V.settled(db)
sport = st.segmented_control("Sport", ["NBA", "Football"], default="NBA", key="term_mi_sport") or "NBA"
data = nba if sport == "NBA" else fb

tab_cc, tab_hist, tab_cal, tab_err, tab_drift = st.tabs(
    ["Champion vs challenger", "Historical accuracy", "Calibration", "Score errors", "Drift"],
    key="term_models_tab", on_change="rerun")

if tab_cc.open:   # lazy tab: only the open tab loads its data
    with tab_cc:
        if sport != "NBA":
            V.empty("Football has no challenger model yet: each competition runs one goals model.")
        else:
            sbs = V.side_by_side(db)
            m = sbs.get("metrics") or {}
            if not sbs or not m:
                V.empty("No challenger is running side by side yet.")
            else:
                V.kind("settled", "Both models graded on the same finished games only.")
                rows = []
                for who in ("champion", "challenger"):
                    x = m.get(who) or {}
                    rows.append({"Model": f"{who.title()} {short_version(sbs.get(who) or '')}", "Games": x.get("n"),
                                 "Accuracy": x.get("accuracy"), "Brier": x.get("brier"), "Log loss": x.get("log_loss"),
                                 "Average confidence": x.get("mean_confidence")})
                st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
                    "Accuracy": st.column_config.NumberColumn(format="percent"),
                    "Brier": st.column_config.NumberColumn(format="%.3f"),
                    "Log loss": st.column_config.NumberColumn(format="%.3f"),
                    "Average confidence": st.column_config.NumberColumn(format="percent")})
                st.progress(min(1.0, (sbs.get("games") or 0) / max(1, sbs.get("min_games") or 200)),
                            text=sbs.get("note") or "")
                st.caption("Lower Brier and log loss are better. The challenger can only replace the champion after "
                           f"{sbs.get('min_games') or 200} shared games and a manual promotion.")

if tab_hist.open:   # lazy tab: only the open tab loads its data
    with tab_hist:
        V.kind("settled")
        s = T.probability_scores(data)
        with st.container(horizontal=True):
            V.metric("Pick accuracy", V.pct(s["accuracy"]), s["n"])
            V.metric("Brier score", V.num(s["brier"]), s["n"],
                     help="Mean squared error of the chances. Football sums home, draw and away, so it is not on the "
                          "NBA scale." if sport == "Football" else "Mean squared error of the home-win chance.")
            V.metric("Log loss", V.num(s["log_loss"]), s["n"])
        if sport == "NBA":
            rec = V.live_records(db)
            if len(rec):
                from nba_edge import live_performance as LP
                st.markdown("**By market and model** (moneyline, spread and total settled records)")
                UI.table(LP.summary_table(rec, "all-time")[["market", "model_version", "predictions", "graded",
                                                             "accuracy", "prob_n", "brier", "log_loss", "ece",
                                                             "mae", "bias"]])
        if s["n"] == 0:
            V.empty(f"No settled {sport} predictions are stored yet.")

if tab_cal.open:   # lazy tab: only the open tab loads its data
    with tab_cal:
        V.kind("settled", "Stated chance of the model's pick against how often it won. Points under the dashed line "
               "mean the model was too sure.")
        UI.calibration_chart(T.calibration_table(data))

if tab_err.open:   # lazy tab: only the open tab loads its data
    with tab_err:
        V.kind("settled", "Predicted score against the final score.")
        e = T.score_errors(data)
        unit = "points" if sport == "NBA" else "goals"
        fmt = "{:.1f}" if sport == "NBA" else "{:.2f}"
        if not e.get("n"):
            V.empty("No settled games with a stored score prediction yet.")
        else:
            with st.container(horizontal=True):
                V.metric(f"Home {unit} error", V.num(e["mae_home"], fmt), e["n"], help="Mean absolute error.")
                V.metric(f"Away {unit} error", V.num(e["mae_away"], fmt), e["n"])
                V.metric(f"Total {unit} error", V.num(e["mae_total"], fmt), e["n"])
                V.metric(f"Margin error", V.num(e["mae_margin"], fmt), e["n"])
                V.metric("Total bias", V.num(e["bias_total"], "{:+.2f}"), e["n"],
                         help="Predicted minus actual total. Positive means the model predicted too high.")

if tab_drift.open:   # lazy tab: only the open tab loads its data
    with tab_drift:
        V.kind("settled")
        d = T.drift(data)
        st.markdown(f"**Last 14 days against earlier games:** {d['verdict']}.")
        with st.container(horizontal=True):
            for label, blk in (("Last 14 days", d["recent"]), ("Earlier", d["earlier"])):
                blk = blk or {}
                V.metric(f"{label} accuracy", V.pct(blk.get("accuracy")), blk.get("n", 0))
                V.metric(f"{label} Brier", V.num(blk.get("brier")), blk.get("n", 0))
        w = d["weekly"]
        if len(w):
            import altair as alt
            long = w.melt(id_vars=["week", "n"], value_vars=["accuracy", "avg_stated"], var_name="measure")
            long["measure"] = long["measure"].map({"accuracy": "Won", "avg_stated": "Stated chance"})
            st.altair_chart(alt.Chart(long).mark_line(point=True).encode(
                x=alt.X("week:T", title="Week"), y=alt.Y("value:Q", axis=alt.Axis(format="%"), title=None,
                                                        scale=alt.Scale(domain=[0.3, 0.9])),
                color=alt.Color("measure:N", title=None, scale=alt.Scale(range=[UI.ACCENT, UI.MUTED])),
                tooltip=["week:T", "n:Q", alt.Tooltip("value:Q", format=".1%")]), width="stretch")
            st.dataframe(w, hide_index=True, width="stretch", column_config={
                "week": st.column_config.DateColumn("Week of"), "n": "Games",
                "accuracy": st.column_config.NumberColumn("Won", format="percent"),
                "avg_stated": st.column_config.NumberColumn("Stated", format="percent"),
                "brier": st.column_config.NumberColumn("Brier", format="%.3f")})
