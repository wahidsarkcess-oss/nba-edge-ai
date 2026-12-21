"""Prediction Terminal - Performance Centre: daily, weekly and monthly results, NBA against football, by market
and by model, the historical return simulations and drawdown.

Accuracy comes from settled predictions. Every units / ROI / drawdown figure is hypothetical: flat 1-unit paper
stakes at stored prices. The app never placed a real bet."""

import altair as alt
import pandas as pd
import streamlit as st

from nba_edge import terminal as T
from nba_edge.ui import glass
from nba_edge.ui import intel as UI
from nba_edge.ui import terminal_view as V

db = V.key()
period = st.segmented_control("Period", ["Daily", "Weekly", "Monthly"], default="Weekly", key="term_pf_period")
period = (period or "Weekly").lower()
nba, fb = V.settled(db)
V.kind("settled", "The record so far: every stored prediction graded against its final result.")
glass.stat_cards(glass.record_items(nba, fb, T.et_day()))
form = glass.form_html(nba, fb)
if form:
    st.html(form)
V.legend()

tab_p, tab_sport, tab_mkt, tab_sim, tab_dd = st.tabs(
    ["By period", "NBA vs Football", "By market and model", "Return simulations", "Drawdown"],
    key="term_performance_tab", on_change="rerun")

if tab_p.open:   # lazy tab: only the open tab loads its data
    with tab_p:
        V.kind("settled", "The model's pick (its most likely outcome) against the final result.")
        pt = T.period_table(pd.concat([x for x in (nba, fb) if len(x)], ignore_index=True)
                            if len(nba) or len(fb) else pd.DataFrame(), period)
        if pt.empty:
            V.empty("No settled predictions are stored yet.")
        else:
            st.dataframe(pt, hide_index=True, width="stretch", column_config={
                "period": "Period", "sport": "Sport", "games": "Games",
                "accuracy": st.column_config.NumberColumn("Pick won", format="percent"),
                "avg_stated": st.column_config.NumberColumn("Stated chance", format="percent")})
        led = V.ledger(db)
        if len(led):
            from nba_edge import performance as PF
            bp = PF.by_period(led, period, by=("market",))
            bp = bp[bp["selections"] > 0] if "selections" in bp else bp
            if len(bp):
                V.kind("hypothetical", "NBA picks with a stored price, staked 1 unit each on paper.")
                UI.table(bp[[c for c in ("period", "market", "selections", "wins", "losses", "win_pct", "units", "roi",
                                         "max_drawdown", "roi_verdict") if c in bp]].rename(
                    columns={"win_pct": "accuracy", "selections": "bets"}))

if tab_sport.open:   # lazy tab: only the open tab loads its data
    with tab_sport:
        bt = V.backtest(db)
        strat = pd.DataFrame(bt.get("strategies") or [])
        sc = T.sport_comparison(nba, fb, strat)
        V.kind("settled", "Accuracy, average stated chance, Brier and log loss on finished games. Football Brier is "
               "three-way, so it is on a different scale from NBA.")
        st.dataframe(sc[["sport", "settled", "accuracy", "avg_stated", "brier", "log_loss"]], hide_index=True,
                     width="stretch", column_config={
                         "accuracy": st.column_config.NumberColumn("Pick won", format="percent"),
                         "avg_stated": st.column_config.NumberColumn("Stated chance", format="percent"),
                         "brier": st.column_config.NumberColumn("Brier", format="%.3f"),
                         "log_loss": st.column_config.NumberColumn("Log loss", format="%.3f")})
        V.kind("hypothetical", "Paper stake of 1 unit on every pick where the model's chance times the stored price "
               "was above 1, at stored prices.")
        st.dataframe(sc[["sport", "sim_bets", "sim_units", "sim_roi"]], hide_index=True, width="stretch",
                     column_config={"sim_bets": "Paper bets",
                                    "sim_units": st.column_config.NumberColumn("Units", format="%+.1f"),
                                    "sim_roi": st.column_config.NumberColumn("ROI", format="percent")})

if tab_mkt.open:   # lazy tab: only the open tab loads its data
    with tab_mkt:
        rec = V.live_records(db)
        if rec.empty:
            V.empty("No settled NBA market records yet.")
        else:
            from nba_edge import live_performance as LP
            tbl = LP.summary_table(rec, period)
            V.kind("settled", "NBA moneyline, spread and total by model version. Simulated units and ROI are a "
                   "tracking baseline (1 unit on each priced prediction), not bets the app offered.")
            UI.table(tbl[[c for c in ("period", "market", "model_version", "predictions", "graded", "accuracy",
                                      "brier", "log_loss", "sim_bets", "sim_units", "sim_roi", "clv_mean",
                                      "max_drawdown", "running_max_drawdown", "published_bets") if c in tbl]])
        me = V.market_eval(db)
        if isinstance(me, pd.DataFrame) and len(me):
            V.kind("settled", "Every market the app scores, NBA and football.")
            cols = [c for c in ("sport", "market", "games", "accuracy", "brier", "logloss", "bias_pp") if c in me]
            st.dataframe(me[cols], hide_index=True, width="stretch", column_config={
                "accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
                "brier": st.column_config.NumberColumn("Brier", format="%.4f"),
                "logloss": st.column_config.NumberColumn("Log loss", format="%.4f"),
                "bias_pp": st.column_config.NumberColumn("Bias (pts)", format="%+.1f")})

if tab_sim.open:   # lazy tab: only the open tab loads its data
    with tab_sim:
        V.kind("hypothetical", "Replays of simple rules over the stored prices. None of these were real bets, and "
               "the ranges show how wide the uncertainty still is.")
        strat = pd.DataFrame(V.backtest(db).get("strategies") or [])
        if strat.empty:
            V.empty("No settled game has a stored price to replay yet.")
        else:
            st.dataframe(strat[["strategy", "sport", "market", "settled", "won", "lost", "units", "roi", "roi_lo",
                                "roi_hi", "avg_odds"]], hide_index=True, width="stretch", column_config={
                "settled": "Bets", "units": st.column_config.NumberColumn("Units", format="%+.1f"),
                "roi": st.column_config.NumberColumn("ROI", format="percent"),
                "roi_lo": st.column_config.NumberColumn("ROI low", format="percent"),
                "roi_hi": st.column_config.NumberColumn("ROI high", format="percent"),
                "avg_odds": st.column_config.NumberColumn("Average price", format="%.2f")})
            cov = V.backtest(db).get("coverage") or {}
            if cov.get("dates"):
                st.caption(f"Stored prices from {cov['dates'][0]} to {cov['dates'][1]}.")

if tab_dd.open:   # lazy tab: only the open tab loads its data
    with tab_dd:
        led = V.ledger(db)
        priced = led[led["units"].notna()] if len(led) else led
        V.kind("hypothetical", "Cumulative paper units and the fall from the running peak, pick by pick in time order.")
        if priced.empty:
            V.empty("No settled pick has a stored price yet, so there is nothing to simulate.")
        else:
            with st.container(horizontal=True, vertical_alignment="bottom"):
                tier = st.selectbox("Pick set", sorted(priced["tier"].dropna().unique()), key="term_pf_tier")
                mkts = sorted(priced[priced["tier"] == tier]["market"].dropna().unique())
                mkt = st.selectbox("Market", mkts, key="term_pf_mkt")
            sel = priced[(priced["tier"] == tier) & (priced["market"] == mkt)].sort_values("tipoff_utc")
            dd = T.drawdown_series(sel["units"])
            with st.container(horizontal=True):
                V.metric("Paper bets", f"{len(sel):,}")
                V.metric("Units", V.num(float(dd["cumulative"].iloc[-1]), "{:+.2f}"), len(sel))
                V.metric("Max drawdown", V.num(float(-dd["drawdown"].min()), "{:.2f} u"), len(sel))
            long = dd.melt(id_vars="n", value_vars=["cumulative", "drawdown"], var_name="line")
            long["line"] = long["line"].map({"cumulative": "Cumulative units", "drawdown": "Drawdown"})
            st.altair_chart(alt.Chart(long).mark_line().encode(
                x=alt.X("n:Q", title="Pick number"), y=alt.Y("value:Q", title="Units"),
                color=alt.Color("line:N", title=None, scale=alt.Scale(range=[UI.ACCENT, UI.MUTED])),
                tooltip=["n", alt.Tooltip("value", format="+.2f")]), width="stretch")
