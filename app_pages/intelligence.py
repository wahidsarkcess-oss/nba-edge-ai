"""Performance Intelligence (personal workspace): settled performance by market and model version, with filters,
sample sizes, calibration, forecast error and version history. Read-only."""

import altair as alt
import pandas as pd
import streamlit as st

from nba_edge import access
from nba_edge import intelligence as I
from nba_edge import live_performance as LP
from nba_edge.active_models import champion_banner
from nba_edge.ui import intel as U

access.require("model_intelligence")

st.caption("Every figure is for one market and one model version, from the immutable settlement records, with its "
           "sample size beside it. Accuracy uses every settled prediction; ROI and CLV only selections staked at a "
           "verified decision-time price. A dash means no data, never zero.")

rec_all, ctx = U.load()
champs = U.champions()
st.caption(f"Active: **{champion_banner(champs)}**")
if rec_all.empty:
    U.no_data("No settled outcomes yet. The pipeline settles games after they finish.")
    st.stop()

with st.container(horizontal=True, vertical_alignment="bottom"):
    start, end = U.date_filters(rec_all, "pi_dates")
    markets = st.multiselect("Markets", I.MARKETS, format_func=U.market_label, placeholder="All markets",
                             key="pi_markets", width=320)
    models = st.multiselect("Model versions", I.model_versions(rec_all), placeholder="All versions",
                            key="pi_models", width=320)
rec = I.apply_filters(rec_all, I.Filters(start, end, tuple(markets), tuple(models)))

t_over, t_ml, t_sp, t_tot, t_per, t_ver = st.tabs(["Overview", "Moneyline", "Spread", "Totals", "Periods",
                                                   "Model versions"])

with t_over:
    cov = U.coverage(U.db_key())
    with st.container(horizontal=True):
        st.metric("Predicted games", f"{cov['predicted_games']:,}", border=True)
        st.metric("Settled games", f"{cov['settled_games']:,}", border=True)
        st.metric("Pending games", f"{cov['pending_games']:,}", border=True,
                  help=f"By reason: {cov['pending_by_reason'] or 'none'}")
        st.metric("Void games", f"{cov['void_games']:,}", border=True, help="Cancelled fixtures (never graded).")
        st.metric("Coverage of finished games", U.fmt(cov["coverage"]), border=True,
                  help="Settled / (predicted - pending - void). Below 100% means finished games await settlement.")
    from nba_edge.market_settlement import integrity
    ig = integrity()
    issues = {"score corrected after settlement": ig["score_changed_after_settlement"],
              "played on a different date than predicted": ig["played_on_different_date"],
              "disagree with the tracker": ig["tracker_disagreements"]}
    for what, games in issues.items():
        if games:
            st.warning(f"{len(games)} game(s) {what}: {', '.join(map(str, games[:15]))}", icon=":material/rule:")
    if ig["duplicates"]:
        st.error(f"{ig['duplicates']} duplicate settlement(s).", icon=":material/error:")
    st.markdown("**By market and model version**")
    ov = I.overview(rec)
    if ov.empty:
        U.no_data()
    else:
        ov["market"] = ov["market"].map(U.market_label)
        U.table(ov.drop(columns=["wins", "losses", "pushes"]))
        st.caption("Each row is one market and one model version (no pooling). n columns are the sample behind the "
                   "statistic to their left: accuracy excludes pushes and spread/total rows without a decision-time "
                   "line; MAE/RMSE use every settled projection; ROI/CLV only verified prices.")


def market_tab(market: str) -> None:
    mv = U.version_picker(rec, market, f"pi_v_{market}")
    d = I.market_detail(rec, market, mv) if mv else None
    if d is None or not d["settled"]:
        U.no_data()
        return
    b = d["betting"]
    if market == "moneyline":
        U.stats([("Settled", d["settled"], d["settled"], "int"),
                 ("Accuracy", d["accuracy"], d["wins"] + d["losses"]),
                 ("Brier score", d["brier"], d["prob_n"], "num", "Lower is better; 0.25 = coin flip."),
                 ("Log loss", d["log_loss"], d["prob_n"], "num", "Lower is better; 0.693 = coin flip."),
                 ("Calibration error", d["ece"], d["prob_n"], "num", "Sample-weighted |stated - realised|.")])
    elif market == "spread":
        U.stats([("Covers", d["covers"], d["graded"], "int"), ("Misses", d["misses"], d["graded"], "int"),
                 ("Pushes", d["pushes"], d["graded"], "int"), ("Cover rate", d["accuracy"], d["wins"] + d["losses"]),
                 ("Margin MAE", d.get("mae"), d.get("error_n"), "pts"), ("Margin RMSE", d.get("rmse"), d.get("error_n"), "pts"),
                 ("Margin bias", d.get("bias"), d.get("error_n"), "signed_pts",
                  "Mean (predicted - actual) home margin; positive = home side over-rated.")])
    else:
        U.stats([("Over accuracy", d["over_accuracy"], d["over_n"]), ("Under accuracy", d["under_accuracy"], d["under_n"]),
                 ("Pushes", d["pushes"], d["graded"], "int"), ("O/U accuracy", d["accuracy"], d["wins"] + d["losses"]),
                 ("Total MAE", d.get("mae"), d.get("error_n"), "pts"), ("Total RMSE", d.get("rmse"), d.get("error_n"), "pts"),
                 ("Total bias", d.get("bias"), d.get("error_n"), "signed_pts", "Mean (predicted - actual) total.")])
    U.stats([("ROI (flat 1u)", b["roi"], b["bets"], "pct", "Only selections with a verified decision-time price."),
             ("Units", b["units"], b["bets"], "units"),
             ("CLV", b["clv_mean"], b["clv_n"], "signed_pct", "Mean closing-line value; includes the bookmaker margin."),
             ("Max drawdown", b["max_drawdown"], b["bets"], "pts")])
    st.markdown(f"**Calibration · {U.market_label(market)} · {mv}**")
    U.calibration_chart(d["calibration"])
    e = d["errors"]
    if market != "moneyline" and e["n"]:
        st.markdown(f"**Forecast error · {e['n']} games** (predicted - actual)")
        hist = alt.Chart(e["errors"]).mark_bar(color=U.ACCENT, opacity=0.85).encode(
            x=alt.X("error:Q", bin=alt.Bin(step=4), title="Error (points)"), y=alt.Y("count():Q", title="Games"))
        st.altair_chart(hist, width="stretch")
        st.caption("Share of games within ±5 / 10 / 15 / 20 points: " +
                   " · ".join(f"{k}: {v:.0%}" for k, v in e["within"].items()))


for tab, market in ((t_ml, "moneyline"), (t_sp, "spread"), (t_tot, "total")):
    with tab:
        market_tab(market)

with t_per:
    period = st.segmented_control("Period", list(U.PERIOD_LABELS), default="weekly", format_func=U.PERIOD_LABELS.get,
                                  key="pi_period") or "weekly"
    t = LP.summary_table(rec, period)
    if t.empty:
        U.no_data()
    else:
        t["market"] = t["market"].map(U.market_label)
        U.table(t.drop(columns=["wins", "losses", "pushes", "no_line"], errors="ignore"),
                column_order=["period", "market", "model_version", "predictions", "graded", "accuracy", "prob_n",
                              "brier", "log_loss", "ece", "mae", "rmse", "bias", "sim_bets", "sim_units", "sim_roi",
                              "clv_mean", "clv_n", "close_coverage", "max_drawdown", "running_max_drawdown",
                              "published_bets", "published_units"])
        st.caption("Periods use the US-Eastern game date. Each figure has its own count: predictions (settled), "
                   "graded (accuracy), prob_n (Brier, log loss), sim_bets (simulated tracking stakes: units, ROI), "
                   "clv_n (CLV). Simulated bets are a paper baseline, not bets the app offered; published bets are "
                   "tier HIGH only.")

with t_ver:
    st.caption("Historical comparison of every model version with settled records. Display only - the active "
               "champion per market is unchanged.")
    for market in I.MARKETS:
        cv = I.compare_versions(rec, market)
        st.markdown(f"**{U.market_label(market)}** · active {champs[market]['version']}")
        if cv.empty:
            st.caption("No settled records.")
        else:
            U.table(cv[["model_version", "first_game", "last_game", "settled", "accuracy", "accuracy_n", "brier",
                        "prob_n", "mae", "error_n", "roi", "bets"]])
