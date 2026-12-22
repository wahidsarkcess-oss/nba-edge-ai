"""Live Performance: settled outcomes per market and model version (moneyline, spread and totals kept apart)."""

import altair as alt
import pandas as pd
import streamlit as st

from nba_edge import live_performance as LP
from nba_edge.active_models import active_champions, champion_banner, short_version
from nba_edge.ui import palette as P


@st.cache_data(ttl=600, show_spinner="Loading settled outcomes...")
def _records() -> pd.DataFrame:
    return LP.records()


@st.cache_data(ttl=600, show_spinner="Loading price-rule bets...")
def _price_rule_ledger() -> pd.DataFrame:
    return LP.price_rule_ledger()


@st.cache_data(ttl=600, show_spinner=False)
def _coverage() -> dict:
    return LP.coverage()


@st.cache_data(ttl=600, show_spinner=False)
def _integrity() -> dict:
    from nba_edge.market_settlement import integrity
    return integrity()


champions = active_champions()
st.caption("Settled outcomes of every saved prediction, one immutable record per prediction and market, written by "
           "the pipeline once a verified final score exists. Four kinds of record are kept apart: **predictions** "
           "(every settled prediction), **graded** (had a line and a result: accuracy, Brier, log loss), "
           "**simulated bets** (a paper 1 unit on every graded prediction with a decision-time price: a tracking "
           "baseline, not bets the app offered) and **price-rule bets** (the moneyline bets the app recommends). "
           "No price is ever filled in later. Markets and model versions are never pooled. Not betting advice.")
st.info(f"Active model per market: **{champion_banner(champions)}**. Each figure below names its market and model "
        "version.", icon=":material/verified:")

rec = _records()
cov = _coverage()
if rec.empty:
    st.info("No settled outcomes yet. The pipeline's settlement step records them after games finish "
            "(`python -m nba_edge.ml.cli settle` locally).", icon=":material/schedule:")
    if cov["pending_games_by_reason"]:
        st.caption(f"Pending games by reason: {cov['pending_games_by_reason']}")
    st.stop()


def pct(x, digits=1):
    return "-" if x is None or pd.isna(x) else f"{x:.{digits}%}"


def num(x, fmt="{:.3f}"):
    return "-" if x is None or pd.isna(x) else fmt.format(x)


def models_for(market: str) -> list[str]:
    vs = sorted(rec.loc[rec["market"] == market, "model_version"].unique())
    active = champions[market]["version"]
    return sorted(vs, key=lambda v: (v != active, v))      # the active champion first


def model_picker(market: str, key: str) -> str | None:
    vs = models_for(market)
    if not vs:
        return None
    active = champions[market]["version"]
    return st.selectbox("Model version", vs, key=key, width=360,
                        format_func=lambda v: f"{v} (active {LP.MARKET_LABELS[market].upper()} champion)"
                        if v == active else v)


def betting_block(b: dict, label: str) -> None:
    st.markdown(f"**Simulated bets · {label}** (tracking baseline: 1 unit on every graded prediction with a verified "
                "decision-time price; the app did not offer these as bets)")
    if not b["bets"]:
        st.caption("No prediction had a verified decision-time price yet.")
        return
    with st.container(horizontal=True):
        st.metric("Simulated bets", b["bets"], border=True, help=LP.COLUMN_NOTES["sim_bets"])
        st.metric("Simulated units", f"{b['units']:+.2f}", border=True)
        st.metric("Simulated ROI", pct(b["roi"]), border=True)
        st.metric("Avg odds", num(b["avg_odds"], "{:.2f}"), border=True,
                  help=f"Break-even win rate at these prices: {pct(b['break_even'])}")
        st.metric("Mean CLV", pct(b["clv_mean"]), border=True,
                  help=f"{b['clv_n']} bets with a comparable closing price at the same bookmaker. CLV = decision "
                       "odds x closing no-vig probability - 1, so an unchanged -110 line scores about -4.5% (the "
                       "bookmaker margin).")
        st.metric("Closing price found", pct(b["clv_n"] / b["bets"] if b["bets"] else None), border=True,
                  help=f"{b['clv_n']} of {b['bets']} simulated bets. {LP.COLUMN_NOTES['close_coverage']}")
        st.metric("Max drawdown", num(b["max_drawdown"], "{:.1f} u"), border=True)


def price_rule_block(pr_ledger: pd.DataFrame) -> None:
    t = LP.price_rule_table(pr_ledger, "all-time")
    st.markdown("**Price-rule bets** - the moneyline bets the app recommends (a price that beats the market's fair "
                "chance by 2-10%), flat 1 unit")
    if t.empty or not t["bets"].sum():
        st.caption("No settled price-rule bet yet.")
        return
    bets, units = int(t["bets"].sum()), float(t["units"].sum())
    w, l = int(t["wins"].sum()), int(t["losses"].sum())
    with st.container(horizontal=True):
        st.metric("Bets", bets, border=True)
        st.metric("Record (W-L)", f"{w}-{l}", border=True)
        st.metric("Units", f"{units:+.2f}", border=True)
        st.metric("ROI", pct(units / bets), border=True)
        st.metric("Pending", int(t["pending"].sum()), border=True, help="Bets whose game has no verified final yet.")
    st.caption(f"{bets} bets is far too few to judge the rule; treat these figures as a record, not proof of an edge.")


def calibration_block(market: str, mv: str, label: str) -> None:
    cal = LP.calibration(rec, market, mv)
    st.markdown(f"**Calibration · {label}** - stated P(selection) vs realised hit rate")
    if cal.empty:
        st.caption("No probabilities with a graded outcome yet.")
        return
    c1, c2 = st.columns([3, 2])
    diag = alt.Chart(pd.DataFrame({"x": [0.45, 1], "y": [0.45, 1]})).mark_line(strokeDash=[4, 4], color=P.RULE) \
        .encode(x="x:Q", y="y:Q")
    pts = alt.Chart(cal).mark_circle(color=P.GOLD).encode(
        x=alt.X("avg_prob:Q", title="Stated probability", scale=alt.Scale(domain=[0.45, 1])),
        y=alt.Y("hit_rate:Q", title="Realised hit rate", scale=alt.Scale(domain=[0, 1])),
        size=alt.Size("n:Q", title="Sample size"), tooltip=["bucket", "n", "avg_prob", "hit_rate", "gap"])
    c1.altair_chart(diag + pts, width="stretch")
    c2.dataframe(cal, hide_index=True, column_config={
        "bucket": "Confidence", "n": "Sample", "avg_prob": st.column_config.NumberColumn("Stated", format="percent"),
        "hit_rate": st.column_config.NumberColumn("Realised", format="percent"),
        "gap": st.column_config.NumberColumn("Gap", format="percent")})


def market_tab(market: str) -> None:
    mv = model_picker(market, f"lp_model_{market}")
    if mv is None:
        st.info(f"No settled {LP.MARKET_LABELS[market].lower()} outcomes yet.")
        return
    label = f"{LP.MARKET_LABELS[market]} · {short_version(mv)}"
    r = LP.market_report(rec, market, mv)
    st.markdown(f"**Prediction accuracy · {label}**")
    with st.container(horizontal=True):
        if market == "moneyline":
            st.metric("Record (W-L)", f"{r['wins']}-{r['losses']}", border=True)
        elif market == "spread":
            st.metric("Covers-misses-pushes", f"{r['covers']}-{r['misses']}-{r['pushes']}", border=True)
        else:
            st.metric("Won-lost-pushes", f"{r['wins']}-{r['losses']}-{r['pushes']}", border=True)
            st.metric("Over accuracy", pct(r["over_accuracy"]), border=True, help=f"{r['over_n']} over selections")
            st.metric("Under accuracy", pct(r["under_accuracy"]), border=True, help=f"{r['under_n']} under selections")
        st.metric("Accuracy", pct(r["accuracy"]), border=True, help="Pushes excluded.")
        st.metric("Brier", num(r["brier"], "{:.4f}"), border=True, help=f"{r['prob_n']} graded probabilities")
        st.metric("Log loss", num(r["log_loss"], "{:.4f}"), border=True)
        st.metric("Calibration error", pct(r["ece"]), border=True, help="Sample-weighted |realised - stated| per bucket")
    if market in ("spread", "total"):
        what = "margin (home - away)" if market == "spread" else "total points"
        with st.container(horizontal=True):
            st.metric(f"MAE · {what}", num(r["mae"], "{:.2f}"), border=True, help=f"{r['error_n']} games")
            st.metric("RMSE", num(r["rmse"], "{:.2f}"), border=True)
            st.metric("Bias (predicted - actual)", num(r["bias"], "{:+.2f}"), border=True)
        if r["no_line"]:
            st.caption(f"{r['no_line']} settled prediction(s) had no decision-time line: they count for forecast "
                       "error but have no cover/over-under result.")
    betting_block(r["betting"], label)
    calibration_block(market, mv, label)


tabs = st.tabs(["Overview", "Moneyline", "Spread", "Totals", "Periods", "Model versions", "Confidence", "Errors",
                "Price-rule bets"])
pr_ledger = _price_rule_ledger()

with tabs[0]:
    price_rule_block(pr_ledger)
    rows = []
    for m in LP.MARKETS:
        mv = champions[m]["version"]
        r = LP.market_report(rec, m, mv)
        b = r["betting"]
        rows.append({"market": LP.MARKET_LABELS[m], "active model": mv, "predictions": r["settled"],
                     "graded": r["graded"], "record": f"{r['wins']}-{r['losses']}-{r['pushes']}",
                     "accuracy": r["accuracy"], "brier": r["brier"], "MAE": r.get("mae"),
                     "simulated bets": b["bets"], "sim units": b["units"], "sim ROI": b["roi"],
                     "mean CLV": b["clv_mean"]})
    st.markdown("**Active champion per market** - one row per market, never pooled. Simulated bets are a tracking "
                "baseline, not bets the app offered.")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "accuracy": st.column_config.NumberColumn(format="percent"),
        "sim ROI": st.column_config.NumberColumn(format="percent"),
        "mean CLV": st.column_config.NumberColumn(format="percent"),
        "brier": st.column_config.NumberColumn(format="%.4f"), "MAE": st.column_config.NumberColumn(format="%.2f"),
        "sim units": st.column_config.NumberColumn(format="%+.2f")})
    st.caption("A champion with no settled rows yet (e.g. a newly promoted totals model) shows zeros until its "
               "first games are final; earlier models' records are under *Model versions*.")
    st.markdown("**Settlement coverage**")
    if len(cov["settled"]):
        st.dataframe(cov["settled"], hide_index=True)
    st.caption(f"Pending games by reason: {cov['pending_games_by_reason'] or 'none'} · final games not yet "
               f"settled: {cov['final_games_not_yet_settled']} (the next pipeline settlement step records them).")
    ig = _integrity()
    issues = {"score corrected after settlement (records keep the original; the Performance Ledger uses the "
              "corrected score)": ig["score_changed_after_settlement"],
              "played on a different date than predicted (settled, as in the tracker and ledger)":
                  ig["played_on_different_date"],
              "disagree with the tracker's winner settlement": ig["tracker_disagreements"]}
    flagged = {k: v for k, v in issues.items() if v}
    if ig["duplicates"]:
        st.error(f"{ig['duplicates']} duplicate settlement(s) found.", icon=":material/error:")
    for what, games in flagged.items():
        st.warning(f"{len(games)} game(s) {what}: {', '.join(map(str, games[:20]))}", icon=":material/rule:")
    if not flagged and not ig["duplicates"]:
        st.caption(f"Integrity: {ig['rows']} settlement rows, no duplicates, no corrected scores, no rescheduled "
                   "games, no disagreement with the tracker.")

for tab, market in zip(tabs[1:4], LP.MARKETS):
    with tab:
        market_tab(market)

with tabs[4]:
    period = st.segmented_control("Period", ["daily", "weekly", "monthly", "all-time"], default="weekly",
                                  key="lp_period")
    t = LP.summary_table(rec, period or "all-time")
    notes = LP.COLUMN_NOTES
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        **{k: st.column_config.Column(help=v) for k, v in notes.items()},
        "accuracy": st.column_config.NumberColumn(format="percent", help=notes["accuracy"]),
        "sim_roi": st.column_config.NumberColumn(format="percent", help=notes["sim_roi"]),
        "clv_mean": st.column_config.NumberColumn(format="percent", help=notes["clv_mean"]),
        "close_coverage": st.column_config.NumberColumn(format="percent", help=notes["close_coverage"]),
        "ece": st.column_config.NumberColumn(format="percent"),
        "sim_units": st.column_config.NumberColumn(format="%+.2f", help=notes["sim_units"])})
    st.caption("Each column has its own count: predictions (settled), graded (accuracy), prob_n (Brier, log loss), "
               "error_n (MAE), sim_bets (simulated units, ROI), clv_n (CLV). Simulated bets are a tracking baseline, "
               "not bets the app offered; published bets are tier HIGH only. max_drawdown restarts each period; "
               "running_max_drawdown counts from the first game.")
    st.markdown("**Price-rule bets by period** - the moneyline bets the app recommends")
    prt = LP.price_rule_table(pr_ledger, period or "all-time")
    if prt.empty:
        st.caption("No price-rule bets yet.")
    else:
        st.dataframe(prt, hide_index=True, width="stretch", column_config={
            "accuracy": st.column_config.NumberColumn(format="percent"),
            "roi": st.column_config.NumberColumn(format="percent"),
            "clv_mean": st.column_config.NumberColumn(format="percent"),
            "close_coverage": st.column_config.NumberColumn(format="percent"),
            "units": st.column_config.NumberColumn(format="%+.2f")})

with tabs[5]:
    t = LP.summary_table(rec, "all-time")
    t["active"] = [champions[m]["version"] == v for m, v in zip(t["market"], t["model_version"])]
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "active": st.column_config.CheckboxColumn("Active champion"),
        "accuracy": st.column_config.NumberColumn(format="percent"),
        "sim_roi": st.column_config.NumberColumn(format="percent"),
        "clv_mean": st.column_config.NumberColumn(format="percent"), "ece": st.column_config.NumberColumn(format="percent")})
    st.caption("Compare versions within one market only. Different versions may cover different games and periods.")

with tabs[6]:
    m = st.segmented_control("Market", list(LP.MARKETS), default="moneyline", key="lp_conf_market",
                             format_func=LP.MARKET_LABELS.get) or "moneyline"
    mv = model_picker(m, "lp_conf_model")
    if mv:
        calibration_block(m, mv, f"{LP.MARKET_LABELS[m]} · {short_version(mv)}")

with tabs[7]:
    m = st.segmented_control("Market", ["total", "spread"], default="total", key="lp_err_market",
                             format_func=LP.MARKET_LABELS.get) or "total"
    mv = model_picker(m, "lp_err_model")
    e = LP.error_analysis(rec, m, mv) if mv else {"n": 0}
    if not e["n"]:
        st.info("No settled forecasts for this market and model yet.")
    else:
        label = f"{LP.MARKET_LABELS[m]} · {short_version(mv)}"
        st.markdown(f"**Forecast error · {label}** (predicted - actual, {e['n']} games)")
        with st.container(horizontal=True):
            for k, v in e["within"].items():
                st.metric(f"Within ±{k}", pct(v), border=True)
        st.altair_chart(alt.Chart(e["errors"]).mark_bar().encode(
            x=alt.X("error:Q", bin=alt.Bin(step=4), title="Predicted - actual (points)"),
            y=alt.Y("count():Q", title="Games")), width="stretch")
        st.markdown("Largest misses")
        st.dataframe(e["worst"][["game_date", "game_id", "predicted_value", "actual_value", "error"]], hide_index=True)

with tabs[8]:
    price_rule_block(pr_ledger)
    bets = LP.price_rule_bets(pr_ledger)
    if len(bets):
        st.dataframe(bets, hide_index=True, width="stretch", column_config={
            "decimal_odds": st.column_config.NumberColumn("Odds", format="%.2f"),
            "fair_prob": st.column_config.NumberColumn("Market fair chance", format="percent"),
            "expected_value": st.column_config.NumberColumn("Price edge", format="percent"),
            "model_prob": st.column_config.NumberColumn("Model chance", format="percent"),
            "units": st.column_config.NumberColumn(format="%+.2f"),
            "closing_fair_prob": st.column_config.NumberColumn("Market closing fair chance", format="percent"),
            "clv": st.column_config.NumberColumn("CLV", format="percent")})
        st.caption("Read from stored predictions and prices at each prediction's decision time (the Performance "
                   "Ledger's \"Moneyline price rule\"). These bets are not yet frozen in the settlement records. "
                   "CLV here = odds taken x the market's closing fair chance (median no-vig of 3+ bookmakers' closing "
                   "prices) - 1, the same yardstick as the price edge; blank when fewer than 3 bookmakers have a "
                   "closing price.")
