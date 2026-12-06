"""Live Performance: settled outcomes per market and model version (moneyline, spread and totals kept apart)."""

import altair as alt
import pandas as pd
import streamlit as st

from nba_edge import live_performance as LP
from nba_edge.active_models import active_champions, champion_banner, short_version


@st.cache_data(ttl=600, show_spinner="Loading settled outcomes...")
def _records() -> pd.DataFrame:
    return LP.records()


@st.cache_data(ttl=600, show_spinner=False)
def _coverage() -> dict:
    return LP.coverage()


@st.cache_data(ttl=600, show_spinner=False)
def _integrity() -> dict:
    from nba_edge.market_settlement import integrity
    return integrity()


champions = active_champions()
st.caption("Settled outcomes of every saved prediction, one immutable record per prediction and market, written by "
           "the pipeline once a verified final score exists. **Prediction accuracy** uses every settled prediction. "
           "**Betting performance** uses only selections staked at a verified decision-time bookmaker price (flat "
           "1 unit); no price is ever filled in later. Markets and model versions are never pooled. Not betting "
           "advice.")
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
    st.markdown(f"**Betting performance · {label}** (verified decision-time prices only)")
    if not b["bets"]:
        st.caption("No selections staked at a verified decision-time price yet.")
        return
    with st.container(horizontal=True):
        st.metric("Bets", b["bets"], border=True)
        st.metric("Units", f"{b['units']:+.2f}", border=True)
        st.metric("ROI", pct(b["roi"]), border=True)
        st.metric("Avg odds", num(b["avg_odds"], "{:.2f}"), border=True,
                  help=f"Break-even win rate at these prices: {pct(b['break_even'])}")
        st.metric("Mean CLV", pct(b["clv_mean"]), border=True,
                  help=f"{b['clv_n']} bets with a comparable closing price at the same bookmaker. CLV = decision "
                       "odds x closing no-vig probability - 1, so an unchanged -110 line scores about -4.5% (the "
                       "bookmaker margin).")
        st.metric("Max drawdown", num(b["max_drawdown"], "{:.1f} u"), border=True)


def calibration_block(market: str, mv: str, label: str) -> None:
    cal = LP.calibration(rec, market, mv)
    st.markdown(f"**Calibration · {label}** - stated P(selection) vs realised hit rate")
    if cal.empty:
        st.caption("No probabilities with a graded outcome yet.")
        return
    c1, c2 = st.columns([3, 2])
    diag = alt.Chart(pd.DataFrame({"x": [0.45, 1], "y": [0.45, 1]})).mark_line(strokeDash=[4, 4], color="#8892a0") \
        .encode(x="x:Q", y="y:Q")
    pts = alt.Chart(cal).mark_circle(color="#FF7A1A").encode(
        x=alt.X("avg_prob:Q", title="Stated probability", scale=alt.Scale(domain=[0.45, 1])),
        y=alt.Y("hit_rate:Q", title="Realised hit rate", scale=alt.Scale(domain=[0, 1])),
        size=alt.Size("n:Q", title="Sample size"), tooltip=["bucket", "n", "avg_prob", "hit_rate", "gap"])
    c1.altair_chart(diag + pts, width="stretch")
    c2.dataframe(cal, hide_index=True, column_config={
        "bucket": "Confidence", "n": "Sample", "avg_prob": st.column_config.NumberColumn("Stated", format="percent"),
        "hit_rate": st.column_config.NumberColumn("Realised", format="percent"),
        "gap": st.column_config.NumberColumn("Gap", format="%+.1%")})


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


tabs = st.tabs(["Overview", "Moneyline", "Spread", "Totals", "Periods", "Model versions", "Confidence", "Errors"])

with tabs[0]:
    rows = []
    for m in LP.MARKETS:
        mv = champions[m]["version"]
        r = LP.market_report(rec, m, mv)
        b = r["betting"]
        rows.append({"market": LP.MARKET_LABELS[m], "active model": mv, "settled": r["settled"],
                     "record": f"{r['wins']}-{r['losses']}-{r['pushes']}", "accuracy": r["accuracy"],
                     "brier": r["brier"], "MAE": r.get("mae"), "bets (priced)": b["bets"], "units": b["units"],
                     "ROI": b["roi"], "mean CLV": b["clv_mean"]})
    st.markdown("**Active champion per market** - one row per market, never pooled")
    st.dataframe(pd.DataFrame(rows), hide_index=True, width="stretch", column_config={
        "accuracy": st.column_config.NumberColumn(format="percent"),
        "ROI": st.column_config.NumberColumn(format="percent"),
        "mean CLV": st.column_config.NumberColumn(format="percent"),
        "brier": st.column_config.NumberColumn(format="%.4f"), "MAE": st.column_config.NumberColumn(format="%.2f"),
        "units": st.column_config.NumberColumn(format="%+.2f")})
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
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "accuracy": st.column_config.NumberColumn(format="percent"), "roi": st.column_config.NumberColumn(format="percent"),
        "clv_mean": st.column_config.NumberColumn(format="percent"), "ece": st.column_config.NumberColumn(format="percent"),
        "units": st.column_config.NumberColumn(format="%+.2f")})
    st.caption("Accuracy columns use every settled prediction; bets/units/ROI/CLV only priced selections.")

with tabs[5]:
    t = LP.summary_table(rec, "all-time")
    t["active"] = [champions[m]["version"] == v for m, v in zip(t["market"], t["model_version"])]
    st.dataframe(t, hide_index=True, width="stretch", column_config={
        "active": st.column_config.CheckboxColumn("Active champion"),
        "accuracy": st.column_config.NumberColumn(format="percent"), "roi": st.column_config.NumberColumn(format="percent"),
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
