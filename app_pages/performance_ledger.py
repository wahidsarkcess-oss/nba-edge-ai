"""Performance Ledger: records, units, ROI and CLV per market from one set of settled selections."""

import altair as alt
import pandas as pd
import streamlit as st

from nba_edge import record_ranges as R
from nba_edge import sportybet_names as N
from nba_edge.active_models import (
    active_champions,
    annotate_ledger,
    champion_banner,
    conflicting_totals,
)
from nba_edge.performance import build_ledger, by_period, summarize


@st.cache_data(ttl=600, show_spinner="Building the ledger from predictions, odds and verified results...")
def _ledger() -> pd.DataFrame:
    return build_ledger()


st.caption("Every number on this page comes from one ledger: **flat 1 unit per selection at the decision-time "
           "price** (the price available when the prediction was made, never a later or best price), settled "
           "from verified final scores. Win % and ROI use the same rows, so they cannot disagree. "
           "Not betting advice.")

champions = active_champions()
st.info(f"Active model per market: **{champion_banner(champions)}**. Every row below names the model that made "
        "it; *Active* marks rows from the model that currently serves that market. Historical rows are never "
        "rewritten.", icon=":material/verified:")
lg = _ledger()
if lg.empty:
    st.info("No predictions yet.", icon=":material/receipt_long:")
    st.stop()

lg = annotate_ledger(lg, champions)
sources = sorted(lg["source"].unique())
c1, c2, c3 = st.columns([1, 1, 2])
source = c1.selectbox("Engine", sources, format_func=lambda s: {"legacy": "Legacy model (every game, no filter)",
                                                               "v2": "Market champions (selection filter)",
                                                               "ml_value": "Moneyline price rule (beats the market)"
                                                               }.get(s, s))
period = c2.segmented_control("Period", ["daily", "weekly", "monthly", "all-time"], default="all-time")
sub = lg[lg["source"] == source]
tiers = sorted(sub["tier"].dropna().unique())
default_tiers = [t for t in tiers if t in ("HIGH", "MODERATE")] or tiers
tier_sel = c3.multiselect("Tiers", tiers, default=default_tiers,
                          help="NO BET rows are decisions to skip; they are never staked.")
sub = sub[sub["tier"].isin(tier_sel)]

settled = sub[sub["status"] == "settled"]
s_all = summarize(settled, ("source",)) if len(settled) else pd.DataFrame()
with st.container(horizontal=True):
    if len(s_all):
        r = s_all.iloc[0]
        st.metric("Settled selections", f"{int(r['selections']):,}", border=True)
        st.metric("Record (W-L-P)", f"{int(r['wins'])}-{int(r['losses'])}-{int(r['pushes'])}", border=True)
        st.metric("Win %", f"{r['win_pct']:.1%}" if r["win_pct"] is not None else "-", border=True,
                  help=f"Break-even at the prices taken: {r['break_even_pct']:.1%}. 95% range: "
                       f"{R.fmt((r['win_pct_low'], r['win_pct_high']), signed=False) if pd.notna(r['win_pct_low']) else '-'}.")
        st.metric("Units", f"{r['units']:+.2f}", border=True)
        st.metric("ROI", f"{r['roi']:+.1%}", border=True,
                  help=f"95% range: {R.fmt((r['roi_low'], r['roi_high'])) if pd.notna(r['roi_low']) else '-'}.")
        st.metric("Mean CLV", f"{r['clv_mean']:+.1%}" if r["clv_mean"] is not None else "n/a", border=True,
                  help=f"{r['clv_n']} selections with a comparable closing price at the same bookmaker "
                       "(moneyline price-rule bets: against the market's closing fair chance).")
        st.metric("Max drawdown", f"{r['max_drawdown']:.1f} u", border=True)
    else:
        st.metric("Settled selections", "0", border=True)
if len(s_all):
    st.caption(R.roi_line(settled["units"], settled["staked"]) + " Each range would hold the true long-run figure "
               "19 times in 20.")

if len(s_all) and s_all.iloc[0]["win_pct"] is not None and s_all.iloc[0]["roi"] < 0 \
        and s_all.iloc[0]["win_pct"] > 0.5:
    r = s_all.iloc[0]
    st.warning(f"Win rate {r['win_pct']:.1%} is below the break-even rate of {r['break_even_pct']:.1%} implied "
               f"by the average price taken ({r['avg_odds']:.2f}); that is why ROI is negative despite winning "
               "more than half.", icon=":material/info:")

st.subheader("By market")
conf = conflicting_totals(lg)
if len(conf):
    st.caption(f"{len(conf)} game(s) have total selections from different models on opposite sides (one per "
               "engine). Each is labelled with its model; only the *Active* model's row reflects the current "
               "TOTALS champion.")
t = by_period(sub, period, ("market", "model"))
if t.empty:
    st.info("No settled, priced selections for this filter yet.")
else:
    t = t.assign(roi_range=[R.fmt((lo, hi)) if pd.notna(lo) else "-" for lo, hi in zip(t["roi_low"], t["roi_high"])])
    show = t[[c for c in ("period", "market", "model", "selections", "wins", "losses", "pushes", "win_pct", "break_even_pct",
                          "avg_stated_prob", "avg_odds", "units", "roi", "roi_range", "roi_verdict", "clv_mean", "clv_n",
                          "beat_close_pct", "max_drawdown") if c in t.columns]]
    st.dataframe(show, hide_index=True, width="stretch", column_config={
        "win_pct": st.column_config.NumberColumn("Win %", format="percent"),
        "break_even_pct": st.column_config.NumberColumn("Break-even", format="percent"),
        "avg_stated_prob": st.column_config.NumberColumn("Avg stated prob", format="percent"),
        "roi": st.column_config.NumberColumn("ROI", format="percent"),
        "roi_range": st.column_config.TextColumn("ROI range (95%)"),
        "roi_verdict": st.column_config.TextColumn("Verdict"),
        "clv_mean": st.column_config.NumberColumn("Mean CLV", format="percent"),
        "beat_close_pct": st.column_config.NumberColumn("Beat close", format="percent"),
        "units": st.column_config.NumberColumn("Units", format="%+.2f"),
        "avg_odds": st.column_config.NumberColumn("Avg odds", format="%.2f"),
        "max_drawdown": st.column_config.NumberColumn("Max DD (u)", format="%.1f")})

if len(settled):
    st.subheader("Cumulative units")
    cum = settled.sort_values(["game_date", "tipoff_utc"]).copy()
    cum["cumulative_units"] = cum.groupby("market")["units"].cumsum()
    cum["n"] = cum.groupby("market").cumcount() + 1
    cum["game"] = (cum["away_team"] + " @ " + cum["home_team"]).map(N.home_first)
    st.altair_chart(alt.Chart(cum).mark_line().encode(
        x=alt.X("n:Q", title="Selection #"), y=alt.Y("cumulative_units:Q", title="Units"),
        color=alt.Color("market:N", title="Market"),
        tooltip=["game_date:T", "game:N", "market", "selection", "decimal_odds", "result", "cumulative_units"]),
        width="stretch")

with st.expander("Coverage and exclusions"):
    cov = sub.groupby(["market", "status"]).size().rename("rows").reset_index()
    st.dataframe(cov, hide_index=True)
    st.caption("**unpriced** = no complete decision-time price existed when the prediction was made (excluded "
               "from units and ROI, never filled with a later price). **pending** = game not final yet. "
               "**void** = game cancelled. This ledger is recomputed from the current verified score, so an "
               "official score correction after settlement shows here while the frozen settlement records (Live "
               "Performance) keep the original result; Live Performance lists any such game.")

with st.expander("Selection detail"):
    detail = sub.assign(home_team=sub["home_team"].map(N.nba), away_team=sub["away_team"].map(N.nba))
    cols = ["game_date", "home_team", "away_team", "market", "model", "active_for_market", "tier", "selection", "line", "model_prob", "bookmaker",
            "decimal_odds", "fair_prob", "expected_value", "closing_odds", "result", "units", "clv", "status"]
    st.dataframe(detail[cols].sort_values("game_date", ascending=False), hide_index=True, width="stretch",
                 column_config={"active_for_market": st.column_config.CheckboxColumn("Active")})
