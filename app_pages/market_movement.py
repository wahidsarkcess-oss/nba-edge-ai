import altair as alt
import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.db import read_sql
from nba_edge.markets.intelligence import build_alignment
from nba_edge.markets.movement import movement_table, price_history
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import ghana

st.caption("Price movement per bookmaker - bookmakers are never mixed. 'Earliest captured' is the first price "
           "NBA EDGE AI recorded, not necessarily the market's opening price. 'Feed-reported opening' is the "
           "provider's own opening-price field, shown as supplied and not independently verified.")

fx = read_sql("SELECT game_id, game_date, away_team || ' @ ' || home_team AS game, tipoff_utc, status FROM fixtures "
              "WHERE game_id IN (SELECT DISTINCT game_id FROM odds_snapshots WHERE game_id IS NOT NULL) "
              "ORDER BY tipoff_utc DESC")
if fx.empty:
    st.info("No mapped odds yet. Refresh odds on the Market Dashboard.", icon=":material/show_chart:")
    st.stop()
labels = {r.game_id: f"{r.game_date} · {N.home_first(r.game)} ({r.status})" for r in fx.itertuples()}
with st.container(horizontal=True, vertical_alignment="bottom"):
    gid = st.selectbox("Game", list(labels), format_func=labels.get, key="mm_game")
    pre_only = st.toggle("Pre-tipoff prices only", value=True, key="mm_pre")
f = fx.set_index("game_id").loc[gid]
st.caption(f"US game date {f['game_date']} · tip-off {kickoff_gh(f['tipoff_utc'])} (Ghana time)")

res = build_alignment()
a = res["assessments"]
dec = clo = None
pred_ids = res["predictions"].loc[res["predictions"]["game_id"] == gid, "prediction_id"].tolist()
if pred_ids and len(a):
    pa = a[a["prediction_id"] == pred_ids[-1]]
    dec = pa[pa["comparison_type"] == "decision"].groupby("bookmaker")["snapshot_id"].first().to_dict()
    clo = pa[pa["comparison_type"] == "closing"].groupby("bookmaker")["snapshot_id"].first().to_dict()
    st.caption(f"Decision-time / closing columns refer to prediction #{pred_ids[-1]}.")

mv = movement_table(gid, pre_tipoff_only=pre_only, decision=dec, closing=clo)
if mv.empty:
    st.info("No prices for this selection.", icon=":material/info:")
    st.stop()
if (mv["snapshots"] < 2).all():
    st.info("Only one snapshot per bookmaker has been captured for this game, so no movement can be measured yet. "
            "Each odds refresh adds a snapshot when prices change.", icon=":material/timeline:")
mv = mv.assign(**{c: ghana.times(mv[c]) for c in mv.columns if c.endswith("_at_utc")})
st.dataframe(mv, hide_index=True, width="stretch", alt="Price movement by bookmaker",
             column_config={**{c: st.column_config.NumberColumn(format="%.3f") for c in
                               ("feed_opening_odds", "earliest_captured_odds", "latest_pregame_odds", "decision_odds",
                                "closing_odds", "price_change")},
                            "price_change_pct": st.column_config.NumberColumn("Price change %", format="%+.2f"),
                            "implied_prob_change_pp": st.column_config.NumberColumn("Implied Δ (pp)", format="%+.2f"),
                            "no_vig_change_pp": st.column_config.NumberColumn("No-vig Δ (pp)", format="%+.2f"),
                            "earliest_captured_at_utc": "Earliest captured (Ghana)",
                            "latest_captured_at_utc": "Latest pregame (Ghana)",
                            "decision_captured_at_utc": "Decision-time (Ghana)",
                            "closing_captured_at_utc": "Closing (Ghana)"})

hist = price_history(gid, pre_tipoff_only=pre_only)
if hist["sid"].nunique() > hist["bookmaker"].nunique():  # more than one snapshot for at least one bookmaker
    with st.container(horizontal=True, vertical_alignment="bottom"):
        market = st.segmented_control("Market", sorted(hist["market_key"].unique()), default="moneyline",
                                      key="mm_market")
        book = st.selectbox("Bookmaker", sorted(hist["bookmaker"].unique()), key="mm_book", width=240)
    h = hist[(hist["market_key"] == market) & (hist["bookmaker"] == book)]
    h = h.assign(captured=pd.to_datetime(h["captured_at_utc"]))
    st.altair_chart(alt.Chart(h).mark_line(point=True).encode(
        x=alt.X("captured:T", title="Captured (Ghana)"),
        y=alt.Y("decimal_odds:Q", title="Decimal odds", scale=alt.Scale(zero=False)),
        color=alt.Color("selection:N", legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("selection:N"), alt.Tooltip("line:Q"), alt.Tooltip("decimal_odds:Q", format=".3f"),
                 alt.Tooltip("captured_at_utc:N")]), height=280, alt=f"{book} {market} price history")
else:
    st.caption("A price-history chart appears once a bookmaker has at least two captured snapshots for this game.")
