"""ROI & CLV - simulated moneyline record of saved predictions and closing-line value. Read-only."""

import altair as alt
import pandas as pd
import streamlit as st

from nba_edge.db import read_sql
from nba_edge.markets import bankroll as B
from nba_edge.markets import evidence as E

st.warning("**Simulation only - not a betting recommendation.** Results replay saved predictions at the decision-time "
           "price that was available when each prediction was made. Past results, especially on a small sample, do "
           "not predict future profit.", icon=":material/info:")
st.caption("Closing-line value (CLV) compares the price at prediction time with the last price before tipoff. Beating "
           "the close consistently is the earliest reliable sign of a real edge; win/loss results need hundreds of "
           "games to mean much.")


def _db_token() -> tuple:
    r = read_sql("""SELECT (SELECT COUNT(*) FROM predictions) a, (SELECT COUNT(settled_at) FROM predictions) b,
                           (SELECT COALESCE(MAX(observation_id), 0) FROM odds_observations) c,
                           (SELECT COALESCE(MAX(updated_at), '') FROM fixtures) d""")
    return tuple(r.iloc[0].tolist())


@st.cache_data(ttl=300, show_spinner="Reading predictions and odds...")
def _evidence(token: tuple) -> dict:
    return E.build_evidence()


ev = _evidence(_db_token())
versions = sorted(ev["predictions"]["model_version"].dropna().unique()) if len(ev["predictions"]) else []
books = sorted({bi["bookmaker"] for infos in ev["book_detail"].values() for bi in infos})

with st.container(horizontal=True, vertical_alignment="bottom"):
    strategy = st.segmented_control(
        "Selection", B.STRATEGIES, default="lean", key="roi_strategy",
        format_func={"lean": "Model pick", "value": "Positive EV only"}.get,
        help="Model pick: the side the model favours. Positive EV only: the side whose model probability x price "
             "beats 1 by at least the minimum EV (can be the underdog).")
    staking = st.segmented_control("Staking", B.STAKING, default="flat", key="roi_staking",
                                   format_func={"flat": "Flat 1 unit", "kelly": "Fractional Kelly"}.get)
    book = st.selectbox("Bookmaker", ["best", *books], key="roi_book", width=200,
                        format_func=lambda b: "Best price" if b == "best" else b)
    version = st.selectbox("Model version", ["All", *versions], key="roi_version", width=200)
if not strategy or not staking:
    st.stop()

with st.container(horizontal=True, vertical_alignment="bottom"):
    min_ev = st.number_input("Minimum EV (%)", 0.0, 50.0, 2.0, 0.5, key="roi_min_ev", width=160,
                             disabled=strategy != "value") / 100
    start = st.number_input("Starting bankroll (units)", 1.0, 100000.0, 100.0, 10.0, key="roi_start", width=200)
    kmult = st.number_input("Kelly fraction", 0.05, 1.0, 0.25, 0.05, key="roi_kelly", width=140,
                            disabled=staking != "kelly", help="0.25 = quarter Kelly")
    cap = st.number_input("Max stake (% of bankroll)", 0.5, 100.0, 5.0, 0.5, key="roi_cap", width=200,
                          disabled=staking != "kelly")

r = B.run(strategy=strategy, bookmaker=book, min_ev=min_ev, staking=staking, start_bankroll=start,
          kelly_mult=kmult, max_stake_pct=cap, model_version=None if version == "All" else version, ev=ev)
bets, sim, s = r["bets"], r["simulation"], r["summary"]

if bets.empty:
    st.info("No saved predictions have a complete decision-time moneyline yet (both prices captured at or before "
            "the prediction). They appear here as the daily pipeline collects odds.", icon=":material/info:")
    st.stop()


def _f(x, fmt, none="-"):
    return none if x is None else fmt.format(x)


st.subheader("Closing-line value")
with st.container(horizontal=True, gap="small"):
    st.metric("Games with CLV", f"{s['clv_bets']} / {s['bets']}", border=True,
              help="Games whose bookmaker also has a complete closing price (known after tipoff).")
    st.metric("Beat the close", _f(s["beat_close_rate"], "{:.0%}"), border=True,
              help="Share of games where the decision-time price was higher than the closing price.")
    st.metric("Avg CLV (price)", _f(s["avg_clv_price_pct"], "{:+.2f}%"), border=True,
              help="Mean of decision odds / closing odds - 1.")
    st.metric("Avg CLV (no-vig prob.)", _f(s["avg_clv_no_vig_pp"], "{:+.2f} pp"), border=True,
              help="Mean change of the market's no-vig probability for the selected side, decision -> close. "
                   "Positive means the market moved toward the model.")

st.subheader("Simulated record")
with st.container(horizontal=True, gap="small"):
    st.metric("Settled games", f"{s['placed']}", border=True,
              help="Settled games with a stake > 0 (Kelly skips games without a model edge).")
    st.metric("Record", f"{s['wins']}-{s['losses']}", _f(s["hit_rate"], "{:.0%}", None), delta_color="off",
              border=True)
    st.metric("Profit (units)", f"{s['profit']:+.2f}", border=True)
    st.metric("ROI", _f(s["roi_pct"], "{:+.1f}%"), border=True, help="Profit / total staked.")
    st.metric("Max drawdown", f"{s['max_drawdown']:.2f}", _f(s["max_drawdown_pct"], "-{:.1f}%", None),
              delta_color="off", border=True)
    st.metric("Bankroll", f"{s['final_bankroll']:.2f}", f"{s['final_bankroll'] - start:+.2f}", border=True)

if len(sim):
    curve = pd.concat([pd.DataFrame({"n": [0], "bankroll": [start], "game": ["start"]}),
                       sim.reset_index(drop=True).assign(n=lambda d: d.index + 1,
                                                         game=lambda d: d["game_date"] + " " + d["matchup"])
                       [["n", "bankroll", "game"]]])
    line = alt.Chart(curve).mark_line(point=alt.OverlayMarkDef(size=40), strokeWidth=2, color="#2F8FE6").encode(
        x=alt.X("n:Q", title="Settled game #"), y=alt.Y("bankroll:Q", title="Bankroll (units)",
                                                         scale=alt.Scale(zero=False)),
        tooltip=["game", alt.Tooltip("bankroll:Q", format=".2f")])
    rule = alt.Chart(pd.DataFrame({"y": [start]})).mark_rule(strokeDash=[4, 4], color="#9AA6B8").encode(y="y:Q")
    st.altair_chart(rule + line, width="stretch")
    if s["placed"] < E.min_sample():
        st.caption(f"Sample of {s['placed']} settled games is below {E.min_sample()}; treat the record as anecdotal.")
else:
    st.caption("No settled games yet: the record and bankroll curve start once these games finish.")

st.subheader("Top-edge tracker", help="An experiment, not a recommendation.")
from nba_edge.markets import edge_tracker as T

_top = T.top_edges(ev=ev)
_ts = T.summary(_top)
st.caption(f"Each day's single largest moneyline edge (model pick at the decision-time price, edge "
           f"{T.min_edge_pp():g}+ points), fixed by rule so the record cannot be cherry-picked. It stays a labelled "
           f"experiment until it has {T.PROMOTE_DAYS}+ settled days, a profit and beats the closing price more "
           "often than not.")
_today = T.for_day(_top, pd.Timestamp.now(tz="America/New_York").strftime("%Y-%m-%d"))
with st.container(horizontal=True, gap="small"):
    st.metric("Top edge today", f"{_today['team']} +{_today['edge_pp']:.1f} pts" if _today else "none", border=True,
              help="Today's top edge (empty when no pick reaches the bar or prices are missing).")
    st.metric("Top-edge record", f"{_ts['wins']}-{_ts['losses']}" if _ts["settled"] else "–", border=True,
              help="Settled top-edge days.")
    st.metric("Top-edge units", f"{_ts['units']:+.2f}" if _ts["settled"] else "–", border=True)
    st.metric("Top-edge ROI", f"{_ts['roi_pct']:+.1f}%" if _ts["roi_pct"] is not None else "–", border=True)
    st.metric("Top-edge beat close", f"{_ts['beat_close']} / {_ts['clv_n']}" if _ts["clv_n"] else "–", border=True)
st.caption(f"Status: **{'meets the promotion bar' if _ts['promoted'] else 'experiment'}** · "
           f"{_ts['settled']} of {T.PROMOTE_DAYS} settled days needed.")
if len(_top):
    st.dataframe(_top.sort_values("game_date", ascending=False).head(15)[
        ["game_date", "matchup", "team", "model_prob", "decision_odds", "edge_pp", "beat_close", "won", "profit"]],
        hide_index=True, width="stretch", column_config={
            "game_date": "Date", "matchup": "Game", "team": "Pick",
            "model_prob": st.column_config.NumberColumn("Model", format="percent"),
            "decision_odds": st.column_config.NumberColumn("Price", format="%.2f"),
            "edge_pp": st.column_config.NumberColumn("Edge (pts)", format="%+.1f"),
            "beat_close": st.column_config.CheckboxColumn("Beat close"),
            "won": st.column_config.NumberColumn("Won", format="%d"),
            "profit": st.column_config.NumberColumn("Units", format="%+.2f")})

st.subheader("Games")
table = bets.merge(sim[["prediction_id", "stake", "profit", "bankroll"]], on="prediction_id", how="left") \
    if len(sim) else bets.assign(stake=None, profit=None, bankroll=None)
table = table.assign(result=table["won"].map({1: "Won", 0: "Lost"}).fillna("Pending"))
if st.segmented_control("View", ["Cards", "Table"], default="Cards", key="roi_layout") != "Table":
    from nba_edge.ui import cards

    n = st.session_state.setdefault("roi_cards", 24)
    ordered = table.sort_values(["game_date", "tipoff_utc"], ascending=False)
    st.markdown(cards.cards_html(ordered.head(n), cards.bet_card), unsafe_allow_html=True)
    if len(ordered) > n:
        st.button(f"Show more ({len(ordered) - n} left)", icon=":material/expand_more:", key="roi_more",
                  width="stretch", on_click=lambda: st.session_state.update(roi_cards=n + 24))
    st.download_button("Download CSV", table.to_csv(index=False).encode(), "roi_clv.csv", "text/csv",
                       icon=":material/download:", key="roi_csv_cards")
    st.stop()
st.dataframe(
    table.sort_values(["game_date", "tipoff_utc"], ascending=False)[
        ["game_date", "matchup", "team", "bookmaker", "model_prob", "decision_no_vig", "decision_odds", "ev",
         "closing_odds", "clv_price_pct", "clv_no_vig_pp", "result", "stake", "profit", "bankroll"]],
    hide_index=True, width="stretch",
    column_config={
        "game_date": "Date (ET)", "matchup": "Game", "team": "Side", "bookmaker": "Bookmaker",
        "model_prob": st.column_config.NumberColumn("Model P", format="percent"),
        "decision_no_vig": st.column_config.NumberColumn("Market P (no-vig)", format="percent"),
        "decision_odds": st.column_config.NumberColumn("Odds", format="%.2f"),
        "ev": st.column_config.NumberColumn("EV", format="%+.3f"),
        "closing_odds": st.column_config.NumberColumn("Closing odds", format="%.2f"),
        "clv_price_pct": st.column_config.NumberColumn("CLV %", format="%+.2f"),
        "clv_no_vig_pp": st.column_config.NumberColumn("CLV pp", format="%+.2f"),
        "result": "Result", "stake": st.column_config.NumberColumn("Stake", format="%.2f"),
        "profit": st.column_config.NumberColumn("Profit", format="%+.2f"),
        "bankroll": st.column_config.NumberColumn("Bankroll", format="%.2f"),
    })
st.download_button("Download CSV", table.to_csv(index=False).encode(), "roi_clv.csv", "text/csv",
                   icon=":material/download:", key="roi_csv")
