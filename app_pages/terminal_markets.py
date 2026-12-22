"""Prediction Terminal - Market Intelligence: stored bookmaker prices, their implied and margin-free chances, the
model against the market, estimated value, closing-line movement and the time each price was captured.

The part 4 backtest found the market's own prices beat the model in every priced market, so no selection here is
labelled as value. Estimated value is shown for transparency only and is not a recommendation."""

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge import terminal as T
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import ghana
from nba_edge.ui import terminal_view as V

db = V.key()
st.warning("The stored record shows the bookmakers' prices beating the model in every priced market so far, so "
           "nothing on this page is marked as value. Estimated value is shown for transparency, not as advice.",
           icon=":material/info:")

tab_board, tab_vs, tab_move = st.tabs(
    ["Prices and value", "Model vs market", "Closing-line movement"],
    key="term_markets_tab", on_change="rerun")

if tab_board.open:   # lazy tab: only the open tab loads its data
    with tab_board:
        b = V.board(db)
        rows = b.get("rows") if isinstance(b, dict) else None
        rows = rows if isinstance(rows, pd.DataFrame) else pd.DataFrame()
        V.as_of(b.get("generated_at") if isinstance(b, dict) else None, "Board built")
        s = T.board_summary(rows)
        with st.container(horizontal=True):
            V.metric("Selections", f"{s['selections']:,}")
            V.metric("With a stored price", f"{s['priced']:,}")
            V.metric("Marked as value", f"{s['value']:,}")
            V.metric("Blocked by checks", f"{s['blocked']:,}")
            V.metric("Median price age", f"{s['median_age_min']:.0f} min" if s["median_age_min"] is not None else "–")
        if rows.empty:
            V.empty("No upcoming selections have a stored prediction to compare with a price.")
        else:
            with st.container(horizontal=True, vertical_alignment="bottom"):
                sport = st.segmented_control("Sport", ["All", "NBA", "Football"], default="All", key="term_mk_sport")
                priced_only = st.toggle("Only selections with a price", value=True, key="term_mk_priced")
            v = rows
            if sport in ("NBA", "Football"):
                v = v[v["sport"] == sport.lower()]
            if priced_only:
                v = v[v["odds"].notna()]
            V.kind("prediction", "Upcoming selections. Implied chance is 1 / price; market chance has the bookmaker's "
                   "margin removed; edge is the model's chance minus the market's.")
            if v.empty:
                V.empty("No stored bookmaker price for these selections yet. Free feeds price NBA games close to "
                        "tip-off and only some football markets.")
            else:
                st.dataframe(pd.DataFrame({
                    "Start (Ghana)": v["tipoff_utc"].map(kickoff_gh), "Sport": v["sport"].str.upper(),
                    "Match": [N.home_first(m, s.upper()) for m, s in zip(v["matchup"], v["sport"])],
                    "Market": v["market"], "Pick": v["selection"], "Line": v["line"],
                    "Book": v["bookmaker"], "Price": v["odds"], "Implied": v["raw_implied"],
                    "Market chance": v["market_prob"], "Model chance": v["model_prob"],
                    "Edge (pts)": v["edge_pp"], "Est. value": v["ev"],
                    "Cautious value": v["ev_cautious"], "Status": v["status"], "Why": v["reason_text"],
                    "Price captured (Ghana)": ghana.times(v["odds_time_utc"]),
                    "Age (min)": v["odds_age_minutes"]}), hide_index=True, width="stretch", column_config={
                    "Implied": st.column_config.NumberColumn(format="percent"),
                    "Market chance": st.column_config.NumberColumn(format="percent"),
                    "Model chance": st.column_config.NumberColumn(format="percent"),
                    "Edge (pts)": st.column_config.NumberColumn(format="%+.1f"),
                    "Est. value": st.column_config.NumberColumn(format="percent"),
                    "Cautious value": st.column_config.NumberColumn(format="percent"),
                    "Age (min)": st.column_config.NumberColumn(format="%.0f")})
                st.caption("Estimated value = model chance x price - 1. Cautious value first shrinks the model's chance "
                           "toward the market's. Both are hypothetical until the game settles.")

if tab_vs.open:   # lazy tab: only the open tab loads its data
    with tab_vs:
        V.kind("settled", "Each side's chances graded on the same finished games. Lower is better.")
        bt = V.backtest(db)
        pq = pd.DataFrame(bt.get("probability_quality") or [])
        if pq.empty:
            V.empty("No settled game has both a stored prediction and a stored price yet.")
        else:
            pq["better"] = ["market" if m > k else "model" for m, k in zip(pq["brier_model"], pq["brier_market"])]
            st.dataframe(pq[["comparison", "games", "brier_model", "brier_market", "logloss_model", "logloss_market",
                             "better"]], hide_index=True, width="stretch", column_config={
                "comparison": "Market", "games": "Games",
                "brier_model": st.column_config.NumberColumn("Model Brier", format="%.4f"),
                "brier_market": st.column_config.NumberColumn("Market Brier", format="%.4f"),
                "logloss_model": st.column_config.NumberColumn("Model log loss", format="%.4f"),
                "logloss_market": st.column_config.NumberColumn("Market log loss", format="%.4f"),
                "better": "Lower Brier"})
        me = V.market_eval(db)
        if isinstance(me, pd.DataFrame) and len(me):
            st.markdown("**Every market the app scores**")
            cols = [c for c in ("sport", "market", "games", "accuracy", "brier", "brier_market", "model_beats_market")
                    if c in me]
            st.dataframe(me[cols], hide_index=True, width="stretch", column_config={
                "accuracy": st.column_config.NumberColumn("Accuracy", format="percent"),
                "brier": st.column_config.NumberColumn("Model Brier", format="%.4f"),
                "brier_market": st.column_config.NumberColumn("Market Brier", format="%.4f"),
                "model_beats_market": st.column_config.CheckboxColumn("Model beats market")})
        cov = bt.get("coverage") or {}
        if cov.get("dates"):
            st.caption(f"Stored prices from {cov['dates'][0]} to {cov['dates'][1]}.")

if tab_move.open:   # lazy tab: only the open tab loads its data
    with tab_move:
        V.kind("prediction", "How each bookmaker's stored price moved from the first capture to the latest one.")
        today = T.et_day()
        games = pd.concat([V.fixtures(db, today + pd.Timedelta(days=k)) for k in (-1, 0, 1)], ignore_index=True)
        games = games[games["sport"] == "NBA"]
        if games.empty:
            V.empty("No NBA games yesterday, today or tomorrow. Price history is stored for NBA games only.")
        else:
            pick = st.selectbox("NBA game", games["game_id"], key="term_mk_game", format_func=lambda g: (
                lambda r: f"{N.home_first(r['match'])} · {kickoff_gh(r['start_utc'])} (Ghana time)")(
                games.set_index("game_id").loc[g]))
            mv = V.movement(db, pick)
            if mv.empty:
                V.empty("No stored prices for this game yet.")
            else:
                st.dataframe(pd.DataFrame({
                    "Book": mv["bookmaker"], "Market": mv["market"], "Pick": mv["selection"], "Captures": mv["snapshots"],
                    "Opening": mv["opening_odds"], "Opening line": mv["opening_line"], "Latest": mv["current_odds"],
                    "Latest line": mv["current_line"], "Price change": mv["price_change"], "Line move": mv["line_move"],
                    "First seen (Ghana)": ghana.times(mv["earliest_at"]),
                    "Latest (Ghana)": ghana.times(mv["current_at"])}), hide_index=True, width="stretch",
                    column_config={"Price change": st.column_config.NumberColumn(format="%+.2f"),
                                   "Line move": st.column_config.NumberColumn(format="%+.1f")})
        strat = pd.DataFrame(V.backtest(db).get("strategies") or [])
        if len(strat):
            V.kind("hypothetical", "Closing-line value of the model's paper picks: the price taken against the last "
                   "stored price before the start. Positive means the price got shorter after it was taken.")
            st.dataframe(strat[["strategy", "sport", "market", "clv_n", "clv_mean", "beat_close"]], hide_index=True,
                         width="stretch", column_config={
                             "clv_n": "Picks with a close", "clv_mean": st.column_config.NumberColumn("Average CLV",
                                                                                                      format="%+.3f"),
                             "beat_close": st.column_config.NumberColumn("Beat the close", format="percent")})
