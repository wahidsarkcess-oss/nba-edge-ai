"""Market Value Board (part 4): model probability against the market for every upcoming NBA and football selection
the app can price, with the quality gates that decide whether a price may be called value. Research only."""

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.market_intel import backtest, board, catalog
from nba_edge.market_intel import movement as mi_movement
from nba_edge.market_intel.evaluate import REASON_TEXT
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import ghana

st.title("Market Value Board")
st.caption("Research labels only. NBA EDGE AI never places bets; nothing on this page is sent anywhere or used for "
           "picks, alerts, the ledger or accumulator legs. \"Value\" means every quality check passed and the expected "
           "value stays above zero even at the cautious end of the model's uncertainty.")


@st.cache_data(ttl=900, show_spinner="Checking prices against the model...")
def _board():
    b = board.build()
    return b["rows"], b["calibration"], b["nba_games"], b["football_games"], b["generated_at"]


def _games(rows: pd.DataFrame) -> list[str]:
    """Each game with the home team first, as SportyBet lists it (the board writes 'Away @ Home')."""
    return [N.home_first(m, s.upper()) for m, s in zip(rows["matchup"], rows["sport"])]


@st.cache_data(ttl=1800, show_spinner="Running the backtest on stored odds...")
def _backtest():
    r = backtest.run()
    return {k: v for k, v in r.items() if k != "rows"}


tab_board, tab_markets, tab_move, tab_back = st.tabs(["Board", "Markets covered", "Line movement", "Backtest"])

with tab_board:
    rows, cal, n_nba, n_fb, at = _board()
    st.caption(f"Upcoming games: {n_nba} NBA, {n_fb} football · checked {kickoff_gh(at)} (Ghana time)")
    if rows is None or rows.empty:
        st.info("No upcoming games with saved predictions yet.", icon=":material/info:")
    else:
        counts = rows["status"].value_counts()
        c = st.columns(4)
        for col, s in zip(c, ("value", "edge within noise", "no edge", "blocked")):
            col.metric(s.capitalize(), int(counts.get(s, 0)))
        with st.container(horizontal=True):
            sport = st.segmented_control("Sport", ["All", "NBA", "Football"], default="All", key="vb_sport")
            priced = st.toggle("Only selections with a price", value=True, key="vb_priced")
        view = rows.copy()
        if sport == "NBA":
            view = view[view["sport"] == "nba"]
        elif sport == "Football":
            view = view[view["sport"] == "football"]
        if priced:
            view = view[view["odds"].notna()]
        view = view.assign(matchup=_games(view), tipoff_utc=ghana.times(view["tipoff_utc"]),
                           odds_time_utc=ghana.times(view["odds_time_utc"]),
                           market=view.apply(lambda r: catalog.label(r["sport"], r["market"]), axis=1),
                           model_prob=view["model_prob"] * 100, market_prob=view["market_prob"] * 100,
                           ev=view["ev"] * 100, ev_cautious=view["ev_cautious"] * 100)
        cols = ["status", "matchup", "tipoff_utc", "market", "selection", "line", "bookmaker", "odds", "model_prob",
                "market_prob", "edge_pp", "ev", "ev_cautious", "model_fair_odds", "market_prob_source",
                "odds_time_utc", "odds_age_minutes", "calibration_status", "beats_market_price", "reason_text"]
        st.dataframe(view[[c for c in cols if c in view.columns]], hide_index=True, width="stretch",
                     alt="Upcoming selections with model and market probabilities",
                     column_config={
                         "status": "Label", "tipoff_utc": "Start (Ghana)", "odds": st.column_config.NumberColumn(
                             "Best price", format="%.3f"),
                         "model_prob": st.column_config.NumberColumn("Model %", format="%.1f"),
                         "market_prob": st.column_config.NumberColumn("Market fair %", format="%.1f"),
                         "edge_pp": st.column_config.NumberColumn("Edge (pp)", format="%+.1f"),
                         "ev": st.column_config.NumberColumn("EV %", format="%+.1f"),
                         "ev_cautious": st.column_config.NumberColumn("EV % (cautious)", format="%+.1f"),
                         "model_fair_odds": st.column_config.NumberColumn("Model fair odds", format="%.2f"),
                         "market_prob_source": "Market price from", "odds_time_utc": "Price time (Ghana)",
                         "odds_age_minutes": st.column_config.NumberColumn("Price age (min)", format="%.0f"),
                         "calibration_status": "Calibration", "beats_market_price": "Price rule",
                         "reason_text": "Reliability warning"})
    st.subheader("Why a selection is held back", divider="gray")
    st.markdown("\n".join(f"- **{k.replace('_', ' ').capitalize()}:** {v}" for k, v in REASON_TEXT.items()))
    if cal:
        ct = pd.DataFrame(cal)
        st.caption("Calibration and model-versus-market record on settled games (log loss: lower is better).")
        st.dataframe(ct[[c for c in ("sport", "market", "n", "ece", "bias_pp", "status", "market_n", "logloss_model",
                                     "logloss_market", "beats_market") if c in ct.columns]],
                     hide_index=True, width="stretch", alt="Calibration by market")

with tab_markets:
    st.caption("Which markets the app can price from free sources. A market without a free price is shown with the "
               "model's fair odds only and can never be labelled value.")
    st.dataframe(pd.DataFrame(catalog.availability()), hide_index=True, width="stretch", alt="Market availability")

with tab_move:
    rows, *_ = _board()
    nba_up = rows[(rows["sport"] == "nba")] if rows is not None and len(rows) else pd.DataFrame()
    games = nba_up.drop_duplicates("game_id")[["game_id", "matchup"]] if len(nba_up) else pd.DataFrame()
    if games.empty:
        st.info("No upcoming NBA game with prices. Football opening and current prices are recorded from now on.",
                icon=":material/show_chart:")
    else:
        gid = st.selectbox("Game", games["game_id"].tolist(),
                           format_func=lambda g: N.home_first(games.set_index("game_id").loc[g, "matchup"]), key="vb_game")
        mv = mi_movement.book_movement(gid)
        if mv.empty:
            st.info("No pre-tipoff prices for this game yet.", icon=":material/info:")
        else:
            st.caption("Per bookmaker, never mixed. Opening = the feed's own opening price (unverified); earliest = "
                       "the first price we captured; current = latest before tipoff.")
            st.dataframe(mv.assign(earliest_at=ghana.times(mv["earliest_at"]), current_at=ghana.times(mv["current_at"])),
                         hide_index=True, width="stretch", alt="Line movement by bookmaker",
                         column_config={"earliest_at": "Earliest (Ghana)", "current_at": "Current (Ghana)"})
            st.caption("Bookmaker disagreement at the most common line (margin removed).")
            st.dataframe(mi_movement.disagreement(mv, gid), hide_index=True, width="stretch",
                         alt="Bookmaker disagreement")

with tab_back:
    st.caption("Uses only prices stored before each game that the prediction could have used. No odds are invented. "
               "1 unit flat stakes, settled by each market's real rules. A small sample proves nothing either way.")
    if st.button("Run the backtest", key="vb_run"):
        r = _backtest()
        st.json(r["coverage"], expanded=False)
        s = pd.DataFrame(r["strategies"])
        if len(s):
            st.dataframe(s, hide_index=True, width="stretch", alt="Backtest by strategy and market")
        if r["probability_quality"]:
            st.caption("Model against the market's fair price on the same settled games.")
            st.dataframe(pd.DataFrame(r["probability_quality"]), hide_index=True, width="stretch",
                         alt="Model versus market scores")
