"""Live Matches: in-game win chances for NBA and football games in progress, from free live scores only.
Refreshes itself every 30 seconds. Informational only: nothing here places or suggests a bet."""

from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from nba_edge import live as L
from nba_edge import sportybet_names as N
from nba_edge.mixed_slip import GH
from nba_edge.ui import data as D

REFRESH = 30


@st.cache_resource(ttl=3600, show_spinner=False)
def _nba_fit(db: str, day: str):
    from nba_edge import points as P
    return P.fit(P.team_frame(), pd.Timestamp(day))


@st.cache_resource(ttl=3600, show_spinner=False)
def _football_fit(db: str, league: str, day: str):
    from nba_edge.leagues import dixon_coles as DC
    from nba_edge.leagues.store import load_games
    return DC.fit(load_games(league, finals_only=True), pd.Timestamp(day))


@st.cache_data(ttl=86400, show_spinner=False)
def _share(db: str) -> float:
    return L.second_half_share()


@st.cache_data(ttl=REFRESH - 5, show_spinner=False)
def _nba_live(db: str) -> tuple[pd.DataFrame, str | None]:
    if not L.nba_in_play():
        return pd.DataFrame(), None
    try:
        return L.fetch_nba(), None
    except Exception as exc:  # noqa: BLE001 - shown on the page
        return pd.DataFrame(), f"NBA live scores couldn't be read just now ({type(exc).__name__})."


@st.cache_data(ttl=REFRESH - 5, show_spinner=False)
def _football_live(db: str) -> tuple[pd.DataFrame, list[str]]:
    frames, failed = [], []
    for lg in L.leagues_in_play():
        try:
            frames.append(L.fetch_football(lg))
        except Exception:  # noqa: BLE001
            failed.append(lg)
    frames = [f for f in frames if not f.empty]
    return (pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()), failed


def _record() -> None:
    from nba_edge import experiments as E
    from nba_edge.leagues import live_experiment as X
    log = E.load()
    if log.empty:
        return
    mine = log[(log["challenger"] == X.CHALLENGER) & (log["status"] == "done")].drop_duplicates("market")
    if mine.empty:
        st.caption("The football chances haven't been tested on past half-time scores yet; that runs with the "
                   "daily pipeline.")
        return
    names = {"ht_home": "home win", "ht_draw": "draw", "ht_over_2_5": "over 2.5"}
    parts = [f"{names.get(r.market, r.market)} {r.verdict.replace('_', ' ')}" for r in mine.itertuples()]
    n = int(mine["n_test"].max())
    st.caption(f"**Football, tested from half-time on {n:,} past games** against what usually happens from the "
               f"same half-time score: {', '.join(parts)}.")


st.title("Live Matches")
st.caption("Win chances for games in progress, worked out from the live score, the clock and the pregame team "
           "ratings. Free live scores only, no odds feed. **Informational only - not betting advice.**")


@st.fragment(run_every=REFRESH)
def live_view() -> None:
    db = D.db_key()
    day = datetime.now(UTC).date().isoformat()
    st.caption(f"Updated {datetime.now(GH):%H:%M:%S} (Ghana time); refreshes every {REFRESH} seconds.")

    st.subheader("NBA")
    nba, err = _nba_live(db)
    if err:
        st.warning(err, icon=":material/wifi_off:")
    if nba.empty:
        st.info("No NBA game in progress right now.", icon=":material/sports_basketball:")
    else:
        t = L.nba_table(nba, _nba_fit(db, day))                 # stored as "MIA @ BOS"; shown home team first
        t = t.assign(**{"Game": t["Game"].map(N.home_first), "Score": t["Score"].map(N.home_score),
                        "Expected final": t["Expected final"].map(N.home_score)})
        st.dataframe(t[["Game", "Score", "Clock", "Home win", "Expected final", "Expected total"]], hide_index=True,
                     width="stretch", column_config={
                         "Home win": st.column_config.ProgressColumn("Home win", format="percent", min_value=0,
                                                                     max_value=1),
                         "Expected total": st.column_config.NumberColumn(format="%.0f")})
        known = t.dropna(subset=["Expected total"])
        if len(known):
            with st.container(horizontal=True, vertical_alignment="bottom"):
                pick = st.selectbox("Check a total line for", known["Game"], key="live_nba_game", width=420)
                line = st.number_input("Total line", min_value=0.0, max_value=400.0, value=None, step=0.5,
                                       key="live_nba_line", placeholder="for example 224.5", width=180)
            if line is not None:
                r = known[known["Game"] == pick].iloc[0]
                p = L.over_chance(r["Expected total"], r["sd_total_left"], line, r["now_total"])
                st.metric(f"Chance of over {line:g}", f"{p:.0%}", border=True,
                          help=f"Under {line:g}: {1 - p:.0%}. From the expected total of {r['Expected total']:.0f}.")
        st.caption("The rest of the game is expected to follow the pregame ratings, shrinking with the time left. "
                   "This hasn't been tested on past in-game scores yet, because the app doesn't store quarter "
                   "scores; the pregame spread it uses was checked on unseen games.")

    st.subheader("Football")
    fb, failed = _football_live(db)
    if failed:
        st.warning(f"Live scores couldn't be read for {len(failed)} league(s) just now.", icon=":material/wifi_off:")
    if fb.empty:
        st.info("No football game in progress in the tracked leagues right now.", icon=":material/sports_soccer:")
    else:
        fits = {lg: _football_fit(db, lg, day) for lg in fb["league"].unique()}
        t = L.football_table(fb, fits, _share(db))
        pct = st.column_config.NumberColumn(format="percent")
        st.dataframe(t, hide_index=True, width="stretch",
                     column_config={c: pct for c in ("Home", "Draw", "Away", "Over 2.5", "Both score")})
        st.caption("1X2 and goal lines are on 90 minutes; games in extra time are left out.")
    _record()


live_view()
