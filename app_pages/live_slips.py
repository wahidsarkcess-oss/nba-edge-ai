"""Live Slips: every saved slip that is still open, with the score of each leg right now and whether it is winning. The scores
are free live scores and refresh by themselves. Read-only: nothing here saves, changes or places a bet, and nothing talks to
SportyBet. How a leg is judged is in ``nba_edge.slip_live``."""

from datetime import datetime

import pandas as pd
import streamlit as st

from nba_edge import access
from nba_edge import slip_live as L
from nba_edge.mixed_slip import GH
from nba_edge.ui import cards, slip
from nba_edge.ui import data as D

access.require("internal_pages")
REFRESH = 30


@st.cache_data(ttl=60, show_spinner="Loading your saved slips...")
def _saved(db: str) -> tuple[list[dict], dict, list[str]]:
    slips, errors = L.saved()
    return slips, L.stored_games(slips), errors


@st.cache_data(ttl=REFRESH - 5, show_spinner=False)
def _boards(asked: tuple) -> dict:
    return L.boards(list(asked))


st.caption("Every saved slip that is still open, with the score of each leg now. **Informational only - not betting "
           "advice.**")
SLIPS, GAMES, ERRORS = _saved(D.db_key())
for error in ERRORS:
    st.warning(error, icon=":material/cloud_off:")
if not L.current(SLIPS, GAMES, pd.Timestamp.now(tz="UTC")):
    if not ERRORS:
        st.info("No open slip to follow. Save your legs in the Accumulator Builder before the first game starts, and they "
                "show up here.", icon=":material/scoreboard:")
    slip.link(slip.BUILDER, "Open the Accumulator Builder", ":material/playlist_add_check:")
    st.stop()


@st.fragment(run_every=REFRESH)
def live_view() -> None:
    now = pd.Timestamp.now(tz="UTC")
    slips = L.current(SLIPS, GAMES, now)
    boards = _boards(tuple(L.wanted(slips, GAMES, now)))
    if missing := sum(b is None for b in boards.values()):
        st.warning(f"The live scores of {missing} competition{'s' if missing > 1 else ''} can't be read right now. The page "
                   "tries again by itself.", icon=":material/wifi_off:")
    with st.container(key="edge_live_slips"):
        for s in L.follow(slips, GAMES, boards, now):
            st.html(cards.live_slip(s))
    st.caption(f"Updated {datetime.now(GH):%H:%M:%S} (Ghana time), again every {REFRESH} seconds. The scores can be a minute "
               "or two behind. Results are provisional: SportyBet's settlement decides.")


live_view()
slip.link(slip.SPORTYBET, "My Slips", ":material/receipt:")
slip.link(slip.BUILDER, "Accumulator Builder", ":material/playlist_add_check:")
