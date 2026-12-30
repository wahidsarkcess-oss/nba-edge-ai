"""The other football markets of one match, on the Accumulator Builder: correct score, team goals, halves, handicaps, combinations,
goal times, corners, cards, shots and players. Closed until it is opened, and it works out only the match that is chosen, so the lists of
picks stay as they are.

It also says which of SportyBet's football markets the app has, and why the others are missing (``football_coverage``).
"""

from __future__ import annotations

import os

import pandas as pd
import streamlit as st

from nba_edge import booking_markets as B
from nba_edge import football_coverage as C
from nba_edge import more_football as F
from nba_edge import sportybet_names as N
from nba_edge import stats_markets as S
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards, slip

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
BOX, MATCH, GROUP, MARKET, PLAYER, SHOWN = "more_box", "more_match", "more_group", "more_market", "more_player", "more_shown"
FIRST, ALL = 10, "All"
CARDS = "A yellow card is 1 and a red card 2, and a second yellow card counts as the red one alone, as in SportyBet Ghana's rules."


def _start_over() -> None:
    st.session_state.pop(SHOWN, None)


def _show_more() -> None:
    st.session_state[SHOWN] = st.session_state.get(SHOWN, FIRST) + 2 * FIRST


def panel(pool: pd.DataFrame, legs: pd.DataFrame) -> None:
    """``pool``: the shared list of selections. ``legs``: the same with the picked markets of this module (``with_picked``), indexed
    by key, which says whether a picked leg rules another one out."""
    box = st.expander("More football markets: scores, halves, corners, cards, shots, players", icon=":material/sports_soccer:", key=BOX,
                      on_change="rerun")
    if not box.open:
        return
    with box:
        games = F.matches(pool)
        if games.empty:
            st.caption("No football match has these markets right now. They come with the match result picks, about a day and a half "
                       "before kick-off.")
            coverage()
            return
        named = N.rows(games)
        names = {k: f"{kickoff_gh(t)} · {match} · {league}" for k, t, match, league in
                 zip(named["match_key"], named["t"], named["match"], named["competition"])}
        if st.session_state.get(MATCH) not in names:
            st.session_state.pop(MATCH, None)
        key = st.selectbox("Match", list(names), key=MATCH, format_func=lambda k: names.get(k, k), on_change=_start_over)
        rows = F.picks([key], pool)
        if rows.empty:
            st.caption("The app's numbers for this match don't fit together well enough for more markets.")
            coverage()
            return
        rows = rows.assign(kind=rows["side"].map(F.group), name=rows["side"].map(F.name), who=rows["side"].map(F.player))
        kinds = [g for g in F.GROUPS if rows["kind"].eq(g).any()]
        if st.session_state.get(GROUP) not in kinds:
            st.session_state.pop(GROUP, None)
        group = st.pills("Kind", kinds, key=GROUP, default=kinds[0], required=True, on_change=_start_over, label_visibility="collapsed")
        rows = rows[rows["kind"] == group]
        for label, key, column in (("Market", MARKET, "name"), ("Player", PLAYER, "who")):
            options = list(dict.fromkeys(rows[column].dropna()))
            options = sorted(options) if column == "who" else options
            if st.session_state.get(key) not in (ALL, *options):
                st.session_state.pop(key, None)
            if len(options) > 1:
                chosen = st.selectbox(label, [ALL, *options], key=key, on_change=_start_over)
                if chosen != ALL:
                    rows = rows[rows[column] == chosen]
        st.caption("The chance is the app's own, from past matches. No bookmaker price is stored for these, so compare SportyBet's odds with the "
                   "fair odds: lower is a bad deal."
                   + (" " + _codes(rows["side"]))
                   + (" A player's chance is for a match that the player starts. For shots, assists and cards the stake comes back otherwise. "
                      "Every other pick still counts if the player comes on later." if rows["who"].notna().any() else "")
                   + (" " + CARDS if group == S.CARDS else ""))
        shown = N.rows(rows.drop(columns=["kind", "name", "who"]).sort_values("prob", ascending=False, kind="stable"))
        blocked, some = slip.blocker(legs), st.session_state.get(SHOWN, FIRST)
        with st.container(border=True, key="more_list"):
            for r in shown.head(some).to_dict("records"):
                same = blocked(r)
                with st.container(horizontal=True, wrap=False, vertical_alignment="center", key=f"more_row_{r['key']}"):
                    st.markdown(cards.market_row(r, " · you have a leg from this game" if same else ""), unsafe_allow_html=True,
                                width="stretch")
                    slip.button(r, f"more_add_{r['key']}", same)
            if len(shown) > some:
                st.button(f"Show more ({len(shown) - some} left)", key="more_more", on_click=_show_more, icon=":material/expand_more:")
        coverage()


def _codes(sides) -> str:
    """Whether these picks can go into a booking code."""
    if not (no := {why for x in sides if (why := slip.no_code(x))}):
        return f"Booking Codes can take these from a chance of {slip.LOWEST:.0%} on."
    some = "Booking Codes can't take all of these. " if any(not slip.no_code(x) for x in sides) else "Booking Codes can't take these. "
    return some + " ".join(sorted(no))


def _code(r: C.Row) -> str:
    """Whether a booking code can have this market, for the list of all of them."""
    return "" if r.state == C.NOT else {"yes": " Booking codes: yes.", "part": " Booking codes: some of them.", "no": " Booking codes: no."}[B.of_market(r.name)[0]]


def coverage() -> None:
    """Which of SportyBet's football markets the app has. No table: it would be too wide for a phone."""
    show = st.toggle("Show which SportyBet markets the app has", key="more_coverage")
    if not show:
        return
    for group, rows in C.by_group().items():
        st.markdown(f"**{group}**\n" + "\n".join(f"- {C.ICON[r.state]} {r.name}: {r.note}{_code(r)}" for r in rows))
