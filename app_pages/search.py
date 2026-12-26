"""Search: find any page of the app by name or purpose, an NBA team by name, nickname or code, and the stored
predictions of a team's or tennis player's recent and upcoming games (NBA, football and tennis). With nothing typed it
lists every page of the app ("More" in the phone's tab bar opens it). Read-only; stored records only."""

import importlib

import pandas as pd
import streamlit as st

from nba_edge import search as S
from nba_edge import sportybet_names as N
from nba_edge import terminal as T
from nba_edge.system_operator import freshness as op_fresh
from nba_edge.teams import NBA_TEAMS
from nba_edge.ui import cards, ghana, glass, slip, theme
from nba_edge.ui import data as D
from nba_edge.ui import terminal_view as V

if op_fresh.outdated():               # Streamlit Cloud keeps old modules after an update: reload them once
    op_fresh = importlib.reload(op_fresh)
K = op_fresh.current_modules()[0].K

PAST_DAYS, NEXT_DAYS = 14, 3
# Sent from the sidebar box on a phone: the menu drawer would stay open over the results, so close it (and the
# keyboard). Desktop keeps its sidebar.
CLOSE_DRAWER_JS = """<script>(() => {
  if (!window.matchMedia("(max-width: 640px)").matches) return;
  if (document.activeElement) document.activeElement.blur();
  const btn = document.querySelector('[data-testid="stSidebarCollapseButton"] button[aria-expanded="true"]');
  if (btn) btn.click();
})();</script>"""

if st.session_state.pop("edge_search_close", False):
    st.html(CLOSE_DRAWER_JS, unsafe_allow_javascript=True)

if "search_q" not in st.session_state:   # arriving from the sidebar box (or a shared link): ?q=...
    st.session_state["search_q"] = st.query_params.get("q", "")
query = st.text_input("Search", key="search_q", type="search", icon=":material/search:",
                      placeholder="A page, a team or a word: Lakers, BOS, Arsenal, accumulator, odds...",
                      label_visibility="collapsed").strip()
if query:
    st.query_params["q"] = query
else:
    st.query_params.pop("q", None)

if len(S.norm(query)) < S.MIN_CHARS:
    st.caption("Type at least two letters to find a page, a team, or the games of a team or tennis player from the last "
               "two weeks and the next three days. Or tap a page:")
    every = K.nav()
    for i, section in enumerate(dict.fromkeys(p["section"] for p in every)):
        st.subheader("Main pages" if section == "Main" else section, anchor=False)
        theme.tiles([(p["path"], p["title"], p["icon"]) for p in every if p["section"] == section], str(i))
    st.stop()

found_pages = S.pages(query, K.nav())
codes = S.nba_teams(query, NBA_TEAMS)
today = T.et_day()
rows = S.predictions(query, V.predictions(V.key(), today - pd.Timedelta(days=PAST_DAYS),
                                          today + pd.Timedelta(days=NEXT_DAYS)), codes)
now = pd.Timestamp.now(tz="UTC")
matches = V.tennis(V.key())
matches = S.tennis(query, matches[(matches["t"] >= now - pd.Timedelta(days=PAST_DAYS))], now)

if not (found_pages or codes or len(rows) or len(matches)):
    V.empty(f"Nothing matches “{query}”. Try a team name or nickname, a three-letter code, or a word such as "
            "odds, accumulator or performance.")
    st.stop()

if found_pages:
    st.subheader(f"Pages · {len(found_pages)}")
    for p in found_pages:
        st.page_link(p["path"], label=f"{p['title']}  ·  {p['section']}", help=p["help"])

if codes:
    st.subheader(f"NBA teams · {len(codes)}")
    teams = D.teams(D.db_key())
    ids = {str(r.team_abbreviation): int(t) for t, r in teams.iterrows()} if len(teams) else {}
    with st.container(horizontal=True):
        for code in codes:
            label = f"{NBA_TEAMS.get(code, code)} ({code})"
            if code in ids:
                if st.button(label, key=f"search_team_{code}", icon=":material/groups:",
                             help="Open this team in Team Analytics"):
                    st.session_state["ta_team"] = ids[code]
                    st.switch_page("app_pages/team_analytics.py")
            else:
                st.button(label, key=f"search_team_{code}", icon=":material/groups:", disabled=True,
                          help="No games for this team are imported yet (Data Center).")

room = []
if len(rows):
    upcoming = int((rows["status"] != "settled").sum())
    st.subheader(f"Stored predictions · {len(rows)}")
    first, last = today - pd.Timedelta(days=PAST_DAYS), today + pd.Timedelta(days=NEXT_DAYS)
    st.caption(f"{upcoming} upcoming, {len(rows) - upcoming} settled, from {ghana.hours(first, last)}. "
               "Upcoming NBA games show the combined chance (mostly bookmaker odds, partly the model); "
               "settled games show the model's own.")
    room += slip.card_list(N.rows(rows), glass.prediction_card_html, slip.winner, "search_cards")      # names as on SportyBet
elif codes:
    st.caption("No stored predictions for this team in the last two weeks or the next three days.")

if len(matches):
    st.subheader(f"Tennis · {len(matches)}")
    room += slip.card_list(matches, cards.tennis_card, lambda r: [(f"{r['league']}:{r['game_id']}:pick", r["side"])],
                           "search_tennis", 4)
slip.add_buttons(room, lambda: V.acc_pool(V.key(), V.POOL_DAYS))
