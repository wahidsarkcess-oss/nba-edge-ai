"""Guided tour: a short first-visit walkthrough of the main pages, and a "Take the tour" button to replay it.

It opens by itself once on a device that has not seen it. Finishing or skipping it leaves one small cookie
(``edge_tour=done``) on that device so it does not open again there; where a browser blocks the cookie, the tour
opens at most once per visit. Presentation only: it reads and writes no app data and calls nothing external."""

from __future__ import annotations

import streamlit as st

COOKIE = "edge_tour"
STEP_KEY = "edge_tour_step"
SEEN_KEY = "edge_tour_seen"            # this visit: the tour already opened (or was closed)
OPEN_KEY = "edge_tour_open_now"        # the tour is on screen: keep it there across full reruns
WRITE_KEY = "edge_tour_write_cookie"   # finished or skipped: remember it on this device on the next run

# (icon, title, text, page to open or None)
PERSONAL_STEPS = (
    (":material/waving_hand:", "Welcome to NBA EDGE AI",
     ("A sports analytics terminal. The prediction models make the calls, the market supplies the prices and "
      "every result is tracked. This tour takes under a minute."), None),
    (":material/space_dashboard:", "Home: today at a glance",
     ("The day in short, the five strongest selections with an Add button each, your slips that are still open, and "
      "links to the other daily pages."), "app_pages/terminal_overview.py"),
    (":material/today:", "Today: every sport on one page",
     ("The day's picks as cards. Tap a sport at the top to see only that one, and Add under a card to put its pick in "
      "your slip."), "app_pages/today.py"),
    (":material/playlist_add_check:", "Builder: put a slip together",
     ("Tap Add on the legs you like, or fill the slip with one tap: strong football favourites first, then the most likely. "
      "You see the chance that all of them win. Football reaches a month ahead, and you choose the smallest odds per pick and "
      "the time of day. The number on the tab counts your picked legs, and the gold button above the tabs leads from them to a "
      "booking code."), "app_pages/accumulator.py"),
    (":material/receipt:", "My Slips: from the app to SportyBet",
     ("Your legs in SportyBet's own words, and every slip you have saved. Open its booking code on SportyBet, send it by "
      "WhatsApp, note your stake and follow it live."),
     "app_pages/mixed_slip.py"),
    (":material/apps:", "More: everything else",
     ("Search for a page or a team, or choose from the list of every page: the AI System Operator for a list in your own words, "
      "Check a Slip for a tip from WhatsApp, Risky Picks, Best Markets, Price Check, Results and all the others."),
     "app_pages/search.py"),
    (":material/menu:", "Finding your way",
     ("On a phone, these five pages sit in the bar at the bottom. The menu at the top left has them too, with View more "
      "for every other page. Replay this tour any time from the menu."), None),
)
PRO_STEPS = (
    (":material/waving_hand:", "Welcome to NBA EDGE Pro",
     "Model predictions for today's games, priced against the market, with a public record of every result.",
     None),
    (":material/stadium:", "Match Centre",
     "Today's games: moneyline, spread and total predictions with the prices they were made at.",
     "app_pages/match_centre.py"),
    (":material/workspace_premium:", "Performance Record",
     "The track record of every market, settled game by game.", "app_pages/performance_record.py"),
    (":material/groups_2:", "Team Insights",
     "How the predictions have fared in each team's games.", "app_pages/team_intelligence.py"),
    (":material/menu:", "Finding your way",
     "On iPhone, the pages sit in the tab bar at the bottom. Replay this tour any time from the menu.", None),
)


def steps(personal: bool) -> tuple:
    return PERSONAL_STEPS if personal else PRO_STEPS


def _seen_on_device() -> bool:
    return st.context.cookies.get(COOKIE) == "done"   # None without a browser (tests, bare mode)


def _close() -> None:
    """Closed with the X or by tapping outside: not now, so it may open again on a later visit."""
    st.session_state[OPEN_KEY] = False


def _go(step: int) -> None:
    st.session_state[STEP_KEY] = step


def _finish() -> None:
    st.session_state[SEEN_KEY] = True
    st.session_state[WRITE_KEY] = True
    st.session_state[OPEN_KEY] = False
    st.session_state.pop(STEP_KEY, None)


@st.dialog("Guided tour", width="medium", on_dismiss=_close)
def _dialog(personal: bool) -> None:
    if not st.session_state.get(OPEN_KEY):   # just finished or skipped: close it
        st.rerun()
    all_steps = steps(personal)
    i = min(max(int(st.session_state.get(STEP_KEY, 0)), 0), len(all_steps) - 1)
    icon, title, text, page = all_steps[i]
    dots = "".join('<i class="on"></i>' if k <= i else "<i></i>" for k in range(len(all_steps)))
    st.html(f'<div class="edge-tour-step">Step {i + 1} of {len(all_steps)}</div>'
            f'<div class="edge-tour-dots">{dots}</div>')
    st.subheader(title, anchor=False)
    st.write(text)
    if page and st.button("Open this page", icon=icon, type="tertiary", key="edge_tour_go"):
        st.session_state[STEP_KEY] = i
        st.session_state[OPEN_KEY] = False   # look at the page; "Take the tour" carries on from here
        st.switch_page(page)
    back, skip, nxt = st.columns([1, 1, 1.3])
    if i > 0:
        back.button("Back", icon=":material/arrow_back:", width="stretch", key="edge_tour_back",
                    on_click=_go, args=(i - 1,))
    if i < len(all_steps) - 1:
        skip.button("Skip tour", type="tertiary", width="stretch", key="edge_tour_skip", on_click=_finish)
        nxt.button("Next", icon=":material/arrow_forward:", type="primary", width="stretch", key="edge_tour_next",
                   on_click=_go, args=(i + 1,))
    else:
        nxt.button("Finish", icon=":material/check:", type="primary", width="stretch", key="edge_tour_finish",
                   on_click=_finish)


def offer(personal: bool) -> None:
    """Call once per run after the page header styles: a "Take the tour" button in the menu, and the tour itself
    on the first visit from a device that has not finished or skipped it."""
    if st.session_state.pop(WRITE_KEY, False):   # remember on this device (a first-party cookie, one year)
        st.html("<script>document.cookie = 'edge_tour=done; Max-Age=31536000; Path=/; SameSite=Lax';</script>",
                unsafe_allow_javascript=True)
    if st.sidebar.button("Take the tour", icon=":material/explore:", type="tertiary", key="edge_tour_open"):
        st.session_state[OPEN_KEY] = True    # a finished tour starts again; a paused one carries on
    elif not st.session_state.get(SEEN_KEY) and not _seen_on_device():
        st.session_state[OPEN_KEY] = True    # first visit from this device
    st.session_state[SEEN_KEY] = True
    if st.session_state.get(OPEN_KEY):
        _dialog(personal)
