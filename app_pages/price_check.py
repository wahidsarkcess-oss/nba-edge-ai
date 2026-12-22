"""Is this price good? Pick a game and a line, type the odds your bookmaker offers and see good, fair or skip."""

from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from nba_edge import price_check as C
from nba_edge.leagues import LEAGUES
from nba_edge.mixed_slip import kickoff_gh

now = datetime.now(UTC)
st.caption("Type the odds you see on SportyBet (or any bookmaker) and compare them with the fair price. The fair price "
           "comes from other bookmakers' stored odds with their margin removed. Informational only - not betting "
           "advice, and nothing here places a bet.")


@st.cache_data(ttl=300, show_spinner="Loading games with odds...")
def _games(sport: str, minute: str) -> pd.DataFrame:
    return C.nba_games(datetime.now(UTC)) if sport == "NBA" else C.football_games(datetime.now(UTC))


sport = st.segmented_control("Sport", ["Football", "NBA"], default="Football", key="pc_sport") or "Football"
games = _games(sport, now.strftime("%Y-%m-%d %H:%M")[:-1])
games = games[games["t"] > pd.Timestamp(now)] if len(games) else games
if games.empty:
    st.info("No upcoming NBA game has recent bookmaker odds stored yet. They usually appear on the day before the game."
            if sport == "NBA" else "No upcoming football match has recent bookmaker odds stored.", icon=":material/info:")
    st.stop()

rows = {str(r["game_id"]): r for r in games.to_dict(orient="records")}


def _name(gid: str) -> str:
    r = rows[gid]
    teams = f"{r['away']} at {r['home']}" if sport == "NBA" else f"{r['home']} vs {r['away']}"
    comp = "" if sport == "NBA" else f" · {LEAGUES[r['league']]['label']}"
    return f"{teams} · {kickoff_gh(r['t'])}{comp}"


gid = st.selectbox("Game (Ghana time)", list(rows), format_func=_name, key=f"pc_game_{sport}")
g = rows[gid]
options = C.markets(sport, g)
market = st.selectbox("Market", list(options), key=f"pc_market_{sport}_{gid}")
picks = options[market]
pick = st.radio("Pick", list(picks), format_func=lambda k: picks[k], horizontal=True, key=f"pc_pick_{gid}_{market}")
line = None
if market == "Goals over/under":
    line = st.select_slider("Goals line", options=list(C.GOAL_LINES), value=2.5, key=f"pc_line_{gid}")
elif market in ("Total points", "Handicap"):
    line = st.number_input("Line" if market == "Total points" else f"Handicap for {picks[pick]}", step=0.5,
                           value=float(C.default_line(market, g, pick)), format="%.1f",
                           key=f"pc_line_{gid}_{market}_{pick if market == 'Handicap' else ''}",
                           help="Use the exact line your bookmaker shows. For a handicap, -5.5 means the team must win "
                                "by 6 or more.")
odds = st.number_input("Odds offered to you", min_value=1.01, max_value=1000.0, value=None, step=0.05, format="%.2f",
                       placeholder="e.g. 1.85", key="pc_odds")

try:
    win, push = C.chance(market, g, pick, line)
except ValueError as exc:
    st.error(f"That line can't be checked: {exc}.", icon=":material/error:")
    st.stop()
if win < 0.02:
    st.info("This line is too unlikely to price reliably (under 2%).", icon=":material/info:")
    st.stop()

fair, good = C.odds_for(win, push), C.odds_for(win, push, C.GOOD)
label = picks[pick] + ("" if line is None else f" {line:+g}" if market == "Handicap" else f" {line:g}")
if odds is None:
    st.info(f"**{label}** has about a **{win:.0%}** chance. Break-even odds are **{fair:.2f}**; a good price is "
            f"**{good:.2f} or higher**.", icon=":material/calculate:")
else:
    r = C.check(win, push, odds)
    gain = f"{abs(r['value']) * 100:.1f}"
    text = {
        "good": f"On average this returns about {gain} more than you stake per 100.",
        "fair": f"Close to break-even: about {gain} {'gained' if r['value'] >= 0 else 'lost'} per 100 staked on average.",
        "skip": f"On average this loses about {gain} per 100 staked. You would need at least {good:.2f} for a good price.",
        "check": f"This looks {gain} per 100 better than fair, which is rarely real. Check that the game, line and team "
                 "news are right before trusting it.",
    }[r["verdict"]]
    box = {"good": st.success, "fair": st.info, "skip": st.error, "check": st.warning}[r["verdict"]]
    box(f"**{C.VERDICTS[r['verdict']]}** · {label} at {odds:.2f}  \n{text}")
with st.container(horizontal=True):
    st.metric("Chance", f"{win:.0%}", help=f"Stake back (push) {push:.0%}." if push else None)
    st.metric("Break-even odds", f"{fair:.2f}")
    st.metric("Good from", f"{good:.2f}")

age = (pd.Timestamp(now) - g["odds_at"]).total_seconds() / 3600
if age > C.STALE_HOURS:
    st.warning(f"The stored odds behind this are {age:.0f} hours old. Prices may have moved since, so treat the verdict "
               "with care.", icon=":material/schedule:")
else:
    st.caption(f"Based on bookmaker odds stored {kickoff_gh(g['odds_at'])} (Ghana time).")

with st.expander("Lowest good odds for every line of this game", icon=":material/format_list_numbered:"):
    st.caption("Open SportyBet next to this list: a price is worth a look only at or above **Good from**.")
    st.dataframe(C.price_list(sport, g), hide_index=True, width="stretch", column_config={
        "market": "Market", "pick": "Pick", "chance": st.column_config.NumberColumn("Chance", format="percent"),
        "fair_odds": st.column_config.NumberColumn("Break-even", format="%.2f"),
        "good_odds": st.column_config.NumberColumn("Good from", format="%.2f")})

st.caption("Most prices should come out as Skip, because every bookmaker builds in a margin. NBA lines include overtime; "
           "football is 90 minutes. Football uses one bookmaker's odds, so it is less certain than the NBA. A good price "
           "can still lose, and the app has not yet proved that these verdicts make money.")
