"""Risky Picks: up to ten football results a day at longer odds, one per match, and how the same rule did before."""

import html
from datetime import timedelta

import pandas as pd
import streamlit as st

from nba_edge import risky_picks as R
from nba_edge.leagues import LEAGUES
from nba_edge.mixed_slip import GH, kickoff_gh, sportybet_wording
from nba_edge.ui import fresh
from nba_edge.ui.data import db_key

R = fresh.reloaded(R)   # Streamlit Cloud keeps old modules after an update

CHIP = {"won": ("Won", "green"), "lost": ("Lost", "red"), "postponed": ("Postponed", "gray"),
        "cancelled": ("Cancelled", "gray"), "extra time": ("Extra time: not graded", "gray"),
        "started": ("Started", "blue")}
DAYS = {"Today": 0, "Tomorrow": 1, "Yesterday": -1}
now = pd.Timestamp.now(tz="UTC")
today = now.tz_convert(GH).date()

st.caption("Football results at bigger odds: one per match, at most ten a day. **Most of these lose, which is why they "
           "pay more.** Stake only what you can afford to lose. Nothing here places a bet.")


@st.cache_data(ttl=600, show_spinner="Reading the stored football predictions...")
def _matches(db: str, day: str) -> pd.DataFrame:
    return R.load(today)


with st.container(horizontal=True, vertical_alignment="bottom"):
    when = st.segmented_control("Day", list(DAYS), default="Today", key="rp_day") or "Today"
    level = st.segmented_control("How risky", list(R.LEVELS), default="Risky", key="rp_level",
                                 format_func=lambda k: f"{k} {R.LEVELS[k]:g}+",
                                 help="The number is the lowest odds you accept. Bigger odds land less often. At 4.00 "
                                      "and up many picks are draws in matches with a clear favourite.") or "Risky"
lowest, day = R.LEVELS[level], today + timedelta(days=DAYS[when])
df = _matches(db_key(), today.isoformat())
picks = R.picks(df, lowest)
chosen = picks[picks["day"] == day]


def _stat(label: str, value: str, note: str = "") -> str:
    return (f'<div class="edge-stat"><div class="k">{html.escape(label)}</div><div class="v">{value}</div>'
            f'<div class="edge-meta">{note}</div></div>')


def _card(r: dict) -> str:
    state, comp = R.state(r, now), LEAGUES[r["league"]]["label"]
    text, color = CHIP.get(state, ("", ""))
    chip = f'<span class="edge-chip {color}">{text}</span>' if text else ""
    number = f"{r['rank']}. " if r["rank"] else ""
    score = f" · final score {r['home_score']:.0f}-{r['away_score']:.0f}" if state in ("won", "lost") else ""
    moved = state == "upcoming" and pd.notna(r["latest"]) and r["latest"] != r["odds"]
    stats = (_stat("Odds", f"{r['odds']:.2f}", "stored" + (f", latest {r['latest']:.2f}" if moved else ""))
             + _stat("Chance", f"{r['chance']:.0%}", f"needs odds above {1 / r['chance']:.2f}")
             + _stat("App's model", f"{r['app']:.0%}", f"record {r['prediction_id']}"))
    _, market, button = sportybet_wording("Soccer", r["side"], r["match"], comp)
    return (f'<div class="edge-card"><div class="edge-card-head"><div>'
            f'<div class="edge-teams">{number}{html.escape(r["pick"])}</div>'
            f'<div class="edge-meta">{html.escape(r["match"])}{score}</div>'
            f'<div class="edge-meta">{html.escape(comp)} · {html.escape(kickoff_gh(r["t"]))} (Ghana time)</div></div>'
            f'{chip}</div><div class="edge-stats">{stats}</div>'
            f'<div class="edge-meta">On SportyBet: {html.escape(market)}, then {html.escape(button)}</div></div>')


def _why_fewer(n: int, c: dict) -> str:
    """Why the list is shorter than ten, from the day's own numbers."""
    name, few = f"{day:%A %d %B}", f"Only {n} of {R.TOP} picks" if n else "No pick"
    if not c["matches"]:
        return f"No football match is stored for {name} in the competitions the app follows."
    if not c["predicted"]:
        return (f"Matches stored for {name}: {c['matches']}, but none has a usable prediction"
                + (" yet." if day > today else "."))
    text = (f"{few} for {name}. Matches that day: {c['matches']}; with a stored prediction and bookmaker prices: "
            f"{c['priced']}; with a result at {lowest:.2f} or higher: {n}.")
    return text + (" Nothing else is added to fill the list." if n else " Try lower odds.")


played, count = int((chosen["rank"] > 0).sum()), R.counts(df, day)
if played < R.TOP:
    st.info(_why_fewer(played, count), icon=":material/info:")
if day > today and count["predicted"] < count["matches"]:
    st.caption(f"This list can still change: {count['matches'] - count['predicted']} of the {count['matches']} matches "
               "have no prediction yet. Predictions are made about 36 hours before kick-off.")
if len(chosen):
    look, done = R.outlook(chosen), chosen.dropna(subset=["won"])
    if len(done):
        st.markdown(f"**{int(done['won'].sum())} of {len(done)} finished picks landed.** One unit on each: "
                    f"{done['profit'].sum():+.2f} units at the stored odds.")
    if look and len(done) < look["picks"]:
        n, one_in = look["picks"], look["picks"] / look["expected"]
        ticket = f" All {n} on one ticket: about 1 chance in {R.one_in(look['all']):,}." if n > 1 else ""
        st.markdown(f"If the odds are right, **about 1 in {one_in:.0f}** picks like these lands and every 100 staked "
                    f"brings back about {look['back'] * 100:.0f} on average.{ticket}")
    cards = "".join(_card(r) for r in chosen.to_dict(orient="records"))
    st.markdown(f'<div class="edge-cards" style="margin-bottom:0.75rem">{cards}</div>', unsafe_allow_html=True)
    st.page_link("app_pages/price_check.py", label="Check SportyBet's price before you bet",
                 icon=":material/price_check:")

st.subheader("Has this worked before?", divider="orange")
total, by_day = R.record(picks, today)
if by_day.empty:
    st.caption("No finished day to check at these odds yet.")
else:
    with st.container(horizontal=True):
        st.metric("Landed", f"{total['landed']} of {total['picks']}", border=True)
        st.metric("Expected from the odds", f"{total['expected']:.0f}", border=True)
        st.metric("Units won or lost", f"{total['profit']:+.1f}", border=True,
                  help="One unit on every pick at the stored odds.")
    st.caption(f"The same rule on {total['days']} finished day(s), using only what was stored before each kick-off. "
               f"With this many picks, luck alone can move the units by about {total['luck']:.0f} either way.")
    st.dataframe(by_day.head(10), hide_index=True, width="stretch", column_config={
        "day": st.column_config.DateColumn("Day", format="ddd D MMM"), "picks": "Picks",
        "landed": st.column_config.NumberColumn("Landed", format="%d"),
        "expected": st.column_config.NumberColumn("Expected", format="%.1f"),
        "profit": st.column_config.NumberColumn("Units", format="%+.2f")})
st.caption(f"**How they are chosen:** each match offers its best result at {lowest:.2f} or higher, and the ten best of "
           "the day are shown, ranked by the lower of two chances: the one in the bookmaker's odds (margin removed) and "
           "the app's own model. **Chance** is the one from the odds, because it has been the more accurate on finished "
           "matches. The odds were stored with the prediction, up to 36 hours before kick-off; they are not "
           "SportyBet's. Only match results (90 minutes) are used: the goal prices the app stores are close to even "
           "money, not long odds.")
