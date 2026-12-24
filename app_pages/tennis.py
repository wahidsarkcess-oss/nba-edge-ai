"""Tennis: the likelier player of every men's and women's singles match, and how such picks have done."""

import pandas as pd
import streamlit as st

from nba_edge.leagues import TENNIS
from nba_edge.leagues import tennis as T
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards, slip
from nba_edge.ui import terminal_view as V

TOURS = {"All": TENNIS, "Men": ["atp"], "Women": ["wta"]}
RESULT = {"won": "✅ Won", "lost": "❌ Lost"}
now = pd.Timestamp.now(tz="UTC")


st.caption("The likelier player of each singles match, from the app's own ratings of men (ATP) and women (WTA). A match "
           "shows up a day or so before it starts, once both players are known. **Informational only - not betting advice.**")
p = V.tennis(V.key())
p = p.assign(state=[T.state(r, now) for r in p.to_dict("records")]) if len(p) else p.assign(state="")
with st.container(horizontal=True, vertical_alignment="bottom"):
    tour = st.pills("Tour", list(TOURS), default="All", key="tn_tour", required=True, label_visibility="collapsed")
    order = st.segmented_control("Order", ["Surest first", "Next first"], default="Surest first", key="tn_order",
                                 required=True, label_visibility="collapsed")
p = p[p["league"].isin(TOURS[tour])]

# ---------------------------------------------------------------- the matches to come
coming = p[p["state"] == "upcoming"].sort_values("prob" if order == "Surest first" else "t", kind="stable",
                                                 ascending=order != "Surest first")
if coming.empty:
    st.info("No tennis match to show right now. There are tournaments in almost every week from January to November, and the "
            "first ones of a new season start in the first days of January.", icon=":material/sports_tennis:")
else:
    waiting = int((coming["time_known"] == 0).sum())
    st.caption(f"{len(coming)} match{'es' if len(coming) > 1 else ''}. Take a pick only when SportyBet pays more than its "
               "fair odds. Start times are Ghana time, and a match often starts later than planned, because the one before "
               "it on the same court has to end first."
               + (f" For {waiting} the start time is not out yet: Add buttons come with it." if waiting else ""))
room = slip.card_list(coming, cards.tennis_card, lambda r: [(f"{r['league']}:{r['game_id']}:pick", r["side"])], "tennis", 10)

# ---------------------------------------------------------------- the last days
done = p[p["state"].isin([*RESULT, *T.OFF]) & (p["t"] > now - pd.Timedelta(days=7)) & (p["t"] <= now)]
if len(done):
    st.subheader("The last seven days", divider="orange")
    done = done.sort_values("t", ascending=False, kind="stable")
    st.dataframe(pd.DataFrame({
        "Pick": done["pick"], "Chance": done["prob"].round(2),
        "Result": [f"{RESULT[r['state']]} {T.sets(r)}" if r["state"] in RESULT else f"Void: {T.OFF[r['state']]}"
                   for r in done.to_dict("records")],
        "Against": done["other"], "Start (Ghana)": done["t"].map(kickoff_gh),
        "Tournament": [T.tournament(*x) for x in zip(done["league"], done["event"])]}),
        hide_index=True, width="stretch", row_height=66, column_config={          # over 64 px: text wraps
            "Pick": st.column_config.TextColumn(width=125),
            "Chance": st.column_config.NumberColumn(format="percent", width=70),
            "Result": st.column_config.TextColumn(width=105), "Against": st.column_config.TextColumn(width=125)})

# ---------------------------------------------------------------- the record
st.subheader("How good are these picks?", divider="orange")
settled = p[p["correct"].notna()]
if len(settled):
    won = int(settled["correct"].sum())
    with st.container(horizontal=True):
        st.metric("Record", f"{won}-{len(settled) - won}", border=True)
        st.metric("Right", f"{settled['correct'].mean():.1%}", border=True)
        st.metric("Stated on average", f"{settled['prob'].mean():.1%}", border=True,
                  help="If the chances are honest, the picks win about this often.")
        st.metric("Void", f"{int(p['state'].isin(T.OFF).sum()):,}", border=True,
                  help="Matches that a player gave up or that were not played. They count neither way.")
group = pd.cut(settled["prob"], [0, .6, .7, .8, 1.01], labels=list(T.TESTED), right=False)
live = settled.groupby(group, observed=False)["correct"].agg(["size", "mean"])
st.dataframe(pd.DataFrame({
    "Chance": list(T.TESTED), "Won in the test": [won for *_, won in T.TESTED.values()],
    "Won in the app": list(live["mean"].round(3)), "Picks in the test": [n for n, *_ in T.TESTED.values()],
    "Picks in the app": list(live["size"])}),
    hide_index=True, width="stretch", column_config={
        "Won in the test": st.column_config.NumberColumn(format="percent"),
        "Won in the app": st.column_config.NumberColumn(format="percent"),
        "Picks in the test": st.column_config.NumberColumn(format="localized"),
        "Picks in the app": st.column_config.NumberColumn(format="localized")})
st.caption("**The test** used all matches of 2025 and 2026, men and women together, each predicted only from the days before "
           "it. The 9,506 picks of 60% or more won 71% of the time, as stated. The app has no tennis odds, so nobody has "
           "checked whether these picks beat a bookmaker.")
with st.expander("How it works", icon=":material/info:"):
    st.markdown(
        "- Every player has a rating, and one for each surface: hard, clay and grass. Winning raises it, more so against a "
        "stronger player or with a clear score. The difference between two ratings gives the chance.\n"
        "- A match gets no pick when one of the players has fewer than 10 finished matches in the last two years.\n"
        "- Injuries, tiredness and news are not in it.\n"
        "- If a player gives up during a match, or it is not played, the app counts the pick as void, as most bookmakers do. "
        "SportyBet has its own rule, and its settlement decides.\n"
        "- A pick is saved once, before the match, and never changed.")
slip.add_buttons(room, lambda: V.acc_pool(V.key(), V.POOL_DAYS))
