"""Accumulator builder: combine selections from any sport over the next days."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import streamlit as st

from nba_edge import accumulator as A

st.caption("Combine legs from the next 1-5 days - soccer goals markets, soccer result / double chance, and NBA, NFL, "
           "NHL and college basketball picks - and see the combined probability and price. Soccer goals markets "
           "cover the whole window; match-winner predictions appear about 24-36 hours before kick-off. "
           "**Informational only - not betting advice.**")


@st.cache_data(ttl=600, show_spinner="Collecting selections...")
def _pool(days: int) -> pd.DataFrame:
    return A.pool(days)


@st.cache_data(ttl=600, show_spinner=False)
def _goals():
    from nba_edge.leagues.goals import screen
    return screen()


with st.container(horizontal=True, vertical_alignment="bottom"):
    days = st.select_slider("Days ahead", options=[1, 2, 3, 4, 5], value=5, key="acc_days")
    min_p = st.slider("Minimum leg probability", 0.50, 0.99, 0.70, 0.01, format="%.2f", key="acc_min")
p = _pool(days)
if p.empty:
    st.info("No upcoming selections in this window yet.", icon=":material/info:")
    st.stop()
with st.container(horizontal=True, vertical_alignment="bottom"):
    sports = st.multiselect("Sports", sorted(p["sport"].unique()), placeholder="All sports", key="acc_sports",
                            width=300)
    markets = st.multiselect("Markets", sorted(p["market"].unique(), key=str), placeholder="All markets",
                             key="acc_markets", width=360)
    find = st.text_input("Team contains", key="acc_find", width=200)
v = p[p["prob"] >= min_p]
if sports:
    v = v[v["sport"].isin(sports)]
if markets:
    v = v[v["market"].isin(markets)]
if find:
    v = v[v["match"].str.contains(find, case=False, na=False)]
st.caption(f"{len(v):,} selections match the filters (most likely first).")

options = v.set_index("key")
chosen = st.multiselect("Your legs (one per match)", list(options.index), max_selections=20, key="acc_legs",
                        format_func=lambda k: A.label(options.loc[k].to_dict()) if k in options.index else k,
                        placeholder="Pick selections to combine")
legs = p.set_index("key").loc[[k for k in chosen if k in p.set_index("key").index]].reset_index()
if legs.empty:
    st.info("Add legs above to see the combined probability.", icon=":material/playlist_add:")
    st.stop()
dups = legs[legs["match_key"].duplicated(keep=False)]
if len(dups):
    st.error("Only one leg per match: legs from the same match are not independent (e.g. Over 2.5 and both teams "
             f"to score). Remove one of: {', '.join(dups['match'].unique())}.", icon=":material/error:")
    st.stop()

c = A.combine(legs)
with st.container(horizontal=True):
    st.metric("Legs", c["legs"], border=True)
    st.metric("Combined probability", f"{c['prob']:.1%}", border=True,
              help="Product of the legs' probabilities (assumes they are independent).")
    st.metric("Fair price", f"{c['fair_price']:.2f}", border=True,
              help="The price at which this combination would break even if the probabilities were exact.")
    if c["price"]:
        st.metric("Combined bookmaker price", f"{c['price']:.2f}", f"EV {c['ev']:+.0%}", delta_color="off",
                  border=True, help="Product of the legs' saved prices. EV = probability x price - 1.")
    else:
        st.metric("Combined bookmaker price", "-", border=True,
                  help=f"Only {c['priced_legs']} of {c['legs']} legs have a price in the data.")

st.dataframe(pd.DataFrame({
    "Kick-off (ET)": legs["t"].dt.tz_convert(A.ET).dt.strftime("%a %b %d %I:%M %p"),
    "Sport": legs["sport"], "Competition": legs["competition"], "Match": legs["match"], "Selection": legs["market"],
    "Probability": legs["prob"], "Price": legs["price"]}).sort_values("Kick-off (ET)"), hide_index=True,
    width="stretch", column_config={"Probability": st.column_config.NumberColumn(format="percent"),
                                    "Price": st.column_config.NumberColumn(format="%.2f")})

h = A.history_check(_goals(), c["legs"], since=(datetime.now(UTC) - timedelta(days=120)).date())
if h:
    st.caption(f"**History check:** over the last 120 days, a {c['legs']}-leg accumulator of each day's strongest "
               f"soccer goals picks won **{h['wins']} of {h['days']} days ({h['win_rate']:.0%})**, against "
               f"{h['avg_estimate']:.0%} estimated. Each leg's small optimism compounds as legs are added, so treat "
               f"the combined probability above as an upper bound.")
st.caption("Bookmakers build their margin into every leg, so long accumulators are rarely good value even when each "
           "leg is likely. Combined bookmaker prices use the prices saved in the data; a real bookmaker's accumulator "
           "price can differ.")
