"""Accumulator builder: combine selections from any sport over the next days, save them and track the results."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import streamlit as st

from nba_edge import accumulator as A

st.caption("Combine legs from the next 1-5 days - soccer goals markets, soccer result / double chance, and NBA, NFL, "
           "NHL and college basketball picks - see the combined probability and price, save the accumulator and "
           "follow its result. Full-time soccer legs from the same match can be combined: the score model works out "
           "how they move together. **Informational only - not betting advice.**")


@st.cache_data(ttl=600, show_spinner="Collecting selections...")
def _pool(days: int) -> pd.DataFrame:
    return A.pool(days)


@st.cache_data(ttl=600, show_spinner=False)
def _goals():
    from nba_edge.leagues.goals import screen
    return screen()


@st.cache_data(ttl=3600, show_spinner=False)
def _grid(match_key: str):
    from nba_edge.linked_legs import GridSource
    return GridSource()(match_key)


@st.cache_data(ttl=60, show_spinner=False)
def _slips():
    try:
        return A.grade(A.load_slips()), None
    except Exception as exc:  # noqa: BLE001 - storage not configured (local run) or unreachable
        return [], f"{type(exc).__name__}: {exc}"


MAX_LEGS = 20
PAGE = 15


def _add_leg(key: str) -> None:
    legs = st.session_state.get("acc_legs", [])
    if key not in legs and len(legs) < MAX_LEGS:
        st.session_state["acc_legs"] = [*legs, key]


def _more() -> None:
    st.session_state["acc_show"] = st.session_state.get("acc_show", PAGE) + PAGE


def add_list(v: pd.DataFrame, allp: pd.DataFrame) -> None:
    """Tap-to-add list (works on phones, where the dropdown is hard to use): one Add button per selection."""
    from nba_edge.linked_legs import can_link
    picked = st.session_state["acc_legs"]
    rows = allp.loc[picked].to_dict("records") if picked else []
    used = {r["match_key"] for r in rows}
    unlinkable = {r["match_key"] for r in rows if not can_link(r.get("sport"), r.get("side"))}
    show = st.session_state.get("acc_show", PAGE)
    with st.expander(f"Add legs ({len(picked)}/{MAX_LEGS} picked)", expanded=True, icon=":material/add_circle:"):
        for r in v.head(show).to_dict(orient="records"):
            with st.container(horizontal=True, vertical_alignment="center", key=f"acc_row_{r['key']}"):
                st.markdown(A.label(r), width="stretch")
                if r["key"] in picked:
                    st.button("Added", key=f"acc_add_{r['key']}", icon=":material/check:", disabled=True)
                else:
                    same = r["match_key"] in used and (r["match_key"] in unlinkable
                                                       or not can_link(r.get("sport"), r.get("side")))
                    st.button("Add", key=f"acc_add_{r['key']}", icon=":material/add:", on_click=_add_leg,
                              args=(r["key"],), disabled=same or len(picked) >= MAX_LEGS,
                              help="One leg per match for this market" if same else None)
        if len(v) > show:
            st.button(f"Show more ({len(v) - show:,} left)", key="acc_more", on_click=_more,
                      icon=":material/expand_more:")


tab_build, tab_saved = st.tabs([":material/playlist_add: Build", ":material/receipt_long: My accumulators"])


def build() -> None:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        days = st.select_slider("Days ahead", options=[1, 2, 3, 4, 5], value=5, key="acc_days")
        min_p = st.slider("Minimum leg probability", 0.50, 0.99, 0.70, 0.01, format="%.2f", key="acc_min")
    p = _pool(days)
    if p.empty:
        st.info("No upcoming selections in this window yet.", icon=":material/info:")
        return
    with st.container(horizontal=True, vertical_alignment="bottom"):
        sports = st.multiselect("Sports", sorted(p["sport"].unique()), placeholder="All sports", key="acc_sports",
                                width=300)
        markets = st.multiselect("Markets", sorted(p["market"].unique(), key=str), placeholder="All markets",
                                 key="acc_markets", width=360)
        find = st.text_input("Team contains", key="acc_find", width=200)
        nba_value = st.toggle("NBA: only prices that beat the market", value=False, key="acc_nba_value",
                              help="Keep an NBA leg only when its price beats the market's fair price by 2-10% "
                                   "(the moneyline rule). The model's NBA winner picks lost money at the prices "
                                   "on offer (Nov 15 - Dec 15: 78-57, -21 units).")
    v = p[p["prob"] >= min_p]
    if nba_value and "beats_market" in v:
        v = v[(v["sport"] != "NBA") | v["beats_market"]]
    if sports:
        v = v[v["sport"].isin(sports)]
    if markets:
        v = v[v["market"].isin(markets)]
    if find:
        v = v[v["match"].str.contains(find, case=False, na=False)]
    st.caption(f"{len(v):,} selections match the filters (most likely first). Match-winner predictions appear about "
               "24-36 hours before kick-off; soccer goals markets cover the whole window. NBA chances are adjusted "
               "for the model's live record (it was too sure of itself), and an NBA leg whose price does not beat the "
               "market is a lean, not a value pick.")
    allp = p.set_index("key")
    # legs live in session state so they survive filter changes and can be added with a tap (phones)
    st.session_state["acc_legs"] = [k for k in st.session_state.get("acc_legs", []) if k in allp.index]
    add_list(v, allp)
    picked = st.session_state["acc_legs"]
    chosen = st.multiselect("Your legs", list(dict.fromkeys([*picked, *v["key"]])),
                            max_selections=MAX_LEGS, key="acc_legs",
                            format_func=lambda k: A.label(allp.loc[k].to_dict()) if k in allp.index else k,
                            placeholder="Tap Add above, or search here")
    legs = allp.loc[[k for k in chosen if k in allp.index]].reset_index()
    if legs.empty:
        st.info("Add legs above to see the combined probability.", icon=":material/playlist_add:")
        return
    try:
        c = A.combine(legs, _grid)
    except ValueError as exc:
        st.error(f"These legs can't be combined: {exc}. Remove one of the legs from that match.",
                 icon=":material/error:")
        return
    if c["prob"] <= 0:
        st.error("These legs can't all win together (two legs from the same match rule each other out).",
                 icon=":material/error:")
        return
    with st.container(horizontal=True):
        st.metric("Legs", c["legs"], border=True)
        st.metric("Combined probability", f"{c['prob']:.1%}", border=True,
                  help="Product of the legs' probabilities across different matches. Legs from the same match are "
                       "combined with the score model, which knows how they move together.")
        st.metric("Fair price", f"{c['fair_price']:.2f}", border=True,
                  help="The price at which this combination would break even if the probabilities were exact.")
        if c["linked"]:
            st.metric("Combined bookmaker price", "-", border=True,
                      help="Bookmakers price legs from the same match themselves (bet builder), so multiplying "
                           "their prices would be wrong. Compare the fair price with the bet builder's price.")
        elif c["price"]:
            st.metric("Combined bookmaker price", f"{c['price']:.2f}", f"EV {c['ev']:+.0%}", delta_color="off",
                      border=True, help="Product of the legs' saved prices. EV = probability x price - 1.")
        else:
            st.metric("Combined bookmaker price", "-", border=True,
                      help=f"Only {c['priced_legs']} of {c['legs']} legs have a price in the data.")
    st.dataframe(pd.DataFrame({
        "Kick-off (ET)": legs["t"].dt.tz_convert(A.ET).dt.strftime("%a %b %d %I:%M %p"),
        "Sport": legs["sport"], "Competition": legs["competition"], "Match": legs["match"],
        "Selection": legs["market"], "Probability": legs["prob"], "Price": legs["price"],
        "Beats market price": [("yes" if A.beats(b) else "no") if s == "NBA" else "-"
                               for s, b in zip(legs["sport"], legs.get("beats_market", [None] * len(legs)))]})
        .sort_values("Kick-off (ET)"),
        hide_index=True, width="stretch", column_config={
            "Probability": st.column_config.NumberColumn(format="percent"),
            "Price": st.column_config.NumberColumn(format="%.2f")})
    if c["linked"]:
        st.caption("**Legs from the same match:** " + "; ".join(
            f"{g['match']} ({g['legs']} legs) {g['linked']:.0%} together, against {g['independent']:.0%} if they "
            "were unrelated" for g in c["linked"]) + ". The score model's link between legs is recorded in the "
            "research log.")
    h = A.history_check(_goals(), c["legs"], since=(datetime.now(UTC) - timedelta(days=120)).date())
    if h:
        st.caption(f"**History check:** over the last 120 days, a {c['legs']}-leg accumulator of each day's strongest "
                   f"soccer goals picks won **{h['wins']} of {h['days']} days ({h['win_rate']:.0%})**, against "
                   f"{h['avg_estimate']:.0%} estimated. Each leg's small optimism compounds as legs are added, so treat "
                   f"the combined probability above as an upper bound.")

    with st.container(horizontal=True, vertical_alignment="bottom"):
        name = st.text_input("Name (optional)", key="acc_name", placeholder=f"{c['legs']}-leg accumulator",
                             width=300)
        if st.button("Save accumulator", icon=":material/save:", type="primary", disabled=not A.can_save(),
                     help=None if A.can_save() else "Saving needs the NBA_EDGE_STORAGE_WRITE_TOKEN secret."):
            try:
                A.save_slip(name, legs, grid_fn=_grid)
            except Exception as exc:  # noqa: BLE001 - show the reason, keep the page usable
                st.error(f"Could not save: {exc}", icon=":material/error:")
            else:
                _slips.clear()
                st.success("Saved - see My accumulators. You'll get a phone message when it settles.",
                           icon=":material/check_circle:")
    if not A.can_save():
        st.caption("Saving is off: add the write token secret to the app to turn it on.")
    st.caption("Bookmakers build their margin into every leg, so long accumulators are rarely good value even when "
               "each leg is likely. Combined prices use the prices saved in the data; a real bookmaker's price can "
               "differ.")


def saved() -> None:
    slips, err = _slips()
    if err:
        st.info(f"Saved accumulators are not available here ({err}).", icon=":material/info:")
        return
    if not slips:
        st.info("No saved accumulators yet. Build one and press Save.", icon=":material/receipt_long:")
        return
    won = sum(s["status"] == "won" for s in slips)
    lost = sum(s["status"] == "lost" for s in slips)
    with st.container(horizontal=True):
        st.metric("Saved", len(slips), border=True)
        st.metric("Record", f"{won}-{lost}", border=True, help="Won-lost of settled accumulators (void excluded).")
        st.metric("Pending", sum(s["status"] == "pending" for s in slips), border=True)
    icon = {"won": "✅", "lost": "❌", "void": "↩️", "pending": "⏳"}
    for s in sorted(slips, key=lambda x: x["created_at"], reverse=True):
        price = f" @ {s['price']:.2f}" if s.get("price") else ""
        title = (f"{icon[s['status']]} **{s['name']}** - {s['status'].upper()} · {s['legs_won']}/{len(s['legs'])} legs "
                 f"won · {s['prob']:.0%} combined{price}")
        with st.expander(title, expanded=s["status"] == "pending"):
            st.dataframe(pd.DataFrame([{
                "": icon.get(x["status"], ""), "Kick-off (ET)": pd.Timestamp(x["t"]).tz_convert(A.ET).strftime(
                    "%a %b %d %I:%M %p"), "Match": x["match"], "Selection": x["market"], "Probability": x["prob"],
                "Price": x["price"], "Status": x["status"]} for x in s["legs"]]), hide_index=True, width="stretch",
                column_config={"Probability": st.column_config.NumberColumn(format="percent"),
                               "Price": st.column_config.NumberColumn(format="%.2f")})
            st.caption(f"Saved {pd.Timestamp(s['created_at']).tz_convert(A.ET):%b %d %I:%M %p} ET")
            if A.can_save() and st.button("Remove", key=f"del_{s['id']}", icon=":material/delete:"):
                A.delete_slip(s["id"])
                _slips.clear()
                st.rerun()
    st.caption("Results follow the data refresh (soccer every 6 hours, other sports every pipeline run). Legs decided "
               "after extra time or postponed count as void.")


with tab_build:
    build()
with tab_saved:
    saved()
