"""Accumulator builder: combine selections from any sport over the next days, save them and track the results."""

import importlib
from datetime import UTC, datetime, timedelta

import pandas as pd
import streamlit as st

from nba_edge import accumulator as A
from nba_edge import sportybet_names as N
from nba_edge.leagues import playable
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import terminal_view as V

if not hasattr(A, "GH"):   # Streamlit Cloud kept the module from before an update: load the new file once
    A = importlib.reload(A)

st.caption("Combine legs from the next 1-5 days - soccer goals markets, soccer result / double chance, and NBA, NFL, "
           "NHL and college basketball picks - see the combined probability and price, save the accumulator and "
           "follow its result. Full-time soccer legs from the same match can be combined: the score model works out "
           "how they move together. Kick-off times are Ghana time. **Informational only - not betting advice.**")


def _pool(days: int) -> pd.DataFrame:
    return V.acc_pool(V.key(), days)     # one cached pool shared by every page that shows selections


@st.cache_data(ttl=600, show_spinner=False)
def _shut(db: str, days: int) -> set:
    """Keys of the college winners that SportyBet probably locks: marked in the lists, otherwise like any leg."""
    p = _pool(days)
    return set(p.loc[playable.shut(p), "key"]) if len(p) else set()


def _label(r: dict, shut: set) -> str:
    return A.label(r) + (" · SportyBet probably locks this winner" if r["key"] in shut else "")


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


@st.cache_data(ttl=3600, show_spinner="Loading the models' track record...")
def _calibration():
    from nba_edge import acc_quality as Q
    try:
        return Q.calibration_table(Q.calibration_rows(goals_df=_goals())), None
    except Exception as exc:  # noqa: BLE001 - the checks still run, calibration shows as unknown
        return {}, f"{type(exc).__name__}: {exc}"


@st.cache_data(ttl=300, show_spinner="Checking legs...")
def _checks(legs: pd.DataFrame):
    from nba_edge import acc_quality as Q
    table, _ = _calibration()
    return Q.check_legs(legs, calibration=table, grid_fn=_grid)


ICON_PAIR = {"same_match_linked": "🔗", "same_match_unlinked": "⛔", "same_team": "⚠️"}
MAX_LEGS = 20
PAGE = 15


def _add_leg(key: str) -> None:
    legs = st.session_state.get("acc_legs", [])
    if key not in legs and len(legs) < MAX_LEGS:
        st.session_state["acc_legs"] = [*legs, key]


def _more() -> None:
    st.session_state["acc_show"] = st.session_state.get("acc_show", PAGE) + PAGE


def add_list(v: pd.DataFrame, allp: pd.DataFrame, shut: set) -> None:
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
                st.markdown(_label(N.row(r), shut), width="stretch")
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


tab_build, tab_saved, tab_record = st.tabs([":material/playlist_add: Build", ":material/receipt_long: My accumulators",
                                            ":material/insights: Track record"])


def build() -> None:
    with st.container(horizontal=True, vertical_alignment="bottom"):
        days = st.select_slider("Days ahead", options=[1, 2, 3, 4, 5], value=5, key="acc_days")
        min_p = st.slider("Minimum leg probability", 0.50, 0.99, 0.70, 0.01, format="%.2f", key="acc_min")
    p = _pool(days)
    if p.empty:
        st.info("No upcoming selections in this window yet.", icon=":material/info:")
        return
    seen = N.rows(p)          # the same selections with team and league names as on SportyBet: for showing only
    with st.container(horizontal=True, vertical_alignment="bottom"):
        sports = st.multiselect("Sports", sorted(p["sport"].unique()), placeholder="All sports", key="acc_sports",
                                width=300)
        markets = st.multiselect("Markets", sorted(seen["market"].unique(), key=str), placeholder="All markets",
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
        v = v[seen.loc[v.index, "market"].isin(markets)]
    if find:                  # found by either name: ESPN's (stored) or SportyBet's (shown)
        v = v[v["match"].str.contains(find, case=False, na=False, regex=False)
              | seen.loc[v.index, "match"].str.contains(find, case=False, na=False, regex=False)]
    st.caption(f"{len(v):,} selections match the filters (most likely first). Match-winner predictions appear about "
               "24-36 hours before kick-off; soccer goals markets cover the whole window. NBA chances are adjusted "
               "for the model's live record (it was too sure of itself), and an NBA leg whose price does not beat the "
               "market is a lean, not a value pick.")
    allp, shown = p.set_index("key"), seen.set_index("key")
    # legs live in session state so they survive filter changes and can be added with a tap (phones)
    st.session_state["acc_legs"] = [k for k in st.session_state.get("acc_legs", []) if k in allp.index]
    shut = _shut(V.key(), days)
    add_list(v, allp, shut)
    picked = st.session_state["acc_legs"]

    def leg_name(k: str) -> str:
        return _label({**shown.loc[k].to_dict(), "key": k}, shut) if k in shown.index else k

    chosen = st.multiselect("Your legs", list(dict.fromkeys([*picked, *v["key"]])),
                            max_selections=MAX_LEGS, key="acc_legs", format_func=leg_name,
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
    named = N.rows(legs)
    st.dataframe(pd.DataFrame({
        "Kick-off (Ghana)": legs["t"].map(kickoff_gh),
        "Sport": legs["sport"], "Competition": named["competition"], "Match": named["match"],
        "Selection": named["market"], "Probability": legs["prob"], "Price": legs["price"],
        "Beats market price": [("yes" if A.beats(b) else "no") if s == "NBA" else "-"
                               for s, b in zip(legs["sport"], legs.get("beats_market", [None] * len(legs)))]})
        .loc[legs["t"].sort_values(kind="stable").index],
        hide_index=True, width="stretch", column_config={
            "Probability": st.column_config.NumberColumn(format="percent"),
            "Price": st.column_config.NumberColumn(format="%.2f")})
    if c["linked"]:
        st.caption("**Legs from the same match:** " + "; ".join(
            f"{N.row(g)['match']} ({g['legs']} legs) {g['linked']:.0%} together, against {g['independent']:.0%} if "
            "they were unrelated" for g in c["linked"]) + ". The score model's link between legs is recorded in the "
            "research log.")
    quality_panel(legs, c)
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


def quality_panel(legs: pd.DataFrame, c: dict) -> None:
    """Advisory checks on every leg (upgrade part 5). They never block saving and change nothing."""
    from nba_edge import acc_quality as Q
    try:
        checked, pairs = _checks(legs)
    except Exception as exc:  # noqa: BLE001 - the builder stays usable without the checks
        st.caption(f"Leg checks are not available right now ({type(exc).__name__}).")
        return
    s = Q.summary(checked, legs, c)
    head = (f"Leg checks: {s['fail']} problem, {s['warn']} warning, {s['pass']} clear"
            + (f", {s['unknown']} unknown" if s["unknown"] else ""))
    with st.expander(head, icon=":material/fact_check:", expanded=bool(s["fail"])):
        if s["fail"]:
            st.warning("At least one leg has a problem (started, settled, called off, or two legs from the same match "
                       "that can't be linked). Check it before you use this accumulator.", icon=":material/warning:")
        st.dataframe(Q.table_for_display(checked, legs), hide_index=True, width="stretch")
        if pairs:
            info = N.rows(legs).set_index("key")["market"].to_dict()
            lines = [f"- {ICON_PAIR.get(p['kind'], '')} {info.get(p['a'], p['a'])} + {info.get(p['b'], p['b'])}: "
                     f"{p['message']}" for p in pairs]
            st.markdown("**Related legs**\n" + "\n".join(lines))
        else:
            st.caption("No two legs share a match or a team.")
        if s["correlation_adjustment"] is not None and abs(s["correlation_adjustment"] - 1) > 1e-9:
            st.caption(f"Combined chance if every leg were unrelated: {s['independent_prob']:.1%}. With same-match "
                       f"legs linked: {s['combined_prob']:.1%} (x{s['correlation_adjustment']:.2f}).")
        if Q.calibrated_estimate_on():
            table, _ = _calibration()
            rp, used = Q.combined_record_prob(legs, table)
            if rp is not None and used:
                st.caption(f"Record-adjusted combined chance: **{rp:.1%}** ({used} of {len(legs)} legs adjusted to "
                           "how often similar legs won before). Legs multiplied as if unrelated.")
        st.caption("Checks are advice only: they don't block saving and never change a saved accumulator. "
                   "Probabilities come from each sport's own model and record; NBA and football are never mixed.")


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
                "": icon.get(x["status"], ""), "Kick-off (Ghana)": kickoff_gh(x["t"]),
                "Match": x["match"], "Selection": x["market"], "Probability": x["prob"],
                "Price": x["price"], "Status": x["status"]} for x in map(N.row, s["legs"])]),
                hide_index=True, width="stretch", column_config={
                    "Probability": st.column_config.NumberColumn(format="percent"),
                    "Price": st.column_config.NumberColumn(format="%.2f")})
            st.caption(f"Saved {kickoff_gh(s['created_at'])} (Ghana time)")
            if A.can_save() and st.button("Remove", key=f"del_{s['id']}", icon=":material/delete:"):
                A.delete_slip(s["id"])
                _slips.clear()
                st.rerun()
    st.caption("Results follow the data refresh (soccer every 6 hours, other sports every pipeline run). Legs decided "
               "after extra time or postponed count as void.")


@st.cache_data(ttl=6 * 3600, show_spinner="Replaying past days...")
def _replay():
    from nba_edge import acc_eval as E
    from nba_edge import acc_quality as Q
    legs = E.history_legs(goals_df=_goals())
    cal = Q.calibration_rows(goals_df=_goals())
    return (E.replay_table(legs, cal_rows=cal), E.replay_table(legs, priced_only=True),
            str(legs["day"].min()) if len(legs) else None, str(legs["day"].max()) if len(legs) else None)


@st.cache_data(ttl=6 * 3600, show_spinner="Scoring each market...")
def _markets():
    from nba_edge import market_eval
    return market_eval.run()


def _pct(x):
    return "-" if x is None or pd.isna(x) else f"{x:.0%}"


def record() -> None:
    """Read-only track record: saved accumulators, a replay of past days and each market's own results."""
    from nba_edge import acc_eval as E
    st.caption("How accumulators and the models behind them have done. Past results don't guarantee future ones, "
               "and no accumulator is ever certain to win.")
    st.subheader("Your saved accumulators")
    slips, err = _slips()
    if err or not slips:
        st.info("No saved accumulators to evaluate yet." if not err else f"Not available here ({err}).",
                icon=":material/info:")
    else:
        df, s = E.saved_accumulators(slips)
        with st.container(horizontal=True):
            st.metric("Settled", f"{s['won']}-{s['lost']}", border=True, help="Won-lost, void and pending left out.")
            st.metric("Leg accuracy", _pct(s["leg_accuracy"]), border=True,
                      help=f"{s['legs_won']} of {s['legs_settled']} settled legs won; their average stated chance "
                           f"was {_pct(s['avg_settled_leg_prob'])}.")
            st.metric("Hit rate vs combined chance", f"{_pct(s['hit_rate'])} vs {_pct(s['avg_combined_prob'])}",
                      border=True, help="How often settled accumulators won, against their average combined chance.")
            st.metric("Hypothetical return", "-" if s["units"] is None else f"{s['units']:+.2f} u", border=True,
                      help="1 unit on each fully priced accumulator. Max drawdown "
                           + ("-" if s["max_drawdown"] is None else f"{s['max_drawdown']:.2f} u") + ".")
        if not s["priced"]:
            st.caption("None of the settled accumulators has a price on every leg, so no return can be worked out.")
        st.dataframe(df[["name", "legs", "legs_won", "legs_settled", "prob", "independent_prob", "price", "ev",
                         "status", "profit"]], hide_index=True, width="stretch",
                     column_config={"prob": st.column_config.NumberColumn("Combined", format="percent"),
                                    "independent_prob": st.column_config.NumberColumn("If unrelated",
                                                                                      format="percent"),
                                    "price": st.column_config.NumberColumn(format="%.2f"),
                                    "ev": st.column_config.NumberColumn("EV", format="percent"),
                                    "profit": st.column_config.NumberColumn("Return (u)", format="%+.2f")})
    st.subheader("Replay of past days")
    st.caption("Each day since Nov 15, the accumulator the builder's defaults would have offered (one leg per match, "
               "most likely first), using only what was known before kick-off.")
    if st.button("Run the replay", icon=":material/history:", key="acc_replay"):
        st.session_state["acc_replay_on"] = True
    if st.session_state.get("acc_replay_on"):
        try:
            t, tp, first, last = _replay()
        except Exception as exc:  # noqa: BLE001
            st.error(f"Replay failed: {exc}", icon=":material/error:")
        else:
            show = ["rule", "min_leg_prob", "legs_per_slip", "settled", "won", "hit_rate", "avg_combined_prob",
                    "leg_accuracy", "avg_leg_prob", "priced", "units", "max_drawdown"]
            st.caption(f"Days {first} to {last}.")
            st.dataframe(pd.concat([t, tp])[[c for c in show if c in t]], hide_index=True, width="stretch",
                         column_config={c: st.column_config.NumberColumn(format="percent")
                                        for c in ("hit_rate", "avg_combined_prob", "leg_accuracy", "avg_leg_prob")})
    st.subheader("Each market's own record")
    st.caption("NBA and football scored separately, each with its own model. Markets without a free price are "
               "scored against results only.")
    if st.button("Score the markets", icon=":material/analytics:", key="acc_markets_eval"):
        st.session_state["acc_markets_on"] = True
    if st.session_state.get("acc_markets_on"):
        try:
            st.dataframe(_markets(), hide_index=True, width="stretch")
        except Exception as exc:  # noqa: BLE001
            st.error(f"Market scoring failed: {exc}", icon=":material/error:")


with tab_build:
    build()
with tab_saved:
    saved()
with tab_record:
    record()
