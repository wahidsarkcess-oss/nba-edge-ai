"""Accumulator builder: combine selections from any sport over the next days, save them and track the results."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import streamlit as st

from nba_edge import accumulator as A
from nba_edge import more_football as F
from nba_edge import share
from nba_edge import sportybet_names as N
from nba_edge.leagues import playable
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards, more_markets, slip
from nba_edge.ui import terminal_view as V

st.caption("Pick legs from any sport, see the chance that they all win, save them and get a phone message when they "
           "settle. Kick-off times are Ghana time. **Informational only - not betting advice.**")


def _pool(days: int) -> pd.DataFrame:
    return V.acc_pool(V.key(), days)     # one cached pool shared by every page that shows selections


@st.cache_data(ttl=600, show_spinner=False)
def _shut(db: str) -> set:
    """Keys of the college winners that SportyBet probably locks: marked in the lists, otherwise like any leg."""
    p = _pool(V.POOL_DAYS)
    return set(p.loc[playable.shut(p), "key"]) if len(p) else set()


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
        return Q.calibration_table(Q.calibration_rows(goals_df=V.goals(V.key()))), None
    except Exception as exc:  # noqa: BLE001 - the checks still run, calibration shows as unknown
        return {}, f"{type(exc).__name__}: {exc}"


@st.cache_data(ttl=300, show_spinner="Checking legs...")
def _checks(legs: pd.DataFrame):
    from nba_edge import acc_quality as Q
    table, _ = _calibration()
    return Q.check_legs(legs, calibration=table, grid_fn=_grid)


ICON_PAIR = {"same_match_linked": "🔗", "same_match_unlinked": "⛔", "same_team": "⚠️"}
PAGE, ALL, FILL = 15, "All", (3, 5, 10, 20, 30, slip.MAX_LEGS)
LONG = slip.LONG
USUAL_CHANCE, COLLEGE_CHANCE = 0.70, 0.65     # the slider's start, and where it goes for college Over/Unders
# the smallest odds a pick can have, and the highest chance the slider can stay at: 1.60 or more is 62% likely at most
ODDS = {0: 1.0, 1.10: 1.0, A.MIN_ODDS: 1.0, 1.40: 0.60, 1.60: 0.50}
# the football picks "Fill my slip" would have taken on past days: % won and % stated (docs/audit/10_MONTH_AHEAD.md)
PAST = {0: (96, 97), 1.10: (89, 90), A.MIN_ODDS: (78, 80), 1.40: (73, 71), 1.60: (61, 62)}
# the same with strong favourites first: about 35,000 football picks, up to ten a day, 2013 to 2026. At 1.60 there are none
PAST_STRONG = {**PAST, 0: (91, 92), 1.10: (86, 86), A.MIN_ODDS: (76, 78), 1.40: (69, 70)}


def _more() -> None:
    st.session_state["acc_show"] = st.session_state.get("acc_show", PAGE) + PAGE


def _all_of_mine() -> None:
    st.session_state["acc_mine_all"] = True


def _choice_changed() -> None:
    """College Over/Unders are about 66% likely, and picks at 1.40 or more 71% at most: under the slider's usual 70%, or
    nearly so. Choosing either lowers the slider, and choosing something else puts it back."""
    s = st.session_state
    s.pop("acc_show", None)
    most = min(COLLEGE_CHANCE if s.get("acc_kind") == A.COLLEGE_POINTS else 1.0, ODDS.get(s.get("acc_odds"), 1.0))
    usual = s.pop("acc_min_usual", s.get("acc_min", USUAL_CHANCE))
    s["acc_min"] = min(usual, most)
    if most < 1:
        s["acc_min_usual"] = usual


def _starts(chosen: list[str]) -> str:
    """", evening or night starts" for the filters' title; nothing when every start is shown."""
    said = [x.lower() for x in A.DAY_PARTS if x in chosen]
    if not said or len(said) == len(A.DAY_PARTS):
        return ""
    return f", {', '.join(said[:-1])}{' or ' if len(said) > 1 else ''}{said[-1]} starts"


def _note(r: dict, shut: set) -> str:
    return " · SportyBet probably locks this winner" if r["key"] in shut else ""


def _fill(new: list[tuple], size: int) -> None:
    st.session_state[slip.KEY] = now = [*slip.legs(), *(k for k, _ in new)]
    slip.remember(new)
    if len(now) < size:
        st.session_state["acc_short"] = (len(now), size)


def _next_days() -> None:
    st.session_state["acc_days"] = slip.LISTED_DAYS


def fill_row(v: pd.DataFrame, allp: pd.DataFrame, shut: set, past: tuple[int, int] | None) -> None:
    """One tap fills the slip up to 3, 5, 10 or more legs from the list below: its strong favourites and then its most likely
    selections, one per match and from different leagues where there are enough. Nothing picked is taken out, and winners
    that SportyBet probably locks are left alone. ``past``: how such picks did."""
    picked = allp.loc[slip.legs()]
    free = v[~v["key"].isin(shut) & ~v["match_key"].isin(picked["match_key"])].drop_duplicates("match_key")
    first = A.strong(free)                     # the leagues take turns in both groups, and the first group counts for the second
    favourites = A.spread(free[first], picked)
    free = pd.concat([favourites, A.spread(free[~first], pd.concat([picked[["competition"]], favourites[["competition"]]]))])
    st.caption(f"**Fill my slip** with {'strong football favourites first, then ' if A.strong(v).any() else ''}the most likely "
               "ones, one per match and from different leagues. Each button says the stated chance that all of them win."
               + (f" On past matches such football picks won {past[0]}% of the time (stated: {past[1]}%)." if past else ""))
    with st.container(horizontal=True, key="acc_fill"):
        for size in FILL:
            new = free.head(max(0, size - len(picked)))
            chance = float(picked["prob"].prod() * new["prob"].prod())
            tail = f" · {A.chance(chance)}" + (f" fair {1 / chance:.2f}" if chance >= .01 else "")     # "1 in 808" is the fair price
            if len(picked) + len(new) != size or picked["match_key"].duplicated().any():     # too few, or linked legs
                tail = ""
            label = f"{size} legs{tail}".replace(" ", "\u00a0")
            for second in ("\u00a0fair", "\u00a01\u00a0in"):                                        # the second of two lines on a phone
                label = label.replace(second, f" {second[1:]}")
            st.button(label, key=f"acc_fill_{size}", on_click=_fill, args=(list(zip(new["key"], new["t"])), size),
                      disabled=new.empty)
    if (v["t"] > pd.Timestamp.now(tz="UTC") + pd.Timedelta(days=slip.LISTED_DAYS)).any():
        st.caption(f"SportyBet's list reaches about {slip.LISTED_DAYS} days ahead.")
        st.button(f"Only the next {slip.LISTED_DAYS} days", key="acc_week", icon=":material/date_range:", on_click=_next_days)
    if short := st.session_state.pop("acc_short", None):
        st.caption(f"Only {short[0]} instead of {short[1]}: the list has no more selections from other matches. Lower "
                   "the minimum chance or the smallest odds, or choose another kind"
                   f"{' or start time' if _starts(st.session_state.get('acc_starts', [])) else ''} for more.")


def add_list(v: pd.DataFrame, allp: pd.DataFrame, shut: set) -> None:
    """Tap-to-add list (works on phones, where the dropdown is hard to use): one button per selection, which takes the
    leg out again when it is tapped a second time."""
    blocked, show = slip.blocker(allp), st.session_state.get("acc_show", PAGE)
    with st.container(border=True, key="acc_list"):
        for r in v.head(show).to_dict(orient="records"):
            same = blocked(r)
            note = _note(r, shut) + (" · you have a leg from this game" if same else "")
            with st.container(horizontal=True, wrap=False, vertical_alignment="center", key=f"acc_row_{r['key']}"):
                st.markdown(cards.leg_row(N.row(r), note), unsafe_allow_html=True, width="stretch")
                slip.button(r, f"acc_add_{r['key']}", same)
        if len(v) > show:
            st.button(f"Show more ({len(v) - show:,} left)", key="acc_more", on_click=_more,
                      icon=":material/expand_more:")


tab_build, tab_saved, tab_record = st.tabs([":material/playlist_add: Build", ":material/receipt_long: My accumulators",
                                            ":material/insights: Track record"])


def build():
    """The Build tab. Returns its slow last part (the leg checks and the history check), to run once everything else on
    the page is drawn, or None."""
    state = st.session_state
    top = st.empty()                          # the slip so far, filled in once its chance is known
    head = st.container()                     # the quick filter needs the pool, which needs the days chosen below it
    ahead = V.days_label(state.get("acc_days", V.POOL_DAYS)).removeprefix("1 ")
    with st.expander(f"Filters: next {ahead}, {state.get('acc_min', USUAL_CHANCE):.0%} or more"
                     f"{_starts(state.get('acc_starts', []))}", icon=":material/tune:", key="acc_filters"):
        with st.container(horizontal=True, vertical_alignment="bottom"):
            days = st.select_slider("Days ahead", options=V.DAYS, value=V.POOL_DAYS, format_func=V.days_label,
                                    key="acc_days")
            min_p = st.slider("Minimum leg probability", 0.50, 0.99, 0.70, 0.01, format="%.2f", key="acc_min")
        starts = st.pills("Kick-off, Ghana time", list(A.DAY_PARTS), selection_mode="multi", key="acc_starts",
                          format_func=lambda x: f"{x} {A.DAY_PARTS[x][0]}-{A.DAY_PARTS[x][1]}",
                          help="Nothing chosen shows every start. Most NBA and college games start at night.")
        more = st.container(horizontal=True, vertical_alignment="bottom")
    p, base = _pool(days), _pool(V.POOL_DAYS)      # the filters are for the list: picked legs can be from any day
    whole = V.with_picked(V.key(), base, slip.legs())
    if p.empty and not whole["key"].isin(slip.legs()).any():
        st.info("No upcoming selections in this window yet.", icon=":material/info:")
        return
    seen = N.rows(p)          # the same selections with team and league names as on SportyBet: for showing only
    kinds = pd.Series([A.kind(s, d) for s, d in zip(p["sport"], p["side"] if "side" in p else [None] * len(p))], p.index)
    order = [ALL, *(k for k in A.KINDS if (kinds == k).any()), *sorted(set(kinds) - set(A.KINDS))]
    if state.get("acc_kind") not in order:    # opened again, or no such leg left: the slider starts afresh too
        state["acc_kind"] = ALL
        state.pop("acc_min_usual", None)
    with head:
        kind = st.pills("Show", order, key="acc_kind", required=True, on_change=_choice_changed,
                        label_visibility="collapsed")
        least = st.pills("Smallest odds per pick", list(ODDS), default=A.MIN_ODDS, key="acc_odds", required=True,
                         on_change=_choice_changed, format_func=lambda o: f"{o:.2f}+" if o else "Any",
                         help="What a pick is worth: the bookmaker's stored price, or 1 divided by its chance where there "
                              "is none, so 80% is 1.25. For football goals the lower of the two counts. The app has no "
                              "SportyBet odds.")
    with more:
        leagues = st.multiselect("Leagues", sorted(seen["competition"].unique(), key=str), placeholder="All leagues",
                                 key="acc_leagues", width=300)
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
    if kind != ALL:
        v = v[kinds.loc[v.index] == kind]
    if starts:
        v = v[A.day_part(v["t"]).isin(starts)]
    if nba_value and "beats_market" in v:
        v = v[(v["sport"] != "NBA") | v["beats_market"]]
    if sports:
        v = v[v["sport"].isin(sports)]
    if leagues:
        v = v[seen.loc[v.index, "competition"].isin(leagues)]
    if markets:
        v = v[seen.loc[v.index, "market"].isin(markets)]
    if find:                  # found by either name: ESPN's (stored) or SportyBet's (shown)
        v = v[v["match"].str.contains(find, case=False, na=False, regex=False)
              | seen.loc[v.index, "match"].str.contains(find, case=False, na=False, regex=False)]
    small = A.worth(v) < least
    v = v[~small]
    shut = _shut(V.key())
    locked = v["key"].isin(shut)
    v = A.favourites_first(pd.concat([v[~locked], v[locked]]))
    strong = A.strong(v).any()
    low, high = A.STRONG
    said = (f"{len(v):,} selections" + (f". Strong football favourites to win (odds {low:.2f} to {high:.2f}) come first, then the "
                                        "most likely." if strong else ", most likely first.")
            if len(v) else "No selection matches these filters.")
    if n := int(small.sum()):
        said += f" {n:,} more {'is' if n == 1 else 'are'} worth less than {least:.2f}: tap Any to see {'it' if n == 1 else 'them'}."
    if len(v):
        said += " Where a pick shows its lowest odds to take, leave it if SportyBet pays less."
    if locked.any():
        said += f" College winners that SportyBet probably locks ({int(locked.sum())}) are at the end."
    if kind == A.COLLEGE_POINTS:
        said += (f" Each line is {playable.STEP} points safer than the bookmaker's. About 2 out of 3 land, so three "
                 "together win about 3 times in 10. No price is stored for them.")
    elif kind == "Tennis":
        said += (" The app has no tennis odds. If a player gives up, it counts the pick as void; SportyBet has its own rule "
                 "for that.")
    elif hidden := int(((kinds == A.COLLEGE_POINTS) & (p["prob"] < min_p)).sum()):
        said += f" {hidden} college Over/Unders are about 66% likely each: tap {A.COLLEGE_POINTS} to see them."
    st.caption(said)
    allp, shown = whole.set_index("key"), (seen if len(p) == len(whole) else N.rows(whole)).set_index("key")
    # legs live in session state so they survive filter changes and can be added with a tap (phones)
    state["acc_legs"] = [k for k in state.get("acc_legs", []) if k in allp.index]
    more_markets.panel(base, allp)
    if len(v):
        past = PAST_STRONG if strong else PAST
        fill_row(v, allp, shut, past[least] if kind in (ALL, "Football goals") and (v["sport"] == "Soccer").any() else None)
        add_list(v, allp, shut)
    with st.expander("About these selections", icon=":material/info:"):
        st.markdown(
            "- **More football markets** has team goals, halves, handicaps, combinations and correct scores for one match at a time. They are "
            "never put on your slip by \"Fill my slip\". A market that can give the stake back shows the chance to win when it doesn't.\n"
            "- Football goals markets reach a month ahead. Winners, results and the other sports appear about 24-36 "
            "hours before the start, a tennis match once its start time is out. SportyBet may open a match that is weeks "
            "away later than the app shows it.\n- Fair "
            "odds are 1 divided by the chance: 80% is 1.25. The number after @ is a bookmaker's stored price. The app has "
            "no SportyBet odds. Bookmakers usually pay a little less than the fair odds. Where one pays much more for a "
            "football goals pick, it usually knows better than the app.\n- The lowest odds to take are for football wins and "
            "double chance. They come from another bookmaker's stored prices for the match, without its cut, and not from the "
            "app's own chance. Those prices can be some hours old. Most prices that you find will be lower: leave those picks. "
            "Without stored prices for the match no number is shown.\n- Full-time football legs from the same match "
            "can be combined: the score model works out how they move together. Everything else is one leg per match.\n"
            "- NBA chances are adjusted for the model's live "
            "record (it was too sure of itself). An NBA leg whose price does not beat the market is a lean, not a "
            "value pick.\n- A college winner whose price is missing or under 1.05 is probably locked on SportyBet. "
            "Its Over/Under is open.")
    picked = slip.legs()

    st.subheader("Your legs", anchor="your-legs")
    if len(picked) <= LONG:
        state.pop("acc_mine_all", None)
    at_first = picked if state.get("acc_mine_all") else picked[:LONG]
    for r in ({**shown.loc[k].to_dict(), "key": k} for k in at_first):
        with st.container(horizontal=True, wrap=False, vertical_alignment="center", key=f"acc_mine_{r['key']}"):
            st.markdown(cards.leg_row(r, _note(r, shut)), unsafe_allow_html=True, width="stretch")
            st.button("Remove", key=f"acc_drop_{r['key']}", icon=":material/close:", on_click=slip.toggle,
                      args=(r["key"],))
    if left := len(picked) - len(at_first):
        st.button(f"Show more ({left} left)", key="acc_mine_more", on_click=_all_of_mine, icon=":material/expand_more:")
    by_name = st.expander("Find a leg by name", icon=":material/search:", key="acc_by_name", on_change="rerun")
    if by_name.open:          # up to some thousand names: only sent when they are wanted
        options = list(dict.fromkeys([*picked, *v["key"]]))
        names = {r["key"]: A.label(r) + _note(r, shut) for r in shown.loc[options].reset_index().to_dict("records")}
        picked = by_name.multiselect("Your legs", options, max_selections=slip.MAX_LEGS, key="acc_legs",
                                     format_func=lambda k: names.get(k, k), placeholder="Type a team")
    legs = allp.loc[[k for k in picked if k in allp.index]].reset_index()
    slip.remember(zip(legs["key"], legs["t"]))
    n = f"**{len(legs)} leg{'s' if len(legs) != 1 else ''} picked**"
    top.caption("Your slip is empty: tap Add on the picks you like." if legs.empty else f"{n} · [See them](#your-legs)")
    if legs.empty:
        st.info("Tap Add on the selections above. Your legs and their combined chance appear here.",
                icon=":material/playlist_add:")
        return
    if len(legs) > 1:
        st.button("Remove all", key="acc_clear", icon=":material/delete_sweep:", on_click=slip.clear)
    if lost := slip.left_behind():
        st.caption(f"This device keeps the first {len(slip.waiting()) - lost} of your legs until your next visit."
                   + (" Save the accumulator to keep all of them." if A.can_save() else ""))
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
    top.caption(f"{n} · **{A.chance(c['prob'])}**{' chance' if c['prob'] < .01 else ''} that "
                f"{'all of them win' if len(legs) > 1 else 'it wins'} · [See them](#your-legs)  \n"
                f"Fair odds {A.total(c['fair_price'])} · the last game starts {kickoff_gh(legs['t'].max())}")
    with st.container(horizontal=True):
        st.metric("Legs", c["legs"], border=True)
        st.metric("Combined probability", A.chance(c["prob"], 1), border=True,
                  help="Product of the legs' probabilities across different matches. Legs from the same match are "
                       "combined with the score model, which knows how they move together.")
        st.metric("Fair price", A.total(c["fair_price"]), border=True,
                  help="The price at which this combination would break even if the probabilities were exact.")
        if c["linked"]:
            st.metric("Combined bookmaker price", "-", border=True,
                      help="Bookmakers price legs from the same match themselves (bet builder), so multiplying "
                           "their prices would be wrong. Compare the fair price with the bet builder's price.")
        elif c["price"]:
            long = c["legs"] > LONG        # 4% too much on each of 30 legs would be "EV +224%"
            st.metric("Combined bookmaker price", A.total(c["price"]), None if long else f"EV {c['ev']:+.0%}", delta_color="off",
                      border=True, help="Product of the legs' saved prices. " + (
                          f"No expected value is shown for more than {LONG} legs: each leg's small optimism would multiply up."
                          if long else "EV = probability x price - 1."))
        else:
            st.metric("Combined bookmaker price", "-", border=True,
                      help=f"Only {c['priced_legs']} of {c['legs']} legs have a price in the data.")
    named = N.rows(legs)
    with st.expander("As a table", icon=":material/table_rows:"):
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
    checks = st.container()

    def slow() -> None:
        with checks:
            quality_panel(legs, c)
            h = None
            if (legs["sport"] == "Soccer").any():        # it is about football goals picks only
                h = A.history_check(V.goals(V.key()), c["legs"], since=(datetime.now(UTC) - timedelta(days=120)).date())
            if h:
                st.caption(f"**History check:** over the last 120 days, a {c['legs']}-leg accumulator of each day's "
                           f"strongest soccer goals picks won **{h['wins']} of {h['days']} days ({h['win_rate']:.0%})**, "
                           f"against {A.chance(h['avg_estimate'])} estimated. Each leg's small optimism compounds as legs are "
                           "added, so treat the combined probability above as an upper bound.")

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
                st.success("Saved - see My accumulators, or follow it on Live Slips. You'll get a phone message when it settles.",
                           icon=":material/check_circle:")
        slip.send(share.picks([(f"{r['market']} · {r['match']}", kickoff_gh(r["t"])) for r in named.to_dict(orient="records")],
                              A.chance(c["prob"], 1)))
    if not A.can_save():
        st.caption("Saving is off: add the write token secret to the app to turn it on.")
    if codes := len(slip.bookable(legs["key"])):
        slip.link(slip.BOOKING, f"Get a booking code for {'' if codes == len(legs) else f'{codes} of '}these legs",
                  ":material/confirmation_number:")
    if none := slip.no_codes(legs["sport"]):
        st.caption(f"{none} That leaves out {', '.join(named.loc[~named['sport'].isin(slip.CODES), 'market'])}.")
    if (other := named["side"].map(lambda x: bool(slip.no_code(x)))).any():
        st.caption(f"{slip.NO_CODE_MARKET} That leaves out {', '.join(named.loc[other, 'market'])}.")
    slip.link(slip.SPORTYBET, "Put these legs on SportyBet (My Slips)", ":material/receipt:")
    if len(legs) > 3:
        slip.link(slip.CHECK, "One long slip or several short ones?", ":material/call_split:", query_params={"part": "split"})
    if len(legs) > LONG:
        st.caption(f"A slip of {len(legs)} legs: check on SportyBet that it takes that many, and the most it pays out for one slip.")
    st.caption("Bookmakers build their margin into every leg, so long accumulators are rarely good value even when "
               "each leg is likely. Combined prices use the prices saved in the data; a real bookmaker's price can "
               "differ.")
    return slow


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
            st.caption(f"Combined chance if every leg were unrelated: {A.chance(s['independent_prob'], 1)}. With same-match "
                       f"legs linked: {A.chance(s['combined_prob'], 1)} (x{s['correlation_adjustment']:.2f}).")
        if Q.calibrated_estimate_on():
            table, _ = _calibration()
            rp, used = Q.combined_record_prob(legs, table)
            if rp is not None and used:
                st.caption(f"Record-adjusted combined chance: **{A.chance(rp, 1)}** ({used} of {len(legs)} legs adjusted to "
                           "how often similar legs won before). Legs multiplied as if unrelated.")
        st.caption("Checks are advice only: they don't block saving and never change a saved accumulator. "
                   "Probabilities come from each sport's own model and record; sports are never mixed.")


def saved() -> None:
    slips, err = _slips()
    if err:
        st.info(f"Saved accumulators are not available here ({err}).", icon=":material/info:")
        return
    if not slips:
        st.info("No saved accumulators yet. Build one and press Save.", icon=":material/receipt_long:")
        return
    slip.link(slip.LIVE, "Follow your saved slips live", ":material/scoreboard:")
    slip.link(slip.CHECK, "What breaks your slips", ":material/heart_broken:", query_params={"part": "losses"})
    won = sum(s["status"] == "won" for s in slips)
    lost = sum(s["status"] == "lost" for s in slips)
    with st.container(horizontal=True):
        st.metric("Saved", len(slips), border=True)
        st.metric("Record", f"{won}-{lost}", border=True, help="Won-lost of settled accumulators (void excluded).")
        st.metric("Pending", sum(s["status"] == "pending" for s in slips), border=True)
    icon = {"won": "✅", "lost": "❌", "void": "↩️", "pending": "⏳"}
    for s in sorted(slips, key=lambda x: x["created_at"], reverse=True):
        price = f" @ {A.total(s['price'])}" if s.get("price") else ""
        title = (f"{icon[s['status']]} **{s['name']}** - {s['status'].upper()} · {s['legs_won']}/{len(s['legs'])} legs "
                 f"won · {A.chance(s['prob'])} combined{price}")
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
    legs = E.history_legs(goals_df=V.goals(V.key()))
    cal = Q.calibration_rows(goals_df=V.goals(V.key()))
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
    st.caption("Each day since Nov 15, the accumulator of that day's most likely selections (one leg per match, whatever "
               "they pay), using only what was known before kick-off. With \"Any\" as the smallest odds the Builder lists "
               "the same ones first.")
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
    finish = build()
with tab_saved:
    saved()
with tab_record:
    record()
if finish:
    finish()
