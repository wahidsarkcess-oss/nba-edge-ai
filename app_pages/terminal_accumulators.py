"""Prediction Terminal - Mixed Accumulators: NBA and football selections side by side, each leg's quality checks,
the combined chance with linked-leg (correlation) warnings and the saved accumulators' record.

The existing Accumulator Lab keeps every feature it had. This page only reads; saving stays a manual step in the
builder, which the button below opens with the chosen legs already added."""

import pandas as pd
import streamlit as st

from nba_edge import accumulator as A
from nba_edge import sportybet_names as N
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import slip
from nba_edge.ui import terminal_view as V

db = V.key()
SPORTS = {"NBA": ["NBA"], "Football": ["Soccer"], "NBA and Football": ["NBA", "Soccer"]}

with st.container(horizontal=True, vertical_alignment="bottom"):
    days = st.select_slider("Days ahead", options=V.DAYS, value=2, format_func=V.days_label, key="term_acc_days")
    which = st.segmented_control("Sports", list(SPORTS), default="NBA and Football", key="term_acc_sports")
    min_p = st.slider("Minimum leg chance", 0.50, 0.99, 0.60, 0.01, format="%.2f", key="term_acc_min")
    paying = st.toggle(f"Leave out picks worth less than {A.MIN_ODDS:.2f}", value=True, key="term_acc_paying",
                       help="By the bookmaker's stored price, or 1 divided by the chance where there is none, so 80% is "
                            "1.25. For football goals the lower of the two counts.")

pool = V.acc_pool(db, days)
pool = pool[pool["sport"].isin(SPORTS[which or "NBA and Football"])] if len(pool) else pool
v = pool[pool["prob"] >= min_p] if len(pool) else pool
v = v[A.worth(v) >= A.MIN_ODDS] if paying and len(v) else v

tab_pick, tab_record = st.tabs(
    ["Build and check", "Saved accumulators' record"],
    key="term_accumulators_tab", on_change="rerun")

if tab_pick.open:   # lazy tab: only the open tab loads its data
    with tab_pick:
        V.kind("prediction", "Each leg's chance comes from its own sport's model. NBA and football are shown together "
               "but never mixed inside one model.")
        if v.empty:
            V.empty("No NBA or football selections with these settings yet. NBA selections appear once the day's "
                    "predictions are made, about a day before tip-off.")
            st.stop()
        counts = v["sport"].replace({"Soccer": "Football"}).value_counts()
        st.caption(" · ".join([*(f"{k}: {n:,} selections" for k, n in counts.items()), "start times are Ghana time"]))
        allp = v.set_index("key")
        names = {r["key"]: A.label(r) for r in N.rows(v).to_dict("records")}
        picked = st.multiselect("Legs", list(names), max_selections=slip.MAX_LEGS, key="term_acc_legs",
                                format_func=lambda k: names.get(k, k), placeholder="Search a team or market and add legs")
        if not picked:
            top = N.rows(v.head(200))          # team and league names as on SportyBet
            # the first three columns are as wide as a phone, so the selection and its chance need no swiping
            st.dataframe(pd.DataFrame({
                "Match": top["match"], "Selection": top["market"], "Chance": top["prob"],
                "Start (Ghana)": top["t"].map(kickoff_gh), "Sport": top["sport"].replace({"Soccer": "Football"}),
                "Competition": top["competition"], "Price": top["price"]}),
                hide_index=True, width="stretch", row_height=66, column_config={          # over 64 px: text wraps
                "Match": st.column_config.TextColumn(width=145), "Selection": st.column_config.TextColumn(width=125),
                "Chance": st.column_config.NumberColumn(format="percent", width=75),
                "Price": st.column_config.NumberColumn(format="%.2f")})
            st.caption("The most likely selections first (top 200). Add legs above to see their checks.")
            st.stop()

        legs = allp.loc[picked].reset_index()
        try:
            c = A.combine(legs)
        except ValueError as exc:
            st.error(f"These legs can't be combined: {exc}.", icon=":material/error:")
            st.stop()
        from nba_edge import acc_quality as Q
        try:
            checked, pairs = Q.check_legs(legs)
            s = Q.summary(checked, legs, c)
        except Exception as exc:  # noqa: BLE001 - the page stays usable without the checks
            checked, pairs, s = None, [], None
            st.caption(f"Leg checks are not available right now ({type(exc).__name__}).")

        with st.container(horizontal=True):
            V.metric("Legs", f"{c['legs']}")
            V.metric("Combined chance", A.chance(c["prob"], 1),
                     help="Legs from different matches multiplied; legs from the same match linked by the score model.")
            V.metric("Fair price", A.total(c["fair_price"]))
            V.metric("Combined price", A.total(c["price"]) if c.get("price") else "–",
                     help=f"{c.get('priced_legs', 0)} of {c['legs']} legs have a stored price." if not c.get("price")
                     else "Product of the legs' stored prices.")
            if s:
                V.metric("Legs clear of checks", f"{s['pass']} of {s['legs']}",
                     help=f"{s['fail']} problem, {s['warn']} warning, {s['unknown']} unknown.")
        if s and s["fail"]:
            st.warning("At least one leg has a problem (started, settled, called off, or linked legs that can't be "
                       "combined). Check it before using this accumulator.", icon=":material/warning:")
        if pairs:
            st.warning("**Related legs (correlation):**\n" + "\n".join(f"- {p['message']}" for p in pairs),
                       icon=":material/link:")
        if s and s.get("correlation_adjustment") is not None and abs(s["correlation_adjustment"] - 1) > 1e-9:
            st.caption(f"If every leg were unrelated the combined chance would be {A.chance(s['independent_prob'], 1)}; with "
                       f"same-match legs linked it is {A.chance(s['combined_prob'], 1)}.")
        if checked is not None:
            st.markdown("**Selection quality**")
            st.dataframe(Q.table_for_display(checked, legs), hide_index=True, width="stretch")
        st.caption("The saved accumulators so far won less often than their combined chance said (see the record tab), "
                   "so treat the combined chance as an upper bound.")

        def _to_builder() -> None:
            st.session_state["acc_legs"] = list(picked)
            st.session_state["acc_days"] = days

        if st.button("Open in the builder to save", icon=":material/open_in_new:", type="primary",
                     on_click=_to_builder, help="Saving stays a manual step in Accumulator Lab."):
            st.switch_page("app_pages/accumulator.py")
        st.caption("Nothing is saved or placed from this page. The builder shows the same legs; you decide whether to "
                   "press Save there.")

if tab_record.open:   # lazy tab: only the open tab loads its data
    with tab_record:
        V.kind("settled", "Saved accumulators graded against final results.")
        sm, err = V.saved_accumulators(db)
        if err or sm is None:
            V.empty("The saved accumulators live in the app's shared storage, which this copy of the app can't reach.")
        elif not sm.get("slips"):
            V.empty("No accumulators have been saved yet.")
        else:
            with st.container(horizontal=True):
                V.metric("Won", f"{sm['won']} of {sm['settled']}", help=f"{sm['pending']} still pending.")
                V.metric("Win rate", V.pct(sm.get("hit_rate")), sm["settled"])
                V.metric("Stated combined chance", V.pct(sm.get("avg_combined_prob")), sm["settled"])
                V.metric("Legs won", V.pct(sm.get("leg_accuracy")), sm.get("legs_settled"),
                         help=f"Against a stated {V.pct(sm.get('avg_settled_leg_prob'))} per leg.")
            if sm.get("priced"):
                V.kind("hypothetical", "Flat 1-unit paper stakes at the saved prices.")
                with st.container(horizontal=True):
                    V.metric("Units", V.num(sm.get("units"), "{:+.2f}"), sm["priced"])
                    V.metric("ROI", V.pct(sm.get("roi")), sm["priced"])
                    V.metric("Max drawdown", V.num(sm.get("max_drawdown"), "{:.2f} u"), sm["priced"])
            else:
                st.caption("No saved accumulator has a stored combined price, so no return is simulated.")
