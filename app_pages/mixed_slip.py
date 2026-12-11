"""Mixed SportyBet slip (phase 2): one combined NBA + football slip from the legs picked in the Accumulator Builder.

The legs come from the Accumulator Builder's selection (``st.session_state["acc_legs"]``) and its pool; this page
does not scan, select or predict anything, and it never changes the selection. The user checks each leg on
SportyBet, types SportyBet's odds here, and books and places the bet on SportyBet themselves. Nothing here talks to
SportyBet, creates a booking code, stakes money or places a bet. All checks are in ``nba_edge.mixed_slip``.
"""

import pandas as pd
import streamlit as st

from nba_edge import access
from nba_edge import accumulator as A
from nba_edge import mixed_slip as M

access.require("internal_pages")

# The Accumulator Builder keeps its picked legs in "acc_legs". Streamlit forgets a widget's value on pages that do
# not draw that widget, so the selection is re-stored here unchanged (same keys, same order) to survive this page.
st.session_state["acc_legs"] = list(st.session_state.get("acc_legs") or [])
LEGS = st.session_state["acc_legs"]
DAYS = st.session_state.get("acc_days", 5)

NOT_VERIFIED = ("**Not verified with SportyBet.** This app has no official SportyBet connection, so it cannot "
                "confirm SportyBet's events, markets, odds or booking codes, and it never creates a booking code. "
                "Check every leg on SportyBet, then book and place the bet there yourself.")
STATUS_STYLE = {"ok": ("green", "Ready"), "odds_missing": ("orange", "SportyBet odds needed"),
                "odds_changed": ("orange", "Odds differ from the reference")}

st.caption("Turn the legs you picked in the Accumulator Builder into one slip to recreate on SportyBet Ghana "
           "(NBA and football). **Informational only - not betting advice.**")
st.warning(NOT_VERIFIED, icon=":material/gpp_maybe:")


@st.cache_data(ttl=600, show_spinner="Loading your picked legs...")
def _pool(days: int) -> pd.DataFrame:
    return A.pool(days)


def _odds_key(key: str) -> str:
    return f"mix_odds_{key}"


def _nf_key(key: str) -> str:
    return f"mix_nf_{key}"


def _fmt(x, pattern: str = "{:.2f}") -> str:
    return "-" if x is None or pd.isna(x) else pattern.format(x)


def _status_line(r: dict) -> str:
    color, label = STATUS_STYLE.get(r["status"], ("red", "Blocked"))
    return f":{color}[**{label}**] - {r['message']}"


def _leg_card(r: dict) -> None:
    with st.container(border=True, key=f"mix_leg_{r['key']}"):
        sport = f"{r['sportybet_sport']} ({r['sport']})" if r["sportybet_sport"] else (r["sport"] or "Unknown sport")
        event = r["match"] or "Unknown event"
        if r["competition"]:
            event = f"{event} · {r['competition']}"
        st.markdown(f"**{event}**  \n"
                    f"Sport: {sport}  \n"
                    f"Kick-off (Ghana time): {M.kickoff_gh(r['t'])}  \n"
                    f"Market to find: {r['slip_market'] or '-'}  \n"
                    f"Selection: {r['slip_outcome'] or '-'}  \n"
                    f"App's pick: {r['market'] or '-'} ({_fmt(r['model_prob'], '{:.0%}')} model probability)")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            st.metric("Reference price (app, not SportyBet)", _fmt(r["reference_price"]),
                      help="The price stored with this leg from the app's odds source. Not SportyBet's odds.")
            st.text_input("SportyBet odds (you enter)", key=_odds_key(r["key"]), placeholder="e.g. 1.45", width=180,
                          disabled=not r["supported"],
                          help="Type the decimal odds SportyBet shows for this selection.")
            st.checkbox("Not found on SportyBet", key=_nf_key(r["key"]), disabled=not r["supported"])
        st.markdown(_status_line(r))


def page() -> None:
    if not LEGS:
        st.info("No legs picked yet. Open **Accumulator Builder** in the sidebar, add NBA and football legs, then "
                "come back here.", icon=":material/playlist_add:")
        return
    slip, missing = M.build(LEGS, _pool(DAYS))
    if missing:
        st.warning(f"{len(missing)} picked leg(s) are no longer available (kicked off or outside the "
                   f"{DAYS}-day window) and are left off this slip.", icon=":material/schedule:")
    if slip.empty:
        st.info("None of your picked legs are available any more. Pick new legs in the Accumulator Builder.",
                icon=":material/info:")
        return
    entered = {k: st.session_state.get(_odds_key(k)) for k in slip["key"]}
    not_found = [k for k in slip["key"] if st.session_state.get(_nf_key(k))]
    v = M.validate(slip, entered, not_found=not_found)
    s = M.summary(v)

    with st.container(horizontal=True):
        st.metric("Legs", s["legs"], border=True)
        st.metric("Ready legs", f"{int((v['status'].isin(['ok', 'odds_changed'])).sum())} of {s['legs']}",
                  border=True)
        st.metric("Combined model probability", _fmt(s["model_prob"], "{:.1%}"), border=True,
                  help="Product of the usable legs' model probabilities (assumes independent legs).")
        st.metric("Combined reference price (app)", _fmt(s["reference_price"]), border=True,
                  help="Product of the stored reference prices. Not SportyBet's odds.")
        st.metric("Combined SportyBet odds (you entered)", _fmt(s["sportybet_odds"]), border=True,
                  help="Product of the SportyBet odds you typed for the usable legs.")
    if s["ready"]:
        st.success("Every leg passed the app's checks and has SportyBet odds. Recreate this slip on SportyBet and "
                   "compare SportyBet's total before you book. The app has not checked it with SportyBet.",
                   icon=":material/task_alt:")
    else:
        parts = []
        if s["blocked"]:
            parts.append(f"{s['blocked']} leg(s) are blocked (see each leg)")
        if s["odds_missing"]:
            parts.append(f"{s['odds_missing']} leg(s) still need SportyBet odds")
        st.error(f"Not ready: {' and '.join(parts) or 'no usable legs'}. Remove blocked legs in the Accumulator "
                 "Builder.", icon=":material/block:")

    for r in v.to_dict(orient="records"):
        _leg_card(r)

    st.subheader("Slip summary")
    st.dataframe(pd.DataFrame({
        "Sport": v["sportybet_sport"].fillna(v["sport"]), "Event": v["match"], "Market": v["slip_market"],
        "Selection": v["slip_outcome"], "Kick-off (Ghana)": [M.kickoff_gh(t) for t in v["t"]],
        "Reference price (app)": v["reference_price"], "SportyBet odds (you entered)": v["sportybet_odds"],
        "Status": [STATUS_STYLE.get(x, ("", "Blocked"))[1] for x in v["status"]]}),
        hide_index=True, width="stretch", key="mix_table",
        column_config={"Reference price (app)": st.column_config.NumberColumn(format="%.2f"),
                       "SportyBet odds (you entered)": st.column_config.NumberColumn(format="%.2f")})
    usable = v[~v["blocking"]]
    if not usable.empty:
        st.caption("Legs to add on SportyBet (copy to your phone):")
        st.code("\n".join(f"{M.kickoff_gh(r['t'])} | {r['match']} | {r['slip_market']} -> {r['slip_outcome']}"
                          for r in usable.to_dict(orient="records")), language=None)
    st.caption(f"{s['limitation']} Market names above are plain descriptions; SportyBet's own wording can differ. "
               "Reference prices come from the app's odds source, not SportyBet. Nothing on this page places a bet "
               "or moves money.")


page()
