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

# The Accumulator Builder keeps its picked legs in "acc_legs" and its day window in "acc_days". Streamlit forgets a
# widget's value on pages that do not draw that widget, so both are re-stored here unchanged (same keys, same order,
# same window) to survive this page's reruns and the way back. No other Accumulator setting is touched.
st.session_state["acc_legs"] = list(st.session_state.get("acc_legs") or [])
LEGS = st.session_state["acc_legs"]
_days = st.session_state.get("acc_days", 5)
DAYS = _days if isinstance(_days, int) and not isinstance(_days, bool) and 1 <= _days <= 5 else 5
if "acc_days" in st.session_state and DAYS == _days:
    st.session_state["acc_days"] = DAYS

# The SportyBet odds and "not found" ticks the user entered, kept in plain session state (never sent anywhere) so they
# survive leaving this page, each tied to the exact selection it was entered for (leg key and side); what was last
# seen of each picked leg, to name a leg that drops out; and the selection each leg had when it first appeared here.
# An NBA leg's key ("nba:<game>:pick") does not name the team: the side comes from the latest prediction, so a
# refreshed prediction can switch it to the other team under the same key. That is caught here (see _check_picks).
ODDS_SAVED, NF_SAVED, SEEN = "mix_saved_odds", "mix_saved_nf", "mix_seen_legs"
PICKS, CHANGED = "mix_pick_sides", "mix_pick_changes"

NOT_VERIFIED = ("**Not verified with SportyBet.** This app has no official SportyBet connection, so it cannot "
                "confirm SportyBet's events, markets, odds or booking codes, and it never creates a booking code. "
                "Check every leg on SportyBet, then book and place the bet there yourself.")
STATUS_STYLE = {"ok": ("green", "Ready"), "odds_missing": ("orange", "SportyBet odds needed"),
                "odds_changed": ("orange", "Odds differ from the reference"),
                "pick_changed": ("red", "Blocked: pick changed")}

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


def _saved(store: str, key: str, side) -> object:
    """What was entered for this leg, only if it was entered for the same side (never another team's odds)."""
    item = st.session_state.get(store, {}).get(key)
    return item.get("value") if isinstance(item, dict) and item.get("side") == side else None


def _check_picks(slip: pd.DataFrame) -> None:
    """Record each leg's selection the first time it appears here; when a refreshed prediction switches a leg to
    another side under the same key, record the change and clear the odds and tick entered for the old side."""
    picks = {k: v for k, v in st.session_state.get(PICKS, {}).items() if k in LEGS}
    changes = {k: v for k, v in st.session_state.get(CHANGED, {}).items() if k in LEGS}
    for r in slip.to_dict(orient="records"):
        k, side, label = r["key"], r["side"], r["slip_outcome"] or r["market"] or r["side"]
        first = picks.get(k)
        if first is None or first.get("side") is None:     # first appearance (or first readable side)
            picks[k] = {"side": side, "label": label}
        elif side is not None and first.get("side") != side:
            changes[k] = {"from": first.get("label"), "to": label, "side": side, "reviewed": False}
            picks[k] = {"side": side, "label": label}
            st.session_state[_odds_key(k)] = ""           # old odds belong to the old team: cleared, never carried
            st.session_state[_nf_key(k)] = False
            for store in (ODDS_SAVED, NF_SAVED):
                st.session_state.get(store, {}).pop(k, None)
    st.session_state[PICKS], st.session_state[CHANGED] = picks, changes


def _restore_entries(slip: pd.DataFrame) -> None:
    """Put back what the user typed for these legs before their widgets are drawn (after a visit elsewhere), only
    for the same selection it was typed for."""
    for k, side in zip(slip["key"], slip["side"], strict=True):
        odds, nf = _saved(ODDS_SAVED, k, side), _saved(NF_SAVED, k, side)
        if _odds_key(k) not in st.session_state and odds:
            st.session_state[_odds_key(k)] = odds
        if _nf_key(k) not in st.session_state and nf:
            st.session_state[_nf_key(k)] = True


def _save_entries(slip: pd.DataFrame) -> tuple[dict, list]:
    """The odds and ticks entered for these legs, also kept (with their side) for the next visit, only for legs still
    picked. Fresh odds for a leg whose pick changed mark that change as reviewed."""
    odds = {k: v for k, v in st.session_state.get(ODDS_SAVED, {}).items() if k in LEGS}
    nf = {k: v for k, v in st.session_state.get(NF_SAVED, {}).items() if k in LEGS}
    changes = st.session_state.get(CHANGED, {})
    for k, side in zip(slip["key"], slip["side"], strict=True):
        odds[k] = {"side": side, "value": st.session_state.get(_odds_key(k)) or ""}
        nf[k] = {"side": side, "value": bool(st.session_state.get(_nf_key(k)))}
        if k in changes and str(odds[k]["value"]).strip():
            changes[k]["reviewed"] = True
    st.session_state[ODDS_SAVED], st.session_state[NF_SAVED] = odds, nf
    return {k: odds[k]["value"] for k in slip["key"]}, [k for k in slip["key"] if nf[k]["value"]]


def _block_changed_picks(v: pd.DataFrame) -> pd.DataFrame:
    """A leg whose pick changed is blocked until fresh SportyBet odds are entered for the new selection."""
    changes = st.session_state.get(CHANGED, {})
    v = v.copy()
    for i, k in zip(v.index, v["key"], strict=True):
        c = changes.get(k)
        if c and not c["reviewed"] and v.at[i, "status"] in ("ok", "odds_changed", "odds_missing"):
            v.at[i, "status"] = "pick_changed"
            v.at[i, "message"] = (f"The app's pick changed from {c['from']} to {c['to']} after this leg was added. "
                                  f"The old SportyBet odds were cleared. Check {c['to']} on SportyBet and enter "
                                  "fresh odds for it.")
            v.at[i, "blocking"] = True
    return v


def _remember(slip: pd.DataFrame) -> None:
    seen = {k: v for k, v in st.session_state.get(SEEN, {}).items() if k in LEGS}
    for r in slip.to_dict(orient="records"):
        seen[r["key"]] = {"match": r["match"], "competition": r["competition"],
                          "selection": r["slip_outcome"] or r["market"], "t": r["t"]}
    st.session_state[SEEN] = seen


def _missing_rows(missing: list) -> list[dict]:
    """One blocked row per picked leg that is not on the slip, with the leg's name and why it cannot be included."""
    seen, now, rows = st.session_state.get(SEEN, {}), pd.Timestamp.now(tz="UTC"), []
    for k in missing:
        if not isinstance(k, str) or not k.strip():
            rows.append({"key": repr(k), "match": None, "competition": None, "selection": None, "t": pd.NaT,
                         "why": "The saved selection is unreadable, so the app cannot check it."})
            continue
        last = seen.get(k, {})
        t = last.get("t")
        if t is not None and not pd.isna(t) and pd.Timestamp(t) <= now:
            why = f"It kicked off at {M.kickoff_gh(t)} (Ghana time), so it can no longer be checked or booked."
        elif last:
            why = "It is no longer in the app's list of upcoming games, so the app cannot check it."
        else:
            why = ("It is not in the app's list of upcoming games any more (it has most likely kicked off, or its "
                   "game or price was removed), so the app cannot check it.")
        rows.append({"key": k, "match": last.get("match"), "competition": last.get("competition"),
                     "selection": last.get("selection"), "t": t if t is not None else pd.NaT, "why": why})
    return rows


def _missing_card(i: int, r: dict) -> None:
    with st.container(border=True, key=f"mix_missing_{i}"):
        event = r["match"] or "Picked leg no longer available"
        if r["competition"]:
            event = f"{event} · {r['competition']}"
        st.markdown(f"**{event}**  \n"
                    f"Picked leg: `{r['key']}`  \n"
                    f"Selection: {r['selection'] or '-'}  \n"
                    f"Kick-off (Ghana time): {M.kickoff_gh(r['t'])}")
        st.markdown(f":red[**Blocked: missing leg**] - {r['why']} Remove it in the Accumulator Builder or pick "
                    "another leg.")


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
    readable = [k for k in LEGS if isinstance(k, str) and k.strip()]
    slip, missing = M.build(readable, _pool(DAYS))
    _remember(slip)
    missing = [k for k in LEGS if k not in readable] + missing
    gone = _missing_rows(missing)
    _check_picks(slip)
    _restore_entries(slip)
    entered, not_found = _save_entries(slip)
    v = _block_changed_picks(M.validate(slip, entered, not_found=not_found))
    s = M.summary(v)
    total = len(v) + len(gone)
    # Every picked leg counts: a leg missing from the slip blocks it just like a leg that fails a check.
    ready = bool(s["ready"]) and not gone

    with st.container(horizontal=True):
        st.metric("Picked legs", total, border=True)
        st.metric("Ready legs", f"{int((v['status'].isin(['ok', 'odds_changed'])).sum())} of {total}", border=True)
        if ready:
            st.metric("Combined model probability", _fmt(s["model_prob"], "{:.1%}"), border=True,
                      help="Product of every leg's model probability (assumes independent legs).")
            st.metric("Combined reference price (app)", _fmt(s["reference_price"]), border=True,
                      help="Product of the stored reference prices. Not SportyBet's odds.")
            st.metric("Combined SportyBet odds (you entered)", _fmt(s["sportybet_odds"]), border=True,
                      help="Product of the SportyBet odds you typed for every leg.")
    if ready:
        st.success("Every picked leg passed the app's checks and has SportyBet odds. Recreate this slip on SportyBet "
                   "and compare SportyBet's total before you book. The app has not checked it with SportyBet.",
                   icon=":material/task_alt:")
    else:
        parts = []
        if gone:
            parts.append(f"{len(gone)} picked leg(s) are missing from the slip")
        if s["blocked"]:
            parts.append(f"{s['blocked']} leg(s) are blocked")
        if s["odds_missing"]:
            parts.append(f"{s['odds_missing']} leg(s) still need SportyBet odds")
        st.error(f"Not ready: {', '.join(parts) or 'no usable legs'} (see each leg). Remove blocked or missing legs "
                 "in the Accumulator Builder.", icon=":material/block:")
        st.caption("Combined probability and odds are shown only once every picked leg is ready, so part of the "
                   "slip is never shown as the whole slip.")
    for k, c in st.session_state.get(CHANGED, {}).items():
        if k in set(v["key"]):
            if c["reviewed"]:
                st.info(f"The app's pick for this leg changed from {c['from']} to {c['to']}. The SportyBet odds now "
                        f"entered are for {c['to']}.", icon=":material/sync_alt:")
            else:
                st.warning(f"**The app's pick changed from {c['from']} to {c['to']}.** The old SportyBet odds were "
                           f"cleared and this leg is blocked. Check {c['to']} on SportyBet and enter fresh odds for "
                           "it.", icon=":material/sync_problem:")

    for i, r in enumerate(gone):
        _missing_card(i, r)
    for r in v.to_dict(orient="records"):
        _leg_card(r)

    st.subheader("Slip summary")
    table = pd.DataFrame({
        "Sport": v["sportybet_sport"].fillna(v["sport"]), "Event": v["match"], "Market": v["slip_market"],
        "Selection": v["slip_outcome"], "Kick-off (Ghana)": [M.kickoff_gh(t) for t in v["t"]],
        "Reference price (app)": v["reference_price"], "SportyBet odds (you entered)": v["sportybet_odds"],
        "Status": [STATUS_STYLE.get(x, ("", "Blocked"))[1] for x in v["status"]]})
    if gone:
        table = pd.concat([pd.DataFrame({
            "Sport": [None] * len(gone), "Event": [r["match"] or r["key"] for r in gone], "Market": None,
            "Selection": [r["selection"] for r in gone], "Kick-off (Ghana)": [M.kickoff_gh(r["t"]) for r in gone],
            "Reference price (app)": float("nan"), "SportyBet odds (you entered)": float("nan"),
            "Status": "Blocked: missing leg"}), table], ignore_index=True)
    st.dataframe(table, hide_index=True, width="stretch", key="mix_table",
                 column_config={"Reference price (app)": st.column_config.NumberColumn(format="%.2f"),
                                "SportyBet odds (you entered)": st.column_config.NumberColumn(format="%.2f")})
    usable = v[~v["blocking"]]
    if not usable.empty:
        st.caption("Legs to add on SportyBet (copy to your phone):" if ready else
                   "Legs that have passed so far. The slip is not ready, so this is not the whole slip:")
        st.code("\n".join(f"{M.kickoff_gh(r['t'])} | {r['match']} | {r['slip_market']} -> {r['slip_outcome']}"
                          for r in usable.to_dict(orient="records")), language=None)
    st.caption(f"{s['limitation']} Market names above are plain descriptions; SportyBet's own wording can differ. "
               "Reference prices come from the app's odds source, not SportyBet. Nothing on this page places a bet "
               "or moves money.")

page()
