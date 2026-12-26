"""Mixed SportyBet slip: one combined basketball + football slip from the legs picked in the Accumulator Builder (phase 2),
and the booking codes the user saves for slips they booked on SportyBet (phase 3).

The legs come from the Accumulator Builder's selection (``st.session_state["acc_legs"]``) and its pool; this page
does not scan, select or predict anything, and it never changes the selection. The user checks each leg on
SportyBet, types SportyBet's odds here, and books and places the bet on SportyBet themselves. Nothing here talks to
SportyBet, creates a booking code, stakes money or places a bet. All checks are in ``nba_edge.mixed_slip``.

Once a slip is ready the user can paste the booking code SportyBet gave them and save the slip; saved slips are listed
below with their legs and the result read from the app's stored final scores. Saving is in
``nba_edge.mixed_slip_store`` (its own file, never the saved accumulators or notes); the code is kept exactly as
pasted and is never checked with SportyBet.
"""

import pandas as pd
import streamlit as st

from nba_edge import access
from nba_edge import accumulator as A
from nba_edge import mixed_slip as M
from nba_edge import mixed_slip_store as S
from nba_edge import sportybet_names as N
from nba_edge.ui import slip as picked_legs
from nba_edge.ui import terminal_view as V

access.require("internal_pages")

# The Accumulator Builder keeps its picked legs in "acc_legs" and the day window of its list in "acc_days". Streamlit
# forgets a widget's value on pages that do not draw that widget, so both are re-stored here unchanged (same keys, same
# order, same window) to survive this page's reruns and the way back. No other Accumulator setting is touched.
st.session_state["acc_legs"] = list(st.session_state.get("acc_legs") or [])
LEGS = st.session_state["acc_legs"]
_days = st.session_state.get("acc_days", V.POOL_DAYS)
DAYS = _days if isinstance(_days, int) and not isinstance(_days, bool) and _days in V.DAYS else V.POOL_DAYS
if "acc_days" in st.session_state and DAYS == _days:
    st.session_state["acc_days"] = DAYS

# The SportyBet odds and "not found" ticks the user entered, kept in plain session state (never sent anywhere) so they
# survive leaving this page, each tied to the exact selection it was entered for (leg key and side); what was last
# seen of each picked leg, to name a leg that drops out; and the selection each leg had when it first appeared here.
# An NBA leg's key ("nba:<game>:pick") does not name the team: the side comes from the latest prediction, so a
# refreshed prediction can switch it to the other team under the same key. That is caught here (see _check_picks).
ODDS_SAVED, NF_SAVED, SEEN = "mix_saved_odds", "mix_saved_nf", "mix_seen_legs"
PICKS, CHANGED = "mix_pick_sides", "mix_pick_changes"
# Saving: the booking code and stake fields, a note for the next run (clear the fields, show what happened) and the
# slip that was just saved (a second tap of Save after the fields were cleared is ignored, not an error).
CODE, STAKE, CLEAR, NOTICE, JUST_SAVED = "mix_booking_code", "mix_stake", "mix_clear_fields", "mix_notice", "mix_just_saved"
# Results are the app's own grading from its stored final scores, never SportyBet's settlement, so every settled result
# is labelled provisional. A void leg (e.g. a cup game decided in extra time, which voids the app's 90-minute markets)
# may be settled differently by SportyBet: such a slip is never shown as won and gets no estimated return.
RESULT = {"won": ("green", "Won (provisional)"), "lost": ("red", "Lost (provisional)"),
          "void": ("gray", "Void (provisional)"), "pending": ("blue", "No result yet")}
VOID_LEG = ("orange", "Provisional: a leg is void")
VOID_NOTE = ("A leg on this slip is void in the app's grading (for example a cup game decided in extra time). SportyBet "
             "may settle it differently, so this result is provisional and no return is estimated. Check the slip on "
             "SportyBet.")

NOT_VERIFIED = ("**Not verified with SportyBet.** This page has no official SportyBet connection, so it cannot "
                "confirm SportyBet's events, markets, odds or booking codes, and it never creates a booking code. "
                "Check every leg on SportyBet, then book and place the bet there yourself.")
STATUS_STYLE = {"ok": ("green", "Ready"), "odds_missing": ("orange", "SportyBet odds needed"),
                "odds_changed": ("orange", "Odds differ from the reference"),
                "pick_changed": ("red", "Blocked: pick changed")}

st.caption("Turn the legs you picked in the Accumulator Builder into one slip to recreate on SportyBet Ghana "
           "(NBA, college basketball and football). **Informational only - not betting advice.**")
st.warning(NOT_VERIFIED, icon=":material/gpp_maybe:")


def _pool() -> pd.DataFrame:
    return V.acc_pool(V.key(), V.POOL_DAYS)     # one cached pool shared by every page that shows selections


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
        if isinstance(r.get("sb_market"), str):                   # unsupported legs have no SportyBet wording
            st.markdown(f"On SportyBet: **{r['sb_match']}** ({r['sb_where']}, "
                        f"{M.kickoff_sportybet(r['t'])}), under **{r['sb_market']}** tap **{r['sb_pick']}**")
        with st.container(horizontal=True, vertical_alignment="bottom"):
            st.metric("Reference price (app, not SportyBet)", _fmt(r["reference_price"]),
                      help="The price stored with this leg from the app's odds source. Not SportyBet's odds.")
            st.text_input("SportyBet odds (you enter)", key=_odds_key(r["key"]), placeholder="e.g. 1.45", width=180,
                          disabled=not r["supported"],
                          help="Type the decimal odds SportyBet shows for this selection.")
            st.checkbox("Not found on SportyBet", key=_nf_key(r["key"]), disabled=not r["supported"])
        st.markdown(_status_line(r))


@st.cache_data(ttl=60, show_spinner="Loading saved slips...")
def _saved_slips() -> list[dict]:
    return S.load()


def _settled(records: list[dict]) -> tuple[list[dict], bool]:
    """Records with leg and slip results from the stored final scores; unchanged (no results) if they cannot be read."""
    try:
        return M.settle(records), True
    except Exception:  # noqa: BLE001 - results are extra: the saved slips are still listed without them
        return [{**r, "status": None, "legs": [{**leg, "status": None} for leg in r["legs"]]} for r in records], False


def _save_section(v: pd.DataFrame, blocked_reason: str | None) -> None:
    st.subheader("Save this slip")
    st.caption("After you book this slip on SportyBet, paste the booking code SportyBet gives you to keep track of "
               "the slip here. The code is saved exactly as you paste it. This page does not check it with SportyBet "
               "and never creates one. **Booking Codes** can make one: paste a SportyBet code from there just the same.")
    if st.session_state.pop(CLEAR, False):        # after a save: empty fields (popped, so they draw blank)
        st.session_state.pop(CODE, None)
        st.session_state.pop(STAKE, None)
    if st.session_state.get(CODE, "").strip():
        st.session_state.pop(JUST_SAVED, None)
    can = S.can_save() and blocked_reason is None
    if blocked_reason:
        st.error(blocked_reason, icon=":material/block:")
    elif not S.can_save():
        st.info("Saving is switched off here: it needs the NBA_EDGE_STORAGE_WRITE_TOKEN secret. Nothing is saved "
                "without it.", icon=":material/lock:")
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.text_input("SportyBet booking code", key=CODE, placeholder="Paste the code from SportyBet", width=260,
                      disabled=not can)
        st.number_input("Stake (optional)", key=STAKE, value=None, min_value=0.0, step=1.0, format="%.2f",
                        width=160, disabled=not can, help="What you staked on SportyBet, to estimate the return.")
        clicked = st.button("Save slip", key="mix_save", type="primary", disabled=not can)
    if not clicked:
        return
    code = st.session_state.get(CODE) or ""
    if not code.strip() and st.session_state.get(JUST_SAVED):
        return                                    # a second tap right after a save: already saved
    stake = st.session_state.get(STAKE)
    try:
        record = M.new_record(v, code, stake if stake else None)
        out = S.save(record)
    except S.DuplicateSlip as exc:
        st.error(str(exc), icon=":material/content_copy:")
        return
    except S.StoreError as exc:
        st.error(f"Nothing was saved. {exc}", icon=":material/error:")
        return
    except ValueError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    st.session_state[CLEAR], st.session_state[JUST_SAVED] = True, record["id"]
    st.session_state[NOTICE] = ("success", f"Saved booking code {record['booking_code']}.", out["warning"])
    _saved_slips.clear()
    st.rerun()


def _return_entry(r: dict, can_change: bool) -> None:
    """Record what SportyBet actually paid for this slip (0 for a lost slip). Only this slip's return changes."""
    key = f"mix_return_{r['id']}"
    current = M._number(r.get("actual_return"))
    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.number_input("Actual return from SportyBet", key=key, value=current, min_value=0.0, step=1.0,
                        format="%.2f", width=220, disabled=not can_change, placeholder="e.g. 51.60",
                        help="What SportyBet paid out for this slip, 0 if it lost. Replaces the app's estimate.")
        save = st.button("Save return", key=f"mix_return_save_{r['id']}", disabled=not can_change)
        clear = current is not None and st.button("Clear return", key=f"mix_return_clear_{r['id']}",
                                                  disabled=not can_change)
    if not (save or clear):
        return
    amount = None if clear else st.session_state.get(key)
    if save and amount is None:
        st.error("Type the amount SportyBet paid first.", icon=":material/error:")
        return
    try:
        S.set_return(r["id"], amount)
    except S.StoreError as exc:
        st.error(f"Nothing was saved. {exc}", icon=":material/error:")
        return
    except ValueError as exc:
        st.error(str(exc), icon=":material/error:")
        return
    st.session_state.pop(key, None)
    text = (f"Cleared the return for booking code {r['booking_code']}." if amount is None else
            f"Saved a return of {amount:.2f} for booking code {r['booking_code']}.")
    st.session_state[NOTICE] = ("success", text, None)
    _saved_slips.clear()
    st.rerun()


def _saved_card(r: dict, can_remove: bool) -> None:
    with st.container(border=True, key=f"mix_saved_{r['id']}"):
        void_leg = any(x.get("status") == "void" for x in r["legs"])
        color, label = RESULT.get(r.get("status"), ("gray", "Result not available"))
        if void_leg and r.get("status") in ("won", "pending"):
            color, label = VOID_LEG
        st.markdown(f"**Booking code** · App result: :{color}[**{label}**]")
        st.code(r["booking_code"], language=None)
        try:
            link = M.booking_code_link(r["booking_code"])
        except ValueError:
            link = None
        if link:
            st.link_button("Open on SportyBet", link, icon=":material/open_in_new:",
                           help="Opens SportyBet Ghana with this booking code. If the betslip stays empty, paste the "
                                "code into SportyBet's Booking Code box and tap Load. Nothing is placed or staked.")
        st.caption(f"Not checked with SportyBet. Saved {M.kickoff_gh(r.get('created_at'))} (Ghana time) · "
                   f"{len(r['legs'])} legs")
        if void_leg:
            st.warning(VOID_NOTE, icon=":material/hourglass_top:")
        with st.container(horizontal=True):
            st.metric("SportyBet odds (you entered)", _fmt(r.get("sportybet_odds")))
            st.metric("Model probability", _fmt(r.get("model_prob"), "{:.1%}"))
            st.metric("Reference price (app)", _fmt(r.get("reference_price")))
            entered = r.get("return_source") == "entered"
            if r.get("stake"):
                st.metric("Stake", _fmt(r.get("stake")))
            if r.get("return") is not None and (entered or (r.get("stake") and not void_leg)):
                note = "from SportyBet, you entered" if entered else "estimated, provisional"
                st.metric(f"Return ({note})", _fmt(r["return"]))
                if r.get("profit") is not None:
                    st.metric("Profit/loss", _fmt(r.get("profit"), "{:+.2f}"))
        _return_entry(r, can_remove)
        named = [N.row(x) for x in r["legs"]]           # football names as on SportyBet; the saved slip keeps its own
        st.dataframe(pd.DataFrame({
            "Kick-off (Ghana)": [M.kickoff_gh(x.get("t")) for x in r["legs"]],
            "Sport": [M.SPORTS.get(x.get("sport"), x.get("sport")) for x in r["legs"]],
            "Event": [x.get("match") for x in named],
            "Market": [x.get("slip_market") for x in r["legs"]],
            "Selection": [x.get("slip_outcome") for x in named],
            "Model probability": [x.get("model_prob") for x in r["legs"]],
            "Reference price (app)": [x.get("reference_price") for x in r["legs"]],
            "SportyBet odds (you entered)": [x.get("sportybet_odds") for x in r["legs"]],
            "App result (provisional)": [RESULT.get(x.get("status"), ("", "Result not available"))[1]
                                         for x in r["legs"]]}),
            hide_index=True, width="stretch", key=f"mix_saved_legs_{r['id']}",
            column_config={"Model probability": st.column_config.NumberColumn(format="percent"),
                           "Reference price (app)": st.column_config.NumberColumn(format="%.2f"),
                           "SportyBet odds (you entered)": st.column_config.NumberColumn(format="%.2f")})
        if st.button("Remove", key=f"mix_remove_{r['id']}", disabled=not can_remove,
                     help="Hides this slip from the list. It is kept in the saved file, marked removed."):
            try:
                S.remove(r["id"])
            except S.StoreError as exc:
                st.error(f"Nothing was removed. {exc}", icon=":material/error:")
                return
            st.session_state[NOTICE] = ("info", f"Removed booking code {r['booking_code']} from the list.", None)
            _saved_slips.clear()
            st.rerun()


def _saved_section(records: list[dict] | None, error: str | None) -> None:
    st.subheader("Saved slips")
    if error:
        st.error(f"Saved slips can't be read right now, so saving and removing are paused and nothing is "
                 f"overwritten. {error}", icon=":material/error:")
        return
    if not records:
        st.caption("No saved slips yet. Once a slip is ready, paste its SportyBet booking code above to save it.")
        return
    shown, have_results = _settled(records)
    if not have_results:
        st.warning("Results can't be read right now, so they are not shown.", icon=":material/warning:")
    st.caption("Every result here is provisional: it is the app's own grading from its stored final scores, not "
               "SportyBet's settlement, which decides the real result. A slip shows a result only when every leg is "
               "settled. An estimated return assumes SportyBet paid at the odds you entered and is never shown for a "
               "slip with a void leg. Type what SportyBet actually paid to replace the estimate.")
    for r in shown:
        _saved_card(r, S.can_save())


def _notice() -> None:
    kind, text, warning = st.session_state.pop(NOTICE, (None, None, None))
    if kind == "success":
        st.success(text, icon=":material/task_alt:")
    elif kind:
        st.info(text, icon=":material/delete:")
    if warning:
        st.warning(warning, icon=":material/content_copy:")


def page() -> None:
    try:
        records, error = _saved_slips(), None
    except S.StoreError as exc:
        records, error = None, str(exc)
    _notice()
    picked_legs.link(picked_legs.LIVE, "Follow your saved slips live", ":material/scoreboard:")
    _builder(error)
    _saved_section(records, error)


def _builder(load_error: str | None) -> None:
    if not LEGS:
        st.info("No legs picked yet. Add legs in the **Accumulator Builder**, then come back here.",
                icon=":material/playlist_add:")
        picked_legs.link(picked_legs.BUILDER, "Open the Accumulator Builder", ":material/playlist_add_check:")
        return
    readable = [k for k in LEGS if isinstance(k, str) and k.strip()]
    slip, missing = M.build(readable, _pool())
    shown = N.rows(slip)            # football names as on SportyBet, for showing only: a saved slip keeps its own
    _remember(shown)
    missing = [k for k in LEGS if k not in readable] + missing
    gone = _missing_rows(missing)
    _check_picks(shown)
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
    usable = v[~v["blocking"]]
    checklist = M.checklist_text(usable)
    if checklist:
        st.caption("Legs to add on SportyBet, in SportyBet's own words (tap the copy icon, then add each leg on "
                   "SportyBet and check its total):" if ready else
                   "Legs to add on SportyBet, in SportyBet's own words. Tap the copy icon, find each leg there and "
                   "type its odds below. The slip is not ready until every leg has its odds:" if len(usable) == total
                   else
                   "Legs that have passed so far. The slip is not ready, so this is not the whole slip:")
        st.code(checklist, language=None, wrap_lines=True)
        if any(A.points_line(side) for side in usable["side"]):
            st.caption("If SportyBet doesn't list a college Over/Under line, take the nearest one. The app settles the leg "
                       "at the line shown here.")
        st.caption(f"SportyBet's wording was read on its public pages on {M.SPORTYBET_WORDING_CHECKED} (college "
                   f"basketball: in its app on {M.COLLEGE_WORDING_CHECKED}) and can change. Football teams and leagues "
                   "are named as SportyBet writes them, where the app knows it. Times are Ghana time, the same as "
                   "SportyBet Ghana shows.")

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

    picked_legs.link(picked_legs.BUILDER, "Change the legs (Accumulator Builder)", ":material/playlist_add_check:")
    if picked_legs.bookable(readable):
        picked_legs.link(picked_legs.BOOKING, "Or let Booking Codes make the code", ":material/confirmation_number:")
    for i, r in enumerate(gone):
        _missing_card(i, r)
    seen = N.rows(v)
    for r in seen.to_dict(orient="records"):
        _leg_card(r)

    st.subheader("Slip summary")
    table = pd.DataFrame({
        "Sport": v["sportybet_sport"].fillna(v["sport"]), "Event": seen["match"], "Market": v["slip_market"],
        "Selection": seen["slip_outcome"], "Kick-off (Ghana)": [M.kickoff_gh(t) for t in v["t"]],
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
    st.caption(f"{s['limitation']} Market names above are plain descriptions; SportyBet's own wording can differ. "
               "Reference prices come from the app's odds source, not SportyBet. Nothing on this page places a bet "
               "or moves money.")
    if ready:
        _save_section(v, "Saved slips can't be read right now, so saving is paused." if load_error else None)

page()
