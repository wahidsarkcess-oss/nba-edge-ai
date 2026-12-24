"""Booking Codes (owner only): one booking code for picks of the accumulator pool, through the Manage Bet Codes API.

The page asks for the owner's password before it shows or does anything (``nba_edge.booking.owner``; the Personal and Pro
passwords are not involved and do not open it). Then: choose picks from the Accumulator Builder's pool, check them at the
bookmaker, compare every fixture, market and price, confirm the cost, and get the code. The rules are in
``nba_edge.booking.workflow``. Paid requests are written in a private record of their own (``nba_edge.booking.ledger``), so that
none is sent twice, also after a restart; without that record the page asks for no code. Nothing here predicts or touches the
app's data; nothing signs in to a bookmaker, stakes money or places a bet.
"""

import hashlib
import html
from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from nba_edge import access
from nba_edge import accumulator as A
from nba_edge import sportybet_names as N
from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import owner
from nba_edge.booking import workflow as W
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards, glass, slip
from nba_edge.ui import terminal_view as V

access.require("internal_pages")

KEY_SECRET = "MBC_API_KEY"
PICKED, KEPT, PREPARED = "bc_picks", "bc_kept_picks", "bc_prepared"
NOTICE, LAST = "bc_notice", "bc_last"        # what the last tap came to; the last outcome, in case it could not be saved
DOOR = "_booking_door"                       # what the password form has to remember, see _book()
LISTED = 40                                  # matches offered at once by the search box
OUTCOMES = {"home": "Home", "draw": "Draw", "away": "Away", "over": "Over", "under": "Under", "yes": "Yes", "no": "No",
            "1X": "1X (home or draw)", "12": "12 (home or away)", "X2": "X2 (draw or away)"}


def _e(x) -> str:
    return html.escape(str(x))


# ---------------------------------------------------------------- who is asking (before anything else, see the end of this file)
def _book() -> dict:
    """What this session's password form remembers: how often it was sent, the last answer, and what is still to be said.

    It is one object that is changed in place. A second tap starts a second run while the first may still be checking, and from
    then on Streamlit ends the first one at its next access to st.session_state."""
    return st.session_state.setdefault(DOOR, {"tries": 0, "answer": "", "say": ""})


def _field(book: dict) -> str:
    """The name of the password field. Every try gets another one, so the next field is new and empty."""
    return f"_booking_typed_{book['tries']}"


def _try(field: str) -> None:
    """"Sign in" was tapped. Streamlit calls this before it runs any part of the app, and has put what was typed in the session's
    data by then, as it does with the value of every field. So the text is taken out of there first, and checked after that."""
    entered, book = st.session_state.pop(field, None), _book()
    with owner.TURN:                             # a second tap waits here for the answer to the first: its own field is empty
        if field == _field(book):
            now = owner.sign_in(entered or "")
            book["tries"] += 1
            book["answer"] = "" if now.ok else now.message
        book["say"] = book["answer"]


def _door(who: owner.Access) -> None:
    """The closed page: the password form, or what is missing in Secrets. Whatever the page kept for an earlier sign-in goes,
    however that ended; the Builder's picks are not the page's and stay."""
    for name in [k for k in st.session_state if str(k).startswith("bc_")]:
        del st.session_state[name]
    if who.state == owner.NOT_CONFIGURED:
        with glass.panel("bc_lock"):
            st.markdown("**:material/lock: Owner only**")
            st.write(who.message)
            st.caption("The owner sets this up once in Streamlit Secrets: see docs/BOOKING_CODES.md. The rest of the app is "
                       "not affected.")
        return
    book = _book()
    field = _field(book)
    with st.form(f"booking_login_{book['tries']}", clear_on_submit=True):      # the browser empties the field once it has sent it
        st.markdown("**:material/lock: Owner only**")
        st.write(who.message)
        st.text_input("Owner's password", type="password", autocomplete="current-password", key=field)
        st.form_submit_button("Sign in", type="primary", icon=":material/login:", width="stretch", on_click=_try, args=(field,))
        if book["say"]:
            st.error(book["say"])
        st.caption("This page has a password of its own: the one that opens the app doesn't work here. You stay signed in until "
                   "you sign out, close or reload the app, or the app restarts.")
    book["say"] = ""                             # said once, not at every later visit


def _head(who: owner.Access) -> None:
    with st.container(horizontal=True, vertical_alignment="center"):
        st.caption(who.message)
        st.button("Sign out", key="bc_logout", icon=":material/logout:", type="tertiary", on_click=owner.sign_out)
    st.caption("Turn picks from your accumulator pool into one booking code. A code only fills a betslip: you check it and decide "
               "at the bookmaker yourself. **Informational only - not betting advice.**")


# ---------------------------------------------------------------- the key and the private record
@st.cache_data(ttl=30, show_spinner="Reading your booking record...")
def _records(_desk: W.BookingDesk) -> list[L.Record]:
    return _desk.ledger.records()             # for showing only: a paid request always reads the record itself


def _reload(kind: str = "", text: str = "") -> None:
    """Start again with a fresh look at the record, and say what the last tap came to."""
    _records.clear()
    if text:
        st.session_state[NOTICE] = (kind, text)
    st.rerun()


def _set_up() -> tuple[W.BookingDesk, list[L.Record]] | None:
    """The booking steps and what the record holds; None if something they need is missing, after saying what."""
    try:
        client = C.ManageBetCodes(owner.secret(KEY_SECRET) or "")
    except ValueError:
        st.error(f"Booking codes need your Manage Bet Codes API key. Add {KEY_SECRET} in Streamlit Secrets.",
                 icon=":material/key_off:")
        return None
    try:
        desk = W.BookingDesk(client, owner.require, L.from_settings(owner.secret))
        return desk, _records(desk)
    except L.LedgerMissing as exc:
        with glass.panel("bc_new_record"):
            st.markdown("**:material/lock: Your private booking record**")
            st.write(f"{exc} It remembers every paid request, so that none is paid twice.")
            st.warning("Make it only if this is the first time. If you have used this page before, the old record is gone: look in "
                       "the private repository's history first, because it may hold a request that is still open.",
                       icon=":material/history:")
            first = st.checkbox("This is the first time, or I know why the old record is gone.", key="bc_first")
            if st.button("Make the booking record", key="bc_make", type="primary", icon=":material/note_add:", disabled=not first):
                try:
                    owner.require()
                    desk.ledger.create()
                except (L.LedgerUnavailable, owner.NotOwner) as problem:
                    st.error(str(problem), icon=":material/error:")
                else:
                    _reload("success", "Your booking record is ready.")
    except L.LedgerUnavailable as exc:
        st.error(f"No code can be made right now. {exc}", icon=":material/lock:")
        st.caption("The private booking record keeps you from paying twice, so nothing is paid without it. The set-up is in "
                   "docs/BOOKING_CODES.md.")
        if st.button("Try again", key="bc_retry", icon=":material/refresh:"):
            _reload()
    return None


# ---------------------------------------------------------------- 1. the picks
def _label(r: dict) -> str:
    """The pick first: a phone shows only the start of a long choice."""
    return f"{r['market']} · {r['match']} · {kickoff_gh(r['t'])}"


def _choose(pool: pd.DataFrame) -> list[str]:
    """Picks of the pool, starting with those of the Accumulator Builder, which this page never changes."""
    st.subheader("1. Your picks")
    rows = pool.drop_duplicates("key").set_index("key", drop=False)
    if PICKED not in st.session_state:
        kept = st.session_state.get(KEPT) or {}               # from the last visit, unless the Builder's picks changed since
        st.session_state[PICKED] = list(kept["picks"] if kept.get("builder") == slip.legs() else slip.legs())
    chosen = st.session_state[PICKED] = [k for k in st.session_state[PICKED] if k in rows.index]
    if gone := [k for k in slip.legs() if k not in rows.index]:
        st.warning(f"{len(gone)} of your Builder picks {'is' if len(gone) == 1 else 'are'} not here: the match has started or "
                   "is off the list.", icon=":material/event_busy:")
    find = st.text_input("Find a match or pick", key="bc_find", type="search", icon=":material/search:",
                         placeholder="For example Arsenal, or Over 2.5")
    offered = N.rows(rows[rows["prob"] >= slip.LOWEST])
    if words := find.lower().split():
        text = (offered["match"].fillna("") + " " + offered["market"].fillna("") + " " + offered["competition"].fillna("")
                ).map(N.plain).str.lower()
        offered = offered[[all(w in t for w in words) for t in text]]
    options = list(dict.fromkeys([*chosen, *offered.index[:LISTED]]))
    shown = {r["key"]: r for r in N.rows(rows.loc[options]).to_dict("records")} if options else {}
    picks = st.multiselect("Picks for the code", options, key=PICKED, format_func=lambda k: _label(shown[k]) if k in shown else k,
                           max_selections=W.MAX_LEGS, placeholder="Choose picks")
    st.session_state[KEPT] = {"builder": slip.legs(), "picks": picks}
    if picks:
        st.html('<div class="edge-legs">' + "".join(cards.leg_row(shown[k], unpriced="no stored price") for k in picks) + "</div>")
    st.caption(f"One pick per match. The list shows the {LISTED} likeliest matches of your search. Prices here are the app's "
               "stored reference prices.")
    slip.link(slip.BUILDER, "Open the Accumulator Builder", ":material/playlist_add_check:")
    return picks


# ---------------------------------------------------------------- 2. the bookmaker and the check
def _check(picks: list[str], pool: pd.DataFrame, now_print: str, bookmaker: str) -> None:
    units = 2 * len(picks)
    last = L.latest(RECORDS, now_print)
    blocked = last is not None and last.status in L.BLOCKING
    if blocked:
        st.error("These picks are blocked: an earlier paid request for them has no known outcome. Look it up under \"Your "
                 "codes\" below. No new request is sent until that is settled.", icon=":material/block:")
    if st.button("Check selections", key="bc_check", type="primary", icon=":material/fact_check:", disabled=not picks or blocked):
        try:
            with st.spinner("Finding every pick at the bookmaker..."):
                done = DESK.prepare(picks, pool, bookmaker)
            st.session_state[PREPARED] = {"print": now_print, "done": done, "error": ""}
        except C.ApiError as exc:
            st.session_state[PREPARED] = {"print": now_print, "done": None, "error": str(exc)}
    st.caption(f"Checking makes no code. It uses about {units} of the provider's data lookups: free while your trial lasts, "
               "and 1 credit per 50 on a paid plan." if picks else "Choose at least one pick first.")


def _problems(problems) -> None:
    n = len(problems)
    st.error(f"No code can be made yet: {n} pick{'s' if n > 1 else ''} did not pass. Remove {'them' if n > 1 else 'it'} above and "
             "check again.", icon=":material/block:")
    with glass.panel("bc_problems"):
        for p in problems:
            st.html(f'<div class="edge-leg"><div class="edge-leg-pick">{_e(p.title)}</div>'
                    f'<div class="edge-leg-game">{_e(p.message)}</div></div>')


# ---------------------------------------------------------------- 3. the review
def _line_html(x: W.Line) -> str:
    selection = f"{OUTCOMES.get(x.outcome, x.outcome)}{f' {x.line}' if x.line else ''}"
    ours = f"Your pick: {x.leg.pick} · {x.leg.match}"
    if x.leg.reference_price:
        ours += f" · app's reference price {x.leg.reference_price:.2f}"
    return (f'<div class="edge-live-leg"><div class="edge-live-pick"><div class="edge-leg-pick">{_e(x.market)}: '
            f'{_e(selection)}</div><div class="edge-leg-game">{_e(x.home)} vs {_e(x.away)}</div>'
            f'<div class="edge-meta">{_e(kickoff_gh(x.kickoff))} (Ghana time) · {_e(x.league)}</div>'
            f'<div class="edge-meta">{_e(ours)}</div></div>'
            f'<div class="edge-live-now"><div class="edge-live-score">{_e(x.odds)}</div>'
            '<span class="edge-chip green">Matched</span></div></div>')


def _show_review(r: W.Review) -> None:
    n = len(r.lines)
    st.subheader("3. Compare with your picks")
    st.html(f'<div class="edge-card"><div class="edge-card-head"><div><div class="edge-teams">{_e(W.BOOKMAKERS[r.bookmaker])}'
            f'</div><div class="edge-meta">{n} pick{"s" if n > 1 else ""}, as the bookmaker lists them</div></div>'
            f'<span class="edge-chip gold">{_e(r.combined_odds)}</span></div>'
            f'<div class="edge-live">{"".join(_line_html(x) for x in r.lines)}</div></div>')
    st.caption(f"Combined odds {r.combined_odds}: the prices above multiplied by the app. This check is good until "
               f"{r.expires_at.tz_convert(A.GH):%H:%M:%S} (Ghana time).")


# ---------------------------------------------------------------- 4. the confirmation and the code
def _confirm(r: W.Review, now_print: str) -> None:
    st.subheader("4. Create the code")
    last = L.latest(RECORDS, r.fingerprint)
    if last and last.status in L.BLOCKING:              # said above the check already
        return
    known, have = last.attempt if last else 0, last is not None and last.status == L.CREATED
    ref = f"{r.id}_{known}"                              # a tick is good for one review and one request
    with glass.panel("bc_confirm"):
        st.warning(f"**This spends {C.CREDITS_PER_CODE} Manage Bet Codes credits.** The app asks once and never tries again by "
                   "itself. If any odds have changed, no code is made.", icon=":material/toll:")
        another = False
        if have:
            st.info(f"You already have a code for these picks: {last.code}.", icon=":material/content_copy:")
            another = st.checkbox(f"I want to pay {C.CREDITS_PER_CODE} more credits for another code.", key=f"bc_another_{ref}")
        yes = st.checkbox(f"I compared all {len(r.lines)} picks and I want to spend {C.CREDITS_PER_CODE} credits on one "
                          f"{W.BOOKMAKERS[r.bookmaker]} code.", key=f"bc_yes_{ref}")
        if not st.button("Generate Booking Code", key=f"bc_generate_{ref}", type="primary",
                         icon=":material/confirmation_number:", disabled=not yes or (have and not another)):
            return
        try:
            with st.spinner("Writing it down, then asking for the code once. Keep this page open..."):
                done = DESK.generate(r, W.Confirmation(r.id, accepts_cost=yes, after_attempt=known, another=another), now_print)
        except W.ConfirmationRequired as exc:
            st.error(str(exc), icon=":material/block:")
            return
        except (ValueError, owner.NotOwner, L.LedgerUnavailable, C.ApiError) as exc:
            st.session_state.pop(PREPARED, None)
            _reload("error", str(exc))
        st.session_state.pop(PREPARED, None)            # a review is good for one request
        st.session_state[LAST] = done
        _reload()


VERIFIED = {True: ("green", "Verified by the provider"), False: ("red", "Not verified"),
            None: ("orange", "Verification not reported")}
STATE = {L.FAILED: ("gray", "No code"), L.UNKNOWN: ("orange", "Outcome unknown"), L.SENDING: ("blue", "Being sent"),
         L.CLEARED: ("gray", "Block ended by you")}


def _act(step) -> None:
    """Run a look-up or the end of a block, and start again with what came of it."""
    try:
        after, said = step()
    except (ValueError, C.ApiError, owner.NotOwner, L.LedgerUnavailable) as exc:
        st.error(str(exc), icon=":material/error:")
        return
    if after.status in L.BLOCKING:
        _reload("warning", f"{said} These picks stay blocked.")
    _reload("info", said)


def _record(a: L.Record) -> None:
    ref = hashlib.sha256(f"{a.booking}{a.attempt}".encode()).hexdigest()[:10]
    name, status = W.BOOKMAKERS.get(a.bookmaker, a.bookmaker), W.shown_status(a, NOW)
    color, label = VERIFIED[a.verified] if status == L.CREATED else STATE[status]
    with glass.panel(f"bc_attempt_{ref}"):
        st.html(f'<div class="edge-card-head"><div><div class="edge-teams">{_e(name)}</div><div class="edge-meta">'
                f'{len(a.picks)} pick{"s" if len(a.picks) > 1 else ""} · {_e(kickoff_gh(pd.Timestamp(a.at)))} (Ghana time)</div></div>'
                f'<span class="edge-chip {color}">{_e(label)}</span></div>'
                f'<div class="edge-meta">{"<br>".join(_e(x) for x in a.picks)}</div>')
        if status == L.CREATED:
            st.code(a.code, language=None)
            glass.stat_cards([("Combined odds", a.total_odds, "from the provider"), ("Odds you confirmed", a.odds),
                              ("Credits", a.credits)])
            if a.verified is False:
                st.error("The provider could not load this code back. Do not use it before you have compared every pick.",
                         icon=":material/gpp_bad:")
            st.caption(f"Load the code in your {name} app and compare every pick and price before you use it. \"Verified\" means "
                       f"that the provider loaded the code back, not that it works in the {name} app.")
        elif status == L.UNKNOWN:
            st.warning(a.message or C.UNKNOWN, icon=":material/help:")
            if st.button("Look up what happened (free)", key=f"bc_look_{ref}", icon=":material/manage_search:"):
                _act(lambda: DESK.look_up(a))
            _end_block(a, ref)
        elif status == L.SENDING:
            st.info("This request is being sent. Open the page again in a few minutes.", icon=":material/hourglass_top:")
        elif a.message:
            st.info(a.message, icon=":material/info:")
        for w in a.warnings:
            st.warning(w, icon=":material/warning:")
        if a.request_id:
            st.caption(f"Provider's request number: {a.request_id}")


def _end_block(a: L.Record, ref: str) -> None:
    with st.expander("The look-up doesn't settle it"):
        st.write("Look at the history on your Manage Bet Codes dashboard. If there is a code for these picks, use that one and leave "
                 "the block. You can end the block yourself, but if the lost request did make a code, asking again pays a second "
                 f"time ({C.CREDITS_PER_CODE} credits).")
        sure = st.checkbox("I looked at the dashboard, found no code for these picks, and accept that I may pay twice.",
                           key=f"bc_risk_{ref}")
        if st.button("End the block", key=f"bc_clear_{ref}", icon=":material/lock_open:", disabled=not sure):
            _act(lambda: DESK.clear(a, accepts_risk=sure))
        st.caption("This sends no request for a code. The app asks the provider once more first, and it only works from 10 minutes "
                   "after the request.")


def _history() -> None:
    """Every open request and the last ten, from the record. An outcome that could not be saved is shown from this visit."""
    rows, last = list(RECORDS), st.session_state.get(LAST)
    if last is not None:
        rows = [last if (x.booking, x.attempt, x.nonce) == (last.booking, last.attempt, last.nonce)
                and x.status == L.SENDING else x for x in rows]
    rows = [x for i, x in enumerate(rows) if i < 10 or x.status in L.BLOCKING]
    if rows:
        st.subheader("Your codes")
        for a in rows:
            _record(a)


def page() -> None:
    kind, text = st.session_state.pop(NOTICE, ("", ""))
    if text:
        {"error": st.error, "warning": st.warning, "success": st.success}.get(kind, st.info)(text)
    try:
        pool = V.acc_pool(V.key(), V.POOL_DAYS)              # the one cached pool of every page that shows selections
    except Exception as exc:  # noqa: BLE001 - earlier codes are still shown
        st.error(f"The accumulator pool can't be read right now ({type(exc).__name__}).", icon=":material/error:")
        pool = pd.DataFrame(columns=A.COLS)
    if pool.empty:
        st.info("The accumulator pool has no upcoming picks right now.", icon=":material/event_busy:")
    else:
        picks = _choose(pool)
        st.subheader("2. Bookmaker")
        bookmaker = st.selectbox("Bookmaker", list(W.BOOKMAKERS), key="bc_bookmaker", format_func=W.BOOKMAKERS.get)
        st.caption(f"The provider lists {W.BOOKMAKERS[bookmaker]}, but nobody has confirmed here that its codes load in the Ghana "
                   "app. Test the first code there before you rely on it.")
        side = dict(zip(pool["key"], pool["side"], strict=True))
        now_print = W.fingerprint(bookmaker, ((k, side[k]) for k in picks))
        _check(picks, pool, now_print, bookmaker)
        kept = st.session_state.get(PREPARED)
        if kept and kept["print"] != now_print:
            st.info("Your picks have changed since the last check. Check the selections again.", icon=":material/sync:")
        elif kept and kept["error"]:
            st.error(kept["error"], icon=":material/error:")
        elif kept and kept["done"].problems:
            _problems(kept["done"].problems)
        elif kept and (review := kept["done"].review):
            _show_review(review)
            _confirm(review, now_print)
    _history()


# ---------------------------------------------------------------- the order of it all; above are only the steps
# Every way through the page ends here and none with st.stop(). If something else is tapped while the page is still loading after
# "Sign in", or the connection drops, the browser sends what was typed once more, and _try() is not called for that. The app deletes
# this copy before it opens a page (_drop_copies() in nba_edge/ui/password_gate.py). Should that ever fail, Streamlit drops it with
# the values of all fields that are gone, at the end of the run or when another page opens, but not after st.stop().
WHO, NOW = owner.check(), datetime.now(UTC)
if not WHO.ok:
    _door(WHO)
else:
    _head(WHO)
    if ready := _set_up():
        DESK, RECORDS = ready
        page()
