"""Booking Codes (owner only): one booking code for picks of the accumulator pool, through the Manage Bet Codes API.

The page asks for the owner's Google account before it shows or does anything (``nba_edge.booking.owner``; the Personal and
Pro passwords are not involved and do not open it). Then: choose picks from the Accumulator Builder's pool, check them at
the bookmaker, compare every fixture, market and price, confirm the cost, and get the code. The rules are in
``nba_edge.booking.workflow``. Nothing here predicts or saves; nothing signs in to a bookmaker, stakes money or places a bet.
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
from nba_edge.booking import owner
from nba_edge.booking import workflow as W
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards, glass, slip
from nba_edge.ui import terminal_view as V

access.require("internal_pages")

KEY_SECRET = "MBC_API_KEY"
PICKED, KEPT, PREPARED = "bc_picks", "bc_kept_picks", "bc_prepared"
LISTED = 40                                  # matches offered at once by the search box
OUTCOMES = {"home": "Home", "draw": "Draw", "away": "Away", "over": "Over", "under": "Under", "yes": "Yes", "no": "No",
            "1X": "1X (home or draw)", "12": "12 (home or away)", "X2": "X2 (draw or away)"}


def _e(x) -> str:
    return html.escape(str(x))


# ---------------------------------------------------------------- who is asking (before anything else)
def _sign_in_panel(who: owner.Access) -> None:
    with glass.panel("bc_lock"):
        st.markdown("**:material/lock: Owner only**")
        st.write(who.message)
        if who.state == owner.NOT_CONFIGURED:
            st.caption("The owner sets this up once in Streamlit Secrets: see docs/BOOKING_CODES.md. The rest of the app is "
                       "not affected.")
        elif who.state == owner.SIGNED_OUT:
            st.button("Sign in with Google", key="bc_login", type="primary", icon=":material/login:", on_click=st.login)
            st.caption("Google brings you back to the start of the app. If the app asks for its password again, enter it and "
                       "open this page once more. Your Builder picks are kept on this device.")
        else:
            st.button("Use another account", key="bc_logout", icon=":material/logout:", on_click=st.logout)


WHO = owner.check()
if not WHO.ok:
    _sign_in_panel(WHO)
    st.stop()


@st.cache_resource(show_spinner=False)
def _ledger() -> W.Ledger:
    return W.Ledger()                         # one for the whole app: a second tab can't send a request again


def _desk() -> W.BookingDesk | None:
    try:
        return W.BookingDesk(C.ManageBetCodes(owner.secret(KEY_SECRET) or ""), owner.require, _ledger())
    except ValueError:
        return None


LEDGER, NOW = _ledger(), datetime.now(UTC)
with st.container(horizontal=True, vertical_alignment="center"):
    st.caption(f"Signed in as {WHO.email}")
    st.button("Sign out", key="bc_logout", icon=":material/logout:", type="tertiary", on_click=st.logout)
st.caption("Turn picks from your accumulator pool into one booking code. A code only fills a betslip: you check it and decide "
           "at the bookmaker yourself. **Informational only - not betting advice.**")
if (DESK := _desk()) is None:
    st.error(f"Booking codes need your Manage Bet Codes API key. Add {KEY_SECRET} in Streamlit Secrets.",
             icon=":material/key_off:")
    st.stop()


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
    if st.button("Check selections", key="bc_check", type="primary", icon=":material/fact_check:", disabled=not picks):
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
    question = LEDGER.open_question(r.fingerprint, NOW)
    earlier = next((a for a in LEDGER.attempts(NOW) if a.review.fingerprint == r.fingerprint and a.status == W.CREATED), None)
    with glass.panel("bc_confirm"):
        st.warning(f"**This spends {C.CREDITS_PER_CODE} Manage Bet Codes credits.** The app asks once and never tries again by "
                   "itself. If any odds have changed, no code is made.", icon=":material/toll:")
        if earlier:
            st.info(f"You already have a code for these picks: {earlier.code}. Another one costs credits again.",
                    icon=":material/content_copy:")
        looked = False
        if question:
            st.error("An earlier request for these picks has no known outcome (see below). It may already have made a code.",
                     icon=":material/help:")
            looked = st.checkbox("I looked at my Manage Bet Codes dashboard, and I want to ask again.", key=f"bc_looked_{r.id}")
        yes = st.checkbox(f"I compared all {len(r.lines)} picks and I want to spend {C.CREDITS_PER_CODE} credits on one "
                          f"{W.BOOKMAKERS[r.bookmaker]} code.", key=f"bc_yes_{r.id}")
        if st.button("Generate Booking Code", key=f"bc_generate_{r.id}", type="primary", icon=":material/confirmation_number:",
                     disabled=not yes or bool(question and not looked)):
            try:
                with st.spinner("Asking for the code once. Keep this page open..."):
                    DESK.generate(r, W.Confirmation(r.id, accepts_cost=yes, after_unknown=looked), now_print)
            except (ValueError, owner.NotOwner, C.ApiError) as exc:
                st.error(str(exc), icon=":material/block:")
                return
            st.session_state.pop(PREPARED, None)            # a review is good for one request
            st.rerun()


VERIFIED = {True: ("green", "Verified by the provider"), False: ("red", "Not verified"),
            None: ("orange", "Verification not reported")}
STATE = {W.FAILED: ("gray", "No code"), W.UNKNOWN: ("orange", "Outcome unknown"), W.SENDING: ("blue", "Being sent")}


def _attempt(a: W.Attempt) -> None:
    ref = hashlib.sha256(a.review.id.encode()).hexdigest()[:10]
    name = W.BOOKMAKERS[a.review.bookmaker]
    color, label = VERIFIED[a.verified] if a.status == W.CREATED else STATE[a.status]
    with glass.panel(f"bc_attempt_{ref}"):
        st.html(f'<div class="edge-card-head"><div><div class="edge-teams">{_e(name)}</div><div class="edge-meta">'
                f'{len(a.review.lines)} picks · {_e(kickoff_gh(pd.Timestamp(a.at)))} (Ghana time)</div></div>'
                f'<span class="edge-chip {color}">{_e(label)}</span></div>')
        if a.status == W.CREATED:
            st.code(a.code, language=None)
            glass.stat_cards([("Combined odds", a.total_odds, "from the provider"),
                              ("Odds you confirmed", a.review.combined_odds), ("Credits", a.credits)])
            if a.verified is False:
                st.error("The provider could not load this code back. Do not use it before you have compared every pick.",
                         icon=":material/gpp_bad:")
            for w in a.warnings:
                st.warning(w, icon=":material/warning:")
            st.caption(f"Load the code in your {name} app and compare every pick and price before you use it. \"Verified\" means "
                       f"that the provider loaded the code back, not that it works in the {name} app. Copy the code now: "
                       "it is not stored and goes away when the app restarts.")
        elif a.status == W.UNKNOWN:
            st.warning(a.message, icon=":material/help:")
            if a.operation_id:
                if st.button("Look up what happened (free)", key=f"bc_look_{ref}", icon=":material/manage_search:"):
                    try:
                        after = DESK.look_up(a)
                    except (C.ApiError, owner.NotOwner) as exc:
                        st.error(str(exc), icon=":material/error:")
                    else:
                        if after.status != a.status:
                            st.rerun()
                        st.info("The provider doesn't know yet either. Try again in a few minutes.",
                                icon=":material/hourglass_top:")
            else:
                st.caption("The provider gave no number for this request. Look at the history on your Manage Bet Codes dashboard "
                           "before you ask for another code.")
        elif a.status == W.SENDING:
            st.info("This request is being sent. Open the page again in a minute.", icon=":material/hourglass_top:")
        else:
            st.info(a.message, icon=":material/info:")
        if a.request_id:
            st.caption(f"Provider's request number: {a.request_id}")


def page() -> None:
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
    if tried := LEDGER.attempts(datetime.now(UTC)):
        st.subheader("Your codes")
        for a in tried[:10]:
            _attempt(a)


page()
