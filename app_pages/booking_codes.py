"""Booking Codes (owner only): one booking code for picks of the accumulator pool, through the Manage Bet Codes API.

The page asks for the owner's password before it shows or does anything (``nba_edge.booking.owner``; the Personal and Pro
passwords are not involved and do not open it). Then: find and choose picks in the Accumulator Builder's pool, all of which can be
searched, filtered and paged through (``nba_edge.booking.browse``), check them at the bookmaker, compare every fixture, market and
price, confirm the cost, and get the code. The rules are in ``nba_edge.booking.workflow``. Paid requests are written in a private
record of their own (``nba_edge.booking.ledger``), so that none is sent twice, also after a restart; without that record the page
asks for no code. Nothing here predicts or touches the app's data; nothing signs in to a bookmaker, stakes money or places a bet.
"""

import hashlib
import html
from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from nba_edge import access
from nba_edge import accumulator as A
from nba_edge import sportybet_names as N
from nba_edge.booking import browse as B
from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import owner
from nba_edge.booking import workflow as W
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards, glass, slip
from nba_edge.ui import terminal_view as V

access.require("internal_pages")

KEY_SECRET = "MBC_API_KEY"
PICKED, KEPT, PREPARED = "bc_picks", "bc_kept_picks", "bc_prepared"      # the box of the chosen picks, these picks, their check
NOTICE, LAST = "bc_notice", "bc_last"        # what the last tap came to; the last outcome, in case it could not be saved
DOOR = "_booking_door"                       # what the password form has to remember, see _book()
FIND, WHEN, SPORT, LEAGUES, SIZE = "bc_find", "bc_when", "bc_sport", "bc_leagues", "bc_size"      # the search and the filters
FRESH = "bc_fresh"                           # how often "Show all matches" was tapped, see _name()
ALL = "All sports"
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


@st.cache_data(ttl=600, max_entries=2, show_spinner=False)
def _listed(pool: pd.DataFrame) -> pd.DataFrame:
    return B.listed(pool, slip.LOWEST)


def _kept() -> dict:
    """The chosen picks, the picks of the Builder they started from, and how often their box was replaced. It is one object that is
    changed in place, like _book(): a tap that comes while another is being dealt with never leaves half a change."""
    return st.session_state.setdefault(KEPT, {"builder": None, "picks": []})


def _name(widget: str, n: int) -> str:
    """The name of a widget for its ``n``-th new start. When the page itself changes what a widget holds, it puts a new one in its place
    that starts with the new value: with every tap the browser also sends what its widgets hold, and while an answer is still on its
    way, that is an old value. A new widget is not in what it sends."""
    return f"{widget}_{n}" if n else widget


def _drop(key: str) -> None:
    kept = _kept()
    kept["picks"] = [k for k in kept["picks"] if k != key]


def _put(key: str, match: list[str]) -> None:
    """Choose a pick in place of any other from the same ``match``: a code can have only one of them."""
    kept = _kept()
    others = [k for k in kept["picks"] if k not in match]
    if key not in kept["picks"] and len(others) < W.MAX_LEGS:
        kept["picks"] = [*others, key]


def _from_menu(menu: str, match: list[str], mine: list[str]) -> None:
    key = st.session_state.get(menu)
    if key in mine:
        _drop(key)
    elif key:
        _put(key, match)


def _from_box(box: str, had: list[str]) -> None:
    """Something was chosen or taken out in the box itself, which held the picks ``had``."""
    now, kept = st.session_state.get(box), _kept()
    if now is not None:
        stay = [k for k in kept["picks"] if k in now or k not in had]
        kept["picks"] = [*stay, *(k for k in now if k not in had and k not in stay)][:W.MAX_LEGS]


def _no_filters() -> None:
    st.session_state[FRESH] = st.session_state.get(FRESH, 0) + 1


def _match(picks: list[dict], mine: list[dict], match: list[str], full: bool) -> None:
    """One match of the browser: ``picks`` were found in it, ``mine`` are chosen, ``match`` are the keys of all it has. Its button
    adds or removes the only pick there is, or opens a menu of them. "Added" is another button than "Add": a second tap that was still
    meant for "Add" must not remove the pick again."""
    r = picks[0]
    name, had = f"bc_{'added' if mine else 'add'}_{r['match_key']}", [x["key"] for x in mine]
    names = {**{x["key"]: f"Remove {x['market']}" for x in mine},
             **{x["key"]: f"{x['market']} · {x['prob']:.0%}" for x in picks if x["key"] not in had}}
    look = {"key": name, "icon": ":material/check:" if mine else ":material/add:", "type": "primary" if mine else "secondary",
            "disabled": full and not mine}
    note = "" if r["sport"] in W.PROVIDER_SPORT else " · no booking codes for this sport"
    with st.container(horizontal=True, wrap=False, vertical_alignment="center", key=f"bc_row_{r['match_key']}"):
        st.markdown(cards.match_row(picks, mine, note), unsafe_allow_html=True, width="stretch")
        if len(names) > 1:
            st.menu_button("Added" if mine else "Add", list(names), format_func=names.get, on_click=_from_menu,
                           args=(name, match, had), **look)
        elif mine:
            st.button("Added", on_click=_drop, args=(had[0],), **look)
        else:
            st.button("Add", on_click=_put, args=(r["key"], match), **look)


def _browse(listed: pd.DataFrame, rows: pd.DataFrame, chosen: list[str]) -> list[str]:
    """The whole pool, match by match and a page at a time. Returns the picks that were found in the matches of this page."""
    sports, fresh = sorted(listed["sport"].unique(), key=B.sport_name), st.session_state.get(FRESH, 0)
    with glass.panel("bc_browser"):
        words = st.text_input("Find a match or pick", key=_name(FIND, fresh), type="search", icon=":material/search:",
                              label_visibility="collapsed", placeholder="Team, league or pick, like Arsenal")
        when = st.pills("Kick-off", list(B.DAYS), default=B.ANY_DAY, key=_name(WHEN, fresh), required=True,
                        label_visibility="collapsed")
        sport = st.pills("Sport", [ALL, *sports], default=ALL, key=_name(SPORT, fresh), required=True, format_func=B.sport_name,
                         label_visibility="collapsed")
        of_sport = listed if sport == ALL else listed[listed["sport"] == sport]
        leagues = st.multiselect("Competitions", sorted(filter(None, of_sport["competition"].unique())), key=_name(LEAGUES, fresh),
                                 placeholder="All competitions", label_visibility="collapsed")
        found = B.find(of_sport, NOW, words, leagues, B.DAYS[when])
        with st.container(horizontal=True, wrap=False, vertical_alignment="center"):
            about = st.container()                            # needs the page size, which stands beside it
            size = st.selectbox("Matches per page", B.SIZES, key=SIZE, format_func=lambda n: f"{n} per page",
                                filter_mode=None, label_visibility="collapsed", width=140)
        n = found["match_key"].nunique()
        this = f"{hash((words, when, sport, *leagues, size)):x}"      # another list gets a page switch of its own, which starts at 1
        pages, switch = B.pages(n, size), f"bc_page_{this}"
        number = st.session_state.get(switch) or 1
        number = number if number <= pages else 1             # as the switch does it when the list has become shorter
        here, before = B.page(found, number, size), (number - 1) * size
        days = B.DAYS[when]
        until = "" if days is None else "today" if days == 1 else "up to " + B.last_day(days, NOW).replace(" ", "\u00a0")
        about.caption(f"**{n:,} match{'' if n == 1 else 'es'}** {until}"      # a narrow screen breaks no line within the date
                      + (f"  \n{before + 1:,} to {before + len(here):,}, soonest first" if n > 1 else ""))
        if not n:
            st.info("No match fits these filters.", icon=":material/search_off:")
            st.button("Show all matches", key="bc_all", icon=":material/filter_alt_off:", on_click=_no_filters)
            return []
        same = rows[rows["match_key"].isin(here)].groupby("match_key")["key"].agg(list)
        mine = {r["key"]: r for r in N.rows(rows.loc[chosen]).to_dict("records")} if chosen else {}
        with st.container(height=480 if len(here) > 5 else "content", border=False, key=f"bc_list_{this}_{number}"):
            for match, picks in here.items():
                _match(picks, [mine[k] for k in chosen if k in same[match]], same[match], len(chosen) >= W.MAX_LEGS)
        if pages > 1:
            st.pagination(pages, key=switch)
        st.caption("Kick-offs are in Ghana time. These are the app's own predictions: whether the bookmaker has a match is only "
                   "looked up when you check your picks below.")
    return [r["key"] for picks in here.values() for r in picks]


def _choose(pool: pd.DataFrame) -> list[str]:
    """Picks of the pool, starting with those of the Accumulator Builder, which this page never changes."""
    st.subheader("1. Your picks")
    rows = pool.drop_duplicates("key").set_index("key", drop=False)
    kept, builder = _kept(), slip.legs()
    if SIZE not in st.session_state and kept["builder"] != builder:      # just opened, and the Builder's picks have changed since
        kept.update(builder=builder, picks=builder[:W.MAX_LEGS])
    chosen = [k for k in kept["picks"] if k in rows.index]
    if chosen != kept["picks"]:                               # a match has started or is off the list
        kept["picks"] = chosen
    with st.container():                                      # always one block and one line above the matches: if something came
        if gone := [k for k in builder if k not in rows.index]:          # or went there, the browser would show them from the top again
            st.warning(f"{len(gone)} of your Builder picks {'is' if len(gone) == 1 else 'are'} not here: the match has started or "
                       "is off the list.", icon=":material/event_busy:")
    if chosen:
        st.caption(f"**{len(chosen)} pick{'s' if len(chosen) > 1 else ''} chosen**"
                   + (", the most a code can have" if len(chosen) >= W.MAX_LEGS else "") + " · [See them](#picks-for-the-code)")
    else:
        st.caption("No picks chosen yet. Tap Add beside a match.")
    options = list(dict.fromkeys([*chosen, *_browse(_listed(pool), rows, chosen)]))
    shown = {r["key"]: r for r in N.rows(rows.loc[options]).to_dict("records")} if options else {}
    st.markdown("###### Picks for the code")
    if st.session_state.get(_name(PICKED, kept.get("box", 0)), chosen) != chosen:      # changed by a button, or a match has started
        kept["box"] = kept.get("box", 0) + 1
    box = _name(PICKED, kept.get("box", 0))
    st.multiselect("Picks for the code", options, default=chosen, key=box, on_change=_from_box, args=(box, chosen),
                   format_func=lambda k: _label(shown[k]) if k in shown else k, max_selections=W.MAX_LEGS, placeholder="Choose picks",
                   select_all=False, label_visibility="collapsed")
    for k in chosen:                                          # every one, whatever the filters above say
        with st.container(horizontal=True, wrap=False, vertical_alignment="center", key=f"bc_mine_{k}"):
            st.markdown(cards.leg_row(shown[k], unpriced="no stored price"), unsafe_allow_html=True, width="stretch")
            st.button("Remove", key=f"bc_drop_{k}", icon=":material/close:", on_click=_drop, args=(k,))
    st.caption("One pick per match. The box also offers the picks of the matches listed above. Prices here are the app's stored "
               "reference prices.")
    slip.link(slip.BUILDER, "Open the Accumulator Builder", ":material/playlist_add_check:")
    return chosen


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
    with st.container():                                      # always there, so that the list of matches below keeps its place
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
