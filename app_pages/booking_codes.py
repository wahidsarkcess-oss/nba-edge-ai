"""Booking Codes (owner only): one booking code for picks of the accumulator pool, through the Manage Bet Codes API.

The page asks for the owner's password before it shows or does anything (``nba_edge.booking.owner``; the Personal and Pro
passwords are not involved and do not open it). Then: find and choose picks in the Accumulator Builder's pool, all of which can be
searched, filtered and paged through (``nba_edge.booking.browse``), check them at the bookmaker, compare every fixture, market and
price, confirm the cost, and get the code. The picks of the Builder come in by themselves, behind those that are chosen already
(``_take_over``). What is chosen stays until the owner removes it, whatever happens in the Builder: a pick that is gone from the
pool, has changed there, has a chance under 50% or is no longer in the Builder is marked, and nothing is checked before the owner has
decided about it (``_marks``). A pick that is too early for SportyBet's list is marked as well, because asking about it would only use up
data lookups. The rules are in ``nba_edge.booking.workflow``. Paid requests are written in a private record of their own
(``nba_edge.booking.ledger``), so that none is sent twice, also after a restart; without that record the page asks for no code.
How many credits and data lookups are left is asked with a tap of its own (``_usage``): opening the page asks the provider for nothing.
How many lookups were used today is counted by the app, in the one memory that all visits share (``_kept_in_memory``).
Under a finished code are buttons to go on with it (``_go_on``): they open SportyBet or WhatsApp on the owner's own device, or leave the
slip to My Slips, which saves it. Nothing here predicts or touches the app's data; nothing signs in to a bookmaker, stakes money or
places a bet.
"""

import hashlib
import html
import math
import re
from collections import Counter
from datetime import UTC, datetime
from decimal import Decimal

import pandas as pd
import streamlit as st

from nba_edge import access
from nba_edge import accumulator as A
from nba_edge import more_football as F
from nba_edge import share
from nba_edge.booking import browse as B
from nba_edge.booking import client as C
from nba_edge.booking import ledger as L
from nba_edge.booking import memory as R
from nba_edge.booking import owner
from nba_edge.booking import usage as U
from nba_edge.booking import workflow as W
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards, glass, slip
from nba_edge.ui import terminal_view as V

access.require("internal_pages")

KEY_SECRET = "MBC_API_KEY"
PICKED, KEPT, PREPARED = "bc_picks", "bc_kept_picks", "bc_prepared"      # the box of the chosen picks, these picks, their check
NOTICE, LAST = "bc_notice", "bc_last"        # what the last tap came to; the last outcome, in case it could not be saved
PRICES = "bc_prices"                         # {(booking, attempt): {pick: its odds}} of the codes made on this visit
TOLD = "bc_told"                             # what the provider said about the credits and lookups that are left, see _usage()
DOOR = "_booking_door"                       # what the password form has to remember, see _book()
FIND, WHEN, SPORT, LEAGUES, SIZE = "bc_find", "bc_when", "bc_sport", "bc_leagues", "bc_size"      # the search and the filters
FRESH = "bc_fresh"                           # how often "Show all matches" was tapped, see _name()
ALL = "All sports"
GONE, LOW, CHANGED = "Not available", f"Under {slip.LOWEST:.0%}", "Changed"      # what a chosen pick can be marked with, see _marks()
EARLY, LEFT, DOUBLE = "Too early", "Not in your Builder", "Same match"
BOOKMAKER = "bc_bookmaker"                   # the choice further down the page
UNKNOWN = "A pick from your Accumulator Builder"      # one that was gone before this page could see it, see _unseen()
OUTCOMES = {"home": "Home", "draw": "Draw", "away": "Away", "over": "Over", "under": "Under", "yes": "Yes", "no": "No",
            "1X": "1X (home or draw)", "12": "12 (home or away)", "2X": "2X (draw or away)", "6+": "6 or more",
            "home_over": "Home and Over", "home_under": "Home and Under", "away_over": "Away and Over", "away_under": "Away and Under",
            **{f"{x}_{n}": f"{x.title()} by {n}" for x in ("home", "away") for n in (1, 2)}, "home_3_plus": "Home by 3 or more",
            "away_3_plus": "Away by 3 or more"}
SEEN = {W.SPORTYBET: "December 27, 2026", W.ONEXBET: "December 26, 2026"}      # when the owner first saw a code loading in its Ghana app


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


# ---------------------------------------------------------------- the key, the private record and the memory
@st.cache_resource(show_spinner=False)
def _kept_in_memory() -> dict:
    """What the app remembers of its checks, once for all visits: see nba_edge.booking.memory. It is gone when the app restarts."""
    return R.fresh(datetime.now(UTC))


@st.cache_data(ttl=30, show_spinner="Reading your booking record...")
def _records(_desk: W.BookingDesk) -> list[L.Record]:
    return W.saved(_desk)                     # for showing only: a paid request always reads the record itself


def _reload(kind: str = "", text: str = "", *more) -> None:
    """Start again with a fresh look at the record, and say what the last tap came to. ``more``: see _failed()."""
    _records.clear()
    if text:
        st.session_state[NOTICE] = (kind, text, *more)
    st.rerun()


# ---------------------------------------------------------------- when something went wrong
def _more(told) -> tuple[str, tuple]:
    """What an error or a result of the booking steps says beside its text: what the owner can do, and the facts about the provider's
    answer. Both can be missing: a result from before an update of the app may still be on the page."""
    details = getattr(told, "details", None)
    return getattr(told, "next_step", ""), details.rows() if details else ()


def _facts(rows) -> None:
    """The facts for support, small but always in sight: a screenshot has to show them."""
    if rows:
        st.html(f'<div class="edge-meta">Details for support · {" · ".join(f"{_e(name)}: {_e(value)}" for name, value in rows)}</div>')


def _failed(text: str, todo: str = "", rows=()) -> None:
    st.error(text + (f"  \n**What to do:** {todo}" if todo else ""), icon=":material/error:")
    _facts(rows)


def _set_up() -> tuple[W.BookingDesk, list[L.Record]] | None:
    """The booking steps and what the record holds; None if something they need is missing, after saying what."""
    try:
        client = C.ManageBetCodes(owner.secret(KEY_SECRET) or "")
    except ValueError:
        st.error(f"Booking codes need your Manage Bet Codes API key. Add {KEY_SECRET} in Streamlit Secrets.",
                 icon=":material/key_off:")
        return None
    try:
        desk = W.BookingDesk(client, owner.require, L.from_settings(owner.secret), memory=R.Memory(_kept_in_memory()))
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


# ---------------------------------------------------------------- what is left at the provider
def _pot(name: str, pot: U.Pot, *notes: str, instead: str = "") -> str:
    """A card with the number that is left, if the provider tells it in the documented way, and with what else it says about it.
    ``instead``: what stands there if that number is not told."""
    left = "" if pot.left is None else f"{pot.left:,}" if pot.limit is None else f"{pot.left:,} of {pot.limit:,}"
    others = "\u00a0· ".join(f"{_e(what)} <b>{_e(x)}</b>".strip() for what, x in pot.others)      # no line starts with the dot
    value = f'<div class="v">{left or instead}</div>' if left or instead else "" if others else '<div class="v na">Not available</div>'
    return (f'<div class="glass-stat-card"><div class="k">{name}{" left" if left else ""}</div>{value}'
            + "".join(f'<div class="edge-meta">{x}</div>' for x in (*map(_e, notes), others) if x) + "</div>")


def _used() -> int:
    """About how many lookups were used today, as far as the app knows."""
    return DESK.memory.used(NOW, RECORDS)


def _lookups(told: U.Left) -> str:
    """The card of the lookups. For a free account: how many are left, how long they last, or why there are none. For a plan: how many it
    allows, and how many the app has counted today, because the provider doesn't tell that. What it tells in another way comes as it is."""
    if told.terms is None:
        return _pot("Data lookups", told.lookups)
    ends, a_day, a_month = told.terms.ends, told.terms.a_day, told.terms.a_month
    if told.lookups.left is None:
        today = f"about {used:,} used today, counted by this app" if (used := _used()) else "how many are left is not told"
        return _pot("Data lookups", told.lookups, f"at most {a_month:,} a month", today, instead=f"{a_day:,} a day")
    day = f"{ends:%a %b} {ends.day}" if ends else ""
    if ends and ends <= told.at:
        note = f"the free trial ended on {day}, so a check needs a plan now"
    elif not told.lookups.left:
        note = "the free trial is used up, so a check needs a plan now"
    else:
        note = "free trial" + (f" until {day}" if day else "") + (f", at most {a_day:,} a day" if a_day else "")
    return _pot("Data lookups", told.lookups, note)


def _told(told: U.Left) -> None:
    """The credits, with what they are good for, and the lookups. The list has all figures, so that a picture of it shows what is new."""
    n, others = told.codes, told.credits.others or told.lookups.others or told.api.others
    notes = [] if n is None else ["not enough for a code" if not n else f"enough for {n:,} code{'s' if n > 1 else ''}"]
    notes += {U.ONCE: ["free ones, given only once"], U.DAILY: ["new ones at midnight, Ghana time"]}.get(told.credits.period, [])
    st.html('<div class="glass-stats">' + _pot("Credits", told.credits, *notes) + _lookups(told)
            + (_pot("API plan credits", told.api) if told.api.told else "") + "</div>")
    old = any(x.at > told.at for x in RECORDS)
    st.caption(f"As of {kickoff_gh(told.at)}, Ghana time" + (": **before your last request for a code**. Tap Refresh." if old else
                                                             ". After a check or a code, tap Refresh.")
               + (" Names in small letters are those of Manage Bet Codes." if others else ""))
    with st.expander("All figures of Manage Bet Codes"):
        st.html("".join(f'<div class="edge-meta">{_e(what)} <b>{_e(x)}</b></div>' for what, x in told.figures))
    _facts(told.details.rows())


def _usage() -> None:
    """How many credits and data lookups are left. The provider is asked only after a tap, and what it said stays with its time until the
    next one. This is one block, whatever is in it, so that the list of matches below keeps its place."""
    kept = st.session_state.get(TOLD, {})
    told = kept.get("told")
    with st.container(key="bc_usage"):
        with st.container(horizontal=True, vertical_alignment="center", horizontal_alignment="distribute"):
            st.markdown("###### Credits and lookups", width="content")
            tapped = st.button("Refresh" if told else "Show what is left (free)", key="bc_usage_ask",
                               icon=":material/refresh:" if told else ":material/toll:")
        if tapped:
            try:
                with st.spinner("Asking Manage Bet Codes..."):
                    kept = {"told": DESK.usage()}
            except (C.ApiError, owner.NotOwner) as exc:
                kept = {"told": told, "error": (str(exc), *_more(exc))}
            st.session_state[TOLD] = kept
            st.rerun()
        if "error" in kept:
            _failed(*kept["error"])
        if told:
            _told(told)


# ---------------------------------------------------------------- 1. the picks
def _parts(r: dict) -> list[str]:
    """What a pick is, as the owner sees it. The pick first: a phone shows only the start of a long choice."""
    return [r["market"], r["match"], kickoff_gh(r["t"])]


def _unseen(key: str) -> dict:
    """A pick of the Builder that was gone before this page could see it. Only its kick-off is known, if at all."""
    start = (st.session_state.get(slip.STARTS) or {}).get(key)
    return {"key": key, "market": UNKNOWN, "match": "", "t": pd.NaT if start is None else pd.Timestamp(start, unit="m", tz="UTC")}


@st.cache_data(ttl=600, max_entries=2, show_spinner=False)
def _listed(pool: pd.DataFrame) -> tuple[pd.DataFrame, dict[str, list[str]]]:
    return B.listed(pool, slip.LOWEST), B.same(pool)


def _kept() -> dict:
    """The chosen ``picks``, what each looked like when it was chosen (``seen``), which of them the Builder has brought (``brought``) and
    the owner has not kept without it, the Builder's picks that are dealt with (``builder``), those that the owner has kept although they
    are too early (``early``), how often the box of the picks was replaced, and what it calls them. It is one object that is changed in
    place, like _book(): a tap that comes while another is being dealt with never leaves half a change."""
    kept = st.session_state.setdefault(KEPT, {})
    for name, start in {"builder": [], "picks": [], "seen": {}, "early": [], "box": 0, "names": {}}.items():
        kept.setdefault(name, start)
    kept.setdefault("brought", [k for k in kept["picks"] if k in kept["builder"]])      # a visit that began before an update of the app
    return kept


def _hold(picks: list[str]) -> dict:
    """These are the chosen picks now. What was noted about others is forgotten: if one of them is chosen again, it starts anew."""
    kept = _kept()
    kept.update(picks=picks, brought=[k for k in kept["brought"] if k in picks], early=[k for k in kept["early"] if k in picks],
                seen={k: r for k, r in kept["seen"].items() if k in picks})
    return kept


def _take_over() -> int:
    """Picks that are new in the Accumulator Builder come in behind the chosen ones. They replace none and remove none, whatever happened
    in the Builder: only the owner does that, on this page. What was removed here doesn't come back as long as the Builder has it.
    Returns how many have to wait because a code has no room for them."""
    kept, builder = _kept(), slip.legs()
    new = [k for k in builder if k not in kept["builder"] and k not in kept["picks"]]
    room = max(W.MAX_LEGS - len(kept["picks"]), 0)
    come, wait = new[:room], new[room:]
    _hold([*kept["picks"], *come])["brought"] += come
    kept["builder"] = [k for k in builder if k not in wait]
    return len(wait)


def _name(widget: str, n: int) -> str:
    """The name of a widget for its ``n``-th new start. When the page itself changes what a widget holds, it puts a new one in its place
    that starts with the new value: with every tap the browser also sends what its widgets hold, and while an answer is still on its
    way, that is an old value. A new widget is not in what it sends."""
    return f"{widget}_{n}" if n else widget


def _drop(*keys: str) -> None:
    _hold([k for k in _kept()["picks"] if k not in keys])


def _put(r: dict, match: list[str]) -> None:
    """Choose the pick ``r`` in place of any other from the same match, whose match keys are ``match``: a code can have only one."""
    kept = _kept()
    others = [k for k in kept["picks"] if kept["seen"].get(k, {}).get("match_key") not in match]
    if r["key"] not in kept["picks"] and len(others) < W.MAX_LEGS:
        _hold([*others, r["key"]])["seen"][r["key"]] = r


def _accept(r: dict) -> None:
    """The owner keeps a pick that has changed, as it is now."""
    _kept()["seen"][r["key"]] = r


def _keep(*keys: str) -> None:
    """The owner keeps picks that the Builder has no longer. From now on they are like those that were chosen here."""
    kept = _kept()
    kept["brought"] = [k for k in kept["brought"] if k not in keys]


def _ask_anyway(*keys: str) -> None:
    """The owner keeps picks that are too early for the bookmaker's list. That is good until they are removed."""
    kept = _kept()
    kept["early"] = [*kept["early"], *(k for k in keys if k in kept["picks"] and k not in kept["early"])]


def _from_menu(menu: str, offered: dict[str, dict], match: list[str], mine: list[str]) -> None:
    key = st.session_state.get(menu)
    if key in mine:
        _drop(key)
    elif key:
        _put(offered[key], match)


def _from_box(box: str, had: list[str], offered: dict[str, dict], same: dict[str, list[str]]) -> None:
    """Something was chosen or taken out in the box itself, which held the picks ``had`` and offered these."""
    now = st.session_state.get(box)
    if now is None or any(k not in offered for k in now):      # sent with an old name of a pick, which does not mean "remove it"
        return
    _drop(*(k for k in had if k not in now))
    for r in (offered[k] for k in now if k not in had):
        _put(r, same[r["match_key"]])


def _no_filters() -> None:
    st.session_state[FRESH] = st.session_state.get(FRESH, 0) + 1


def _apart(names: dict[str, str], mine: list[str]) -> dict[str, str]:
    """The names of picks, none twice, because a browser sends back only the name of what was tapped. What has the name of another
    is that pick under a second key of its match: it is numbered if it is chosen (``mine``), and otherwise not offered again."""
    times, out = Counter(), {}
    for k, name in names.items():
        times[name] += 1
        if times[name] == 1 or k in mine:
            out[k] = name if times[name] == 1 else f"{name} ({times[name]})"
    return out


def _match(picks: list[dict], mine: list[dict], match: list[str], full: bool) -> None:
    """One match of the browser: ``picks`` were found in it, ``mine`` are chosen, ``match`` are its match keys. Its button adds or
    removes the only pick there is, or opens a menu of them. "Added" is another button than "Add": a second tap that was still meant
    for "Add" must not remove the pick again."""
    r, had, has = picks[0], [x["key"] for x in mine], {x["market"] for x in mine}
    name = f"bc_{'added' if mine else 'add'}_{r['match_key']}"
    names = _apart({x["key"]: f"Remove {x['market']}" for x in mine}
                   | {x["key"]: f"{x['market']} · {x['prob']:.0%}" for x in picks if x["market"] not in has}, had)
    look = {"key": name, "icon": ":material/check:" if mine else ":material/add:", "type": "primary" if mine else "secondary",
            "disabled": full and not mine}
    note = "" if r["sport"] in W.PROVIDER_SPORT else " · no booking codes for this sport"
    with st.container(horizontal=True, wrap=False, vertical_alignment="center", key=f"bc_row_{r['match_key']}"):
        st.markdown(cards.match_row(picks, mine, note), unsafe_allow_html=True, width="stretch")
        if len(names) > 1:
            st.menu_button("Added" if mine else "Add", list(names), format_func=names.get, on_click=_from_menu,
                           args=(name, {x["key"]: x for x in picks}, match, had), **look)
        elif mine:
            st.button("Added", on_click=_drop, args=(had[0],), **look)
        else:
            st.button("Add", on_click=_put, args=(r, match), **look)


def _browse(listed: pd.DataFrame, same: dict[str, list[str]], mine: list[dict], full: bool) -> list[dict]:
    """The whole pool, match by match and a page at a time, where the picks ``mine`` are marked. Returns those that were found in the
    matches of this page."""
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
        with st.container(height=480 if len(here) > 5 else "content", border=False, key=f"bc_list_{this}_{number}"):
            for match, picks in here.items():
                _match(picks, [r for r in mine if r["match_key"] in same[match]], same[match], full)
        if pages > 1:
            st.pagination(pages, key=switch)
        st.caption("Kick-offs are in Ghana time. These are the app's own predictions: whether the bookmaker has a match is only "
                   "looked up when you check your picks below.")
    return [r for picks in here.values() for r in picks]


def _bookmaker() -> str:
    """The chosen bookmaker, before the page has come to where it is chosen."""
    chosen = st.session_state.get(BOOKMAKER)
    return chosen if chosen in W.BOOKMAKERS else next(iter(W.BOOKMAKERS))


def _days_ahead() -> int:
    return W.AHEAD[_bookmaker()].days


def _too_early(mine: dict[str, dict], kept: list[str]) -> list[str]:
    """Those of the chosen picks that start later than the bookmaker's list goes, by the same rule as in ``BookingDesk``, but for those that
    the owner has ``kept``. The provider may have them all the same: only its documentation says how far the list goes."""
    ahead = W.AHEAD.get(_bookmaker())
    return [k for k, r in mine.items() if k not in kept and r["t"] - pd.Timestamp(NOW) > ahead] if ahead else []


def _marks(mine: dict[str, dict], now: dict[str, dict], seen: dict[str, dict], same: dict[str, list[str]], early: list[str],
           left: list[str]) -> dict[str, tuple[str, str]]:
    """Those of the chosen picks (``mine``) that the owner has to decide about before anything is checked: {key: (mark, what is the
    matter)}. ``now`` is what the pool has under their keys, ``seen`` what the owner chose, ``early`` are too early for the
    bookmaker's list, and ``left`` came from the Builder, which has them no longer. A match can start, move or go off the list, and a pick
    can get another chance, line, side or team under the same key: nothing of that takes a pick away or passes unseen."""
    usable = {k: r for k, r in now.items() if r["t"] > NOW and pd.notna(r["prob"])}
    marks = {}
    for k, r in mine.items():
        if k not in usable:
            marks[k] = GONE, "The match has started." if r["t"] <= NOW else "The app's list doesn't have this pick right now."
        elif not r["prob"] >= slip.LOWEST:                    # the same limit as for the picks that are offered here
            marks[k] = LOW, (f"Its chance is {_percent(r['prob'])} now. A code takes only picks of {slip.LOWEST:.0%} or more: remove it, "
                             "or choose another pick.")
        elif (_parts(r), r["side"]) != (was := _parts(seen[k]), seen[k]["side"]):
            marks[k] = CHANGED, "It was " + " · ".join([x for x, y in zip(was, _parts(r), strict=True) if x != y] or was)
        elif k in early:
            marks[k] = EARLY, (f"{W.BOOKMAKERS[_bookmaker()]}'s list may reach only {_days_ahead()} days ahead, and this match is later. "
                               "Remove it, or keep it to ask anyway.")
        elif k in left:
            marks[k] = LEFT, "It came from your Accumulator Builder, which doesn't have it any more."
    # two picks of one match. One that has to go, or was told that it may, isn't counted: once it is gone, the other is the only one
    matches = {k: same[r["match_key"]][0] for k, r in mine.items() if k not in marks or marks[k][0] == CHANGED}
    times = Counter(matches.values())
    return marks | {k: (DOUBLE, W.REASONS["duplicate_match"]) for k, match in matches.items() if k not in marks and times[match] > 1}


def _percent(chance: float) -> str:
    """A chance under the limit, rounded down: 49.97% is not "50%"."""
    return f"{math.floor(chance * 1000 + 1e-9) / 10:g}%"


def _notice(marks: dict[str, tuple[str, str]]) -> None:
    """The marks in a sentence or two, for the top of the page."""
    n, said = Counter(mark for mark, _ in marks.values()), []
    if n[GONE]:
        said.append(f"{n[GONE]} of your picks can't be used now: the match has started or is off the list.")
    if n[LOW]:
        said.append(f"{n[LOW]} of your picks {'has' if n[LOW] == 1 else 'have'} a chance under {slip.LOWEST:.0%} now.")
    if n[CHANGED]:
        said.append(f"{n[CHANGED]} of your picks changed after you chose {'it' if n[CHANGED] == 1 else 'them'}.")
    if n[EARLY]:
        said.append(f"{n[EARLY]} of your picks {'starts' if n[EARLY] == 1 else 'start'} more than {_days_ahead()} days from now.")
    if n[LEFT]:
        said.append(f"{n[LEFT]} of your picks {'is' if n[LEFT] == 1 else 'are'} no longer in your Accumulator Builder.")
    if n[DOUBLE]:
        said.append(f"{n[DOUBLE]} of your picks share a match." if n[DOUBLE] > 1 else "1 of your picks shares its match with another.")
    st.warning(f"{' '.join(said)} {'It is' if len(marks) == 1 else 'They are'} marked below.", icon=":material/rule:")


def _mine(r: dict, mark: str = "", matter: str = "", none: str = "", why: str = "") -> str:
    """A chosen pick with its mark, and with ``none`` if it can't have a booking code, and ``why``. One that is not available has no chance
    and no price: they would be old ones. A label stays in one line, so only a few words fit in it on a phone."""
    if mark == GONE:
        pick, match, start = map(_e, _parts(r))
        row = (f'<div class="edge-leg"><div class="edge-leg-pick">{pick}</div><div class="edge-leg-game">{match}</div>'
               f'<div class="edge-meta">{start}</div></div>')
    else:
        row = cards.leg_row(r, unpriced="no stored price")
    chip = f'<span class="edge-chip {"red" if mark in (GONE, LOW) else "orange"}">{mark}</span>'
    row += f'<div class="edge-meta">{chip} {_e(matter)}</div>' if mark else ""
    return row + (f'<div class="edge-meta"><span class="edge-chip orange">{_e(none)}</span> {_e(why)}</div>' if none else "")


def _together(marks: dict[str, tuple[str, str]], none: list[str]) -> None:
    """Buttons for several picks with the same problem at once. Other picks make other buttons: a tap is only for those it was shown for.
    The sport of the picks ``none`` has no booking codes, so they can't be used either."""
    useless, early, left = ([k for k, (mark, _) in marks.items() if mark in which] for which in ((GONE, LOW), (EARLY,), (LEFT,)))
    useless += [k for k in none if k not in useless]
    if len(useless) > 1:
        st.button(f"Remove the {len(useless)} that can't be used", key=f"bc_tidy_{hash(tuple(useless)):x}", icon=":material/delete_sweep:",
                  on_click=_drop, args=tuple(useless))
    remove = "Remove", "delete_sweep", _drop
    if len(early) > 1:
        _for_all("early", early, f"start more than {_days_ahead()} days from now", remove, ("Keep", "check", _ask_anyway))
    if len(left) > 1:
        _for_all("left", left, "are no longer in your Accumulator Builder", ("Keep", "check", _keep), remove)


def _for_all(name: str, picks: list[str], what: str, *taps: tuple) -> None:
    """One line about several picks, with a button for each thing that can be done with all of them."""
    st.caption(f"{len(picks)} picks {what}:")
    with st.container(horizontal=True):
        for label, icon, tap in taps:
            st.button(f"{label} all {len(picks)}", key=f"bc_{name}_{label}_{hash(tuple(picks)):x}", icon=f":material/{icon}:", on_click=tap,
                      args=tuple(picks))


def _choose(pool: pd.DataFrame) -> tuple[dict[str, str], int]:
    """Picks of the pool, together with those of the Accumulator Builder, which this page never changes. Returns the chosen ones as
    {key: name}, and how many of them the owner has to decide about first."""
    st.subheader("1. Your picks")
    kept, (listed, same) = _kept(), _listed(pool[~pool["side"].map(F.known)])      # the list offers the main picks
    waiting = _take_over()
    chosen, seen = kept["picks"], kept["seen"]
    now = {r["key"]: r for r in B.shown(pool[pool["key"].isin(chosen)].drop_duplicates("key")).to_dict("records")}
    for k, r in now.items():                                  # those that are new from the Builder: as they are when they come here
        seen.setdefault(k, r)
    mine = {k: now.get(k) or seen.get(k) or _unseen(k) for k in chosen}
    marks = _marks(mine, now, seen, same, _too_early(mine, kept["early"]), [k for k in kept["brought"] if k not in kept["builder"]])
    gone, full = [k for k, (mark, _) in marks.items() if mark == GONE], len(chosen) >= W.MAX_LEGS
    none = {k: slip.no_codes([r["sport"]]) for k, r in mine.items() if k not in gone and r["sport"] not in W.PROVIDER_SPORT}
    other = {k: why for k, r in mine.items() if k not in gone and (why := slip.no_code(r.get("side")))}
    with st.container():                                      # always one block and one line above the matches: if something came
        if marks:                                             # or went there, the browser would show them from the top again
            _notice(marks)
    if chosen:
        st.caption(f"**{len(chosen)} pick{'s' if len(chosen) > 1 else ''} chosen**"
                   + (", the most a code can have" if full else "") + " · [See them](#picks-for-the-code)"
                   + (f"  \n{waiting} more from your Accumulator Builder {'comes' if waiting == 1 else 'come'} in when there is room."
                      if waiting else "")
                   + (f"  \n{slip.no_codes(mine[k]['sport'] for k in none)} "
                      f"Remove {'that pick' if len(none) == 1 else 'those picks'} below." if none else "")
                   + (f"  \n{slip.NO_CODE_MARKET} Remove {'that pick' if len(other) == 1 else 'those picks'} below." if other else ""))
    else:
        st.caption("No picks chosen yet. Tap Add beside a match.")
    none |= dict.fromkeys(other, "No booking code")
    found = _browse(listed, same, [now[k] for k in chosen if k not in gone], full)
    offered = mine | {r["key"]: r for r in found if r["key"] not in mine}
    names = _apart({k: " · ".join(filter(None, _parts(r))) for k, r in offered.items()}, chosen)
    st.markdown("###### Picks for the code")
    called = {k: names[k] for k in chosen}
    # A new box if a button has changed the picks, and if one of them is called something else now: to the browser a pick is its name.
    if st.session_state.get(_name(PICKED, kept["box"]), chosen) != chosen or any(kept["names"].get(k, x) != x for k, x in called.items()):
        kept["box"] += 1
    kept["names"], box = called, _name(PICKED, kept["box"])
    st.multiselect("Picks for the code", list(names), default=chosen, key=box, on_change=_from_box,
                   args=(box, chosen, offered, same), format_func=names.get, max_selections=W.MAX_LEGS, placeholder="Choose picks",
                   select_all=False, label_visibility="collapsed")
    _together(marks, list(none))
    for k, r in mine.items():                                 # every one, whatever the filters above say
        mark, matter = marks.get(k, ("", ""))
        with st.container(horizontal=True, wrap=False, vertical_alignment="center", key=f"bc_mine_{k}"):
            st.markdown(_mine(r, mark, matter, none.get(k, ""), other.get(k, "")), unsafe_allow_html=True, width="stretch")
            with st.container(width="content", gap="xsmall"):
                if tap := {CHANGED: _accept, EARLY: _ask_anyway, LEFT: _keep}.get(mark):
                    # another change makes another button: a tap is only for what was shown
                    st.button("Keep", key=f"bc_keep_{k}_{hash((mark, names[k])):x}", icon=":material/check:", type="primary",
                              width="stretch", on_click=tap, args=(r if mark == CHANGED else k,))
                st.button("Remove", key=f"bc_drop_{k}", icon=":material/close:", width="stretch", on_click=_drop, args=(k,))
    st.caption("One pick per match: another one takes its place. The box also offers the picks of the matches listed above. Prices "
               "here are the app's stored reference prices.")
    slip.link(slip.BUILDER, "Open the Accumulator Builder", ":material/playlist_add_check:")
    return called, len(marks)


# ---------------------------------------------------------------- 2. the bookmaker and the check
def _check(picks: dict[str, str], marked: int, pool: pd.DataFrame, now_print: str, bookmaker: str) -> None:
    units, used, n = W.lookups(picks, pool, bookmaker, DESK.memory, NOW), _used(), len(picks)
    last, done = L.latest(RECORDS, now_print), st.session_state.get(PREPARED)
    checked = bool(done and done["print"] == now_print and done.get("picks") == picks and done["done"] and done["done"].review)
    blocked = last is not None and last.status in L.BLOCKING
    if blocked:
        st.error("These picks are blocked: an earlier paid request for them has no known outcome. Look it up under \"Your "
                 "codes\" below. No new request is sent until that is settled.", icon=":material/block:")
    _enough(units, used, n if n > slip.LONG and not checked else 0)
    if st.button("Check selections", key="bc_check", type="primary", icon=":material/fact_check:",
                 disabled=not picks or bool(marked) or blocked):
        try:
            with st.spinner("Finding every pick at the bookmaker..."):
                done = DESK.prepare(picks, pool, bookmaker)
            st.session_state[PREPARED] = {"print": now_print, "picks": picks, "bookmaker": bookmaker, "done": done, "error": ""}
        except C.ApiError as exc:
            st.session_state[PREPARED] = {"print": now_print, "picks": picks, "bookmaker": bookmaker, "done": None, "error": str(exc),
                                          "more": _more(exc)}
        st.rerun()                                           # what the check has used is said above it as well
    st.caption("Choose at least one pick first." if not picks else
               f"First decide about the {f'{marked} marked picks' if marked > 1 else 'marked pick'} above." if marked else
               f"Checking makes no code. It uses about {units} of the provider's data lookups, and a few more if its lists are long: "
               "free up to your plan's limit. Only the Developer and Scale plans charge 1 credit per 50. "
               + (f"With {n} picks a check can take a minute, and the code itself needs about {n} more lookups. " if n > slip.LONG else "")
               + (f"About {used:,} used today. " if used else "") +
               "[See what you have left](#credits-and-lookups)")


def _enough(units: int, used: int, then: int) -> None:
    """A warning if today's lookups are used up, or most likely will be with the next check, which needs so many ``units``, or with the code
    of a long slip, which needs ``then`` more (0: nothing is said about it). It stops nothing: the app only counts what it has asked for
    itself. The limit is known if the owner has asked for what is left on this visit."""
    told = st.session_state.get(TOLD, {}).get("told")
    a_day = told.terms.a_day if told and told.terms else None
    if at := DESK.memory.refused(NOW):
        st.warning(f"Manage Bet Codes said at {at.astimezone(A.GH):%H:%M} that today's lookups are used up. New ones most likely come at "
                   "midnight, Ghana time.", icon=":material/hourglass_empty:")
    elif a_day and units > (left := max(a_day - used, 0)):
        st.warning(f"This check needs about {units} lookup{'s' if units > 1 else ''}, but only about {left:,} of today's {a_day:,} are "
                   "left. It will most likely be refused. Take fewer picks, or try again tomorrow.", icon=":material/data_usage:")
    elif a_day and then and units + then > left:
        st.warning(f"Today's lookups reach for this check, but most likely not for the code: that needs about {then} more, because the odds "
                   f"are checked again first, and about {left:,} of today's {a_day:,} are left now. Take fewer picks, or try again tomorrow.",
                   icon=":material/data_usage:")


def _problems(problems, rows) -> None:
    more = sum(getattr(p, "again", False) for p in problems)  # nothing is wrong with these: the next check goes on with them
    n, them = len(problems) - more, "them" if more > 1 else "it"
    if n:
        st.error(f"No code can be made yet: {n} pick{'s' if n > 1 else ''} did not pass. Remove {'them' if n > 1 else 'it'} above and "
                 "check again." + (f" {more} more {'are' if more > 1 else 'is'} not finished: the next check goes on with {them}." if more else ""),
                 icon=":material/block:")
    else:
        st.info(f"The check is not finished: {more} pick{'s are' if more > 1 else ' is'} left. Wait a minute, then tap \"Check selections\" "
                f"again: the app goes on with {them}.", icon=":material/hourglass_empty:")
    with glass.panel("bc_problems"):
        for p in problems:
            facts = getattr(p, "facts", "")                   # a result from before an update of the app has none
            below = f'<div class="edge-meta">{_e(facts)}</div>' if facts else ""
            st.html(f'<div class="edge-leg"><div class="edge-leg-pick">{_e(p.title)}</div>'
                    f'<div class="edge-leg-game">{_e(p.message)}</div>{below}</div>')
        _facts(rows)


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
            f'<span class="edge-chip gold">{_e(f"{r.combined_odds:,}")}</span></div>'
            f'<div class="edge-live">{"".join(_line_html(x) for x in r.lines)}</div></div>')
    st.caption(f"Combined odds {r.combined_odds:,}: the prices above multiplied by the app. This check is good until "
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
            _reload("error", str(exc), *_more(exc))
        st.session_state.pop(PREPARED, None)            # a review is good for one request
        st.session_state[LAST] = done
        st.session_state.setdefault(PRICES, {})[done.booking, done.attempt] = {x.leg.key: str(x.odds) for x in r.lines}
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
        _records.clear()                                     # the booking may have got a warning all the same
        _failed(str(exc), *_more(exc))
        return
    if after.status in L.BLOCKING:
        _reload("warning", f"{said} These picks stay blocked.", *_more(said))
    _reload("info", said)


@st.cache_data(ttl=600, max_entries=2, show_spinner=False)
def _words(pool: pd.DataFrame) -> dict[str, list[tuple]]:
    return W.words(pool)


def _go_on(a: L.Record, ref: str, name: str, named: dict, newest: bool) -> None:
    """What the owner can do with a finished code: open it, save its slip in My Slips to follow it live, or send it to somebody. If there is
    a doubt about the code, only the first: that is how to compare it. For 1xBet no address is known that opens a code."""
    sound, sporty = W.sound(a), a.bookmaker == W.SPORTYBET and W.usual(a.code)
    legs, odds = W.again(a, named, NOW) if sound and sporty else (), a.total_odds or a.odds
    with st.container(horizontal=True, key=f"bc_next_{ref}"):
        if sporty:
            slip.open_code(a.code, type="primary" if sound and newest else "secondary")
        if legs and st.button("Save in My Slips", key=f"bc_save_{ref}", icon=":material/scoreboard:", width="stretch"):
            prices = st.session_state.get(PRICES, {}).get((a.booking, a.attempt), {})      # of an earlier visit only the total is known
            st.session_state[slip.NEW_CODE] = {"code": a.code, "legs": legs, "odds": odds, "prices": prices}
            st.switch_page(slip.SPORTYBET)
        if sound:
            slip.send(share.code(name, a.code, a.picks, _figure(odds), slip.address(a.code) if sporty else ""), width="stretch")
    if sporty and newest:
        st.caption("If the betslip stays empty, paste the code there."
                   + (" A slip in My Slips can be followed live, and you get a phone message when it is settled." if legs else
                      " This slip can't be saved in My Slips any more: a match has started, or a pick is off the app's list."
                      if sound and named else ""))
    if not sound:
        st.caption("Only a verified code without a warning can be sent or saved from here.")


def _figure(odds: str) -> str:
    """Combined odds of the record with commas, as a long slip has them. What is no plain number stays as it is written."""
    return f"{Decimal(odds):,}" if re.fullmatch(r"[0-9]{4,20}(\.[0-9]{1,3})?", odds) else odds


def _record(a: L.Record, named: dict, newest: bool) -> None:
    ref = hashlib.sha256(f"{a.booking}{a.attempt}".encode()).hexdigest()[:10]
    name, status = W.BOOKMAKERS.get(a.bookmaker, a.bookmaker), W.shown_status(a, NOW)
    color, label = VERIFIED[a.verified] if status == L.CREATED else STATE[status]
    lines = [_e(x) for x in a.picks]
    rest = len(lines) - slip.LONG
    with glass.panel(f"bc_attempt_{ref}"):
        st.html(f'<div class="edge-card-head"><div><div class="edge-teams">{_e(name)}</div><div class="edge-meta">'
                f'{len(a.picks)} pick{"s" if len(a.picks) > 1 else ""} · {_e(kickoff_gh(pd.Timestamp(a.at)))} (Ghana time)</div></div>'
                f'<span class="edge-chip {color}">{_e(label)}</span></div>'
                f'<div class="edge-meta">{"<br>".join(lines[:slip.LONG])}</div>')
        if rest > 0:
            with st.expander(f"The other {rest} picks" if rest > 1 else "The other pick"):
                st.html(f'<div class="edge-meta">{"<br>".join(lines[slip.LONG:])}</div>')
        if status == L.CREATED:
            st.code(a.code, language=None)
            _go_on(a, ref, name, named, newest)
            glass.stat_cards([("Combined odds", _figure(a.total_odds), "from the provider"), ("Odds you confirmed", _figure(a.odds)),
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


def _history(pool: pd.DataFrame) -> None:
    """Every open request and the last ten, from the record. An outcome that could not be saved is shown from this visit."""
    rows, last = list(RECORDS), st.session_state.get(LAST)
    if last is not None:
        rows = [last if (x.booking, x.attempt, x.nonce) == (last.booking, last.attempt, last.nonce)
                and x.status == L.SENDING else x for x in rows]
    rows = [x for i, x in enumerate(rows) if i < 10 or x.status in L.BLOCKING]
    if rows:
        st.subheader("Your codes")
        newest = next((x for x in rows if x.status == L.CREATED), None)
        named = _words(pool) if len(pool) and any(x.bookmaker == W.SPORTYBET and W.sound(x) for x in rows) else {}
        for a in rows:
            _record(a, named, a is newest)


def page() -> None:
    kind, text, *more = st.session_state.pop(NOTICE, ("", ""))
    with st.container():                                      # always there, so that the list of matches below keeps its place
        if text and kind == "error":
            _failed(text, *more)
        elif text:
            {"warning": st.warning, "success": st.success}.get(kind, st.info)(text)
            _facts(more[1] if more else ())
    _usage()
    try:
        pool = V.acc_pool(V.key(), V.POOL_DAYS)              # the one cached pool of every page that shows selections
        pool = V.with_picked(V.key(), pool, [*slip.legs(), *_kept()["picks"]])
    except Exception as exc:  # noqa: BLE001 - earlier codes are still shown
        st.error(f"The accumulator pool can't be read right now ({type(exc).__name__}).", icon=":material/error:")
        pool = pd.DataFrame(columns=A.COLS)
    if pool.empty:
        st.info("The accumulator pool has no upcoming picks right now.", icon=":material/event_busy:")
        if n := len(_kept()["picks"]):
            st.caption(f"The {n} picks you chose are kept." if n > 1 else "The pick you chose is kept.")
    else:
        picks, marked = _choose(pool)
        st.subheader("2. Bookmaker")
        bookmaker = st.segmented_control("Bookmaker", list(W.BOOKMAKERS), default=next(iter(W.BOOKMAKERS)), key=BOOKMAKER,
                                         format_func=W.BOOKMAKERS.get, required=True, label_visibility="collapsed",
                                         persist_state="session")
        name = W.BOOKMAKERS[bookmaker]
        st.caption(f"A first {name} code made here loaded in the Ghana app on {SEEN[bookmaker]}. Still compare every pick and price before "
                   "you use one." if bookmaker in SEEN else
                   f"The provider lists {name}, but nobody has confirmed here yet that its codes load in the Ghana app. Test the first "
                   "code there before you rely on it.")
        if len(picks) > slip.LONG:
            tried = any(a.status == L.CREATED and a.bookmaker == bookmaker and len(a.picks) > slip.LONG for a in RECORDS)
            st.caption(("" if tried else f"No code with more than {slip.LONG} picks has been tried here yet. ")
                       + f"Count the picks in the {name} app before you bet.")
        side = dict(zip(pool["key"], pool["side"], strict=True))
        now_print = W.fingerprint(bookmaker, ((k, side.get(k, "")) for k in picks))
        _check(picks, marked, pool, now_print, bookmaker)
        kept = st.session_state.get(PREPARED)
        if kept and (was := kept.get("bookmaker", W.ONEXBET)) != bookmaker:                    # there was no other when it didn't say
            st.info(f"Your last check was for {W.BOOKMAKERS[was]}. Check the selections again for {W.BOOKMAKERS[bookmaker]}.",
                    icon=":material/sync:")
        elif kept and (marked or kept["print"] != now_print or kept.get("picks") != picks):    # also if only a kick-off has changed
            st.info("Your picks have changed since the last check. Check the selections again.", icon=":material/sync:")
        elif kept and kept["error"]:
            _failed(kept["error"], *kept.get("more", ()))
        elif kept and kept["done"].problems:
            _problems(kept["done"].problems, _more(kept["done"])[1])
        elif kept and (review := kept["done"].review):
            _show_review(review)
            _facts(_more(kept["done"])[1])                   # only if a part of the API key was left out
            _confirm(review, now_print)
    _history(pool)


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
