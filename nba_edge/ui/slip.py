"""The legs picked for the next accumulator, shared by every page that shows or changes them.

They are the keys of the shared pool (``accumulator.pool``) in ``st.session_state["acc_legs"]``, which is also the key of
the Accumulator Builder's own list. ``keep()``, called once per run by ``streamlit_app.py``, carries them from page to page
(Streamlit forgets a widget's value on a page that does not draw the widget) and leaves them on this device in one small
cookie, so closing the app does not lose them: only their keys and kick-off times, for a month at most (as far ahead as
the Builder looks), no leg whose game has started, and not more than a browser takes (``ROOM``). ``booking_bar()`` leads from the picked legs to a booking code on
every page, and ``open_code()`` and ``send()`` from a finished slip to SportyBet and to WhatsApp. Nothing here predicts, saves
an accumulator, asks for a code or bets.
"""

from __future__ import annotations

import os
import re
import time
from collections.abc import Callable, Iterable

import pandas as pd
import streamlit as st
from streamlit.errors import StreamlitPageNotFoundError

from nba_edge import code_markets as B
from nba_edge import more_football as F
from nba_edge import mixed_slip as M
from nba_edge import share
from nba_edge import sportybet_names as N
from nba_edge.leagues import LEAGUES

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
KEY = "acc_legs"
MAX_LEGS = 50                         # as many as one booking code can have at the provider (``booking.workflow.MAX_LEGS``)
LONG = 20                             # more legs than this is a long slip: a page shows so many of them at first
LOWEST = 0.50                         # no leg below this chance is offered anywhere: the lowest the Builder can be set to
BUILDER, SPORTYBET, LIVE = "app_pages/accumulator.py", "app_pages/mixed_slip.py", "app_pages/live_slips.py"
BOOKING, CHECK = "app_pages/booking_codes.py", "app_pages/slip_check.py"
CODES = ("Soccer", "NBA", "NCAAB")    # the pool's sports that booking codes cover, as ``booking.workflow.PROVIDER_SPORT`` has them
NO_CODES = {"NFL": "the NFL", "NHL": "the NHL", "Tennis": "tennis"}      # and what to call the others in a sentence
LISTED_DAYS = 7                       # how far ahead SportyBet's list goes, as ``booking.workflow.AHEAD`` has it
STARTS = "edge_leg_starts"            # {key: kick-off, in minutes since 1970} of the legs picked on this visit
NEW_CODE = "edge_new_code"            # the slip of a code that Booking Codes has left for My Slips to save, after a tap there
COOKIE, COOKIE_DAYS = "edge_legs", 31
ROOM = 3000                           # signs of the legs in it: a browser refuses a cookie of more than about 4,096 and would keep the old one
_READ = "edge_legs_read"              # this visit has already read the cookie
_UNDO = "edge_legs_undo"              # the last ``put_all`` tap: (the picks it was for, the legs before it, the legs after)
_LEG = re.compile(r"([A-Za-z0-9._-]+(?::[A-Za-z0-9._-]+)+)@(\d{1,9})")      # one leg in the cookie, and nothing else


def legs() -> list[str]:
    return list(st.session_state.get(KEY) or [])


def remember(starts: Iterable[tuple]) -> None:
    """Keep the kick-off times of legs, given as (key, start) pairs."""
    known = dict(st.session_state.get(STARTS) or {})
    for key, start in starts:
        t = pd.to_datetime(start, utc=True, errors="coerce")
        if pd.notna(t):
            known[key] = int(t.timestamp() // 60)
    st.session_state[STARTS] = known


def toggle(key: str, start=None) -> None:
    """Add the leg, or take it out again if it is picked. More than ``MAX_LEGS`` are never added."""
    now = legs()
    if key in now:
        st.session_state[KEY] = [k for k in now if k != key]
    elif len(now) < MAX_LEGS:
        st.session_state[KEY] = [*now, key]
        remember([(key, start)])


def clear() -> None:
    st.session_state[KEY] = []


def waiting() -> list[str]:
    """The picked legs without those whose game has started (as far as their kick-off is known)."""
    starts, now = st.session_state.get(STARTS) or {}, time.time() / 60
    return [k for k in legs() if starts.get(k, now + 1) > now]


# ---------------------------------------------------------------- from the picked legs to a booking code
def sport(key: str) -> str | None:
    """The sport of a leg as the pool calls it, from the key alone: it begins with the league. None if the app has no such league."""
    league = key.partition(":")[0]
    if league == "nba":
        return "NBA"
    has = LEAGUES.get(league, {})
    return "Soccer" if has.get("three_way") else has.get("sport") or has.get("short")


def bookable(keys: Iterable[str]) -> list[str]:
    """Those of these legs whose sport has booking codes. Whether the bookmaker has the match is only known after the check. Of the other
    football markets only those have codes whose name at the provider is known (``code_markets``). None is guessed."""
    return [k for k in keys if sport(k) in CODES and not no_code(k.rpartition(":")[2])]


def no_code(side) -> str | None:
    """Why this pick of the other football markets can't be in a booking code. None if it can, and for every other pick."""
    return B.why_not(side) if F.known(side) else None


def no_codes(sports: Iterable[str]) -> str:
    """"No booking codes for the NHL and tennis yet.", for those of these sports that have none. Empty if all of them have."""
    names = [NO_CODES.get(x, x) for x in sorted({str(x) for x in sports} - set(CODES))]
    return f"No booking codes for {' and '.join(filter(None, [', '.join(names[:-1]), names[-1]]))} yet." if names else ""


NO_CODE_MARKET = "No booking codes for some football markets yet."


def booking_bar(page=None) -> None:
    """The way from the picked legs to a booking code, on every page but Booking Codes itself: how many of them can be in one. It is
    only a link. The password, the check at the bookmaker, the cost and the owner's confirmation all stay on that page."""
    mine = waiting()
    n = len(bookable(mine))
    with st.container(key="edge_book"):       # always there, so that nothing on the page moves
        if n and getattr(page, "url_path", None) != "booking_codes":
            picks = f"{n} pick{'s' if n > 1 else ''}" if n == len(mine) else f"{n} of {len(mine)} picks"
            link(BOOKING, f"**{picks}** · Get a booking code", ":material/confirmation_number:", help="")     # no tooltip on a tap


# ---------------------------------------------------------------- from a finished slip to SportyBet and to WhatsApp
def address(code: str) -> str:
    """SportyBet Ghana's own address for this booking code, or an empty text if it can't be one."""
    try:
        return M.booking_code_link(code)
    except ValueError:
        return ""


def open_code(code: str, **kw) -> None:
    """The button that opens SportyBet Ghana with the slip of this booking code. It is only an address, which the user's own device
    opens: the app places nothing, and does not know what SportyBet does with it."""
    if where := address(code):
        st.link_button("Open on SportyBet", where, icon=":material/open_in_new:", width="stretch", **kw)


def send(text: str, **kw) -> None:
    """The button that opens WhatsApp with this message ready to be sent. The app itself sends nothing (see ``nba_edge.share``)."""
    st.link_button("WhatsApp", share.whatsapp(text), icon=":material/send:", **kw)


# ---------------------------------------------------------------- one leg per match, and the button to add one
def blocker(pool: pd.DataFrame) -> Callable[[dict], bool]:
    """A test for the rows of ``pool`` (indexed by key): does a picked leg from the same match rule this one out? One
    leg per match, except full-time football legs, which the score model can combine."""
    from nba_edge.linked_legs import can_link
    picked = legs()
    rows = pool[pool.index.isin(picked)].to_dict("records")
    used = {r["match_key"] for r in rows}
    alone = {r["match_key"] for r in rows if not can_link(r.get("sport"), r.get("side"))}

    def blocked(r: dict) -> bool:
        return r["key"] not in picked and r["match_key"] in used and (
            r["match_key"] in alone or not can_link(r.get("sport"), r.get("side")))
    return blocked


def button(r: dict, key: str, blocked: bool = False, name: bool = False) -> None:
    """Add this selection to the picked legs, or take it out again with a second tap. ``name=True``: the button fills the
    width and says what it adds in SportyBet's words, or why it can't."""
    picked = legs()
    on = r["key"] in picked
    label = "Added" if on else "Add"
    if name:
        label = "You have a leg from this game" if blocked else f"{label}: {N.row(r)['market']}"
    st.button(label, key=key, on_click=toggle, args=(r["key"], r.get("t")),
              icon=":material/check:" if on else ":material/add:", type="primary" if on else "secondary",
              disabled=blocked or (not on and len(picked) >= MAX_LEGS), width="stretch" if name else "content",
              help="One leg per match for this market" if blocked else None)


def nba(game_id, p_home) -> list[tuple[str, str]]:
    """The winner that a card with this home-win chance shows for an NBA game, as ``card_list`` takes it."""
    return [] if pd.isna(p_home) else [(f"nba:{game_id}:pick", "home" if p_home >= 0.5 else "away")]


def winner(r: dict) -> list[tuple[str, str]]:
    """The pick of a stored NBA or football prediction (a row of ``terminal.predictions``, as ``glass.prediction_card_html`` shows
    it), as ``card_list`` takes it. A finished game has none."""
    if r["status"] == "settled":
        return []
    if r["sport"] == "NBA":           # an upcoming game's card shows the combined chance when there is one
        return nba(r["game_id"], r["p_home"] if pd.isna(r["combined_p_home"]) else r["combined_p_home"])
    known = [s for s in ("home", "draw", "away") if pd.notna(r[f"p_{s}"])]
    return [(f"{r['league']}:{r['game_id']}:{side}", side) for side in sorted(known, key=lambda s: -r[f"p_{s}"])[:1]]


def spot(picks: list[tuple[str, str]], name: str) -> tuple:
    """Room for the Add buttons of one card that a page draws itself: a list of these goes to ``add_buttons``."""
    return picks, name, st.container(horizontal=True)


def _more(place: str, shown: int) -> None:
    st.session_state[f"{place}_shown"] = shown


def card_list(rows: pd.DataFrame, html: Callable[[dict], str], picks: Callable[[dict], list[tuple[str, str]]], place: str,
              first: int = 8, draw: Callable[[str], object] | None = None) -> list:
    """Draw a card (``html``) per row, the ``first`` ones and more on request, with room for Add buttons under each.
    ``picks`` gives the pool key and the side of each pick the card shows. Pass the result to ``add_buttons``."""
    room, shown = [], st.session_state.get(f"{place}_shown", first)
    with st.container(key=f"edge_grid_{place}"):
        for i, r in enumerate(rows.head(shown).to_dict("records")):
            with st.container(key=f"edge_pick_{place}_{i}"):
                (draw or st.html)(html(r))
                room.append(spot(picks(r), f"{place}_add_{i}"))
    if len(rows) > shown:
        st.button(f"Show more ({len(rows) - shown:,} left)", key=f"{place}_more", on_click=_more,
                  args=(place, shown + 2 * first), icon=":material/expand_more:")
    return room


def add_buttons(room: list, get_pool: Callable[[], pd.DataFrame], missing: str = "", say_low: bool = True) -> None:
    """The Add buttons of ``card_list``, drawn last because the pool can take a few seconds. A pick gets one only if the
    pool has exactly that pick, at ``LOWEST`` or more. If the pool has another side or line for the game, or (unless not
    ``say_low``) a lower chance, a short note says so; a game that has started (or is too far away) has neither, or the note
    ``missing``. A pick of a sport without booking codes says that once it is picked."""
    if not any(picks for picks, *_ in room):
        return
    try:
        pool = F.with_picked(get_pool(), legs()).set_index("key", drop=False)
    except Exception as exc:  # noqa: BLE001 - the cards themselves are already there
        st.caption(f"The Add buttons could not be shown ({type(exc).__name__}: {exc}).")
        return
    blocked, asked = blocker(pool), {key for picks, *_ in room for key, _ in picks}
    rows = {r["key"]: r for r in pool[pool.index.isin(asked)].to_dict("records")}
    for picks, name, place in room:
        for i, (key, side) in enumerate(picks):
            if (r := rows.get(key)) is None:
                if missing:
                    place.caption(missing)
                continue
            with place:
                if r["side"] != side:         # such as an NBA card with the combined chance: the Builder has the model's
                    st.caption(f"The Builder has {N.row(r)['market']} for this game, so no Add button.")
                elif not r["prob"] >= LOWEST:
                    if say_low:
                        st.caption(f"Under {LOWEST:.0%} in the Builder, so no Add button.")
                else:
                    button(r, f"{name}_{i}", blocked(r), name=True)
                    if key in legs() and (none := no_codes([r["sport"]])):
                        st.caption(none)


# ---------------------------------------------------------------- a whole list of picks with one tap
def fitting(rows: pd.DataFrame, pool: pd.DataFrame, have: list[str]) -> tuple[list[tuple], dict[str, list[str]]]:
    """Which picks can join the legs ``have``, as (key, start) in the order of ``rows``, and the matches of the others by
    the reason why not. The same rules as "Fill my slip": one per match, ``MAX_LEGS`` at most, ``LOWEST`` or more. A pick
    must still be in the ``pool`` (indexed by key), and its game must not have started."""
    used, fit, out = set(pool.loc[have, "match_key"]), [], {}
    names = N.rows(rows)["match"] if len(rows) else []
    for r, match in zip(rows.to_dict("records"), names):
        if r["key"] in have:
            continue
        if r["key"] not in pool.index or not pd.Timestamp(r["t"]) > pd.Timestamp.now(tz="UTC"):
            why = "the game has started or is off the list"
        elif not pool.at[r["key"], "prob"] >= LOWEST:
            why = f"its chance is under {LOWEST:.0%}"
        elif r["match_key"] in used:
            why = "only one pick per match is added"
        elif len(have) + len(fit) >= MAX_LEGS:
            why = f"the Builder takes {MAX_LEGS} legs at most"
        else:
            used.add(r["match_key"])
            fit.append((r["key"], r["t"]))
            continue
        out.setdefault(why, []).append(match)
    return fit, out


def _put(new: list[tuple], stay: list[str], asked: tuple) -> None:
    """Make ``stay`` and the ``new`` legs, given as (key, start) pairs, the picked ones."""
    new = [(k, t) for k, t in new if pd.Timestamp(t) > pd.Timestamp.now(tz="UTC")]     # the page may have been open for hours
    s, before = st.session_state, legs()
    s[KEY] = [*stay, *(k for k, _ in new)]
    s[_UNDO] = (asked, before, s[KEY])
    remember(new)


def _undo() -> None:
    st.session_state[KEY] = st.session_state.pop(_UNDO)[1]


def put_all(rows: pd.DataFrame, get_pool: Callable[[], pd.DataFrame], place: str) -> None:
    """One button that adds all these picks (rows of the pool, the best first) to the picked legs, and what became of
    them: how many are in the Builder now, and why the others can't be. Legs picked before stay unless the user chooses
    "Use only these". The last tap can be undone. Nothing is saved."""
    try:
        pool = F.with_picked(get_pool(), legs()).set_index("key", drop=False)      # picked ones from outside the pool stay picked
    except Exception as exc:  # noqa: BLE001 - the picks themselves are already there
        st.caption(f"The button for the Builder could not be shown ({type(exc).__name__}: {exc}).")
        return
    asked, have = tuple(rows["key"]), [k for k in legs() if k in pool.index]
    inside, others = [k for k in asked if k in have], [k for k in have if k not in asked]
    (fit, out), (only, _) = fitting(rows, pool, have), fitting(rows, pool, [])
    before = f"{len(others)} {'leg' if len(others) == 1 else 'legs'}"

    def these(n: int) -> str:
        return "this pick" if len(asked) == 1 else f"these {n} picks" if n == len(asked) else f"{n} of these {len(asked)} picks"

    with st.container(key=f"{place}_put"):
        if inside:
            said = these(len(inside))
            st.success(f"{said[0].upper()}{said[1:]} {'is' if len(inside) == 1 else 'are'} in the Builder"
                       + (f", with {before} from before." if others else "."), icon=":material/check_circle:")
        elif others and (fit or only):
            st.caption(f"The Builder has {before} from before. \"Use only\" takes {'it' if len(others) == 1 else 'them'} out.")
        with st.container(horizontal=True, vertical_alignment="center"):
            if fit:
                label = (f"Add {len(fit)} more" if inside else f"Add {these(len(fit))} to my {before}" if others else
                         f"Put {these(len(fit))} in the Builder")
                st.button(label, key=f"{place}_put_add", on_click=_put, args=(fit, have, asked), type="primary",
                          icon=":material/playlist_add:")
            if inside and st.button("Open the Builder", key=f"{place}_put_open", icon=":material/playlist_add_check:",
                                    type="secondary" if fit else "primary"):
                st.switch_page(BUILDER)
            last = st.session_state.get(_UNDO)
            if last and last[0] == asked and last[2] == legs():
                st.button("Undo", key=f"{place}_put_undo", on_click=_undo, icon=":material/undo:")
            elif others and only:
                st.button(f"Use only {these(len(only))}", key=f"{place}_put_only", on_click=_put, args=(only, [], asked),
                          icon=":material/swap_horiz:")
        for why, matches in out.items():
            named = list(dict.fromkeys(matches))
            st.caption(f"Left out, because {why}: {', '.join(named) if len(named) <= 3 else f'{len(matches)} picks'}.")
        if fit or only:
            st.caption("This does not save anything. In the Builder you can change the legs and save them.")


# ---------------------------------------------------------------- from page to page, and until the next visit
def _on_device() -> str | None:
    return st.context.cookies.get(COOKIE)     # None without a browser (tests, bare mode)


def _fits() -> list[str]:
    """"key@minutes" of every leg still to start (0: start unknown), in the order they were picked, as far as there is ``ROOM``."""
    starts, out, size = st.session_state.get(STARTS) or {}, [], 0
    for k in waiting():
        if _LEG.fullmatch(x := f"{k}@{starts.get(k, 0)}"):
            size += len(x) + bool(out)
            if size > ROOM:
                break
            out.append(x)
    return out


def _cookie() -> str:
    """The cookie's value: the legs that fit, joined by "~"."""
    return "~".join(_fits())


def left_behind() -> int:
    """How many of the picked legs this device can't keep until the next visit."""
    return len(waiting()) - len(_fits())


def _read(value) -> dict[str, int]:
    """{key: minutes} of a cookie's legs that have not started, in the order they were picked."""
    found = [m for x in str(value or "").split("~")[:MAX_LEGS] if (m := _LEG.fullmatch(x))]
    return {m[1]: int(m[2]) for m in found if int(m[2]) == 0 or int(m[2]) > time.time() / 60}


def keep() -> None:
    """Once per run, before the page: bring back the legs this device had, keep the picked ones on every page, and
    leave them on this device for the next visit."""
    s = st.session_state
    if not s.get(_READ):
        s[_READ] = True
        if KEY not in s and (back := _read(_on_device())):
            s[KEY], s[STARTS] = list(back), {k: m for k, m in back.items() if m}
    if KEY in s:
        s[KEY] = legs()
    value = _cookie()
    with st.container(key="edge_keep"):       # hidden; always there, so that nothing on the page moves
        st.html(f"<script>document.cookie = '{COOKIE}={value}; Max-Age={COOKIE_DAYS * 86400 if value else 0}; "
                "Path=/; SameSite=Lax';</script>", unsafe_allow_javascript=True)


def link(path: str, label: str, icon: str, **kw) -> None:
    """A link to another page of the app, or nothing if this menu does not have that page."""
    try:
        st.page_link(path, label=label, icon=icon, **kw)
    except StreamlitPageNotFoundError:
        pass
