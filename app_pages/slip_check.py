"""Check a Slip: a slip from anywhere, pasted as text, with the app's own chance for each pick; the same picks as one long slip or several
short ones; and what your saved slips lost on. Read-only: nothing here saves a slip, asks a bookmaker or bets, and the pasted text stays in
this visit. The rules are in ``nba_edge.slip_text`` (reading), ``slip_check`` (matches and chances), ``slip_split`` and ``slip_losses``."""

from collections import Counter
from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from nba_edge import access, price_check, slip_check, slip_live, slip_losses, slip_split, slip_text
from nba_edge import sportybet_names as N
from nba_edge.ui import cards, fresh, slip
from nba_edge.ui import terminal_view as V

access.require("internal_pages")
# Streamlit Cloud keeps old modules after an update: load changed files, each before the one that uses it
T, C = fresh.reloaded(slip_text), fresh.reloaded(price_check)
K, W, L = fresh.reloaded(slip_check), fresh.reloaded(slip_split), fresh.reloaded(slip_losses)

TEXT, KEPT, VIEW = "sc_text", "sc_slip", "sc_view"        # the box, the text that was checked last, the part of the page
CHECK, SPLIT, LOSSES = "Check a slip", "Long or short", "Lost slips"
SAFER, AS_IS = "Safer version", "As on the slip"
TOP = 6                                 # so many competitions are shown at once
NOW = datetime.now(UTC)
EXAMPLE = "Arsenal vs Everton - Over 1.5\nBarcelona vs Getafe - Barcelona or draw - 1.20\nLakers vs Knicks - Lakers to win"


# ---------------------------------------------------------------- what the app knows
def _pool() -> pd.DataFrame:
    return V.acc_pool(V.key(), V.POOL_DAYS)


@st.cache_resource(ttl=600, max_entries=1, show_spinner="Reading the matches...")
def _fixtures(db: str):
    return K.Fixtures(K.games(datetime.now(UTC)), K.names())


@st.cache_resource(ttl=600, max_entries=1, show_spinner="Reading the chances...")
def _numbers(db: str):
    now, hours = datetime.now(UTC), V.POOL_DAYS * 24
    return K.Numbers.of(_pool(), C.football_games(now, hours), C.nba_games(now, hours))


@st.cache_data(ttl=3600, show_spinner=False)
def _grid(match_key: str):
    from nba_edge.linked_legs import GridSource
    return GridSource()(match_key)


@st.cache_data(ttl=60, show_spinner="Reading your saved slips...")
def _saved(db: str) -> tuple[list[dict], list[str]]:
    return slip_live.saved()


def _report(text: str):
    return K.check(text, _fixtures(V.key()), _numbers(V.key()), NOW, K.halftimes())


def _n(count: int, what: str, many: str = "") -> str:
    return f"{count} {what if count == 1 else many or what + 's'}"


# ---------------------------------------------------------------- a slip from anywhere
def _take() -> None:
    st.session_state[KEPT] = st.session_state.get(TEXT) or ""


def _clear() -> None:
    st.session_state[TEXT] = st.session_state[KEPT] = ""


def check() -> None:
    s = st.session_state
    st.caption("Copy a slip from SportGPT, WhatsApp, a website or a friend and paste it here. You see the app's own chance for every pick "
               "and which ones are weak. Your text is not saved or sent anywhere.")
    s.setdefault(TEXT, s.get(KEPT, ""))                    # back from another page: the slip is still there
    with st.form("sc_form"):
        st.text_area("Your slip", key=TEXT, height=190, placeholder=EXAMPLE)      # no limit here: Streamlit ignores what is longer
        with st.container(horizontal=True):
            st.form_submit_button("Check this slip", on_click=_take, type="primary", icon=":material/fact_check:")
            st.form_submit_button("Clear", on_click=_clear, icon=":material/close:")
    if not (text := s.get(KEPT, "")).strip():
        return
    report = _report(text)
    if not report.legs:
        _nothing(report.slip)
        return
    total = K.total(report, _grid)
    _headline(report, total)
    _legs(report)
    _into_builder(report, total)
    if report.slip.rest:
        with st.expander(f"{_n(len(report.slip.rest), 'line')} of your text not used", icon=":material/subject:"):
            st.text("\n".join(report.slip.rest))
    with st.expander("Where the chances come from", icon=":material/info:"):
        st.markdown(
            "- **App** is the app's own chance, the same as on every other page. Under 2.5 is what is left of Over 2.5.\n"
            "- **Bookmakers** is what other bookmakers' stored odds stand for once their margin is out. It is shown where the app has no "
            "chance of its own.\n- A pick without a number is one that the app can't judge. It never takes another bet instead.\n"
            f"- Weak is under {K.WEAK:.0%}, risky is under {K.USUAL:.0%}. Fair odds are 1 divided by the chance: a pick is worth its price "
            "only if it pays more.\n- The chances of different matches are multiplied, as if none had to do with another.")


def _nothing(read) -> None:
    if read.code:
        st.info(f"That is the booking code {read.code}. The app can't look into a code. Open it on SportyBet, copy the picks as text and "
                "paste them here.", icon=":material/confirmation_number:")
        slip.open_code(read.code, key="sc_code")
        return
    st.warning(f"No pick was found in {'the first part of this very long text' if read.cut else 'this text'}. Write each match with its "
               "pick, such as \"Arsenal vs Everton - Over 1.5\".", icon=":material/search_off:")


def _headline(report, total) -> None:
    legs = report.legs
    with st.container(horizontal=True, key="sc_total"):
        st.metric("Picks", len(legs), border=True)
        if total.prob is not None:
            st.metric("All of them win", cards.share(total.prob), border=True, help="The chances of the picks multiplied.")
        elif total.at_most is not None:
            st.metric("All of them win", f"at most {cards.share(total.at_most)}", border=True,
                      help="From the picks that have a number. Every other pick can only make it less.")
        if total.odds:
            st.metric("Your slip pays", f"{total.odds:,.2f}", border=True)
        if total.fair and total.fair < 100_000:
            st.metric("Fair odds", f"{total.fair:,.2f}", border=True, help="The odds at which such a slip would just pay for itself.")
    said = []
    if any(x.state == K.LOST for x in legs):
        said.append("**This slip is lost:** at least one of its picks has lost.")
    elif total.prob is None:
        said.append(total.why)
    words = {"weak": "weak", "doubtful": "risky", "good": "good", K.WON: "won", K.LOST: "lost", K.STARTED: "started"}
    found = Counter(words.get(x.level or x.state, "without a number") for x in legs)
    said.append(", ".join(f"{found[w]} {w}" for w in (*words.values(), "without a number") if found[w]) + ".")
    if total.weakest is not None:
        x = legs[total.weakest]
        rest = f" Without it, the others all win {cards.share(total.without)} of the time." if total.without else ""
        said.append(f"The weakest pick is **{K.words(x.side, x.game)}** ({x.game.match}) with {x.prob:.0%}.{rest}")
    if total.prob and total.odds and all(x.state == K.OPEN for x in legs):
        said.append(_average(total.prob * total.odds))
    st.markdown("  \n".join(said))
    if report.other_side:
        st.warning(f"Your text has \"{report.other_side}\". In team sports the app has men's first teams only, so check that the match "
                   "beside each pick is the one you mean.", icon=":material/warning:")
    if report.slip.cut:
        st.warning(f"Your text is very long, so only its first {'pick was' if len(legs) == 1 else f'{len(legs)} picks were'} read. Check "
                   "the rest on its own.", icon=":material/warning:")


def _average(back: float) -> str:
    if back <= 1:
        return f"On average, 100 on such a slip brings back about {back * 100:.0f}."
    return ("By these chances the slip would pay for itself. That is rarely real: the bookmaker often knows something. Check the matches, "
            "the lines and the team news.")


def _legs(report) -> None:
    blocked = None
    with st.container(border=True, key="sc_legs"):
        for i, x in enumerate(report.legs):
            with st.container(key=f"sc_leg_{i}"):
                st.html(cards.checked_leg(i + 1, x))
                if x.better:
                    if blocked is None:
                        blocked = slip.blocker(_pool().set_index("key", drop=False))
                    slip.button(x.better, f"sc_better_{i}", blocked(x.better), name=True)


def _into_builder(report, total) -> None:
    """The slip, or a safer version of it, in the Builder: only picks that the app has itself."""
    own, safer = K.picks(report), K.safer(report)
    if safer.empty:
        return
    st.subheader("Take it further", anchor=False)
    same, rows = set(own.get("key", ())) == set(safer["key"]), safer
    if len(own) and not same:
        choice = st.segmented_control("Which picks", [SAFER, AS_IS], default=SAFER, key="sc_which", required=True,
                                      label_visibility="collapsed")
        same, rows = choice == AS_IS, own if choice == AS_IS else safer
    if len(rows) == 1:
        chance = f"1 pick with {float(rows['prob'].iloc[0]):.0%}"
    else:                                              # the slip itself can have two picks of one match, the safer version has none
        prob = K.together([x for x in report.legs if x.state == K.OPEN and x.row], _grid)[0] if same else float(rows["prob"].prod())
        chance = f"{len(rows)} picks" + (f" that all win {cards.share(prob)} of the time" if prob else "")
    st.caption(f"The picks of your slip that the app has too: **{chance}**." if same else
               f"The same matches, with the app's stronger pick in place of every weak or risky one: **{chance}**."
               + (f" Your slip: {cards.share(total.prob)}." if total.prob else ""))
    st.html(cards.operator_picks([N.row(r) for r in rows.to_dict(orient="records")]))
    slip.put_all(rows, _pool, "sc")
    if left := len({x.game.key if x.game else i for i, x in enumerate(report.legs)}) - rows["match_key"].nunique():
        st.caption(f"{_n(left, 'match', 'matches')} of your slip can't go into the Builder: the app has no such pick, or it doesn't have "
                   "the match.")


# ---------------------------------------------------------------- one long slip or several short ones
def _picks(source: str) -> tuple[list, int]:
    """(the picks of the checked slip or of the Builder, as ``slip_split`` takes them, and how many of the slip have no chance)."""
    if source == CHECK:
        legs = _report(st.session_state.get(KEPT, "")).legs
        have = [x for x in legs if x.state == K.OPEN and x.prob is not None]
        return [W.Pick(f"{K.words(x.side, x.game)} ({x.game.match})", x.game.key, x.game.sport, (x.row or {}).get("side"), x.prob,
                       x.leg.odds) for x in have], len(legs) - len(have)
    pool = V.with_picked(V.key(), _pool(), slip.legs()).set_index("key", drop=False)
    rows = pool.loc[[k for k in slip.legs() if k in pool.index]].to_dict(orient="records")
    return [W.Pick("{market} ({match})".format(**N.row(r)), r["match_key"], r["sport"], r["side"], float(r["prob"]),
                   None if pd.isna(r["price"]) else float(r["price"])) for r in rows], 0


def split() -> None:
    st.caption("The same picks and the same money, as one long slip or as several short ones. A long slip pays more and wins less.")
    sources = {CHECK: "The slip I checked", SPLIT: "My picks in the Builder"}
    have = [x for x, there in ((CHECK, st.session_state.get(KEPT, "").strip()), (SPLIT, slip.legs())) if there]
    if not have:
        st.info("Check a slip first, or pick some legs in the Accumulator Builder.", icon=":material/call_split:")
        slip.link(slip.BUILDER, "Open the Accumulator Builder", ":material/playlist_add_check:")
        return
    source = have[0]
    if len(have) > 1:
        source = st.segmented_control("Which picks", have, format_func=sources.get, default=source, key="sc_source", required=True,
                                      label_visibility="collapsed")
    mine, unknown = _picks(source)
    units, gone, real = W.group(mine, _grid)
    gone += unknown
    if len(units) < 2:
        st.info("This needs picks from two matches or more, each with a chance. "
                f"{sources[source]}: {_n(sum(u.picks for u in units), 'pick')} with one.", icon=":material/call_split:")
        return
    stake = st.number_input("Money for all slips together (GHS)", min_value=1.0, max_value=100_000.0, value=10.0, step=1.0, key="sc_stake")
    ways = W.ways(units, stake)
    long, best = ways[0], max([w for w in ways[1:] if len(w.slips) < len(units)] or ways[1:], key=lambda w: w.something)
    st.markdown(f"**{long.name}** wins {cards.share(long.something)} of the time and then pays {long.most:,.2f}. With **{best.name}**, at "
                f"least one wins {cards.share(best.something)} of the time. One alone brings back {best.least:,.2f} or more"
                + (f", which can be less than the {stake:,.2f} for all of them." if best.least < stake else "."))
    st.html('<div class="edge-cards">' + "".join(cards.slip_way(w, real) for w in ways) + "</div>")
    if gone:
        st.caption(f"{_n(gone, 'pick')} left out: no chance is known, or the match has started.")
    st.caption("The payouts use the odds of your slip." if real and source == CHECK else
               "The payouts use other bookmakers' stored odds. SportyBet's can be lower." if real else
               "The payouts use fair odds (1 divided by the chance) where no odds are known, so SportyBet pays a little less.")
    with st.expander("Which picks go together", icon=":material/call_split:"):
        name = st.selectbox("Way", [w.name for w in ways[1:]], index=ways[1:].index(best), key="sc_way", label_visibility="collapsed")
        for i, one in enumerate(next(w for w in ways if w.name == name).slips, 1):
            st.markdown(f"**Slip {i}**, {cards.share(W.chance(one))}  \n" + "  \n".join(f"{u.name}, {u.prob:.0%}" for u in one))
        st.caption("The picks are dealt out from the likeliest to the least likely, so that the slips are about equally strong.")


# ---------------------------------------------------------------- what the saved slips lost on
def losses() -> None:
    st.caption("Your saved slips that are over, and which picks lost them. The same picks saved in the Builder and on My Slips count once.")
    slips, errors = _saved(V.key())
    for error in errors:
        st.warning(error, icon=":material/cloud_off:")
    x = L.study(slips)
    if not x.slips:
        if not errors or slips:
            st.info(f"No saved slip is over yet.{f' {x.waiting} still open.' if x.waiting else ''} Save the slips you play, and this fills "
                    "up by itself.", icon=":material/hourglass_empty:")
        return
    with st.container(horizontal=True, key="sc_lost"):
        st.metric("Finished slips", x.slips, border=True)
        st.metric("Lost", x.lost, border=True)
        st.metric("Lost by one pick", x.by_one, border=True, help="Every other pick of the slip won.")
    st.markdown("  \n".join(_lessons(x)))
    st.caption("The bar is the share of these picks that lost. The white line is the share that should have lost by the app's chances.")
    for title, groups in (("By kind of pick", x.markets), ("By competition", x.leagues), ("By the app's chance", x.chances)):
        if not groups:
            continue
        st.subheader(title, anchor=False)
        first = groups if groups is not x.leagues else [g for g in groups if g.broke][:TOP] or groups[:TOP]
        st.html(cards.loss_rows(first))
        if len(groups) > len(first):
            with st.expander(f"The other {_n(len(groups) - len(first), 'competition')}", icon=":material/expand_more:"):
                st.html(cards.loss_rows([g for g in groups if g not in first]))
    if len(x.lengths) > 1:
        st.subheader("By length of the slip", anchor=False)
        st.html(cards.length_rows(x.lengths))
    st.caption(f"Under {L.FEW} picks the app draws no conclusion. The results are the app's own grading; SportyBet's settlement decides.")


def _lessons(x) -> list[str]:
    """What the counts say, in one to four sentences."""
    out = []
    if x.markets and x.markets[0].broke:
        top = x.markets[0]
        out.append(f"**{top.name}** broke the most slips: {top.broke} of {x.lost}" +
                   (f". {_n(top.alone, 'slip')} would have won without such picks." if top.alone else "."))
    out += [f"**{g.name}** lost more often than the app expected: {g.lost} of {g.picks}, {cards.about(g.expected)} expected."
            for g in (*x.markets, *x.leagues) if g.verdict == "worse"]
    long = [(n, won) for name, n, won in x.lengths if name in (L.LENGTHS[2][1], L.LENGTHS[3][1])]
    if (n := sum(n for n, _ in long)) >= 3 and not sum(won for _, won in long):
        out.append(f"None of your {n} slips with {L.LENGTHS[2][0]} picks or more has won.")
    if x.slips < L.FEW:
        out.append(f"With only {_n(x.slips, 'finished slip')} this can still be chance.")
    return out


PARTS = {CHECK: check, SPLIT: split, LOSSES: losses}
if VIEW not in st.session_state:                           # a link from another page can ask for a part
    st.session_state[VIEW] = {"split": SPLIT, "losses": LOSSES}.get(st.query_params.get("part"), CHECK)
st.caption("**Informational only - not betting advice.**")
PARTS[st.segmented_control("Part", list(PARTS), key=VIEW, required=True, label_visibility="collapsed") or CHECK]()
