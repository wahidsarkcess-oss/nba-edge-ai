"""Is this price good? Pick a game and a line, type the odds your bookmaker offers and see good, fair or skip.
Checks the user saves are graded after the game on the "My record" tab (``nba_edge.price_record``)."""

from datetime import UTC, datetime

import pandas as pd
import streamlit as st

from nba_edge import mixed_slip_store as S
from nba_edge import price_check as C
from nba_edge import sportybet_names as N
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import fresh, slip
from nba_edge.ui import terminal_view as V

# Streamlit Cloud keeps old modules after an update: load changed files, each before the one that uses it
S, C = fresh.reloaded(S), fresh.reloaded(C)
from nba_edge import price_record

R = fresh.reloaded(price_record)

now = datetime.now(UTC)
NOTICE = "pc_notice"
st.caption("Type the odds you see on SportyBet (or any bookmaker) and compare them with the fair price. The fair price "
           "comes from other bookmakers' stored odds with their margin removed. Informational only - not betting "
           "advice, and nothing here places a bet.")


@st.cache_data(ttl=300, show_spinner="Loading games with odds...")
def _games(sport: str, minute: str) -> pd.DataFrame:
    return C.nba_games(datetime.now(UTC)) if sport == "NBA" else C.football_games(datetime.now(UTC))


@st.cache_data(ttl=120, show_spinner="Reading your saved checks...")
def _saved() -> list[dict]:
    return R.load()


def _name(sport: str, r: dict) -> str:
    comp = "" if sport == "NBA" else f" · {N.competition(r['league'])}"
    return f"{r['home']} vs {r['away']} · {kickoff_gh(r['t'])}{comp}"


def _label(sport: str, g: dict, market: str, pick: str, line: float | None) -> str:
    name = C.markets(sport, g)[market][pick]
    return name + ("" if line is None else f" {line:+g}" if market == "Handicap" else f" {line:g}")


def _save_button(sport: str, g: dict, market: str, pick: str, line: float | None, odds: float, label: str) -> None:
    if not R.can_save():
        st.caption("Saving is switched off here: it needs the NBA_EDGE_STORAGE_WRITE_TOKEN secret.")
        return
    if not st.button("Save this check", key="pc_save", icon=":material/bookmark_add:",
                     help="Keeps this verdict and grades it after the game. Save the Skips too, not only the good ones: "
                          "that is what shows whether the verdicts are right."):
        return
    try:
        R.save(R.new_check(sport, g, market, pick, line, odds, _label(sport, g, market, pick, line)))
    except ValueError as exc:
        st.warning(N.text(g.get("league"), f"{g['home']} vs {g['away']}", str(exc)), icon=":material/info:")
        return
    except S.StoreError as exc:
        st.error(f"Nothing was saved. {exc}", icon=":material/error:")
        return
    _saved.clear()
    st.success(f"Saved: {label} at {odds:.2f}. It will be graded after the game on **My record**.",
               icon=":material/task_alt:")


def _checker() -> None:
    sport = st.segmented_control("Sport", ["Football", "NBA"], default="Football", key="pc_sport") or "Football"
    games = _games(sport, now.strftime("%Y-%m-%d %H:%M")[:-1])
    games = games[games["t"] > pd.Timestamp(now)] if len(games) else games
    if games.empty:
        st.info("No upcoming NBA game has recent bookmaker odds stored yet. They usually appear on the day before the game."
                if sport == "NBA" else "No upcoming football match has recent bookmaker odds stored.", icon=":material/info:")
        return

    rows = {str(r["game_id"]): r for r in games.to_dict(orient="records")}
    shown = {i: N.row({"league": "nba", **r}) for i, r in rows.items()}         # team names as on SportyBet

    gid = st.selectbox("Game (Ghana time)", list(rows), format_func=lambda i: _name(sport, shown[i]), key=f"pc_game_{sport}")
    g, seen = rows[gid], shown[gid]                                            # a saved check keeps the stored names
    st.caption(N.find(seen["league"], f"{g['home']} vs {g['away']}"))
    options = C.markets(sport, seen)
    market = st.selectbox("Market", list(options), key=f"pc_market_{sport}_{gid}")
    picks = options[market]
    pick = st.radio("Pick", list(picks), format_func=lambda k: picks[k], horizontal=True, key=f"pc_pick_{gid}_{market}")
    line = None
    if market == "Goals over/under":
        line = st.select_slider("Goals line", options=list(C.GOAL_LINES), value=2.5, key=f"pc_line_{gid}")
    elif market in ("Total points", "Handicap"):
        line = st.number_input("Line" if market == "Total points" else f"Handicap for {picks[pick]}", step=0.5,
                               value=float(C.default_line(market, g, pick)), format="%.1f",
                               key=f"pc_line_{gid}_{market}_{pick if market == 'Handicap' else ''}",
                               help="Use the exact line your bookmaker shows. For a handicap, -5.5 means the team must win "
                                    "by 6 or more.")
    odds = st.number_input("Odds offered to you", min_value=1.01, max_value=1000.0, value=None, step=0.05, format="%.2f",
                           placeholder="e.g. 1.85", key="pc_odds")

    try:
        win, push = C.chance(market, g, pick, line)
    except ValueError as exc:
        st.error(f"That line can't be checked: {exc}.", icon=":material/error:")
        return
    if win < 0.02:
        st.info("This line is too unlikely to price reliably (under 2%).", icon=":material/info:")
        return

    fair, good = C.odds_for(win, push), C.odds_for(win, push, C.GOOD)
    label = _label(sport, seen, market, pick, line)
    if odds is None:
        st.info(f"**{label}** has about a **{win:.0%}** chance. Break-even odds are **{fair:.2f}**; a good price is "
                f"**{good:.2f} or higher**.", icon=":material/calculate:")
    else:
        r = C.check(win, push, odds)
        gain = f"{abs(r['value']) * 100:.1f}"
        text = {
            "good": f"On average this returns about {gain} more than you stake per 100.",
            "fair": f"Close to break-even: about {gain} {'gained' if r['value'] >= 0 else 'lost'} per 100 staked on average.",
            "skip": f"On average this loses about {gain} per 100 staked. You would need at least {good:.2f} for a good price.",
            "check": f"This looks {gain} per 100 better than fair, which is rarely real. Check that the game, line and team "
                     "news are right before trusting it.",
        }[r["verdict"]]
        box = {"good": st.success, "fair": st.info, "skip": st.error, "check": st.warning}[r["verdict"]]
        box(f"**{C.VERDICTS[r['verdict']]}** · {label} at {odds:.2f}  \n{text}")
        _save_button(sport, g, market, pick, line, odds, label)
    with st.container(horizontal=True):
        st.metric("Chance", f"{win:.0%}", help=f"Stake back (push) {push:.0%}." if push else None)
        st.metric("Break-even odds", f"{fair:.2f}")
        st.metric("Good from", f"{good:.2f}")
    mine = C.pool_pick(sport, g, market, pick, line)
    room = [slip.spot(mine, "pc_add")]
    none = "The app has no prediction of its own for this line, so no Add button."
    if not mine:
        st.caption(none)

    age = (pd.Timestamp(now) - g["odds_at"]).total_seconds() / 3600
    if age > C.STALE_HOURS:
        st.warning(f"The stored odds behind this are {age:.0f} hours old. Prices may have moved since, so treat the verdict "
                   "with care.", icon=":material/schedule:")
    else:
        st.caption(f"Based on bookmaker odds stored {kickoff_gh(g['odds_at'])} (Ghana time).")

    with st.expander("Lowest good odds for every line of this game", icon=":material/format_list_numbered:"):
        st.caption("Open SportyBet next to this list: a price is worth a look only at or above **Good from**.")
        st.dataframe(C.price_list(sport, seen), hide_index=True, width="stretch", column_config={
            "market": "Market", "pick": "Pick", "chance": st.column_config.NumberColumn("Chance", format="percent"),
            "fair_odds": st.column_config.NumberColumn("Break-even", format="%.2f"),
            "good_odds": st.column_config.NumberColumn("Good from", format="%.2f")})

    st.caption("Most prices should come out as Skip, because every bookmaker builds in a margin. NBA lines include overtime; "
               "football is 90 minutes. Football uses one bookmaker's odds, so it is less certain than the NBA. A good price "
               "can still lose, and the app has not yet proved that these verdicts make money.")
    slip.add_buttons(room, lambda: V.acc_pool(V.key(), V.POOL_DAYS), missing=none)


ICON = {"won": "✅ Won", "lost": "❌ Lost", "push": "↩️ Stake back", "void": "↩️ No result", "pending": "⏳ Waiting"}


def _record() -> None:
    if text := st.session_state.pop(NOTICE, None):
        st.info(text, icon=":material/delete:")
    try:
        checks = _saved()
    except S.StoreError as exc:
        st.error(f"Your saved checks can't be read right now. {exc}", icon=":material/error:")
        return
    if not checks:
        st.info("No saved checks yet. On **Check a price**, type the odds and tap **Save this check**.",
                icon=":material/bookmark:")
        return
    d = N.rows(R.settle(checks))
    done = d[d["status"].isin(["won", "lost", "push"])]
    with st.container(horizontal=True):
        st.metric("Saved", len(d))
        st.metric("Waiting", int((d["status"] == "pending").sum()))
        st.metric("Graded", len(done))
    if done.empty:
        st.caption("Nothing is graded yet. Results appear after the app's next data update once a game has finished.")
    else:
        if len(done) < R.MIN_SAMPLE:
            st.warning(f"Only {len(done)} graded so far. Under {R.MIN_SAMPLE} this is mostly luck, so don't draw "
                       "conclusions yet.", icon=":material/hourglass_top:")
        st.dataframe(R.summary(d), hide_index=True, width="stretch", column_config={
            "verdict": "Verdict", "checks": "Checks", "won": st.column_config.NumberColumn("Won", format="percent"),
            "stated": st.column_config.NumberColumn("Stated chance", format="percent"),
            "expected": st.column_config.NumberColumn("Promised return", format="percent",
                                                      help="What the verdict said each unit would gain or lose on average."),
            "units": st.column_config.NumberColumn("Units", format="%+.2f", help="One unit on every check."),
            "return": st.column_config.NumberColumn("Real return", format="percent")})
        st.caption("Good prices should return more than Skips. If they don't after several hundred checks, the verdicts "
                   "aren't working. Units assume the same stake on every check; no money is tracked.")
    st.dataframe(pd.DataFrame({
        "Result": d["status"].map(ICON), "Game": d["match"], "Pick": d["label"], "Odds": d["odds"],
        "Verdict": d["verdict"].map(C.VERDICTS), "Chance": d["win"], "Score": d["score"],
        "Starts (Ghana)": d["start_utc"].map(kickoff_gh)}), hide_index=True, width="stretch", column_config={
            "Odds": st.column_config.NumberColumn(format="%.2f"), "Chance": st.column_config.NumberColumn(format="percent")})
    st.caption("Scores are home-away; football scores are after 90 minutes. A match decided in extra time, postponed or "
               "cancelled counts as no result.")
    open_ = {c["id"]: N.row(c) for c in checks if R.removable(c)}
    if open_ and R.can_save():
        with st.expander("Remove a check"):
            st.caption("Only before the game starts. After that every check stays, so the record can't be flattered.")
            cid = st.selectbox("Check", list(open_), key="pc_remove_id",
                               format_func=lambda i: f"{open_[i]['label']} at {open_[i]['odds']:.2f} · {open_[i]['match']}")
            if st.button("Remove", key="pc_remove"):
                try:
                    R.remove(cid)
                except (ValueError, S.StoreError) as exc:
                    st.error(f"Nothing was removed. {exc}", icon=":material/error:")
                    return
                _saved.clear()
                st.session_state[NOTICE] = f"Removed {open_[cid]['label']}."
                st.rerun()


view = st.segmented_control("View", ["Check a price", "My record"], default="Check a price", key="pc_view",
                            label_visibility="collapsed")
if view == "My record":
    _record()
else:
    _checker()
