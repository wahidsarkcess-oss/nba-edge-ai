"""Prediction Terminal - Overview: today at a glance (the AI System Operator's daily briefing), today's NBA and
football fixtures, how many have a stored prediction, games carrying uncertainty warnings, how fresh each data source
is and the health of the models. Stored records only."""

import importlib
import re

import pandas as pd
import streamlit as st

from nba_edge import accumulator as A
from nba_edge import sportybet_names as N
from nba_edge import terminal as T
from nba_edge.active_models import short_version
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards, ghana, glass, slip, theme
from nba_edge.ui import terminal_view as V

if not hasattr(T, "headline_prob"):   # Streamlit Cloud kept the module from before an update: load the new file once
    T = importlib.reload(T)
db = V.key()


@st.cache_data(ttl=600, show_spinner="Summing up today...")
def _glance(db_key: str, hour: str):
    """The daily briefing, cached for ten minutes (and per hour, so a new day starts a new summary)."""
    from nba_edge.cloud import storage
    from nba_edge.system_operator import freshness as op_fresh
    if op_fresh.outdated():               # Streamlit Cloud keeps old modules after an update: reload them once
        op_fresh = importlib.reload(op_fresh)
    E, _P = op_fresh.current_modules()
    return E.K.briefing(pool_fn=lambda days: V.acc_pool(db_key, days), include_slips=storage.configured())


# ---- today at a glance: the same read-only briefing as "What's today looking like?" in the AI System Operator, short:
# what needs a look first, the strongest selections with a button each, and the long lines folded away
GO_TO = ((slip.BOOKING, "Booking Codes", ":material/confirmation_number:"),
         ("app_pages/terminal_predictions.py", "Picks", ":material/online_prediction:"),
         ("app_pages/best_markets.py", "Best Markets", ":material/verified_user:"),
         ("app_pages/risky_picks.py", "Risky Picks", ":material/local_fire_department:"),
         ("app_pages/tennis.py", "Tennis", ":material/sports_tennis:"),
         ("app_pages/leagues.py", "More Leagues", ":material/sports:"),
         ("app_pages/goals_screener.py", "Goals Screener", ":material/sports_soccer:"),
         ("app_pages/price_check.py", "Price Check", ":material/price_check:"),
         ("app_pages/terminal_performance.py", "Results", ":material/query_stats:"),
         ("app_pages/ai_operator.py", "Ask the AI Operator", ":material/smart_toy:"))


def _bullets(lines: list[str]) -> str:
    return "\n".join(f"    - {x.strip()}" if x.startswith("  ") else f"- {x}" for x in lines)


def _strongest(keys: list[str]) -> None:
    """The briefing's strongest selections with their Add buttons (the picked legs are shared with the Builder)."""
    pool = V.acc_pool(db, V.POOL_DAYS)
    pool = pool.set_index("key", drop=False)
    keys = [k for k in keys if k in pool.index]           # the pool can be a few minutes newer than the summary
    if not keys:
        return
    st.subheader("Strongest today", anchor=False)
    blocked = slip.blocker(pool)
    with st.container(border=True, key="home_strongest"):
        for r in N.rows(pool.loc[keys]).to_dict("records"):
            with st.container(horizontal=True, wrap=False, vertical_alignment="center", key=f"acc_row_{r['key']}"):
                st.markdown(cards.leg_row(r), unsafe_allow_html=True, width="stretch")
                slip.button(r, key=f"home_add_{r['key']}", blocked=blocked(r))
    guessed = pool.loc[keys, "source"] == "goals screener"
    said = ""
    if guessed.any():
        said = (f"{'These' if guessed.all() else 'The football ones of these'} are goals-screener estimates, not saved "
                "predictions. ")
    if (A.worth(pool.loc[keys]) >= A.MIN_ODDS).all():          # not on a day that has no others
        said += f"Picks worth less than {A.MIN_ODDS:.2f}, such as Under 5.5 goals, are only in the Builder."
    if said:
        st.caption(said)
    n = len(slip.waiting())
    slip.link(slip.BUILDER, f"Your {n} picked leg{'s' if n > 1 else ''} in the Accumulator Builder" if n else
              "More selections in the Accumulator Builder", ":material/playlist_add_check:")


def _glance_card() -> None:
    try:
        g = _glance(db, pd.Timestamp.now(tz="UTC").strftime("%Y-%m-%d %H"))
        keys = list(getattr(g, "keys", ()))     # a summary kept from before an update has none
        rest = g.lines[1 + len(keys):]
        long = [x for x in rest if x.startswith(("Left out:", "Yesterday", "Data:"))]
        first = re.sub(r"^Today \([^)]*\): ", "", g.lines[0]).split(" Strongest")[0]
        short = [first[:1].upper() + first[1:], *(x for x in rest if x not in long),
                 *(x.split(". ")[0].rstrip(".") + "." for x in long if x.startswith("Data:"))]
        with st.container(border=True, key="term_ov_glance"):
            st.markdown(f"**Today at a glance** · {g.title.removeprefix('Daily briefing: ')}")
            st.markdown(_bullets(short))
            with st.expander("Yesterday's results and more", icon=":material/history:"):
                st.markdown(_bullets(long))
                if g.table is not None and len(g.table):
                    st.markdown("**Today's strongest selections**")
                    st.dataframe(g.table, hide_index=True, width="stretch", column_config={
                        "Stated chance": st.column_config.NumberColumn(format="percent"),
                        "Price": st.column_config.NumberColumn(format="%.2f")})
            st.caption("The system's existing predictions and stored records; nothing is predicted or saved here.")
        if any(x.startswith("Slips: ") and not x.startswith("Slips: 0 ") for x in rest):
            slip.link(slip.LIVE, "Follow your saved slips live", ":material/scoreboard:")
        _strongest(keys)
    except Exception as exc:  # noqa: BLE001 - the home page must always open
        st.caption(f"Today at a glance could not be shown ({type(exc).__name__}: {exc}). The rest of the page is "
                   "unaffected.")


_glance_card()
st.subheader("Go to", anchor=False)
theme.tiles(GO_TO, "home")

st.subheader("The day's games", anchor=False)
today = T.et_day()
day = V.day_picker("term_ov_day", today)
st.caption(f"Games from {ghana.hours(day)}. Read-only: nothing here places a bet.")
V.legend()

fx = N.rows(V.fixtures(db, day))                       # names, order and scores as on SportyBet
preds = N.rows(V.predictions(db, day, day))
fresh = V.freshness(db)
health = V.model_health(db)

nba, fb = fx[fx["sport"] == "NBA"], fx[fx["sport"] == "Football"]
warn = T.uncertainty_warnings(preds)
stale = fresh[fresh["state"] != "fresh"] if len(fresh) else fresh
with st.container(horizontal=True):
    V.metric("NBA fixtures", f"{len(nba):,}", help="Official NBA schedule stored for this day.")
    V.metric("Football fixtures", f"{len(fb):,}", help="Matches in the football competitions the app follows.")
    V.metric("Predictions available", f"{int(fx['has_prediction'].sum()):,} of {len(fx):,}" if len(fx) else "–",
             help="Fixtures with a stored prediction. NBA predictions are made about a day before tip-off.")
    V.metric("Uncertainty warnings", f"{len(warn):,}", help="Upcoming predictions that carry a stored warning.")
    V.metric("Stale data sources", f"{len(stale):,} of {len(fresh):,}" if len(fresh) else "–",
             help="Sources whose newest stored record is older than its expected refresh.")

# the day's strongest upcoming predictions as glass cards (stored predictions only; highest shown chance first)
best = preds[preds["status"] == "prediction"] if len(preds) else preds
if len(best):
    best = best.assign(_p=T.headline_prob(best)).sort_values("_p", ascending=False, kind="stable").head(3)
room = []
if len(best):
    st.subheader("Strongest predictions", anchor=False)
    room = slip.card_list(best, glass.prediction_card_html, slip.winner, "home_best")
    st.page_link("app_pages/terminal_predictions.py", label="Every prediction for this day",
                 icon=":material/online_prediction:")

tab_fx, tab_warn, tab_fresh, tab_model = st.tabs(
    ["Fixtures", "Uncertainty", "Data freshness", "Model health"],
    key="term_overview_tab", on_change="rerun")

if tab_fx.open:   # lazy tab: only the open tab loads its data
    with tab_fx:
        V.kind("prediction", "Fixtures and whether a forecast is stored. Finished games show their final score.")
        if fx.empty:
            V.empty("No NBA or football fixtures are stored for this day.")
        for sport, part in (("NBA", nba), ("Football", fb)):
            if part.empty:
                continue
            st.subheader(f"{sport} · {len(part)}")
            st.dataframe(pd.DataFrame({
                "Start (Ghana)": part["start_utc"].map(kickoff_gh), "Competition": part["competition"],
                "Match": part["match"], "Status": part["status"], "Score": part["score"],
                "Prediction": part["has_prediction"]}),
                hide_index=True, width="stretch",
                column_config={"Prediction": st.column_config.CheckboxColumn("Prediction stored")})

if tab_warn.open:   # lazy tab: only the open tab loads its data
    with tab_warn:
        V.kind("prediction", "Warnings come from what was stored with each prediction: a toss-up label, models that "
               "disagree, incomplete lineups, questionable players, or a football match with no clear favourite.")
        if warn.empty:
            V.empty("No upcoming prediction for this day carries a warning." if len(preds) else
                    "No predictions are stored for this day yet, so there is nothing to warn about.")
        else:
            st.dataframe(pd.DataFrame({
                "Start (Ghana)": warn["start_utc"].map(kickoff_gh), "Sport": warn["sport"], "Match": warn["match"],
                "Pick": warn["pick"], "Chance": warn["pick_prob"], "Confidence": warn["confidence"],
                "Why": warn["warnings"]}), hide_index=True, width="stretch",
                column_config={"Chance": st.column_config.NumberColumn(format="percent")})

if tab_fresh.open:   # lazy tab: only the open tab loads its data
    with tab_fresh:
        st.caption("Newest stored record for each source. A source is stale when that record is older than the hours "
                   "shown under Limit.")
        if fresh.empty:
            V.empty("No data source has reported yet.")
        else:
            st.dataframe(pd.DataFrame({
                "Source": fresh["source"], "State": fresh["state"],
                "Last success (Ghana)": ghana.times(fresh["last_success_utc"]),
                "Age (hours)": fresh["age_hours"], "Limit (hours)": fresh["limit_hours"],
                "Last failure (Ghana)": ghana.times(fresh["last_failure_utc"])}),
                hide_index=True, width="stretch")

if tab_model.open:   # lazy tab: only the open tab loads its data
    with tab_model:
        champs = health.get("champions") or {}
        if champs:
            st.markdown("**Live models** · " + " · ".join(
                f"{m}: `{short_version(c['version'])}`" for m, c in champs.items()))
        else:
            V.empty("No model is registered yet.")
        ch = health.get("challenger")
        if ch and ch.get("challenger"):
            st.markdown(f"**Hidden challenger** `{short_version(ch['challenger'])}`: {ch.get('note') or ''}")
            st.progress(min(1.0, (ch.get("games") or 0) / max(1, ch.get("min_games") or 200)),
                        text=f"{ch.get('games') or 0} of {ch.get('min_games') or 200} shared games needed to judge")
        V.kind("settled", "Average stated chance of the model's pick against how often that pick won.")
        c1, c2 = st.columns(2)
        for col, sport, key in ((c1, "NBA", "nba"), (c2, "Football", "football")):
            h = health.get(key) or {}
            with col:
                V.metric(f"{sport} picks won", V.pct(h.get("won")), h.get("n"),
                         delta=(f"{h['gap']:+.1%} vs stated {h['stated']:.1%}" if h.get("n") else None),
                         delta_color="normal")
        alerts = V.data_health(db)["alerts"]
        if len(alerts):
            st.warning(f"{len(alerts)} open data alert(s), {int((alerts['severity'] == 'critical').sum())} critical. "
                       f"See Data Health.", icon=":material/warning:")

slip.add_buttons(room, lambda: V.acc_pool(db, V.POOL_DAYS))      # of the strongest predictions, last as on every page
