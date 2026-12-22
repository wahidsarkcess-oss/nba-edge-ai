"""Today's Edge: the one page to open on game day. Is there an edge yet, today's bets (often none), the lowest
price worth taking, a check for the price your own bookmaker offers, and the record so far."""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nba_edge import edge_today as et
from nba_edge import sportybet_names as N
from nba_edge.markets import sharp, value
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.players import injury_impact
from nba_edge.ui import ghana

ET = ZoneInfo("America/New_York")
now = datetime.now(UTC)
today = now.astimezone(ET).date()


def _games(df: pd.DataFrame) -> list[str]:
    """Each game as SportyBet lists it: 'Boston Celtics vs Miami Heat', the home team first."""
    return [N.home_first(f"{a} @ {h}") for a, h in zip(df["away_team"], df["home_team"])]


@st.cache_data(ttl=600, show_spinner="Checking the record...")
def _record():
    from nba_edge.active_models import annotate_ledger
    from nba_edge.performance import build_ledger
    lg = build_ledger()
    if lg.empty:
        return lg, pd.DataFrame(), sharp.verdict(pd.DataFrame())
    rows = et.staked_rows(sharp.attach(annotate_ledger(lg)))
    settled = rows[rows["status"] == "settled"] if len(rows) and "sharp_clv" in rows.columns else None
    return rows, et.record_table(rows), sharp.verdict(sharp.summary(rows, ("market",)),
                                                      clv_values=None if settled is None else settled["sharp_clv"])


@st.cache_data(ttl=300, show_spinner=False)
def _day(day):
    bets = et.todays_bets(day)
    try:
        return value.pinnacle_for(bets), et.todays_leans(day)
    except Exception:  # noqa: BLE001 - no Pinnacle prices yet: the model's numbers alone
        return bets, et.todays_leans(day)


@st.cache_data(ttl=300, show_spinner=False)
def _ml_value(day):
    return et.todays_moneyline_value(day)


@st.cache_data(ttl=300, show_spinner=False)
def _value(day):
    return value.todays_value(day), value.blend_weight()


@st.cache_data(ttl=600, show_spinner=False)
def _injuries(day):
    return injury_impact.todays_impact(day), injury_impact.evaluate()


# ---------------------------------------------------------------- 1. is there an edge yet?
try:
    rows, record, verdict = _record()
except Exception as exc:  # noqa: BLE001 - the page still shows today's picks without the record
    rows, record, verdict = pd.DataFrame(), pd.DataFrame(), {"state": "error", "text": f"Record unavailable: {exc}"}

box = {"passing": st.success, "failing": st.error, "too early": st.warning}.get(verdict["state"], st.info)
box(f"**Is there an edge yet?** {verdict['text']}", icon=":material/verified:")
if verdict["state"] == "no data":
    st.caption("Add a free OddsPapi key as the repository secret NBA_EDGE_ODDSPAPI_KEY, and the daily run stores "
               "Pinnacle's closing prices to measure against.")

# ---------------------------------------------------------------- 2. today's bets
day_choice = st.segmented_control("Day", ["Today", "Tomorrow"], default="Today", key="edge_day") or "Today"
day = today if day_choice == "Today" else today + timedelta(days=1)
bets, leans = _day(day)
st.subheader(f"Bets for {day:%A, %B} {day.day}", divider="orange")
st.caption(f"Games from {ghana.hours(day)}.")
picks = bets[bets["is_bet"]] if len(bets) else bets
if picks.empty:
    st.info("No bets. None of the selections passed the filter, and passing is a decision too.",
            icon=":material/do_not_disturb_on:")
else:
    st.caption(f"Worth taking at = the lowest price with at least {et.min_edge():.0%} value by the model's numbers. "
               "Type the price your bookmaker shows to check it.")
    for r, game in zip(picks.to_dict(orient="records"), _games(picks)):
        tip = pd.to_datetime(r.get("tipoff_utc"), utc=True, errors="coerce")
        when = "" if pd.isna(tip) else f" · {kickoff_gh(tip)} (Ghana time)"
        best = (f"Best price seen: {r['decimal_odds']:.2f} at {r['bookmaker']}"
                if pd.notna(r.get("decimal_odds")) and r.get("bookmaker") else None)
        with st.container(border=True):
            st.markdown(f"**{N.nba(r['pick'])}** · {game}{when}")
            sp = r.get("sharp_prob")
            prob = r["model_prob"] if sp is None or pd.isna(sp) else r["blended_prob"]
            need = et.worth_taking_at(prob)
            c1, c2, c3, c4 = st.columns(4)
            c1.metric("Model chance", f"{r['model_prob']:.0%}")
            c2.metric("Pinnacle chance", "-" if sp is None or pd.isna(sp) else f"{sp:.0%}",
                      help="Pinnacle's price with its margin taken out: the sharpest free estimate.")
            c3.metric("Blended chance", f"{prob:.0%}",
                      help="The model and Pinnacle combined. The model's share grows only as its record earns it.")
            c4.metric("Worth taking at", "-" if need is None else f"{need:.2f}", help=best)
            price = st.number_input("Your bookmaker's price", min_value=1.0, max_value=50.0, value=None, step=0.01,
                                    format="%.2f", key=f"price_{r['game_id']}_{r['market']}",
                                    placeholder="e.g. 1.95")
            if price:
                chk = et.price_check(price, prob)
                if chk["verdict"] == "take":
                    st.success(f"{price:.2f} is at or above {chk['need']:.2f}: value {chk['ev']:+.1%} by the model.")
                elif chk["verdict"] == "skip":
                    st.warning(f"{price:.2f} is below {chk['need']:.2f}: skip it.")

# ---------------------------------------------------------------- 2b. value against Pinnacle
st.subheader("Value vs Pinnacle", divider="orange")
try:
    vals, wt = _value(day)
except Exception as exc:  # noqa: BLE001
    vals, wt = pd.DataFrame(), {"weight": value.DEFAULT_WEIGHT}
    st.caption(f"Value check unavailable: {exc}")
found = vals[vals["is_value"]] if len(vals) else vals
if not len(vals):
    st.caption("No prices from Pinnacle and your bookmakers for this day yet. The daily run fetches them when "
               "NBA_EDGE_ODDSPAPI_KEY is set, within the free plan's monthly limit.")
elif found.empty:
    st.info(f"No bookmaker price beats Pinnacle's fair odds by {value.min_edge():.0%} or more.",
            icon=":material/do_not_disturb_on:")
else:
    st.caption(f"Prices above Pinnacle's fair odds by at least {value.min_edge():.0%}. Pinnacle is the sharpest "
               f"bookmaker, so these are value whatever the model says. Model's weight in the blend: "
               f"{wt['weight']:.0%}" + (" (fitted on settled bets)." if wt.get("fitted") else " (cautious default)."))
    st.dataframe(pd.DataFrame({
        "Game": _games(found), "Bet": found["pick"].map(N.nba),
        "Bookmaker": found["bookmaker"].str.title(), "Price": found["price"],
        "Pinnacle fair": found["sharp_fair_odds"], "Edge": found["edge"],
        "Model": found["model_agrees"].map({True: "agrees", False: "disagrees"}).fillna("no view")}),
        hide_index=True, width="stretch",
        column_config={"Edge": st.column_config.NumberColumn(format="percent"),
                       "Price": st.column_config.NumberColumn(format="%.2f")})

# ---------------------------------------------------------------- 2c. injuries
try:
    inj, inj_eval = _injuries(day)
except Exception as exc:  # noqa: BLE001
    inj, inj_eval = pd.DataFrame(), {"text": f"Injury impact unavailable: {exc}"}
if len(inj):
    with st.expander("Injuries: share of each team's usual minutes missing"):
        st.caption("From the official NBA injury report before tipoff. Out counts fully, doubtful 80%, "
                   "questionable 40%, probable 10%, weighted by each player's minutes over the last 10 games. "
                   + inj_eval["text"])
        st.dataframe(pd.DataFrame({
            "Game": _games(inj), "Home missing": inj["home_missing"], "Away missing": inj["away_missing"],
            "Helps": ["-" if e is None or pd.isna(e) or abs(e) < 0.02 else N.nba(h if e > 0 else a)
                      for e, h, a in zip(inj["edge"], inj["home_team"], inj["away_team"])],
            "Main absences": [" · ".join(filter(None, outs)) for outs in zip(inj["home_out"], inj["away_out"])]}),
            hide_index=True, width="stretch",
            column_config={"Home missing": st.column_config.NumberColumn(format="percent"),
                           "Away missing": st.column_config.NumberColumn(format="percent")})

try:
    mlv = _ml_value(day)
except Exception:  # noqa: BLE001 - odds are optional
    mlv = pd.DataFrame()
st.markdown("**Moneyline prices that beat the market**")
if mlv.empty:
    st.caption("None right now. A moneyline bet needs a bookmaker price above the market's fair odds (Pinnacle, or "
               "the middle of 3+ bookmakers, margin removed); the model's chance alone is never enough.")
else:
    st.dataframe(pd.DataFrame({
        "Team to win": mlv["team"].map(N.nba), "Bookmaker": mlv["bookmaker"], "Price": mlv["odds"],
        "Fair price": mlv["fair_odds"], "Above fair": mlv["value"], "Model chance": mlv["model_chance"],
        "Fair from": mlv["fair_source"]}), hide_index=True, width="stretch",
        column_config={"Above fair": st.column_config.NumberColumn(format="percent"),
                       "Model chance": st.column_config.NumberColumn(format="percent")})
    st.caption("Only take it at that price or higher. These bets keep their own record (Performance Ledger, "
               "'Moneyline price rule'); too few have settled to prove the rule yet.")

if len(leans):
    with st.expander(f"Model leans for every game ({len(leans)}), not bets"):
        st.caption("The winner pick the original model makes for every game, with no filter. Backing every lean "
                   "lost money (Nov 15 to Dec 15: 78-57, -21 units), because the prices on favourites were too "
                   "short and the bookmakers were more accurate than the model. Information only.")
        st.dataframe(pd.DataFrame({
            "Game": _games(leans), "Lean": leans["lean"].map(N.nba), "Chance": leans["chance"],
            "Fair price": leans["fair_odds"]}),
            hide_index=True, width="stretch",
            column_config={"Chance": st.column_config.NumberColumn(format="percent")})

# ---------------------------------------------------------------- 3. record so far
st.subheader("Record so far", divider="orange")
if record.empty:
    st.caption("No settled bets yet.")
else:
    st.dataframe(record, hide_index=True, width="stretch", column_config={
        "ROI": st.column_config.NumberColumn(format="percent"),
        "CLV vs soft books": st.column_config.NumberColumn(format="percent",
                                                           help="Against the same bookmaker's closing price."),
        "CLV vs Pinnacle": st.column_config.NumberColumn(format="percent",
                                                         help="Against Pinnacle's closing no-vig price: the fair test.")})
    st.caption(f"Flat 1 unit per bet at the price available when the pick was made. The edge test: CLV against "
               f"Pinnacle of zero or better over {sharp.MIN_PICKS} bets. Profit alone needs thousands of bets.")
    st.caption("**Ranges:** each range would hold the true long-run figure 19 times in 20. 'Likely profitable' "
               "needs the whole return range above zero; while the range crosses zero, the record so far could "
               "be luck either way.")

st.caption("Everything else (models, markets, research) is still in the sidebar. Informational only, not betting "
           "advice.")
