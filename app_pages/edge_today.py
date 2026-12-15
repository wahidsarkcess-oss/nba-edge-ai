"""Today's Edge: the one page to open on game day. Is there an edge yet, today's bets (often none), the lowest
price worth taking, a check for the price your own bookmaker offers, and the record so far."""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nba_edge import edge_today as et
from nba_edge.markets import sharp
from nba_edge.teams import full_name

ET = ZoneInfo("America/New_York")
now = datetime.now(UTC)
today = now.astimezone(ET).date()


@st.cache_data(ttl=600, show_spinner="Checking the record...")
def _record():
    from nba_edge.active_models import annotate_ledger
    from nba_edge.performance import build_ledger
    lg = build_ledger()
    if lg.empty:
        return lg, pd.DataFrame(), sharp.verdict(pd.DataFrame())
    rows = et.staked_rows(sharp.attach(annotate_ledger(lg)))
    return rows, et.record_table(rows), sharp.verdict(sharp.summary(rows, ("market",)))


@st.cache_data(ttl=300, show_spinner=False)
def _day(day):
    return et.todays_bets(day), et.todays_leans(day)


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
picks = bets[bets["is_bet"]] if len(bets) else bets
if picks.empty:
    st.info("No bets. None of the selections passed the filter, and passing is a decision too.",
            icon=":material/do_not_disturb_on:")
else:
    st.caption(f"Worth taking at = the lowest price with at least {et.min_edge():.0%} value by the model's numbers. "
               "Type the price your bookmaker shows to check it.")
    for r in picks.to_dict(orient="records"):
        tip = pd.to_datetime(r.get("tipoff_utc"), utc=True, errors="coerce")
        when = "" if pd.isna(tip) else " · " + tip.tz_convert(ET).strftime("%I:%M %p").lstrip("0") + " ET"
        best = (f"Best price seen: {r['decimal_odds']:.2f} at {r['bookmaker']}"
                if pd.notna(r.get("decimal_odds")) and r.get("bookmaker") else None)
        with st.container(border=True):
            st.markdown(f"**{r['pick']}** · {full_name(r['away_team'])} at {full_name(r['home_team'])}{when}")
            c1, c2, c3 = st.columns(3)
            c1.metric("Model chance", f"{r['model_prob']:.0%}")
            c2.metric("Fair price", "-" if r["fair_odds"] is None else f"{r['fair_odds']:.2f}")
            c3.metric("Worth taking at", "-" if r["worth_taking_at"] is None else f"{r['worth_taking_at']:.2f}",
                      help=best)
            price = st.number_input("Your bookmaker's price", min_value=1.0, max_value=50.0, value=None, step=0.01,
                                    format="%.2f", key=f"price_{r['game_id']}_{r['market']}",
                                    placeholder="e.g. 1.95")
            if price:
                chk = et.price_check(price, r["model_prob"])
                if chk["verdict"] == "take":
                    st.success(f"{price:.2f} is at or above {chk['need']:.2f}: value {chk['ev']:+.1%} by the model.")
                elif chk["verdict"] == "skip":
                    st.warning(f"{price:.2f} is below {chk['need']:.2f}: skip it.")

if len(leans):
    with st.expander(f"Model leans for every game ({len(leans)}), not bets"):
        st.caption("The winner pick the original model makes for every game, with no filter. Its record so far is "
                   "below; treat these as information only.")
        st.dataframe(pd.DataFrame({
            "Game": [f"{full_name(a)} at {full_name(h)}" for a, h in zip(leans["away_team"], leans["home_team"])],
            "Lean": leans["lean"], "Chance": leans["chance"], "Fair price": leans["fair_odds"]}),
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

st.caption("Everything else (models, markets, research) is still in the sidebar. Informational only, not betting "
           "advice.")
