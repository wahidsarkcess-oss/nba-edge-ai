"""Match Centre: each game's stored predictions (moneyline, spread, total), verified prices, model disagreement,
data freshness and limitations. Read-only: nothing on this page makes a new prediction or invents a price."""

from datetime import datetime

import pandas as pd
import streamlit as st

from nba_edge import access
from nba_edge import match_centre as M
from nba_edge.active_models import short_version
from nba_edge.teams import full_name
from nba_edge.ui.data import db_key

access.require("match_centre")


@st.cache_data(ttl=300, show_spinner=False)
def _dates(db: str):
    return M.slate_dates()


@st.cache_data(ttl=300, show_spinner="Loading games...")
def _slate(db: str, day):
    return M.slate(day)


def _pct(x):
    return "–" if x is None or pd.isna(x) else f"{x:.0%}"


def _pts(x, signed=False):
    return "–" if x is None or pd.isna(x) else (f"{x:+.1f}" if signed else f"{x:.1f}")


def _et(ts) -> str:
    if ts is None or pd.isna(ts):
        return "–"
    return pd.Timestamp(ts).tz_convert(M.ET).strftime("%a %b %d · %I:%M %p ET").replace(" 0", " ")


st.caption("Stored model predictions for each game with the latest verified bookmaker prices. Probabilities are "
           "estimates, not guarantees. Informational only - not betting advice.")

dates = _dates(db_key())
if not dates:
    st.info("No predictions recorded yet.", icon=":material/event_busy:")
    st.stop()
today = datetime.now(M.ET).date()
upcoming = [d for d in dates if d >= today]
default = upcoming[0] if upcoming else dates[-1]          # today, else the next slate, else the latest
day = st.date_input("Game date", default, min_value=dates[0], max_value=max(dates[-1], today), key="mc_day", width=200)
games = _slate(db_key(), day)
if not games:
    st.info("No predicted games on this date.", icon=":material/event_busy:")
    st.stop()
st.caption(f"{len(games)} game(s)")


def card(g: dict) -> None:
    with st.container(border=True):
        head = f"**{full_name(g['away_team'])} @ {full_name(g['home_team'])}**"
        status = (g.get("status") or "").lower()
        score = (f" · Final {g['away_score']}-{g['home_score']}" if status == "final" and g.get("home_score") is not None
                 else "")
        st.markdown(f"{head}  \n:gray[{_et(g['tipoff_utc'])}{score}]")
        c1, c2, c3 = st.columns(3)
        with c1:
            st.markdown("**Moneyline**")
            st.metric(f"{g['winner']} to win", _pct(g["winner_prob"]), border=False)
            st.caption(f"{g['home_team']} {_pct(g['p_home'])} · {g['away_team']} {_pct(g['p_away'])} · "
                       f"model {short_version(g['ml_version'])}" + (f" · {g['confidence']}" if g["confidence"] else ""))
        with c2:
            st.markdown("**Spread**")
            fav = g["home_team"] if (g["margin"] or 0) >= 0 else g["away_team"]
            st.metric(f"{fav} by", _pts(abs(g["margin"])) if g["margin"] is not None else "–", border=False)
            rng = (f"80% range {g['home_team']} {_pts(g['margin_lo'], True)} to {_pts(g['margin_hi'], True)}"
                   if g["margin_lo"] is not None and pd.notna(g["margin_lo"]) else "")
            line = (f" · market line {g['home_team']} {_pts(g['market_spread_line'], True)}"
                    if g["market_spread_line"] is not None else "")
            st.caption(f"{rng}{line} · model {short_version(g['ml_version'])}")
        with c3:
            st.markdown("**Total**")
            st.metric("Projected total", _pts(g["total"]), border=False)
            ou = g["over_under"]
            if ou:
                st.caption(f"Over {ou['line']:g}: {_pct(ou['p_over'])} · Under: {_pct(ou['p_under'])} · "
                           f"model {g['total_label']}")
            else:
                st.caption(f"No verified total line · model {g['total_label']}")
        with st.expander("Prices, disagreement and data freshness"):
            pr = g["prices"]
            any_price = False
            for market, a, b in (("moneyline", "home", "away"), ("spread", "home", "away"), ("total", "over", "under")):
                p = pr[market]
                if len(p):
                    any_price = True
                    show = p.rename(columns={f"{a}_odds": a.title(), f"{b}_odds": b.title(), "line": "Line",
                                             "bookmaker": "Bookmaker", "captured_at_utc": "Captured (UTC)"})
                    if market == "moneyline":
                        show = show.drop(columns=["Line"])
                    st.markdown(f"{market.title()} prices")
                    st.dataframe(show, hide_index=True, width="stretch")
            if not any_price:
                st.caption("No verified bookmaker price for this game.")
            d = g["disagreement"]
            parts = []
            if d["model_vs_market_pp"] is not None:
                parts.append(f"Model vs market (no-vig) home win: {d['model_vs_market_pp']*100:+.1f} pp")
            if d["model_vs_elo_pp"] is not None:
                parts.append(f"Model vs pre-game Elo: {d['model_vs_elo_pp']*100:+.1f} pp")
            if d["total_vs_line_pts"] is not None:
                parts.append(f"Projected total vs market line: {d['total_vs_line_pts']:+.1f} pts")
            if d["champion_vs_legacy_total_pts"] is not None:
                parts.append(f"Totals model {g['total_label']} vs {short_version(g['ml_version'])}: "
                             f"{d['champion_vs_legacy_total_pts']:+.1f} pts")
            st.markdown("**Model disagreement** · " + (" · ".join(parts) if parts else "not available"))
            st.caption(f"Prediction recorded {_et(pd.Timestamp(g['predicted_at']))} · latest price "
                       f"{_et(g['latest_price_at'])}" + (f" · O/U probability {g['over_under']['basis']}"
                                                         if g["over_under"] else ""))
        lim = g["limitations"]
        if lim:
            st.caption(":material/info: " + " ".join(lim))


for g in games:
    card(g)

with st.expander("Important limitations"):
    for t in M.GENERAL_LIMITATIONS:
        st.markdown(f"- {t}")
