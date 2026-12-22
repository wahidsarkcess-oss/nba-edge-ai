"""Today across every sport on one phone-friendly page: NBA, other leagues' picks and the soccer goals Top 10."""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.db import read_sql
from nba_edge.leagues import LEAGUES
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import cards, ghana
from nba_edge.ui import data as D

ET = ZoneInfo("America/New_York")
now = datetime.now(UTC)
today = now.astimezone(ET).date()

with st.container(horizontal=True, vertical_alignment="bottom"):
    day = st.segmented_control("Day", ["Today", "Tomorrow"], default="Today", key="td_day") or "Today"
    upcoming_only = st.toggle("Hide games that have started", value=True, key="td_upcoming")
target = today if day == "Today" else today + timedelta(days=1)
st.caption(f"Games from {ghana.hours(target)}. Picks are informational only - not betting advice.")


def _on_day(df: pd.DataFrame, col: str = "tipoff_utc") -> pd.DataFrame:
    if df.empty:
        return df
    t = pd.to_datetime(df[col], utc=True, errors="coerce")
    keep = t.dt.tz_convert(ET).dt.date == target
    if upcoming_only:
        keep &= t > now
    return df[keep].assign(_t=t[keep]).sort_values("_t")


@st.cache_data(ttl=300, show_spinner=False)
def _nba() -> pd.DataFrame:
    return read_sql("SELECT * FROM predictions WHERE game_id IS NOT NULL ORDER BY prediction_id")


@st.cache_data(ttl=300, show_spinner=False)
def _leagues() -> pd.DataFrame:
    return read_sql("SELECT * FROM league_predictions ORDER BY prediction_id")


@st.cache_data(ttl=600, show_spinner="Screening soccer fixtures...")
def _goals() -> pd.DataFrame:
    from nba_edge.leagues.goals import screen
    return screen()


def _combined(rows: pd.DataFrame) -> pd.DataFrame:
    """Upcoming games show the combined chance (nba_edge.combined_chance); the stored record is not changed."""
    from nba_edge import combined_chance as CC
    market = CC.market_home(rows.loc[rows["settled_at"].isna(), "game_id"])
    c = pd.Series([CC.combine(p, market.get(str(g))) for p, g in zip(rows["home_win_prob"], rows["game_id"])],
                  index=rows.index, dtype=float)
    has = c.notna()
    out = rows.assign(_combined=has, home_win_prob=c.fillna(rows["home_win_prob"].astype(float)))
    out["uncertainty"] = [CC.label(p, u, m) if h else u for h, p, u, m in
                          zip(has, out["home_win_prob"], rows["uncertainty"], rows["home_win_prob"])]
    if "conf_text" in out:   # the live record in that text belongs to the model's own label
        out["conf_text"] = [u if h else t for h, u, t in zip(has, out["uncertainty"], rows["conf_text"])]
    return out


# ---------------------------------------------------------------- NBA
st.subheader(":material/sports_basketball: NBA", divider="orange")
nba = _on_day(_nba())
if len(nba):
    nba = nba.drop_duplicates("game_id", keep="last")   # latest model version per game
    nba = _combined(D.with_label_rates(nba, D.db_key()))
    nba = nba.assign(game_date=nba["_t"].map(kickoff_gh) + " (Ghana time)")   # the card shows this text as the date
    st.markdown(cards.cards_html(nba, cards.prediction_card), unsafe_allow_html=True)
    if nba["_combined"].any():
        st.caption("Upcoming games with bookmaker odds show the combined chance: mostly the odds, partly the model. "
                   "It has predicted winners better than the model alone so far.")
else:
    st.caption("No NBA predictions for this day yet (made about 24 hours before tip-off).")

# ---------------------------------------------------------------- other leagues (two-way)
lg = _leagues()
for league in ("nfl", "nhl", "ncaab"):
    cfg = LEAGUES[league]
    v = _on_day(lg[lg["league"] == league]) if len(lg) else lg
    if v.empty:
        continue
    icon = {"nfl": ":material/sports_football:", "nhl": ":material/sports_hockey:"}.get(
        league, ":material/sports_basketball:")
    st.subheader(f"{icon} {cfg['label']}", divider="orange")
    v = v.drop_duplicates("game_id", keep="last")
    conf = v["home_win_prob"].where(v["home_win_prob"] >= 0.5, 1 - v["home_win_prob"])
    top = v.assign(_c=conf).sort_values("_c", ascending=False)
    shown = top.head(8) if league == "ncaab" else top
    st.markdown(cards.cards_html(shown, cards.league_card), unsafe_allow_html=True)
    if len(top) > len(shown):
        st.caption(f"Most confident {len(shown)} of {len(top)} games - all of them on More Leagues.")

# ---------------------------------------------------------------- soccer goals top 10
st.subheader(":material/sports_soccer: Soccer goals - Top 10", divider="orange")
g = _goals()
if g.empty:
    st.caption("No soccer data yet.")
else:
    from nba_edge.leagues.goals import MARKETS, top_picks
    top = top_picks(g, [target], now=now if upcoming_only else None)
    if top.empty:
        st.caption("No fixture passes 5 of 6 screens for this day.")
    else:
        shown = N.rows(top)          # team and league names as on SportyBet
        st.dataframe(pd.DataFrame({
            "Match": shown["home_name"] + " vs " + shown["away_name"],
            "Kick-off (Ghana)": top["t"].map(kickoff_gh),
            "Pick": top["best"].map(MARKETS), "Estimate": top["best_prob"],
            "Competition": top["league"].map(N.competition)}),
            hide_index=True, width="stretch", column_config={
                "Estimate": st.column_config.ProgressColumn(format="percent", min_value=0, max_value=1)})
        st.caption("Full reports, market check and track record on the Goals Screener page.")
