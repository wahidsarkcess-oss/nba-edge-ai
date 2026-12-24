"""Today across every sport on one phone-friendly page: NBA, other leagues' and tennis picks and the soccer goals Top 10."""

from datetime import UTC, datetime, timedelta
from zoneinfo import ZoneInfo

import pandas as pd
import streamlit as st

from nba_edge.db import read_sql
from nba_edge.leagues import LEAGUES, playable
from nba_edge.leagues.picks import pick_of
from nba_edge.ui import cards, ghana, slip
from nba_edge.ui import data as D
from nba_edge.ui import terminal_view as V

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


def _winner(r: dict) -> list[tuple[str, str]]:
    """The card's pick in the Accumulator Builder: (key, side)."""
    return [(f"{r.get('league') or 'nba'}:{r['game_id']}:pick", pick_of(r)[0])]


def _points(r: dict) -> list[tuple[str, str]]:
    return [(f"{r['league']}:{r['game_id']}:points", str(r["play"]).lower().replace(" ", ""))]


def _goal(r: dict) -> list[tuple[str, str]]:
    return [(f"{r['league']}:{r['game_id']}:{r['best']}", r["best"])]


nba, lg, room = _on_day(_nba()), _leagues(), []
nba = nba.drop_duplicates("game_id", keep="last") if len(nba) else nba   # latest model version per game
other = {k: _on_day(lg[lg["league"] == k]).drop_duplicates("game_id", keep="last") if len(lg) else lg
         for k in ("nfl", "nhl", "ncaab")}
courts = V.tennis(V.key())
courts = _on_day(courts[courts["time_known"] == 1])
games = {"NBA": len(nba)} | {LEAGUES[k]["label"]: len(v) for k, v in other.items()} | {"Tennis": len(courts)}
options = ["All", *(k for k, n in games.items() if n), "Football"]
if st.session_state.get("td_show") not in options:            # a sport without games on the other day
    st.session_state["td_show"] = "All"
show = st.pills("Show", options, key="td_show", required=True, label_visibility="collapsed",
                format_func=lambda k: f"{k} · {games[k]}" if k in games else k)

# ---------------------------------------------------------------- NBA
if len(nba) and show in ("All", "NBA"):
    st.subheader(":material/sports_basketball: NBA", divider="orange")
    nba = _combined(D.with_label_rates(nba, D.db_key()))
    room += slip.card_list(nba, cards.prediction_card, _winner, "nba")
    if nba["_combined"].any():
        st.caption("Upcoming games with bookmaker odds show the combined chance: mostly the odds, partly the model. "
                   "It has predicted winners better than the model alone so far.")
elif nba.empty and show == "All":
    st.caption("No NBA predictions for this day yet (made about 24 hours before tip-off).")

# ---------------------------------------------------------------- other leagues (two-way)
for league, v in other.items():
    cfg = LEAGUES[league]
    if v.empty or show not in ("All", cfg["label"]):
        continue
    icon = {"nfl": ":material/sports_football:", "nhl": ":material/sports_hockey:"}.get(
        league, ":material/sports_basketball:")
    st.subheader(f"{icon} {cfg['label']}", divider="orange")
    conf = v["home_win_prob"].where(v["home_win_prob"] >= 0.5, 1 - v["home_win_prob"])
    if league in playable.LEAGUES:   # SportyBet locks the surest winners: the clearest Over/Under picks come first
        top = playable.add(v).assign(_c=conf).sort_values(["play_lean", "_c"], ascending=False)
        shown, card, pick = top.head(6) if show == "All" else top, cards.playable_card, _points
        st.caption("SportyBet locks the winner when one team is almost sure to win, so each game also gets an "
                   f"Over/Under pick once the bookmaker's line is out, {playable.STEP} points safer than that line. "
                   "About 2 out of 3 land. If SportyBet doesn't list the line, take the nearest.")
    else:
        top = shown = v.assign(_c=conf).sort_values("_c", ascending=False)
        card, pick = cards.league_card, _winner
    room += slip.card_list(shown, card, pick, league)
    if len(top) > len(shown):
        st.caption(f"The {len(shown)} clearest of {len(top)} games. Tap {cfg['label']} at the top to see them all.")

# ---------------------------------------------------------------- tennis
if len(courts) and show in ("All", "Tennis"):
    st.subheader(":material/sports_tennis: Tennis", divider="orange")
    top = courts.sort_values("prob", ascending=False, kind="stable")
    room += slip.card_list(top.head(6) if show == "All" else top, cards.tennis_card, _winner, "td_tennis")
    if show == "All" and len(top) > 6:
        st.caption(f"The 6 surest of {len(top)} matches. Tap Tennis at the top to see them all.")

# ---------------------------------------------------------------- soccer goals top 10
if show in ("All", "Football"):
    st.subheader(":material/sports_soccer: Soccer goals - Top 10", divider="orange")
    g = V.goals(V.key())
    if g.empty:
        st.caption("No soccer data yet.")
    else:
        from nba_edge.leagues.goals import top_picks
        top = top_picks(g, [target], now=now if upcoming_only else None)
        if top.empty:
            st.caption("No fixture passes 5 of 6 screens for this day.")
        else:
            room += slip.card_list(top.assign(rank=range(1, len(top) + 1)), cards.goal_card, _goal, "goals", 10)
            st.caption("Full reports, market check and track record on the Goals Screener page.")

slip.add_buttons(room, lambda: V.acc_pool(V.key(), V.POOL_DAYS))
