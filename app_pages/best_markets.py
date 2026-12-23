"""Best Markets: the strongest Over/Under lines for upcoming football and NBA games on one phone-friendly page."""

import html
from datetime import UTC, datetime, timedelta

import pandas as pd
import streamlit as st

from nba_edge import best_markets as B
from nba_edge import price_check
from nba_edge import sportybet_names as N
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import fresh, slip
from nba_edge.ui import terminal_view as V

fresh.reloaded(price_check)   # Streamlit Cloud keeps old modules after an update; Best Markets reads its odds here
B = fresh.reloaded(B)

now = datetime.now(UTC)

st.caption("Only the lines most likely to land. Pick the lowest chance you accept: each game then shows the "
           "**tightest line that still clears it** (for example Over 1.5 instead of Over 0.5), because that one pays "
           "more. **A likely result is not a guaranteed one, and not automatically good value.** Informational only - "
           "not betting advice.")


@st.cache_data(ttl=600, show_spinner=False)
def _football() -> pd.DataFrame:
    df = V.goals(V.key())
    if df.empty:
        return df
    keep = ["league", "game_id", "t", "status", "home_name", "away_name", "home_score", "away_score", "total_line",
            "total_over", "total_under", "updated_at", "est_over", "est_under", "p_o05", "p_o15", "p_o25", "p_u35", "p_u45", "p_u55"]
    return df.loc[df["t"] >= pd.Timestamp(datetime.now(UTC) - timedelta(days=366)), keep]


@st.cache_data(ttl=300, show_spinner=False)
def _nba() -> pd.DataFrame:
    return B.nba_games()


@st.cache_data(ttl=300, show_spinner="Looking for the likeliest lines...")
def _picks(db: str, sport: str, bar: float, lines: list[str] | None) -> pd.DataFrame:
    parts = [B.football_picks(_football(), bar, lines)] if sport != "NBA" else []
    if sport != "Football" and len(games := _nba()):
        parts.append(B.nba_picks(games, bar))
    parts = [p for p in parts if len(p)]
    return pd.concat(parts, ignore_index=True) if parts else pd.DataFrame(columns=[*B.COLUMNS, "won"])


with st.container(horizontal=True, vertical_alignment="bottom"):
    sport = st.segmented_control("Sport", ["All", "Football", "NBA"], default="All", key="bm_sport") or "All"
    window = st.segmented_control("When", ["24 hours", "3 days", "7 days"], default="24 hours",
                                  key="bm_when") or "24 hours"
bar = st.select_slider("Lowest chance", options=list(B.BARS), value=B.DEFAULT_BAR,
                       format_func=lambda x: f"{x:.0%}", key="bm_bar")
lines = None
if sport != "NBA":
    lines = st.multiselect("Goal lines", list(B.GOALS), format_func=lambda m: B.GOALS[m][0],
                           placeholder="All goal lines", key="bm_lines",
                           help="Choose Under 2.5 here to see only that line. It rarely reaches 80%, so lower the "
                                "chance to 60-70% to find matches.") or None

picks = _picks(V.key(), sport, bar, lines)
up = B.upcoming(picks, now, {"24 hours": 24, "3 days": 72, "7 days": 168}[window])


def _card(g: pd.DataFrame) -> str:
    r = g.iloc[0].to_dict()
    if r["sport"] == "Football":                                  # team and league names as on SportyBet
        name, comp = N.text(r["league"], r["match"], r["match"]), N.competition(r["league"])
        find = N.find(r["league"], r["match"], "Over/Under")
    else:
        name, comp = N.home_first(r["match"]), "NBA"
        find = N.find("nba", name)
    basis = {"odds": "from bookmaker odds", "average": "from league average", "model": "from the app's model"}[r["basis"]]
    stats = ""
    for p in g.to_dict(orient="records"):
        price = "" if pd.isna(p["price"]) else f" · bookmaker {p['price']:.2f}"
        stats += (f'<div class="edge-stat"><div class="k">{html.escape(p["label"])}</div>'
                  f'<div class="v">{p["prob"]:.0%}</div>'
                  f'<div class="edge-meta">needs odds above {B.fair_odds(p["prob"]):.2f}{price}</div></div>')
    return (f'<div class="edge-card"><div class="edge-card-head"><div>'
            f'<div class="edge-teams">{html.escape(str(name))}</div>'
            f'<div class="edge-meta">{html.escape(comp)} · {html.escape(kickoff_gh(r["t"]))} (Ghana time) · {basis}</div>'
            f'</div></div><div class="edge-stats edge-stats-2">{stats}</div>'
            f'<div class="edge-meta">{html.escape(find)}</div></div>')


def _legs(r: dict) -> list[tuple[str, str]]:
    """The card's lines in the Accumulator Builder, which has these football lines but no NBA totals: (key, side)."""
    lines = [(p, f"{p['side'][0]}{p['line']:g}".replace(".", "")) for p in r["lines"].to_dict("records")]     # o15
    return [(f"{p['league']}:{p['game_id']}:{market}", market) for p, market in lines if p["sport"] == "Football"]


room = []
matches = [g for _, g in up.groupby(["t", "sport", "league", "game_id"], sort=False)]
if not matches:
    st.info("No game in this period has a line above this chance. Try a lower chance or a longer period.",
            icon=":material/info:")
else:
    st.caption(f"{len(matches)} game(s), {len(up)} line(s). **Needs odds above** is the break-even price: at lower "
               "odds the bet loses money over time even if the chance is right.")
    room = slip.card_list(pd.DataFrame({"lines": matches}), lambda r: _card(r["lines"]), _legs, "bm")

st.subheader("Has this worked before?", divider="orange")
rec = B.record(picks, now - timedelta(days=365))
if rec.empty:
    st.caption("No finished games to check with these choices yet.")
else:
    st.caption(f"The same rule at {bar:.0%} on finished games from the last 12 months, using only what was known "
               "before each game. NBA results start in November 2026, so that sample is still small.")
    st.dataframe(rec, hide_index=True, width="stretch", column_config={
        "market": "Line", "basis": st.column_config.TextColumn("Chance from", help="odds = bookmaker odds, average = "
                                                               "league scoring average, model = the app's NBA model"),
        "picks": st.column_config.NumberColumn("Picks"),
        "landed": st.column_config.NumberColumn("Landed", format="percent"),
        "avg_chance": st.column_config.NumberColumn("Stated chance", format="percent")})
st.caption("Chances come from bookmaker odds (margin removed) when recent ones are stored, the same as on Price Check. "
           "Otherwise football uses the competition's scoring average and the NBA uses the app's own model, which have "
           "been less accurate. The Accumulator Builder always shows the Goals Screener's own estimate, so its chance for "
           "the same line can differ a little. Combining picks lowers the chance quickly: five picks at 80% all land "
           "about 33% of the time if they are unrelated.")
slip.add_buttons(room, lambda: V.acc_pool(V.key(), V.POOL_DAYS))
