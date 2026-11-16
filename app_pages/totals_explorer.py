"""NBA Totals Explorer: stored bookmaker Over/Under markets, read-only."""

import pandas as pd
import streamlit as st

from nba_edge.config import get_db_path
from nba_edge.totals import explorer as X

OVER_COLOR, UNDER_COLOR = "#1a9e6f", "#7b5cd6"
FRESH_COLOR = {X.FRESH: "#1a9e6f", X.STALE: "#d08700", X.UNAVAILABLE: "#8a8a8a"}

st.caption("Stored bookmaker Over/Under (total points) markets. OVER and UNDER are paired only within one bookmaker "
           "snapshot and the exact same line. Decimal odds. Read-only: nothing is fetched or imported here. The best "
           "price is a comparison of quoted prices, not a prediction or recommendation.")


@st.cache_data(show_spinner="Reading stored totals markets…", ttl=60)
def _load(db: str) -> dict:
    return X.overview(db)


data = _load(str(get_db_path()))
latest, best, move = data["latest"], data["best"], data["movement"]

if latest.empty:
    st.info("No NBA totals odds are stored yet. Totals appear here after a validated capture or CSV file has been "
            "imported into this database through the approved import workflow (an archived capture is not shown "
            "until it is imported).", title="No totals markets", icon=":material/scoreboard:")
    st.stop()

# ---------------------------------------------------------------- freshness and headline numbers
age = None
if data["last_observed_utc"]:
    age = (pd.Timestamp.now(tz="UTC") - pd.Timestamp(data["last_observed_utc"])).total_seconds() / 60
with st.container(horizontal=True):
    st.metric("Games", latest["game_id"].nunique(), border=True, icon=":material/sports_basketball:")
    st.metric("Bookmakers", latest["bookmaker"].nunique(), border=True, icon=":material/storefront:")
    st.metric("Lines", len(latest[["game_id", "market_key", "line"]].drop_duplicates()), border=True,
              icon=":material/straighten:")
    st.metric("Latest observation (UTC)", data["last_observed_utc"] or "-", border=True, icon=":material/schedule:")
if age is None or age > data["stale_minutes"]:
    st.warning(f"The latest stored totals observation is older than {data['stale_minutes']} minutes - these are "
               "historical prices, not live odds.", icon=":material/history:")
else:
    st.badge(f"Fresh: last observation {age:.0f} min ago", icon=":material/check_circle:", color="green")

# ---------------------------------------------------------------- filters
period = st.segmented_control("Market period", list(X.PERIODS.values()), default="Full game", key="tx_period")
st.caption("Quarter totals are not a stored market and are not shown. Full-game and first-half totals are never mixed.")
view = latest[latest["period"] == (period or "Full game")]
if view.empty:
    st.info(f"No {(period or 'Full game').lower()} totals markets are stored.", icon=":material/info:")
    st.stop()

with st.container(horizontal=True, vertical_alignment="bottom"):
    dates = sorted(view["game_date"].dropna().unique(), reverse=True)
    day = st.selectbox("Game date", ["All dates", *dates], key="tx_date", width=170)
    if day != "All dates":
        view = view[view["game_date"] == day]
    games = view.drop_duplicates("game_id").set_index("game_id")["matchup"].to_dict()
    game = st.selectbox("Matchup", ["All games", *games], format_func=lambda g: games.get(g, g), key="tx_game",
                        width=240)
    books = sorted(view["bookmaker"].unique())
    chosen = st.multiselect("Bookmaker", books, key="tx_books", placeholder="All bookmakers", width=320)
    statuses = ["All", "Complete", "Incomplete or invalid"]
    status = st.selectbox("Market status", statuses, key="tx_status", width=190)
    lines = sorted(view["line"].dropna().unique())
    line = st.selectbox("Total line", ["All lines", *lines], key="tx_line", width=130)
    search = st.text_input("Search team or game ID", key="tx_search", width=210)

if game != "All games":
    view = view[view["game_id"] == game]
if chosen:
    view = view[view["bookmaker"].isin(chosen)]
if status == "Complete":
    view = view[view["status"] == X.COMPLETE]
elif status == "Incomplete or invalid":
    view = view[view["status"] != X.COMPLETE]
if line != "All lines":
    view = view[view["line"] == line]
if search.strip():
    s = search.strip().lower()
    view = view[view["matchup"].str.lower().str.contains(s, regex=False)
                | view["game_id"].astype(str).str.contains(s, regex=False)]
if view.empty:
    st.info("No NBA totals odds are currently available for this selection.", icon=":material/filter_alt_off:")
    st.stop()


def _styled(df: pd.DataFrame):
    sty = df.style
    for col, color in (("OVER odds", OVER_COLOR), ("Best OVER", OVER_COLOR), ("UNDER odds", UNDER_COLOR),
                       ("Best UNDER", UNDER_COLOR)):
        if col in df.columns:
            sty = sty.map(lambda v, c=color: f"color: {c}; font-weight: 700" if pd.notna(v) else "", subset=[col])
    if "Freshness" in df.columns:
        sty = sty.map(lambda v: f"color: {FRESH_COLOR.get(v, '')}; font-weight: 600", subset=["Freshness"])
    return sty


# ---------------------------------------------------------------- main comparison table
st.subheader("Over/Under by bookmaker", divider="gray")
table = view.rename(columns={"matchup": "Game", "tipoff_utc": "Tip-off (UTC)", "bookmaker": "Bookmaker",
                             "line": "Total line", "over_odds": "OVER odds", "under_odds": "UNDER odds",
                             "observed_at_utc": "Last updated (UTC)", "freshness": "Freshness",
                             "status": "Market status", "captured_at_utc": "Captured (UTC)"})
cols = ["Game", "Tip-off (UTC)", "Bookmaker", "Total line", "OVER odds", "UNDER odds", "Last updated (UTC)",
        "Freshness", "Market status", "Captured (UTC)"]
st.dataframe(_styled(table[cols]), hide_index=True, width="stretch", alt="Over/Under prices by bookmaker",
             column_config={"Total line": st.column_config.NumberColumn(format="%.1f"),
                            "OVER odds": st.column_config.NumberColumn(format="%.2f", help="Decimal odds for OVER"),
                            "UNDER odds": st.column_config.NumberColumn(format="%.2f", help="Decimal odds for UNDER"),
                            "Bookmaker": st.column_config.TextColumn(help="provider : region : bookmaker")})
st.caption("Empty prices mean the side was not quoted or failed validation (see Market status). Bookmaker = provider : "
           "region : brand; '-' means the source did not state a region.")

# ---------------------------------------------------------------- best prices per exact line
st.subheader("Best available prices per line", divider="gray")
b = best[best["game_id"].isin(view["game_id"]) & (best["period"] == (period or "Full game"))]
if line != "All lines":
    b = b[b["line"] == line]
if b.empty:
    st.caption("No line has a complete two-sided price from a verified bookmaker in this selection.")
else:
    bt = b.rename(columns={"matchup": "Game", "line": "Total line", "best_over": "Best OVER",
                           "best_over_by": "OVER bookmaker", "best_under": "Best UNDER",
                           "best_under_by": "UNDER bookmaker", "complete_bookmakers": "Complete bookmakers"})
    bcols = ["Game", "Total line", "Best OVER", "OVER bookmaker", "Best UNDER", "UNDER bookmaker", "Complete bookmakers"]
    st.dataframe(_styled(bt[bcols]), hide_index=True, width="stretch", alt="Best prices per line",
                 column_config={"Total line": st.column_config.NumberColumn(format="%.1f"),
                                "Best OVER": st.column_config.NumberColumn(format="%.2f"),
                                "Best UNDER": st.column_config.NumberColumn(format="%.2f")})
    st.caption("Compared only across bookmakers quoting the identical line. A higher price is not a guaranteed or "
               "likely win.")

# ---------------------------------------------------------------- movement
st.subheader("Market movement", divider="gray")
m = move[move["game_id"].isin(view["game_id"]) & move["bookmaker"].isin(view["bookmaker"])
         & (move["period"] == (period or "Full game"))]
if m.empty:
    st.caption("Insufficient history.")
else:
    mt = m.rename(columns={"matchup": "Game", "bookmaker": "Bookmaker", "observations": "Observations",
                           "opening_observed_at_utc": "Opening (UTC)", "opening_line": "Opening line",
                           "opening_over": "Opening OVER", "opening_under": "Opening UNDER",
                           "latest_observed_at_utc": "Latest (UTC)", "latest_line": "Latest line",
                           "latest_over": "Latest OVER", "latest_under": "Latest UNDER", "line_move": "Line move",
                           "over_move": "OVER move", "under_move": "UNDER move", "history": "History"})
    st.dataframe(mt[["Game", "Bookmaker", "Observations", "Opening (UTC)", "Opening line", "Opening OVER",
                     "Opening UNDER", "Latest (UTC)", "Latest line", "Latest OVER", "Latest UNDER", "Line move",
                     "OVER move", "UNDER move", "History"]], hide_index=True, width="stretch", alt="Line movement",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                ("Opening OVER", "Opening UNDER", "Latest OVER", "Latest UNDER", "OVER move",
                                 "UNDER move")})
    st.caption("Opening and latest complete pre-tipoff markets per bookmaker, by observation time. Price movement is "
               "shown only when the line is unchanged. One observation means 'Insufficient history'.")

# ---------------------------------------------------------------- market detail
st.subheader("Market detail", divider="gray")
glabels = view.drop_duplicates("game_id").set_index("game_id")
gsel = st.selectbox("Fixture", list(glabels.index), key="tx_detail",
                    format_func=lambda g: f"{glabels.loc[g, 'matchup']} · tip-off {glabels.loc[g, 'tipoff_utc']} UTC")
pairs = data["pairs"]
for pkey, plabel in X.PERIODS.items():
    d = latest[(latest["game_id"] == gsel) & (latest["market_key"] == pkey)]
    with st.expander(f"{plabel} totals", expanded=pkey == "total"):
        if d.empty:
            st.caption(f"No {plabel.lower()} totals odds are currently available for this fixture.")
            continue
        for ln, dl in d.groupby("line", dropna=False):
            st.markdown(f"**Line {ln:.1f}**" if pd.notna(ln) else "**Line missing**")
            st.dataframe(_styled(dl.rename(columns={"bookmaker": "Bookmaker", "over_odds": "OVER odds",
                                                    "under_odds": "UNDER odds", "observed_at_utc": "Last updated (UTC)",
                                                    "freshness": "Freshness", "status": "Market status",
                                                    "provider": "Provider", "snapshot_id": "Snapshot"})
                                 [["Bookmaker", "OVER odds", "UNDER odds", "Last updated (UTC)", "Freshness",
                                   "Market status", "Provider", "Snapshot"]]),
                         hide_index=True, width="stretch", alt=f"{plabel} line {ln}",
                         column_config={"OVER odds": st.column_config.NumberColumn(format="%.2f"),
                                        "UNDER odds": st.column_config.NumberColumn(format="%.2f")})
        n = len(pairs[(pairs["game_id"] == gsel) & (pairs["market_key"] == pkey)])
        st.caption(f"{n} stored snapshot row(s) for this fixture and period; the latest per bookmaker and line is shown.")
for name in X.UNSUPPORTED_PERIODS:
    st.caption(f"{name}: not available - not a stored market.")
