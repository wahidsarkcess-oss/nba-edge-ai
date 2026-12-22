import altair as alt
import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.markets.compare import latest_market_by_bookmaker
from nba_edge.markets.ingest import load_quotes, refresh_status
from nba_edge.markets.markets import MARKETS, label
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import ghana

st.caption("Explore stored odds snapshots. Decimal odds; implied probability = 1 / odds. No-vig probabilities are "
           "shown only for complete two-way markets. Informational only.")

q = load_quotes()
q = q[q["effective_game_id"].notna()]
if q.empty:
    st.info("No mapped odds stored yet. Refresh odds on the Market Dashboard.", icon=":material/query_stats:")
    st.stop()
stt = refresh_status()
if stt["stale"]:
    st.warning("Latest odds capture is older than the freshness threshold - these are historical prices, not live.",
               icon=":material/schedule:")

from nba_edge.db import read_sql  # noqa: E402

fx = read_sql("SELECT game_id, game_date, away_team || ' @ ' || home_team AS game, tipoff_utc, status FROM fixtures "
              "WHERE game_id IN (SELECT DISTINCT game_id FROM market_quotes WHERE game_id IS NOT NULL) "
              "OR game_id IN (SELECT game_id FROM market_event_mappings) ORDER BY tipoff_utc DESC")
fx["game"] = fx["game"].map(N.home_first)
has_total = set(q.loc[q["market_key"] == "total", "effective_game_id"])
labels = {r.game_id: f"{r.game_date} · {r.game} ({r.status})" + (" · O/U" if r.game_id in has_total else "")
          for r in fx.itertuples()}
gid = st.selectbox("Game", list(labels), format_func=labels.get, key="ox_game")
g = q[q["effective_game_id"] == gid]
f = fx.set_index("game_id").loc[gid]

with st.container(horizontal=True, vertical_alignment="bottom"):
    mkey = st.segmented_control("Market", sorted(g["market_key"].unique()), default=sorted(g["market_key"].unique())[0],
                                format_func=label, key="ox_market")
    books = sorted(g["bookmaker"].unique())
    book = st.selectbox("Bookmaker", ["All bookmakers", *books], key="ox_book", width=240)
    pre_only = st.toggle("Pre-tipoff snapshots only", value=True, key="ox_pre")

if not mkey:
    st.stop()
st.subheader(f"{f['game']} · {label(mkey)}", divider="orange")
st.caption(f"Tip-off {kickoff_gh(f['tipoff_utc'])} (Ghana time) · fixture status {f['status']}")
latest = latest_market_by_bookmaker(g, mkey, pre_tipoff_only=pre_only)
if book != "All bookmakers":
    latest = [b for b in latest if b["bookmaker"] == book]
if not latest:
    st.info("No snapshots for this selection" + (" before tipoff." if pre_only else "."), icon=":material/info:")
else:
    sels = MARKETS[mkey]["selections"]
    rows = []
    for b in latest:
        s = b["summary"]
        row = {"bookmaker": b["bookmaker"], "captured": kickoff_gh(b["captured_at_utc"]), "status": s["status"]}
        for sel in sels:
            qd = b["quotes"].get(sel)
            row[f"{sel}_odds"] = qd["decimal_odds"] if qd else None
            row[f"{sel}_line"] = qd["line"] if qd else None
            row[f"{sel}_implied"] = s["implied"].get(sel)
            row[f"{sel}_no_vig"] = s["no_vig"][sel] if s["no_vig"] else None
        row["overround"] = s["overround"]
        row["note"] = s["problem"] or ""
        rows.append(row)
    df = pd.DataFrame(rows)
    if not MARKETS[mkey]["has_line"]:
        df = df.drop(columns=[c for c in df.columns if c.endswith("_line")])
    st.dataframe(df, hide_index=True, width="stretch", alt="Latest odds by bookmaker",
                 column_config={**{c: st.column_config.NumberColumn(format="%.3f") for c in df.columns
                                   if c.endswith(("_odds", "_implied", "_no_vig")) or c == "overround"},
                                "captured": "Captured (Ghana)"})

st.subheader("Snapshot history", divider="gray")
hist = g[g["market_key"] == mkey]
if pre_only:
    hist = hist[hist["pre_tipoff"] == 1]
if book != "All bookmakers":
    hist = hist[hist["bookmaker"] == book]
if hist.empty:
    st.caption("No history for this selection.")
else:
    chart = hist.assign(captured=pd.to_datetime(hist["captured_at_utc"]), series=hist["bookmaker"] + " · " + hist["selection"])
    st.altair_chart(alt.Chart(chart).mark_line(point=True).encode(
        x=alt.X("captured:T", title="Captured (Ghana)"), y=alt.Y("decimal_odds:Q", title="Decimal odds",
                                                               scale=alt.Scale(zero=False)),
        color=alt.Color("series:N", legend=alt.Legend(orient="bottom", title=None)),
        tooltip=[alt.Tooltip("bookmaker:N"), alt.Tooltip("selection:N"), alt.Tooltip("line:Q"),
                 alt.Tooltip("decimal_odds:Q", format=".3f"), alt.Tooltip("captured_at_utc:N")]), height=280,
        alt="Odds history")
    hist = hist.sort_values("captured_at_utc", ascending=False)
    st.dataframe(hist.assign(captured=ghana.times(hist["captured_at_utc"]))[
        ["captured", "bookmaker", "selection", "line", "decimal_odds", "implied_probability", "market_name",
         "provider_selection", "provider", "snapshot_id", "pre_tipoff", "mapping"]], hide_index=True, width="stretch",
        height=280, alt="Snapshot history", column_config={"captured": "Captured (Ghana)"})
