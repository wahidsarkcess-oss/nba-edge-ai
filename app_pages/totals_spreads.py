import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.active_models import champion_banner, short_version
from nba_edge.markets.lines import lines_vs_model, summary
from nba_edge.ui import ghana

st.warning("**Informational only - not a betting recommendation.** Probabilities come from a normal approximation "
           "of the model's score interval, not from a model trained on these markets. Lines move on information the "
           "model does not have, and the live record is still small.", icon=":material/info:")
st.caption("Saved predictions (never recalculated) against game totals and point spreads. Decision-time = line "
           "available when the prediction was made; After prediction = captured later (the model did not see it). "
           "Spread lines are from the team's side (home -6.5 = home favoured by 6.5). EV = p x odds - 1 per unit.")
st.caption(f"Active model per market: **{champion_banner()}**. Totals come from the active TOTALS model's own "
           "prediction (games predicted before it took over keep the model that predicted them); spreads from the "
           "legacy prediction. The *Model* column names the version behind each projection.")


@st.cache_data(ttl=600, show_spinner=False)
def _load():
    return lines_vs_model()


df = _load()
if df.empty:
    st.info("No totals or spread lines matched to saved predictions yet. Totals come from the ESPN odds feed "
            "(DraftKings); spreads from both odds feeds.", icon=":material/info:")
    st.stop()

with st.container(horizontal=True, vertical_alignment="bottom"):
    market = st.segmented_control("Market", ["total", "spread"], default="total", key="ts_market",
                                  format_func={"total": "Game total (over/under)", "spread": "Point spread"}.get)
    status = st.segmented_control("Games", ["Upcoming", "Settled", "All"], default="Upcoming", key="ts_status")
    books = sorted(df.loc[df["market"] == (market or "total"), "bookmaker"].unique())
    book = st.selectbox("Bookmaker", ["All bookmakers", *books], key="ts_book", width=240)
if not market:
    st.stop()

v = df[df["market"] == market].assign(model=lambda d: d["model_version"].map(short_version))
if status == "Upcoming":
    v = v[v["result"].isna()]
elif status == "Settled":
    v = v[v["result"].notna()]
if book != "All bookmakers":
    v = v[v["bookmaker"] == book]

a, b = ("over", "under") if market == "total" else ("home", "away")
s = summary(df[df["market"] == market])
with st.container(horizontal=True):
    st.metric("Games with lines", v["prediction_id"].nunique(), border=True)
    if len(s):
        graded, hits = int(s["graded"].sum()), int(s["lean_correct"].sum())
        st.metric("Settled: model lean correct", f"{hits}/{graded}", f"{hits / graded:.0%}" if graded else None,
                  delta_color="off", border=True)
    else:
        st.metric("Settled: model lean correct", "-", border=True)

cols = ["game_date", "game_full", "model", "bookmaker", "line", "model_projection", "model_edge_pts", "model_lean", "lean_prob",
        f"p_model_{a}", f"p_novig_{a}", f"odds_{a}", f"odds_{b}", f"ev_{a}", f"ev_{b}", "odds_basis",
        "captured_at_utc", "actual", "result", "lean_correct"]
v = v.sort_values(["game_date", "game_full", "bookmaker"])
v = v.assign(game_full=v["game_full"].map(N.home_first), captured_at_utc=ghana.times(v["captured_at_utc"]))
st.dataframe(
    v[cols], hide_index=True, width="stretch",
    column_config={
        "game_date": "US date", "game_full": "Game", "model": "Model", "bookmaker": "Bookmaker",
        "line": st.column_config.NumberColumn("Line", format="%.1f",
                                              help="Total points line, or the home team's spread"),
        "model_projection": st.column_config.NumberColumn(
            "Model total" if market == "total" else "Model margin (home)", format="%.1f"),
        "model_edge_pts": st.column_config.NumberColumn(
            "Model - line" if market == "total" else "Margin + home line", format="%+.1f"),
        "model_lean": "Model lean", "lean_prob": st.column_config.ProgressColumn("Lean prob.", format="percent",
                                                                                min_value=0, max_value=1),
        f"p_model_{a}": st.column_config.NumberColumn(f"Model P({a})", format="percent"),
        f"p_novig_{a}": st.column_config.NumberColumn(f"No-vig P({a})", format="percent"),
        f"odds_{a}": st.column_config.NumberColumn(f"Odds {a}", format="%.2f"),
        f"odds_{b}": st.column_config.NumberColumn(f"Odds {b}", format="%.2f"),
        f"ev_{a}": st.column_config.NumberColumn(f"EV {a}", format="%+.3f"),
        f"ev_{b}": st.column_config.NumberColumn(f"EV {b}", format="%+.3f"),
        "odds_basis": "Odds basis", "captured_at_utc": "Captured (Ghana)",
        "actual": st.column_config.NumberColumn("Actual", format="%.0f"), "result": "Result",
        "lean_correct": st.column_config.CheckboxColumn("Lean correct"),
    })
if len(s):
    st.caption("Settled record by odds basis (pushes excluded; one grade per game):")
    st.dataframe(s, hide_index=True, column_config={"hit_rate": st.column_config.NumberColumn(format="percent")})
