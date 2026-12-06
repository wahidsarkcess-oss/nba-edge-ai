"""Performance Record: the public track record of the active model in each market, from immutable settlement
records. Customer-facing: no internal diagnostics."""

import pandas as pd
import streamlit as st

from nba_edge import access
from nba_edge import intelligence as I
from nba_edge import live_performance as LP
from nba_edge.teams import full_name
from nba_edge.ui import intel as U

access.require("performance_record")

st.caption("Every prediction is recorded before tip-off and settled once against the official final score; records "
           "are never edited afterwards. Each market is reported on its own, for the model currently serving it. "
           "Sample sizes are shown beside every figure.")

rec, ctx = U.load()
champs = U.champions()
pub = I.public_record(rec, champs)

for r in pub.to_dict(orient="records"):
    market = r["market"]
    with st.container(border=True):
        since = f" · {r['first_game']} to {r['last_game']}" if r["first_game"] else ""
        st.markdown(f"**{U.market_label(market)}** · model {r['model_version']}{since}")
        if not r["settled"]:
            st.caption("No settled predictions for this model yet - its record starts with its first finished game.")
            continue
        items = [("Accuracy", r["accuracy"], r["accuracy_n"]),
                 ("Brier score", r["brier"], r["prob_n"], "num", "Lower is better; 0.25 = coin flip.")]
        if market != "moneyline":
            items.append(("Avg. error (pts)", r["mae"], r["error_n"], "pts",
                          "Mean absolute error of the projected " + ("margin." if market == "spread" else "total.")))
        if r["bets"]:
            items.append(("ROI (flat 1u)", r["roi"], r["bets"], "pct", "Only selections with a verified price."))
        with st.container(horizontal=True):
            st.metric(f"Record (W-L-P) · n={r['settled']:,}", r["record"], border=True)
            for it in items:
                U.stat(*it)
        with st.expander("Calibration"):
            U.calibration_chart(LP.calibration(rec, market, r["model_version"]))

st.markdown("**Latest settled predictions**")
if rec.empty:
    U.no_data("No settled predictions yet.")
else:
    act = pd.concat([rec[(rec["market"] == m) & (rec["model_version"] == champs[m]["version"])] for m in I.MARKETS])
    act = act.merge(ctx[["game_id", "home_team", "away_team"]], on="game_id", how="left")
    act = act.sort_values(["game_date", "game_id"], ascending=False).head(30)
    show = pd.DataFrame({
        "Date": act["game_date"].dt.date,
        "Game": [f"{full_name(a)} @ {full_name(h)}" for a, h in zip(act["away_team"], act["home_team"])],
        "Market": act["market"].map(U.market_label),
        "Pick": [f"{s}" + (f" {line:+g}" if m == "spread" and pd.notna(line) else
                           (f" {line:g}" if m == "total" and pd.notna(line) else ""))
                 if s else "no line" for s, line, m in zip(act["selection"], act["line"], act["market"])],
        "Probability": act["model_prob"], "Final": [f"{int(a)}-{int(h)}" for a, h in zip(act["away_pts"], act["home_pts"])],
        "Result": act["result"].fillna("not graded")})
    st.dataframe(show, hide_index=True, width="stretch",
                 column_config={"Probability": st.column_config.NumberColumn(format="percent")})

with st.expander("Methodology"):
    st.markdown(
        "- **Accuracy**: share of graded predictions that were right (pushes and predictions without a line are not "
        "graded).\n- **Brier score**: mean squared error of the stated probability (lower is better).\n"
        "- **ROI**: flat 1 unit per selection, only where a verified bookmaker price existed at prediction time; no "
        "price is filled in later.\n- One record per game and market (the model's first prediction for the game).\n"
        "- Past performance does not guarantee future results. Informational only - not betting advice.")
