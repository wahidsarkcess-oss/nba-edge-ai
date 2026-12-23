"""Prediction Terminal - Predictions: every stored NBA and football prediction for the chosen days, with win (and
draw) chances, predicted score and total, confidence, how far the models agree, lineup status and warnings.
Graded games show their final score. Stored records only."""

import importlib

import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge import terminal as T
from nba_edge.mixed_slip import kickoff_gh
from nba_edge.ui import ghana, glass, slip
from nba_edge.ui import terminal_view as V

if not hasattr(T, "headline_prob"):   # Streamlit Cloud kept the modules from before an update: load the new files once
    T = importlib.reload(T)
if not hasattr(V, "combined_record"):
    V = importlib.reload(V)
db = V.key()
today = T.et_day()

with st.container(horizontal=True, vertical_alignment="bottom"):
    span = st.segmented_control("Days", ["Yesterday", "Today", "Tomorrow", "Next 3 days"], default="Today",
                                key="term_pr_days")
    sport = st.segmented_control("Sport", ["All", "NBA", "Football"], default="All", key="term_pr_sport")
    status = st.segmented_control("Status", ["All", "Upcoming", "Settled"], default="All", key="term_pr_status")
offset = {"Yesterday": (-1, -1), "Tomorrow": (1, 1), "Next 3 days": (0, 2)}.get(span or "Today", (0, 0))
start, end = today + pd.Timedelta(days=offset[0]), today + pd.Timedelta(days=offset[1])

allp = N.rows(V.predictions(db, start, end))          # names, order and scores as on SportyBet
with st.expander("More filters and a table view", icon=":material/tune:"), st.container(
        horizontal=True, vertical_alignment="bottom"):
    conf = st.multiselect("Confidence", ["strong", "moderate", "lean", "toss-up"], key="term_pr_conf",
                          placeholder="Any confidence")
    comps = sorted(allp["competition"].dropna().unique()) if len(allp) else []
    comp = st.multiselect("Competition", comps, key="term_pr_comp", placeholder="Any competition")
    only_warn = st.toggle("Only games with warnings", key="term_pr_warn")
    layout = st.segmented_control("View", ["Cards", "Table"], default="Cards", key="term_pr_view")
view = T.filter_predictions(allp, sport or "All", conf, only_warn, comp, status or "All")

V.kind("prediction", "Upcoming NBA cards show the combined chance: mostly the bookmakers' odds, partly the model. "
       "Football and settled games show the model's own chance, as stored. Settled rows add the final score and "
       "whether the model's pick won.")
st.caption(f"{len(view):,} of {len(allp):,} stored predictions, from {ghana.hours(start, end)}.")
if allp.empty:
    V.empty("No predictions are stored for these days. NBA predictions are made about a day before tip-off; "
            "football predictions when the fixture list refreshes.")
    st.stop()
if view.empty:
    V.empty("No prediction matches these filters.")
    st.stop()

nba, fb = view[view["sport"] == "NBA"], view[view["sport"] == "Football"]
pct = st.column_config.NumberColumn(format="percent")


def _pick(r: dict) -> list[tuple[str, str]]:
    """The card's pick in the Accumulator Builder: (key, side)."""
    if r["sport"] == "NBA":           # an upcoming game's card shows the combined chance when there is one
        p = r["p_home"] if pd.isna(r["combined_p_home"]) else r["combined_p_home"]
        return [(f"nba:{r['game_id']}:pick", "home" if p >= 0.5 else "away")]
    side = max((s for s in ("home", "draw", "away") if pd.notna(r[f"p_{s}"])), key=lambda s: r[f"p_{s}"])
    return [(f"{r['league']}:{r['game_id']}:{side}", side)]


if layout != "Table":   # glass prediction cards: the same stored rows, one card per game, those still to play first
    room = []
    for label, rows, k in (("NBA", nba, "pc_nba"), ("Football", fb, "pc_fb")):
        if len(rows):
            st.subheader(f"{label} · {len(rows)}")
            if label == "NBA":
                rec = V.combined_record(db)
                if rec["games"]:
                    c, m = rec["combined"], rec["model"]
                    st.caption(f"On {rec['games']} finished games with odds, the combined chance picked {c['won']:.0%} "
                               f"of winners and the model alone {m['won']:.0%} (average error {c['brier']:.3f} "
                               f"against {m['brier']:.3f}, lower is better).")
            room += slip.card_list(rows.sort_values("status", kind="stable"), glass.prediction_card_html, _pick, k)
    st.caption("Gold cards are strong-confidence picks. Badges show team initials (no logos are stored). Values "
               "the system did not store show as Not available.")
    slip.add_buttons(room, lambda: V.acc_pool(db, V.POOL_DAYS))
    st.stop()

if len(nba):
    st.subheader(f"NBA · {len(nba)}")
    st.dataframe(pd.DataFrame({
        "Tip-off (Ghana)": nba["start_utc"].map(kickoff_gh), "Game": nba["match"], "Home win": nba["p_home"],
        "Away win": nba["p_away"], "Pick": nba["pick"], "Combined home win": nba["combined_p_home"],
        "Predicted score": [f"{h:.0f}-{a:.0f}" if pd.notna(h) and pd.notna(a) else "" for h, a in
                            zip(nba["pred_home"], nba["pred_away"])],
        "Total": nba["pred_total"],
        "Total range": [f"{lo:.0f}-{hi:.0f}" if pd.notna(lo) and pd.notna(hi) else "" for lo, hi in
                        zip(nba["total_lo"], nba["total_hi"])],
        "Confidence": nba["confidence"], "Models agree": nba["agreement_note"],
        "Challenger home win": nba["challenger_p_home"], "Market home win": nba["market_p_home"],
        "Lineup": nba["lineup"], "Absences": nba["lineup_note"], "Warnings": nba["warnings"],
        "Final": nba["result"], "Pick won": nba["correct"]}), hide_index=True, width="stretch",
        column_config={"Home win": pct, "Away win": pct, "Combined home win": pct, "Challenger home win": pct, "Market home win": pct,
                       "Total": st.column_config.NumberColumn(format="%.1f"),
                       "Pick won": st.column_config.CheckboxColumn()})
    st.caption("Total range is the stored prediction interval. Challenger is the hidden retrained model (it does "
               "not drive picks). Market home win is the bookmakers' median chance with their margin removed.")

if len(fb):
    st.subheader(f"Football · {len(fb)}")
    st.dataframe(pd.DataFrame({
        "Kick-off (Ghana)": fb["start_utc"].map(kickoff_gh), "Competition": fb["competition"], "Match": fb["match"],
        "Home": fb["p_home"], "Draw": fb["p_draw"], "Away": fb["p_away"], "Pick": fb["pick"],
        "Expected goals": [f"{h:.1f}-{a:.1f}" if pd.notna(h) and pd.notna(a) else "" for h, a in
                           zip(fb["pred_home"], fb["pred_away"])],
        "Total goals": fb["pred_total"], "Confidence": fb["confidence"], "Market check": fb["agreement_note"],
        "Lineups": fb["lineup"], "Warnings": fb["warnings"], "Final": fb["result"], "Pick won": fb["correct"]}),
        hide_index=True, width="stretch",
        column_config={"Home": pct, "Draw": pct, "Away": pct,
                       "Total goals": st.column_config.NumberColumn(format="%.2f"),
                       "Pick won": st.column_config.CheckboxColumn()})
    st.caption("Football confidence is set by the pick's chance: strong 65%+, moderate 55-65%, lean 45-55%, "
               "toss-up below 45%. Market check compares the favourite with the bookmaker's stored price.")
