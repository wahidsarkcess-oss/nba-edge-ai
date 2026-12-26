import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.active_models import active_totals, champion_banner
from nba_edge.tracker import load_predictions, settle
from nba_edge.ui import data as D
from nba_edge.ui import ghana, slip
from nba_edge.ui import terminal_view as V

st.caption("Every prediction ever made, in order. Rows are immutable - a repeated prediction adds a new row and "
           "never overwrites an earlier one. Outcome columns are filled once the final score is available "
           "(imported games or final fixtures).")
st.session_state.setdefault("tr_msg", None)


def _settle():
    n = settle()
    st.session_state.tr_msg = f"Settled {n} prediction(s)." if n else "No newly finished games to settle."
    D.clear_caches()


st.button("Settle finished games", icon=":material/done_all:", on_click=_settle, key="btn_settle")
if st.session_state.tr_msg:
    st.info(st.session_state.tr_msg, icon=":material/info:")

@st.cache_data(ttl=300, show_spinner=False)
def _missed_cached(db: str) -> pd.DataFrame:
    from pathlib import Path

    from nba_edge.missed_games import missed_games
    return missed_games(Path(db))


def _missed() -> pd.DataFrame:
    try:
        return _missed_cached(D.db_key())
    except Exception:  # noqa: BLE001 - the list is informational
        return pd.DataFrame(columns=["game_date", "away_team", "home_team", "home_score", "away_score", "status"])


p = load_predictions()
if p.empty:
    st.info("No predictions recorded yet. Use Daily Games or Predictions to make one.", icon=":material/fact_check:")
    st.stop()

st.caption(f"Active model per market: **{champion_banner()}**. Each row's own projections come from the model in "
           "its *Model version* column; the *Active total* columns show the total from the active TOTALS model "
           "and name it.")
p = p.join(active_totals(p))
settled = p[p["settled_at"].notna()]
with st.container(horizontal=True):
    st.metric("Predictions", len(p), border=True)
    st.metric("Games", p["game_id"].nunique(), border=True)
    st.metric("Settled", len(settled), border=True)
    st.metric("Pending", len(p) - len(settled), border=True)
    st.metric("Accuracy (settled)", f"{settled['correct'].mean():.1%}" if len(settled) else "—", border=True)
    missed = _missed()
    st.metric("Not predicted", len(missed), border=True,
              help="Games that started with no saved prediction (the pipeline did not run in time). They are not "
                   "in the accuracy above, so the record is shown with them listed below.")

if len(missed):
    with st.expander(f"{len(missed)} game(s) started with no prediction", icon=":material/warning:"):
        st.caption("No prediction was saved before tipoff, so these games are missing from the record. A phone "
                   "alert goes out when this happens, and when a game is due within 6 hours with no prediction yet.")
        lines = []
        for r in missed.itertuples():
            score = (f", final {r.home_score:.0f}-{r.away_score:.0f}"
                     if pd.notna(r.home_score) and pd.notna(r.away_score) else "")
            lines.append(f"- {r.game_date}: {N.nba(r.home_team)} vs {N.nba(r.away_team)}{score}")
        st.markdown("\n".join(lines))

@st.cache_data(ttl=300, show_spinner=False)
def _side_by_side_cached(db: str) -> dict:
    from pathlib import Path

    from nba_edge import shadow
    return shadow.side_by_side(Path(db))


try:
    sbs = _side_by_side_cached(D.db_key())
except Exception:  # noqa: BLE001 - informational
    sbs = {"challenger": None}
if sbs.get("challenger"):
    with st.expander(f"Challenger {sbs['challenger']} vs the live model, same games", icon=":material/compare_arrows:"):
        st.caption("The challenger predicts every game the live model predicts, at the same time, but its picks are "
                   "never shown or used. Both are scored only on games both predicted. " + sbs.get("note", ""))
        if sbs.get("metrics"):
            from nba_edge.shadow import summary_table
            t = summary_table(sbs)
            lines = ["| " + " | ".join(t.columns) + " |", "|" + "---|" * len(t.columns)]
            lines += ["| " + " | ".join(str(v) for v in row) + " |" for row in t.itertuples(index=False)]
            b = sbs["comparison"]["brier"]
            lines += ["", f"Brier difference (challenger minus live): {b['diff']:+.4f}, 95% range "
                          f"{b['ci_low']:+.4f} to {b['ci_high']:+.4f}. Below zero means the challenger did better. "
                          f"The live model changes only on the owner's say-so."]
            st.markdown("\n".join(lines))

with st.container(horizontal=True, vertical_alignment="bottom"):
    layout = st.segmented_control("View", ["Cards", "Table"], default="Cards", key="tr_layout")
    status = st.segmented_control("Show", ["All", "Pending", "Settled"], default="All", key="tr_filter")
    versions = st.multiselect("Model versions", sorted(p["model_version"].unique()), key="tr_versions")
view = p
if status == "Pending":
    view = view[view["settled_at"].isna()]
elif status == "Settled":
    view = view[view["settled_at"].notna()]
if versions:
    view = view[view["model_version"].isin(versions)]

if layout != "Table":
    from nba_edge.ui import cards

    n = st.session_state.setdefault("tr_cards", 24)
    recent = view.sort_values("prediction_id", ascending=False)
    shown = D.with_label_rates(recent.head(n), D.db_key())
    ahead = shown["settled_at"].isna() & (pd.to_datetime(shown["tipoff_utc"], utc=True, errors="coerce") > pd.Timestamp.now(tz="UTC"))
    ahead &= shown["game_id"].notna()             # games of the schedule that are still to come, each with an Add button
    room = slip.card_list(shown[ahead], cards.prediction_card, lambda r: slip.nba(r["game_id"], r["home_win_prob"]), "tr", n)
    if not ahead.all():
        st.markdown(cards.cards_html(shown[~ahead], cards.prediction_card), unsafe_allow_html=True)
    if len(recent) > n:
        st.button(f"Show more ({len(recent) - n} left)", icon=":material/expand_more:", key="tr_more", width="stretch",
                  on_click=lambda: st.session_state.update(tr_cards=n + 24))
    st.download_button("Download prediction history (CSV)", view.to_csv(index=False), "prediction_history.csv",
                       "text/csv", icon=":material/download:", key="dl_tracker_cards")
    slip.add_buttons(room, lambda: V.acc_pool(V.key(), V.POOL_DAYS))
    st.stop()

cols = ["prediction_id", "created_at", "game_id", "game_date", "home_team", "away_team", "home_win_prob",
        "away_win_prob", "pred_home_pts", "pred_away_pts", "pred_total", "total_lo", "total_hi", "active_total",
        "active_total_lo", "active_total_hi", "active_total_model", "active_total_note", "pred_margin",
        "uncertainty", "lineup_complete", "model_version", "model_kind", "source", "actual_home_pts",
        "actual_away_pts", "actual_winner", "correct", "settled_at", "settlement_source"]
shown = view[cols].sort_values("prediction_id", ascending=False)
shown = shown.assign(**{c: shown[c].map(N.nba) for c in ("home_team", "away_team", "actual_winner")},
                     **{c: ghana.times(shown[c]) for c in ("created_at", "settled_at")})
st.dataframe(shown, hide_index=True, width="stretch", height=480,
             alt="Prediction history",
             column_config={"created_at": st.column_config.TextColumn("Created (Ghana)"),
                            "settled_at": st.column_config.TextColumn("Settled (Ghana)"),
                            "game_date": st.column_config.TextColumn("US date"),
                            "home_team": "Home team", "away_team": "Away team",
                            "home_win_prob": st.column_config.NumberColumn("P(home)", format="%.3f"),
                            "away_win_prob": st.column_config.NumberColumn("P(away)", format="%.3f"),
                            **{c: st.column_config.NumberColumn(format="%.0f") for c in
                               ("pred_away_pts", "pred_home_pts", "pred_total", "total_lo", "total_hi",
                                "actual_away_pts", "actual_home_pts")},
                            "pred_total": st.column_config.NumberColumn("Total (row's model)", format="%.0f"),
                            "active_total": st.column_config.NumberColumn("Active total", format="%.0f"),
                            "active_total_lo": st.column_config.NumberColumn("Active lo", format="%.0f"),
                            "active_total_hi": st.column_config.NumberColumn("Active hi", format="%.0f"),
                            "active_total_model": st.column_config.TextColumn("Active total model"),
                            "active_total_note": st.column_config.TextColumn("Active total note"),
                            "pred_margin": st.column_config.NumberColumn("Pred margin", format="%+.1f"),
                            "lineup_complete": st.column_config.CheckboxColumn("Lineup complete"),
                            "correct": st.column_config.CheckboxColumn("Correct")})
st.download_button("Download prediction history (CSV)", view.to_csv(index=False), "prediction_history.csv",
                   "text/csv", icon=":material/download:", key="dl_tracker")
