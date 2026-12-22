import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.markets.ingest import load_quotes
from nba_edge.markets.intelligence import LABEL, build_alignment
from nba_edge.markets.markets import label
from nba_edge.mixed_slip import kickoff_gh

st.warning("**Illustrative arithmetic, not a betting recommendation.** EV = model probability × decimal odds − 1. "
           "A positive EV only means the price is higher than the model's own probability implies; it inherits every "
           "error in the model and does not show that a strategy is profitable.", icon=":material/calculate:")
st.caption("No-vig probabilities divide each side's implied probability by the overround. This is an approximation: "
           "bookmakers do not necessarily spread their margin evenly across both sides.")

res = build_alignment()
a, preds, av = res["assessments"], res["predictions"], res["availability"]
if preds.empty:
    st.info("No saved predictions with a game id.", icon=":material/info:")
    st.stop()

labels = {int(p.prediction_id): f"#{p.prediction_id} · {p.game_date} · {N.home_first(f'{p.away_team} @ {p.home_team}')} "
                                f"({p.model_version})" for p in preds.itertuples()}
pid = st.selectbox("Saved prediction (NBA fixture)", list(labels), format_func=labels.get, key="ev_pred")
p = preds.set_index("prediction_id").loc[pid]
st.caption(f"Prediction made {kickoff_gh(p['created_at'])} · tip-off {kickoff_gh(p['tipoff_utc'])} (Ghana time) · "
           f"US game date {p['game_date']} · "
           f"probability source: saved prediction #{pid} from {p['model_version']} ({p['model_kind']})")

q = load_quotes(None, p["game_id"])
other = sorted(set(q["market_key"]) - {"moneyline"}) if len(q) else []
if other:
    st.caption("Also stored for this game without a value assessment (no market-specific model probability exists): "
               + ", ".join(label(m) for m in other) + ". See Odds Explorer.")

pa = a[a["prediction_id"] == pid] if len(a) else a
pav = av[av["prediction_id"] == pid]
with st.container(horizontal=True, vertical_alignment="bottom"):
    ctype = st.segmented_control("Comparison timestamp", list(LABEL), default="decision", format_func=LABEL.get,
                                 key="ev_type")
    books = sorted(pav["bookmaker"].dropna().unique())
    book = st.selectbox("Bookmaker", books or ["—"], key="ev_book", width=220)
    sel = st.segmented_control("Selection", ["home", "away"], default="home",
                               format_func=lambda s: f"{N.nba(p[f'{s}_team'])} ({s})",
                               key="ev_sel")
st.caption("Market: Moneyline (the only market equivalent to the model's game-winner probability).")

row = pa[(pa["comparison_type"] == ctype) & (pa["bookmaker"] == book) & (pa["selection"] == sel)] if len(pa) else pa
if row.empty:
    reason = pav[(pav["comparison_type"] == ctype) & ((pav["bookmaker"] == book) | pav["bookmaker"].isna())]["reason"]
    st.info(reason.iloc[0] if len(reason) and reason.iloc[0] else "No comparison available.",
            title=f"{LABEL[ctype]} comparison unavailable", icon=":material/block:")
    st.stop()
r = row.iloc[0]
with st.container(horizontal=True):
    st.metric("Model probability", f"{r['model_probability']:.1%}", border=True)
    st.metric("Bookmaker odds", f"{r['decimal_odds']:.3f}", border=True)
    st.metric("Implied probability (raw)", f"{r['implied_probability']:.1%}", border=True)
    st.metric("No-vig probability", f"{r['no_vig_probability']:.1%}" if r["no_vig_probability"] is not None else "—",
              border=True, help="Unavailable when the two-way market is incomplete.")
    st.metric("Model − no-vig", f"{r['prob_diff_pp']:+.1f} pp" if r["prob_diff_pp"] is not None else "—", border=True)
    st.metric("Expected value / unit", f"{r['expected_value']:+.3f}", border=True)
    st.metric("Expected return", f"{r['expected_value'] * 100:+.1f}%", border=True)
st.markdown(f"**{LABEL[ctype]} odds** · {r['bookmaker']} via `{r['provider']}` · captured "
            f"**{kickoff_gh(r['odds_captured_at_utc'])} (Ghana time)** · snapshot #{r['snapshot_id']} · "
            f"overround {r['overround']:.3f} · market {r['market_status']} · "
            f"disagreement: {r['disagreement_class'] or '—'}")
st.caption(f"Assessment #{r['assessment_id']} · method {r['method_version']} · first calculated "
           f"{kickoff_gh(r['calculated_at_utc'])} (Ghana time) · calc key {r['calc_key'][:12]}… (identical inputs "
           "always return this row).")
if ctype == "post_prediction":
    st.caption("Post-prediction odds were captured after the prediction was saved; the prediction did not see them.")
