"""Model vs Market Totals: stored projected game totals against decision-time bookmaker totals lines (read-only)."""

import altair as alt
import pandas as pd
import streamlit as st

from nba_edge.config import get_db_path
from nba_edge.totals import model_market as MM
from nba_edge.ui import confidence_panel

LABEL_COLOR = {MM.ABOVE: "#1a9e6f", MM.BELOW: "#7b5cd6", MM.ALIGNED: "#8a8a8a"}

st.caption("Projected game totals from stored model predictions compared with each bookmaker's decision-time totals "
           "line (observed at or before the prediction, not stale). Difference = model total - bookmaker line. "
           "Analytical only: a difference is not a recommendation or a guaranteed outcome. Read-only.")


@st.cache_data(show_spinner="Comparing stored projections with stored totals lines…", ttl=60)
def _load(db: str, threshold: float) -> dict:
    return MM.compare(db, threshold=threshold)


try:
    threshold = MM.alignment_points()
    data = _load(str(get_db_path()), threshold)
except ValueError as exc:                     # e.g. a weakened decision-time setting is refused, never applied
    st.error(str(exc), icon=":material/error:")
    st.stop()
comp, unmatched, best, hist = data["comparisons"], data["unmatched"], data["best"], data["history"]
summ, cov = data["summary"], data["coverage"]
if data.get("decision_age_note"):
    st.warning(data["decision_age_note"], icon=":material/tune:")

# ---------------------------------------------------------------- market evidence coverage
with st.container(horizontal=True):
    st.metric("Projections stored", summ["projections"], border=True, icon=":material/online_prediction:")
    st.metric("With valid market evidence", summ["with_market"], border=True, icon=":material/storefront:")
    st.metric("Without market evidence", summ["without_market"], border=True, icon=":material/block:")
    st.metric("Valid bookmaker comparisons", summ["comparisons"], border=True, icon=":material/compare_arrows:")
    st.metric("Rejected snapshots", summ["rejected_snapshots"], border=True, icon=":material/report:")
    st.metric("Stale bookmaker lines", summ["stale_lines"], border=True, icon=":material/schedule:")
st.caption(f"Decision-time lines must be observed at or before the prediction and no more than "
           f"{data['decision_max_age_minutes']} minutes earlier. Totals predictions recorded with stored evidence are "
           "compared only with that stored evidence (re-checked); odds imported later are never attached. Rejected "
           "snapshots (unique snapshot IDs, including those rejected when a prediction was made) and stale bookmaker "
           "lines (unique game and bookmaker) are each counted once, however many predictions share them.")

# ---------------------------------------------------------------- summary of differences
per_pred = comp.drop_duplicates(["prediction_id", "source", "bookmaker", "line"]) if len(comp) else comp
if len(per_pred):
    with st.container(horizontal=True):
        for lab in (MM.ABOVE, MM.BELOW, MM.ALIGNED):
            st.metric(lab, int((per_pred["label"] == lab).sum()), border=True)
        st.metric("Average |difference|", f"{per_pred['model_edge'].abs().mean():.1f} pts", border=True,
                  icon=":material/straighten:")
    st.caption(f"Aligned means |difference| <= {threshold:g} points ({MM.ALIGNMENT_ENV}, default "
               f"{MM.DEFAULT_ALIGNMENT_POINTS:g}). Counts are per prediction, bookmaker and line.")

if comp.empty:
    st.info("No valid model-vs-market totals comparisons are available. A comparison needs a stored totals "
            "projection and a genuine bookmaker totals line observed before that projection was made, for the same "
            "fixture, in this database.", title="No comparisons yet", icon=":material/compare_arrows:")
else:
    # ------------------------------------------------------------ filters
    with st.container(horizontal=True, vertical_alignment="bottom"):
        dates = sorted(comp["game_date"].dropna().unique(), reverse=True)
        day = st.selectbox("Game date", ["All dates", *dates], key="mm_date", width=160)
        teams = sorted({t for m in comp["matchup"] for t in m.split(" @ ")})
        team = st.selectbox("Team", ["All teams", *teams], key="mm_team", width=150)
        books = st.multiselect("Bookmaker", sorted(comp["bookmaker"].unique()), key="mm_books",
                               placeholder="All bookmakers", width=300)
        versions = st.multiselect("Model version", sorted((comp["source_label"] + " · " + comp["model_version"])
                                                          .unique()), key="mm_versions", placeholder="All versions",
                                  width=340)
        fresh = st.selectbox("Data freshness", ["All", MM.CURRENT, MM.HISTORICAL], key="mm_fresh", width=150)
    lo, hi = float(comp["model_edge"].min()), float(comp["model_edge"].max())
    rng = st.slider("Difference range (points)", min_value=min(lo, -0.1), max_value=max(hi, 0.1),
                    value=(min(lo, -0.1), max(hi, 0.1)), step=0.1, key="mm_range") if lo != hi else (lo, hi)
    v = comp
    if day != "All dates":
        v = v[v["game_date"] == day]
    if team != "All teams":
        v = v[v["matchup"].str.split(" @ ").apply(lambda ts: team in ts)]
    if books:
        v = v[v["bookmaker"].isin(books)]
    if versions:
        v = v[(v["source_label"] + " · " + v["model_version"]).isin(versions)]
    if fresh != "All":
        v = v[v["freshness"] == fresh]
    v = v[(v["model_edge"] >= rng[0] - 1e-9) & (v["model_edge"] <= rng[1] + 1e-9)]

    st.subheader("Model total vs bookmaker line", divider="gray")
    if v.empty:
        st.info("No comparisons match these filters.", icon=":material/filter_alt_off:")
    else:
        t = v.rename(columns={"matchup": "Game", "pred_total": "Model total", "line": "Market line",
                              "model_edge": "Difference", "bookmaker": "Bookmaker", "over_odds": "Over",
                              "under_odds": "Under", "label": "Status", "source_label": "Model",
                              "model_version": "Version", "prediction_time_utc": "Predicted (UTC)",
                              "observed_at_utc": "Line observed (UTC)", "age_at_prediction_min": "Age (min)",
                              "freshness": "Freshness", "evidence_basis": "Evidence"})
        cols = ["Game", "Model total", "Market line", "Difference", "Bookmaker", "Over", "Under", "Status", "Model",
                "Version", "Predicted (UTC)", "Line observed (UTC)", "Age (min)", "Freshness", "Evidence"]
        st.dataframe(t[cols].style.map(lambda s: f"color: {LABEL_COLOR.get(s, '')}; font-weight: 600",
                                       subset=["Status"]),
                     hide_index=True, width="stretch", alt="Model total vs bookmaker line",
                     column_config={"Model total": st.column_config.NumberColumn(format="%.1f"),
                                    "Market line": st.column_config.NumberColumn(format="%.1f"),
                                    "Difference": st.column_config.NumberColumn(format="%+.1f",
                                                                                help="model total - bookmaker line"),
                                    "Over": st.column_config.NumberColumn(format="%.2f"),
                                    "Under": st.column_config.NumberColumn(format="%.2f")})

        st.subheader("Best prices per exact line", divider="gray")
        # predictions are identified by (source, prediction_id): the two prediction tables number rows independently
        shown = set(zip(v["source"], v["prediction_id"].astype(int)))
        b = best[[(s, int(i)) in shown for s, i in zip(best["source"], best["prediction_id"])]]
        st.dataframe(b.rename(columns={"matchup": "Game", "line": "Line", "best_over": "Best OVER",
                                       "best_over_by": "OVER bookmaker", "best_under": "Best UNDER",
                                       "best_under_by": "UNDER bookmaker", "verified_bookmakers": "Verified bookmakers",
                                       "latest_observed_at_utc": "Observed (UTC)", "model_version": "Version"})
                     [["Game", "Version", "Line", "Best OVER", "OVER bookmaker", "Best UNDER", "UNDER bookmaker",
                       "Verified bookmakers", "Observed (UTC)"]],
                     hide_index=True, width="stretch", alt="Best prices per line",
                     column_config={"Line": st.column_config.NumberColumn(format="%.1f"),
                                    "Best OVER": st.column_config.NumberColumn(format="%.2f"),
                                    "Best UNDER": st.column_config.NumberColumn(format="%.2f")})
        st.caption("Prices are compared only across bookmakers quoting the identical line at decision time; "
                   "unverified bookmakers are excluded.")

        # -------------------------------------------------------- game detail
        st.subheader("Game detail", divider="gray")
        keys = v.drop_duplicates(["source", "prediction_id"])
        opts = {f"{r.matchup} · {r.source_label} {r.model_version} · predicted {r.prediction_time_utc} · "
                f"#{int(r.prediction_id)}": (r.source, int(r.prediction_id)) for r in keys.itertuples()}
        src, pid = opts[st.selectbox("Prediction", list(opts), key="mm_detail")]
        d = v[(v["source"] == src) & (v["prediction_id"] == pid)]
        first = d.iloc[0]
        with st.container(horizontal=True):
            st.metric("Model projected total", f"{first['pred_total']:.1f}", border=True)
            st.metric("Prediction time (UTC)", first["prediction_time_utc"], border=True)
            st.metric("Tip-off (UTC)", first["tipoff_utc"], border=True)
        st.dataframe(d.rename(columns={"bookmaker": "Bookmaker", "line": "Line", "over_odds": "Over",
                                       "under_odds": "Under", "model_edge": "Difference", "label": "Status",
                                       "observed_at_utc": "Observed (UTC)", "captured_at_utc": "Captured (UTC)",
                                       "age_at_prediction_min": "Age at prediction (min)"})
                     [["Bookmaker", "Line", "Over", "Under", "Difference", "Status", "Observed (UTC)",
                       "Captured (UTC)", "Age at prediction (min)"]],
                     hide_index=True, width="stretch", alt="Bookmaker lines for one prediction",
                     column_config={"Difference": st.column_config.NumberColumn(format="%+.1f"),
                                    "Over": st.column_config.NumberColumn(format="%.2f"),
                                    "Under": st.column_config.NumberColumn(format="%.2f")})
        pts = pd.concat([pd.DataFrame({"label": d["bookmaker"], "value": d["line"], "kind": "Bookmaker line"}),
                         pd.DataFrame({"label": ["Model projection"], "value": [first["pred_total"]],
                                       "kind": ["Model projection"]})], ignore_index=True)
        st.altair_chart(alt.Chart(pts).mark_circle(size=140).encode(
            x=alt.X("value:Q", title="Total points", scale=alt.Scale(zero=False)),
            y=alt.Y("label:N", title=None, sort=None),
            color=alt.Color("kind:N", legend=alt.Legend(orient="bottom", title=None)),
            tooltip=[alt.Tooltip("label:N"), alt.Tooltip("value:Q", format=".1f")]), height=60 + 32 * len(pts),
            alt="Model projection and bookmaker lines")

# ---------------------------------------------------------------- market evidence per projection
with st.expander(f"Market evidence per projection ({len(cov)})"):
    if cov.empty:
        st.caption("No valid projections.")
    else:
        st.dataframe(cov.rename(columns={
            "matchup": "Game", "source_label": "Model", "model_version": "Version", "pred_total": "Model total",
            "prediction_time_utc": "Predicted (UTC)", "status": "Market evidence", "evidence_basis": "Evidence",
            "valid_bookmakers": "Valid bookmakers", "rejected_snapshots": "Rejected snapshots",
            "stale_lines": "Stale bookmaker lines", "reason": "Why no comparison"})[[
                "Game", "Model", "Version", "Model total", "Predicted (UTC)", "Market evidence", "Valid bookmakers",
                "Rejected snapshots", "Stale bookmaker lines", "Evidence", "Why no comparison"]],
            hide_index=True, width="stretch", alt="Market evidence per projection",
            column_config={"Model total": st.column_config.NumberColumn(format="%.1f")})

# ---------------------------------------------------------------- projections that could not be compared
with st.expander(f"Projections without a valid comparison ({len(unmatched)})"):
    if unmatched.empty:
        st.caption("None.")
    else:
        st.dataframe(unmatched.rename(columns={"source_label": "Model", "model_version": "Version",
                                               "game_id": "Game ID", "pred_total": "Model total",
                                               "prediction_time_utc": "Predicted (UTC)", "reason": "Reason"})
                     [["Model", "Version", "Game ID", "Model total", "Predicted (UTC)", "Reason"]],
                     hide_index=True, width="stretch", alt="Projections without a comparison")

# ---------------------------------------------------------------- prediction confidence
st.subheader("Prediction confidence", divider="gray")
confidence_panel.render(str(get_db_path()), threshold)

# ---------------------------------------------------------------- historical evaluation
st.subheader("Historical evaluation", divider="gray")
if not hist["model"]:
    st.info("No settled games with a stored projection yet, so no accuracy statistics are shown.",
            icon=":material/history:")
else:
    st.dataframe(pd.DataFrame(hist["model"]).rename(columns={
        "source_label": "Model", "model_version": "Version", "n": "Settled games", "mae": "MAE (pts)",
        "rmse": "RMSE (pts)", "bias": "Bias (pts)"})[["Model", "Version", "Settled games", "MAE (pts)", "RMSE (pts)",
                                                      "Bias (pts)"]],
                 hide_index=True, width="stretch", alt="Model total accuracy",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                ("MAE (pts)", "RMSE (pts)", "Bias (pts)")})
    st.caption("Error = projected total - actual total, over settled games of each model version (bias > 0 means "
               "the projection was too high). Small samples are unreliable.")
if not hist["model_vs_market"]:
    st.caption("Model vs market error: no settled game has a decision-time bookmaker line yet.")
else:
    st.dataframe(pd.DataFrame(hist["model_vs_market"]).rename(columns={
        "source_label": "Model", "model_version": "Version", "comparisons": "Comparisons", "games": "Games",
        "model_mae": "Model MAE", "market_mae": "Market-line MAE", "model_rmse": "Model RMSE",
        "market_rmse": "Market-line RMSE"}).drop(columns=["source"]),
                 hide_index=True, width="stretch", alt="Model vs market error",
                 column_config={c: st.column_config.NumberColumn(format="%.2f") for c in
                                ("Model MAE", "Market-line MAE", "Model RMSE", "Market-line RMSE")})
    st.caption("Per prediction, bookmaker and line, on settled games only.")
