from datetime import date, timedelta

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st

from nba_edge import sportybet_names as N
from nba_edge.active_models import active_total_for_matchup, champion_banner, short_version
from nba_edge.ml import registry
from nba_edge.ml.config import MODEL_LABELS
from nba_edge.ml.predict import NoModelError, predict_matchup
from nba_edge.tracker import record_prediction
from nba_edge.ui import data as D
from nba_edge.ui import palette as P

DB = D.db_key()
version, kind = registry.deployment_version()
if not version:
    st.info("Train a model in the Model Training Center first.", title="No active model",
            icon=":material/model_training:")
    st.page_link("app_pages/model_training.py", label="Open Model Training Center", icon=":material/arrow_forward:")
    st.stop()

meta = D.model_metadata(version)
tg = D.team_games(DB)
fit_through = meta["split"]["validation_season"]  # final fit covers train + this season for both kinds
st.caption(f"Model **{version}** ({kind}) · fitted through {fit_through}"
           + (f" · held-out test {meta['split']['test_season']}" if kind == "research" else
              " · uses every completed season") + f". Active model per market: **{champion_banner()}**. Probabilities are calibrated model estimates, not certainties; "
           "agreement between models does not prove a prediction is correct.")

# ---------------------------------------------------------------- matchup predictor
st.subheader("Matchup predictor", divider="orange")
teams = D.teams(DB)
labels = {int(tid): f"{r.team_abbreviation} · {r.team_name}" for tid, r in teams.iterrows()}
if tg.empty or not labels:   # a model on disk but no games in this database yet
    st.info("No games in the database yet - import or download seasons in Data Center to predict matchups.",
            icon=":material/hourglass_empty:")
    st.stop()
last_date = pd.to_datetime(tg["game_date"]).max().date()

with st.container(horizontal=True, vertical_alignment="bottom"):
    home = st.selectbox("Home team", list(labels), format_func=labels.get, key="pred_home")
    away = st.selectbox("Away team", [t for t in labels if t != home], format_func=labels.get, key="pred_away")
    gdate = st.date_input("Game date", value=max(date.today(), last_date + timedelta(days=1)),
                          min_value=last_date + timedelta(days=1), key="pred_date")
    go = st.button("Predict", type="primary", icon=":material/online_prediction:", key="btn_predict")

if go:
    try:
        res = predict_matchup(int(home), int(away), str(gdate), tg=tg)
        try:
            res["active_total"] = active_total_for_matchup(int(home), int(away), str(gdate), res, tg)
        except Exception as exc:   # never show a total without saying where it came from
            res["active_total"] = {"value": res["pred_total"], "lo": None, "hi": None, "version": res["version"],
                                   "label": short_version(res["version"]), "note": f"totals champion failed: {exc}"}
        st.session_state.pred_result = res
        st.session_state.pred_saved = None
    except (ValueError, NoModelError) as exc:
        st.session_state.pred_result = {"error": str(exc)}

r = st.session_state.get("pred_result")
if r and "error" in r:
    st.error(r["error"], icon=":material/error:")
elif r:
    from nba_edge.daily import results_staleness
    home_name, away_name = N.nba(r["home_team"]), N.nba(r["away_team"])
    st.markdown(f"#### {home_name} vs {away_name} · {r['game_date']}")
    st.caption(f"Pre-game features use stored games through **{r['data_through']}**. This is a model estimate, "
               "not a guarantee.")
    for w in results_staleness(None, [r["home_team_id"], r["away_team_id"]])["warnings"]:
        st.warning(w, icon=":material/update:")
    iv = r.get("intervals") or {}
    at = r.get("active_total") or {"value": r["pred_total"], "lo": None, "hi": None, "label": short_version(r["version"]),
                                   "note": None}
    at_iv = f"{at['lo']:.0f}–{at['hi']:.0f} ({r['interval_level']:.0%} interval)" if at.get("lo") is not None else None
    vlab = short_version(r["version"])
    winner = home_name if r["home_win_prob"] >= 0.5 else away_name
    with st.container(horizontal=True):
        st.metric("Predicted winner", winner, border=True,
                  help="The side with the higher calibrated win probability; it can and often does lose.")
        st.metric(f"{home_name} win probability", f"{r['home_win_prob']:.1%}", border=True)
        st.metric(f"{away_name} win probability", f"{r['away_win_prob']:.1%}", border=True)
        st.metric("Projected score", f"{r['pred_home_pts']:.0f} – {r['pred_away_pts']:.0f}", border=True,
                  help=f"Home – away, model {vlab}. Validation-weighted ensemble of the score regressors.")
        st.metric("Projected total", f"{at['value']:.0f}", border=True,
                  help=f"TOTALS model {at['label']}" + (f" · {at_iv}" if at_iv else ""))
        st.metric("Projected margin", f"{r['pred_margin']:+.1f}", border=True, help=f"SPREAD model {vlab}")
        st.metric("Confidence", r["confidence_level"].capitalize(), border=True,
                  help="From the calibrated probability only; downgraded when models disagree or lineups are "
                       "incomplete. Never raised because models agree.")
    if r["confidence_downgrades"]:
        st.caption("Confidence lowered because: " + "; ".join(r["confidence_downgrades"]) + ".")

    st.caption(f"Projected total: **TOTALS: {at['label']}** · score, margin and win probability: **{vlab}**.")
    if at.get("note"):
        st.caption(f"Total: {at['note']}.")
    if iv:
        st.markdown(f"**{r['interval_level']:.0%} score intervals** — from {r['interval_n']:,} genuine out-of-sample "
                    f"residuals ({r['interval_source']})")
        st.table(pd.DataFrame({
            "": [f"{home_name} points ({vlab})", f"{away_name} points ({vlab})", f"Total ({vlab})",
                 f"Margin ({home_name}, {vlab})"],
            "Projection": [f"{r['pred_home_pts']:.1f}", f"{r['pred_away_pts']:.1f}", f"{r['pred_total']:.1f}",
                           f"{r['pred_margin']:+.1f}"],
            "Interval": [f"{iv[k][0]:.0f} – {iv[k][1]:.0f}" if k != "margin" else f"{iv[k][0]:+.0f} – {iv[k][1]:+.0f}"
                         for k in ("home", "away", "total", "margin")],
        }).set_index(""))
        if at["label"] != vlab:
            st.caption(f"Active TOTALS model **{at['label']}**: {at['value']:.1f}"
                       + (f" ({at_iv})" if at_iv else "") + f". The {vlab} total above is shown for reference only.")

    lu = r["lineup"]
    with st.container(border=True):
        st.markdown("**Lineup information**")
        if lu.get("complete"):
            st.success("All rotation players have a confirmed status.", icon=":material/check_circle:")
        for n in lu.get("notes", []):
            st.warning(n, icon=":material/warning:")
        for s, t in (lu.get("teams") or {}).items():
            team = home_name if s == "home" else away_name
            line = f"**{team}** — confirmed out: {', '.join(t['out']) or 'none'}"
            if t["uncertain_rotation_players"]:
                line += f" · unconfirmed rotation players: {', '.join(t['uncertain_rotation_players'])}"
            st.markdown(line)
        eff = lu.get("estimated_effect")
        if eff:
            st.caption(f"Model-estimated effect of confirmed absences vs a full roster: home win probability "
                       f"{eff['home_win_prob']:+.1%}, margin {eff['margin']:+.1f} pts.")
        sc = r.get("lineup_scenarios", {}).get("questionable_and_doubtful_sit")
        if sc:
            st.caption(f"Scenario — questionable/doubtful players sit: {home_name} {sc['home_win_prob']:.1%}, "
                       f"projected {sc['pred_home_pts']:.0f}–{sc['pred_away_pts']:.0f}.")

    cal = r.get("live_calibration") or {}
    if cal.get("active") and r.get("raw_home_win_prob") is not None:
        raw = float(r["raw_home_win_prob"])
        st.caption(f"Shown chance is adjusted for the model's live record: the ensemble said "
                   f"{home_name} {raw:.1%}, shown as {r['home_win_prob']:.1%}. {cal.get('note', '')}")
    elif cal.get("note"):
        st.caption(cal["note"])
    rel = r.get("reliability")
    if rel:
        where = rel.get("label") or f"Test season {rel.get('test_season')}"
        msg = (f"{where}: {rel['games']} picks at similar confidence "
               f"({rel['band'][0]:.0%}–{rel['band'][1]:.0%}) were {rel['accuracy']:.1%} correct "
               f"(95% range {rel['ci_low']:.1%}–{rel['ci_high']:.1%}).")
        if rel.get("source") == "live":
            st.info(msg, icon=":material/history:")
        else:
            st.warning(msg, icon=":material/history:")

    c1, c2 = st.columns(2, gap="medium")
    with c1:
        with st.container(border=True):
            st.markdown(f"**Individual model probabilities** · {r['models_agreeing']}/{r['models_total']} agree · "
                        f"spread σ {r['model_spread']:.3f}")
            mp = pd.DataFrame({"model": [MODEL_LABELS[k] for k in r["model_probs"]],
                               "probability": list(r["model_probs"].values()),
                               "weight": [r["weights"].get(k, 0) for k in r["model_probs"]]})
            ens = [{"model": "Ensemble", "probability": r.get("raw_home_win_prob", r["home_win_prob"]), "weight": 1}]
            if (r.get("live_calibration") or {}).get("active"):
                ens.append({"model": "Shown (live-adjusted)", "probability": r["home_win_prob"], "weight": 1})
            mp = pd.concat([mp, pd.DataFrame(ens)])
            bars = alt.Chart(mp).mark_bar().encode(
                x=alt.X("probability:Q", scale=alt.Scale(domain=[0, 1]), title=f"P({home_name} win)"),
                y=alt.Y("model:N", sort=None, title=None),
                color=alt.condition("datum.model == 'Ensemble' || datum.model == 'Shown (live-adjusted)'",
                                    alt.value(P.GOLD), alt.value(P.BLUE)),
                tooltip=["model", alt.Tooltip("probability:Q", format=".3f"), alt.Tooltip("weight:Q", format=".2f")])
            rule = alt.Chart(pd.DataFrame({"x": [0.5]})).mark_rule(strokeDash=[4, 4], color=P.RULE).encode(x="x:Q")
            st.altair_chart(bars + rule, height=230, alt="Model probabilities")
    with c2:
        with st.container(border=True):
            st.markdown("**Key pre-game inputs**")
            i = r["inputs"]
            st.table(pd.DataFrame({
                "": ["Elo (pre-game)", "Net rating, last 10", "Rest days"],
                home_name: [f"{i['home_elo']:.0f}", f"{i['home_net_rtg_l10']:+.1f}", f"{i['home_rest_days']:.0f}"],
                away_name: [f"{i['away_elo']:.0f}", f"{i['away_net_rtg_l10']:+.1f}", f"{i['away_rest_days']:.0f}"],
            }).set_index(""))
            st.caption(f"Elo-only home win probability: {i['elo_home_prob']:.1%}")

    def _save():
        pid = record_prediction(st.session_state.pred_result, source="manual")
        st.session_state.pred_saved = pid

    st.button("Save to prediction tracker", icon=":material/bookmark_add:", on_click=_save, key="btn_save_pred",
              disabled=bool(st.session_state.get("pred_saved")))
    if st.session_state.get("pred_saved"):
        st.success(f"Saved as prediction #{st.session_state.pred_saved}.", icon=":material/bookmark_added:")

# ---------------------------------------------------------------- out-of-sample record
season = meta["split"]["test_season"] or meta["split"]["validation_season"]
st.subheader(f"Out-of-sample predictions · {season}", divider="orange")
st.caption(("Every game of the held-out test season, predicted by models that never saw it."
            if kind == "research" else
            f"Every game of {season}, predicted by models fitted only on earlier seasons before the final refit.")
           + " These are the real historical results the evaluation metrics come from.")
if meta.get("config", {}).get("lineup_features"):
    st.warning("These games were scored with lineup inputs built from who actually played, which is not known "
               "before tipoff, so this record tends to look better than live picks. The live record on the "
               "Prediction Tracker is the fairer guide.", icon=":material/info:")
pred = D.test_predictions(version)
if pred.empty:
    st.caption("No out-of-sample predictions stored for this version.")
    st.stop()
pred = pred.assign(confidence=np.maximum(pred["p_ensemble"], 1 - pred["p_ensemble"]),
                   correct=(pred["p_ensemble"] >= 0.5) == (pred["home_win"] == 1))
bands = pd.cut(pred["confidence"], [0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0], include_lowest=True)
summary = pred.groupby(bands, observed=True).agg(games=("correct", "size"), accuracy=("correct", "mean"),
                                                 mean_confidence=("confidence", "mean")).reset_index()
summary["confidence_band"] = summary["confidence"].astype(str)
st.dataframe(summary[["confidence_band", "games", "mean_confidence", "accuracy"]], hide_index=True, width="stretch",
             alt="Accuracy by confidence band",
             column_config={"mean_confidence": st.column_config.NumberColumn("Mean confidence", format="percent"),
                            "accuracy": st.column_config.NumberColumn("Observed accuracy", format="percent")})
team_f = st.selectbox("Filter by team", ["All teams", *sorted(set(pred["home_team"]) | set(pred["away_team"]))],
                      key="oos_team", width=240, format_func=N.nba)
view = pred if team_f == "All teams" else pred[(pred["home_team"] == team_f) | (pred["away_team"] == team_f)]
view = view.sort_values("game_date", ascending=False)
shown = view.assign(home_team=view["home_team"].map(N.nba), away_team=view["away_team"].map(N.nba))
st.dataframe(shown[["game_date", "home_team", "away_team", "home_pts", "away_pts", "p_ensemble", "elo_home_prob",
                    "pred_home_pts", "pred_away_pts", "correct"]],
             hide_index=True, width="stretch", height=400, alt="Out-of-sample game predictions",
             column_config={"p_ensemble": st.column_config.NumberColumn("P(home) ensemble", format="%.3f"),
                            "elo_home_prob": st.column_config.NumberColumn("P(home) Elo", format="%.3f"),
                            "pred_home_pts": st.column_config.NumberColumn("Pred home", format="%.0f"),
                            "pred_away_pts": st.column_config.NumberColumn("Pred away", format="%.0f"),
                            "correct": st.column_config.CheckboxColumn("Pick correct")})
st.download_button("Download predictions CSV", view.to_csv(index=False), f"oos_predictions_{version}.csv",
                   "text/csv", icon=":material/download:", key="dl_oos")
