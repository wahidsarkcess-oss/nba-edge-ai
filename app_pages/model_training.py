import pandas as pd
import streamlit as st

from nba_edge.ml import registry
from nba_edge.ml.config import CLASSIFIERS, MODEL_LABELS, TrainingConfig
from nba_edge.ml.lineup import lineup_coverage
from nba_edge.ml.training import InsufficientDataError, train_models, train_production
from nba_edge.ml.tuning import latest_selected_params, list_tuning_runs, load_tuning, tune
from nba_edge.ui import data as D
from nba_edge.config import view_only

DB = D.db_key()
FP = D.fingerprint(DB)
st.session_state.setdefault("train_result", None)
st.session_state.setdefault("tune_result", None)

a = D.audit(DB, FP)
st.caption("**Research** models are evaluated once on a held-out test season. **Validation** runs (tuning) are "
           "scored only on the validation season and never deployed. **Production** models are refitted on every "
           "completed season for live predictions. Every run is a new version; nothing is overwritten.")

if a["ready"]:
    st.success(f"Audit passed · {len(a['complete_seasons'])} complete seasons · "
               f"{a['game_structure']['well_formed']:,} well-formed games.", icon=":material/verified:")
else:
    st.error("  \n".join(a["blocking"]), title="Training is blocked by the data audit", icon=":material/block:")
    st.page_link("app_pages/statistical_intelligence.py", label="See the full audit", icon=":material/arrow_forward:")

cov = lineup_coverage()
tuned = latest_selected_params()
complete = a.get("complete_seasons", [])

# ---------------------------------------------------------------- training
with st.container(border=True):
    st.markdown("**Train a model version**")
    kind = st.segmented_control("Model kind", ["Research", "Production"], default="Research", key="cfg_kind",
                                disabled=not a["ready"])
    c1, c2, c3 = st.columns(3)
    if kind != "Production":
        test_season = c1.selectbox("Test season (final, untouched until the end)", complete[::-1] or ["—"],
                                   key="cfg_test", disabled=not a["ready"])
        earlier = [s for s in complete if s < test_season][::-1] if complete else []
        val_season = c2.selectbox("Validation season (selection + ensemble weights)", earlier or ["—"],
                                  key="cfg_val", disabled=not a["ready"])
    else:
        c1.markdown(f"Fits on **all {len(complete)} completed seasons** "
                    f"({complete[0] if complete else '—'} → {complete[-1] if complete else '—'}); in-progress seasons "
                    "are excluded.")
        c2.markdown(f"Ensemble weights, calibration check and score intervals come from an out-of-sample pass on "
                    f"**{complete[-1] if complete else '—'}** before the final refit.")
        test_season = val_season = None
    n_est = c3.select_slider("Trees per forest / boosting rounds", [100, 200, 300, 500], value=300,
                             key="cfg_trees", disabled=not a["ready"])
    t1, t2 = st.columns(2)
    use_lineup = t1.toggle("Use player-availability (lineup) features", key="cfg_lineup",
                           disabled=not cov["ready"], help=cov["message"])
    use_tuned = t2.toggle("Use latest adopted tuned parameters", key="cfg_tuned", disabled=not tuned,
                          help=("Adopted: " + ", ".join(tuned)) if tuned else "No tuned parameters adopted yet.")
    submitted = st.button("Train new model version", type="primary", icon=":material/model_training:",
                          disabled=view_only() or (not a["ready"]), key="btn_train")

if submitted:
    cfg = TrainingConfig(test_season=test_season, validation_season=val_season, n_estimators=n_est,
                         lineup_features=bool(use_lineup), model_params=tuned if use_tuned else {})
    bar = st.progress(0.0, text="Starting…")
    fn = train_production if kind == "Production" else train_models
    try:
        version, res, _ = fn(progress=lambda f, msg: bar.progress(min(max(f, 0.0), 1.0), text=msg), cfg=cfg)
        st.session_state.train_result = {"version": version, "seconds": res.seconds, "kind": res.kind}
    except InsufficientDataError as exc:
        st.session_state.train_result = {"error": str(exc)}
    except ValueError as exc:
        st.session_state.train_result = {"error": f"Configuration error: {exc}"}
    D.clear_caches()
    bar.empty()

tr = st.session_state.train_result
if tr:
    if "error" in tr:
        st.error(tr["error"], icon=":material/error:")
    else:
        meta = D.model_metadata(tr["version"])
        if tr["kind"] == "research":
            ens, elo = meta["test_metrics"]["ensemble"], meta["test_metrics"]["baseline_elo"]
            where = f"Test season {meta['split']['test_season']}"
        else:
            ens, elo = meta["validation_metrics"]["ensemble"], meta["validation_metrics"]["baseline_elo"]
            where = f"Out-of-sample check on {meta['split']['validation_season']} (before final refit)"
        st.success(f"Saved **{tr['version']}** ({tr['kind']}) in {tr['seconds']:.0f}s and set it active. {where}: "
                   f"ensemble accuracy {ens['accuracy']:.1%}, log loss {ens['log_loss']:.4f} "
                   f"(Elo {elo['accuracy']:.1%}, {elo['log_loss']:.4f}).",
                   title="Training complete", icon=":material/check_circle:")

# ---------------------------------------------------------------- tuning
st.subheader("Hyper-parameter tuning (validation only)", divider="orange")
st.caption("Seeded random search per model. Each candidate is fitted on the training seasons and scored on the "
           "validation season; the test season is never used. Trial 0 is the current default configuration, and a "
           "tuned configuration is adopted only if it lowers validation log loss by at least 0.0005.")
with st.container(horizontal=True, vertical_alignment="bottom"):
    n_iter = st.select_slider("Trials per model", [4, 8, 12, 20], value=8, key="tune_iter", disabled=not a["ready"])
    tmodels = st.multiselect("Models", list(CLASSIFIERS), default=list(CLASSIFIERS), key="tune_models",
                             format_func=MODEL_LABELS.get, disabled=not a["ready"])
    tune_lineup = st.toggle("With lineup features", key="tune_lineup", disabled=not cov["ready"])
    run_tune = st.button("Run tuning", icon=":material/tune:", key="btn_tune", disabled=view_only() or (not a["ready"] or not tmodels))
st.caption("Tuning all four models with 8 trials takes several minutes on the full dataset "
           "(CLI: `python -m nba_edge.ml.cli tune`).")
if run_tune:
    bar = st.progress(0.0, text="Starting…")
    try:
        st.session_state.tune_result = tune(cfg=TrainingConfig(lineup_features=bool(tune_lineup)), n_iter=n_iter,
                                            models=tuple(tmodels),
                                            progress=lambda f, m: bar.progress(min(max(f, 0.0), 1.0), text=m))["path"]
    except (InsufficientDataError, ValueError) as exc:
        st.error(str(exc))
    bar.empty()

runs = list_tuning_runs()
if runs:
    pick = st.selectbox("Tuning run", runs, format_func=lambda p: p.stem.replace("tuning_", "Run "), key="tune_pick",
                        width=320)
    t = load_tuning(pick)
    st.caption(f"Train {t['split']['train_seasons'][0]} → {t['split']['train_seasons'][-1]} ({t['n_train']:,} games) · "
               f"validation {t['split']['validation_season']} ({t['n_validation']:,}) · test season "
               f"{t['split']['test_season_excluded']} excluded · lineup features: {t.get('lineup_features', False)}")
    dec = pd.DataFrame([{"model": MODEL_LABELS[k], **v} for k, v in t["decisions"].items()])
    st.dataframe(dec, hide_index=True, width="stretch", alt="Tuning decisions",
                 column_config={"default_log_loss": st.column_config.NumberColumn("Original log loss", format="%.4f"),
                                "best_log_loss": st.column_config.NumberColumn("Best log loss", format="%.4f"),
                                "improvement": st.column_config.NumberColumn(format="%.4f"),
                                "adopted": st.column_config.CheckboxColumn("Adopted")})
    trials = pd.DataFrame(t["trials"])
    trials["params"] = trials["params"].map(lambda p: ", ".join(f"{k}={v}" for k, v in p.items()))
    with st.expander(f"All {len(trials)} tested configurations", icon=":material/list:"):
        st.dataframe(trials.sort_values(["model", "log_loss"]), hide_index=True, width="stretch", alt="Tuning trials",
                     column_config={c: st.column_config.NumberColumn(format="%.4f")
                                    for c in ("log_loss", "brier", "roc_auc", "accuracy")})

# ---------------------------------------------------------------- registry
st.subheader("Model registry", divider="orange")
versions = registry.list_versions()
if not versions:
    st.caption("No model versions saved yet.")
else:
    st.dataframe(pd.DataFrame(versions), hide_index=True, width="stretch", alt="Saved model versions",
                 column_config={
                     "active": st.column_config.CheckboxColumn("Active"),
                     "test_accuracy": st.column_config.NumberColumn("Eval acc.", format="percent"),
                     "test_log_loss": st.column_config.NumberColumn("Eval log loss", format="%.4f"),
                     "test_brier": st.column_config.NumberColumn("Eval Brier", format="%.4f"),
                     "lineup_features": st.column_config.CheckboxColumn("Lineup"),
                     "tuned": st.column_config.CheckboxColumn("Tuned"),
                 })

    def _activate():
        registry.set_active(st.session_state.reg_pick)
        D.clear_caches()

    with st.container(horizontal=True, vertical_alignment="bottom"):
        st.selectbox("Version", [v["version"] for v in versions], key="reg_pick", width=320,
                     format_func=lambda v: f"{v} ({registry.version_kind(v)})")
        st.button("Set as active model", icon=":material/published_with_changes:", on_click=_activate,
                  key="btn_activate", disabled=view_only())
    dep, dep_kind = registry.deployment_version()
    st.caption(f"Active research: **{registry.active_version('research')}** · active production: "
               f"**{registry.active_version('production')}** · live predictions use **{dep}** ({dep_kind}). "
               "Activating an older version is a rollback for that kind; no files are deleted.")
