from datetime import date

import pandas as pd
import streamlit as st

from nba_edge.daily import predict_fixture, results_staleness
from nba_edge.fixtures import current_season_label, is_predictable, refresh_live, refresh_schedule
from nba_edge.active_models import active_champions, active_total, champion_banner, short_version
from nba_edge.ml import registry
from nba_edge.players.availability import fetch_espn_injuries, injury_freshness
from nba_edge.tracker import load_predictions
from nba_edge.ui import data as D

DB = D.db_key()
st.session_state.setdefault("dg_msg", [])

st.caption("Official NBA fixtures (NBA Stats schedule + live scoreboard). Predictions are only made for games that "
           "are scheduled and have not tipped off; live, completed, postponed and cancelled games are never "
           "predicted. Each fixture is predicted once per model version. Probabilities are estimates, not "
           "guarantees.")


def _msg(kind, text):
    st.session_state.dg_msg.append((kind, text))


def _refresh_schedule():
    st.session_state.dg_msg = []
    try:
        r = refresh_schedule(current_season_label())
        _msg("success", f"Schedule {r['season']}: {r['games']} games ({r['inserted']} new, {r['updated']} updated).")
    except RuntimeError as exc:
        _msg("error", f"{exc} Use Predictions → manual matchup as a fallback.")
    D.clear_caches()


def _refresh_live():
    st.session_state.dg_msg = []
    try:
        r = refresh_live()
        _msg("success", f"Live scoreboard {r['scoreboard_date']}: {r['games']} games updated.")
    except RuntimeError as exc:
        _msg("error", str(exc))
    D.clear_caches()


def _refresh_injuries():
    st.session_state.dg_msg = []
    try:
        r = fetch_espn_injuries()
        _msg("success", f"Injury report: {r['matched']} statuses recorded, {len(r['unmatched'])} unmatched, "
                        f"{r['delisted']} no longer listed (now unknown).")
    except RuntimeError as exc:
        _msg("error", f"{exc} Record statuses manually in Player Intelligence.")
    D.clear_caches()


with st.container(horizontal=True, vertical_alignment="bottom"):
    day = st.date_input("Date", value=date.today(), key="dg_date", width=180)
    st.button("Refresh schedule", icon=":material/sync:", on_click=_refresh_schedule, key="btn_refresh_schedule")
    st.button("Refresh live scores", icon=":material/live_tv:", on_click=_refresh_live, key="btn_refresh_live")
    st.button("Refresh injury report", icon=":material/healing:", on_click=_refresh_injuries, key="btn_refresh_injuries")

for kind, text in st.session_state.dg_msg:
    {"success": st.success, "warning": st.warning}.get(kind, st.error)(text)

# ---------------------------------------------------------------- data freshness
stale = results_staleness()
fresh = injury_freshness()
for w in stale["warnings"]:
    st.warning(w + " Run `python -m nba_edge.ml.cli refresh` (or Data Center → download the current season).",
               icon=":material/update:")
if fresh["stale"]:
    st.warning(fresh["message"], icon=":material/healing:")
else:
    st.caption(fresh["message"])

fx = D.fixtures_between(DB, str(day), str(day))
if fx.empty:
    st.info("No fixtures stored for this date. Refresh the schedule, or pick another date.", icon=":material/event_busy:")
    st.page_link("app_pages/ensemble_predictions.py", label="Manual matchup prediction", icon=":material/arrow_forward:")
    st.stop()

fx = fx.assign(tipoff_et=pd.to_datetime(fx["tipoff_utc"], utc=True).dt.tz_convert("America/New_York")
               .dt.strftime("%H:%M ET"))
counts = fx["status"].value_counts()
with st.container(horizontal=True):
    for s in ("scheduled", "live", "final", "postponed", "cancelled"):
        if s in ("scheduled", "live", "final") or counts.get(s, 0):
            st.metric(s.capitalize(), int(counts.get(s, 0)), border=True)

version, kind = registry.deployment_version()
champions = active_champions(legacy_version=version)
if version:
    st.caption(f"Predicting with **{version}** ({kind} model). Active model per market: "
               f"**{champion_banner(champions)}**.")
else:
    st.warning("No trained model yet - train one in the Model Training Center.", icon=":material/model_training:")

tracked = load_predictions()
tracked = tracked[tracked["game_id"].isin(fx["game_id"])] if not tracked.empty else tracked
done_ids = set(tracked.loc[tracked["model_version"] == version, "game_id"]) if version and not tracked.empty else set()
todo = [r for r in fx.to_dict(orient="records") if is_predictable(r)[0] and r["game_id"] not in done_ids]
# games still missing a prediction from the active totals champion (when that is a market model)
mk_todo = ([r for r in fx.to_dict(orient="records") if is_predictable(r)[0]
            and active_total(r["game_id"])["source"] != "market_predictions"]
           if champions["total"]["engine"] == "market" else [])


def _predict_all():
    st.session_state.dg_msg = []
    n_ok, errors = 0, []
    for r in todo:
        out = predict_fixture(r)
        if "error" in out:
            errors.append(f"{r['away_team']} @ {r['home_team']}: {out['error']}")
        else:
            n_ok += 1
    _msg("success", f"Predicted and recorded {n_ok} game(s) in the Prediction Tracker.")
    if mk_todo:   # market champions (e.g. totals) predict their markets too
        from nba_edge.daily_orchestrator import predict_markets_batch
        from nba_edge.features import load_team_games
        try:
            ids = [r["game_id"] for r in mk_todo]
            mk = predict_markets_batch(ids, fx.set_index("game_id"), load_team_games())
            errs = [f"{x['game_id']}: {x['error']}" for x in mk.get("fixtures", []) if x.get("error")]
            _msg("success" if not errs else "warning",
                 f"Market champions ({champion_banner(champions)}): {len(ids) - len(errs)} game(s) recorded"
                 + (f"; skipped {'; '.join(errs)}" if errs else "."))
        except Exception as exc:
            _msg("warning", f"Market champion predictions failed: {exc}")
    for e in errors:
        _msg("error", e)
    D.clear_caches()


st.button(f"Predict {len(todo)} scheduled game(s) and save to tracker"
          + (f" (+{len(mk_todo)} for TOTALS: {short_version(champions['total']['version'])})" if mk_todo else ""),
          type="primary", icon=":material/online_prediction:", on_click=_predict_all, key="btn_predict_day",
          disabled=not version or not (todo or mk_todo))
if done_ids:
    st.caption(f"{len(done_ids)} fixture(s) on this date already have a prediction from {version}; they are not "
               "predicted again.")

latest = (tracked.sort_values("prediction_id").groupby("game_id").tail(1).set_index("game_id")
          if not tracked.empty else pd.DataFrame())
for r in fx.to_dict(orient="records"):
    with st.container(border=True):
        c1, c2, c3 = st.columns([3, 2, 4], vertical_alignment="center")
        c1.markdown(f"**{r['away_team']} @ {r['home_team']}**  \n{r['tipoff_et']} · {r.get('arena') or ''}")
        status = r["status"]
        color = {"scheduled": "blue", "live": "red", "final": "gray", "postponed": "orange", "cancelled": "orange"}
        tip = pd.to_datetime(r["tipoff_utc"], utc=True, errors="coerce")
        tip_passed = status == "scheduled" and pd.notna(tip) and tip <= pd.Timestamp.now(tz="UTC")
        with c2:
            if tip_passed:  # stored status is stale: the game has probably started
                st.badge("TIPOFF PASSED", color="orange")
                st.caption("Stored status not refreshed since tipoff - use Refresh live scores.")
            else:
                st.badge(status.upper(), color=color.get(status, "gray"))
            if status in ("live", "final") and pd.notna(r["home_score"]):
                st.markdown(f"{r['away_team']} {int(r['away_score'])} – {int(r['home_score'])} {r['home_team']}  \n"
                            f"{r['status_text']}")
        with c3:
            if r["game_id"] in latest.index:
                p = latest.loc[r["game_id"]]
                tot = active_total(r["game_id"], legacy=p.to_dict())
                tot_iv = (f" ({tot['lo']:.0f}–{tot['hi']:.0f})" if tot["lo"] is not None and pd.notna(tot["lo"])
                          else "")
                home_fav = p["home_win_prob"] >= 0.5
                winner = p["home_team"] if home_fav else p["away_team"]
                st.markdown(
                    f"Predicted winner **{winner}** · {p['home_team']} {p['home_win_prob']:.0%} / "
                    f"{p['away_team']} {p['away_win_prob']:.0%}  \n"
                    f"Score ({short_version(p['model_version'])}) {p['away_team']} {p['pred_away_pts']:.0f} ({p['away_pts_lo']:.0f}–{p['away_pts_hi']:.0f}) – "
                    f"{p['home_team']} {p['pred_home_pts']:.0f} ({p['home_pts_lo']:.0f}–{p['home_pts_hi']:.0f})  \n"
                    f"Total **{tot['value']:.0f}**{tot_iv} ({tot['label']}) · margin "
                    f"{p['pred_margin']:+.1f} ({p['margin_lo']:+.0f}–{p['margin_hi']:+.0f}) "
                    f"({short_version(p['model_version'])}) · 80% intervals  \n"
                    f"Confidence: {p['uncertainty']} · "
                    + ("lineup complete" if p["lineup_complete"] else ":orange[lineup incomplete]")
                    + f" · #{p['prediction_id']} ({p['model_version']})")
                if tot["note"]:
                    st.caption(f"Total: {tot['note']}.")
                if pd.notna(p["actual_home_pts"]):
                    st.caption(f"Result: {p['actual_winner']} won · pick {'correct' if p['correct'] else 'wrong'}")
            elif status != "scheduled":
                st.caption(f"Not predictable ({status}).")
            else:
                ok, why = is_predictable(r)
                st.caption("Not yet predicted." if ok else why)
