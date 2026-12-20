"""Data-collection compliance: per-prediction evidence status, coverage, source health and the daily report.

All functions are read-only (assessments are computed with persist=False).
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.config import PROJECT_ROOT
from nba_edge.db import read_sql

SOURCES = ("fixtures", "live_scores", "odds", "injuries", "results", "players", "database", "prediction", "settlement", "monitoring")
REPORT_DIR = PROJECT_ROOT / "logs" / "reports"


def _now():
    return pd.Timestamp(datetime.now(UTC))


def _alignment(db_path, now):
    from nba_edge.markets.intelligence import build_alignment
    return build_alignment(db_path, now=now, persist=False)


def prediction_status_table(db_path: Path | None = None, now=None, alignment: dict | None = None) -> pd.DataFrame:
    """One row per saved prediction with explicit evidence statuses."""
    from nba_edge.tracker import evaluate_settlement
    now = pd.Timestamp(now or _now())
    res = alignment or _alignment(db_path, now)
    preds, av, a = res["predictions"], res["availability"], res["assessments"]
    if preds.empty:
        return pd.DataFrame(columns=["prediction_id", "game", "prediction_time_utc", "decision_odds", "closing_odds",
                                     "result_status", "status"])
    pend = evaluate_settlement(db_path).set_index("prediction_id")["reason"].to_dict()
    from nba_edge.markets.ingest import refresh_status
    odds_failed = refresh_status(db_path)["latest_failed"]
    rows = []
    # each prediction's rows, looked up once (filtering the whole frame per prediction grew with the square of
    # the number of predictions); a group keeps the frame's row order, as the filter did
    av_by = dict(tuple(av.groupby("prediction_id", sort=False))) if len(av) else {}
    a_by = dict(tuple(a.groupby("prediction_id", sort=False))) if len(a) else {}
    for p in preds.itertuples():
        pav = av_by.get(p.prediction_id, av.iloc[0:0])

        def state(t):
            ok = pav[(pav["comparison_type"] == t) & pav["available"]]
            if len(ok):
                return True, f"captured {ok['captured_at_utc'].max()} ({ok['bookmaker'].nunique()} bookmaker(s))"
            miss = pav[pav["comparison_type"] == t]["reason"].dropna()
            return False, miss.iloc[0] if len(miss) else "no odds"
        d_ok, d_txt = state("decision")
        c_ok, c_txt = state("closing")
        tip = pd.Timestamp(p.tipoff_utc) if p.tipoff_utc else None
        is_settled = pd.notna(p.settled_at)  # NULL reads back as NaN, and bool(NaN) is True
        if is_settled:
            result = "Settled"
        else:
            reason = pend.get(p.prediction_id, "")
            if reason in ("postponed", "cancelled", "game id mismatch", "result conflict", "incomplete result"):
                result = f"Data warning: {reason}"
            elif tip is not None and tip <= now:
                result = "Awaiting result"
            else:
                result = "Prediction generated"
        if result.startswith("Data warning"):
            status = result
        elif result == "Settled":
            status = "Settled"
        elif result == "Awaiting result":
            status = "Awaiting result"
        elif odds_failed and tip is not None and tip > now:
            status = "Failed refresh"
        else:
            status = "Decision-time odds captured" if d_ok else "Decision-time odds missing"
        if c_ok and status not in ("Settled",) and not status.startswith("Data warning"):
            status = status if status in ("Awaiting result",) else "Closing odds captured"
        complete = False
        if d_ok and len(a):
            pa = a_by.get(p.prediction_id, a.iloc[0:0])
            dd = pa[pa["comparison_type"] == "decision"]
            complete = bool((dd["market_status"] == "complete").any())
        rows.append({"prediction_id": p.prediction_id, "game_id": p.game_id, "game": f"{p.away_team} @ {p.home_team}",
                     "game_date_et": p.game_date, "prediction_time_utc": p.created_at, "tipoff_utc": p.tipoff_utc,
                     "model_version": p.model_version, "model_home_prob": p.home_win_prob,
                     "decision_odds": ("Decision-time odds captured - " + d_txt) if d_ok else
                     ("Decision-time odds missing - " + d_txt),
                     "closing_odds": ("Closing odds captured - " + c_txt) if c_ok else c_txt,
                     "result_status": result, "status": status, "has_decision_odds": d_ok,
                     "has_closing_odds": c_ok, "decision_market_complete": complete,
                     "settled": bool(is_settled)})
    return pd.DataFrame(rows)


def fixture_readiness_table(db_path: Path | None = None, now=None) -> pd.DataFrame:
    """Upcoming fixtures: Ready only when every required input is present."""
    from nba_edge.daily import results_staleness
    from nba_edge.daily_orchestrator import odds_readiness
    from nba_edge.ml import registry
    from nba_edge.tracker import existing_prediction
    r = odds_readiness(db_path, now=now)
    if r.empty:
        return r
    version, _ = registry.deployment_version()
    status = []
    for f in r.itertuples():
        if version and existing_prediction(f.game_id, version, db_path) is not None:
            status.append(("Prediction generated", None))
            continue
        problems = []
        if not version:
            problems.append("no trained model")
        if not f.odds_ready:
            problems.append(f.odds_reason)
        st = results_staleness(db_path, [int(f.home_team_id), int(f.away_team_id)])
        if st["missing_final_games"]:
            problems.append(f"{st['missing_final_games']} finished game(s) not imported")
        status.append(("Ready", None) if not problems else ("Data warning", "; ".join(problems)))
    r["status"] = [s for s, _ in status]
    r["problem"] = [p for _, p in status]
    return r


def coverage(db_path: Path | None = None, now=None, alignment: dict | None = None) -> dict:
    from nba_edge.daily_orchestrator import upcoming_fixtures
    from nba_edge.markets import config as mc
    from nba_edge.markets.ingest import load_quotes, open_issues
    from nba_edge.tracker import evaluate_settlement
    now = pd.Timestamp(now or _now())
    res = alignment or _alignment(db_path, now)
    t = prediction_status_table(db_path, now, res)
    n = int(len(t))

    def pct(k):
        return round(100.0 * k / n, 1) if n else None
    q = load_quotes(db_path)
    qpre = q[q["pre_tipoff"] == 1]
    by_game = dict(tuple(qpre.groupby("effective_game_id", sort=False))) if len(qpre) else {}

    def game_quotes(gid):        # pre-tipoff quotes of one game, in stored order (one lookup, not a full scan)
        return by_game.get(gid, qpre.iloc[0:0])
    preds = res["predictions"]
    before = after = 0
    for p in preds.itertuples():
        g = game_quotes(p.game_id)
        if g.empty:
            continue
        cap = pd.to_datetime(g["captured_at_utc"], utc=True)
        created = pd.Timestamp(p.created_at)
        created = created.tz_localize("UTC") if created.tzinfo is None else created
        before += int((cap <= created).any())
        after += int(g.loc[(cap > created).to_numpy(), "sid"].nunique())
    up = upcoming_fixtures(db_path, 48, now)
    from nba_edge.markets.intelligence import load_observations
    stale = 0
    for f in up.itertuples():
        g = game_quotes(f.game_id)
        obs = load_observations(g["sid"], db_path) if len(g) else {}
        for _, gb in g.groupby("bookmaker"):
            seen = [t for sid in gb["sid"].unique() for t in obs.get(int(sid), [])] + gb["captured_at_utc"].tolist()
            if now - pd.Timestamp(max(seen)) > pd.Timedelta(minutes=mc.stale_minutes()):
                stale += 1
    ev = evaluate_settlement(db_path)
    iss = open_issues(db_path)
    # one definition of an eligible comparison everywhere (settled + complete decision AND closing moneyline
    # from the same bookmaker, counted once per game) - see nba_edge.markets.evidence
    from nba_edge.markets import evidence
    ev_sum = evidence.summary(evidence.build_evidence(db_path, now=now, alignment=res))
    eligible = ev_sum["eligible_comparisons"]
    return {
        "computed_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "predictions": n,
        "upcoming_fixtures_48h": int(len(up)),
        "fixtures_with_odds_before_prediction": before,
        "predictions_with_decision_odds": int(t["has_decision_odds"].sum()) if n else 0,
        "predictions_without_decision_odds": int((~t["has_decision_odds"]).sum()) if n else 0,
        "predictions_with_closing_odds": int(t["has_closing_odds"].sum()) if n else 0,
        "snapshots_after_prediction": after,
        "stale_bookmaker_feeds_upcoming": stale,
        "unmatched_market_events": int(iss["external_event_id"].nunique()) if len(iss) else 0,
        "awaiting_results": int((t["result_status"] == "Awaiting result").sum()) if n else 0,
        "eligible_for_settlement": int((ev["decision"] == "settle").sum()) if len(ev) else 0,
        "settled": int(t["settled"].sum()) if n else 0,
        "pct_decision_odds": pct(int(t["has_decision_odds"].sum())) if n else None,
        "pct_closing_odds": pct(int(t["has_closing_odds"].sum())) if n else None,
        "pct_complete_two_sided_decision_moneyline": pct(int(t["decision_market_complete"].sum())) if n else None,
        "pct_verified_results": pct(int(t["settled"].sum())) if n else None,
        "eligible_observations": eligible,
        "min_sample": mc.min_backtest_sample(),
        "evidence": ev_sum,
    }


def source_health(db_path: Path | None = None) -> pd.DataFrame:
    ops = read_sql("SELECT * FROM pipeline_operations ORDER BY op_id", path=db_path)
    odds_log = read_sql("SELECT * FROM odds_refresh_log ORDER BY refresh_id", path=db_path)
    rows = []
    for s in SOURCES:
        o = ops[ops["source"] == s]
        ok, bad = o[o["status"] == "success"], o[o["status"] == "failed"]
        last_ok = ok["completed_at_utc"].max() if len(ok) else None
        last_bad = bad["completed_at_utc"].max() if len(bad) else None
        last = o.iloc[-1] if len(o) else None
        if s == "odds" and len(odds_log):  # include manual refreshes made outside the orchestrator
            ol_ok = odds_log[odds_log["status"] == "success"]["finished_at_utc"].max()
            ol_bad = odds_log[odds_log["status"] == "failed"]["finished_at_utc"].max()
            last_ok = max(x for x in (last_ok, ol_ok) if isinstance(x, str)) if any(
                isinstance(x, str) for x in (last_ok, ol_ok)) else None
            last_bad = max(x for x in (last_bad, ol_bad) if isinstance(x, str)) if any(
                isinstance(x, str) for x in (last_bad, ol_bad)) else None
        if last_ok is None and last_bad is None:
            status = "no runs yet"
        elif last_bad and (last_ok is None or last_bad > last_ok):
            status = "unavailable (last attempt failed)"
        else:
            status = "ok"
        rows.append({"source": s, "status": status, "last_success_utc": last_ok, "last_failure_utc": last_bad,
                     "last_response_ms": int(last["duration_ms"]) if last is not None and pd.notna(last["duration_ms"])
                     else None,
                     "last_records_processed": int(last["records_processed"]) if last is not None and pd.notna(
                         last["records_processed"]) else None,
                     "last_error": (bad.iloc[-1]["error"] if len(bad) else None)})
    return pd.DataFrame(rows)


def last_runs(db_path: Path | None = None, limit: int = 20) -> pd.DataFrame:
    return read_sql("SELECT run_id, job, trigger, started_at_utc, completed_at_utc, status FROM pipeline_runs "
                    "ORDER BY run_id DESC LIMIT ?", (limit,), path=db_path)


def _evidence_section(db_path, now, alignment) -> dict:
    from nba_edge.markets import evidence
    s = evidence.summary(evidence.build_evidence(db_path, now=now, alignment=alignment))
    s["note"] = ("Eligible = settled from a verified final score with complete two-sided decision-time AND closing "
                 "moneyline from the same bookmaker; one per game. No conclusion before the target is reached.")
    return s


def evidence_intelligence(db_path: Path | None = None, now=None, alignment: dict | None = None,
                          task_info=True) -> dict:
    """Phase 5 report block: evidence progress, scheduler health and outstanding alerts. Read-only:
    alerts are detected in memory (nothing persisted) and merged with the stored alert history."""
    from nba_edge import evidence_monitor as M
    from nba_edge.markets import evidence
    now = pd.Timestamp(now or _now())
    ev = evidence.build_evidence(db_path, now=now, alignment=alignment)
    s = evidence.summary(ev)
    since = now - pd.Timedelta(hours=24)
    stored_new = M.newly_eligible(db_path, since)
    counted_before = set()
    lat = M.latest_audit(db_path)
    if len(lat):
        older = read_sql("SELECT DISTINCT game_id FROM evidence_audit WHERE evidence_status='Eligible' AND "
                         "evaluated_at_utc < ?", (M._iso(since),), path=db_path)
        counted_before = set(older["game_id"])
    # newly eligible games = eligible now, but not eligible in any audit row older than 24 h
    now_games = set(evidence.target_rows(ev)["game_id"]) if len(ev["predictions"]) else set()
    newly = sorted(now_games - counted_before)
    ti = M.query_tasks() if task_info is True else task_info
    alerts, sched = M.detect(db_path, now, ev, task_info=ti or None)
    hist = M.alert_history(db_path)
    open_hist = hist[hist["status"] == M.OPEN] if len(hist) else hist
    outstanding = [{"severity": a.severity, "category": a.category, "message": a.message} for a in alerts
                   if a.severity in (M.CRITICAL, M.WARNING) and not a.permanent]
    return {
        "total_predictions": s["total_predictions"],
        "newly_eligible_comparisons_24h": len(newly),
        "newly_eligible_games_24h": newly,
        "cumulative_eligible_comparisons": s["eligible_comparisons"],
        "target": s["target"], "progress_pct": s["pct_complete"], "remaining": s["remaining"],
        "missing_decision_time_odds": s["excluded_missing_decision_odds"],
        "missing_closing_odds": s["excluded_missing_closing_odds"],
        "incomplete_bookmaker_pairs": s["excluded_incomplete_prices"],
        "pending_results": s["awaiting_results"], "awaiting_closing": s["awaiting_closing"],
        "verified_settlements": s["settled"],
        "scheduler_health": sched[["job", "task", "last_start_utc", "last_exit_code", "lock_conflicts_24h",
                                   "health", "problems"]].to_dict(orient="records") if len(sched) else [],
        "task_scheduler_queried": ti is not None,
        "outstanding_critical": [a for a in outstanding if a["severity"] == M.CRITICAL],
        "outstanding_warnings": [a for a in outstanding if a["severity"] == M.WARNING],
        "stored_open_alerts": int(len(open_hist)),
        "stored_newly_eligible_audit_rows_24h": int(len(stored_new)),
    }


def daily_report(game_date: str, db_path: Path | None = None, now=None, save: bool = False,
                 task_info=True) -> dict:
    """Report for one US-Eastern game date. Historical evaluation, live performance and model-vs-market are
    reported in separate sections and never combined."""
    from nba_edge.markets.ingest import load_quotes
    now = pd.Timestamp(now or _now())
    res = _alignment(db_path, now)
    t = prediction_status_table(db_path, now, res)
    a = res["assessments"]
    fx = read_sql("SELECT * FROM fixtures WHERE game_date=?", (game_date,), path=db_path)
    q = load_quotes(db_path)
    matched = int(fx["game_id"].isin(set(q.loc[q["pre_tipoff"] == 1, "effective_game_id"])).sum()) if len(fx) else 0
    td = t[t["game_date_et"] == game_date] if len(t) else t
    ad = a[a["prediction_id"].isin(td["prediction_id"])] if len(a) and len(td) else a.iloc[0:0] if len(a) else a
    from nba_edge.markets import config as mc
    closing_candidates = 0
    for f in fx.itertuples():
        g = q[(q["effective_game_id"] == f.game_id) & (q["pre_tipoff"] == 1)]
        if len(g) and f.tipoff_utc:
            gap = pd.Timestamp(f.tipoff_utc) - pd.to_datetime(g["captured_at_utc"], utc=True).max()
            closing_candidates += int(gap <= pd.Timedelta(minutes=mc.closing_max_gap_minutes()))
    day_start = pd.Timestamp(game_date).tz_localize("America/New_York").tz_convert("UTC")
    ops = read_sql("SELECT operation, source, completed_at_utc, error FROM pipeline_operations WHERE status='failed' "
                   "AND completed_at_utc >= ?", (day_start.strftime("%Y-%m-%dT%H:%M:%SZ"),), path=db_path)
    warnings = []
    if len(td) and (~td["has_decision_odds"]).any():
        warnings.append(f"{int((~td['has_decision_odds']).sum())} prediction(s) without decision-time odds.")
    warnings += [f"{r}" for r in td.loc[td["status"].str.startswith("Data warning"), "status"]] if len(td) else []
    live = t[t["settled"]] if len(t) else t
    rep = {
        "game_date_et": game_date, "generated_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "schedule_and_data": {
            "games_scheduled": int(len(fx)), "games_matched_to_odds": matched,
            "completed_games": int((fx["status"] == "final").sum()) if len(fx) else 0,
            "postponed_or_cancelled": int(fx["status"].isin(["postponed", "cancelled"]).sum()) if len(fx) else 0,
            "provider_errors": ops.to_dict(orient="records"), "data_quality_warnings": warnings},
        "predictions": {
            "predictions_generated": int(len(td)),
            "with_decision_time_odds": int(td["has_decision_odds"].sum()) if len(td) else 0,
            "missing_decision_time_odds": int((~td["has_decision_odds"]).sum()) if len(td) else 0,
            "closing_price_candidates_captured": closing_candidates,
            "settled": int(td["settled"].sum()) if len(td) else 0,
            "pending": int((~td["settled"]).sum()) if len(td) else 0},
        "model_vs_market (informational, not a recommendation)": {
            "expected_value_assessments": int(len(ad)),
            "decision_time_assessments": int((ad["comparison_type"] == "decision").sum()) if len(ad) else 0,
            "model_market_disagreements_moderate_plus": int(
                ((ad["selection"] == "home") & ad["disagreement_class"].isin(["moderate", "large", "very large"])).sum())
            if len(ad) else 0},
        "market_evidence (eligible comparisons toward the research sample)": _evidence_section(db_path, now, res),
        "evidence_intelligence (quality control and scheduler health)": evidence_intelligence(
            db_path, now, res, task_info=task_info),
        "live_performance (all settled saved predictions, all dates)": {
            "settled": int(len(live)),
            "note": "see Performance Monitoring; kept separate from historical out-of-sample evaluation"},
    }
    if save:
        REPORT_DIR.mkdir(parents=True, exist_ok=True)
        (REPORT_DIR / f"daily_report_{game_date}.json").write_text(json.dumps(rep, indent=2, default=str),
                                                                   encoding="utf-8")
    return rep
