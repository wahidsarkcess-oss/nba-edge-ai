"""Command line entry points.

    python -m nba_edge.ml.cli audit
    python -m nba_edge.ml.cli train [--lineup] [--tuned]              # research model (held-out test)
    python -m nba_edge.ml.cli train --production [--lineup] [--tuned] # production model (all completed seasons)
    python -m nba_edge.ml.cli tune [--iter 12] [--lineup]             # validation-only tuning
    python -m nba_edge.ml.cli backtest --folds 4 [--lineup] [--tuned]
    python -m nba_edge.ml.cli players --season 2026-27                # download player game logs
    python -m nba_edge.ml.cli refresh                                 # daily: results, players, fixtures, injuries, settle
    python -m nba_edge.ml.cli fixtures [--season 2026-27]             # refresh schedule + live scoreboard
    python -m nba_edge.ml.cli predict-day [--date YYYY-MM-DD]         # predict & record scheduled games
    python -m nba_edge.ml.cli settle                                  # fill outcomes of finished games
    python -m nba_edge.ml.cli daily status|prepare|predict|run|monitor|postgame|report|quality   # daily pipeline
    python -m nba_edge.ml.cli odds refresh|status|compare|assess      # read-only odds + time-aligned assessments
    python -m nba_edge.ml.cli odds import --csv file.csv              # manual odds import
"""

from __future__ import annotations

import argparse
import json
import sys
from datetime import date

from nba_edge.ml.audit import audit_database
from nba_edge.ml.config import TrainingConfig
from nba_edge.ml.training import InsufficientDataError, train_models, train_production


def _progress(f: float, msg: str) -> None:
    print(f"[{f:6.1%}] {msg}", flush=True)


def _cfg(args) -> TrainingConfig:
    params = {}
    if getattr(args, "tuned", False):
        from nba_edge.ml.tuning import latest_selected_params
        params = latest_selected_params()
        print("Using tuned parameters:", json.dumps(params, default=str) if params else "none adopted (defaults)")
    return TrainingConfig(lineup_features=getattr(args, "lineup", False), model_params=params)


def _daily(args) -> int:
    from nba_edge import collection
    from nba_edge import daily_orchestrator as orch
    if args.action == "status":
        print("Source health:")
        print(collection.source_health().to_string(index=False))
        c = collection.coverage()
        print()
        print("Data-collection coverage:")
        for k, v in c.items():
            print(f"  {k:45s} {v}")
        ready = collection.fixture_readiness_table()
        if len(ready):
            print()
            print("Upcoming fixtures (next 24 h):")
            print(ready[["game_id", "matchup", "tipoff_utc", "status", "problem"]].to_string(index=False))
        h = collection.source_health()
        if args.trigger == "scheduler":  # hourly health task also runs the local evidence quality check
            try:
                print()
                print(orch.format_result(orch.quality(args.trigger)))
            except orch.JobLocked as exc:
                print(f"evidence quality check skipped: {exc}")
        return 0 if not h["status"].str.startswith("unavailable").any() else 1
    if args.action == "report":
        rep = collection.daily_report(args.date or orch.eastern_today(), save=True)
        print(json.dumps(rep, indent=2, default=str))
        print()
        print(f"Saved to {collection.REPORT_DIR}")
        return 0
    jobs = {"prepare": lambda: orch.prepare(args.trigger), "predict": lambda: orch.predict(args.trigger),
            "quality": lambda: orch.quality(args.trigger),
            "run": lambda: orch.run_daily(args.trigger),
            "monitor": lambda: orch.monitor(args.trigger, force=args.force),
            "postgame": lambda: orch.postgame(args.trigger, gate=args.gate)}
    try:
        res = jobs[args.action]()
    except orch.JobLocked as exc:
        print(f"SKIPPED: {exc}", file=sys.stderr)
        return 6
    print(orch.format_result(res))
    return orch.exit_code(res)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nba_edge.ml.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit")
    tr = sub.add_parser("train")
    tr.add_argument("--production", action="store_true")
    tu = sub.add_parser("tune")
    tu.add_argument("--iter", type=int, default=12)
    bt = sub.add_parser("backtest")
    bt.add_argument("--folds", type=int, default=4)
    for p in (tr, tu, bt):
        p.add_argument("--lineup", action="store_true", help="use player-availability features")
    for p in (tr, bt):
        p.add_argument("--tuned", action="store_true", help="use the latest adopted tuned parameters")
    pl = sub.add_parser("players")
    pl.add_argument("--season", required=True)
    rf = sub.add_parser("refresh")
    rf.add_argument("--season", default=None)
    rf.add_argument("--steps", default=None, help="comma list: results,players,schedule,live,injuries,settle")
    fx = sub.add_parser("fixtures")
    fx.add_argument("--season", default=None)
    pdy = sub.add_parser("predict-day")
    pdy.add_argument("--date", default=str(date.today()))
    sub.add_parser("settle")
    dl = sub.add_parser("daily", help="daily intelligence pipeline")
    dl.add_argument("action", choices=["status", "prepare", "predict", "run", "monitor", "postgame", "report",
                                       "quality"])
    dl.add_argument("--trigger", default="cli", choices=["cli", "scheduler", "ui"])
    dl.add_argument("--force", action="store_true", help="monitor: refresh odds even if nothing is due")
    dl.add_argument("--gate", action="store_true", help="postgame: skip API calls when no result can be due")
    dl.add_argument("--date", default=None, help="report: US-Eastern game date (default today ET)")
    od = sub.add_parser("odds", help="read-only betting-market data")
    od.add_argument("action", choices=["refresh", "import", "status", "compare", "assess"])
    od.add_argument("--provider", default="nba_cdn")
    od.add_argument("--csv", default=None, help="CSV file for 'import' (template: docs/odds_import_template.csv)")
    args = ap.parse_args(argv)

    if args.cmd == "audit":
        a = audit_database()
        print(json.dumps({k: v for k, v in a.to_dict().items() if k != "missing_stats"}, indent=2, default=str))
        return 0 if a.ready else 1
    try:
        if args.cmd == "train":
            fn = train_production if args.production else train_models
            version, res, _ = fn(cfg=_cfg(args), progress=_progress)
            print(f"Saved {res.kind} model {version} in {res.seconds:.0f}s")
            metrics = res.validation if args.production else res.test
            label = f"out-of-sample {res.split.validation_season}" if args.production else f"test {res.split.test_season}"
            for k, v in metrics.items():
                if k != "scores":
                    print(f"  {label} {k:22s} acc={v['accuracy']:.3f} logloss={v['log_loss']:.4f} "
                          f"brier={v['brier']:.4f} auc={v['roc_auc']:.3f}")
            for k, v in metrics.get("scores", {}).items():
                print(f"  {label} scores {k:30s} homeMAE={v['home']['mae']:.2f} awayMAE={v['away']['mae']:.2f} "
                      f"totalMAE={v['total_mae']:.2f}")
        elif args.cmd == "tune":
            from nba_edge.ml.tuning import tune
            r = tune(cfg=TrainingConfig(lineup_features=args.lineup), n_iter=args.iter, progress=_progress)
            for name, d in r["decisions"].items():
                print(f"  {name:20s} default={d['default_log_loss']:.4f} best={d['best_log_loss']:.4f} "
                      f"-> {'ADOPTED' if d['adopted'] else 'kept original'} ({d['reason']})")
            print("Saved", r["path"])
        elif args.cmd == "backtest":
            from nba_edge.ml.backtest import run_backtest
            r = run_backtest(cfg=_cfg(args), max_folds=args.folds, progress=_progress)
            print("Saved", r["path"])
        elif args.cmd == "players":
            from nba_edge.players.ingest import fetch_player_season
            path, rep = fetch_player_season(args.season)
            print(path.name, rep.message, f"duplicates={rep.duplicates} invalid={rep.invalid}")
        elif args.cmd == "refresh":
            from nba_edge.daily import refresh_all, results_staleness
            from nba_edge.players.availability import injury_freshness
            steps = tuple(args.steps.split(",")) if args.steps else None
            out = refresh_all(season=args.season, steps=steps)
            st = results_staleness()
            print(f"Results imported through {st['last_result_date']}; finished games not yet imported: "
                  f"{st['missing_final_games']}")
            print(injury_freshness()["message"])
            return 0 if all(v["ok"] for v in out.values()) else 4
        elif args.cmd == "fixtures":
            from nba_edge.fixtures import current_season_label, refresh_live, refresh_schedule
            print(refresh_schedule(args.season or current_season_label()))
            print(refresh_live())
        elif args.cmd == "predict-day":
            from nba_edge.daily import predict_day
            from nba_edge.players.availability import injury_freshness
            fresh = injury_freshness()
            if fresh["stale"]:
                print("WARNING:", fresh["message"])
            for p in predict_day(args.date):
                if "error" in p:
                    print(f"  {p['game_id']}: {'duplicate' if p.get('duplicate') else 'skipped'} - {p['error']}")
                else:
                    print(f"  {p['game_id']} {p['away_team']} @ {p['home_team']}: P(home)={p['home_win_prob']:.3f} "
                          f"score {p['pred_home_pts']:.0f}-{p['pred_away_pts']:.0f} [{p['confidence_level']}] "
                          f"lineup {'complete' if p['lineup']['complete'] else 'incomplete'} "
                          f"#{p.get('prediction_id')}")
                    for w in p.get("data_warnings", []):
                        print("     WARNING:", w)
        elif args.cmd == "daily":
            return _daily(args)
        elif args.cmd == "odds":
            from nba_edge.markets.ingest import RateLimited, import_csv, open_issues, refresh_provider, refresh_status
            if args.action in ("refresh", "import"):
                try:
                    if args.action == "refresh":
                        r = refresh_provider(args.provider)
                    else:
                        if not args.csv:
                            print("--csv is required for import", file=sys.stderr)
                            return 2
                        from pathlib import Path
                        r = import_csv(Path(args.csv).read_bytes(), Path(args.csv).name)
                except RateLimited as exc:
                    print(str(exc), file=sys.stderr)
                    return 5
                print({k: v for k, v in r.items() if k != "row_errors"})
                for e in r["row_errors"]:
                    print("  row error:", e)
                return 0 if r["status"] == "success" else 3
            if args.action == "status":
                st = refresh_status()
                print({k: st[k] for k in ("last_capture_utc", "capture_age_minutes", "stale", "stale_threshold_minutes",
                                          "latest_failed")})
                print("last success:", st["last_success"])
                print("last failure:", st["last_failure"])
                print(f"open mapping issues: {len(open_issues())}")
            if args.action == "assess":
                from nba_edge.markets.intelligence import build_alignment, summary_counts
                from nba_edge.markets.market_backtest import run_market_backtest
                res = build_alignment()
                print("INFORMATIONAL ONLY - not a betting recommendation.")
                print(summary_counts(res))
                av = res["availability"]
                if len(av):
                    print(av.groupby(["comparison_type", "available"]).size().to_string())
                bt = run_market_backtest()
                print({k: bt[k] for k in ("predictions", "excluded_missing_results", "excluded_missing_decision_odds",
                                          "valid_comparisons", "small_sample")})
            if args.action == "compare":
                from nba_edge.markets.compare import model_vs_market
                mv = model_vs_market()
                print("INFORMATIONAL ONLY - not a betting recommendation.")
                print(mv.to_string(index=False) if len(mv) else "no predictions with game ids")
        elif args.cmd == "settle":
            from nba_edge.tracker import settle_detailed
            r = settle_detailed()
            print(f"pending evaluated: {r['evaluated']} | eligible: {r['eligible']} | settled: {r['settled']} | "
                  f"still pending: {r['pending']} {r['pending_by_reason']}")
            for d in r["details"].itertuples():
                extra = f"{d.away_pts:.0f}-{d.home_pts:.0f} ({d.source})" if d.decision == "settle" else d.reason
                print(f"  #{d.prediction_id} {d.game_id} {d.away_team} @ {d.home_team}: {d.decision} - {extra}")
    except InsufficientDataError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
