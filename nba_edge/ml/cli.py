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
from pathlib import Path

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
    lr = sub.add_parser("live-report", help="live performance per market and model version (settled outcomes)")
    lr.add_argument("--period", choices=["daily", "weekly", "monthly", "all-time"], default="all-time")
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
    mk = sub.add_parser("markets", help="engine v2: three-market models, acceptance gate, performance ledger")
    mk.add_argument("action", choices=["walkforward", "train", "gate", "promote", "rollback", "status",
                                       "performance", "predict"])
    mk.add_argument("--seasons", default="2022-23,2023-24,2024-25,2025-26", help="walkforward: test seasons")
    mk.add_argument("--predictions", default=None, help="gate: walkforward predictions CSV (default: latest)")
    mk.add_argument("--champion", default="legacy_lineup", help="gate: model name in the walkforward frame")
    mk.add_argument("--challenger", default="v2")
    mk.add_argument("--version", default=None, help="promote: market model version (default: newest)")
    mk.add_argument("--market", default="all", choices=["all", "total"],
                    help="gate/promote/rollback: 'total' = totals-only gate and per-market champion pointer "
                         "(moneyline and spread are never affected)")
    mk.add_argument("--period", default="all-time", choices=["daily", "weekly", "monthly", "all-time"])
    mk.add_argument("--date", default=None, help="predict: game date (default: all eligible fixtures)")
    args = ap.parse_args(argv)
    if args.cmd == "markets":
        return markets_command(args)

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
            from nba_edge.market_settlement import settle_markets
            m = settle_markets()
            print(f"market settlements: written {m['written']} (settled {m['settled']}, void {m['void']}) | "
                  f"already settled {m['already_settled']} | pending {m['pending']} {m['pending_by_reason']} | "
                  f"duplicates {m['integrity']['duplicates']} | tracker disagreements "
                  f"{len(m['integrity']['tracker_disagreements'])} | scores changed after settlement "
                  f"{len(m['integrity']['score_changed_after_settlement'])}")
        elif args.cmd == "live-report":
            from nba_edge.active_models import champion_banner
            from nba_edge.live_performance import records, summary_table
            print(f"Active: {champion_banner()} | accuracy uses every settled row; units/ROI/CLV only rows staked "
                  "at a verified decision-time price")
            t = summary_table(records(), args.period)
            import pandas as pd
            with pd.option_context("display.width", 220, "display.max_columns", 40):
                print("Predictions, graded and simulated bets (sim_* = 1 unit on every priced prediction, a tracking "
                      "baseline):")
                print(t.to_string(index=False, float_format=lambda x: f"{x:.3f}") if len(t) else "no settled outcomes yet")
                from nba_edge.live_performance import price_rule_ledger, price_rule_table
                pr = price_rule_table(price_rule_ledger(), args.period)
                print("\nPrice-rule bets (the moneyline bets the app recommends):")
                print(pr.to_string(index=False, float_format=lambda x: f"{x:.3f}") if len(pr) else "none yet")
    except InsufficientDataError as exc:
        print(str(exc), file=sys.stderr)
        return 2
    except RuntimeError as exc:
        print(str(exc), file=sys.stderr)
        return 3
    return 0


def markets_command(args) -> int:
    """Engine v2 workflow. Promotion only through the acceptance gate (or an explicit rollback)."""
    import pandas as pd
    from nba_edge.ml import promotion as pr
    if args.action == "walkforward":
        import dataclasses
        from nba_edge.features import load_team_games
        from nba_edge.ml import registry
        from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
        from nba_edge.ml.market_models import MarketConfig
        from nba_edge.ml.walkforward import run_walkforward
        tg = load_team_games()
        legacy_version, _ = registry.deployment_version()
        prod = TrainingConfig.from_dict(registry.load_metadata(legacy_version)["config"])
        cfgs = {"legacy_lineup": dataclasses.replace(prod, lineup_features=True),
                "legacy_nolineup": dataclasses.replace(prod, lineup_features=False)}
        from nba_edge.ml.training import load_matchups
        m, _ = load_matchups(cfg=cfgs["legacy_lineup"])
        lt = compute_lineup_table(tg, load_player_rows())
        r = run_walkforward(m, tg, cfgs, args.seasons.split(","), MarketConfig(), lineup_table=lt)
        for name, v in r["moneyline"].items():
            print(f"  {name:16s} n={v['n']} acc={v['accuracy']:.3f} brier={v['brier']:.4f} "
                  f"logloss={v['log_loss']:.4f} ece={v['ece']:.3f}")
        print("Saved", r["path"])
        return 0
    if args.action == "train":
        from nba_edge.features import load_team_games
        from nba_edge.ml.audit import audit_database
        from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
        from nba_edge.ml.market_models import MarketConfig, build_dataset, run_production
        from nba_edge.ml.matchups import build_matchups
        tg = load_team_games()
        m, _ = build_matchups(tg)
        res = run_production(tg, m, audit_database().complete_seasons, MarketConfig(),
                             lineup_table=compute_lineup_table(tg, load_player_rows()))
        version = pr.save_market_version(res)
        print(f"Saved market model {version} (NOT promoted; run 'markets gate' then 'markets promote').")
        print(json.dumps(res["combiner"], indent=1, default=float)[:1500])
        return 0
    if args.market == "total" and args.action in ("gate", "promote", "rollback"):
        return _totals_market_command(args)
    if args.action == "gate":
        from nba_edge.ml.backtest import backtests_dir
        path = args.predictions or max(backtests_dir().glob("walkforward_*_predictions.csv"), default=None)
        if path is None:
            print("No walkforward predictions found; run 'markets walkforward' first.", file=sys.stderr)
            return 2
        df = pd.read_csv(path)
        r = pr.evaluate_challenger(df, args.champion, args.challenger)
        print(json.dumps(r, indent=1, default=float))
        print(f"{'PASS' if r['promote'] else 'FAIL'}: challenger {args.challenger} vs champion {args.champion} "
              f"on {r['n_games']} out-of-sample games ({path})")
        return 0 if r["promote"] else 1
    if args.action == "promote":
        from nba_edge.ml.backtest import backtests_dir
        path = args.predictions or max(backtests_dir().glob("walkforward_*_predictions.csv"), default=None)
        if path is None:
            print("No walkforward evidence; promotion refused.", file=sys.stderr)
            return 2
        r = pr.evaluate_challenger(pd.read_csv(path), args.champion, args.challenger)
        if not r["promote"]:
            print("Acceptance criteria not met; champion unchanged:", r["checks"], file=sys.stderr)
            return 1
        version = args.version or pr.load_registry()["versions"][-1]
        _, meta = pr.load_market_bundle(version)
        evidence_json = Path(str(path).replace("_predictions.csv", ".json"))
        evidence_cfg = (json.loads(evidence_json.read_text(encoding="utf-8")).get("market_config")
                        if evidence_json.exists() else None)
        diff = pr.config_mismatch(meta["config"], evidence_cfg)
        if diff:
            print(f"Version {version} was not trained with the configuration the evidence tested "
                  f"(differs in: {', '.join(diff)}); promotion refused.", file=sys.stderr)
            return 1
        pr.set_champion(version, f"passed acceptance gate vs {args.champion} on {r['n_games']} games "
                                 f"(log loss {r['log_loss_diff']:+.4f}, P(better)={r['prob_better']:.2f}; {path})")
        print(f"Champion market model: {version}")
        return 0
    if args.action == "rollback":
        print("Champion:", pr.rollback()["champion"])
        return 0
    if args.action == "status":
        print(json.dumps(pr.load_registry(), indent=1))
        return 0
    if args.action == "performance":
        from nba_edge.active_models import annotate_ledger, champion_banner, conflicting_totals
        from nba_edge.performance import build_ledger, by_period
        print("Active model per market:", champion_banner())
        lg = annotate_ledger(build_ledger())
        t = by_period(lg, args.period, ("source", "model", "tier", "market")) if len(lg) else lg
        print("Flat 1 unit per selection at the decision-time price; settled from verified finals only. "
              "'model' = the version that made each selection.")
        n_conf = len(conflicting_totals(lg)) if len(lg) else 0
        if n_conf:
            print(f"Note: {n_conf} game(s) have total selections from different models on opposite sides; "
                  "rows are labelled by model.")
        print(t.to_string(index=False) if len(t) else "no settled priced selections yet")
        return 0
    if args.action == "predict":
        from nba_edge.daily_orchestrator import predict_markets_batch
        from nba_edge.db import read_sql
        from nba_edge.features import load_team_games
        fx = read_sql("SELECT * FROM fixtures WHERE status='scheduled'" +
                      (" AND game_date=?" if args.date else ""), params=(args.date,) if args.date else ())
        r = predict_markets_batch(fx["game_id"].tolist(), fx.set_index("game_id"), load_team_games())
        print(json.dumps(r, indent=1, default=str))
        return 0
    return 2


def _totals_market_command(args) -> int:
    """Totals-only gate / promotion / rollback. Moves only the 'total' pointer of the market registry; the legacy
    production model keeps moneyline and spread (and any overall market champion is left untouched)."""
    import pandas as pd
    from nba_edge.ml import promotion as pr
    from nba_edge.ml.backtest import backtests_dir
    if args.action == "rollback":
        reg = pr.rollback_market("total")
        print("Totals champion:", (reg.get("market_champions") or {}).get("total") or "none (legacy model)")
        return 0
    path = args.predictions or max(backtests_dir().glob("walkforward_*_fair_predictions.csv"), default=None)
    if path is None:
        print("No fair walkforward predictions found; totals gate cannot run.", file=sys.stderr)
        return 2
    champion = "legacy_served" if args.champion == "legacy_lineup" else args.champion   # as served, pre-game
    version = args.version or pr.load_registry()["versions"][-1]
    from nba_edge.ml.totals_eval import live_totals_frame
    live = live_totals_frame(version)
    r = pr.evaluate_totals_challenger(pd.read_csv(path), champion, args.challenger, live=live)
    evidence_json = Path(str(path).replace("_fair_predictions.csv", ".json"))
    evidence_cfg = (json.loads(evidence_json.read_text(encoding="utf-8")).get("market_config")
                    if evidence_json.exists() else None)
    _, meta = pr.load_market_bundle(version)
    diff = pr.config_mismatch(meta["config"], evidence_cfg)
    r["version"], r["config_mismatch"] = version, diff
    print(json.dumps(r, indent=1, default=float))
    ok = r["promote"] and not diff
    print(f"{'PASS' if ok else 'FAIL'}: totals-only gate, {version} ({args.challenger} evidence) vs {champion} on "
          f"{r['n_games']} walk-forward games + {r['live']['n'] if r['live'] else 0} live games ({path})"
          + (f"; config differs in {', '.join(diff)}" if diff else ""))
    if args.action == "gate" or not ok:
        if args.action == "promote":
            print("Totals acceptance criteria not met; nothing changed.", file=sys.stderr)
        return 0 if ok else 1
    pr.set_market_champion("total", version,
                           f"passed totals-only gate vs {champion}: MAE {r['mae_diff']:+.3f} "
                           f"(P(better)={r['prob_better']:.2f}) on {r['n_games']} games, live "
                           f"{r['live']['mae_diff']:+.3f} on {r['live']['n']}; {path}")
    print(f"Totals champion market model: {version} (moneyline and spread unchanged)")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
