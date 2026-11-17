"""Totals command line (research only; reads the database read-only, never places bets).

    python -m nba_edge.totals.cli audit             eligible games, exclusions, complete seasons
    python -m nba_edge.totals.cli train-baseline    chronological train / validation / test; saves a research version
    python -m nba_edge.totals.cli show [VERSION]    metrics of a saved version

Exit codes of the guarded commands: 3 refused (stale results / pipeline lock), 5 predict-day --require-market refused
or rolled back (nothing recorded), 6 invalid totals configuration such as NBA_EDGE_TOTALS_DECISION_MAX_AGE_MINUTES
(nothing written), 7 predict-day model version not accepted - not an exact model folder name, an alias of a pinned
version, or pinned files that do not match (nothing predicted or recorded).
"""

from __future__ import annotations

import argparse
import json
import sys

from nba_edge.totals.config import TotalsConfig, models_dir
from nba_edge.totals.market_config import TotalsConfigError

CONFIG_EXIT = 6        # invalid totals-specific configuration (e.g. NBA_EDGE_TOTALS_DECISION_MAX_AGE_MINUTES)
MODEL_EXIT = 7         # model version not accepted (not an exact folder name, alias of a pinned name, pin mismatch)


def _fmt_table(metrics: dict, keys=("n", "total_mae", "total_rmse", "total_bias", "within_10", "margin_mae",
                                    "home_mae", "away_mae")) -> str:
    rows = [f"  {'':26s}" + "".join(f"{k:>11s}" for k in keys)]
    for name, m in metrics.items():
        if not isinstance(m, dict) or "total_mae" not in m:
            continue
        cells = "".join(f"{m.get(k, float('nan')):>11.3f}" if k != "n" else f"{m.get(k, 0):>11d}" for k in keys)
        rows.append(f"  {name:26s}{cells}")
    return "\n".join(rows)


def _print_readiness(r: dict) -> None:
    print(f"market readiness for {r['game_date']} at {r['checked_at_utc']} (decision-time lines must be observed at "
          f"most {r['decision_max_age_minutes']} min before the prediction): {r['ready']} ready, "
          f"{r['not_ready']} without a valid line")
    for g in r["games"]:
        print(f"  {g['game_id']} {g['matchup']} (tipoff {g['tipoff_utc']}): {'READY' if g['ready'] else 'NO LINE'}")
        for b in g["bookmakers"]:
            print(f"      {b['bookmaker']}: line {b['line']} over {b['over_odds']} / under {b['under_odds']} observed "
                  f"{b['observed_at_utc']} - usable until {b['usable_until_utc']}")
        for b, why in sorted(g["unavailable"].items()):
            print(f"      {b}: {why}")
        for x in g["rejected"]:
            print(f"      rejected snapshot ({x['bookmaker']}): {x['reason']}")
    for s in r["skipped"]:
        print(f"  skipped {s['game_id']}: {s['reason']}")


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="nba_edge.totals.cli")
    sub = ap.add_subparsers(dest="cmd", required=True)
    sub.add_parser("audit")
    tb = sub.add_parser("train-baseline")
    tb.add_argument("--no-save", action="store_true")
    sh = sub.add_parser("show")
    sh.add_argument("version", nargs="?")
    sub.add_parser("compare", help="Phase C: walk-forward comparison on selection folds; locks the selection")
    ho = sub.add_parser("holdout", help="Phase C: score the locked selection once on the hold-out season")
    ho.add_argument("study_dir")
    mg = sub.add_parser("migrate", help="Phase D: install totals tracking tables (dry run unless --apply)")
    mg.add_argument("--apply", action="store_true", help="apply the additive migration (requires approval)")
    mg.add_argument("--unit", choices=("tracking", "comparisons"), default="tracking",
                    help="tracking = Phase D tables (default); comparisons = Phase E4 market-comparison table")
    pd_ = sub.add_parser("predict-day", help="Phase D: record research predictions for a date's scheduled games")
    pd_.add_argument("--date", required=True)
    pd_.add_argument("--version", default=None)
    pd_.add_argument("--dry-run", action="store_true")
    pd_.add_argument("--require-market", action="store_true",
                     help="all or nothing: refuse the whole run unless every fixture has a valid decision-time totals "
                          "line, and record every row in one transaction (exit code 5 = refused or rolled back, "
                          "nothing recorded)")
    mr = sub.add_parser("market-readiness", help="read-only: decision-time totals evidence a prediction made now "
                                                 "would carry, per fixture")
    mr.add_argument("--date", required=True)
    sub.add_parser("settle", help="Phase D: settle research predictions from verified final scores")
    sub.add_parser("report", help="Phase D: model-accuracy summary per model version")
    ov = sub.add_parser("odds-validate", help="Phase E2: validate a manual totals odds CSV (read-only)")
    ov.add_argument("--csv", required=True)
    ov.add_argument("--report", help="where to write the validation report (default: <csv>.validation.json)")
    oi = sub.add_parser("odds-import", help="Phase E2: import a validated totals odds CSV (writes; needs approval)")
    oi.add_argument("--csv", required=True)
    oi.add_argument("--report", help="validation report from odds-validate (default: <csv>.validation.json)")
    oi.add_argument("--confirm", required=True, help="first 12 hex characters of the CSV's sha256")
    av = sub.add_parser("odds-api-validate", help="Phase E5b: validate an archived Odds API capture (read-only)")
    av.add_argument("capture", help="path to <capture_id>.meta.json")
    av.add_argument("--report", help="where to write the report (default: <capture_id>.validation.json)")
    av.add_argument("--max-age-minutes", type=float, default=None,
                    help="maximum provider last_update age (default NBA_EDGE_ODDS_API_MAX_PROVIDER_AGE_MINUTES or 5)")
    ai = sub.add_parser("odds-api-import", help="Phase E5b: import a validated capture (writes; needs approval)")
    ai.add_argument("capture", help="path to <capture_id>.meta.json")
    ai.add_argument("--report", required=True, help="validation report from odds-api-validate")
    ai.add_argument("--confirm", default=None, help="first 12 hex characters of the raw response sha256")
    sub.add_parser("odds-api-quota", help="Phase E5b: credit ledger status (read-only)")
    co = sub.add_parser("odds-api-capture-once", help="Phase E5c: ONE genuine Odds API request (needs explicit "
                                                     "approval flag and NBA_EDGE_ODDS_API_KEY)")
    co.add_argument("--bookmakers", required=True, help="1-10 allowlisted bookmaker keys, comma separated")
    co.add_argument("--approve-one-request", action="store_true", help="required: permits exactly one network request")
    co.add_argument("--capture-dir", default=None, help="capture folder (else NBA_EDGE_ODDS_CAPTURE_DIR; required)")
    co.add_argument("--ledger", default=None, help="quota ledger file (else NBA_EDGE_ODDS_QUOTA_LEDGER; required)")
    co.add_argument("--window-hours", type=float, default=36, help="commencement window from now (1-72, default 36)")
    mc_ = sub.add_parser("market-compare", help="Phase E4: decision-time vs closing evidence (dry run unless --apply)")
    mc_.add_argument("--apply", action="store_true", help="insert new immutable comparison rows (requires approval)")
    sub.add_parser("market-report", help="Phase E4: market-comparison coverage report (read-only)")
    args = ap.parse_args(argv)
    cfg = TotalsConfig()

    if args.cmd in ("odds-validate", "odds-import"):
        from pathlib import Path

        from nba_edge.totals import odds_csv
        path = Path(args.csv)
        data = path.read_bytes()
        rpath = Path(args.report) if args.report else path.with_name(path.name + ".validation.json")
        if args.cmd == "odds-validate":
            rep = odds_csv.validate_csv(data, path.name)
            print(f"file {path.name}  sha256 {rep['file_sha256']}  database {rep['database']}")
            for e in rep["file_errors"]:
                print(f"  FILE ERROR: {e}")
            for r in rep["rows"]:
                tag = "ACCEPT" if r["status"] == "accepted" else "REJECT"
                desc = (f"{r.get('game_id') or '?':10s} {r['canonical_bookmaker'] or r['bookmaker']:<18s} "
                        f"{r['selection']:<5s} {r['total_line']} @ {r['decimal_odds']}  {r['captured_at_utc']}")
                print(f"  line {r['line']:>4d} {tag}  {desc}" + ("" if tag == "ACCEPT" else "  <- " + "; ".join(r["reasons"])))
            s = rep["summary"]
            print(f"\nsummary: {s['rows']} rows, {s['accepted']} accepted, {s['rejected']} rejected; "
                  f"{s['valid_snapshots']}/{s['snapshots']} complete snapshots; {s['games']} game(s); "
                  f"bookmakers {s['bookmakers']}")
            if s["rejection_reasons"]:
                print(f"rejections by reason: {s['rejection_reasons']}")
            print(f"note: {rep['bookmaker_identity']}")
            odds_csv.write_report(rep, rpath)
            print(f"\nreport: {rpath}\n" + ("VALID - import possible after approval with: odds-import --csv "
                                           f"{path} --confirm {rep['file_sha256'][:12]}" if rep["ok"]
                                           else "NOT VALID - nothing can be imported until every row is accepted"))
            return 0 if rep["ok"] else 1
        try:
            res = odds_csv.import_csv(data, path.name, rpath, args.confirm)
        except (odds_csv.ImportRefused, RuntimeError) as exc:
            print(f"import refused: {exc}")
            return 3
        print(json.dumps({k: res[k] for k in ("run_id", "refresh_id", "snapshots_inserted", "quotes_inserted",
                                               "duplicates_skipped")}, indent=2))
        return 0

    if args.cmd in ("odds-api-validate", "odds-api-import", "odds-api-quota", "odds-api-capture-once"):
        from nba_edge.totals import odds_api_capture as C
        from nba_edge.totals import odds_quota as Q
        if args.cmd == "odds-api-capture-once":
            try:
                r = C.capture_once(args.bookmakers, approve=args.approve_one_request, capture_directory=args.capture_dir,
                                   ledger_file=args.ledger, window_hours=args.window_hours)
            except Q.QuotaRefused as exc:
                print(f"refused by quota guard: {exc}\naudit: {json.dumps(exc.audit)}")
                return 3
            except (C.CaptureError, Q.QuotaError, ValueError) as exc:
                print(str(exc))
                return 3
            s = r["settle"]
            print(f"capture {r['capture_id']}  HTTP {r['http_status']}\nmetadata: {r['meta_path']}\ncredits: "
                  f"{s['credits'] if s['credits'] is not None else str(r['estimate']['credits']) + ' (estimate)'} "
                  f"({s['basis']}); provider remaining {s['remaining']}\nnext (read-only): odds-api-validate "
                  f"{r['meta_path']}\nno further request will be made")
            return 0 if r["http_status"] == 200 else 4
        if args.cmd == "odds-api-quota":
            try:
                print(json.dumps(Q.Ledger().status(Q.Budget.from_env()), indent=2))
            except Q.QuotaError as exc:
                print(f"quota ledger problem: {exc}")
                return 3
            return 0
        if args.cmd == "odds-api-validate":
            rep = C.validate_capture(args.capture, max_age_minutes=args.max_age_minutes)
            print(f"capture {rep['capture_id']}  sha256 {rep['raw_sha256']}  retrieved {rep['retrieved_at_utc']}")
            for e in rep["file_errors"]:
                print(f"  FILE ERROR: {e}")
            for p in rep["pairs"]:
                tag = "ACCEPT" if p["status"] == "accepted" else "REJECT"
                age = "?" if p["provider_age_seconds"] is None else f"{p['provider_age_seconds']:.0f}s"
                print(f"  {tag} {p['event_id'][:14]:14s} {p['identity']:<34s} {p['line']} @ {p['over_odds']}/"
                      f"{p['under_odds']}  game {p['game_id'] or '-'}  provider age {age}"
                      + ("" if tag == "ACCEPT" else "  <- " + "; ".join(p["reasons"])))
            for r in rep["rejected"]:
                if r["stage"] == "parse":
                    print(f"  REJECT {str(r['event_id'])[:14]:14s} {r['bookmaker'] or '(event)':<34s} <- {r['reason']}")
            s = rep["summary"]
            print(f"\nsummary: {s['events']} event(s), {s['accepted_pairs']} accepted totals market(s), "
                  f"{s['rejected_items']} rejected item(s); reasons {s['rejection_reasons']}")
            print(f"quota: headers {rep['quota']['headers']}; estimate {rep['quota']['estimate']}")
            if rep["already_imported_run_id"]:
                print(f"note: this capture was already imported (run #{rep['already_imported_run_id']})")
            out = C.write_report(rep, args.report or C.default_report_path(args.capture))
            print(f"report: {out}\n" + (f"ELIGIBLE - import after approval with: odds-api-import {args.capture} "
                                        f"--report {out} --confirm {rep['raw_sha256'][:12]}" if rep["eligible"]
                                        else "NOT ELIGIBLE - nothing can be imported"))
            return 0 if rep["eligible"] else 1
        try:
            r = C.import_capture(args.capture, args.report, args.confirm)
        except (C.ImportRefused, RuntimeError) as exc:
            print(f"import refused: {exc}")
            return 3
        print(json.dumps({k: r.get(k) for k in ("status", "run_id", "refresh_id", "snapshots_inserted",
                                                 "quotes_inserted", "duplicates_skipped")}, indent=2))
        return 0
    if args.cmd == "migrate":
        from nba_edge.totals import migration
        unit = migration.UNITS[args.unit]
        p = migration.plan(unit=unit)
        print(json.dumps(p, indent=2))
        if not args.apply:
            print("\ndry run only - nothing was changed. Re-run with --apply after approval.")
            return 0
        if p["lock"]["held"] or p["name_conflicts"] or p["integrity"] != "ok" or p["missing_prerequisites"]:
            print("refused: lock held, name conflict, integrity problem or missing prerequisite schema")
            return 3
        print(json.dumps(migration.apply(unit=unit), indent=2))
        return 0
    if args.cmd in ("market-compare", "market-report"):
        from nba_edge.totals import market_comparison as MC
        from nba_edge.totals import market_config as mconf
        try:
            mconf.decision_max_age_minutes()               # configuration first: exit 6 before anything else
            if args.cmd == "market-report":
                print(json.dumps(MC.report(), indent=2, default=str))
                return 0
            r = MC.generate(apply=args.apply)
        except TotalsConfigError as exc:
            print(f"refused: invalid totals configuration: {exc}. Nothing was written.")
            return CONFIG_EXIT
        except RuntimeError as exc:
            print(f"refused: {exc}")
            return 3
        for b in r["predictions"]:
            cat = b["category"] if b["state"] == "ready" else b["state"]
            print(f"  prediction {b['prediction_id']} {b['game_id']}: {cat}"
                  + (f" ({b['reason']})" if b["reason"] else ""))
            for x in b["rows"]:
                print(f"      {x['bookmaker']}: {x['status']}")
        print(f"new {len(r['new'])} · unchanged {r['unchanged']} · conflicts {len(r['conflicts'])} · stored not "
              f"reproduced {len(r['stored_not_reproduced'])} · inserted {r['inserted']}"
              + ("" if r["applied"] else "  (dry run - nothing written; --apply after approval)"))
        print(MC.NOTE)
        return 0 if not r["conflicts"] else 4
    if args.cmd == "market-readiness":
        from nba_edge.totals import tracking
        try:
            _print_readiness(tracking.market_readiness(args.date))
        except TotalsConfigError as exc:
            print(f"refused: invalid totals configuration: {exc}")
            return CONFIG_EXIT
        return 0
    if args.cmd == "predict-day":
        from nba_edge.totals import tracking
        from nba_edge.totals.freshness import FreshnessCheckError, StaleResults
        try:
            r = tracking.predict_day(args.date, args.version or tracking.DEFAULT_VERSION, record=not args.dry_run,
                                     require_market=args.require_market)
        except TotalsConfigError as exc:
            print(f"refused: invalid totals configuration: {exc}. Nothing was predicted or recorded.")
            return CONFIG_EXIT
        except (tracking.ModelVersionError, tracking.PinIntegrityError) as exc:
            print(f"refused: model version not accepted: {exc}. Nothing was predicted or recorded.")
            return MODEL_EXIT
        except tracking.MarketEvidenceMissing as exc:
            print(f"refused: {exc}. Nothing was predicted or recorded.")
            _print_readiness(exc.report)
            return 5
        except tracking.RecordingRefused as exc:            # atomic require-market run rolled back
            print(f"refused: {exc}.")
            return 5
        except StaleResults as exc:
            rep = exc.report
            print(f"refused: {rep['missing_count']} regular-season result(s) before {rep['prediction_date']} are "
                  f"missing; latest date with complete results: {rep['latest_complete_date'] or 'none'}")
            for m in rep["missing"]:
                print(f"  {m['game_date']}  {m['game_id']}  {m['matchup']}  ({m['reason']})")
            print("Import the missing results, then try again. Nothing was predicted or recorded.")
            return 3
        except FreshnessCheckError as exc:
            print(f"refused: {exc}. Nothing was predicted or recorded.")
            return 3
        for p in r["predictions"]:
            f, x = p["fixture"], p["projection"]
            print(f"  {f['game_id']} {f['away_team']} @ {f['home_team']}: total {x['pred_total']:.1f} "
                  f"[{x['total_lo']:.0f}-{x['total_hi']:.0f}] home {x['pred_home_pts']:.1f} away {x['pred_away_pts']:.1f}")
            mk = p.get("market") or {}
            for b in mk.get("bookmakers", []):
                ref = " (reference)" if b["bookmaker"] == mk.get("reference_bookmaker") else ""
                m = b["model_probabilities"]
                print(f"      {b['bookmaker']}{ref}: line {b['line']} over {b['over_odds']} / under {b['under_odds']} "
                      f"snapshot {b['snapshot_id']} observed {b['observed_at_utc']} - model P(over) {m['over']:.3f} "
                      f"P(under) {m['under']:.3f} P(push) {m['push']:.3f}")
            if not mk.get("bookmakers"):
                print("      no genuine decision-time bookmaker line - market fields left empty")
        for s in r["skipped"]:
            print(f"  skipped {s['game_id']}: {s['reason']}")
        print(f"recorded {len(r['recorded_ids'])} research prediction(s) with {r['model_version']}"
              + (" (dry run)" if args.dry_run else ""))
        return 0
    if args.cmd == "settle":
        from nba_edge.totals import tracking
        r = tracking.settle_totals()
        print({k: v for k, v in r.items() if k != "details"})
        return 0
    if args.cmd == "report":
        from nba_edge.totals import tracking
        print(json.dumps(tracking.performance_report(), indent=2, default=str))
        return 0

    if args.cmd in ("compare", "holdout"):
        from pathlib import Path

        from nba_edge.totals import comparison as C
        from nba_edge.totals.data import complete_seasons, eligible_games, load_final_fixtures, load_team_games
        from nba_edge.totals.features import build_totals_frame
        tg, _ = eligible_games(load_team_games(), load_final_fixtures())
        seasons = complete_seasons(tg, cfg)
        print(f"building features for {tg['game_id'].nunique():,} eligible games ...", flush=True)
        frame = build_totals_frame(tg, cfg)
        frame = frame[frame["season"].isin(seasons) & frame["total"].notna()].reset_index(drop=True)
        if args.cmd == "compare":
            out = C.study_dir()
            res = C.run_selection(frame, seasons, cfg, out, progress=lambda m: print(m, flush=True))
            print("\nWALK-FORWARD (selection folds " + ", ".join(C.SELECTION_SEASONS) + ")")
            print(_fmt_table({**res["metrics"], "SELECTED": res["selected_metrics"]}))
            for t, d in res["selection"]["choice"].items():
                print(f"  {t}: best={d['best_by_pooled_mae']} -> selected {d['selected']} ({d['reason']})")
            print(f"\nlocked: {out / 'selection.json'}")
            return 0
        res = C.evaluate_holdout(frame, seasons, cfg, Path(args.study_dir), progress=lambda m: print(m, flush=True))
        print(f"\nHOLD-OUT {res['holdout_season']} (scored once) - {res['disclosure']}")
        print(_fmt_table(res["metrics"]))
        from nba_edge.totals import registry
        sel = json.loads((Path(args.study_dir) / "selection.json").read_text(encoding="utf-8"))
        version = registry.save_version(res["model_object"], {
            "kind": "research_phase_c_locked", "study_dir": str(args.study_dir), "selection": sel["choice"],
            "fit_seasons": [s for s in seasons if s < res["holdout_season"]], "holdout_metrics": res["metrics"],
            "disclosure": res["disclosure"]}, {"holdout_predictions": res["predictions"]})
        print(f"\nsaved locked research model: {models_dir() / version}")
        return 0

    if args.cmd == "audit":
        from nba_edge.totals.data import complete_seasons, eligible_games, load_final_fixtures, load_team_games
        tg_all = load_team_games()
        tg, excl = eligible_games(tg_all, load_final_fixtures())
        print(f"stored games {tg_all['game_id'].nunique():,} · eligible {tg['game_id'].nunique():,} · "
              f"excluded {len(excl)}")
        if len(excl):
            print(excl.to_string(index=False))
        print("complete seasons:", ", ".join(complete_seasons(tg, cfg)))
        return 0
    if args.cmd == "train-baseline":
        from nba_edge.totals.training import train_baseline
        version, res = train_baseline(cfg=cfg, save=not args.no_save,
                                      progress=lambda f, m: print(f"  [{f:4.0%}] {m}", flush=True))
        print(f"\nsplit: train {res.split['train_seasons'][0]}..{res.split['train_seasons'][-1]} · validation "
              f"{res.split['validation_season']} · test {res.split['test_season']}; alphas {res.alphas}")
        print("\nVALIDATION\n" + _fmt_table(res.validation))
        print("\nTEST (scored once)\n" + _fmt_table(res.test))
        cov = res.test["model"]["interval_coverage"]
        print(f"\n{cov['level']:.0%} interval coverage on test: total {cov['total']:.3f} · margin {cov['margin']:.3f}")
        print(f"\nsaved: {models_dir() / version}" if version else "\n(not saved)")
        return 0
    if args.cmd == "show":
        from nba_edge.totals.integrity import ModelVersionError, PinIntegrityError
        from nba_edge.totals.registry import load_metadata
        try:
            meta = load_metadata(args.version)
        except (ModelVersionError, PinIntegrityError) as exc:
            print(f"refused: model version not accepted: {exc}")
            return MODEL_EXIT
        if not meta:
            print("no saved totals version")
            return 1
        keys = ("version", "kind", "split", "alphas", "data", "fit_seasons", "disclosure")
        print(json.dumps({k: meta[k] for k in keys if k in meta}, indent=2, default=str))
        if meta.get("test_metrics"):
            print("\nTEST\n" + _fmt_table(meta["test_metrics"]))
        elif meta.get("holdout_metrics"):
            print("\nHOLD-OUT\n" + _fmt_table(meta["holdout_metrics"]))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
