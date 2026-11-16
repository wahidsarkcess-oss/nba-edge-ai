"""Totals command line (research only; reads the database read-only, never places bets).

    python -m nba_edge.totals.cli audit             eligible games, exclusions, complete seasons
    python -m nba_edge.totals.cli train-baseline    chronological train / validation / test; saves a research version
    python -m nba_edge.totals.cli show [VERSION]    metrics of a saved version
"""

from __future__ import annotations

import argparse
import json
import sys

from nba_edge.totals.config import TotalsConfig, models_dir


def _fmt_table(metrics: dict, keys=("n", "total_mae", "total_rmse", "total_bias", "within_10", "margin_mae",
                                    "home_mae", "away_mae")) -> str:
    rows = [f"  {'':26s}" + "".join(f"{k:>11s}" for k in keys)]
    for name, m in metrics.items():
        if not isinstance(m, dict) or "total_mae" not in m:
            continue
        cells = "".join(f"{m.get(k, float('nan')):>11.3f}" if k != "n" else f"{m.get(k, 0):>11d}" for k in keys)
        rows.append(f"  {name:26s}{cells}")
    return "\n".join(rows)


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
    args = ap.parse_args(argv)
    cfg = TotalsConfig()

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
        from nba_edge.totals.registry import load_metadata
        meta = load_metadata(args.version)
        if not meta:
            print("no saved totals version")
            return 1
        print(json.dumps({k: meta[k] for k in ("version", "split", "alphas", "data")}, indent=2))
        print("\nTEST\n" + _fmt_table(meta["test_metrics"]))
        return 0
    return 2


if __name__ == "__main__":
    sys.exit(main())
