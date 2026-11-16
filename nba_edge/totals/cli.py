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
    args = ap.parse_args(argv)
    cfg = TotalsConfig()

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
