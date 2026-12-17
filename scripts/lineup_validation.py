"""Lineup validation report (master prompt 3): does lineup / injury information improve NBA predictions?

Read-only for production: works on a copy of the database and the saved models. Optionally first collects
older official injury reports into that copy (``--backfill-start``/``--backfill-end``), so the historical test
covers more games. Writes report.md, report.json and the per-game chances to ``--out``.

Usage:
  python scripts/lineup_validation.py --db work/nba_edge.db --models work/base --out work/out \
      [--season 2026-27] [--backfill-start 2026-10-20 --backfill-end 2026-11-13]
"""

from __future__ import annotations

import argparse
import json
import os
import sys
import time
from datetime import date
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, required=True)
    ap.add_argument("--models", type=Path, default=None, help="folder holding registry.json and model folders")
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--season", default=None, help="season to test (default: the latest stored season)")
    ap.add_argument("--version", default=None, help="model version (default: the deployed production model)")
    ap.add_argument("--backfill-start", default=None)
    ap.add_argument("--backfill-end", default=None)
    a = ap.parse_args(argv)
    a.out.mkdir(parents=True, exist_ok=True)
    os.environ["NBA_EDGE_DB_PATH"] = str(a.db.resolve())
    if a.models:
        os.environ["NBA_EDGE_MODELS_DIR"] = str(a.models.resolve())

    import pandas as pd

    from nba_edge import lineup_validation as lv
    from nba_edge.db import read_sql

    if a.backfill_start and a.backfill_end:
        from nba_edge.players import injury_reports
        t0 = time.time()
        r = injury_reports.backfill(date.fromisoformat(a.backfill_start), date.fromisoformat(a.backfill_end), a.db)
        print(f"backfill {a.backfill_start}..{a.backfill_end}: {r} in {time.time() - t0:.0f}s", flush=True)

    live = lv.live_report(a.db)
    hist = None
    if a.models:
        from nba_edge.features import load_team_games
        from nba_edge.ml import registry
        from nba_edge.ml.config import TrainingConfig
        from nba_edge.ml.lineup import load_player_rows
        from nba_edge.ml.training import feature_columns, load_matchups

        version = a.version or registry.deployment_version()[0]
        meta, bundle = registry.load_metadata(version), registry.load_bundle(version)
        cfg = TrainingConfig.from_dict(meta["config"])
        if not cfg.lineup_features:
            hist = {"state": f"{version} does not use lineup inputs"}
        else:
            t0 = time.time()
            m, _ = load_matchups(a.db, cfg)
            season = a.season or str(m["season"].max())
            m = m[(m["season"] == season) & m["home_win"].notna()].reset_index(drop=True)
            tg = load_team_games(a.db)
            pg = load_player_rows(a.db)
            tg_s, pg_s = tg[tg["season"] == season], pg[pg["season"] == season]
            exp = lv.player_expectations(tg_s, pg_s)
            names = pg.sort_values("game_date").groupby("player_id")["player_name"].last()
            from nba_edge.teams import tricode_for
            abbr = tg_s[["game_id", "team_id", "team_abbreviation", "game_date"]].copy()
            abbr["team"] = abbr["team_abbreviation"].map(lambda t: tricode_for(abbr=t) or t)
            abbr = abbr.drop(columns="team_abbreviation")
            reports = lv.report_status_table(a.db)
            values = lv.variant_lineup_values(exp, names, abbr, reports)
            # sanity: the rebuilt hindsight inputs must equal the training inputs
            chk = m[["game_id", "home_team_id", "home_lineup_missing_value"]].merge(
                values["hindsight"].rename(columns={"team_id": "home_team_id"}), on=["game_id", "home_team_id"])
            gap = float((chk["home_lineup_missing_value"] - chk["lineup_missing_value"]).abs().max()) if len(chk) else None
            print(f"hindsight rebuild max abs gap: {gap} on {len(chk)} games", flush=True)
            chances = lv.historical_variants(m, bundle, values, feature_columns(cfg))
            chances.to_csv(a.out / "historical_chances.csv", index=False)
            hist = lv.historical_summary(chances)
            hist.update({"version": version, "season": season, "rebuild_gap": gap,
                         "season_games": int(len(m)), "seconds": round(time.time() - t0)})
            print(f"historical: {hist.get('games')} paired games of {len(m)} in {season}", flush=True)
    md = lv.markdown(live, hist)
    (a.out / "report.md").write_text(md)
    (a.out / "report.json").write_text(json.dumps({"live": live, "historical": hist}, indent=1, default=str))
    print(md)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
