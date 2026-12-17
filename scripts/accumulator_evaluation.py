"""Accumulator evaluation report (upgrade part 5). Read-only: reads the database and saved accumulators, writes nothing.

    python scripts/accumulator_evaluation.py [--since 2026-11-15] [--saved accumulators.json]

Prints: calibration of each sport's probability source, saved accumulators (legs, leg accuracy, combined chance
against results, EV, hypothetical return, maximum drawdown), a replay of the builder's defaults on past days
(stated and record-adjusted combined chance), whether linking same-match football legs helps, and each market's
own record. Results are in docs/audit/09_ACCUMULATOR_QUALITY.md.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from nba_edge import acc_eval as E  # noqa: E402
from nba_edge import acc_quality as Q  # noqa: E402
from nba_edge import market_eval  # noqa: E402


def main() -> None:
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--since", default="2026-11-15")
    ap.add_argument("--saved", help="a copy of accumulators.json (default: read from storage, if configured)")
    a = ap.parse_args()
    pd.set_option("display.width", 220)
    pd.set_option("display.max_columns", 30)
    from nba_edge.leagues.goals import screen
    goals = screen()

    print("== Calibration of each probability source (each sport on its own results)")
    cal = Q.calibration_rows(goals_df=goals)
    for (sport, kind), c in sorted(Q.calibration_table(cal).items()):
        print(f"  {sport:14s} {kind:15s} n={c['n']:5d}  error {c['ece'] * 100:4.1f} pts  bias {c['bias_pp']:+5.1f} pts  "
              f"{c['status']}")

    print("\n== Saved accumulators (removed ones left out)")
    try:
        slips = json.loads(Path(a.saved).read_text()) if a.saved else None
        df, s = E.saved_accumulators(slips)
        print(df.round(3).to_string(index=False))
        print({k: (round(v, 3) if isinstance(v, float) else v) for k, v in s.items()})
    except Exception as exc:  # noqa: BLE001
        print(f"  not available: {exc}")

    print("\n== Replay of the builder's defaults on past days")
    legs = E.history_legs(since=a.since, goals_df=goals)
    print(f"  {len(legs):,} settled legs, {legs['day'].min()} to {legs['day'].max()}")
    for priced in (False, True):
        t = E.replay_table(legs, priced_only=priced, cal_rows=None if priced else cal)
        print(t.round(3).to_string(index=False))

    print("\n== Same-match football legs: linked by the score model vs multiplied")
    print(E.pair_scores(E.same_match_pairs(legs)))

    print("\n== Each market's own record")
    print(market_eval.run().round(3).to_string(index=False))


if __name__ == "__main__":
    main()
