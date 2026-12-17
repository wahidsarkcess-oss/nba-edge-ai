"""Run the part 4 market intelligence backtest on a database (read-only) and print the summary.

    python scripts/market_intel_backtest.py [--db PATH] [--out DIR]

Writes summary.json and rows.csv to --out when given. Uses only stored odds; places no bets.
"""

from __future__ import annotations

import argparse
import json
import sys
from pathlib import Path

import pandas as pd

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))

from nba_edge.market_intel import backtest


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--db", type=Path, default=None)
    ap.add_argument("--out", type=Path, default=None)
    a = ap.parse_args()
    r = backtest.run(a.db)
    summary = {k: v for k, v in r.items() if k != "rows"}
    pd.set_option("display.width", 220)
    print(json.dumps(summary["coverage"], indent=1, default=str))
    print(pd.DataFrame(summary["calibration"]).round(4).to_string(index=False))
    print(pd.DataFrame(summary["probability_quality"]).round(4).to_string(index=False))
    cols = ["strategy", "sport", "market", "bets", "won", "push", "lost", "units", "roi", "roi_lo", "roi_hi",
            "clv_n", "clv_mean", "clv_lo", "clv_hi", "beat_close", "sharp_clv_n", "sharp_clv_mean"]
    s = pd.DataFrame(summary["strategies"])
    print(s[[c for c in cols if c in s.columns]].round(3).to_string(index=False))
    print(pd.DataFrame(summary["gate_counts"]).to_string(index=False))
    if a.out:
        a.out.mkdir(parents=True, exist_ok=True)
        (a.out / "summary.json").write_text(json.dumps(summary, indent=1, default=str), encoding="utf-8")
        r["rows"].drop(columns=["reasons"], errors="ignore").to_csv(a.out / "rows.csv", index=False)


if __name__ == "__main__":
    main()
