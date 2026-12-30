"""The app code on matches from November 2025 to May 2026.
import runpy
import sys
from pathlib import Path

sys.argv = [sys.argv[0], *sys.argv[1:3], "2025-11-01", "2026-06-01"]
runpy.run_path(str(Path(__file__).with_name("football_stats_backtest.py")), run_name="__main__")
