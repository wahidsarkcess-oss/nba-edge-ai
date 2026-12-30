"""The final test: the app's own code on the matches since July 2026, which no number was chosen on."""
import runpy
import sys
from pathlib import Path

sys.argv = [sys.argv[0], *sys.argv[1:3], "2026-07-01", "2100-01-01"]
runpy.run_path(str(Path(__file__).with_name("football_stats_backtest.py")), run_name="__main__")
