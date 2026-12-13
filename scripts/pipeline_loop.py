"""Run the cloud pipeline job ("auto") every NBA_EDGE_LOOP_MINUTES, for a home computer or any always-on box.

Used by compose.pipeline.yml (docs/RUN_PIPELINE_ON_PC.md). Each run starts like a fresh GitHub runner: local
data/, logs/ and artifacts/ are cleared, the state is downloaded from the data-store release, the due jobs run
and the state is uploaded again (nba_edge.cloud.job). A failed run is logged and the loop carries on.

    python scripts/pipeline_loop.py           run forever
    python scripts/pipeline_loop.py --once    one run, then exit (exit code of the job)
"""

from __future__ import annotations

import os
import shutil
import subprocess
import sys
import time
from datetime import UTC, datetime
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
FRESH_DIRS = ("data", "logs", "artifacts")


def loop_minutes() -> int:
    try:
        return max(5, int(os.environ.get("NBA_EDGE_LOOP_MINUTES", "30")))
    except ValueError:
        return 30


def missing_settings() -> list[str]:
    return [name for name in ("NBA_EDGE_STORAGE_REPO", "NBA_EDGE_STORAGE_TOKEN") if not os.environ.get(name, "").strip()]


def run_once() -> int:
    for name in FRESH_DIRS:
        shutil.rmtree(ROOT / name, ignore_errors=True)
    print(f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S} UTC  pipeline run starting", flush=True)
    code = subprocess.call([sys.executable, "-m", "nba_edge.cloud.job", "auto"], cwd=ROOT)
    print(f"{datetime.now(UTC):%Y-%m-%d %H:%M:%S} UTC  pipeline run ended with exit code {code}", flush=True)
    return code


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    missing = missing_settings()
    if missing:
        print("Missing settings: " + ", ".join(missing) + ". Fill in .env.pipeline (see pipeline.env.example).",
              file=sys.stderr, flush=True)
        return 2
    if "--once" in argv:
        return run_once()
    minutes = loop_minutes()
    print(f"Pipeline loop: one run every {minutes} minutes. Stop with: docker compose -f compose.pipeline.yml down",
          flush=True)
    while True:
        started = time.monotonic()
        try:
            run_once()
        except Exception as exc:  # noqa: BLE001 - keep the loop alive; the next run tries again
            print(f"pipeline run crashed: {type(exc).__name__}: {exc}", flush=True)
        time.sleep(max(60.0, minutes * 60 - (time.monotonic() - started)))


if __name__ == "__main__":
    sys.exit(main())
