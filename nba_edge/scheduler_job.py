"""Entry point for scheduled runs (Windows Task Scheduler starts the venv's pythonw.exe directly).

    pythonw.exe -m nba_edge.scheduler_job <prepare|predict|run|monitor|postgame|status|report>

Why not PowerShell: on this machine Windows PowerShell started by Task Scheduler hangs before running
anything (verified with an inline one-line command), while processes started directly run normally.
Python therefore does its own logging: all output goes to logs/scheduler/<UTC date>.log with UTC
START/END lines and the job's exit code. No credentials are read or logged.
"""

from __future__ import annotations

import contextlib
import sys
from datetime import UTC, datetime
from pathlib import Path

JOBS = ("prepare", "predict", "run", "monitor", "postgame", "status", "report")
ROOT = Path(__file__).resolve().parent.parent


def _stamp() -> str:
    return datetime.now(UTC).strftime("%Y-%m-%dT%H:%M:%SZ")


def log_path() -> Path:
    d = ROOT / "logs" / "scheduler"
    d.mkdir(parents=True, exist_ok=True)
    return d / f"{datetime.now(UTC):%Y-%m-%d}.log"


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if len(argv) != 1 or argv[0] not in JOBS:
        print(f"usage: python -m nba_edge.scheduler_job {{{'|'.join(JOBS)}}}", file=sys.stderr if sys.stderr else None)
        return 2
    job = argv[0]
    cli_args = ["daily", job, "--trigger", "scheduler"] + (["--gate"] if job == "postgame" else [])
    with open(log_path(), "a", encoding="utf-8") as fh:
        fh.write(f"[{_stamp()}] START daily {job}\n")
        fh.flush()
        code = 1
        # redirect before importing the project so its loggers write to the file (pythonw has no console)
        with contextlib.redirect_stdout(fh), contextlib.redirect_stderr(fh):
            try:
                from nba_edge.ml.cli import main as cli_main
                code = cli_main(cli_args)
            except SystemExit as exc:
                code = exc.code if isinstance(exc.code, int) else 1
            except Exception:  # logged, reported through the exit code
                import traceback
                traceback.print_exc()
                code = 1
        fh.write(f"[{_stamp()}] END daily {job} exit={code}\n")
    return int(code or 0)


if __name__ == "__main__":
    raise SystemExit(main())
