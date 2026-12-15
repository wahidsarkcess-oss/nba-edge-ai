"""The NBA's official injury report (free PDFs, published through the day): what was KNOWN before each game.

Why: the Dec 6 audit found the models were trained on who actually played (hindsight) but predict from an
incomplete live injury feed. Keeping the official report as it stood shortly before tipoff gives training and
backtests the same information a prediction would have had.

* Files: ``https://ak-static.cms.nba.com/referee/injury/Injury-Report_YYYY-MM-DD_HH_MM{AM|PM}.pdf`` (every 15
  minutes in recent seasons); older seasons used ``..._HH{AM|PM}.pdf`` on the hour. Times are US Eastern.
* Text layout (one row per player; date, time, matchup and team are printed only when they change, and a long
  reason wraps onto the next lines)::

      Injury Report: 02/23/26 04:30 PM
      Game Date Game Time Matchup Team Player Name Current Status Reason
      02/23/2026 07:00 (ET) SAS@DET San Antonio Spurs Ingram, Harrison Out G League - Two-Way
      Plumlee, Mason Out
      Return to Competition
      Detroit Pistons Jones, Isaac Out G League - Two-Way

* For each game day we keep the latest report published at least ``LEAD_MINUTES`` before each tipoff slot.
"""

from __future__ import annotations

import argparse
import io
import json
import re
import sys
import time
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd
import requests

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.teams import NBA_TEAMS, _ALIASES, tricode_for

ET = ZoneInfo("America/New_York")
BASE_URL = "https://ak-static.cms.nba.com/referee/injury/Injury-Report_"
LEAD_MINUTES = 30            # a report must be out this long before tipoff to count as "known before the game"
SEARCH_BACK_MINUTES = 240    # how far back to look for the latest report before a cut-off
STEP_MINUTES = 15
DEFAULT_TIPOFF_ET = (19, 0)  # used when a game day has no tipoff times (imported game logs only)

STATUSES = {"out": "out", "doubtful": "doubtful", "questionable": "questionable", "probable": "probable",
            "available": "available"}
_TEAM_NAMES = sorted(list(NBA_TEAMS.values()) + list(_ALIASES), key=len, reverse=True)
_ROW = re.compile(
    r"^(?:(?P<date>\d{2}/\d{2}/\d{4})\s+)?"
    r"(?:(?P<time>\d{1,2}:\d{2})\s*\(ET\)\s+)?"
    r"(?:(?P<matchup>[A-Z]{2,3}@[A-Z]{2,3})\s*)?"
    r"(?:(?P<team>" + "|".join(re.escape(n) for n in _TEAM_NAMES) + r")\s*)?"
    r"(?:(?P<nys>NOT YET SUBMITTED)"
    r"|(?P<player>[^,\d][^,]*?,\s*\S.*?)\s+(?P<status>Out|Doubtful|Questionable|Probable|Available)\b\s*(?P<reason>.*))?"
    r"\s*$")
_HEADER = re.compile(r"^(Injury\s+Report:|Page\s+\d+\s+of\s+\d+|Game\s+Date\s+Game\s+Time)")
_STAMP = re.compile(r"Injury\s+Report:\s*(\d{2})/(\d{2})/(\d{2,4})\s+(\d{1,2}):(\d{2})\s*([AP]M)")


# ---------------------------------------------------------------- parsing

def report_time(text: str) -> datetime | None:
    """Publication time printed on the report (US Eastern, timezone-aware)."""
    m = _STAMP.search(text or "")
    if not m:
        return None
    mo, d, y, hh, mm, ap = m.groups()
    y = int(y) + (2000 if len(y) == 2 else 0)
    h = int(hh) % 12 + (12 if ap == "PM" else 0)
    return datetime(y, int(mo), int(d), h, int(mm), tzinfo=ET)


def parse_report(text: str) -> list[dict]:
    """Rows of one report's text: game_date, game_time_et, matchup, team (tricode), player_name, status, reason."""
    rows: list[dict] = []
    ctx = {"date": None, "time": None, "matchup": None, "team": None}
    last = None
    for raw in (text or "").splitlines():
        line = " ".join(raw.split())
        if not line or _HEADER.match(line):
            continue
        m = _ROW.match(line)
        if m is None:
            if last is not None:                      # a reason that wrapped onto the next line
                last["reason"] = f"{last['reason']} {line}".strip() if last["reason"] else line
            continue
        g = m.groupdict()
        if g["date"]:
            mo, d, y = g["date"].split("/")
            ctx["date"] = f"{y}-{mo}-{d}"
        if g["time"]:
            ctx["time"] = g["time"]
        if g["matchup"]:
            ctx["matchup"], ctx["team"] = g["matchup"], None
        if g["team"]:
            ctx["team"] = tricode_for(g["team"])
        if not (g["player"] or g["nys"]):
            continue                                  # a line that only sets the date/time/matchup/team
        if not ctx["date"] or not ctx["team"]:
            last = None
            continue
        if g["nys"]:
            last = None
            rows.append({"game_date": ctx["date"], "game_time_et": ctx["time"], "matchup": ctx["matchup"],
                         "team": ctx["team"], "player_name": "", "status": "not_submitted", "reason": None})
            continue
        reason = re.sub(r"(\w)- (\w)", r"\1-\2", (g["reason"] or "").strip())   # "Two- Way" -> "Two-Way"
        last = {"game_date": ctx["date"], "game_time_et": ctx["time"], "matchup": ctx["matchup"],
                "team": ctx["team"], "player_name": re.sub(r"(\w)- (\w)", r"\1-\2", g["player"].strip()), "status": STATUSES[g["status"].lower()],
                "reason": None if reason in ("", "-") else reason}
        rows.append(last)
    # one row per (game day, team, player): a player can appear once per report
    seen, out = set(), []
    for r in rows:
        k = (r["game_date"], r["team"], r["player_name"])
        if k not in seen:
            seen.add(k)
            out.append(r)
    return out


def pdf_text(data: bytes) -> str:
    """The report as one text line per printed row.

    pypdf's plain extraction puts every word of the official report on its own line, so the words are put back
    into rows by where they sit on the page (same height = same row, left to right)."""
    from pypdf import PdfReader
    reader = PdfReader(io.BytesIO(data))
    pages = []
    for page in reader.pages:
        lines = _page_lines(page)
        pages.append("\n".join(_merge_wrapped(lines)) if lines else (page.extract_text() or ""))
    return "\n".join(pages)


def _merge_wrapped(lines: list[tuple[float, str]]) -> list[str]:
    """Put each wrapped reason back on its player's row.

    A reason that wraps is centred on its row, so its first part sits just above the player's line and the rest
    just below. Each line that is only part of a reason goes to the player line nearest to it on the page."""
    kinds = []
    for _, text in lines:
        m = _ROW.match(text)
        if _HEADER.match(text) or _STAMP.search(text):
            kinds.append("skip")
        elif m and (m.group("player") or m.group("nys")):
            kinds.append("player")
        elif m:
            kinds.append("context")
        else:
            kinds.append("reason")
    players = [i for i, k in enumerate(kinds) if k == "player"]
    above: dict[int, list[str]] = {i: [] for i in players}
    below: dict[int, list[str]] = {i: [] for i in players}
    for i, k in enumerate(kinds):
        if k != "reason" or not players:
            continue
        y = lines[i][0]
        j = min(players, key=lambda p: (abs(lines[p][0] - y), p < i))   # nearest; a tie goes to the row above
        (above if j > i else below)[j].append(lines[i][1])
    out = []
    for i, (_, text) in enumerate(lines):
        if kinds[i] == "reason" and players:
            continue
        if kinds[i] == "player":
            m = _ROW.match(text)
            head, inline = (text[:m.start("reason")], m.group("reason")) if m.group("player") else (text, "")
            parts = [p for p in above[i] + [inline] + below[i] if p and p.strip()]
            text = f"{head.rstrip()} {' '.join(parts)}".strip()
        out.append(text)
    return out


def _page_lines(page, tol: float = 2.5) -> list[tuple[float, str]]:
    chunks: list[tuple[float, float, str]] = []

    def visit(text, cm, tm, font_dict, font_size):
        t = " ".join((text or "").split())
        if not t:
            return
        x = tm[4] * cm[0] + tm[5] * cm[2] + cm[4]
        y = tm[4] * cm[1] + tm[5] * cm[3] + cm[5]
        chunks.append((x, y, t))

    page.extract_text(visitor_text=visit)
    rows: list[list] = []                       # [y, [(x, text), ...]]
    for x, y, t in sorted(chunks, key=lambda c: (-c[1], c[0])):
        if rows and abs(rows[-1][0] - y) <= tol:
            rows[-1][1].append((x, t))
        else:
            rows.append([y, [(x, t)]])
    return [(y, " ".join(t for _, t in sorted(parts))) for y, parts in rows]


# ---------------------------------------------------------------- finding reports

def report_urls(t_et: datetime) -> list[str]:
    """Candidate file names for a report time (15-minute style, plus the older on-the-hour style)."""
    h12 = t_et.hour % 12 or 12
    ap = "AM" if t_et.hour < 12 else "PM"
    day = t_et.strftime("%Y-%m-%d")
    urls = [f"{BASE_URL}{day}_{h12:02d}_{t_et.minute:02d}{ap}.pdf"]
    if t_et.minute == 0:
        urls.append(f"{BASE_URL}{day}_{h12:02d}{ap}.pdf")
    return urls


def _http_get(url: str, timeout: int = 20) -> bytes | None:
    r = requests.get(url, timeout=timeout, headers={"User-Agent": "nba-edge-ai/0.3"})
    if r.status_code in (403, 404):
        return None
    r.raise_for_status()
    return r.content if r.content[:4] == b"%PDF" else None


def latest_before(cutoff_et: datetime, fetch=_http_get, pause: float = 0.2) -> tuple[str, bytes] | None:
    """(url, pdf bytes) of the latest report published at or before ``cutoff_et`` (searching back 4 hours)."""
    t = cutoff_et.replace(minute=cutoff_et.minute - cutoff_et.minute % STEP_MINUTES, second=0, microsecond=0)
    stop = cutoff_et - timedelta(minutes=SEARCH_BACK_MINUTES)
    while t >= stop:
        for url in report_urls(t):
            data = fetch(url)
            if data:
                return url, data
            if pause:
                time.sleep(pause)
        t -= timedelta(minutes=STEP_MINUTES)
    return None


# ---------------------------------------------------------------- storage

def store_report(url: str, data: bytes, db_path: Path | None = None, now: datetime | None = None) -> dict:
    text = pdf_text(data)
    stamp = report_time(text)
    if stamp is None:
        m = re.search(r"_(\d{4}-\d{2}-\d{2})_(\d{2})(?:_(\d{2}))?([AP]M)\.pdf$", url)
        if not m:
            raise ValueError(f"cannot tell when this report was published: {url}")
        d, hh, mm, ap = m.groups()
        h = int(hh) % 12 + (12 if ap == "PM" else 0)
        stamp = datetime.fromisoformat(d).replace(hour=h, minute=int(mm or 0), tzinfo=ET)
    rows = parse_report(text)
    key = stamp.strftime("%Y-%m-%d %H:%M")
    with get_connection(db_path) as conn:
        conn.executemany("""INSERT OR REPLACE INTO injury_report_entries(report_ts_et, game_date, game_time_et, matchup,
                            team, player_name, status, reason) VALUES (?,?,?,?,?,?,?,?)""",
                         [(key, r["game_date"], r["game_time_et"], r["matchup"], r["team"], r["player_name"],
                           r["status"], r["reason"]) for r in rows])
        conn.execute("INSERT OR REPLACE INTO injury_report_files VALUES (?,?,?,?)",
                     (key, url, len(rows), (now or datetime.now(UTC)).isoformat(timespec="seconds")))
    return {"report": key, "entries": len(rows), "pages_text_chars": len(text)}


def _stored(db_path) -> set[str]:
    # a report saved with no rows (read by an older version of this reader) is read again
    return set(read_sql("SELECT report_ts_et FROM injury_report_files WHERE entries > 0",
                        path=db_path)["report_ts_et"])


def cutoffs_for_day(day: date, db_path: Path | None = None) -> list[datetime]:
    """One cut-off (tipoff - LEAD_MINUTES, US Eastern) per distinct tipoff time that day."""
    fx = read_sql("SELECT tipoff_utc FROM fixtures WHERE game_date = ? AND status != 'cancelled'",
                  (day.isoformat(),), path=db_path)
    tips = sorted({pd.Timestamp(t).tz_convert(ET).to_pydatetime() if pd.Timestamp(t).tzinfo
                   else pd.Timestamp(t).tz_localize(UTC).tz_convert(ET).to_pydatetime()
                   for t in fx["tipoff_utc"].dropna()})
    if not tips:
        has_games = not read_sql("SELECT 1 FROM team_games WHERE game_date = ? LIMIT 1", (day.isoformat(),),
                                 path=db_path).empty or not fx.empty
        if not has_games:
            return []
        tips = [datetime(day.year, day.month, day.day, *DEFAULT_TIPOFF_ET, tzinfo=ET)]
    return sorted({t - timedelta(minutes=LEAD_MINUTES) for t in tips})


def collect_day(day: date, db_path: Path | None = None, fetch=_http_get, now: datetime | None = None,
                pause: float = 0.2) -> dict:
    """Store the latest pre-tipoff report for each tipoff slot of ``day`` (never a report from after tipoff)."""
    init_db(db_path)
    now = now or datetime.now(UTC)
    done = _stored(db_path)
    out = {"day": day.isoformat(), "slots": 0, "stored": 0, "already": 0, "missing": 0, "entries": 0}
    for cutoff in cutoffs_for_day(day, db_path):
        if cutoff > now.astimezone(ET):
            continue                                  # not reached yet: later runs pick it up
        out["slots"] += 1
        found = latest_before(cutoff, fetch=fetch, pause=pause)
        if found is None:
            out["missing"] += 1
            continue
        url, data = found
        stamp = report_time(pdf_text(data))
        if stamp is not None and stamp.strftime("%Y-%m-%d %H:%M") in done:
            out["already"] += 1
            continue
        rep = store_report(url, data, db_path, now)
        done.add(rep["report"])
        out["stored"] += 1
        out["entries"] += rep["entries"]
    return out


def backfill(start: date, end: date, db_path: Path | None = None, fetch=_http_get, pause: float = 0.2) -> dict:
    total = {"days": 0, "stored": 0, "missing": 0, "entries": 0}
    d = start
    while d <= end:
        r = collect_day(d, db_path, fetch=fetch, pause=pause)
        if r["slots"]:
            total["days"] += 1
        for k in ("stored", "missing", "entries"):
            total[k] += r[k]
        d += timedelta(days=1)
    return total


# ---------------------------------------------------------------- reading: what was known before a game

def known_before(game_date: str, team: str, cutoff_et: datetime, db_path: Path | None = None) -> pd.DataFrame:
    """The team's rows for that game day from the latest stored report published at or before ``cutoff_et``."""
    key = cutoff_et.astimezone(ET).strftime("%Y-%m-%d %H:%M")
    return read_sql("""SELECT * FROM injury_report_entries
                       WHERE game_date = ? AND team = ? AND report_ts_et = (
                           SELECT MAX(e.report_ts_et) FROM injury_report_entries e
                           WHERE e.game_date = ? AND e.team = ? AND e.report_ts_et <= ?)
                       ORDER BY player_name""", (game_date, team, game_date, team, key), path=db_path)


def coverage(db_path: Path | None = None) -> dict:
    f = read_sql("SELECT report_ts_et, entries FROM injury_report_files ORDER BY report_ts_et", path=db_path)
    if f.empty:
        return {"reports": 0}
    return {"reports": len(f), "first": f["report_ts_et"].iloc[0], "last": f["report_ts_et"].iloc[-1],
            "entries": int(f["entries"].sum())}


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nba_edge.players.injury_reports",
                                 description="Official NBA injury reports, as known before each game")
    sub = ap.add_subparsers(dest="cmd", required=True)
    d = sub.add_parser("day", help="one game day (default: yesterday, US Eastern)")
    d.add_argument("--date")
    b = sub.add_parser("backfill", help="every game day in a date range")
    b.add_argument("--start", required=True)
    b.add_argument("--end", required=True)
    sub.add_parser("coverage")
    args = ap.parse_args(argv)
    if args.cmd == "day":
        day = date.fromisoformat(args.date) if args.date else datetime.now(ET).date() - timedelta(days=1)
        res = collect_day(day)
    elif args.cmd == "backfill":
        res = backfill(date.fromisoformat(args.start), date.fromisoformat(args.end))
    else:
        init_db()
        res = coverage()
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    sys.exit(main())
