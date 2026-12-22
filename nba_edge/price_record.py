"""Price check record: the checks the user saves on the Price Check page, graded from stored final scores.

Why: Price Check calls a price good, fair or skip, and nothing showed whether that is right. Each saved check keeps what
was known at that moment (game, pick, line, odds typed, fair chance, verdict). When the game is final it is graded, and
``summary`` compares what each verdict promised with what one unit on every check would have returned.

To keep the record honest a check can be saved only before the game starts, once per selection, and removed only before
the game starts. No stake is kept and nothing here places a bet.

Storage: ``price_checks.json`` through ``mixed_slip_store`` (same safe read -> change -> replace as the saved slips), as
the app's database copy is replaced at every data refresh.
"""

from __future__ import annotations

import json
import math
import uuid
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge import mixed_slip_store as S
from nba_edge import price_check as C
from nba_edge.db import read_sql

MIN_SAMPLE = 100           # settled checks before the page stops calling the sample too small
_TEXT = ("id", "created_at", "start_utc", "sport", "league", "game_id", "match", "market", "selection", "label", "verdict")
_NUMBERS = ("odds", "win", "push", "value")


def _finite(x) -> bool:
    return isinstance(x, (int, float)) and not isinstance(x, bool) and math.isfinite(x)


def _reject(name: str):
    raise ValueError(f"an invalid number ({name})")


def loads(text: str | None) -> list[dict]:
    """Saved checks from the file; refuses damaged data instead of loading it half-formed."""
    if text is None or not str(text).strip():
        return []
    data = json.loads(text, parse_constant=_reject)
    if not isinstance(data, list):
        raise ValueError("not a list")  # noqa: TRY004 - one error type for bad saved data
    for i, r in enumerate(data, 1):
        if (not isinstance(r, dict) or any(not isinstance(r.get(k), str) or not r[k] for k in _TEXT)
                or any(not _finite(r.get(k)) for k in _NUMBERS) or r["verdict"] not in C.VERDICTS
                or not (r.get("line") is None or _finite(r["line"]))):
            raise ValueError(f"saved check {i} is incomplete")
    return data


FILE = S.StoredFile("price_checks.json", "NBA_EDGE_PRICE_CHECKS_PATH", "saved price checks", loads)


def _utc(x) -> pd.Timestamp:
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _key(r: dict) -> tuple:
    return r["league"], r["game_id"], r["market"], r["selection"], r.get("line")


def _active(records: list[dict]) -> list[dict]:
    return [r for r in records if not r.get("removed_at")]


# ---------------------------------------------------------------- saving
def new_check(sport: str, g: dict, market: str, selection: str, line: float | None, odds: float, label: str,
              now=None) -> dict:
    """One record, computed here from the game's stored odds so the saved verdict is the page's verdict."""
    now = _utc(now or datetime.now(UTC))
    if _utc(g["t"]) <= now:
        raise ValueError("This game has already started, so the check can't be saved.")
    win, push = C.chance(market, g, selection, line)
    r = C.check(win, push, odds)
    match = f"{g['away']} at {g['home']}" if sport == "NBA" else f"{g['home']} vs {g['away']}"
    return {"id": uuid.uuid4().hex, "created_at": now.isoformat(timespec="seconds"),
            "start_utc": _utc(g["t"]).isoformat(timespec="seconds"), "sport": sport,
            "league": "nba" if sport == "NBA" else str(g["league"]), "game_id": str(g["game_id"]), "match": match,
            "market": market, "selection": selection, "line": None if line is None else float(line), "label": label,
            "odds": float(odds), "win": float(win), "push": float(push), "value": float(r["value"]),
            "verdict": r["verdict"]}


def can_save() -> bool:
    return S.can_save()


def load() -> list[dict]:
    """Saved checks, newest first. Raises ``mixed_slip_store.StoreError`` when the file cannot be read."""
    records, _ = S._read(FILE)
    return sorted(_active(records), key=lambda r: r["created_at"], reverse=True)


def save(record: dict) -> dict:
    """Store one check. The first check of a selection counts: another one for it is refused with ValueError."""
    loads(json.dumps([record], allow_nan=False))

    def change(records: list[dict]) -> list[dict]:
        if any(r["id"] == record["id"] for r in records):
            return records
        dup = next((r for r in _active(records) if _key(r) == _key(record)), None)
        if dup is not None:
            raise ValueError(f"{record['label']} is already saved for this game, at {dup['odds']:.2f}. The first check "
                             "counts; remove it before the game starts if you want to replace it.")
        return [*records, record]

    S._change(change, lambda back: any(r["id"] == record["id"] for r in back), FILE)
    return record


def removable(record: dict, now=None) -> bool:
    return _utc(record["start_utc"]) > _utc(now or datetime.now(UTC))


def remove(check_id: str, now=None) -> None:
    """Hide a check, only before its game starts (removing losers afterwards would flatter the record)."""
    def change(records: list[dict]) -> list[dict]:
        hit = next((r for r in _active(records) if r["id"] == check_id), None)
        if hit is None:
            raise ValueError("That check is no longer saved.")
        if not removable(hit, now):
            raise ValueError("The game has started, so this check stays in the record.")
        hit["removed_at"] = _utc(now or datetime.now(UTC)).isoformat(timespec="seconds")
        return records

    S._change(change, lambda back: all(r.get("removed_at") for r in back if r["id"] == check_id), FILE)


# ---------------------------------------------------------------- grading
def outcome(r: dict, home: float, away: float) -> str:
    """won / lost / push from the final score (NBA with overtime, football after 90 minutes)."""
    margin, total, sel, line = home - away, home + away, r["selection"], r.get("line")
    if r["market"] in ("Winner", "Match result", "Double chance"):
        result = "home" if margin > 0 else "away" if margin < 0 else "draw"
        return "won" if result in sel.split("_") else "lost"
    if r["market"] == "Handicap":
        x = (margin if sel == "home" else -margin) + line
    elif r["market"] in ("Total points", "Goals over/under"):
        x = total - line if sel == "over" else line - total
    else:
        raise ValueError(f"unknown market {r['market']!r}")
    return "won" if x > 0 else "lost" if x < 0 else "push"


def settle(records: list[dict], db_path: Path | None = None) -> pd.DataFrame:
    """Each check with ``status`` (pending / won / lost / push / void), ``score`` and ``units`` for a 1-unit stake.
    Void: postponed, cancelled, or a football match whose 90-minute score is not stored (decided in extra time)."""
    d = pd.DataFrame(records)
    if d.empty:
        return d
    scores = {}
    for league, part in d.groupby("league"):
        ids = tuple(sorted(set(part["game_id"])))
        marks = ",".join("?" * len(ids))
        q = (read_sql(f"SELECT game_id, status, home_score, away_score FROM fixtures WHERE game_id IN ({marks})", ids,
                      path=db_path) if league == "nba" else
             read_sql(f"SELECT game_id, status, home_score, away_score FROM league_games WHERE league = ? AND game_id IN "
                      f"({marks})", (league, *ids), path=db_path))
        scores.update({(league, str(x.game_id)): x for x in q.itertuples()})
    status, score, units = [], [], []
    for r in records:
        g = scores.get((r["league"], r["game_id"]))
        st, sc = "pending", ""
        if g is not None and g.status in ("postponed", "cancelled", "final_et"):
            st = "void"
        elif g is not None and g.status == "final" and pd.notna(g.home_score) and pd.notna(g.away_score):
            st = outcome(r, float(g.home_score), float(g.away_score))
            a, b = (g.away_score, g.home_score) if r["league"] == "nba" else (g.home_score, g.away_score)
            sc = f"{int(a)}-{int(b)}"
        status.append(st)
        score.append(sc)
        units.append({"won": r["odds"] - 1, "lost": -1.0, "push": 0.0}.get(st))
    return d.assign(status=status, score=score, units=pd.Series(units, index=d.index, dtype=float))


def summary(settled: pd.DataFrame) -> pd.DataFrame:
    """Per verdict on graded checks: number, share won, average stated chance, the return the verdict promised, and
    the real return of one unit on each (as a share of what was staked)."""
    cols = ["verdict", "checks", "won", "stated", "expected", "units", "return"]
    if settled.empty:
        return pd.DataFrame(columns=cols)
    d = settled[settled["status"].isin(["won", "lost", "push"])]
    rows = [{"verdict": C.VERDICTS[v], "checks": len(x), "won": float((x["status"] == "won").mean()),
             "stated": float(x["win"].mean()), "expected": float(x["value"].mean()), "units": float(x["units"].sum()),
             "return": float(x["units"].mean())}
            for v in C.VERDICTS if len(x := d[d["verdict"] == v])]
    return pd.DataFrame(rows, columns=cols)
