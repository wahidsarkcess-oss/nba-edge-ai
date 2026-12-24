"""Close-to-winning reminders for saved slips: a saved accumulator or mixed slip with no leg lost, at least one leg
won and only one or two legs left.

The app's own grading decides each leg (``accumulator.grade``, ``mixed_slip.settle``: stored final scores, the same
provisional results the settled-slip messages use). A reminder names the legs still to play and when they kick off,
so you can decide in time whether to look at your bookmaker's cash-out offer. The app never sees or suggests a
cash-out price, and nothing here is betting advice.

The pipeline sends one phone message per slip per stage (two legs left, then one leg left), recorded in
``notification_log`` under ``slip_close:<kind>:<id>:<legs left>`` so it is never repeated; the daily briefing and
the home page list the same slips. Nothing in this module writes anything.
"""

from __future__ import annotations

from pathlib import Path

import pandas as pd

from nba_edge import sportybet_names as N

MAX_LEFT = 2          # a slip with at most this many legs still to play...
KINDS = {"accumulator": "Accumulator", "mixed": "Mixed SportyBet slip"}


def close(slip: dict) -> dict | None:
    """``slip`` (graded, with leg statuses) as {"won", "total", "left": [legs to play, earliest first]} when it is
    close to winning: no leg lost, at least one won, one or two still to play, and no more left than won."""
    legs = slip.get("legs") or []
    status = [leg.get("status", "pending") for leg in legs]
    left = [leg for leg in legs if leg.get("status", "pending") == "pending"]
    won = status.count("won")
    if "lost" in status or not 1 <= len(left) <= MAX_LEFT or won < 1 or won < len(left):
        return None
    never = pd.Timestamp.max.tz_localize("UTC")
    left = sorted(left, key=lambda leg: _ts(leg.get("t")) or never)
    return {"won": won, "total": len(legs), "left": left}


def _ts(t):
    try:
        ts = pd.Timestamp(t)
    except (TypeError, ValueError):
        return None
    if pd.isna(ts):
        return None
    return ts.tz_localize("UTC") if ts.tzinfo is None else ts


def name(kind: str, slip: dict) -> str:
    if kind == "mixed":
        return f"Mixed SportyBet slip saved {_kick(slip.get('created_at'))}"
    return f"Accumulator '{slip.get('name') or slip.get('id')}'"


def _kick(t) -> str:
    from nba_edge.mixed_slip import kickoff_gh
    return kickoff_gh(t)


def leg_line(leg: dict, now=None) -> str:
    """'A vs B - Over 1.5 goals: kicks off Sat Dec 20 19:45 (Ghana time)', or 'in play or awaiting the result'."""
    leg = N.row(leg)                         # football names as on SportyBet
    what = leg.get("slip_outcome") or leg.get("market")
    ts = _ts(leg.get("t"))
    now = pd.Timestamp(now) if now is not None else pd.Timestamp.now(tz="UTC")
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    starts = "starts" if leg.get("sport") == "Tennis" else "kicks off"
    when = (f"{starts} {_kick(leg.get('t'))} (Ghana time)" if ts is not None and ts > now else
            "in play or awaiting the result" if ts is not None else "kick-off time unknown")
    return f"{leg.get('match')} - {what}: {when}"


def items(accumulators: list[dict], mixed: list[dict]) -> list[dict]:
    """Every graded slip that is close to winning: {kind, slip, won, total, left, key}. Removed mixed slips are
    skipped (deleted accumulators are already left out by ``accumulator.load_slips``)."""
    out = []
    for kind, slips in (("accumulator", accumulators), ("mixed", [s for s in mixed if not s.get("removed_at")])):
        for s in slips:
            c = close(s)
            if c is not None:
                out.append({"kind": kind, "slip": s, **c, "key": f"slip_close:{kind}:{s.get('id')}:{len(c['left'])}"})
    return out


def messages(db_path: Path | None = None, now=None, load_accumulators=None,
             load_mixed=None) -> list[tuple[str, str, str]]:
    """(title, body, notification key) for slips close to winning whose current stage was not reported yet."""
    from nba_edge import accumulator as A
    from nba_edge import mixed_slip as M
    from nba_edge.db import read_sql
    if load_mixed is None:
        from nba_edge import mixed_slip_store
        load_mixed = mixed_slip_store.load
    found = items(A.grade((load_accumulators or A.load_slips)(), db_path), M.settle(load_mixed(), db_path))
    if not found:
        return []
    keys = [x["key"] for x in found]
    sent = set(read_sql(f"SELECT key FROM notification_log WHERE key IN ({','.join('?' * len(keys))})",
                        tuple(keys), path=db_path)["key"])
    out = []
    for x in found:
        if x["key"] in sent:
            continue
        n = len(x["left"])
        title = f"⏳ {name(x['kind'], x['slip'])}: {x['won']}/{x['total']} legs won, {n} left"
        lines = [f"✅ {x['won']} leg{'s' if x['won'] != 1 else ''} won, no leg lost"] + \
            [f"⏳ {leg_line(leg, now)}" for leg in x["left"]]
        body = ("\n".join(lines) + "\n\nIf you are thinking about cashing out, check the offer in your bookmaker "
                "before the last leg kicks off. Results are the app's provisional grading.\n\n_Informational only._")
        out.append((title, body, x["key"]))
    return out
