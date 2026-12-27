"""Ready requests: buttons instead of typing ("5 football legs today", "10 odds").

Each one is an ordinary request that the parser reads like a typed one. It is offered only when the app's own pool has enough
picks for it now (``proposal.likely``): for today, else for tomorrow, else for the usual days. A topic without picks is not
offered, so a button never leads to an empty list. Nothing is predicted, chosen or kept here.
"""

from __future__ import annotations

import hashlib
import math
from pathlib import Path

import pandas as pd

from nba_edge.system_operator import parser as P
from nba_edge.system_operator import proposal as PR

SOURCE_DIGEST = hashlib.sha256(Path(__file__).read_bytes()).hexdigest()   # this file as imported (freshness.py)

LEGS = 5                      # how many picks a button asks for
ENOUGH, LEAST = 3, 2          # a day with fewer than ENOUGH gives way to the next choice, and LEAST picks make a slip
DAYS = ("today", "tomorrow", "")
NIGHTS = ("tonight", "tomorrow night", "")      # American games start late in the evening and at night in Ghana
TOPICS = (("football legs", DAYS), ("legs over 1.5 goals", DAYS), ("legs over 2.5 goals", DAYS), ("double chance legs", DAYS),
          ("NBA legs", NIGHTS), ("college over/under legs", NIGHTS))
ODDS = (3, 10)
QUESTIONS = ("What's today looking like?", "How did my accumulators do?")      # these always have an answer
_LEAD = "Give me "


def label(text: str) -> str:
    """What the button says: the request without "Give me"."""
    return text.removeprefix(_LEAD)


def _likely(text: str, pool: pd.DataFrame, now, db_path) -> list[dict]:
    asked = P.parse(text)
    return PR.likely(asked.constraints, pool, now, db_path) if asked.ok else []


def offers(pool: pd.DataFrame, now=None, db_path: Path | None = None) -> list[str]:
    """The requests to offer for this pool, picks first, then ``QUESTIONS``."""
    out = []
    for what, days in TOPICS if len(pool) else ():
        found = [(len(_likely(f"{_LEAD}{LEGS} {what} {day}", pool, now, db_path)), day) for day in days]
        n, day = next((x for x in found if x[0] >= ENOUGH), max(found, key=lambda x: x[0]))
        if n >= LEAST:
            out.append(f"{_LEAD}{n} {what} {day}".strip())
    for odds in ODDS if len(pool) else ():
        for day in DAYS:
            rows = _likely(text := f"{odds} odds {day}".strip(), pool, now, db_path)
            if math.prod(r["worth"] for r in rows) >= odds:
                out.append(text)
                break
    return [*out, *QUESTIONS]
