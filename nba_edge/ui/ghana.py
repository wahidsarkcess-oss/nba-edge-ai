"""Ghana time on the pages: the clock SportyBet Ghana uses for its matches.

A day in the app stays a US Eastern day, because the stored match dates, each day's Goals Top 10 and its record are
all counted that way. ``hours`` says which hours in Ghana that covers, so a match after midnight is no surprise."""

from __future__ import annotations

from datetime import date, timedelta
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge.mixed_slip import kickoff_gh

ET = ZoneInfo("America/New_York")


def hours(first: date, last: date | None = None) -> str:
    """The US day ``first`` (or the days to ``last``) in Ghana: 'Tue Dec 22 5:00 to Wed Dec 23 5:00 (Ghana time)'."""
    end = (last or first) + timedelta(days=1)
    return f"{kickoff_gh(pd.Timestamp(first, tz=ET))} to {kickoff_gh(pd.Timestamp(end, tz=ET))} (Ghana time)"


def times(stored) -> list[str]:
    """A table column of stored times, 'Tue Dec 22 14:05' in Ghana; blank where nothing is stored."""
    return [kickoff_gh(t) if pd.notna(t) else "" for t in stored]
