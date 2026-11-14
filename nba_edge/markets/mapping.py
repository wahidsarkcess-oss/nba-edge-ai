"""Map provider events to NBA EDGE AI fixtures.

Order of evidence:
1. A manual mapping confirmed in Mapping Review.
2. The official NBA game id supplied by the provider - accepted only if the fixture's home and away
   teams equal the event's home and away teams. A reversed or different pairing is an issue; it is
   never re-matched by team names.
3. Without a game id: normalised team identities AND orientation AND tipoff within a tolerance window.
   Exactly one candidate is required; zero or several candidates become mapping issues.
Home and away are never swapped silently.
"""

from __future__ import annotations

from dataclasses import dataclass, field
from pathlib import Path

import pandas as pd

from nba_edge.db import read_sql
from nba_edge.markets.config import COMMENCE_TOLERANCE_HOURS


@dataclass
class MappingResult:
    game_id: str | None
    method: str | None                      # manual | game_id | teams_time
    commence_time_utc: str | None
    home_team_id: int | None
    away_team_id: int | None
    issues: list[tuple[str, str]] = field(default_factory=list)


class TeamIndex:
    """Resolve NBA team ids, tricodes and full names to team ids."""

    def __init__(self, db_path: Path | None = None):
        tg = read_sql("SELECT team_id, team_abbreviation, team_name, game_date FROM team_games", path=db_path)
        fx = read_sql("SELECT home_team_id tid, home_team abbr FROM fixtures UNION "
                      "SELECT away_team_id, away_team FROM fixtures", path=db_path)
        self.by_key: dict[str, int] = {}
        self.ids: set[int] = set()
        latest = tg.sort_values("game_date").groupby("team_id").tail(1)
        for r in latest.itertuples():
            self._add(int(r.team_id), r.team_abbreviation, r.team_name)
        for r in fx.dropna().itertuples():
            self._add(int(r.tid), r.abbr, None)
        self.abbr = {int(r.team_id): r.team_abbreviation for r in latest.itertuples()}
        for r in fx.dropna().itertuples():
            self.abbr.setdefault(int(r.tid), r.abbr)

    def _add(self, tid: int, abbr, name) -> None:
        self.ids.add(tid)
        for k in (abbr, name):
            if k and isinstance(k, str):
                self.by_key[k.strip().upper()] = tid

    def resolve(self, value) -> int | None:
        if value is None:
            return None
        v = str(value).strip()
        if v.isdigit():
            return int(v) if int(v) in self.ids else None
        return self.by_key.get(v.upper())


def load_fixture_frame(db_path: Path | None = None) -> pd.DataFrame:
    fx = read_sql("SELECT game_id, game_date, tipoff_utc, home_team_id, away_team_id, home_team, away_team, status "
                  "FROM fixtures", path=db_path)
    fx["tip"] = pd.to_datetime(fx["tipoff_utc"], utc=True, errors="coerce")
    return fx.set_index("game_id", drop=False)


def load_manual_mappings(db_path: Path | None = None) -> dict[tuple[str, str], str]:
    m = read_sql("SELECT provider, external_event_id, game_id FROM market_event_mappings", path=db_path)
    return {(r.provider, r.external_event_id): r.game_id for r in m.itertuples()}


def map_event(ev, fixtures: pd.DataFrame, teams: TeamIndex, manual: dict) -> MappingResult:
    home_id = ev.home_team_id if ev.home_team_id in teams.ids else teams.resolve(ev.home_team)
    away_id = ev.away_team_id if ev.away_team_id in teams.ids else teams.resolve(ev.away_team)
    res = MappingResult(None, None, ev.commence_time_utc, home_id, away_id)

    def fixture_ok(gid: str) -> MappingResult:
        f = fixtures.loc[gid]
        res.game_id, res.commence_time_utc = gid, f["tipoff_utc"]
        return res

    mgid = manual.get((ev.provider, ev.external_event_id))
    if mgid and mgid in fixtures.index:
        res.method = "manual"
        return fixture_ok(mgid)

    if home_id is None or away_id is None:
        bad = [t for t, i in ((ev.home_team, home_id), (ev.away_team, away_id)) if i is None]
        res.issues.append(("unknown_team", f"unrecognised team identity: {', '.join(map(str, bad))}"))
        return res
    if home_id == away_id:
        res.issues.append(("invalid_event", "home and away teams are identical"))
        return res

    if ev.game_id:
        if ev.game_id not in fixtures.index:
            res.issues.append(("unknown_game_id", f"game id {ev.game_id} is not a stored NBA fixture"))
            return res
        f = fixtures.loc[ev.game_id]
        fh, fa = int(f["home_team_id"]), int(f["away_team_id"])
        if (fh, fa) == (home_id, away_id):
            res.method = "game_id"
            return fixture_ok(ev.game_id)
        if (fh, fa) == (away_id, home_id):
            res.issues.append(("orientation_mismatch",
                               f"game id {ev.game_id} is {f['away_team']} @ {f['home_team']} but the provider lists "
                               f"the teams the other way round; odds not attached"))
        else:
            res.issues.append(("game_id_team_mismatch",
                               f"game id {ev.game_id} is {f['away_team']} @ {f['home_team']}; provider teams differ"))
        return res

    if not ev.commence_time_utc:
        res.issues.append(("missing_commence_time", "no game id and no commence time; cannot match safely"))
        return res
    t = pd.Timestamp(ev.commence_time_utc)
    window = pd.Timedelta(hours=COMMENCE_TOLERANCE_HOURS)
    near = fixtures[(fixtures["tip"] - t).abs() <= window]
    cands = near[(near["home_team_id"] == home_id) & (near["away_team_id"] == away_id)]
    if len(cands) == 1:
        res.method = "teams_time"
        return fixture_ok(cands.index[0])
    if len(cands) > 1:
        res.issues.append(("ambiguous", f"{len(cands)} fixtures match: {', '.join(cands.index)}"))
        return res
    rev = near[(near["home_team_id"] == away_id) & (near["away_team_id"] == home_id)]
    if len(rev):
        res.issues.append(("orientation_reversed",
                           f"fixture {rev.index[0]} has these teams with home/away reversed; odds not attached"))
    else:
        res.issues.append(("no_fixture", f"no fixture with these teams within {COMMENCE_TOLERANCE_HOURS:g} h of "
                                         f"{ev.commence_time_utc}"))
    return res
