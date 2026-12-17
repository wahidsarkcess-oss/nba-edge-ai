"""Football (soccer) line-ups, absences and fixture congestion (master prompt 3).

Free data only: ESPN's public match summary, which the app already reads for other leagues. It gives, when the
club has announced it, the CONFIRMED starting XI with formation, positions and substitutes. Free injury and
suspension lists are not reliably in that summary (ESPN shows them only for some competitions); when they are,
they are stored as stated, and when they are not, nothing is invented: the match is shown as "absences unknown".

What is worked out from stored data, and labelled as such:

* expected XI         the 11 players who started most of the club's last ``EXPECTED_FROM`` stored line-ups
                      (at least ``MIN_STARTS`` starts), with the usual formation; shown only with enough history
* confirmed XI        the announced starting XI (``lineup_status = 'confirmed'``)
* goalkeeper          the confirmed goalkeeper, and whether he is not the usual one ("goalkeeper change")
* key absences        regular starters (expected XI) missing from the confirmed XI, split into attacking
                      (forwards, attacking midfielders) and defensive (defenders, goalkeeper, defensive midfielders)
* rotation            how many of the expected XI are not in the confirmed XI
* congestion          days since the club's previous match and matches in the last 14 / 30 days, across every
                      stored competition; "congested" = 3+ matches in 8 days or under 3 days' rest

None of this changes a football probability. It is shown beside the prediction and stored for validation: a
congestion or line-up adjustment is only considered once ``MIN_VALIDATION_GAMES`` matches have both an expected
and a confirmed XI, and must then beat the current model on chronological tests.
"""

from __future__ import annotations

from collections import Counter
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.leagues import LEAGUES

EXPECTED_FROM = 5
MIN_STARTS = 3
MIN_VALIDATION_GAMES = 200
_ATTACK = ("F", "FW", "ST", "CF", "LW", "RW", "AM", "CAM", "LM", "RM", "AM-L", "AM-R", "AM-C")
_DEFENCE = ("G", "GK", "D", "CB", "LB", "RB", "CD", "LWB", "RWB", "DM", "CDM", "CD-L", "CD-R", "SW")
_INJURY_STATUS = {"out": "out", "injured": "out", "injury": "out", "suspended": "suspended", "suspension": "suspended",
                  "doubtful": "doubtful", "questionable": "questionable", "day-to-day": "questionable",
                  "probable": "probable", "available": "available"}


def football_leagues() -> list[str]:
    return [k for k, v in LEAGUES.items() if str(v.get("espn_path", "")).startswith("soccer/")]


def role(position: str | None) -> str:
    """'attack' | 'defence' | 'midfield' | 'unknown' from an ESPN position abbreviation or name."""
    if not position:
        return "unknown"
    p = str(position).strip().upper()
    if p in ("G", "GK") or "GOALKEEPER" in p:
        return "goalkeeper"
    if p in _ATTACK or "FORWARD" in p or "STRIKER" in p or "WING" in p or "ATTACKING" in p:
        return "attack"
    if p in _DEFENCE or "DEFEN" in p or "BACK" in p:
        return "defence"
    if p.startswith("M") or "MIDFIELD" in p or p in ("CM", "DM"):
        return "midfield"
    return "unknown"


def parse_soccer_summary(payload: dict, league: str, game_id: str, fetched_at: str) -> dict:
    """ESPN soccer summary -> {"lineups": [...rows for lineup_snapshots], "absences": [...availability_records]}.

    A team without a listed starting XI gives no line-up rows (not announced yet); nothing is filled in."""
    lineups, absences = [], []
    for t in (payload or {}).get("rosters") or []:
        side = t.get("homeAway")
        team = ((t.get("team") or {}).get("displayName")) or ""
        if not team:
            continue
        roster = t.get("roster") or []
        starters = [p for p in roster if p.get("starter")]
        if len(starters) >= 11:
            for p in roster:
                a = p.get("athlete") or {}
                name = a.get("displayName") or a.get("fullName")
                if not name:
                    continue
                pos = (p.get("position") or {}).get("abbreviation") or (p.get("position") or {}).get("name")
                lineups.append({"sport": "football", "league": league, "game_id": str(game_id), "team": team,
                                "side": side if side in ("home", "away") else None,
                                "player_id": str(a["id"]) if a.get("id") is not None else None, "player_name": name,
                                "position": pos, "starter": 1 if p.get("starter") else 0,
                                "lineup_status": "confirmed",
                                "roster_status": "starter" if p.get("starter") else "substitute",
                                "formation": t.get("formation"), "source": "espn_summary", "source_ts": None,
                                "fetched_at": fetched_at})
    for block in (payload or {}).get("injuries") or []:
        team = ((block.get("team") or {}).get("displayName")) or ""
        for inj in block.get("injuries") or []:
            a = inj.get("athlete") or {}
            name = a.get("displayName")
            st = _INJURY_STATUS.get(str(inj.get("status") or inj.get("type", {}).get("name") or "").strip().lower())
            if not team or not name or st is None:
                continue
            absences.append({"sport": "football", "league": league, "game_id": str(game_id), "team": team,
                             "player_name": name, "position": (a.get("position") or {}).get("abbreviation"),
                             "status": st, "reason": (inj.get("details") or {}).get("type") or inj.get("type", {}).get("description"),
                             "source": "espn_summary", "source_ts": inj.get("date"), "fetched_at": fetched_at})
    return {"lineups": lineups, "absences": absences}


def store(parsed: dict, db_path: Path | None = None) -> dict:
    """Append parsed rows; a line-up already stored for the game and team is not stored again."""
    init_db(db_path)
    n_l = n_a = 0
    cols = ["sport", "league", "game_id", "team", "side", "player_id", "player_name", "position", "starter",
            "lineup_status", "roster_status", "formation", "source", "source_ts", "fetched_at"]
    acols = ["sport", "league", "game_id", "team", "player_name", "position", "status", "reason", "source",
             "source_ts", "fetched_at"]
    with get_connection(db_path) as conn:
        by_team: dict = {}
        for r in parsed.get("lineups", []):
            by_team.setdefault((r["league"], r["game_id"], r["team"]), []).append(r)
        for (lg, gid, team), rows in by_team.items():
            have = conn.execute("SELECT COUNT(*) FROM lineup_snapshots WHERE sport='football' AND league=? AND game_id=? "
                                "AND team=? AND lineup_status='confirmed'", (lg, gid, team)).fetchone()[0]
            if have:
                continue
            conn.executemany(f"INSERT INTO lineup_snapshots({','.join(cols)}) VALUES ({','.join('?' * len(cols))})",
                             [tuple(r.get(c) for c in cols) for r in rows])
            n_l += len(rows)
        for r in parsed.get("absences", []):
            dup = conn.execute("SELECT COUNT(*) FROM availability_records WHERE sport='football' AND game_id=? AND team=? "
                               "AND player_name=? AND status=?", (r["game_id"], r["team"], r["player_name"],
                                                                  r["status"])).fetchone()[0]
            if dup:
                continue
            conn.execute(f"INSERT INTO availability_records({','.join(acols)}) VALUES ({','.join('?' * len(acols))})",
                         tuple(r.get(c) for c in acols))
            n_a += 1
    return {"lineup_rows": n_l, "absences": n_a}


def collect(league: str, db_path: Path | None = None, now=None, fetch=None, hours_before: float = 2.0,
            max_games: int = 20) -> dict:
    """Fetch summaries of the league's matches that start within ``hours_before`` hours or finished in the last
    day without a stored line-up, and store their line-ups. Never raises."""
    from nba_edge.leagues import espn
    fetch = fetch or espn.fetch_summary
    now = pd.Timestamp(now or datetime.now(UTC))
    now = now.tz_localize("UTC") if now.tzinfo is None else now
    g = read_sql("SELECT game_id, tipoff_utc, status FROM league_games WHERE league = ? AND tipoff_utc IS NOT NULL",
                 (league,), path=db_path)
    if g.empty:
        return {"games": 0, "lineup_rows": 0, "absences": 0}
    tip = pd.to_datetime(g["tipoff_utc"], utc=True, errors="coerce")
    win = g[((tip > now) & (tip <= now + pd.Timedelta(hours=hours_before)))
            | ((tip <= now) & (tip >= now - pd.Timedelta(days=1)))]
    have = set(read_sql("SELECT DISTINCT game_id FROM lineup_snapshots WHERE sport='football' AND league=?",
                        (league,), path=db_path)["game_id"])
    win = win[~win["game_id"].isin(have)].head(max_games)
    out = {"games": len(win), "lineup_rows": 0, "absences": 0, "errors": 0}
    fetched = now.isoformat(timespec="seconds")
    for gid in win["game_id"]:
        try:
            r = store(parse_soccer_summary(fetch(league, gid), league, gid, fetched), db_path)
        except Exception:  # noqa: BLE001 - one summary never stops the others
            out["errors"] += 1
            continue
        out["lineup_rows"] += r["lineup_rows"]
        out["absences"] += r["absences"]
    return out


# ---------------------------------------------------------------- derived (from stored data only)

def team_lineups(db_path: Path | None, team: str, before: str | None = None) -> pd.DataFrame:
    """Stored confirmed line-ups of a club, one row per player, with the match kick-off."""
    q = """SELECT s.*, g.tipoff_utc FROM lineup_snapshots s JOIN league_games g
           ON g.league = s.league AND g.game_id = s.game_id
           WHERE s.sport = 'football' AND s.team = ? AND s.lineup_status = 'confirmed'"""
    df = read_sql(q, (team,), path=db_path)
    if before is not None and not df.empty:
        b = pd.Timestamp(before)
        b = b.tz_localize("UTC") if b.tzinfo is None else b
        df = df[pd.to_datetime(df["tipoff_utc"], utc=True) < b]
    return df


def expected_xi(lineups: pd.DataFrame, n: int = EXPECTED_FROM, min_starts: int = MIN_STARTS) -> dict | None:
    """The usual XI from the last ``n`` stored line-ups; None with fewer than ``n`` line-ups."""
    if lineups.empty:
        return None
    games = lineups.drop_duplicates("game_id").sort_values("tipoff_utc").tail(n)["game_id"].tolist()
    if len(games) < n:
        return None
    st = lineups[lineups["game_id"].isin(games) & (lineups["starter"] == 1)]
    counts = Counter(st["player_name"])
    regular = [p for p, c in counts.most_common() if c >= min_starts][:11]
    pos = st.sort_values("tipoff_utc").groupby("player_name")["position"].last()
    gk = [p for p in regular if role(pos.get(p)) == "goalkeeper"]
    forms = lineups[lineups["game_id"].isin(games)].drop_duplicates("game_id")["formation"].dropna()
    return {"players": regular, "positions": {p: pos.get(p) for p in regular}, "goalkeeper": gk[0] if gk else None,
            "formation": forms.mode().iloc[0] if not forms.empty else None, "from_matches": len(games),
            "method": f"players with {min_starts}+ starts in the last {n} stored line-ups"}


def compare_xi(expected: dict | None, confirmed: pd.DataFrame) -> dict:
    """Key absences, goalkeeper change and rotation of a confirmed XI against the expected XI."""
    if confirmed is None or confirmed.empty:
        return {"confirmed": False, "note": "starting XI not announced yet"}
    xi = confirmed[confirmed["starter"] == 1]
    names = set(xi["player_name"])
    gk = [r.player_name for r in xi.itertuples() if role(r.position) == "goalkeeper"]
    out = {"confirmed": True, "formation": xi["formation"].dropna().iloc[0] if xi["formation"].notna().any() else None,
           "goalkeeper": gk[0] if gk else None, "starting_xi": sorted(names)}
    if not expected:
        out["note"] = "not enough stored line-ups to compare with the usual XI"
        return out
    missing = [p for p in expected["players"] if p not in names]
    out["missing_regulars"] = missing
    out["attacking_absences"] = [p for p in missing if role(expected["positions"].get(p)) == "attack"]
    out["defensive_absences"] = [p for p in missing if role(expected["positions"].get(p)) in ("defence", "goalkeeper")]
    out["rotation_changes"] = len(missing)
    out["goalkeeper_change"] = bool(expected.get("goalkeeper") and out["goalkeeper"]
                                    and expected["goalkeeper"] != out["goalkeeper"])
    return out


def congestion(db_path: Path | None, team_id: str, kickoff: str) -> dict:
    """Rest and match load of a club before a kick-off, across every stored football competition."""
    leagues = football_leagues()
    if not leagues:
        return {}
    q = (f"SELECT tipoff_utc, league FROM league_games WHERE league IN ({','.join('?' * len(leagues))}) "
         "AND (home_id = ? OR away_id = ?) AND tipoff_utc IS NOT NULL AND status IN ('final','final_et','live')")
    g = read_sql(q, (*leagues, str(team_id), str(team_id)), path=db_path)
    ko = pd.Timestamp(kickoff)
    ko = ko.tz_localize("UTC") if ko.tzinfo is None else ko
    t = pd.to_datetime(g["tipoff_utc"], utc=True, errors="coerce")
    prev = t[t < ko - pd.Timedelta(hours=3)]
    days = None if prev.empty else round((ko - prev.max()).total_seconds() / 86400, 1)
    m14 = int((prev >= ko - pd.Timedelta(days=14)).sum())
    m30 = int((prev >= ko - pd.Timedelta(days=30)).sum())
    m8 = int((prev >= ko - pd.Timedelta(days=8)).sum())
    return {"days_rest": days, "matches_last_14d": m14, "matches_last_30d": m30,
            "congested": bool((m8 >= 2) or (days is not None and days < 3)),
            "competitions": sorted(set(g.loc[t.index[t < ko], "league"])) if len(g) else []}


def match_context(db_path: Path | None, league: str, game_id: str) -> dict:
    """Everything above for one stored match (both clubs); shown beside a football prediction."""
    g = read_sql("SELECT * FROM league_games WHERE league = ? AND game_id = ?", (league, str(game_id)), path=db_path)
    if g.empty:
        return {}
    r = g.iloc[0]
    out = {"absences_source": "none", "teams": {}}
    ab = read_sql("SELECT * FROM availability_records WHERE sport='football' AND league=? AND game_id=?",
                  (league, str(game_id)), path=db_path)
    if not ab.empty:
        out["absences_source"] = "espn_summary"
    snap = read_sql("SELECT * FROM lineup_snapshots WHERE sport='football' AND league=? AND game_id=?",
                    (league, str(game_id)), path=db_path)
    for side, name, tid in (("home", r.home_name, r.home_id), ("away", r.away_name, r.away_id)):
        hist = team_lineups(db_path, name, before=r.tipoff_utc) if r.tipoff_utc else pd.DataFrame()
        exp = expected_xi(hist)
        conf = snap[snap["team"] == name] if not snap.empty else snap
        t_ab = ab[ab["team"] == name] if not ab.empty else ab
        out["teams"][side] = {
            "team": name, "expected_xi": exp, "confirmed": compare_xi(exp, conf),
            "absences": t_ab[["player_name", "position", "status", "reason"]].to_dict("records") if len(t_ab) else [],
            "absences_known": bool(len(ab)),
            "congestion": congestion(db_path, tid, r.tipoff_utc) if r.tipoff_utc else {},
        }
    return out


def validation_status(db_path: Path | None = None) -> dict:
    """How many settled football matches have both an expected and a confirmed XI stored (validation waits for
    ``MIN_VALIDATION_GAMES``)."""
    snap = read_sql("SELECT DISTINCT league, game_id, team FROM lineup_snapshots WHERE sport='football' "
                    "AND lineup_status='confirmed'", path=db_path)
    games = snap.groupby(["league", "game_id"]).size()
    both = int((games >= 2).sum())
    return {"matches_with_both_lineups": both, "needed": MIN_VALIDATION_GAMES,
            "ready": both >= MIN_VALIDATION_GAMES}
