"""Phase 3 Module 4 - team lineup intelligence (player availability features).

For every team game, each rostered player gets a PRE-GAME expected contribution:

    expected_minutes  = his mean minutes over the team's previous 10 games (0 when he sat;
                        only games since he joined the team count)
    value_per_minute  = sum(Game Score) / sum(minutes) over his previous 10 appearances for the team
    expected_value    = expected_minutes * value_per_minute          (~ expected Game Score)

Roster membership uses only pre-game knowledge: a player belongs to team T at date d if he
has appeared for T this season and his most recent appearance before d was for T (a trade is
recognised once he appears for his new team).

Historical features ("who actually played" = the inactive list known at tip-off):
    missing_value    sum of expected_value of rostered players who did not play
    missing_minutes  sum of their expected minutes
    missing_share    missing_value / total expected_value of the roster
    available_value  sum of expected_value of players who played

The effect of a missing player is NOT a hand-set penalty: the models learn how these
quantities relate to results from historical games, and the prediction engine reports the
model-estimated effect as the difference between predictions with and without absences.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql
from nba_edge.players.stats import game_score

WINDOW = 10
ROTATION_MINUTES = 15.0  # used only for reporting / completeness flags, never as a penalty
TEAM_COLS = ["lineup_missing_value", "lineup_missing_minutes", "lineup_missing_share", "lineup_available_value",
             "lineup_missing_rotation"]


def lineup_feature_columns() -> list[str]:
    cols = [f"{side}_{c}" for side in ("home", "away") for c in TEAM_COLS]
    return cols + ["lineup_missing_value_diff", "lineup_available_value_diff"]


def load_player_rows(db_path: Path | None = None) -> pd.DataFrame:
    pg = read_sql("SELECT game_id, player_id, player_name, team_id, season, game_date, min, pts, fgm, fga, fg3m, "
                  "ftm, fta, oreb, dreb, stl, ast, blk, pf, tov FROM player_games", path=db_path)
    if not pg.empty:
        pg["gs"] = game_score(pg).fillna(0.0)
        pg["min"] = pg["min"].fillna(0.0)
    return pg


def _last_team_lookup(pg: pd.DataFrame) -> dict[int, tuple[np.ndarray, np.ndarray]]:
    out = {}
    for pid, d in pg.sort_values("game_date")[["player_id", "game_date", "team_id"]].groupby("player_id"):
        out[pid] = (pd.to_datetime(d["game_date"]).to_numpy(), d["team_id"].to_numpy())
    return out


def _season_matrices(games: pd.DataFrame, rows: pd.DataFrame, team_id: int, timeline: dict,
                     extra_date: pd.Timestamp | None = None) -> dict:
    """Game x player matrices for one team-season: minutes M, Game Score G, played B, expected minutes E, value
    per minute V, expected value C = E*V and roster membership, all from games before each row only."""
    games = games.sort_values(["game_date", "game_id"]).reset_index(drop=True)
    dates = list(pd.to_datetime(games["game_date"]))
    if extra_date is not None:
        dates.append(pd.Timestamp(extra_date))
    n = len(dates)
    players = sorted(rows["player_id"].unique())
    pidx = {p: i for i, p in enumerate(players)}
    gidx = {g: i for i, g in enumerate(games["game_id"])}
    P = len(players)
    M = np.zeros((n, P))
    G = np.zeros((n, P))
    B = np.zeros((n, P), dtype=bool)
    for r in rows.itertuples(index=False):
        k = gidx.get(r.game_id)
        if k is None:
            continue
        j = pidx[r.player_id]
        M[k, j], G[k, j], B[k, j] = r.min, r.gs, True
    first = np.array([np.argmax(B[:, j]) if B[:, j].any() else n for j in range(P)])

    dates_np = np.array(dates, dtype="datetime64[ns]")
    on_roster = np.zeros((n, P), dtype=bool)
    for j, p in enumerate(players):
        tl_dates, tl_teams = timeline[p]
        pos = np.searchsorted(tl_dates, dates_np, side="left") - 1  # last appearance strictly before each date
        last_team = np.where(pos >= 0, tl_teams[np.clip(pos, 0, None)], -1)
        on_roster[:, j] = (np.arange(n) > first[j]) & (last_team == team_id)

    E = np.zeros((n, P))
    V = np.zeros((n, P))
    for k in range(n):
        lo = max(0, k - WINDOW)
        if k == lo:
            continue
        for j in range(P):
            start = max(lo, first[j])
            if start >= k:
                continue
            E[k, j] = M[start:k, j].mean()
            app = np.where(B[:k, j])[0][-WINDOW:]
            mins = M[app, j].sum()
            V[k, j] = G[app, j].sum() / mins if mins > 0 else 0.0
    return {"games": games, "players": players, "n": n, "M": M, "G": G, "B": B, "E": E, "V": V, "C": E * V,
            "on_roster": on_roster}


def _team_season(games: pd.DataFrame, rows: pd.DataFrame, team_id: int, timeline: dict,
                 extra_date: pd.Timestamp | None = None) -> tuple[pd.DataFrame, pd.DataFrame | None]:
    """Per-game lineup aggregates for one team-season; optionally per-player detail for an extra
    (future) game appended after the last stored one."""
    mx = _season_matrices(games, rows, team_id, timeline, extra_date)
    games, players, n = mx["games"], mx["players"], mx["n"]
    B, E, V, C, on_roster = mx["B"], mx["E"], mx["V"], mx["C"], mx["on_roster"]
    elig = on_roster & (E > 0)
    miss = elig & ~B
    agg = pd.DataFrame({
        "lineup_missing_value": (C * miss).sum(1), "lineup_missing_minutes": (E * miss).sum(1),
        "lineup_available_value": (C * (elig & B)).sum(1),
        "lineup_expected_value": (C * elig).sum(1),
        "lineup_missing_rotation": (miss & (E >= ROTATION_MINUTES)).sum(1).astype(float),
    })
    agg["lineup_missing_share"] = agg["lineup_missing_value"] / agg["lineup_expected_value"].where(
        agg["lineup_expected_value"] > 0)
    first_game = np.array([k == 0 for k in range(n)])
    agg.loc[first_game, :] = np.nan  # no pre-game information for a team's first game of the season
    detail = None
    if extra_date is not None:
        k = n - 1
        detail = pd.DataFrame({"player_id": players, "expected_minutes": E[k], "value_per_minute": V[k],
                               "expected_value": C[k], "on_roster": on_roster[k]})
        detail = detail[detail["on_roster"] & (detail["expected_minutes"] > 0)].drop(columns="on_roster")
        agg = agg.iloc[:-1]
    agg.insert(0, "game_id", games["game_id"].to_numpy())
    agg.insert(1, "team_id", team_id)
    return agg, detail


def team_season_players(games: pd.DataFrame, rows: pd.DataFrame, team_id: int, timeline: dict) -> pd.DataFrame:
    """Long format of the same pre-game expectations: one row per (stored game, rostered player with expected
    minutes > 0), with whether he actually played. Summing expected_value over the rows that did not play gives
    ``lineup_missing_value`` exactly (used to rebuild the lineup inputs from a pre-game injury report)."""
    mx = _season_matrices(games, rows, team_id, timeline)
    E, V, C, B, on_roster = mx["E"], mx["V"], mx["C"], mx["B"], mx["on_roster"]
    k, j = np.nonzero(on_roster & (E > 0))
    if len(k) == 0:
        return pd.DataFrame(columns=["game_id", "team_id", "player_id", "expected_minutes", "value_per_minute",
                                     "expected_value", "played"])
    g = mx["games"]["game_id"].to_numpy()
    out = pd.DataFrame({"game_id": g[k], "team_id": team_id, "player_id": np.asarray(mx["players"])[j],
                        "expected_minutes": E[k, j], "value_per_minute": V[k, j], "expected_value": C[k, j],
                        "played": B[k, j]})
    return out[k > 0].reset_index(drop=True)   # a team's first game has no pre-game information


def compute_lineup_table(tg: pd.DataFrame, pg: pd.DataFrame) -> pd.DataFrame:
    """Per (game_id, team_id) pre-game lineup aggregates for every stored team game with player data."""
    if pg.empty:
        return pd.DataFrame(columns=["game_id", "team_id", *TEAM_COLS])
    timeline = _last_team_lookup(pg)
    out = []
    covered = set(pg["game_id"])
    for (tid, season), games in tg.groupby(["team_id", "season"]):
        games = games[games["game_id"].isin(covered)]
        rows = pg[(pg["team_id"] == tid) & (pg["season"] == season)]
        if games.empty or rows.empty:
            continue
        agg, _ = _team_season(games, rows, int(tid), timeline)
        out.append(agg)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(columns=["game_id", "team_id", *TEAM_COLS])


def previous_game_lineup(m: pd.DataFrame) -> pd.DataFrame:
    """Replace same-game lineup features with each team's values from its PREVIOUS game.

    The historical lineup features know who actually played (box-score hindsight); before tip-off that is not
    known. The previous game's values are: its box score is final. This gives a pre-game-only version of the
    features for fair backtests (audit 3.3). A team's first stored game gets NaN (imputed by the models).
    ``m`` must carry the lineup columns (``add_lineup_features``); rows must be one per game.
    """
    sides = []
    for side in ("home", "away"):
        cols = {f"{side}_team_id": "team_id", **{f"{side}_{c}": c for c in TEAM_COLS}}
        sides.append(m[["game_id", "game_date", *cols]].rename(columns=cols))
    long = pd.concat(sides, ignore_index=True).sort_values(["team_id", "game_date", "game_id"])
    prev = long.groupby("team_id")[TEAM_COLS].shift(1)
    long = pd.concat([long[["game_id", "team_id"]], prev], axis=1)
    out = m.drop(columns=[f"{s}_{c}" for s in ("home", "away") for c in TEAM_COLS])
    for side in ("home", "away"):
        out = out.merge(long.rename(columns={"team_id": f"{side}_team_id", **{c: f"{side}_{c}" for c in TEAM_COLS}}),
                        on=["game_id", f"{side}_team_id"], how="left")
    out["lineup_missing_value_diff"] = out["home_lineup_missing_value"] - out["away_lineup_missing_value"]
    out["lineup_available_value_diff"] = out["home_lineup_available_value"] - out["away_lineup_available_value"]
    return out[m.columns]


def add_lineup_features(m: pd.DataFrame, db_path: Path | None = None, tg: pd.DataFrame | None = None,
                        pg: pd.DataFrame | None = None) -> pd.DataFrame:
    from nba_edge.features import load_team_games
    tg = load_team_games(db_path) if tg is None else tg
    pg = load_player_rows(db_path) if pg is None else pg
    lt = compute_lineup_table(tg, pg)[["game_id", "team_id", *TEAM_COLS]]
    out = m.merge(lt.rename(columns={"team_id": "home_team_id", **{c: f"home_{c}" for c in TEAM_COLS}}),
                  on=["game_id", "home_team_id"], how="left")
    out = out.merge(lt.rename(columns={"team_id": "away_team_id", **{c: f"away_{c}" for c in TEAM_COLS}}),
                    on=["game_id", "away_team_id"], how="left")
    out["lineup_missing_value_diff"] = out["home_lineup_missing_value"] - out["away_lineup_missing_value"]
    out["lineup_available_value_diff"] = out["home_lineup_available_value"] - out["away_lineup_available_value"]
    return out


# Join a pre-aggregated distinct (game_id, team_id) list instead of a correlated EXISTS: on the full
# database a correlated probe through the team-only index scanned ~10^8 rows and hung the UI.
COVERAGE_SQL = """SELECT COUNT(*) team_games, SUM(c.has_players) covered
                  FROM team_games t
                  LEFT JOIN (SELECT DISTINCT game_id, team_id, 1 AS has_players FROM player_games) c
                    ON c.game_id = t.game_id AND c.team_id = t.team_id"""


def lineup_coverage(db_path: Path | None = None, min_fraction: float = 0.95) -> dict:
    cov = read_sql(COVERAGE_SQL, path=db_path).iloc[0]
    frac = float(cov["covered"] or 0) / max(int(cov["team_games"]), 1)
    ok = frac >= min_fraction
    return {"ready": ok, "fraction": frac, "team_games": int(cov["team_games"]), "covered": int(cov["covered"] or 0),
            "message": (f"Player box scores cover {frac:.1%} of team games." if ok else
                        f"Player box scores cover only {frac:.1%} of team games (need {min_fraction:.0%}); "
                        "import player game logs in Player Intelligence before using lineup features.")}


def expected_lineup(team_id: int, game_date: str, db_path: Path | None = None, tg: pd.DataFrame | None = None,
                    pg: pd.DataFrame | None = None) -> pd.DataFrame:
    """Per-player pre-game expectations for a future game of ``team_id`` on ``game_date``.

    Uses the team's current (or most recent) season; returns player_id, player_name, expected_minutes,
    value_per_minute, expected_value, rotation flag.
    """
    from nba_edge.features import load_team_games
    tg = load_team_games(db_path) if tg is None else tg
    pg = load_player_rows(db_path) if pg is None else pg
    t = tg[tg["team_id"] == team_id]
    if t.empty or pg.empty:
        return pd.DataFrame(columns=["player_id", "player_name", "expected_minutes", "value_per_minute",
                                     "expected_value", "rotation"])
    season = t.sort_values("game_date")["season"].iloc[-1]
    games = t[(t["season"] == season) & t["game_id"].isin(set(pg["game_id"]))]
    rows = pg[(pg["team_id"] == team_id) & (pg["season"] == season)]
    if games.empty or rows.empty:
        return pd.DataFrame(columns=["player_id", "player_name", "expected_minutes", "value_per_minute",
                                     "expected_value", "rotation"])
    _, detail = _team_season(games, rows, int(team_id), _last_team_lookup(pg), extra_date=pd.Timestamp(game_date))
    names = pg.sort_values("game_date").groupby("player_id")["player_name"].last()
    detail["player_name"] = detail["player_id"].map(names)
    detail["rotation"] = detail["expected_minutes"] >= ROTATION_MINUTES
    detail["season_of_data"] = season
    return detail.sort_values("expected_value", ascending=False).reset_index(drop=True)


def lineup_values_from_statuses(lineup: pd.DataFrame, statuses: pd.DataFrame,
                                treat_as_missing: tuple[str, ...] = ("out",),
                                unlisted_available: bool = False) -> dict:
    """Aggregate pre-game lineup features given player statuses.

    Players whose status is in ``treat_as_missing`` count as missing. Players with status
    unknown / questionable / doubtful are counted as playing in this scenario but make the
    lineup information incomplete (reported, never silently assumed).

    ``unlisted_available``: the caller has a FRESH league-wide injury report (ESPN lists every injured
    player), so a player with no status, or one ESPN has dropped from its list, is taken as not on the
    injury report rather than uncertain. Questionable / doubtful players still make the lineup incomplete.
    The stored status history is unchanged (no 'available' rows are invented).
    """
    st = statuses.set_index("player_id")["status"].to_dict() if not statuses.empty else {}
    lu = lineup.assign(status=[st.get(p, "unknown") for p in lineup["player_id"]])
    miss = lu["status"].isin(treat_as_missing)
    total = lu["expected_value"].sum()
    uncertain_statuses = ["questionable", "doubtful"] + ([] if unlisted_available else ["unknown"])
    uncertain = lu[(lu["status"].isin(uncertain_statuses)) & lu["rotation"]]
    return {
        "lineup_missing_value": float(lu.loc[miss, "expected_value"].sum()),
        "lineup_missing_minutes": float(lu.loc[miss, "expected_minutes"].sum()),
        "lineup_missing_share": float(lu.loc[miss, "expected_value"].sum() / total) if total > 0 else np.nan,
        "lineup_available_value": float(lu.loc[~miss, "expected_value"].sum()),
        "lineup_missing_rotation": float((miss & lu["rotation"]).sum()),
        "players": lu,
        "uncertain_rotation_players": uncertain["player_name"].tolist(),
        "complete": uncertain.empty,
    }
