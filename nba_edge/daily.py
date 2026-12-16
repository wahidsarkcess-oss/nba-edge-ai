"""Daily workflow: fixtures -> predictions -> tracker.

Only fixtures that are scheduled with a future tipoff are predicted (see fixtures.is_predictable).
Every successful prediction is appended to the permanent tracker.
"""

from __future__ import annotations

from datetime import datetime
from pathlib import Path

import pandas as pd

from nba_edge.fixtures import is_predictable, load_fixtures
from nba_edge.ml.predict import predict_matchup
from nba_edge.ml import registry
from nba_edge.tracker import DuplicatePredictionError, existing_prediction, record_prediction


def input_readiness(fx: dict | pd.Series, db_path: Path | None = None) -> dict:
    """Are both teams' pre-game inputs complete for this fixture?

    Two ways inputs go stale (audit 2026-12, 45 of 152 live predictions were affected):
      * a finished game of either team is not imported yet (form, rest and Elo miss that game);
      * either team still has an earlier fixture that has not been played - the prediction would be built
        without a game that will happen before this one (predicting more than one game ahead).
    """
    from nba_edge.db import read_sql
    teams = [int(fx["home_team_id"]), int(fx["away_team_id"])]
    reasons = []
    stale = results_staleness(db_path, teams)
    if stale["missing_final_games"]:
        reasons.extend(stale["warnings"])
    earlier = read_sql(
        "SELECT game_id, game_date, home_team, away_team, status FROM fixtures "
        "WHERE game_type IN ('regular','cup') AND status IN ('scheduled','live') AND game_id != ? "
        "AND game_date < ? AND (home_team_id IN (?,?) OR away_team_id IN (?,?))",
        params=(str(fx.get("game_id") or ""), str(fx["game_date"]), *teams, *teams), path=db_path)
    if len(earlier):
        games = ", ".join(f"{r.away_team}@{r.home_team} {r.game_date}" for r in earlier.head(3).itertuples())
        reasons.append(f"{len(earlier)} earlier game(s) of these teams not played yet ({games}); "
                       "predict this game after them.")
    return {"ready": not reasons, "reasons": reasons}


def _is_neutral(fx) -> bool:
    """A neutral-site game (e.g. the NBA's games in Paris or Manchester) has no home court."""
    v = fx.get("is_neutral") if hasattr(fx, "get") else None
    try:
        return bool(int(v)) if v is not None and not pd.isna(v) else False
    except (TypeError, ValueError):
        return False


def predict_fixture(fx: dict | pd.Series, db_path: Path | None = None, tg: pd.DataFrame | None = None,
                    now: datetime | None = None, record: bool = True, allow_stale: bool = False) -> dict:
    ok, why = is_predictable(fx, now)
    if not ok:
        return {"game_id": fx["game_id"], "error": why}
    if not allow_stale:
        ready = input_readiness(fx, db_path)
        if not ready["ready"]:
            return {"game_id": fx["game_id"], "error": "Inputs not up to date: " + " ".join(ready["reasons"])}
    version, _ = registry.deployment_version()
    prior = existing_prediction(fx["game_id"], version, db_path) if (record and version) else None
    if prior is not None:
        return {"game_id": fx["game_id"], "duplicate": True, "prediction_id": prior,
                "error": f"Already predicted by {version} (prediction #{prior}); original kept."}
    try:
        pred = predict_matchup(int(fx["home_team_id"]), int(fx["away_team_id"]), str(fx["game_date"]),
                               db_path=db_path, tg=tg, neutral=_is_neutral(fx))
    except ValueError as exc:
        return {"game_id": fx["game_id"], "error": str(exc)}
    pred["data_warnings"] = results_staleness(db_path, [pred["home_team_id"], pred["away_team_id"]])["warnings"]
    if record:
        try:
            pred["prediction_id"] = record_prediction(pred, game_id=fx["game_id"], tipoff_utc=fx.get("tipoff_utc"),
                                                      source="fixture", db_path=db_path)
        except DuplicatePredictionError as exc:
            return {"game_id": fx["game_id"], "duplicate": True, "prediction_id": exc.prediction_id,
                    "error": str(exc)}
    pred["game_id"] = fx["game_id"]
    pred["tipoff_utc"] = fx.get("tipoff_utc")
    return pred


def predict_day(game_date: str, db_path: Path | None = None, now: datetime | None = None,
                record: bool = True) -> list[dict]:
    from nba_edge.features import load_team_games
    fx = load_fixtures(db_path, game_date, game_date)
    tg = load_team_games(db_path)
    return [predict_fixture(r, db_path, tg=tg, now=now, record=record) for r in fx.to_dict(orient="records")]


def results_staleness(db_path: Path | None = None, team_ids: list[int] | None = None) -> dict:
    """Detect finished games (per the fixture feed) that are not yet in the imported results.

    Pre-game features are built from imported results, so missing recent games make them stale.
    Only regular-season games count: the results import is regular season only, so the NBA Cup final
    (game_type 'cup', not a regular-season game) never arrives and would block both finalists' predictions
    for the rest of the season (Dec 2026: every Boston and San Antonio game skipped after the Dec 11 final).
    """
    from nba_edge.db import read_sql
    last = read_sql("SELECT MAX(game_date) d FROM team_games", path=db_path)["d"].iloc[0]
    q = ("SELECT f.game_id, f.game_date, f.home_team, f.away_team, f.home_team_id, f.away_team_id FROM fixtures f "
         "WHERE f.status='final' AND f.game_type = 'regular' "
         "AND NOT EXISTS (SELECT 1 FROM team_games t WHERE t.game_id = f.game_id)")
    missing = read_sql(q, path=db_path)
    if team_ids:
        missing = missing[missing["home_team_id"].isin(team_ids) | missing["away_team_id"].isin(team_ids)]
    warnings = []
    if len(missing):
        warnings.append(f"{len(missing)} finished game(s) since {last} are not imported yet "
                        f"(latest: {missing['game_date'].max()}); team form and Elo are stale until results are "
                        "refreshed.")
    return {"last_result_date": last, "missing_final_games": int(len(missing)), "warnings": warnings}


def refresh_all(db_path: Path | None = None, season: str | None = None, steps: tuple[str, ...] | None = None,
                log=print) -> dict:
    """Daily refresh. Each step is independent: a failure is reported and the next step still runs.

    Order: results (team games) -> player box scores -> fixtures (schedule + live) -> injuries -> settle.
    """
    from nba_edge.fixtures import current_season_label, refresh_live, refresh_schedule
    from nba_edge.ingestion.nba_api_fetcher import fetch_and_import
    from nba_edge.players.availability import fetch_espn_injuries
    from nba_edge.players.ingest import fetch_player_season
    from nba_edge.tracker import settle_detailed
    season = season or current_season_label()

    def _inj():
        r = fetch_espn_injuries(db_path)
        return f"{r['matched']} matched, {len(r['unmatched'])} unmatched, {r['delisted']} delisted -> unknown"

    plan = {
        "results": lambda: fetch_and_import(season, "Regular Season", db_path=db_path)[1].message,
        "players": lambda: fetch_player_season(season, db_path=db_path)[1].message,
        "schedule": lambda: str(refresh_schedule(season, db_path)),
        "live": lambda: str(refresh_live(db_path)),
        "injuries": _inj,
        "settle": lambda: (lambda r: f"settled {r['settled']} of {r['eligible']} eligible; "
                                     f"{r['pending']} pending {r['pending_by_reason']}")(settle_detailed(db_path)),
    }
    out = {}
    for name, fn in plan.items():
        if steps and name not in steps:
            continue
        try:
            out[name] = {"ok": True, "detail": fn()}
        except Exception as exc:  # keep going; report the failure
            out[name] = {"ok": False, "detail": f"{type(exc).__name__}: {exc}"}
        log(f"  {name:9s} {'OK    ' if out[name]['ok'] else 'FAILED'}  {out[name]['detail']}")
    return out
