"""Daily cycle for other leagues: refresh games and odds, predict upcoming games once, settle finished ones.

Every pipeline run calls ``cycle(league)``; tennis has its own one (``tennis.cycle``). Each step is idempotent:
    refresh   ESPN scoreboard for yesterday .. tomorrow (US Eastern): results, fixtures and pre-tipoff odds, plus
              any earlier day (up to 3 weeks) whose games never got a result because the pipeline was not running
    month     (soccer) the fixtures of the next month, about once a day, for the Accumulator Builder
    predict   every scheduled game tipping off within ``NBA_EDGE_LEAGUE_HORIZON_HOURS`` (default 36) that has no
              prediction from the current model version yet; the odds stored at that moment are saved with it
    settle    fill the final score and whether the pick was right
    goals     (soccer) save the goals screener's estimate of every goals market for games within the same horizon
              (table ``goals_predictions``, once per game and market) and settle saved ones from the final score
    stats     (soccer) keep the corners, cards, shots, goal minutes and players of finished games, and save what to expect of
              them in the games just predicted (``match_stats``)
On the first run for a league (fewer than ``MIN_HISTORY`` final games stored) the previous and current season
are backfilled first, because the rating model needs them.
"""

from __future__ import annotations

import math
import os
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.leagues import LEAGUES, espn, model, store

ET = ZoneInfo("America/New_York")
MODEL_VERSION = {"ncaab": "ncaab-ratings-v1", "nhl": "nhl-ratings-v1", "nfl": "nfl-ratings-v1",
                 "epl": "epl-goals-v1", "laliga": "laliga-goals-v1", "ucl": "ucl-pooled-v2",
                 "europa": "europa-pooled-v2", "conference": "conference-pooled-v2"}
for _k, _c in LEAGUES.items():   # every other configured league
    MODEL_VERSION.setdefault(_k, f"{_k}-goals-v1" if _c.get("three_way") else f"{_k}-ratings-v1")
MIN_HISTORY = 2000
PRED_COLS = ["league", "game_id", "created_at", "model_version", "game_date", "tipoff_utc", "home_id", "home_name",
             "home_abbr", "away_id", "away_name", "away_abbr", "neutral", "home_win_prob", "pred_home_pts",
             "pred_away_pts", "pred_margin", "pred_total", "home_games", "away_games", "spread_home", "total_line",
             "ml_home", "ml_away", "odds_provider", "draw_prob", "ml_draw"]


def enabled_leagues() -> list[str]:
    raw = os.environ.get("NBA_EDGE_LEAGUES")
    if raw is None or raw.strip().lower() == "all":
        return list(LEAGUES)
    names = [x.strip() for x in raw.split(",") if x.strip()]  # 'none' -> []
    return [x for x in names if x in LEAGUES]


def horizon_hours() -> float:
    try:
        return float(os.environ.get("NBA_EDGE_LEAGUE_HORIZON_HOURS", "") or 36)
    except ValueError:
        return 36.0


def _et_today(now: datetime) -> date:
    return now.astimezone(ET).date()


def season_start(league: str, season: int) -> date:
    return date(season - 1, LEAGUES[league]["season_start_month"], 1)


def ensure_history(league: str, db_path: Path | None = None, now: datetime | None = None, fetch=espn.fetch_range) -> int:
    """Backfill the previous and current season when the league has (almost) no stored results."""
    init_db(db_path)
    n = read_sql("SELECT COUNT(*) n FROM league_games WHERE league=? AND status='final'", (league,),
                 path=db_path)["n"].iloc[0]
    if n >= LEAGUES[league].get("min_history", MIN_HISTORY):
        return 0
    today = _et_today(now or datetime.now(UTC))
    season = espn.season_of(league, today)
    rows = fetch(league, season_start(league, season - LEAGUES[league].get("backfill_seasons", 1)), today)
    return store.upsert_games(rows, db_path)


CATCHUP_DAYS = 21          # same window as the data check in leagues/health.py
CATCHUP_AFTER_HOURS = 4    # a game this long past its start should have a result


def missed_days(league: str, before: date, db_path: Path | None = None, now: datetime | None = None) -> list[date]:
    """Game days before ``before`` with games still scheduled or live well after their start. The normal refresh
    only looks back one day, so results of days the pipeline did not run (paused Actions, outage) would never
    arrive; these days are fetched again until ESPN marks the games final, postponed or cancelled."""
    now = now or datetime.now(UTC)
    init_db(db_path)
    r = read_sql("""SELECT DISTINCT game_date FROM league_games WHERE league = ? AND status IN ('scheduled', 'live')
                    AND tipoff_utc < ? AND game_date >= ? AND game_date < ? ORDER BY game_date""",
                 (league, (now - timedelta(hours=CATCHUP_AFTER_HOURS)).strftime("%Y-%m-%dT%H:%M"),
                  (before - timedelta(days=CATCHUP_DAYS)).isoformat(), before.isoformat()), path=db_path)
    return [date.fromisoformat(str(d)) for d in r["game_date"]]


def refresh(league: str, db_path: Path | None = None, now: datetime | None = None, fetch=espn.fetch_range) -> int:
    today = _et_today(now or datetime.now(UTC))
    ahead = LEAGUES[league].get("lookahead_days", 5)   # fixtures 5 days ahead; predictions still within 36 h
    start = today - timedelta(days=1)
    rows = []
    for day in missed_days(league, start, db_path, now):   # results the pipeline missed while it was not running
        rows += fetch(league, day, day)
    rows += fetch(league, start, today + timedelta(days=ahead))
    if LEAGUES[league].get("model") == "hockey":
        store.upsert_probables(league, rows, db_path)
    n = store.upsert_games(rows, db_path)
    if LEAGUES[league].get("three_way"):
        try:   # part 4: football opening / current odds history; a failure never stops the refresh
            from nba_edge.market_intel import history
            history.record(league, rows, db_path, now)
        except Exception:  # noqa: BLE001, S110
            pass
    return n


MONTH_DAYS = 31           # the Accumulator Builder looks 30 days ahead
MONTH_EVERY_HOURS = 20    # about once a day: these fixtures rarely change
UNLISTED_HOURS = 48       # a fixture that ESPN has not listed for this long was moved or taken out


def refresh_month(league: str, db_path: Path | None = None, now: datetime | None = None, fetch=espn.fetch_range) -> int:
    """Soccer: the fixtures from the day after ``refresh``'s last one up to ``MONTH_DAYS`` ahead (one or two requests).
    Only the goals screener's estimates use them so early: they are the competition's rate plus a little form, and on
    past matches they were as accurate three to four weeks ahead as on the day before (scripts/month_ahead_replay.py).
    A match without a fixed kick-off time waits until it has one, and one that ESPN no longer lists is taken out again
    (never one with a saved prediction): it comes back with its new date. Nothing is predicted for these matches yet.
    Returns the number stored."""
    now, key = now or datetime.now(UTC), f"league_month:{league}"
    if _done_within(key, MONTH_EVERY_HOURS * 60, db_path, now):
        return 0
    today = _et_today(now)
    last = today + timedelta(days=MONTH_DAYS)
    rows = fetch(league, today + timedelta(days=LEAGUES[league].get("lookahead_days", 5) + 1), last)
    if not rows:      # a break, or ESPN did not answer: asked again at the next refresh
        return 0
    n = store.upsert_games([r for r in rows if not (r.get("time_tbd") and r["status"] == "scheduled")], db_path)
    unlisted = (datetime.now(UTC) - timedelta(hours=UNLISTED_HOURS)).isoformat(timespec="seconds")
    with get_connection(db_path) as conn:
        conn.execute("DELETE FROM league_games WHERE league = ? AND status = 'scheduled' AND game_date BETWEEN ? AND ? "
                     "AND updated_at < ? AND game_id NOT IN (SELECT game_id FROM league_predictions WHERE league = ?) "
                     "AND game_id NOT IN (SELECT game_id FROM goals_predictions WHERE league = ?)",
                     (league, (today + timedelta(days=2)).isoformat(), last.isoformat(), unlisted, league, league))
    _note_done(key, db_path, now)
    return n


SUMMARIES_PER_RUN = 400


def fetch_stats(league: str, db_path: Path | None = None, limit: int = SUMMARIES_PER_RUN,
                summary=espn.fetch_summary) -> int:
    """Game summaries (shots, goalies) for finished hockey games that lack them, newest first, at most
    ``limit`` per run so a first-time backfill spreads over several pipeline runs."""
    if LEAGUES[league].get("model") != "hockey":
        return 0
    rows = []
    for gid in store.missing_stats(league, db_path, limit):
        try:
            r = espn.parse_hockey_summary(gid, summary(league, gid))
        except Exception:  # noqa: BLE001, S112 - one bad summary never stops the rest; retried next run
            continue
        if r:
            rows.append(r)
    return store.upsert_stats(league, rows, db_path)


def predict(league: str, db_path: Path | None = None, now: datetime | None = None,
            params: model.Params | None = None) -> int:
    """Predict upcoming games that have no prediction from the current model version."""
    init_db(db_path)
    now = now or datetime.now(UTC)
    params = params or model.params_for(league)
    version = MODEL_VERSION[league]
    # part 2: optional mixed goal rates (home from this model, away from Dixon-Coles), off by default and
    # recorded under its own version so its record never mixes with the current model's
    from nba_edge import score_engine
    mixed = score_engine.football_rates_mode() == "mixed" and bool(LEAGUES[league].get("three_way")) \
        and LEAGUES[league].get("model") != "hockey"
    if mixed:
        version = version + score_engine.MIXED_VERSION_SUFFIX
    games = model.prepare(store.load_games(league, db_path))
    if games.empty:
        return 0
    tip = pd.to_datetime(games["tipoff_utc"], utc=True, errors="coerce")
    done = set(read_sql("SELECT game_id FROM league_predictions WHERE league=? AND model_version=?",
                        (league, version), path=db_path)["game_id"])
    todo = games[(games["status"] == "scheduled") & (tip > now) & (tip <= now + timedelta(hours=horizon_hours()))
                 & ~games["game_id"].isin(done)]
    if todo.empty:
        return 0
    stamp = now.isoformat(timespec="seconds")
    hockey_league = LEAGUES[league].get("model") == "hockey"
    fit_games = games
    if LEAGUES[league].get("pooled"):   # UEFA club cups: rate teams on their league games too
        from nba_edge.leagues import EUROPE_POOL
        fit_games = model.prepare(pd.concat([store.load_games(k, db_path) for k in EUROPE_POOL], ignore_index=True))
        params = model.SOCCER_DEFAULT
    if hockey_league:
        from nba_edge.leagues import hockey
        hg = hockey.prepare(store.load_games(league, db_path), store.load_stats(league, db_path))
        probables = read_sql("SELECT * FROM league_probables WHERE league = ?", (league,),
                             path=db_path).set_index("game_id")
    rows = []
    record = None
    for day, day_games in todo.groupby("date"):
        cal = None
        if params.dist == "soccer" and not hockey_league:   # match stated draw chances to the live record
            from nba_edge.leagues import draw_calibration as drawcal
            record = drawcal.load_record(db_path) if record is None else record
            cal = drawcal.draw_calibration(day, db_path, record=record)
        season = int(day_games["season"].iloc[0])
        f = hockey.fit(hg, day, season, hockey.HockeyParams()) if hockey_league else model.fit(fit_games, day, season,
                                                                                              params)
        if f is None:
            continue
        dcf = None
        if mixed:
            from nba_edge.leagues import dixon_coles
            dcf = dixon_coles.fit(fit_games, day)
        for r in day_games.to_dict(orient="records"):
            if hockey_league:
                pb = probables.loc[r["game_id"]] if r["game_id"] in probables.index else {}
                hgid = (pb.get("home_goalie_id") if len(pb) else None) or hockey.usual_goalie(hg, r["home_id"], day)
                agid = (pb.get("away_goalie_id") if len(pb) else None) or hockey.usual_goalie(hg, r["away_id"], day)
                pr = f.predict(r["home_id"], r["away_id"], int(r["neutral"]), hgid, agid)
                f_n = f.goals.n_games
            else:
                pr = f.predict(r["home_id"], r["away_id"], int(r["neutral"]), params)
                f_n = f.n_games
                if dcf is not None and dcf.known(r["away_id"]):
                    dh, da = dcf.rates(r["home_id"], r["away_id"], int(r["neutral"]))
                    hp, ap = score_engine.football_goal_rates(pr["pred_home_pts"], pr["pred_away_pts"], dh, da)
                    ph, pd_, _ = model.outcome_probs(hp, ap, params)
                    pr = {**pr, "pred_home_pts": hp, "pred_away_pts": ap, "pred_margin": hp - ap,
                          "pred_total": hp + ap, "home_win_prob": ph, "draw_prob": pd_}
                if cal and cal["active"] and pr.get("draw_prob") is not None:
                    h, d, _ = drawcal.scale_draw(pr["home_win_prob"], pr["draw_prob"], cal["k"])
                    pr = {**pr, "home_win_prob": h, "draw_prob": d}
            rows.append({**{k: r.get(k) for k in PRED_COLS if k in r}, "league": league, "created_at": stamp,
                         "model_version": version, "home_win_prob": pr["home_win_prob"],
                         "pred_home_pts": pr["pred_home_pts"], "pred_away_pts": pr["pred_away_pts"],
                         "pred_margin": pr["pred_margin"], "pred_total": pr["pred_total"],
                         "draw_prob": pr.get("draw_prob"),
                         "home_games": int(f_n.get(r["home_id"], 0)),
                         "away_games": int(f_n.get(r["away_id"], 0))})
    return save_predictions(rows, db_path)


def save_predictions(rows: list[dict], db_path: Path | None = None) -> int:
    """Store new predictions. One that is already stored for the game and model version stays as it is."""
    if not rows:
        return 0
    with get_connection(db_path) as conn:
        cur = conn.executemany(
            f"INSERT OR IGNORE INTO league_predictions({','.join(PRED_COLS)}) VALUES ({','.join('?' * len(PRED_COLS))})",
            [tuple(_clean(r.get(c)) for c in PRED_COLS) for r in rows])
        return cur.rowcount


def _clean(v):
    if v is None:
        return None
    if hasattr(v, "item"):
        v = v.item()
    return None if isinstance(v, float) and math.isnan(v) else v


def settle(league: str, db_path: Path | None = None, now: datetime | None = None) -> int:
    init_db(db_path)
    stamp = (now or datetime.now(UTC)).isoformat(timespec="seconds")
    final = ("(SELECT g.{c} FROM league_games g WHERE g.league = p.league AND g.game_id = p.game_id "
             "AND g.status = 'final')")
    hs, as_ = final.format(c="home_score"), final.format(c="away_score")
    # three-way leagues (draw_prob set): the pick is the most likely of home / draw / away; a draw is a result.
    # Games decided after extra time / penalties are stored as 'final_et' and never settled here (90-minute markets).
    pick = ("CASE WHEN p.draw_prob >= p.home_win_prob AND p.draw_prob >= 1 - p.home_win_prob - p.draw_prob "
            "THEN 'D' WHEN p.home_win_prob >= 1 - p.home_win_prob - p.draw_prob THEN 'H' ELSE 'A' END")
    outcome = f"CASE WHEN {hs} > {as_} THEN 'H' WHEN {hs} < {as_} THEN 'A' ELSE 'D' END"
    with get_connection(db_path) as conn:   # one statement: the settle-once trigger blocks a second update
        cur = conn.execute(
            f"""UPDATE league_predictions AS p SET home_score = {hs}, away_score = {as_}, settled_at = ?,
                       correct = CASE WHEN p.draw_prob IS NOT NULL THEN CASE WHEN {pick} = {outcome} THEN 1 ELSE 0 END
                                      WHEN (p.home_win_prob >= 0.5) = ({hs} > {as_}) THEN 1 ELSE 0 END
                WHERE p.league = ? AND p.settled_at IS NULL AND {hs} IS NOT NULL AND {as_} IS NOT NULL
                  AND ({hs} <> {as_} OR p.draw_prob IS NOT NULL)""", (stamp, league))
        return cur.rowcount


HALFTIME_PER_CYCLE = 40
HALFTIME_WARMUP = 120   # half-time scores kept per league for its first-half goal rate


def fetch_halftime(league: str, db_path: Path | None = None, limit: int = HALFTIME_PER_CYCLE,
                   summary=None) -> int:
    """Soccer: half-time scores for finished games, newest first - every finished game of the last 10 days (so
    first-half picks can be graded) plus older ones until the league has ``HALFTIME_WARMUP``. The same summaries hold the
    corners, cards, shots, goal minutes and players, which ``match_stats`` keeps; up to ``limit`` earlier matches are asked for
    those alone until the last 13 months are in. Returns the number of half-time scores."""
    if not LEAGUES[league].get("three_way"):
        return 0
    summary = summary or espn.fetch_summary
    init_db(db_path)
    have = read_sql("SELECT COUNT(*) n FROM league_halftime WHERE league=?", (league,), path=db_path)["n"].iloc[0]
    recent = (datetime.now(UTC) - timedelta(days=10)).date().isoformat()
    todo = read_sql("""SELECT g.game_id, g.game_date FROM league_games g LEFT JOIN league_halftime h
                       ON h.league = g.league AND h.game_id = g.game_id
                       WHERE g.league = ? AND g.status = 'final' AND h.game_id IS NULL
                       ORDER BY g.game_date DESC LIMIT ?""", (league, limit), path=db_path)
    if have >= HALFTIME_WARMUP:
        todo = todo[todo["game_date"] >= recent]
    from nba_edge.leagues import match_stats
    asked = list(todo["game_id"])
    older = [i for i in match_stats.missing(league, db_path, limit + len(asked)) if i not in asked][:limit]
    seen = {}

    def one(gid):
        try:
            seen[gid] = summary(league, gid)
            return gid, espn.parse_halftime(seen[gid]) if gid in asked else None
        except Exception:  # noqa: BLE001 - retried next cycle
            return gid, None

    from concurrent.futures import ThreadPoolExecutor
    with ThreadPoolExecutor(8) as ex:   # summaries are independent: fetch in parallel
        got = list(ex.map(one, asked + older))
    stamp = datetime.now(UTC).isoformat(timespec="seconds")
    rows = [(league, gid, ht[0], ht[1], stamp) for gid, ht in got if ht]
    if rows:
        with get_connection(db_path) as conn:
            conn.executemany("INSERT OR REPLACE INTO league_halftime VALUES (?,?,?,?,?)", rows)
    try:   # the extra numbers never stop the half-time scores
        match_stats.save(league, seen, db_path)
    except Exception as exc:  # noqa: BLE001 - tried again at the next cycle
        print(f"{league}: match facts not saved ({type(exc).__name__}: {exc})")
    return len(rows)


def _due(league: str, db_path: Path | None, now: datetime) -> bool:
    """Leagues with ``refresh_minutes`` (soccer) run at most that often; a run is recorded in schema_meta."""
    gap, key = LEAGUES[league].get("refresh_minutes"), f"league_cycle:{league}"
    if gap and _done_within(key, gap, db_path, now):
        return False
    if gap:
        _note_done(key, db_path, now)
    return True


def _done_within(key: str, minutes: float, db_path: Path | None, now: datetime) -> bool:
    init_db(db_path)
    last = read_sql("SELECT value FROM schema_meta WHERE key=?", (key,), path=db_path)
    return bool(len(last)) and (now - datetime.fromisoformat(last["value"].iloc[0])) < timedelta(minutes=minutes)


def _note_done(key: str, db_path: Path | None, now: datetime) -> None:
    with get_connection(db_path) as conn:
        conn.execute("INSERT OR REPLACE INTO schema_meta(key, value) VALUES (?, ?)",
                     (key, now.isoformat(timespec="seconds")))


def cycle(league: str, db_path: Path | None = None, now: datetime | None = None, fetch=espn.fetch_range,
          force: bool = False) -> dict:
    """One pipeline pass for a league. Returns counts per step ({"skipped": ...} when not due yet)."""
    if LEAGUES[league].get("model") == "tennis":
        from nba_edge.leagues import tennis
        return tennis.cycle(league, db_path, now)
    if not force and not _due(league, db_path, now or datetime.now(UTC)):
        return {"skipped": f"refreshes every {LEAGUES[league]['refresh_minutes']} min"}
    out = {"backfilled": ensure_history(league, db_path, now, fetch)}
    out["refreshed"] = refresh(league, db_path, now, fetch)
    if LEAGUES[league].get("month_queries"):
        try:   # extra fixtures only: a failure here never stops the rest of the cycle
            out["month"] = refresh_month(league, db_path, now, fetch)
        except Exception as exc:  # noqa: BLE001 - reported in the cycle's counts
            out["month_error"] = f"{type(exc).__name__}: {exc}"
    out["stats"] = fetch_stats(league, db_path)
    out["settled"] = settle(league, db_path, now)
    out["predicted"] = predict(league, db_path, now)
    out["halftime"] = fetch_halftime(league, db_path)
    if LEAGUES[league].get("three_way"):
        from nba_edge.leagues import goals
        df = goals.screen_league(league, db_path)
        out["value_flags"] = goals.record_flags(league, db_path, now, df=df)
        try:   # saved goals predictions: a failure here never stops the rest of the cycle
            out["goals_settled"] = goals.settle_predictions(league, db_path, now)
            out["goals_predicted"] = goals.record_predictions(league, db_path, now, horizon_hours(), df=df)
        except Exception as exc:  # noqa: BLE001 - reported in the cycle's counts
            out["goals_error"] = f"{type(exc).__name__}: {exc}"
        try:   # corners, cards, shots and players of the matches just predicted
            from nba_edge.leagues import match_stats
            out["stats_predicted"] = match_stats.predict(league, db_path, now)
        except Exception as exc:  # noqa: BLE001 - reported in the cycle's counts
            out["stats_error"] = f"{type(exc).__name__}: {exc}"
    return out


def load_predictions(league: str, db_path: Path | None = None) -> pd.DataFrame:
    init_db(db_path)
    return read_sql("SELECT * FROM league_predictions WHERE league = ? ORDER BY tipoff_utc, prediction_id",
                    (league,), path=db_path)
