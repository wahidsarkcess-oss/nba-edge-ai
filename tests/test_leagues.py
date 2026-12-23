"""Other leagues: ESPN scoreboard parsing, storage and the team-rating model (synthetic data only)."""

from datetime import date, timedelta

import numpy as np
import pandas as pd
import pytest

from nba_edge.leagues import LEAGUES, espn, model, store


def _event(gid="1", home="H", away="A", hs="80", as_="70", status="STATUS_FINAL", neutral=False, odds=None):
    comp = {"neutralSite": neutral, "status": {"type": {"name": status}},
            "competitors": [{"homeAway": "home", "score": hs, "team": {"id": home, "abbreviation": home,
                                                                        "displayName": f"{home} U"}},
                            {"homeAway": "away", "score": as_, "team": {"id": away, "abbreviation": away,
                                                                         "displayName": f"{away} U"}}]}
    if odds:
        comp["odds"] = [odds]
    return {"id": gid, "date": "2026-11-29T18:00Z", "competitions": [comp]}


def test_parse_event_scores_status_and_odds():
    r = espn.parse_event("ncaab", _event())
    assert (r["home_id"], r["away_id"], r["home_score"], r["away_score"], r["status"]) == ("H", "A", 80, 70, "final")
    up = espn.parse_event("ncaab", _event(status="STATUS_SCHEDULED", neutral=True, odds={
        "provider": {"name": "DraftKings"}, "spread": -8.5, "overUnder": 141.5,
        "moneyline": {"home": {"close": {"odds": "-395"}}, "away": {"close": {"odds": "+310"}}}}))
    assert up["home_score"] is None and up["neutral"] == 1 and up["status"] == "scheduled"
    assert up["spread_home"] == -8.5 and up["total_line"] == 141.5 and up["odds_provider"] == "DraftKings"
    assert up["ml_home"] == pytest.approx(1 + 100 / 395, abs=1e-4) and up["ml_away"] == pytest.approx(4.10)
    off = espn.parse_event("ncaab", _event(odds={"moneyline": {"home": {"close": {"odds": "OFF"}}}}))
    assert off["ml_home"] is None
    assert espn.parse_event("ncaab", {"id": "x", "competitions": [{"competitors": []}]}) is None


def test_season_label():
    assert espn.season_of("ncaab", date(2026, 11, 29)) == 2027
    assert espn.season_of("ncaab", date(2027, 3, 20)) == 2027


def test_store_keeps_odds_once_payload_drops_them(db_path):
    pre = espn.parse_event("ncaab", _event(status="STATUS_SCHEDULED", odds={"spread": -3.5, "overUnder": 140}))
    store.upsert_games([pre | {"game_date": "2026-11-29", "season": 2027}], db_path)
    post = espn.parse_event("ncaab", _event())
    store.upsert_games([post | {"game_date": "2026-11-29", "season": 2027}], db_path)
    (g,) = store.load_games("ncaab", db_path).to_dict("records")
    assert g["status"] == "final" and g["home_score"] == 80 and g["spread_home"] == -3.5 and g["total_line"] == 140


def _league(seed=0, teams=12, days=80, start=date(2025, 11, 3)):
    """Round-robin-ish synthetic season with known strengths; home teams get +3."""
    rng = np.random.default_rng(seed)
    off = {f"T{i}": 16 * (i - teams / 2) / teams for i in range(teams)}   # college-like spread of strength
    dfn = {f"T{i}": 10 * (i - teams / 2) / teams for i in range(teams)}
    names = list(off)
    rows = []
    for d in range(days):
        day = start + timedelta(days=d)
        order = rng.permutation(names)
        for j in range(0, teams, 2):
            h, a = order[j], order[j + 1]
            hp = 72 + 3 + off[h] - dfn[a] + rng.normal(0, 7)
            ap = 72 + off[a] - dfn[h] + rng.normal(0, 7)
            rows.append({"league": "ncaab", "game_id": f"{d}-{j}", "season": 2026, "game_date": day.isoformat(),
                         "home_id": h, "away_id": a, "neutral": 0, "status": "final", "home_score": round(hp),
                         "away_score": round(ap), "spread_home": None, "total_line": None, "ml_home": None,
                         "ml_away": None})
    return pd.DataFrame(rows), off, dfn


def test_model_recovers_strengths_and_home_edge():
    games, off, dfn = _league()
    g = model.prepare(games)
    f = model.fit(g, pd.Timestamp("2026-02-01"), 2026, model.Params(half_life=1e6, alpha=0.5))
    true = np.array([off[t] + dfn[t] for t in f.teams])
    est = np.array([f.O[i] + f.D[i] for i in f.teams.values()])
    assert np.corrcoef(true, est)[0, 1] > 0.9
    assert 1.5 < f.hca < 4.5 and 70 < f.mu < 74
    best, worst = max(off, key=lambda t: off[t] + dfn[t]), min(off, key=lambda t: off[t] + dfn[t])
    p = f.predict(best, worst, 0, model.Params())
    assert p["home_win_prob"] > 0.6 and p["pred_margin"] > 3 and p["known"]
    assert f.predict("NEW", worst, 1, model.Params())["known"] is False


def test_predict_day_uses_only_earlier_games():
    games, _, _ = _league(days=40)
    day = pd.Timestamp("2025-11-30")
    base = model.predict_day(games, day, model.Params())
    later = games.copy()
    later.loc[pd.to_datetime(later["game_date"]) >= day, ["home_score", "away_score"]] = [200, 0]  # change the future
    assert np.allclose(model.predict_day(later, day, model.Params())["home_win_prob"], base["home_win_prob"])


def test_backtest_and_metrics():
    games, _, _ = _league(days=60)
    bt = model.backtest(games, [2026], model.Params())
    m = model.metrics(bt)
    assert m["n"] > 200 and 0.5 < m["accuracy"] <= 1 and m["log_loss"] < 0.69


# ---------------------------------------------------------------- daily cycle
from datetime import UTC, datetime

from nba_edge.db import get_connection
from nba_edge.leagues import daily


def _history(db, days=40):
    games, _, _ = _league(days=days)
    rows = games.assign(tipoff_utc=games["game_date"] + "T23:00Z", home_name=games["home_id"] + " U",
                        away_name=games["away_id"] + " U", home_abbr=games["home_id"], away_abbr=games["away_id"],
                        odds_provider=None).to_dict("records")
    store.upsert_games(rows, db)
    return games


def _upcoming(gid, home, away, day="2025-12-13", tip="2025-12-13T23:00Z", status="scheduled", hs=None, as_=None):
    return {"league": "ncaab", "game_id": gid, "season": 2026, "game_date": day, "tipoff_utc": tip, "home_id": home,
            "home_name": home, "home_abbr": home, "away_id": away, "away_name": away, "away_abbr": away, "neutral": 0,
            "status": status, "home_score": hs, "away_score": as_, "spread_home": -6.5, "total_line": 150.5,
            "ml_home": 1.4, "ml_away": 3.1, "odds_provider": "DraftKings"}


NOW = datetime(2025, 12, 13, 15, 0, tzinfo=UTC)


def test_predict_once_with_odds_and_horizon(db_path):
    _history(db_path)
    store.upsert_games([_upcoming("U1", "T11", "T0"), _upcoming("U2", "T1", "T2", "2025-12-16", "2025-12-16T23:00Z")],
                       db_path)
    assert daily.predict("ncaab", db_path, NOW) == 1            # U2 is beyond the 36 h horizon
    assert daily.predict("ncaab", db_path, NOW) == 0            # never predicted twice
    (p,) = daily.load_predictions("ncaab", db_path).to_dict("records")
    assert p["game_id"] == "U1" and p["home_win_prob"] > 0.7 and p["spread_home"] == -6.5 and p["ml_home"] == 1.4
    assert p["model_version"] == "ncaab-ratings-v1" and p["home_games"] > 0
    import sqlite3
    with pytest.raises(sqlite3.DatabaseError), get_connection(db_path) as conn:
        conn.execute("UPDATE league_predictions SET home_win_prob = 0.1")
    with pytest.raises(sqlite3.DatabaseError), get_connection(db_path) as conn:
        conn.execute("DELETE FROM league_predictions")


def test_settle_once(db_path):
    _history(db_path)
    store.upsert_games([_upcoming("U1", "T11", "T0")], db_path)
    daily.predict("ncaab", db_path, NOW)
    assert daily.settle("ncaab", db_path, NOW) == 0             # not final yet
    store.upsert_games([_upcoming("U1", "T11", "T0", status="final", hs=81, as_=70)], db_path)
    assert daily.settle("ncaab", db_path, NOW) == 1
    (p,) = daily.load_predictions("ncaab", db_path).to_dict("records")
    assert (p["home_score"], p["away_score"], p["correct"]) == (81, 70, 1) and p["settled_at"]
    assert daily.settle("ncaab", db_path, NOW) == 0


def test_cycle_backfills_when_empty_and_enabled_leagues(db_path, monkeypatch):
    calls = []

    def fake_fetch(league, start, end):
        calls.append((start, end))
        return []
    monkeypatch.setattr(daily, "MIN_HISTORY", 10)
    out = daily.cycle("ncaab", db_path, NOW, fetch=fake_fetch)
    assert calls[0] == (date(2024, 11, 1), date(2025, 12, 13))   # previous + current season
    assert calls[1] == (date(2025, 12, 12), date(2025, 12, 18))  # refresh yesterday..+5 days (ET)
    assert out == {"backfilled": 0, "refreshed": 0, "stats": 0, "settled": 0, "predicted": 0, "halftime": 0}
    _history(db_path)
    calls.clear()
    daily.cycle("ncaab", db_path, NOW, fetch=fake_fetch)
    assert len(calls) == 1                                        # history present: no backfill
    monkeypatch.delenv("NBA_EDGE_LEAGUES", raising=False)
    assert daily.enabled_leagues() == list(LEAGUES)
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "")
    assert daily.enabled_leagues() == []
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "ncaab, nope")
    assert daily.enabled_leagues() == ["ncaab"]


def test_picks_message_and_results_line(db_path, monkeypatch):
    from nba_edge.leagues import messages, playable
    monkeypatch.setattr(playable, "LEAGUES", ())        # as for the other leagues; college: test_college_over_under.py
    _history(db_path)
    store.upsert_games([_upcoming("U1", "T11", "T0"), _upcoming("U2", "T1", "T10", tip="2025-12-13T20:00Z")], db_path)
    daily.predict("ncaab", db_path, NOW)
    title, body = messages.picks_message("ncaab", db_path, NOW, top=1)
    assert title == "NCAAB: 2 game(s) today, 2 with odds (tracking)"
    games, ou = body.split("\n\n**🎯 Over / Under**\n")
    assert games.count("**") == 2 and "…and 1 more in the app." in games and "Tracking mode" in body
    assert ("** Sat 23:00 - " in games or "** Sat 20:00 - " in games) and "Times are Ghana time." in body
    assert ou.startswith("**T") and ("Over" in ou or "Under" in ou)                 # separate over/under section
    assert messages.picks_message("ncaab", db_path, datetime(2025, 12, 14, 12, 0, tzinfo=UTC)) is None  # tipped
    assert messages.results_line("ncaab", db_path, date(2025, 12, 13)) is None                          # unsettled
    store.upsert_games([_upcoming("U1", "T11", "T0", status="final", hs=80, as_=60),
                        _upcoming("U2", "T1", "T10", tip="2025-12-13T20:00Z", status="final", hs=60, as_=90)], db_path)
    daily.settle("ncaab", db_path, NOW)
    line = messages.results_line("ncaab", db_path, date(2025, 12, 13))
    # picks: T11 at home @ 1.4 (won, +0.4u) and T10 away @ 3.1 (won, +2.1u); prices never moved, so no CLV
    assert line == ("_NCAAB picks yesterday 2-0 (100%) · to date 2-0 (100%) · flat +2.5u (ROI +125.0%) · "
                    "beat close 0/2 · O/U 1-1 (tracking)._")


def test_pipeline_runs_league_cycle_and_sends_picks(db_path, monkeypatch):
    from nba_edge import scheduler_job
    from nba_edge.cloud import job as J
    from nba_edge.cloud import notify, storage
    from nba_edge.leagues import messages
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "ncaab")
    monkeypatch.setenv("NBA_EDGE_NTFY_TOPIC", "t")
    cycles, sent = [], []
    monkeypatch.setattr(storage, "pull", lambda *a, **k: {})
    monkeypatch.setattr(storage, "push", lambda *a, **k: {})
    monkeypatch.setattr(scheduler_job, "main", lambda argv: 0)
    monkeypatch.setattr(daily, "cycle", lambda league, *a, **k: cycles.append(league) or {})
    monkeypatch.setattr(notify, "send", lambda title, msg, **k: sent.append(title) or True)
    monkeypatch.setattr(notify, "predictions_message", lambda *a, **k: None)
    monkeypatch.setattr(messages, "picks_message", lambda league, *a, **k: (f"{league} picks", "x"))
    assert J.main(["run"]) == 0 and cycles == ["ncaab"] and sent == ["ncaab picks"]
    sent.clear()
    assert J.main(["cycle"]) == 0 and cycles == ["ncaab", "ncaab"] and sent == []   # picks only after the daily run
    monkeypatch.setattr(daily, "cycle", lambda *a, **k: (_ for _ in ()).throw(RuntimeError("espn down")))
    assert J.main(["cycle"]) == 0                                                  # never fails the NBA pipeline


def test_poisson_win_prob_for_hockey():
    p = model.Params(dist="poisson", ot_home=0.5)
    even = model.win_prob(3.0, 3.0, p)
    assert even == pytest.approx(0.5, abs=1e-9)                       # symmetric, ties split evenly
    assert model.win_prob(3.4, 2.6, p) > 0.6 and model.win_prob(2.6, 3.4, p) < 0.4
    assert model.win_prob(3.0, 3.0, model.Params(dist="poisson", ot_home=0.6)) > even   # OT edge to home
    # the regulation-tie share is substantial in hockey (~20%), unlike basketball
    from scipy.stats import skellam
    assert 0.15 < skellam.pmf(0, 3.0, 3.0) < 0.3
    assert model.params_for("nope") == model.Params() and model.params_for("ncaab").dist == "normal"



# ---------------------------------------------------------------- hockey (NHL v2: shots + goalies)
def _hockey(db, days=60):
    """Synthetic NHL league: team shot strength, one goalie per team (G-T0 is a hot goalie)."""
    rng = np.random.default_rng(1)
    teams = [f"T{i}" for i in range(8)]
    shots_for = {t: 26 + 1.2 * i for i, t in enumerate(teams)}
    sv = {t: (0.935 if t == "T0" else 0.905) for t in teams}
    games, stats = [], []
    for d in range(days):
        day = (date(2025, 10, 7) + timedelta(days=d)).isoformat()
        order = rng.permutation(teams)
        for j in range(0, 8, 2):
            h, a = order[j], order[j + 1]
            hs, as_ = rng.poisson(shots_for[h] + 1.5), rng.poisson(shots_for[a])
            hg, ag = rng.binomial(hs, 1 - sv[a]), rng.binomial(as_, 1 - sv[h])
            if hg == ag:
                hg += 1
            gid = f"{d}-{j}"
            games.append({"league": "nhl", "game_id": gid, "season": 2026, "game_date": day,
                          "tipoff_utc": day + "T23:00Z", "home_id": h, "home_name": h, "home_abbr": h, "away_id": a,
                          "away_name": a, "away_abbr": a, "neutral": 0, "status": "final", "home_score": hg,
                          "away_score": ag, "spread_home": None, "total_line": None, "ml_home": None,
                          "ml_away": None, "odds_provider": None})
            stats.append({"game_id": gid, "home_shots": hs, "away_shots": as_, "home_so": 0, "away_so": 0,
                          "home_goalie_id": f"G-{h}", "home_goalie": h, "home_goalie_sa": as_,
                          "home_goalie_ga": ag, "away_goalie_id": f"G-{a}", "away_goalie": a,
                          "away_goalie_sa": hs, "away_goalie_ga": hg})
    store.upsert_games(games, db)
    store.upsert_stats("nhl", stats, db)


def test_hockey_model_uses_shots_and_goalies(db_path):
    from nba_edge.leagues import hockey
    _hockey(db_path)
    g = hockey.prepare(store.load_games("nhl", db_path), store.load_stats("nhl", db_path))
    f = hockey.fit(g, pd.Timestamp("2025-12-10"), 2026, hockey.HockeyParams(goalie_k=200))
    assert f.sv["G-T0"] > f.sv["G-T5"]                                        # hot goalie recognised
    strong = f.predict("T7", "T1", 0, "G-T7", "G-T1")
    assert strong["home_win_prob"] > 0.55 and 4 < strong["pred_total"] < 8
    hot = f.predict("T7", "T0", 0, "G-T7", "G-T0")["pred_home_pts"]
    cold = f.predict("T7", "T0", 0, "G-T7", "G-T5")["pred_home_pts"]
    assert hot < cold                                                          # better goalie, fewer goals
    assert hockey.usual_goalie(g, "T3", pd.Timestamp("2025-12-10")) == "G-T3"


def test_shootout_goal_removed_for_fitting():
    from nba_edge.leagues import hockey
    games = pd.DataFrame([{"game_id": "1", "game_date": "2025-10-10", "home_score": 4, "away_score": 3}])
    stats = pd.DataFrame([{"game_id": "1", "home_so": 2, "away_so": 1}])
    g = hockey.prepare(games, stats)
    assert (g["home_goals"].iloc[0], g["away_goals"].iloc[0]) == (3, 3)      # tied after overtime


def test_hockey_daily_probables_stats_and_prediction(db_path, monkeypatch):
    from nba_edge.leagues import hockey  # noqa: F401
    _hockey(db_path)
    upcoming = {"league": "nhl", "game_id": "N1", "season": 2026, "game_date": "2025-12-13",
                "tipoff_utc": "2025-12-13T23:00Z", "home_id": "T7", "home_name": "T7", "home_abbr": "T7",
                "away_id": "T1", "away_name": "T1", "away_abbr": "T1", "neutral": 0, "status": "scheduled",
                "home_score": None, "away_score": None, "spread_home": -1.5, "total_line": 6.5, "ml_home": 1.6,
                "ml_away": 2.4, "odds_provider": "DraftKings", "home_goalie_id": "G-T7", "home_goalie": "T7",
                "away_goalie_id": "G-T1", "away_goalie": "T1"}
    daily.refresh("nhl", db_path, NOW, fetch=lambda league, a, b: [upcoming])
    pb = read_sql_helper(db_path, "SELECT * FROM league_probables")
    assert pb["away_goalie_id"].tolist() == ["G-T1"]
    assert daily.predict("nhl", db_path, NOW) == 1
    (p,) = daily.load_predictions("nhl", db_path).to_dict("records")
    assert p["model_version"] == "nhl-ratings-v1" and p["home_win_prob"] > 0.5 and 4 < p["pred_total"] < 8
    # summaries: only missing finals, capped per run
    store.upsert_games([upcoming | {"game_id": "N2", "status": "final", "home_score": 3, "away_score": 2}], db_path)
    calls = []
    fake = {"boxscore": {}, "header": {}}
    n = daily.fetch_stats("nhl", db_path, limit=5, summary=lambda lg, gid: calls.append(gid) or fake)
    assert calls == ["N2"] and n == 0                                          # unparsable payload: skipped
    assert daily.fetch_stats("ncaab", db_path) == 0                            # basketball: no summaries


def read_sql_helper(db, q):
    from nba_edge.db import read_sql
    return read_sql(q, path=db)



def test_odds_freeze_at_tipoff_and_clv_roi(db_path):
    from nba_edge.leagues import performance
    _history(db_path)
    store.upsert_games([_upcoming("C1", "T11", "T0") | {"ml_home": 1.50, "ml_away": 2.70}], db_path)
    daily.predict("ncaab", db_path, NOW)                                       # saved at 1.50
    store.upsert_games([_upcoming("C1", "T11", "T0") | {"ml_home": 1.40, "ml_away": 3.00}], db_path)   # closes 1.40
    store.upsert_games([_upcoming("C1", "T11", "T0", status="live") | {"ml_home": 1.05, "ml_away": 9.0}],
                       db_path)                                               # in-game odds: ignored
    store.upsert_games([_upcoming("C1", "T11", "T0", status="final", hs=80, as_=70) | {"ml_home": None}], db_path)
    g = store.load_games("ncaab", db_path)
    assert g.loc[g["game_id"] == "C1", "ml_home"].iloc[0] == 1.40
    daily.settle("ncaab", db_path, NOW)
    s = performance.summary("ncaab", db_path)
    assert s["bets"] == 1 and s["wins"] == 1 and s["profit"] == pytest.approx(0.5) and s["roi_pct"] == pytest.approx(50)
    assert s["clv_bets"] == 1 and s["avg_clv_pct"] == pytest.approx((1.5 / 1.4 - 1) * 100) and s["beat_close_rate"] == 1



def test_missing_stats_newest_first(db_path):
    for gid, day in (("A", "2025-10-08"), ("B", "2025-11-20"), ("C", "2025-10-20")):
        store.upsert_games([{"league": "nhl", "game_id": gid, "season": 2026, "game_date": day, "home_id": "H",
                             "away_id": "V", "neutral": 0, "status": "final", "home_score": 3, "away_score": 2}],
                           db_path)
    assert store.missing_stats("nhl", db_path, limit=2) == ["B", "C"]


def test_refresh_catches_up_days_the_pipeline_missed(db_path):
    """Results of days with no pipeline run (Dec 2026: no Actions minutes for 2.5 days) are fetched again."""
    store.upsert_games([_upcoming("M1", "T1", "T2", "2025-12-09", "2025-12-09T23:00Z"),
                        _upcoming("M2", "T3", "T4", "2025-12-10", "2025-12-10T23:00Z"),
                        _upcoming("F1", "T5", "T6", "2025-12-10", "2025-12-10T20:00Z", status="final", hs=70, as_=60),
                        _upcoming("OLD", "T7", "T8", "2025-11-01", "2025-11-01T23:00Z")], db_path)  # past the window
    calls = []

    def fake_fetch(league, start, end):
        calls.append((start, end))
        if start == date(2025, 12, 9):
            return [_upcoming("M1", "T1", "T2", "2025-12-09", "2025-12-09T23:00Z", status="final", hs=75, as_=72)]
        return []

    daily.refresh("ncaab", db_path, NOW, fetch=fake_fetch)
    assert calls == [(date(2025, 12, 9), date(2025, 12, 9)), (date(2025, 12, 10), date(2025, 12, 10)),
                     (date(2025, 12, 12), date(2025, 12, 18))]
    games = store.load_games("ncaab", db_path).set_index("game_id")
    assert games.loc["M1", "status"] == "final" and games.loc["M1", "home_score"] == 75
    calls.clear()
    daily.refresh("ncaab", db_path, NOW, fetch=fake_fetch)
    assert calls[0] == (date(2025, 12, 10), date(2025, 12, 10)) and len(calls) == 2   # Dec 9 is settled now
