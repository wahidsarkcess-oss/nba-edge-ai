"""Soccer goals screener (nba_edge.leagues.goals), soccer refresh gate and half-time collection."""

import sqlite3
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge.db import read_sql
from nba_edge.leagues import daily, goals, store

START = datetime(2026, 8, 1, 15, 0, tzinfo=UTC)


def _game(i, home, away, hs, as_, status="final", day_offset=None):
    t = START + timedelta(days=day_offset if day_offset is not None else 3 * i)
    return {"league": "epl", "game_id": f"g{i}", "season": 2027, "game_date": t.date().isoformat(),
            "tipoff_utc": t.strftime("%Y-%m-%dT%H:%MZ"), "home_id": home, "home_name": home, "home_abbr": home,
            "away_id": away, "away_name": away, "away_abbr": away, "neutral": 0, "status": status,
            "home_score": hs if status == "final" else None, "away_score": as_ if status == "final" else None}


@pytest.fixture
def league(db_path):
    # A and B always play 3-2 (high scoring); C and D always 0-0. Then an upcoming A v B and C v D.
    rows, i = [], 0
    for _ in range(12):
        rows.append(_game(i, "A", "B", 3, 2)); i += 1
        rows.append(_game(i, "C", "D", 0, 0)); i += 1
    rows.append(_game(i, "A", "B", None, None, "scheduled", day_offset=3 * i)); i += 1
    rows.append(_game(i, "C", "D", None, None, "scheduled", day_offset=3 * (i - 1)))   # same day
    store.upsert_games(rows, db_path)
    return db_path


def test_indicators_use_only_earlier_matches_and_count_screens(league):
    df = goals.screen_league("epl", league)
    up = df[df["status"] == "scheduled"].set_index("home_id")
    ab, cd = up.loc["A"], up.loc["C"]
    assert ab["home_rate"] == 3 and ab["away_rate"] == 2 and ab["combined"] == 5
    assert ab["o15_freq"] == 1 and ab["btts_freq"] == 1 and ab["passes"] == 6 and ab["form_games"] == 10
    assert cd["passes"] == 0 and cd["combined"] == 0
    # fewer than 60 league games in the window -> pooled rates + screen adjustment
    assert ab["p_o15"] == pytest.approx(goals.POOLED["o15"] + goals.LIFTS["o15"][6])
    assert cd["p_u35"] == pytest.approx(goals.POOLED["u35"] + goals.LIFTS["u35"][0])
    assert ab["best"] == "o15" and cd["best"] == "u35"
    assert "Passes 6/6 screens" in goals.reason(ab.to_dict())


def test_early_matches_have_no_screen_and_results_are_graded(league):
    df = goals.screen_league("epl", league).set_index("game_id")
    assert pd.isna(df.loc["g0", "passes"])                       # no earlier games
    assert df.loc["g22", "hit_o25"] == 1 and df.loc["g23", "hit_u35"] == 1 and df.loc["g23", "hit_btts"] == 0
    assert pd.isna(df.loc["g22", "hit_h1o05"])                   # no half-time score stored
    rec = goals.track_record(df.reset_index())
    assert set(rec["market"]) <= set(goals.MARKETS.values()) and rec["selections"].sum() > 0


def test_first_half_grading_uses_stored_half_time(league):
    with sqlite3.connect(league) as con:
        con.execute("INSERT INTO league_halftime VALUES ('epl', 'g22', 1, 0, '2026-12-01T00:00:00+00:00')")
    df = goals.screen_league("epl", league).set_index("game_id")
    assert df.loc["g22", "hit_h1o05"] == 1


def test_goals_message_lists_six_of_six_fixtures(league):
    df = goals.screen_league("epl", league)
    now = df.loc[df["status"] == "scheduled", "t"].min() - timedelta(hours=2)
    title, body = goals.goals_message(df, now=now)
    assert title.startswith("Goals: today's top pick · ") and "⚽" not in title   # ntfy's soccer tag adds the ball
    assert body.startswith("The match most likely to hit its goals pick") and "out of 2 checked" in body and "C v D" not in body
    block = body.split("\n\n")[1].split("  \n")                                  # one block per match, hard breaks
    assert block[0] == "**1. A v B**" and block[1].endswith("· England - Premier League")
    assert block[2].startswith("👉 **2 or more goals** · ") and block[2].endswith("% likely")
    assert "risk (6/6 checks passed)" in block[3]
    assert "Over 1.5" not in body and "pred " not in body                           # no shorthand


def test_soccer_refresh_gate_and_force(db_path, monkeypatch):
    calls = []
    monkeypatch.setattr(daily, "ensure_history", lambda *a, **k: calls.append(1) or 0)
    for f in ("refresh", "fetch_stats", "settle", "predict", "fetch_halftime"):
        monkeypatch.setattr(daily, f, lambda *a, **k: 0)
    now = datetime(2026, 12, 3, 12, 0, tzinfo=UTC)
    assert "backfilled" in daily.cycle("bundesliga", db_path, now)
    assert "skipped" in daily.cycle("bundesliga", db_path, now + timedelta(hours=2))
    assert "backfilled" in daily.cycle("bundesliga", db_path, now + timedelta(hours=7))
    assert "backfilled" in daily.cycle("bundesliga", db_path, now + timedelta(hours=8), force=True)
    assert "backfilled" in daily.cycle("nhl", db_path, now) and "backfilled" in daily.cycle("nhl", db_path, now)
    assert len(calls) == 5


def test_fetch_halftime_stores_scores(league):
    summary = {"header": {"competitions": [{"competitors": [
        {"homeAway": "home", "linescores": [{"displayValue": "2"}, {"displayValue": "1"}]},
        {"homeAway": "away", "linescores": [{"displayValue": "0"}, {"displayValue": "2"}]}]}]}}
    n = daily.fetch_halftime("epl", league, limit=5, summary=lambda lg, gid: summary)
    assert n == 5
    ht = read_sql("SELECT home_ht, away_ht FROM league_halftime", path=league)
    assert ht.iloc[0].tolist() == [2.0, 0.0]
    assert daily.fetch_halftime("nhl", league) == 0


def test_enabled_leagues_all(monkeypatch):
    from nba_edge.leagues import LEAGUES
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "all")
    assert daily.enabled_leagues() == list(LEAGUES) and len(LEAGUES) >= 31


def test_refresh_lookahead(db_path):
    seen = []
    fake = lambda lg, a, b: seen.append((lg, a, b)) or []   # noqa: E731
    now = datetime(2026, 12, 3, 17, 0, tzinfo=UTC)
    daily.refresh("europa", db_path, now, fetch=fake)
    daily.refresh("nhl", db_path, now, fetch=fake)
    assert [(b - a).days for _, a, b in seen] == [6, 6]   # every league: yesterday..+5 days


def test_top_picks_rank_and_filter(league):
    df = goals.screen_league("epl", league)
    day = df.loc[df["status"] == "scheduled", "t"].min().tz_convert("America/New_York").date()
    top = goals.top_picks(df, [day])
    assert top["home_id"].tolist() == ["A"]                 # C v D fails the 5-of-6 screen minimum
    assert goals.top_picks(df, [day], min_passes=0)["home_id"].tolist()[0] in {"A", "C"}
    rec = goals.top_record(df)
    assert {"day", "selections", "hits", "hit_rate", "avg_estimate"} <= set(rec.columns)
    assert (rec["selections"] <= goals.TOP_N).all() and rec["hits"].le(rec["selections"]).all()


def test_total_prices_parsed():
    from nba_edge.leagues import espn
    ev = {"id": "1", "date": "2026-12-05T15:00Z", "competitions": [{
        "status": {"type": {"name": "STATUS_SCHEDULED"}},
        "competitors": [{"homeAway": "home", "team": {"id": "1", "abbreviation": "H"}},
                        {"homeAway": "away", "team": {"id": "2", "abbreviation": "A"}}],
        "odds": [{"provider": {"name": "DraftKings"}, "overUnder": 3.5,
                  "total": {"over": {"close": {"line": "o3.5", "odds": "+120"}},
                            "under": {"close": {"line": "u3.5", "odds": "-150"}}}}]}]}
    r = espn.parse_event("epl", ev)
    assert (r["total_line"], r["total_over"], r["total_under"]) == (3.5, 2.2, 1.6667)


def test_market_check_novig_flags_and_grading(league, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_GOALS_MODEL_WEIGHT", "1")   # the screener's own estimate, unshrunk
    with sqlite3.connect(league) as con:   # price the upcoming A v B at 2.5: over 2.10 / under 1.75
        con.execute("UPDATE league_games SET total_line=2.5, total_over=2.10, total_under=1.75 WHERE status='scheduled' "
                    "AND home_id='A'")
    df = goals.screen_league("epl", league)
    r = df[(df["status"] == "scheduled") & (df["home_id"] == "A")].iloc[0]
    io, iu = 1 / 2.10, 1 / 1.75
    assert r["mkt_over"] == pytest.approx(io / (io + iu)) and r["est_over"] == pytest.approx(r["p_o25"])
    assert r["value_side"] == "over" and r["value"] and r["value_ev"] == pytest.approx(r["est_over"] * 2.10 - 1)
    now = r["t"] - timedelta(hours=5)
    assert goals.record_flags("epl", league, now) == 1 and goals.record_flags("epl", league, now) == 0  # once
    with sqlite3.connect(league) as con:   # price moves to 1.95, then the game ends 2-2
        con.execute("UPDATE league_games SET total_over=1.95, status='final', home_score=2, away_score=2 "
                    "WHERE home_id='A' AND status='scheduled'")
    vr = goals.value_record(league).iloc[0]
    assert vr["won"] == 1 and vr["profit"] == pytest.approx(1.10)
    assert vr["clv_pct"] == pytest.approx((2.10 / 1.95 - 1) * 100)


def test_goals_message_shows_predicted_goals(league):
    df = goals.screen_league("epl", league)
    up = df[(df["status"] == "scheduled") & (df["home_id"] == "A")].iloc[0]
    with sqlite3.connect(league) as con:
        con.execute("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, home_id, "
                    "away_id, home_abbr, away_abbr, home_win_prob, draw_prob, pred_home_pts, pred_away_pts) VALUES "
                    "('epl', ?, '2026-10-01T00:00:00+00:00', 'epl-goals-v1', '2026-10-12', 'A', 'B', 'A', 'B', 0.5, "
                    "0.25, 2.14, 1.38)", (up["game_id"],))
    _, body = goals.goals_message(df, now=up["t"] - timedelta(hours=2), db_path=league)
    assert "· expected score 2–1" in body                 # 2.14 - 1.38 expected goals


def test_other_markets_estimates_hits_and_model_double_chance(league):
    df = goals.screen_league("epl", league).set_index("game_id")
    assert df.loc["g23", "hit_o05"] == 0 and df.loc["g23", "hit_u45"] == 1 and df.loc["g23", "hit_dc1x"] == 1  # 0-0
    assert df.loc["g22", "hit_dc12"] == 1 and df.loc["g22", "hit_dcx2"] == 0                                    # 3-2
    up = df[df["status"] == "scheduled"]
    assert (up["dc_source"] == "league rate").all()       # no predictions yet -> pooled/league rates
    assert up["p_o05"].iloc[0] == pytest.approx(goals.POOLED_EXTRA["o05"])
    gid = up[up["home_id"] == "A"].index[0]
    with sqlite3.connect(league) as con:
        con.execute("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, home_id, "
                    "away_id, home_abbr, away_abbr, home_win_prob, draw_prob) VALUES ('epl', ?, '2026-10-01T00:00:00+00:00',"
                    " 'epl-goals-v1', '2026-10-12', 'A', 'B', 'A', 'B', 0.6, 0.25)", (gid,))
    r = goals.screen_league("epl", league).set_index("game_id").loc[gid]
    assert r["dc_source"] == "model" and r["p_dc1x"] == pytest.approx(0.85) and r["p_dcx2"] == pytest.approx(0.40)
    cal = goals.market_calibration(goals.screen_league("epl", league))
    assert set(goals.EXTRA.values()) <= set(cal["market"])


def test_morning_briefing_soccer(league, monkeypatch):
    from nba_edge.cloud import notify
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "epl")
    df = goals.screen_league("epl", league)
    monkeypatch.setattr(goals, "screen", lambda *a, **k: df)
    # the morning after A v B (3-2, passes 6/6): yesterday's top pick came in
    morning = START + timedelta(days=67, hours=-2)                              # 9 AM ET, day after game g22
    title, body = notify.morning_message(league, now=morning)
    assert title.startswith("Morning briefing · ") and "NBA" not in title       # no NBA games: no NBA count
    assert "⚽ **Goals top picks: 1 of 1 came in** (we expected " in body
    # match day: A v B is today's most likely pick, C v D (0/6 checks) is not listed
    up = df[(df["status"] == "scheduled") & (df["home_id"] == "A")].iloc[0]
    _, body = notify.morning_message(league, now=up["t"] - timedelta(hours=2))
    assert "**Today's most likely pick**" in body and "1. ⚽ **2 or more goals** · " in body
    assert "A v B · Mon 15:00 Ghana time" in body and "C v D" not in body


def test_estimate_is_pulled_toward_the_market(league, monkeypatch):
    with sqlite3.connect(league) as con:
        con.execute("UPDATE league_games SET total_line=2.5, total_over=2.10, total_under=1.75 WHERE status='scheduled' "
                    "AND home_id='A'")
    monkeypatch.delenv("NBA_EDGE_GOALS_MODEL_WEIGHT", raising=False)
    df = goals.screen_league("epl", league)
    r = df[(df["status"] == "scheduled") & (df["home_id"] == "A")].iloc[0]
    w = goals.MODEL_WEIGHT_DEFAULT
    assert r["est_over_raw"] == pytest.approx(r["p_o25"])
    assert r["est_over"] == pytest.approx(r["mkt_over"] + w * (r["p_o25"] - r["mkt_over"]))
    assert abs(r["est_over"] - r["mkt_over"]) <= abs(r["p_o25"] - r["mkt_over"])
    monkeypatch.setenv("NBA_EDGE_GOALS_MODEL_WEIGHT", "0")
    r0 = goals.screen_league("epl", league)
    r0 = r0[(r0["status"] == "scheduled") & (r0["home_id"] == "A")].iloc[0]
    assert r0["est_over"] == pytest.approx(r0["mkt_over"]) and not r0["value"]
    monkeypatch.setenv("NBA_EDGE_GOALS_MODEL_WEIGHT", "oops")
    assert goals.model_weight() == w
