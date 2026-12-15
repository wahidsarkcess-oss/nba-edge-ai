"""Live matches: in-game chances from the score and clock, live-feed parsing and the half-time experiment."""

from __future__ import annotations

import numpy as np
import pandas as pd
import pytest

from nba_edge import live as L


def test_clock_parsing_and_time_left():
    assert L.clock_seconds("PT05M23.00S") == pytest.approx(323)
    assert L.clock_seconds("5:23") == 323 and L.clock_seconds(42.0) == 42 and L.clock_seconds("") is None
    assert L.nba_share_left(1, 720) == 1.0
    assert L.nba_share_left(3, 360) == pytest.approx((720 + 360) / 2880)
    assert L.nba_share_left(4, 0) == 0.0
    assert L.nba_share_left(5, 300) == pytest.approx(300 / 2880)


def test_nba_chances_move_with_score_and_time():
    start = L.nba_live(4.0, 228, 14.0, 18.0, 0, 0, 1, 720)
    assert start["home_win"] == pytest.approx(0.5 + 0.11, abs=0.01)          # Phi(4/14)
    assert start["exp_total"] == 228
    late_lead = L.nba_live(-6.0, 228, 14.0, 18.0, 100, 92, 4, 60)
    assert late_lead["home_win"] > 0.95                                     # 8 up, a minute left, even as underdog
    behind = L.nba_live(6.0, 228, 14.0, 18.0, 80, 90, 3, 720)
    assert behind["home_win"] < 0.5 and behind["exp_margin"] == pytest.approx(-10 + 6 * 0.5)
    done = L.nba_live(0, 228, 14, 18, 101, 100, 4, 0)
    assert done["home_win"] == 1.0 and done["sd_total_left"] == 0


def test_over_chance():
    assert L.over_chance(230, 10, 230, 100) == pytest.approx(0.5)
    assert L.over_chance(230, 10, 220, 225) == 1.0                         # already over
    assert L.over_chance(219, 0, 220, 219) == 0.0


def test_football_share_and_grid():
    assert L.football_share_left(0) == pytest.approx(1.0)
    assert L.football_share_left(45, 0.57, half=2) == pytest.approx(0.57)
    assert L.football_share_left(48, 0.57, half=1) == pytest.approx(0.57)   # first-half stoppage time
    assert L.football_share_left(95, 0.57, half=2) == 0.0
    g = L.football_grid(1.5, 1.0, 2, 1, 0.3)
    assert g.sum() == pytest.approx(1) and g[:2].sum() == 0 and g[:, :1].sum() == 0
    x = L.football_live(1.5, 1.0, 2, 0, 80, half=2)
    assert x["home"] > 0.9 and x["over_1.5"] == pytest.approx(1.0)
    end = L.football_live(1.5, 1.0, 1, 1, 95, half=2)
    assert end["draw"] == pytest.approx(1.0)


def test_parse_nba_scoreboard_keeps_live_games_only():
    sb = {"scoreboard": {"games": [
        {"gameId": "0022600400", "gameStatus": 2, "gameStatusText": "Q3 5:12", "period": 3,
         "gameClock": "PT05M12.00S", "homeTeam": {"teamId": 1, "teamTricode": "DET", "score": 70},
         "awayTeam": {"teamId": 2, "teamTricode": "BOS", "score": 66}},
        {"gameId": "0022600401", "gameStatus": 1, "homeTeam": {}, "awayTeam": {}}]}}
    t = L.parse_nba_scoreboard(sb)
    assert len(t) == 1 and t.iloc[0]["clock_secs"] == 312 and t.iloc[0]["home_score"] == 70


def _espn_event(state="in", name="STATUS_SECOND_HALF", clock=4020, period=2, hs="1", as_="0"):
    return {"id": "777", "competitions": [{
        "status": {"clock": clock, "period": period, "displayClock": "67'",
                   "type": {"state": state, "name": name}},
        "competitors": [{"homeAway": "home", "score": hs, "team": {"id": "10", "displayName": "Hearts"}},
                        {"homeAway": "away", "score": as_, "team": {"id": "20", "displayName": "Kotoko"}}]}]}


def test_parse_espn_live():
    t = L.parse_espn_live("ghana", {"events": [_espn_event(), _espn_event(state="post"),
                                               _espn_event(name="STATUS_EXTRA_TIME")]})
    assert len(t) == 1
    r = t.iloc[0]
    assert r["minute"] == pytest.approx(67) and r["half"] == 2 and r["home_goals"] == 1 and r["home_id"] == "10"
    ht = L.parse_espn_live("ghana", {"events": [_espn_event(name="STATUS_HALFTIME", clock=2700, period=1)]})
    assert ht.iloc[0]["minute"] == 45 and ht.iloc[0]["half"] == 2


class _Fit:
    def __init__(self):
        self.sd_margin, self.sd_total = 13.0, 17.0

    def known(self, t):
        return t in (1, 2, "10", "20")

    def predict(self, h, a):
        return 115.0, 110.0

    def rates(self, h, a, neutral=0):
        return 1.4, 1.1


def test_tables_handle_unknown_teams():
    nba = pd.DataFrame([{"game_id": "1", "home_team_id": 1, "away_team_id": 2, "home_team": "DET", "away_team": "BOS",
                         "home_score": 50.0, "away_score": 48.0, "period": 2, "clock_secs": 0.0, "status_text": "Half"},
                        {"game_id": "2", "home_team_id": 9, "away_team_id": 2, "home_team": "X", "away_team": "BOS",
                         "home_score": 1.0, "away_score": 1.0, "period": 1, "clock_secs": 700.0, "status_text": "Q1"}])
    t = L.nba_table(nba, _Fit())
    assert t.loc[0, "Home win"] > 0.5 and t.loc[0, "Expected total"] == pytest.approx(98 + 225 * 0.5)
    assert pd.isna(t.loc[1, "Home win"])
    fb = L.parse_espn_live("ghana", {"events": [_espn_event()]})
    f = L.football_table(fb, {"ghana": _Fit()})
    assert f.iloc[0]["Home"] > 0.5 and f.iloc[0]["Score"] == "1-0"
    assert L.football_table(fb, {"ghana": None}).iloc[0]["Home"] is None


def test_in_play_checks_on_an_empty_database(db_path):
    assert L.nba_in_play(db_path) is False and L.leagues_in_play(db_path) == []
    assert L.second_half_share(db_path) == L.SECOND_HALF_SHARE


def test_halftime_score_table_is_smoothed():
    from nba_edge.leagues import live_experiment as X
    tr = pd.DataFrame({"home_ht": [1, 1, 0, 0], "away_ht": [0, 0, 0, 0], "y": [1, 1, 0, 1]})
    te = pd.DataFrame({"home_ht": [1, 5], "away_ht": [0, 0]})
    p = X.score_table(tr, te, "y")
    assert p[0] == pytest.approx((2 + 20 * 0.75) / (2 + 20)) and p[1] == pytest.approx(0.75)   # 5-0 -> 3+ group
    assert np.all((p > 0) & (p < 1))


def test_live_page_shows_both_sports(db_path, monkeypatch):
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from nba_edge import points as P
    from nba_edge.leagues import dixon_coles as DC
    monkeypatch.setattr(L, "nba_in_play", lambda *a, **k: True)
    monkeypatch.setattr(L, "fetch_nba", lambda **k: pd.DataFrame([{
        "game_id": "1", "home_team_id": 1, "away_team_id": 2, "home_team": "DET", "away_team": "BOS",
        "home_score": 50.0, "away_score": 48.0, "period": 2, "clock_secs": 0.0, "status_text": "Half"}]))
    monkeypatch.setattr(P, "fit", lambda *a, **k: _Fit())
    monkeypatch.setattr(L, "leagues_in_play", lambda *a, **k: ["ghana"])
    monkeypatch.setattr(L, "fetch_football", lambda lg, **k: L.parse_espn_live(lg, {"events": [_espn_event()]}))
    monkeypatch.setattr(DC, "fit", lambda *a, **k: _Fit())
    page = Path(__file__).resolve().parent.parent / "app_pages" / "live.py"
    at = AppTest.from_file(str(page), default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    assert len(at.dataframe) == 2
    assert at.dataframe[0].value["Home win"].iloc[0] > 0.5
    at.number_input(key="live_nba_line").set_value(150.0).run()
    assert any("Chance of over 150" in m.label for m in at.metric)

