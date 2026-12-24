"""Sixteen more football leagues, added after a walk-forward check (synthetic data only; no network)."""

from __future__ import annotations

import copy
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from nba_edge.leagues import EUROPE_POOL, LEAGUES, TENNIS, daily, model
from scripts import football_league_backtest as FB

OLD = ["ncaab", "nhl", "nfl", "epl", "laliga", "ucl", "championship", "league_one", "bundesliga", "bundesliga2",
       "serie_a", "serie_b", "ligue1", "ligue2", "laliga2", "eredivisie", "primeira", "scot_prem", "belgium",
       "super_lig", "ghana", "psl", "saudi", "j1", "mls", "brasileirao", "argentina", "liga_mx", "europa",
       "conference", "nations"]
NEW = {"denmark": ("den.1", 7), "norway": ("nor.1", 1), "sweden": ("swe.1", 1), "greece": ("gre.1", 7),
       "russia": ("rus.1", 7), "national_league": ("eng.5", 7), "scot_champ": ("sco.2", 7), "china": ("chn.1", 1),
       "usl": ("usa.usl.1", 1), "colombia": ("col.1", 1), "chile": ("chi.1", 1), "peru": ("per.1", 1),
       "ecuador": ("ecu.1", 1), "paraguay": ("par.1", 1), "bolivia": ("bol.1", 1), "venezuela": ("ven.1", 1)}


def test_the_new_leagues_follow_the_other_football_leagues():
    assert list(LEAGUES) == OLD + list(NEW) + TENNIS       # every existing league kept, in its place
    for key, (code, month) in NEW.items():
        c = LEAGUES[key]
        assert c["espn_path"] == f"soccer/{code}" and c["season_start_month"] == month
        assert c["three_way"] and c["month_queries"] and c["kind"] == "league" and c["refresh_minutes"] == 360
        assert c["backfill_seasons"] == 2 and 250 <= c["min_history"] <= 900
        assert daily.MODEL_VERSION[key] == f"{key}-goals-v1"
        assert model.params_for(key) == model.SOCCER_DEFAULT  # the settings the check used


def test_existing_models_are_untouched():
    assert not set(NEW) & set(EUROPE_POOL)                 # UEFA cup ratings are fitted on the same games as before
    assert EUROPE_POOL == ["epl", "championship", "league_one", "laliga", "laliga2", "bundesliga", "bundesliga2",
                           "serie_a", "serie_b", "ligue1", "ligue2", "eredivisie", "primeira", "scot_prem",
                           "belgium", "super_lig", "ucl", "europa", "conference"]
    for key in ("epl", "laliga", "ucl", "ncaab", "nfl"):
        assert key in model.LEAGUE_PARAMS                  # tuned leagues keep their own settings


def test_the_league_switch_still_limits_the_cloud_job(monkeypatch):
    monkeypatch.delenv("NBA_EDGE_LEAGUES", raising=False)
    assert set(NEW) <= set(daily.enabled_leagues())
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "epl,norway")
    assert daily.enabled_leagues() == ["epl", "norway"]
    monkeypatch.setenv("NBA_EDGE_LEAGUES", "none")
    assert daily.enabled_leagues() == []


# ---------------------------------------------------------------- the check itself, on synthetic seasons

def _seasons(strength: float, seed: int, n_seasons: int = 3, teams: int = 10) -> pd.DataFrame:
    """Double round robin seasons. ``strength`` spreads the teams' attacking rates (0 = all alike)."""
    rng = np.random.default_rng(seed)
    att = 1.3 + strength * np.linspace(-0.8, 0.8, teams)
    rows, gid = [], 0
    for s in range(n_seasons):
        season = 2025 + s
        start = pd.Timestamp(f"{season - 1}-08-01")
        pairs = [(h, a) for h in range(teams) for a in range(teams) if h != a]
        rng.shuffle(pairs)
        for i, (h, a) in enumerate(pairs):
            day = start + pd.Timedelta(days=7 * (i // (teams // 2)))
            hg, ag = rng.poisson(att[h] * 1.1 / att.mean() * 1.3), rng.poisson(att[a] / att.mean() * 1.1)
            gid += 1
            rows.append({"game_id": str(gid), "game_date": day.strftime("%Y-%m-%d"), "season": season,
                         "home_id": f"T{h}", "away_id": f"T{a}", "neutral": 0, "status": "final",
                         "home_score": float(hg), "away_score": float(ag), "spread_home": None,
                         "total_line": None, "ml_home": None, "ml_away": None})
    return pd.DataFrame(rows)


@pytest.fixture
def _leagues():
    before = copy.deepcopy(LEAGUES)
    yield
    LEAGUES.clear()
    LEAGUES.update(before)


def test_a_predictable_league_passes_and_a_random_one_does_not(_leagues):
    strong = FB.check("syn.1", 7, _seasons(1.0, seed=1), min_games=100)
    assert strong["passed"] and len(strong["seasons"]) == 2, strong
    flat = FB.check("syn.2", 7, _seasons(0.0, seed=2), min_games=100)
    assert not flat["passed"], flat


def test_too_few_games_fail_even_when_the_model_wins(_leagues):
    r = FB.check("syn.3", 7, _seasons(1.0, seed=1), min_games=10_000)
    assert not r["passed"] and r["why"].startswith("only ")


def test_no_finished_games_never_pass(_leagues):
    r = FB.check("syn.4", 7, _seasons(1.0, seed=1).assign(status="scheduled"), min_games=1)
    assert r == {"code": "syn.4", "passed": False, "why": "no finished games on ESPN"}


def test_the_check_reads_nothing_but_espn():
    from nba_edge.leagues import espn
    src = Path(FB.__file__).read_text(encoding="utf-8")
    assert "get_connection" not in src and "write_json" not in src and "init_db" not in src
    assert "site.api.espn.com" in espn.BASE
