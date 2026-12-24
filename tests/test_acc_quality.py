"""Accumulator leg checks (upgrade part 5): advisory only, sport-specific, nothing changed."""

import numpy as np
import pandas as pd
import pytest

from nba_edge import acc_quality as Q

NOW = pd.Timestamp("2030-01-01T12:00:00Z")
T = pd.Timestamp("2030-01-01T20:00:00Z")


def _leg(key, sport="Soccer", side="o25", prob=0.8, price=None, match="Arsenal vs Chelsea", t=T, source="model"):
    lg, gid, _ = key.split(":")
    return {"key": key, "match_key": f"{lg}:{gid}", "sport": sport, "competition": lg, "match": match, "t": t,
            "market": f"{side} pick", "side": side, "prob": prob, "price": price, "source": source}


def _facts(**k):
    base = {"fixture_found": True, "fixture_status": "scheduled", "fixture_tipoff": T, "fixture_teams": None,
            "prediction_found": True, "prediction_at": NOW - pd.Timedelta(hours=2), "prediction_settled": False,
            "odds_at": NOW - pd.Timedelta(hours=1)}
    return base | k


def _check(legs, facts, **k):
    df = pd.DataFrame(legs)
    checked, pairs = Q.check_legs(df, now=NOW, facts=facts, **k)
    return checked.set_index("key"), pairs


def test_a_clean_priced_leg_passes_every_fact_check():
    c, _ = _check([_leg("epl:1:o25", price=1.9)], {"epl:1:o25": _facts()})
    r = c.loc["epl:1:o25"]
    for k in ("fixture", "start_time", "settlement", "prediction_freshness", "odds_freshness", "correlation"):
        assert r[k] == Q.PASS, (k, r[f"{k}_note"])
    assert r["market_availability"] == Q.PASS
    assert r["calibration"] == Q.UNKNOWN          # no record given
    assert r["overall"] == Q.UNKNOWN


@pytest.mark.parametrize("facts,check", [
    ({"fixture_found": False}, "fixture"),
    ({"fixture_status": "postponed"}, "fixture"),
    ({"fixture_status": "final"}, "settlement"),
    ({"prediction_settled": True}, "settlement"),
    ({"prediction_found": False}, "prediction_freshness"),
])
def test_problems_fail(facts, check):
    c, _ = _check([_leg("epl:1:o25", price=1.9)], {"epl:1:o25": _facts(**facts)})
    assert c.loc["epl:1:o25", check] == Q.FAIL and c.loc["epl:1:o25", "overall"] == Q.FAIL


def test_kickoff_passed_fails_and_moved_kickoff_warns():
    c, _ = _check([_leg("epl:1:o25", t=NOW - pd.Timedelta(minutes=5), price=1.9)], {"epl:1:o25": _facts()})
    assert c.loc["epl:1:o25", "start_time"] == Q.FAIL
    c, _ = _check([_leg("epl:1:o25", price=1.9)], {"epl:1:o25": _facts(fixture_tipoff=T + pd.Timedelta(hours=2))})
    assert c.loc["epl:1:o25", "start_time"] == Q.WARN


def test_stale_prediction_and_stale_or_missing_price_warn(monkeypatch):
    c, _ = _check([_leg("epl:1:o25", price=1.9)],
                  {"epl:1:o25": _facts(prediction_at=NOW - pd.Timedelta(hours=60), odds_at=NOW - pd.Timedelta(hours=9))})
    assert c.loc["epl:1:o25", "prediction_freshness"] == Q.WARN
    assert c.loc["epl:1:o25", "odds_freshness"] == Q.WARN
    monkeypatch.setenv("NBA_EDGE_ACC_ODDS_MAX_AGE_HOURS", "12")      # the limit can be set
    c, _ = _check([_leg("epl:1:o25", price=1.9)], {"epl:1:o25": _facts(odds_at=NOW - pd.Timedelta(hours=9))})
    assert c.loc["epl:1:o25", "odds_freshness"] == Q.PASS
    c, _ = _check([_leg("epl:1:o25")], {"epl:1:o25": _facts()})
    assert c.loc["epl:1:o25", "odds_freshness"] == Q.WARN and c.loc["epl:1:o25", "market_availability"] == Q.WARN


def test_missing_settled_time_from_the_database_is_not_settled(db_path):
    """read_sql returns NaN for an empty settled_at; NaN must not count as settled."""
    assert not Q._present({"settled_at": float("nan")}, "settled_at")
    assert not Q._present({"settled_at": None}, "settled_at")
    assert not Q._present(None, "settled_at")
    assert Q._present({"settled_at": "2030-01-01T00:00:00Z"}, "settled_at")


def test_other_sports_are_not_on_the_mixed_sportybet_slip():
    s, note = Q.market_availability_check(_leg("nhl:1:pick", sport="NHL", side="home", price=1.5))
    assert s == Q.WARN and "NBA, college basketball and football only" in note


# ---------------------------------------------------------------- correlation
def test_same_match_football_legs_are_linked_and_nba_moneyline_and_spread_cannot_be():
    grid = np.full((11, 11), 1 / 121)
    legs = [_leg("epl:1:o25"), _leg("epl:1:btts", side="btts")]
    pairs = Q.links(pd.DataFrame(legs), grid_fn=lambda mk: grid)
    assert [p["kind"] for p in pairs] == ["same_match_linked"] and pairs[0]["corr"] is not None
    nba = [_leg("nba:9:pick", sport="NBA", side="pick", match="BOS @ LAL"),
           _leg("nba:9:spread", sport="NBA", side="spread", match="BOS @ LAL")]
    c, pairs = _check(nba, {k["key"]: _facts() for k in nba})
    assert pairs[0]["kind"] == "same_match_unlinked"
    assert (c["correlation"] == Q.FAIL).all()


def test_the_same_team_in_two_matches_is_flagged_not_adjusted():
    legs = [_leg("epl:1:home", side="home", match="Arsenal vs Chelsea"),
            _leg("epl:2:home", side="home", match="Spurs vs Arsenal"),
            _leg("nba:3:pick", sport="NBA", side="pick", match="Arsenal @ LAL")]   # other sport: ignored
    pairs = Q.links(pd.DataFrame(legs))
    assert [(p["kind"], p["a"], p["b"]) for p in pairs] == [("same_team", "epl:1:home", "epl:2:home")]
    c, _ = _check(legs, {k["key"]: _facts() for k in legs})
    assert c.loc["epl:1:home", "correlation"] == Q.WARN and c.loc["nba:3:pick", "correlation"] == Q.PASS
    s = Q.summary(c.reset_index(), pd.DataFrame(legs), {"prob": 0.8 ** 3})
    assert s["correlation_adjustment"] == pytest.approx(1.0)                 # flag only


def test_summary_reports_the_same_match_adjustment():
    legs = pd.DataFrame([_leg("epl:1:o25", prob=0.6), _leg("epl:1:btts", side="btts", prob=0.5)])
    checked, _ = Q.check_legs(legs, now=NOW, facts={k: _facts() for k in legs["key"]})
    s = Q.summary(checked, legs, {"prob": 0.36})
    assert s["independent_prob"] == pytest.approx(0.30) and s["correlation_adjustment"] == pytest.approx(1.2)


# ---------------------------------------------------------------- calibration: one sport at a time
def test_calibration_groups_never_cross_sports():
    assert Q.calibration_group("NBA", "pick", "model") == ("NBA", "winner")
    assert Q.calibration_group("NHL", "pick", "model") == ("NHL", "winner")
    assert Q.calibration_group("Soccer", "o25", "goals screener") == ("Soccer goals", "o25")
    assert Q.calibration_group("Soccer", "home", "model") == ("Soccer model", "1X2")
    assert Q.calibration_group("Soccer", "dc1x", "model") == ("Soccer model", "double chance")
    assert Q.calibration_group("Tennis", "home", "model") == ("Tennis", "winner")
    assert Q.calibration_group("Darts", "x", "model") is None


def _table(sport, kind, p, y):
    return Q.calibration_table(pd.DataFrame({"sport": sport, "kind": kind, "p": p, "y": y,
                                             "game_date": "2029-12-01"}))


def test_an_nba_leg_is_judged_only_by_nba_results():
    rng = np.random.default_rng(1)
    p = np.full(200, 0.9)
    football = _table("Soccer model", "1X2", p, (rng.random(200) < 0.9).astype(float))
    s, note = Q.calibration_check(_leg("nba:1:pick", sport="NBA", side="pick", prob=0.9), football)
    assert s == Q.UNKNOWN and "NBA" in note
    nba_bad = _table("NBA", "winner", p, (rng.random(200) < 0.6).astype(float))
    s, note = Q.calibration_check(_leg("nba:1:pick", sport="NBA", side="pick", prob=0.9), nba_bad)
    assert s == Q.WARN and "won less often than stated" in note


def test_record_adjusted_chance_is_shrunk_and_off_by_default(monkeypatch):
    t = _table("NBA", "winner", np.full(80, 0.9), np.r_[np.ones(48), np.zeros(32)])     # 60% won
    leg = _leg("nba:1:pick", sport="NBA", side="pick", prob=0.9)
    p, n = Q.record_adjusted(leg, t)
    assert n == 80 and p == pytest.approx((48 + 20 * 0.9) / 100)
    assert Q.record_adjusted(_leg("epl:1:o25"), t) == (None, 0)
    cp, used = Q.combined_record_prob(pd.DataFrame([leg, _leg("epl:1:o25", prob=0.5)]), t)
    assert used == 1 and cp == pytest.approx(p * 0.5)
    monkeypatch.delenv("NBA_EDGE_ACC_CALIBRATED_ESTIMATE", raising=False)
    assert Q.calibrated_estimate_on() is False
    monkeypatch.setenv("NBA_EDGE_ACC_CALIBRATED_ESTIMATE", "on")
    assert Q.calibrated_estimate_on() is True


def test_checks_read_real_tables_without_errors(db_path):
    """With an empty database every leg is reported as missing, not crashed."""
    from nba_edge.db import init_db
    init_db()
    legs = pd.DataFrame([_leg("epl:1:o25"), _leg("nba:2:pick", sport="NBA", side="pick", match="BOS @ LAL")])
    c, _ = Q.check_legs(legs, now=NOW)
    assert (c["fixture"] == Q.FAIL).all()
    assert not Q.table_for_display(c, legs).empty


def test_the_builder_shows_checks_and_still_saves(db_path, monkeypatch):
    """The checks panel is advice: it shows on the Build tab, and the Save button is not disabled by a problem."""
    from pathlib import Path

    import streamlit as st
    from streamlit.testing.v1 import AppTest

    from nba_edge import accumulator as A
    from nba_edge.db import init_db
    init_db()
    t = pd.Timestamp("2030-01-01T20:00:00Z")
    pool = pd.DataFrame([_leg("nhl:1:pick", sport="NHL", side="pick", match="NYR @ BOS", t=t, price=1.5),
                         _leg("nhl:2:pick", sport="NHL", side="pick", match="BOS @ MTL", t=t, price=1.4)])
    monkeypatch.setattr(A, "pool", lambda days=5, **k: pool)
    monkeypatch.setattr(A, "history_check", lambda *a, **k: None)
    monkeypatch.setenv("NBA_EDGE_STORAGE_WRITE_TOKEN", "w")
    st.cache_data.clear()
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_pages" / "accumulator.py"),
                           default_timeout=60)
    at.run()
    at.button(key="acc_add_nhl:1:pick").click().run()
    at.button(key="acc_add_nhl:2:pick").click().run()
    assert not at.exception, at.exception
    labels = [e.label for e in at.expander]
    assert any(lbl.startswith("Leg checks:") for lbl in labels), labels
    save = [b for b in at.button if b.label == "Save accumulator"][0]
    assert not save.disabled
