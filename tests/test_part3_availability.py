"""Part 3: player availability classes, player impact, prediction revisions, football line-ups, lineup validation."""

import json
import sqlite3
from datetime import UTC, datetime, timedelta

import numpy as np
import pandas as pd
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.leagues import lineups as FL
from nba_edge.players import impact
from nba_edge.players import lineups as L
from nba_edge import revisions as R

NOW = datetime(2026, 12, 15, 23, 0, tzinfo=UTC)


def _st(source, cls, hours_ago, raw=None, reason=None):
    ts = pd.Timestamp(NOW - timedelta(hours=hours_ago))
    return {"key": "a b", "name": "A B", "source": source, "raw": raw or cls, "cls": cls, "reason": reason,
            "source_ts": ts, "fetched_at": ts}


# ---------------------------------------------------------------- classification

def test_no_source_means_unknown_never_absent():
    c = L.classify([], NOW)
    assert c["class"] == "unknown" and c["conflict"] is None
    avail = {"players": [{"player_id": 1, "class": "unknown"}, {"player_id": 2, "class": "confirmed_out"},
                         {"player_id": 3, "class": "questionable"}, {"player_id": 4, "class": "probable"}]}
    st = L.statuses_for_model(avail, 10).set_index("player_id")["status"].to_dict()
    assert st == {1: "available", 2: "out", 3: "questionable", 4: "available"}


def test_newest_source_wins_and_official_wins_ties():
    c = L.classify([_st("espn", "questionable", 6), _st("nba_report", "confirmed_out", 1)], NOW)
    assert c["class"] == "confirmed_out" and c["decided_by"] == "nba_report"
    # ESPN newer by more than the tie window -> ESPN decides
    c = L.classify([_st("espn", "confirmed_out", 1), _st("nba_report", "questionable", 5)], NOW)
    assert c["class"] == "confirmed_out" and c["decided_by"] == "espn"
    # equally recent: the official report decides
    c = L.classify([_st("espn", "questionable", 1.1), _st("nba_report", "probable", 1.0)], NOW)
    assert c["class"] == "probable" and c["decided_by"] == "nba_report"
    # a confirmed lineup beats both
    c = L.classify([_st("nba_report", "doubtful", 1), _st("nba_lineups", "confirmed_available", 1)], NOW)
    assert c["class"] == "confirmed_available"


def test_conflicting_sources_are_flagged_not_resolved_by_guess():
    c = L.classify([_st("espn", "confirmed_out", 2, raw="Out"), _st("nba_report", "probable", 2.2)], NOW)
    assert c["conflict"] and "espn says Out" in c["conflict"]
    c = L.classify([_st("espn", "confirmed_out", 2), _st("nba_report", "confirmed_out", 2)], NOW)
    assert c["conflict"] is None


def test_stale_sources_are_marked():
    c = L.classify([_st("espn", "confirmed_out", 80)], NOW)
    assert c["stale"] is True and c["class"] == "confirmed_out"
    assert c["sources"][0]["age_hours"] == 80.0


def test_minutes_restriction_parsed_only_when_stated():
    assert L.minutes_restriction("Injury/Illness - Left Knee; Soreness") is None
    r = L.minutes_restriction("Return to competition: minutes restriction (around 20 minutes)")
    assert r["flag"] and r["minutes"] == 20
    r = L.minutes_restriction("Limited minutes")
    assert r["flag"] and r["minutes"] is None


# ---------------------------------------------------------------- nba.com daily lineups

def _payload(status="Confirmed"):
    return {"games": [{"gameId": "0022600001", "homeTeam": {"teamAbbreviation": "BOS", "players": [
        {"personId": 1, "playerName": "Home Starter", "position": "G", "lineupStatus": status, "rosterStatus": "Active"},
        {"personId": 2, "playerName": "Home Bench", "position": "", "lineupStatus": status, "rosterStatus": "Active"},
        {"personId": 3, "playerName": "Home Inactive", "position": "", "lineupStatus": status, "rosterStatus": "Inactive"},
        {"personId": 4, "lineupStatus": status}]},          # no name: skipped, not filled in
        "awayTeam": {"players": [{"personId": 9, "playerName": "No Team"}]}}, {"homeTeam": {}}]}


def test_parse_nba_lineups():
    rows = L.parse_nba_lineups(_payload(), "2026-12-15T22:00:00+00:00")
    assert [r["player_name"] for r in rows] == ["Home Starter", "Home Bench", "Home Inactive"]
    assert [r["starter"] for r in rows] == [1, 0, 0]
    assert {r["lineup_status"] for r in rows} == {"confirmed"}
    assert L.parse_nba_lineups(_payload("Expected"), "x")[0]["lineup_status"] == "expected"
    assert L.parse_nba_lineups({}, "x") == [] and L.parse_nba_lineups(None, "x") == []


def test_fetch_never_raises():
    def boom(url):
        raise ConnectionError("blocked")
    assert L.fetch_nba_lineups(pd.Timestamp("2026-12-15"), fetch=boom) == []
    assert L.collect(pd.Timestamp("2026-12-15"), fetch=boom)["rows"] == 0


def test_lineup_snapshots_append_only_and_deduplicated(db_path):
    rows = L.parse_nba_lineups(_payload(), "2026-12-15T22:00:00+00:00")
    assert L.store_lineups(rows, db_path) == 3
    assert L.store_lineups(L.parse_nba_lineups(_payload(), "2026-12-15T22:30:00+00:00"), db_path) == 0
    assert len(L.latest_lineup("0022600001", db_path)) == 3
    with get_connection(db_path) as conn, pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE lineup_snapshots SET starter = 1")


def test_team_availability_combines_sources(db_path):
    with get_connection(db_path) as conn:
        conn.execute("INSERT INTO injury_report_files VALUES ('2026-12-15 17:30', 'u', 2, '2026-12-15T22:31:00Z')")
        conn.executemany("INSERT INTO injury_report_entries VALUES (?,?,?,?,?,?,?,?)", [
            ("2026-12-15 17:30", "2026-12-15", "19:30", "NYK@BOS", "BOS", "Inactive, Home", "out", "Injury"),
            ("2026-12-15 17:30", "2026-12-15", "19:30", "NYK@BOS", "BOS", "Bench, Home", "questionable",
             "Return from injury; minutes restriction"),
        ])
    L.store_lineups(L.parse_nba_lineups(_payload(), "2026-12-15T22:50:00+00:00"), db_path)
    roster = pd.DataFrame({"player_id": [1, 2, 3, 5], "player_name": ["Home Starter", "Home Bench", "Home Inactive",
                                                                      "Nobody Mentioned"],
                           "expected_minutes": [34, 22, 18, 16], "expected_value": [20, 9, 6, 5],
                           "rotation": [True, True, True, True]})
    a = L.team_availability("BOS", "2026-12-15", game_id="0022600001", tipoff_utc="2026-12-16T00:30:00Z",
                            roster=roster, db_path=db_path, now=NOW)
    cls = {p["player"]: p["class"] for p in a["players"]}
    assert cls == {"Home Starter": "confirmed_available", "Home Bench": "confirmed_available",
                   "Home Inactive": "confirmed_out", "Nobody Mentioned": "unknown"}
    s = a["summary"]
    assert s["lineup_confirmed"] and s["official_report_fresh"]
    assert s["restricted"][0]["player"] == "Home Bench"
    assert {"nba_report", "nba_lineups"} <= set(s["sources"])
    # the unknown player still counts as playing for the model
    st = L.statuses_for_model(a, 1).set_index("player_id")["status"].to_dict()
    assert st[5] == "available" and st[3] == "out"
    # a changed class changes the fingerprint
    b = L.team_availability("BOS", "2026-12-15", roster=roster, db_path=db_path, now=NOW)
    assert L.fingerprint(a, a) != L.fingerprint(b, b)


def test_unknown_rotation_flagged_only_without_any_fresh_report(db_path):
    roster = pd.DataFrame({"player_id": [5], "player_name": ["Nobody Mentioned"], "expected_minutes": [30.0],
                           "expected_value": [12.0], "rotation": [True]})
    a = L.team_availability("BOS", "2026-12-15", roster=roster, db_path=db_path, now=NOW)
    assert a["summary"]["unknown_rotation_players"] == ["Nobody Mentioned"]
    a = L.team_availability("BOS", "2026-12-15", roster=roster, feed_fresh=True, db_path=db_path, now=NOW)
    assert a["summary"]["unknown_rotation_players"] == []
    assert a["players"][0]["class"] == "unknown"


def test_availability_confidence_downgrade_is_label_only():
    from nba_edge.ml.predict import _availability_confidence
    lineup = {"availability": {"teams": {"home": {"players": [{"player": "X", "rotation": True}],
                                                  "summary": {"conflicts": [{"player": "X", "detail": "d"}],
                                                              "unknown_rotation_players": []}}}}}
    level, why = _availability_confidence("strong", lineup)
    assert level == "moderate" and "sources disagree about X" in why[0]
    assert _availability_confidence("toss-up", lineup)[0] == "toss-up"
    assert _availability_confidence("strong", {"availability": None}) == ("strong", [])


# ---------------------------------------------------------------- player impact

def test_split_game_score_adds_up_to_game_score(player_db):
    from nba_edge.ml.lineup import load_player_rows
    pg = load_player_rows(player_db).head(500)
    s = impact.split_game_score(pg)
    assert np.allclose(s["gs_off"] + s["gs_def"], pg["gs"])


def test_team_impact_is_transparent(player_db):
    from nba_edge.features import load_team_games
    from nba_edge.ml.lineup import expected_lineup, load_player_rows
    tg, pg = load_team_games(player_db), load_player_rows(player_db)
    tid = int(tg["team_id"].iloc[0])
    day = str((pd.to_datetime(tg["game_date"]).max() + pd.Timedelta(days=1)).date())
    lu = expected_lineup(tid, day, player_db, tg=tg, pg=pg)
    imp = impact.team_impact(lu, pg, tid, day)
    assert imp["players"] and imp["replacement_level"] is not None and imp["method"]
    p = imp["players"][0]
    assert p["value_over_replacement"] == pytest.approx((p["value_per_minute"] - imp["replacement_level"])
                                                        * p["expected_minutes"], abs=0.1)
    vor = [x["value_over_replacement"] for x in imp["players"]]
    assert vor == sorted(vor, reverse=True)
    d = impact.depth_summary(lu, {p["player_id"]})
    assert d["value_available_share"] < 1
    bb = impact.back_to_back(tg, tid, day)
    assert set(bb) == {"back_to_back", "rest_days"}


def test_replacement_level_fallback():
    lu = pd.DataFrame({"expected_minutes": [30, 25, 20], "value_per_minute": [0.6, 0.4, 0.2]})
    v, how = impact.replacement_level(lu)
    assert "20th percentile" in how and v == pytest.approx(0.28)


# ---------------------------------------------------------------- revisions

def test_decide_trigger():
    assert R.decide_trigger(None, "a", False) == "scheduled_recheck"
    assert R.decide_trigger(None, "a", True) == "confirmed_lineup"
    assert R.decide_trigger({"fingerprint": "a", "confirmed": False}, "a", False) is None
    assert R.decide_trigger({"fingerprint": "a", "confirmed": False}, "b", True) == "confirmed_lineup"
    assert R.decide_trigger({"fingerprint": "a", "confirmed": True}, "b", True) == "availability_change"


def _saved_game(db, tip):
    with get_connection(db) as conn:
        conn.execute("INSERT INTO fixtures(game_id, game_date, tipoff_utc, home_team_id, away_team_id, status, updated_at) "
                     "VALUES ('0022600009', '2026-12-15', ?, 1, 2, 'scheduled', 'x')", (tip.isoformat(),))
        return int(conn.execute(
            """INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
               home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, details_json)
               VALUES ('0022600009', ?, 'v_test', 'production', '2026-12-15', ?, 1, 2, 'BOS', 'NYK', 0.6, 0.4, '{}')""",
            ((tip - timedelta(days=1)).isoformat(), tip.isoformat())).lastrowid)


def test_revisions_append_only_and_original_untouched(db_path, monkeypatch):
    import nba_edge.features as F
    monkeypatch.setattr(F, "load_team_games", lambda db_path=None: None)
    tip = NOW + timedelta(hours=2)
    pid = _saved_game(db_path, tip)
    state = {"fp": "f1", "confirmed": False, "p": 0.58}

    def fake(home, away, game_date, version=None, db_path=None, tg=None, neutral=False):
        teams = {s: {"players": [], "summary": {"lineup_confirmed": state["confirmed"], "conflicts": [],
                                                "sources": {}}} for s in ("home", "away")}
        return {"version": version, "home_win_prob": state["p"], "pred_home_pts": 110.0, "pred_away_pts": 105.0,
                "confidence_level": "lean", "lineup": {"complete": True, "availability": {"fingerprint": state["fp"],
                                                                                           "teams": teams}}}
    r = R.run_revisions(db_path, NOW, predict=fake)
    assert r["revised"] == 1 and r["games"][0]["trigger"] == "scheduled_recheck"
    assert R.run_revisions(db_path, NOW, predict=fake)["unchanged"] == 1        # nothing changed: no new row
    state.update(fp="f2", confirmed=True, p=0.52)
    r = R.run_revisions(db_path, NOW, predict=fake)
    assert r["games"][0]["trigger"] == "confirmed_lineup" and r["games"][0]["revision"] == 2
    revs = R.revisions(db_path)
    assert revs["revision_no"].tolist() == [1, 2] and revs["home_win_prob"].tolist() == [0.58, 0.52]
    orig = read_sql("SELECT home_win_prob FROM predictions WHERE prediction_id = ?", (pid,), path=db_path)
    assert orig["home_win_prob"].iloc[0] == 0.6
    with get_connection(db_path) as conn, pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE prediction_revisions SET home_win_prob = 0.9")
    with get_connection(db_path) as conn, pytest.raises(sqlite3.DatabaseError):
        conn.execute("DELETE FROM prediction_revisions")
    # games outside the window are not re-predicted
    assert R.run_revisions(db_path, NOW - timedelta(hours=12), predict=fake)["due"] == 0


def test_revision_cap(db_path):
    for i in range(R.MAX_REVISIONS):
        assert R.record_revision(db_path, sport="nba", league="nba", prediction_id=7, game_id="g",
                                 trigger="availability_change", fingerprint=str(i)) == i + 1
    assert R.record_revision(db_path, sport="nba", league="nba", prediction_id=7, game_id="g",
                             trigger="availability_change", fingerprint="x") is None


def test_revisions_kept_on_reset():
    from nba_edge.db.connection import PRESERVED_ON_RESET
    assert {"prediction_revisions", "lineup_snapshots", "availability_records"} <= set(PRESERVED_ON_RESET)


# ---------------------------------------------------------------- football

def _soccer(home_gk="Keeper One", starters=11):
    def team(name, side, gk):
        roster = [{"starter": True, "athlete": {"id": "1", "displayName": gk}, "position": {"abbreviation": "G"}}]
        roster += [{"starter": i < starters - 1, "athlete": {"id": str(i + 2), "displayName": f"{name} P{i}"},
                    "position": {"abbreviation": "F" if i < 3 else "D" if i < 7 else "M"}} for i in range(14)]
        return {"homeAway": side, "team": {"displayName": name}, "formation": "4-3-3", "roster": roster}
    return {"rosters": [team("Home FC", "home", home_gk), team("Away FC", "away", "Away Keeper")],
            "injuries": [{"team": {"displayName": "Home FC"}, "injuries": [
                {"athlete": {"displayName": "Hurt Guy", "position": {"abbreviation": "F"}}, "status": "Out"},
                {"athlete": {"displayName": "Banned Guy"}, "status": "Suspension"},
                {"athlete": {"displayName": "Who Knows"}, "status": "Rumour"}]}]}


def test_parse_soccer_summary_and_store(db_path):
    p = FL.parse_soccer_summary(_soccer(), "epl", "740001", "2026-12-15T14:00:00Z")
    assert len(p["lineups"]) == 30 and sum(r["starter"] for r in p["lineups"]) == 22
    assert {r["formation"] for r in p["lineups"]} == {"4-3-3"}
    assert [(a["player_name"], a["status"]) for a in p["absences"]] == [("Hurt Guy", "out"), ("Banned Guy", "suspended")]
    assert FL.parse_soccer_summary(_soccer(starters=0), "epl", "x", "t")["lineups"] == []   # not announced yet
    assert FL.store(p, db_path) == {"lineup_rows": 30, "absences": 2}
    assert FL.store(p, db_path) == {"lineup_rows": 0, "absences": 0}
    with get_connection(db_path) as conn, pytest.raises(sqlite3.DatabaseError):
        conn.execute("UPDATE availability_records SET status = 'available'")


def test_roles():
    assert FL.role("G") == "goalkeeper" and FL.role("F") == "attack" and FL.role("CD-L") == "defence"
    assert FL.role("M") == "midfield" and FL.role(None) == "unknown"


def _league_game(conn, gid, tip, home="H1", away="A1", status="final", home_name="Home FC", away_name="Away FC"):
    conn.execute("INSERT INTO league_games(league, game_id, season, game_date, tipoff_utc, home_id, home_name, away_id, "
                 "away_name, status, updated_at) VALUES ('epl', ?, 2027, ?, ?, ?, ?, ?, ?, ?, 'x')",
                 (gid, tip[:10], tip, home, home_name, away, away_name, status))


def test_expected_xi_absences_goalkeeper_and_congestion(db_path):
    base = pd.Timestamp("2026-11-01T15:00:00Z")
    with get_connection(db_path) as conn:
        for i in range(6):
            _league_game(conn, f"g{i}", (base + pd.Timedelta(days=7 * i)).isoformat())
        _league_game(conn, "cup", (base + pd.Timedelta(days=36)).isoformat())     # midweek: congestion
        _league_game(conn, "next", (base + pd.Timedelta(days=38)).isoformat(), status="scheduled")
    for i in range(6):
        FL.store(FL.parse_soccer_summary(_soccer(), "epl", f"g{i}", "t"), db_path)
    p = FL.parse_soccer_summary(_soccer(home_gk="Second Keeper"), "epl", "next", "t")
    for r in p["lineups"]:   # one regular forward rotated out
        if r["team"] == "Home FC" and r["player_name"] == "Home FC P0":
            r["starter"] = 0
    FL.store(p, db_path)
    ctx = FL.match_context(db_path, "epl", "next")
    h = ctx["teams"]["home"]
    assert h["expected_xi"]["goalkeeper"] == "Keeper One" and len(h["expected_xi"]["players"]) == 11
    c = h["confirmed"]
    assert c["goalkeeper_change"] is True and "Home FC P0" in c["attacking_absences"]
    assert "Keeper One" in c["defensive_absences"] and c["rotation_changes"] == 2
    cg = h["congestion"]
    assert cg["days_rest"] == 2.0 and cg["congested"] is True and cg["matches_last_14d"] == 3
    assert ctx["absences_source"] == "espn_summary"
    assert FL.validation_status(db_path)["ready"] is False


def test_expected_xi_needs_history():
    assert FL.expected_xi(pd.DataFrame()) is None
    assert FL.compare_xi(None, pd.DataFrame())["confirmed"] is False


def test_football_collect_never_raises(db_path):
    with get_connection(db_path) as conn:
        _league_game(conn, "soon", (pd.Timestamp(NOW) + pd.Timedelta(hours=1)).isoformat(), status="scheduled")

    def boom(league, gid):
        raise ConnectionError("blocked")
    r = FL.collect("epl", db_path, now=NOW, fetch=boom)
    assert r["games"] == 1 and r["errors"] == 1
    r = FL.collect("epl", db_path, now=NOW, fetch=lambda lg, gid: _soccer())
    assert r["lineup_rows"] == 30


# ---------------------------------------------------------------- validation helpers

def test_verdict_needs_both_metrics_and_enough_games():
    from nba_edge.lineup_validation import _verdict
    good = {"brier": {"ci_low": -0.02, "ci_high": -0.001}, "log_loss": {"ci_low": -0.05, "ci_high": -0.002}}
    mixed = {"brier": {"ci_low": -0.02, "ci_high": -0.001}, "log_loss": {"ci_low": -0.05, "ci_high": 0.01}}
    assert _verdict(good, 500) == "better" and _verdict(mixed, 500) == "no_clear_difference"
    assert _verdict(good, 50) == "too_few_games"


def test_compare_detects_a_real_improvement():
    from nba_edge.lineup_validation import compare
    rng = np.random.default_rng(3)
    p_true = rng.uniform(0.2, 0.8, 3000)
    y = (rng.uniform(size=3000) < p_true).astype(int)
    r = compare(y, p_true, np.full(3000, 0.5), "informed", "coin")
    assert r["verdict"] == "better"
    r = compare(y, np.full(3000, 0.5), np.full(3000, 0.5), "same", "same")
    assert r["verdict"] == "no_clear_difference"


def test_team_season_players_matches_lineup_aggregates(player_db):
    from nba_edge.features import load_team_games
    from nba_edge.lineup_validation import player_expectations
    from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
    tg, pg = load_team_games(player_db), load_player_rows(player_db)
    season = tg["season"].max()
    tg, pg = tg[tg["season"] == season], pg[pg["season"] == season]
    exp = player_expectations(tg, pg)
    agg = exp.assign(miss=exp["expected_value"] * (1 - exp["played"])).groupby(["game_id", "team_id"])["miss"].sum()
    ref = compute_lineup_table(tg, pg).set_index(["game_id", "team_id"])["lineup_missing_value"]
    joined = pd.concat([agg, ref], axis=1, join="inner").fillna(0.0)
    assert len(joined) > 100
    assert np.allclose(joined.iloc[:, 0], joined.iloc[:, 1], atol=1e-9)


def test_revision_details_are_json(db_path):
    R.record_revision(db_path, sport="football", league="epl", prediction_id=1, game_id="g", trigger="confirmed_xi",
                      fingerprint="f", draw_prob=0.27, details={"t": pd.Timestamp("2026-12-15")})
    d = json.loads(R.revisions(db_path, sport="football")["details_json"].iloc[0])
    assert d["t"].startswith("2026-12-15")
