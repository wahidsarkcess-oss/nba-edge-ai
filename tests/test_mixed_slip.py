"""Mixed SportyBet slip core (nba_edge.mixed_slip): built from the Accumulator Builder's picked legs, no network."""

import sqlite3
from datetime import UTC, datetime

import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge import mixed_slip as M
from nba_edge.bookmaker import BookingUnsupported, SportyBetGhanaManual
from nba_edge.leagues import store

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LATER = pd.Timestamp("2026-12-12T19:00Z")


def _row(key, sport, match, market, side, prob, price=None, t=LATER, competition=None):
    league, gid, _ = key.split(":", 2)
    return {"key": key, "match_key": f"{league}:{gid}", "sport": sport, "competition": competition or league,
            "match": match, "t": t, "market": market, "side": side, "prob": prob,
            "price": float("nan") if price is None else price, "source": "model"}


def _pool(*rows):
    return pd.DataFrame(list(rows), columns=A.COLS)


NBA = _row("nba:0022600111:pick", "NBA", "New York Knicks @ Boston Celtics", "Boston Celtics to win", "home", 0.72,
           1.45, competition="NBA")
EPL = _row("epl:701:o15", "Soccer", "Arsenal vs Everton", "Over 1.5", "o15", 0.81, None, competition="Premier League")
GHA = _row("ghana:55:dcx2", "Soccer", "Hearts of Oak vs Asante Kotoko", "Asante Kotoko or draw (X2)", "dcx2", 0.74,
           competition="Ghana Premier League")
LIGA = _row("laliga:9:home", "Soccer", "Barcelona vs Getafe", "Barcelona to win", "home", 0.78, 1.30,
            competition="La Liga")
NHL = _row("nhl:3:pick", "NHL", "Rangers @ Bruins", "Bruins to win", "home", 0.7, 1.6, competition="NHL hockey")


def test_nba_only_slip_reuses_picked_keys_and_combine():
    slip, missing = M.build([NBA["key"]], _pool(NBA, EPL))
    assert missing == [] and slip["key"].tolist() == [NBA["key"]]
    leg = slip.iloc[0]
    assert leg["sportybet_sport"] == "Basketball" and leg["slip_market"] == "Winner, including overtime"
    assert leg["slip_outcome"] == "Home: Boston Celtics" and leg["supported"]
    assert leg["model_prob"] == 0.72 and leg["reference_price"] == 1.45
    v = M.validate(slip, {NBA["key"]: "1.50"}, now=NOW)
    s = M.summary(v)
    assert v["status"].tolist() == ["ok"] and s["ready"]
    assert s["model_prob"] == pytest.approx(A.combine(pd.DataFrame([{"match_key": "m", "prob": 0.72,
                                                                     "price": 1.45}]))["prob"])
    assert s["reference_price"] == pytest.approx(1.45) and s["sportybet_odds"] == pytest.approx(1.50)


def test_football_only_markets_are_described_not_guessed():
    slip, _ = M.build([EPL["key"], GHA["key"], LIGA["key"]], _pool(EPL, GHA, LIGA))
    got = dict(zip(slip["key"], zip(slip["slip_market"], slip["slip_outcome"])))
    assert got[EPL["key"]] == ("Total goals over/under 1.5 (90 minutes)", "Over 1.5")
    assert got[GHA["key"]] == ("Double chance (90 minutes)", "X2: draw or Asante Kotoko")
    assert got[LIGA["key"]] == ("Match result 1X2 (90 minutes)", "Home: Barcelona")
    assert set(slip["sportybet_sport"]) == {"Football"}


def test_mixed_slip_keeps_pick_order_and_flags_other_sports():
    slip, missing = M.build([LIGA["key"], NBA["key"], NHL["key"], "epl:999:o25"], _pool(NBA, LIGA, NHL))
    assert slip["key"].tolist() == [LIGA["key"], NBA["key"], NHL["key"]]
    assert missing == ["epl:999:o25"]                       # picked earlier, no longer in the pool
    v = M.validate(slip, {LIGA["key"]: 1.30, NBA["key"]: 1.45}, now=NOW)
    nhl = v.set_index("key").loc[NHL["key"]]
    assert nhl["status"] == "unsupported_sport" and nhl["blocking"] and "NHL" in nhl["message"]
    s = M.summary(v)
    assert s["usable"] == 2 and s["blocked"] == 1 and not s["ready"]
    assert s["sportybet_odds"] == pytest.approx(1.30 * 1.45)


def test_unknown_market_is_flagged_never_substituted():
    odd = _row("epl:702:x99", "Soccer", "Chelsea vs Leeds", "Something new", "x99", 0.9)
    slip, _ = M.build([odd["key"]], _pool(odd))
    assert slip.iloc[0]["slip_market"] is None and slip.iloc[0]["slip_outcome"] is None
    v = M.validate(slip, {odd["key"]: 1.2}, now=NOW)
    assert v.iloc[0]["status"] == "unsupported_market" and v.iloc[0]["blocking"]


def test_changed_missing_and_invalid_odds():
    slip, _ = M.build([NBA["key"], LIGA["key"], EPL["key"]], _pool(NBA, LIGA, EPL))
    v = M.validate(slip, {NBA["key"]: 1.30, LIGA["key"]: "abc"}, now=NOW).set_index("key")
    assert v.loc[NBA["key"], "status"] == "odds_changed" and not v.loc[NBA["key"], "blocking"]
    assert "1.30" in v.loc[NBA["key"], "message"] and "1.45" in v.loc[NBA["key"], "message"]
    assert v.loc[LIGA["key"], "status"] == "invalid_odds" and v.loc[LIGA["key"], "blocking"]
    assert v.loc[EPL["key"], "status"] == "odds_missing"
    assert M.validate(slip, {NBA["key"]: 1.0}, now=NOW).iloc[0]["status"] == "invalid_odds"
    # within the tolerance, and legs without a reference price, are ok
    ok = M.validate(slip, {NBA["key"]: 1.47, LIGA["key"]: 1.31, EPL["key"]: 1.25}, now=NOW)
    assert ok["status"].tolist() == ["ok", "ok", "ok"] and M.summary(ok)["ready"]


def test_reference_price_is_never_used_as_sportybet_odds():
    slip, _ = M.build([NBA["key"], LIGA["key"]], _pool(NBA, LIGA))
    s = M.summary(M.validate(slip, {}, now=NOW))
    assert s["reference_price"] == pytest.approx(1.45 * 1.30)
    assert s["sportybet_odds"] is None and s["odds_missing"] == 2 and not s["ready"]


def test_expired_duplicate_and_not_found_legs_block():
    gone = _row("epl:703:btts", "Soccer", "Fulham vs Brentford", "Both Teams to Score", "btts", 0.7,
                t=pd.Timestamp("2026-12-11T11:00Z"))
    same = _row("laliga:9:o25", "Soccer", "Barcelona vs Getafe", "Over 2.5", "o25", 0.7)
    slip, _ = M.build([gone["key"], LIGA["key"], same["key"], EPL["key"]], _pool(gone, LIGA, same, EPL))
    v = M.validate(slip, {k: 1.5 for k in slip["key"]}, now=NOW, not_found=[EPL["key"]]).set_index("key")
    assert v.loc[gone["key"], "status"] == "expired"
    assert v.loc[LIGA["key"], "status"] == v.loc[same["key"], "status"] == "duplicate_match"
    assert v.loc[EPL["key"], "status"] == "not_found"
    assert v["blocking"].all() and M.summary(v.reset_index())["usable"] == 0


def test_empty_selection():
    slip, missing = M.build([], _pool(NBA))
    assert slip.empty and missing == [] and list(slip.columns) == M.MIXED_COLS
    s = M.summary(M.validate(slip, {}, now=NOW))
    assert s["legs"] == 0 and not s["ready"] and s["model_prob"] is None


def test_booking_codes_are_only_checked_never_made():
    assert M.normalize_booking_code(" bcx4 pas ") == "BCX4PAS"
    for bad in ("", None, "AB1", "ABC-123", "TOOLONGCODE1234"):
        with pytest.raises(ValueError):
            M.normalize_booking_code(bad)
    p = SportyBetGhanaManual()
    assert not any(vars(p.capabilities).values())          # verifies nothing, creates no codes
    with pytest.raises(BookingUnsupported, match="unsupported"):
        p.request_booking_code([])
    assert not M.summary(M.validate(M.build([NBA["key"]], _pool(NBA))[0], {}, now=NOW))["booking_supported"]


def test_no_network_requests(monkeypatch):
    import requests

    def boom(*a, **k):
        raise AssertionError("network request made")
    monkeypatch.setattr(requests.Session, "request", boom)
    slip, _ = M.build([NBA["key"], LIGA["key"]], _pool(NBA, LIGA))
    v = M.validate(slip, {NBA["key"]: 1.45, LIGA["key"]: 1.3}, now=NOW)
    M.new_record(v, "ABC123", stake=10, now=NOW)
    with pytest.raises(BookingUnsupported):
        M.PROVIDER.request_booking_code(v)


def test_record_keeps_prices_apart_and_refuses_blocked_slips():
    slip, _ = M.build([NBA["key"], LIGA["key"]], _pool(NBA, LIGA))
    v = M.validate(slip, {NBA["key"]: 1.50, LIGA["key"]: 1.28}, now=NOW)
    rec = M.new_record(v, "abc123", stake=20, now=NOW)
    assert rec["booking_code"] == "ABC123" and rec["bookmaker"] == "SportyBet Ghana" and rec["stake"] == 20
    assert rec["reference_price"] == pytest.approx(1.45 * 1.30) and rec["sportybet_odds"] == pytest.approx(1.5 * 1.28)
    assert rec["legs"][0]["reference_price"] == 1.45 and rec["legs"][0]["sportybet_odds"] == 1.50
    assert rec["created_at"] == "2026-12-11T12:00:00+00:00" and rec["actual_return"] is None
    with pytest.raises(ValueError, match="stake"):
        M.new_record(v, "ABC123", stake=0, now=NOW)
    blocked = M.validate(slip, {NBA["key"]: "x"}, now=NOW)
    with pytest.raises(ValueError, match="Fix or remove"):
        M.new_record(blocked, "ABC123", now=NOW)


def _game(league, gid, status, hs=None, as_=None):
    return {"league": league, "game_id": gid, "season": 2027, "game_date": "2026-12-12",
            "tipoff_utc": "2026-12-12T19:00Z", "home_id": "H", "home_name": "Home FC", "home_abbr": "HOM",
            "away_id": "A", "away_name": "Away FC", "away_abbr": "AWY", "neutral": 0, "status": status,
            "home_score": hs, "away_score": as_}


def _nba_final(db_path, home, away):
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,"
                    " home_team, away_team, status, home_score, away_score, source, updated_at) VALUES ('0022600111',"
                    " '2026-27', '2026-12-12', '2026-12-12T19:00Z', 1, 2, 'BOS', 'NYK', 'final', ?, ?, 't', 'now')",
                    (home, away))


def _record(stake=10):
    slip, _ = M.build([NBA["key"], LIGA["key"]], _pool(NBA, LIGA))
    return M.new_record(M.validate(slip, {NBA["key"]: 1.5, LIGA["key"]: 1.3}, now=NOW), "ABC123", stake, now=NOW)


def test_settle_uses_accumulator_grading(db_path):
    store.upsert_games([_game("laliga", "9", "final", 2, 0)], db_path)
    _nba_final(db_path, 112, 104)
    won = _record()
    s = M.settle([won], db_path)[0]
    assert s["status"] == "won" and s["legs_won"] == 2
    assert s["return"] == pytest.approx(10 * 1.5 * 1.3) and s["return_source"] == "estimated"
    assert s["profit"] == pytest.approx(10 * 1.5 * 1.3 - 10)
    entered = M.settle([{**won, "actual_return": 19.0}], db_path)[0]
    assert entered["return"] == 19.0 and entered["return_source"] == "entered" and entered["profit"] == 9.0


def test_settle_lost_pending_and_void(db_path):
    pending = M.settle([_record()], db_path)[0]                       # no results stored yet
    assert pending["status"] == "pending" and pending["return"] is None and pending["profit"] is None
    store.upsert_games([_game("laliga", "9", "final", 0, 1)], db_path)
    lost = M.settle([_record()], db_path)[0]
    assert lost["status"] == "lost" and lost["return"] == 0.0 and lost["profit"] == -10
    store.upsert_games([_game("laliga", "9", "postponed")], db_path)
    _nba_final(db_path, 100, 90)
    void_leg = M.settle([_record()], db_path)[0]
    assert void_leg["status"] == "won" and void_leg["return"] is None   # void rules not verified: enter the return
    assert M.settle([_record(stake=None)], db_path)[0]["profit"] is None


def test_accumulation_output_shape_is_unchanged():
    """The slip reads the Accumulator Builder's columns as they are; this guards that contract."""
    assert A.COLS == ["key", "match_key", "sport", "competition", "match", "t", "market", "side", "prob", "price",
                      "source"]
