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
    # SportyBet's code format is not documented: the code is kept as pasted, only obvious paste mistakes are refused
    assert M.normalize_booking_code("  BCX4PAS\n") == "BCX4PAS"
    for kept in ("bcx4pas", "AB1", "ABC-123", "TOOLONGCODE1234"):
        assert M.normalize_booking_code(kept) == kept
    for bad in ("", "   ", None, 123, "BCX4 PAS", "AB\u200b12", "A" * 65):
        with pytest.raises(ValueError):
            M.normalize_booking_code(bad)
    assert M.BOOKING_CODE_FORMAT_VERIFIED is False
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
    assert rec["booking_code"] == "abc123" and rec["bookmaker"] == "SportyBet Ghana" and rec["stake"] == 20
    assert rec["booking_code_verified"] is False and "Not checked with SportyBet" in rec["booking_code_note"]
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


# ---------------------------------------------------------------- correction pass: fail-safe handling


def _slip(*rows):
    return M.build([r["key"] for r in rows], _pool(*rows))[0]


@pytest.mark.parametrize("bad", [float("inf"), float("-inf"), float("nan"), "inf", "-inf", "nan", "Infinity",
                                 0, -1.5, 1.0, "1", "abc", True, False, [1.5], object()])
def test_non_finite_and_invalid_odds_are_rejected(bad):
    v = M.validate(_slip(NBA), {NBA["key"]: bad}, now=NOW)
    assert v.iloc[0]["status"] == "invalid_odds" and v.iloc[0]["blocking"]
    assert pd.isna(v.iloc[0]["sportybet_odds"])
    s = M.summary(v)
    assert not s["ready"] and s["sportybet_odds"] is None


@pytest.mark.parametrize("empty", [None, "", "   "])
def test_blank_odds_are_missing_not_ready(empty):
    v = M.validate(_slip(NBA), {NBA["key"]: empty}, now=NOW)
    assert v.iloc[0]["status"] == "odds_missing" and not M.summary(v)["ready"]


@pytest.mark.parametrize("t", [None, pd.NaT, float("nan"), "", "not a date"])
def test_missing_kickoff_is_never_ready(t):
    leg = {**NBA, "t": t}
    slip = _slip(leg)
    assert pd.isna(slip.iloc[0]["t"])
    v = M.validate(slip, {NBA["key"]: 1.45}, now=NOW)
    assert v.iloc[0]["status"] == "kickoff_unknown" and v.iloc[0]["blocking"]
    assert "Kick-off time is missing" in v.iloc[0]["message"] and not M.summary(v)["ready"]
    assert M.kickoff_gh(t) == "Kick-off time unknown"
    with pytest.raises(ValueError, match="Fix or remove"):
        M.new_record(v, "ABC123", now=NOW)


def test_timezone_naive_times_are_read_as_utc_without_crashing():
    naive_future = {**NBA, "t": pd.Timestamp("2026-12-12 19:00")}           # no time zone: read as UTC
    naive_past = {**LIGA, "t": datetime(2026, 12, 11, 11, 0)}  # noqa: DTZ001 - deliberately naive
    slip = _slip(naive_future, naive_past)
    assert str(slip.iloc[0]["t"].tz) == "UTC" and slip.iloc[0]["t"] == LATER
    naive_now = datetime(2026, 12, 11, 12, 0)  # noqa: DTZ001 - a naive "now" is read as UTC too
    v = M.validate(slip, {NBA["key"]: 1.45, LIGA["key"]: 1.3}, now=naive_now).set_index("key")
    assert v.loc[NBA["key"], "status"] == "ok" and v.loc[LIGA["key"], "status"] == "expired"
    assert M.kickoff_gh(pd.Timestamp("2026-12-12 19:00")) == "Sat Dec 12 19:00"     # Ghana is UTC+0
    other_zone = {**EPL, "t": pd.Timestamp("2026-12-12 14:00", tz="America/New_York")}
    assert M.kickoff_gh(_slip(other_zone).iloc[0]["t"]) == "Sat Dec 12 19:00"
    with pytest.raises(ValueError):
        M.validate(slip, {}, now=pd.NaT)


@pytest.mark.parametrize("ref", [0, 0.0, -1.5, 1.0, 0.5, float("inf"), float("nan"), "abc", None, True])
def test_unusable_reference_prices_are_ignored_without_crashing(ref):
    slip = _slip({**NBA, "price": ref})
    assert slip.iloc[0]["reference_price"] is None or pd.isna(slip.iloc[0]["reference_price"])
    v = M.validate(slip, {NBA["key"]: 1.6}, now=NOW)
    assert v.iloc[0]["status"] == "ok"            # no usable reference, so nothing to compare against
    s = M.summary(v)
    assert s["ready"] and s["reference_price"] is None and s["sportybet_odds"] == pytest.approx(1.6)
    # an unusable reference held in an already-built slip is ignored too
    v2 = M.validate(_slip(NBA).assign(reference_price=ref), {NBA["key"]: 1.6}, now=NOW)
    assert v2.iloc[0]["status"] == "ok"


@pytest.mark.parametrize("field,value", [("prob", None), ("prob", float("nan")), ("prob", 1.5), ("prob", "x"),
                                         ("match", float("nan")), ("match", ""), ("side", None), ("sport", None),
                                         ("match_key", None), ("match_key", "  ")])
def test_malformed_legs_are_flagged_not_crashing(field, value):
    pool = _pool({**NBA, field: value}, LIGA)
    slip, missing = M.build([NBA["key"], LIGA["key"]], pool)
    assert missing == [] and slip["key"].tolist() == [NBA["key"], LIGA["key"]]
    v = M.validate(slip, {NBA["key"]: 1.45, LIGA["key"]: 1.3}, now=NOW).set_index("key")
    assert v.loc[NBA["key"], "status"] == "malformed_leg" and v.loc[NBA["key"], "blocking"]
    assert field in v.loc[NBA["key"], "message"]
    assert v.loc[LIGA["key"], "status"] == "ok"
    s = M.summary(v.reset_index())
    assert not s["ready"] and s["usable"] == 1
    with pytest.raises(ValueError, match="Fix or remove"):
        M.new_record(v.reset_index(), "ABC123", now=NOW)


def test_incomplete_pool_and_selection_do_not_crash():
    no_side = _pool(NBA).drop(columns=["side", "price"])
    v = M.validate(M.build([NBA["key"]], no_side)[0], {NBA["key"]: 1.5}, now=NOW)
    assert v.iloc[0]["status"] == "malformed_leg" and "side" in v.iloc[0]["message"]
    assert M.build([NBA["key"]], _pool(NBA).drop(columns=["key"])) [1] == [NBA["key"]]
    assert M.build(None, None)[0].empty and M.build([NBA["key"]], None)[1] == [NBA["key"]]
    assert list(M.build([], pd.DataFrame())[0].columns) == M.MIXED_COLS


def test_soccer_pick_without_draw_estimate_is_flagged_clearly():
    two_way = _row("epl:9:pick", "EPL", "Everton @ Arsenal", "Arsenal to win", "home", 0.7, 1.5)
    v = M.validate(_slip(two_way), {two_way["key"]: 1.5}, now=NOW)
    assert v.iloc[0]["status"] == "unsupported_soccer_pick" and v.iloc[0]["blocking"]
    assert "no draw estimate" in v.iloc[0]["message"]
    assert M.validate(_slip(NHL), {}, now=NOW).iloc[0]["status"] == "unsupported_sport"


def test_slip_cannot_be_saved_while_sportybet_odds_are_missing():
    slip = _slip(NBA, LIGA)
    partial = M.validate(slip, {NBA["key"]: 1.5}, now=NOW)
    assert not M.summary(partial)["ready"] and not partial["blocking"].any()
    with pytest.raises(ValueError, match="SportyBet's odds for every leg"):
        M.new_record(partial, "ABC123", now=NOW)
    for stake in (float("nan"), float("inf"), -5, "ten", True):
        with pytest.raises(ValueError, match="stake"):
            M.new_record(M.validate(slip, {NBA["key"]: 1.5, LIGA["key"]: 1.3}, now=NOW), "ABC123", stake, now=NOW)


def test_records_save_and_read_back(db_path):
    rec = _record(stake=15)
    other = M.new_record(M.validate(_slip(EPL), {EPL["key"]: "1.25"}, now=NOW), "  X9k-2  ", now=NOW)
    text = M.dumps_records([rec, other])
    back = M.loads_records(text)
    assert back == [rec, other]
    assert back[1]["booking_code"] == "X9k-2" and back[1]["booking_code_verified"] is False
    assert back[1]["reference_price"] is None and back[1]["sportybet_odds"] == 1.25 and back[1]["stake"] is None
    leg = back[0]["legs"][0]
    assert leg["reference_price"] == 1.45 and leg["sportybet_odds"] == 1.5 and leg["t"] == "2026-12-12T19:00:00+00:00"
    assert M.loads_records(M.dumps_records(back)) == back                    # stable on a second round trip
    # read-back records settle exactly like fresh ones
    store.upsert_games([_game("laliga", "9", "final", 2, 0)], db_path)
    _nba_final(db_path, 112, 104)
    assert M.settle(back[:1], db_path)[0]["return"] == pytest.approx(15 * 1.5 * 1.3)
    assert M.loads_records("") == [] and M.loads_records(None) == []


_HEAD = '"id": "a", "bookmaker": "b", "booking_code": "c", "created_at": "d"'


@pytest.mark.parametrize("text", ["{}", "[1]", '[{"id": "a"}]', f'[{{{_HEAD}, "legs": [{{"key": "nba:1:pick"}}]}}]',
                                  f'[{{{_HEAD}, "legs": [], "stake": NaN}}]', "not json"])
def test_damaged_saved_records_are_refused(text):
    with pytest.raises(ValueError):
        M.loads_records(text)


def test_non_finite_values_cannot_be_saved():
    rec = {**_record(), "stake": float("inf")}
    with pytest.raises(ValueError):
        M.dumps_records([rec])


# ---------------------------------------------------------------- phase 4: results to the phone
def test_settled_slip_gives_one_provisional_message_without_the_booking_code(db_path):
    from nba_edge.leagues import health
    rec = _record()
    assert M.settled_messages([rec], db_path) == []                     # no results yet: nothing to send
    store.upsert_games([_game("laliga", "9", "final", 2, 0)], db_path)
    assert M.settled_messages([rec], db_path) == []                     # one leg still pending
    _nba_final(db_path, 112, 104)
    ((title, body, key),) = M.settled_messages([rec], db_path)
    assert title == "🧾 Mixed SportyBet slip WON (provisional), 2/2 legs won @ 1.95"
    assert key == f"mixed_slip:{rec['id']}"
    assert "✅ Boston Celtics vs New York Knicks - Home: Boston Celtics" in body
    assert "✅ Barcelona vs Getafe - Home: Barcelona" in body
    assert M.PROVISIONAL_MESSAGE in body and M.VOID_MESSAGE not in body
    assert rec["booking_code"] not in body and rec["booking_code"] not in title
    assert "19.5" not in body and "stake" not in body.lower()            # no money amounts in the message
    health.mark_sent([key], db_path)
    assert M.settled_messages([rec], db_path) == []                     # sent once


def test_lost_void_and_removed_slips(db_path):
    lost, voided, removed = _record(), _record(), {**_record(), "removed_at": "2026-12-12T09:00:00+00:00"}
    store.upsert_games([_game("laliga", "9", "final", 0, 1)], db_path)
    _nba_final(db_path, 112, 104)
    msgs = {k: (t, b) for t, b, k in M.settled_messages([lost, removed], db_path)}
    assert list(msgs) == [M.message_key(lost)]                          # a removed slip is never announced
    title, body = msgs[M.message_key(lost)]
    assert title.startswith("🧾 Mixed SportyBet slip LOST (provisional), 1/2 legs won") and "❌ Barcelona" in body
    store.upsert_games([_game("laliga", "9", "postponed")], db_path)
    ((title, body, _),) = M.settled_messages([voided], db_path)
    assert title.startswith("🧾 Mixed SportyBet slip WON (provisional), 1/2 legs won")
    assert M.VOID_MESSAGE in body and "↩️ Barcelona vs Getafe" in body


def test_settled_messages_change_nothing(db_path):
    rec = _record()
    before = M.dumps_records([rec])
    store.upsert_games([_game("laliga", "9", "final", 2, 0)], db_path)
    _nba_final(db_path, 112, 104)
    M.settled_messages([rec], db_path)
    M.settled_messages([rec], db_path)
    assert M.dumps_records([rec]) == before
    assert len(M.settled_messages([rec], db_path)) == 1                # not marked as sent by reading


# ---------------------------------------------------------------- SportyBet's own wording and the booking-code link
def test_legs_carry_sportybet_wording_with_the_home_team_first():
    slip, _ = M.build([NBA["key"], EPL["key"], GHA["key"], LIGA["key"]], _pool(NBA, EPL, GHA, LIGA))
    got = {r["key"]: (r["sb_match"], r["sb_where"], r["sb_market"], r["sb_pick"])
           for r in slip.to_dict(orient="records")}
    assert got[NBA["key"]] == ("Boston Celtics vs New York Knicks", "Basketball > USA NBA", "Winner (incl. overtime)",
                               "Home (Boston Celtics)")
    assert got[EPL["key"]] == ("Arsenal vs Everton", "Football > England - Premier League", "Over/Under", "Over 1.5")
    assert got[GHA["key"]] == ("Hearts of Oak vs Asante Kotoko", "Football > Ghana - Premier League", "Double Chance",
                               "Draw or Away")
    assert got[LIGA["key"]][2:] == ("1X2", "Home (Barcelona)")


@pytest.mark.parametrize(("side", "market", "pick"), [
    ("draw", "1X2", "Draw"), ("away", "1X2", "Away (Everton)"), ("dc12", "Double Chance", "Home or Away"),
    ("dc1x", "Double Chance", "Home or Draw"), ("o25", "Over/Under", "Over 2.5"), ("u35", "Over/Under", "Under 3.5"),
    ("btts", "GG/NG", "Yes"), ("h1o05", "1st Half - Over/Under", "Over 0.5")])
def test_every_football_market_has_sportybet_wording(side, market, pick):
    assert M.sportybet_wording("Soccer", side, "Arsenal vs Everton", "Premier League")[1:] == (market, pick)
    assert set(M.SB_SOCCER) == set(M.SOCCER_MARKETS) and set(M.SB_NBA) == set(M.NBA_MARKETS)


def test_unsupported_legs_get_no_sportybet_wording():
    slip, _ = M.build([NHL["key"]], _pool(NHL))
    assert slip.iloc[0][["sb_match", "sb_where", "sb_market", "sb_pick"]].isna().all()
    assert M.sportybet_wording("Soccer", "corners", "A vs B") == (None, None, None)
    assert M.sportybet_wording("NBA", "home", None) == (None, None, None)
    assert M.checklist_text(slip) == ""


def test_kickoff_in_sportybet_style_ghana_time():
    assert M.kickoff_sportybet(pd.Timestamp("2026-12-19T12:30Z")) == "Saturday 19/12 12:30"
    assert M.kickoff_sportybet("2026-12-17T00:00:00") == "Thursday 17/12 00:00"     # no zone: read as UTC
    assert M.kickoff_sportybet(None) == "Kick-off time unknown"


def test_checklist_lists_legs_in_pick_order_with_typed_odds():
    slip, _ = M.build([EPL["key"], NBA["key"], NHL["key"]], _pool(NBA, EPL, NHL))
    v = M.validate(slip, {NBA["key"]: "1.50"}, now=NOW)
    text = M.checklist_text(v)
    assert text.splitlines()[0] == "NBA Edge AI slip for SportyBet Ghana (2 legs)"     # NHL left out
    assert text.index("Arsenal vs Everton") < text.index("Boston Celtics vs New York Knicks")
    assert ("1. Arsenal vs Everton\n   Saturday 12/12 19:00 | Football > England - Premier League\n"
            "   Over/Under: Over 1.5\n") in text
    assert text.endswith("Winner (incl. overtime): Home (Boston Celtics) @ 1.50")


def test_booking_code_link_loads_the_pasted_code_and_refuses_paste_mistakes():
    assert M.booking_code_link("  SB7Q2K ") == "https://www.sportybet.com/gh/?shareCode=SB7Q2K"
    assert M.booking_code_link("A&B=C") == "https://www.sportybet.com/gh/?shareCode=A%26B%3DC"
    assert M.LOAD_LINK_VERIFIED is False
    for bad in ("", "   ", "two codes", None):
        with pytest.raises(ValueError):
            M.booking_code_link(bad)
