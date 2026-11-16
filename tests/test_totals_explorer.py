"""NBA Totals Explorer: read-only pairing, best prices, movement and the page. Temporary databases and SYNTHETIC
quotes from fictional allowlisted bookmakers only."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge.db import get_connection
from nba_edge.totals import explorer as X
from nba_edge.totals import market_config as mc

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
TIP = datetime(2031, 3, 1, 0, 30, tzinfo=UTC)
NOW = TIP - timedelta(hours=2)
_N = {"n": 0}


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture(autouse=True)
def synthetic_allowlist(monkeypatch):
    books = {"Test Book A": ("test book a",), "Test Book B": ("test book b",), "Test Book C": ("test book c",)}
    monkeypatch.setattr(mc, "BOOKMAKERS", books)
    monkeypatch.setattr(mc, "_ALIAS", {a: c for c, al in books.items() for a in (c.lower(), *al)})
    st.cache_data.clear()
    yield
    st.cache_data.clear()


@pytest.fixture
def xdb(db_path):
    with get_connection(db_path) as conn:
        for gid, tip, hid, h, aid, a in (("G1", TIP, 1, "HHH", 2, "AAA"), ("G2", TIP + timedelta(hours=1), 3, "CCC",
                                                                         4, "DDD")):
            conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                            home_team, away_team, status, updated_at) VALUES (?, '2030-31', '2031-02-28', ?, ?, ?,
                            ?, ?, 'scheduled', ?)""", (gid, _iso(tip), hid, aid, h, a, _iso(tip)))
    return db_path


def _snap(db, quotes, *, game="G1", book="Test Book A", provider="synthetic", captured=NOW - timedelta(minutes=10),
          observed=(), pre=1):
    """quotes = [(market_key, selection, line, odds), ...] stored as one snapshot."""
    _N["n"] += 1
    with get_connection(db) as conn:
        sid = conn.execute("""INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id, captured_at_utc,
                              commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status, created_at_utc)
                              VALUES (?,?,?,?,?,?,?, '{}', ?, 'mapped', ?)""",
                           (provider, book, f"ev-{game}", game, _iso(captured), _iso(TIP), pre, f"h{_N['n']}",
                            _iso(captured))).lastrowid
        for mkey, sel, line, odds in quotes:
            conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name,
                            selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                            VALUES (?,?,?,?,?,?,?,?,?,?,?)""",
                         (sid, game, book, mkey, mkey, sel, line, odds, 1 / odds, _iso(captured), f"ev-{game}"))
        conn.execute("INSERT INTO odds_observations(snapshot_id, observed_at_utc, kind) VALUES (?,?, 'first_capture')",
                     (sid, _iso(captured)))
        for t in observed:
            conn.execute("INSERT INTO odds_observations(snapshot_id, observed_at_utc, kind) VALUES (?,?, 'reconfirmed')",
                         (sid, _iso(t)))
    return sid


def _pair(line=220.5, over=1.91, under=1.91, mkey="total"):
    return [(mkey, "over", line, over), (mkey, "under", line, under)]


def _ov(db):
    return X.overview(db, now=NOW)


# ---------------------------------------------------------------- pairing

def test_over_and_under_are_paired_on_the_identical_line(xdb):
    sid = _snap(xdb, _pair(220.5, 1.95, 1.87))
    [r] = _ov(xdb)["latest"].to_dict(orient="records")
    assert (r["line"], r["over_odds"], r["under_odds"], r["status"], r["snapshot_id"]) == (220.5, 1.95, 1.87, "complete",
                                                                                          sid)
    assert (r["matchup"], r["period"], r["bookmaker"], r["freshness"]) == ("AAA @ HHH", "Full game",
                                                                          "synthetic:-:Test Book A", X.FRESH)
    assert r["observed_at_utc"] == _iso(NOW - timedelta(minutes=10))        # stored time, not the page-open time


def test_different_lines_are_never_paired(xdb):
    _snap(xdb, [("total", "over", 220.5, 1.91), ("total", "under", 221.0, 1.91)])
    rows = _ov(xdb)["latest"].set_index("line")
    assert rows.loc[220.5, "status"] == "missing UNDER" and pd.isna(rows.loc[220.5, "under_odds"])
    assert rows.loc[221.0, "status"] == "missing OVER" and pd.isna(rows.loc[221.0, "over_odds"])
    assert _ov(xdb)["best"].empty                                          # nothing complete to compare


@pytest.mark.parametrize("quotes,status,over,under", [
    ([("total", "under", 220.5, 1.9)], "missing OVER", None, 1.9),
    ([("total", "over", 220.5, 1.9)], "missing UNDER", 1.9, None),
])
def test_missing_side_stays_empty(xdb, quotes, status, over, under):
    _snap(xdb, quotes)
    r = _ov(xdb)["latest"].iloc[0]
    assert r["status"] == status and r["freshness"] == X.FRESH
    assert (None if pd.isna(r["over_odds"]) else r["over_odds"]) == over
    assert (None if pd.isna(r["under_odds"]) else r["under_odds"]) == under


def test_bookmakers_stay_distinguishable_across_brands_and_sources(xdb):
    _snap(xdb, _pair(220.5, 1.95, 1.87), book="Test Book A")
    _snap(xdb, _pair(220.5, 1.90, 1.92), book="Test Book B")
    _snap(xdb, _pair(220.5, 1.99, 1.83), book="Test Book A (GH)", provider="manual_csv")
    rows = _ov(xdb)["latest"].set_index("bookmaker")
    assert sorted(rows.index) == ["manual_csv:gh:Test Book A", "synthetic:-:Test Book A", "synthetic:-:Test Book B"]
    assert rows.loc["manual_csv:gh:Test Book A", "over_odds"] == 1.99


def test_duplicate_outcomes_show_no_price():
    q = pd.DataFrame([
        {"snapshot_id": 1, "market_key": "total", "line": 220.5, "selection": "over", "decimal_odds": 1.9},
        {"snapshot_id": 1, "market_key": "total", "line": 220.5, "selection": "over", "decimal_odds": 2.1},
        {"snapshot_id": 1, "market_key": "total", "line": 220.5, "selection": "under", "decimal_odds": 1.9}])
    q = q.assign(game_id="G1", provider="synthetic", bookmaker="Test Book A", captured_at_utc=_iso(NOW),
                 observed_at_utc=_iso(NOW), tipoff_utc=_iso(TIP), pre_tipoff=1, home_team="H", away_team="A",
                 game_date="2031-02-28", fixture_status="scheduled")
    [r] = X.pair_quotes(q, NOW).to_dict(orient="records")
    assert r["status"] == "duplicate OVER outcome" and r["over_odds"] is None and r["under_odds"] is None
    assert r["freshness"] == X.UNAVAILABLE


@pytest.mark.parametrize("bad", [0.95, 1.0, "abc", None, float("nan"), 12.0])
def test_invalid_decimal_prices_are_flagged(bad):
    q = pd.DataFrame([{"snapshot_id": 1, "market_key": "total", "line": 220.5, "selection": "over", "decimal_odds": bad},
                      {"snapshot_id": 1, "market_key": "total", "line": 220.5, "selection": "under",
                       "decimal_odds": 1.9}])
    q = q.assign(game_id="G1", provider="synthetic", bookmaker="Test Book A", captured_at_utc=_iso(NOW),
                 observed_at_utc=_iso(NOW), tipoff_utc=_iso(TIP), pre_tipoff=1, home_team="H", away_team="A",
                 game_date="2031-02-28", fixture_status="scheduled")
    [r] = X.pair_quotes(q, NOW).to_dict(orient="records")
    assert r["status"] == "invalid OVER price" and r["over_odds"] is None and r["under_odds"] == 1.9


def test_stored_implausible_price_is_invalid(xdb):
    _snap(xdb, _pair(220.5, 12.0, 1.05))
    r = _ov(xdb)["latest"].iloc[0]
    assert r["status"] == "invalid OVER price" and pd.isna(r["over_odds"])


def test_full_game_and_first_half_are_kept_apart(xdb):
    _snap(xdb, _pair(220.5, 1.91, 1.91) + _pair(110.5, 1.85, 1.95, mkey="h1_total"))
    ov = _ov(xdb)
    rows = ov["latest"].set_index("period")
    assert (rows.loc["Full game", "line"], rows.loc["1st half", "line"]) == (220.5, 110.5)
    best = ov["best"].set_index("period")
    assert (best.loc["Full game", "best_over"], best.loc["1st half", "best_over"]) == (1.91, 1.85)


# ---------------------------------------------------------------- freshness

def test_freshness_fresh_stale_started_and_unavailable(xdb):
    _snap(xdb, _pair(220.5), book="Test Book A", captured=NOW - timedelta(minutes=10))
    _snap(xdb, _pair(220.5), book="Test Book B", captured=NOW - timedelta(hours=3))
    _snap(xdb, _pair(221.5), book="Test Book C", captured=NOW - timedelta(hours=3),
          observed=(NOW - timedelta(minutes=5),))                              # re-observed recently -> fresh
    f = _ov(xdb)["latest"].set_index("bookmaker")["freshness"]
    assert f["synthetic:-:Test Book A"] == X.FRESH and f["synthetic:-:Test Book B"] == X.STALE
    assert f["synthetic:-:Test Book C"] == X.FRESH
    after = X.overview(xdb, now=TIP + timedelta(minutes=1))["latest"]
    assert set(after.loc[after["game_id"] == "G1", "freshness"]) == {X.STALE}     # a started game is never fresh


# ---------------------------------------------------------------- best prices

def test_best_over_and_under_per_exact_line(xdb):
    _snap(xdb, _pair(220.5, 1.95, 1.87), book="Test Book A")
    _snap(xdb, _pair(220.5, 1.90, 1.93), book="Test Book B")
    _snap(xdb, _pair(220.5, 1.95, 1.80), book="Test Book C")              # ties on OVER
    _snap(xdb, _pair(221.5, 2.05, 1.78), book="Test Book A", game="G1", captured=NOW - timedelta(minutes=9))
    best = _ov(xdb)["best"].set_index("line")
    b = best.loc[220.5]
    assert (b["best_over"], b["best_over_by"]) == (1.95, "synthetic:-:Test Book A, synthetic:-:Test Book C")
    assert (b["best_under"], b["best_under_by"], b["complete_bookmakers"]) == (1.93, "synthetic:-:Test Book B", 3)
    assert best.loc[221.5, "best_over"] == 2.05 and best.loc[221.5, "complete_bookmakers"] == 1   # never mixed


def test_incomplete_or_unverified_markets_are_excluded_from_best_prices(xdb):
    _snap(xdb, _pair(220.5, 1.90, 1.90), book="Test Book A")
    _snap(xdb, [("total", "over", 220.5, 2.50)], book="Test Book B")      # one-sided
    _snap(xdb, _pair(220.5, 2.40, 2.40), book="Unlisted Book")            # not allowlisted
    ov = _ov(xdb)
    assert set(ov["latest"]["bookmaker"]) == {"synthetic:-:Test Book A", "synthetic:-:Test Book B",
                                              "synthetic:?:Unlisted Book"}
    assert not ov["latest"].set_index("bookmaker").loc["synthetic:?:Unlisted Book", "verified"]
    b = ov["best"].iloc[0]
    assert (b["best_over"], b["best_under"], b["complete_bookmakers"]) == (1.90, 1.90, 1)


# ---------------------------------------------------------------- movement and history

def test_single_observation_is_insufficient_history(xdb):
    _snap(xdb, _pair(220.5))
    [m] = _ov(xdb)["movement"].to_dict(orient="records")
    assert m["history"] == "Insufficient history" and m["observations"] == 1
    assert m["line_move"] is None and m["over_move"] is None and m["latest_line"] is None


def test_movement_between_opening_and_latest(xdb):
    _snap(xdb, _pair(220.5, 1.95, 1.87), captured=NOW - timedelta(hours=5))
    _snap(xdb, _pair(220.5, 1.88, 1.94), captured=NOW - timedelta(minutes=20))
    [m] = _ov(xdb)["movement"].to_dict(orient="records")
    assert (m["observations"], m["opening_line"], m["latest_line"], m["line_move"]) == (2, 220.5, 220.5, 0.0)
    assert m["over_move"] == pytest.approx(-0.07) and m["under_move"] == pytest.approx(0.07) and m["history"] == "ok"
    assert m["opening_observed_at_utc"] == _iso(NOW - timedelta(hours=5))


def test_line_change_is_reported_without_comparing_prices(xdb):
    _snap(xdb, _pair(220.5, 1.91, 1.91), captured=NOW - timedelta(hours=5))
    _snap(xdb, _pair(222.0, 1.91, 1.91), captured=NOW - timedelta(minutes=20))
    [m] = _ov(xdb)["movement"].to_dict(orient="records")
    assert m["line_move"] == 1.5 and m["over_move"] is None and m["history"].startswith("line changed")
    latest = _ov(xdb)["latest"]
    assert sorted(latest["line"]) == [220.5, 222.0]                       # each line keeps its own latest row


def test_latest_row_uses_observation_time_and_prefers_pre_tipoff(xdb):
    old = _snap(xdb, _pair(220.5, 1.80, 2.00), captured=NOW - timedelta(hours=4),
                observed=(NOW - timedelta(minutes=1),))
    _snap(xdb, _pair(220.5, 1.95, 1.87), captured=NOW - timedelta(hours=1))
    _snap(xdb, _pair(220.5, 1.50, 2.60), captured=TIP + timedelta(minutes=5), pre=0)   # in-play: never preferred
    r = X.overview(xdb, now=NOW)["latest"].iloc[0]
    assert r["snapshot_id"] == old and r["over_odds"] == 1.80


# ---------------------------------------------------------------- empty and read-only

def test_empty_database(db_path):
    ov = X.overview(db_path, now=NOW)
    assert ov["pairs"].empty and ov["latest"].empty and ov["best"].empty and ov["movement"].empty
    assert ov["last_observed_utc"] is None


def test_reading_never_writes_to_the_database(xdb):
    _snap(xdb, _pair(220.5))
    before = Path(xdb).read_bytes()
    X.overview(xdb, now=NOW)
    assert Path(xdb).read_bytes() == before
    import sqlite3
    with pytest.raises(sqlite3.OperationalError, match="readonly"):
        from nba_edge.totals.data import connect_readonly
        with connect_readonly(xdb) as conn:
            conn.execute("DELETE FROM market_quotes")


def test_other_markets_are_not_shown(xdb):
    with get_connection(xdb) as conn:
        conn.execute("""INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id, captured_at_utc,
                        pre_tipoff, raw_payload, payload_hash, import_status, created_at_utc)
                        VALUES ('synthetic','Test Book A','e','G1',?,1,'{}','hx','mapped',?)""", (_iso(NOW), _iso(NOW)))
        sid = conn.execute("SELECT MAX(snapshot_id) FROM odds_snapshots").fetchone()[0]
        for sel, line in (("home", -4.5), ("away", 4.5)):
            conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name, selection,
                            line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                            VALUES (?, 'G1', 'Test Book A', 'spread', 'spread', ?, ?, 1.9, 0.5263, ?, 'e')""",
                         (sid, sel, line, _iso(NOW)))
    assert _ov(xdb)["latest"].empty


# ---------------------------------------------------------------- the page (headless)

def _page(db):
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.switch_page("app_pages/totals_explorer.py").run()
    assert not at.exception, at.exception
    return at


def test_page_empty_state(db_path):
    at = _page(db_path)
    assert any("No NBA totals odds are stored yet" in str(i.proto) for i in at.info)


def test_page_shows_stored_markets(xdb):
    now = datetime.now(UTC)
    with get_connection(xdb) as conn:              # tipoffs in the future relative to the real clock
        conn.execute("UPDATE fixtures SET tipoff_utc=?", (_iso(now + timedelta(hours=6)),))
    _snap(xdb, _pair(220.5, 1.95, 1.87) + _pair(110.5, 1.85, 1.95, mkey="h1_total"), book="Test Book A",
          captured=now - timedelta(minutes=5))
    _snap(xdb, _pair(220.5, 1.90, 1.93), book="Test Book B", captured=now - timedelta(minutes=4))
    at = _page(xdb)
    assert not at.info or not any("No NBA totals odds are stored yet" in str(i.proto) for i in at.info)
    assert len(at.dataframe) >= 3                                          # comparison, best prices, movement
    assert {m.label for m in at.metric} >= {"Games", "Bookmakers", "Lines"}
    main = at.dataframe[0].value
    assert list(main.columns[:8]) == ["Game", "Tip-off (UTC)", "Bookmaker", "Total line", "OVER odds", "UNDER odds",
                                      "Last updated (UTC)", "Freshness"]
    assert set(main["Total line"]) == {220.5}                              # full game only by default
    at.segmented_control(key="tx_period").set_value("1st half").run()
    assert not at.exception and set(at.dataframe[0].value["Total line"]) == {110.5}
