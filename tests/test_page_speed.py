"""Faster pages, same answers: the speed-ups behind Market Intelligence, Performance and the selection pool give
exactly the results of the code they replaced (synthetic data only)."""

from __future__ import annotations

import random
import re
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st

from nba_edge import market_eval, performance
from nba_edge.db import get_connection, read_sql
from nba_edge.market_intel import backtest, board, engine
from nba_edge.markets import ingest
from nba_edge.markets.intelligence import market_summary, snapshots_by_bookmaker
from tests.test_markets import _pred, mkt_db  # noqa: F401 - mkt_db is a fixture (two NBA fixtures)

ROOT = Path(__file__).resolve().parent.parent
NOW = datetime(2026, 12, 1, tzinfo=UTC)


# ---------------------------------------------------------------- per-game snapshots

def _old_snapshots(quotes, market_key="moneyline", observations=None):
    """The pandas groupby / itertuples version this replaced, kept verbatim as the reference."""
    q = quotes[(quotes["market_key"] == market_key) & (quotes["pre_tipoff"] == 1)]
    out: dict[str, list[dict]] = {}
    for (book, sid), d in q.groupby(["bookmaker", "sid"]):
        sels = {r.selection: {"decimal_odds": float(r.decimal_odds), "line": r.line} for r in d.itertuples()}
        cap = d["captured_at_utc"].iloc[0]
        out.setdefault(book, []).append({
            "snapshot_id": int(sid), "bookmaker": book, "provider": d["provider"].iloc[0],
            "captured_at_utc": cap, "observed": sorted(set((observations or {}).get(int(sid), [])) | {cap}),
            "quotes": sels, "summary": market_summary(market_key, sels)})
    for snaps in out.values():
        snaps.sort(key=lambda s: (s["captured_at_utc"], s["snapshot_id"]))
    return out


def _quotes(seed: int) -> pd.DataFrame:
    """Shuffled quotes over several books and snapshots: lines missing on moneylines, a book or snapshot id
    missing now and then, repeated selections inside a snapshot, post-tipoff rows."""
    rng = random.Random(seed)
    rows = []
    for _ in range(rng.randint(0, 60)):
        mk = rng.choice(["moneyline", "spread", "total"])
        sel = rng.choice({"moneyline": ["home", "away"], "spread": ["home", "away"], "total": ["over", "under"]}[mk])
        rows.append({"market_key": mk, "selection": sel, "pre_tipoff": rng.choice([1, 1, 1, 0]),
                     "bookmaker": rng.choice(["Book A", "Book B", "Zed", None] if rng.random() < .1 else
                                             ["Book A", "Book B", "Zed"]),
                     "sid": rng.choice([3, 1, 7, 2]) if rng.random() > .05 else np.nan,
                     "decimal_odds": round(rng.uniform(1.2, 4.0), 2),
                     "line": None if mk == "moneyline" else rng.choice([-4.5, 4.5, 221.5, np.nan]),
                     "captured_at_utc": f"2026-11-0{rng.randint(1, 9)}T1{rng.randint(0, 9)}:00:00Z",
                     "provider": rng.choice(["nba_cdn", "csv"])})
    return pd.DataFrame(rows, columns=["market_key", "selection", "pre_tipoff", "bookmaker", "sid", "decimal_odds",
                                       "line", "captured_at_utc", "provider"])


@pytest.mark.parametrize("seed", range(40))
@pytest.mark.parametrize("market", ["moneyline", "spread", "total"])
def test_snapshots_by_bookmaker_matches_the_groupby_version(seed, market):
    q = _quotes(seed)
    obs = {1: ["2026-11-01T09:00:00Z"], 7: ["2026-11-09T19:00:00Z", "2026-11-02T10:00:00Z"]}
    for observations in (None, obs):
        new, old = snapshots_by_bookmaker(q, market, observations), _old_snapshots(q, market, observations)
        assert list(new) == list(old)
        assert repr(new) == repr(old)      # same values, same order, nan lines included


def test_snapshots_by_bookmaker_on_no_rows():
    assert snapshots_by_bookmaker(_quotes(0).iloc[0:0]) == {}


# ---------------------------------------------------------------- per-game quotes

def _snapshot(conn, provider, event, game_id, cap, book="Book A"):
    cur = conn.execute("INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id, captured_at_utc, "
                       "commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status, created_at_utc) "
                       "VALUES (?,?,?,?,?,?,1,'{}',?,?,?)",
                       (provider, book, event, game_id, cap, cap, f"{provider}{event}{cap}{book}",
                        "mapped" if game_id else "unmapped", cap))
    sid = cur.lastrowid
    for sel, odd in (("home", 1.8), ("away", 2.05)):
        conn.execute("INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name, selection, "
                     "provider_selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id) "
                     "VALUES (?,?,?,'moneyline','moneyline',?,?,NULL,?,?,?,?)",
                     (sid, game_id, book, sel, sel, odd, 1 / odd, cap, event))


def _map(conn, provider, event, game_id):
    conn.execute("INSERT INTO market_event_mappings VALUES (?,?,?,'BOS','LAL','2029-11-01','2029-11-01T00:00:00Z',"
                 "NULL)", (provider, event, game_id))


@pytest.fixture
def mapped_db(mkt_db):  # noqa: F811 - the imported fixture
    """Automatic matches, a manual-only mapping, a manual mapping that disagrees with an automatic match (the
    automatic one wins) and an unmatched event."""
    g1, g2 = "0022600901", "0022600902"
    with get_connection(mkt_db) as conn:
        _snapshot(conn, "nba_cdn", "e1", g1, "2026-11-30T10:00:00Z")
        _snapshot(conn, "nba_cdn", "e1", g1, "2026-11-30T09:00:00Z", book="Book B")
        _snapshot(conn, "csv", "manual", None, "2026-11-30T08:00:00Z")
        _map(conn, "csv", "manual", g1)
        _snapshot(conn, "nba_cdn", "e2", g2, "2026-11-30T11:00:00Z")
        _map(conn, "nba_cdn", "e2", g1)                      # disagrees: the automatic match (g2) is kept
        _snapshot(conn, "csv", "lost", None, "2026-11-30T07:00:00Z")
    return mkt_db


def test_per_game_quotes_are_exactly_the_coalesce_rows(mapped_db):
    old = ingest.QUOTES_SQL + " WHERE COALESCE(s.game_id, mm.game_id) = ? ORDER BY q.captured_at_utc, q.quote_id"
    for gid in ("0022600901", "0022600902", "nope"):
        pd.testing.assert_frame_equal(ingest.load_quotes(mapped_db, gid), read_sql(old, (gid,), path=mapped_db),
                                      check_exact=True)
    q = ingest.load_quotes(mapped_db, "0022600901")
    assert len(q) == 6 and set(q["mapping"]) == {"automatic", "manual"}
    assert set(ingest.load_quotes(mapped_db, "0022600902")["mapping"]) == {"automatic"}
    assert len(ingest.load_quotes(mapped_db)) == 10          # no game: every quote, the unmatched one included


def test_per_game_quotes_read_through_the_indexes(mapped_db):
    sql = ingest.QUOTES_SQL + f" WHERE {ingest.GAME_SNAPSHOTS_SQL} AND COALESCE(s.game_id, mm.game_id) = ?"
    with get_connection(mapped_db) as conn:
        plan = " ".join(str(r[-1]) for r in conn.execute("EXPLAIN QUERY PLAN " + sql, ("g", "g", "g")))
    assert "SCAN q" not in plan and "ix_market_quotes_snapshot" in plan


# ---------------------------------------------------------------- performance ledger

def test_ledger_reads_each_game_once(mapped_db, monkeypatch):
    for gid, p in (("0022600901", 0.62), ("0022600902", 0.4)):   # each game is asked for by two row types
        _pred(mapped_db, gid, p)
    calls: list = []
    real = performance.load_quotes
    monkeypatch.setattr(performance, "load_quotes", lambda db, gid=None: calls.append(gid) or real(db, gid))
    led = performance.build_ledger(mapped_db, now=NOW)
    assert len(led) and sorted(calls) == ["0022600901", "0022600902"]


def test_ledger_unchanged_by_reading_each_game_once(mapped_db, monkeypatch):
    for gid, p in (("0022600901", 0.62), ("0022600902", 0.4)):   # each game is asked for by two row types
        _pred(mapped_db, gid, p)
    new = performance.build_ledger(mapped_db, now=NOW)
    # one fresh read per prediction, as before
    monkeypatch.setattr(performance._GameQuotes, "quotes", lambda self, g: ingest.load_quotes(self.db_path, g))
    monkeypatch.setattr(performance._GameQuotes, "observations", lambda self, g: performance.load_observations(
        ingest.load_quotes(self.db_path, g)["sid"], self.db_path) if len(ingest.load_quotes(self.db_path, g)) else {})
    pd.testing.assert_frame_equal(new, performance.build_ledger(mapped_db, now=NOW), check_exact=True)


# ---------------------------------------------------------------- one settled history for three panels

def test_board_backtest_and_scores_take_a_shared_history(mapped_db):
    h = engine.settled_history(mapped_db, now=NOW)
    a, b = board.build(mapped_db, now=NOW), board.build(mapped_db, now=NOW, history=h)
    assert a["generated_at"] == b["generated_at"]
    pd.testing.assert_frame_equal(a["rows"], b["rows"])
    x, y = backtest.run(mapped_db, now=NOW), backtest.run(mapped_db, now=NOW, history=h)
    assert {k: v for k, v in x.items() if k != "rows"} == {k: v for k, v in y.items() if k != "rows"}
    pd.testing.assert_frame_equal(market_eval.run(mapped_db, now=NOW), market_eval.run(mapped_db, now=NOW, history=h))


def test_market_page_builds_the_history_once(db_path, monkeypatch):
    from nba_edge.ui import terminal_view as V
    calls = []
    real = engine.settled_history
    monkeypatch.setattr(engine, "settled_history", lambda *a, **k: calls.append(1) or real(*a, **k))
    st.cache_data.clear()
    st.cache_resource.clear()
    try:
        V.board(V.key()), V.backtest(V.key()), V.market_eval(V.key())
    finally:
        st.cache_data.clear()
        st.cache_resource.clear()
    assert len(calls) == 1


# ---------------------------------------------------------------- one selection pool for every page

POOL_PAGES = ("accumulator", "ai_operator", "mixed_slip", "terminal_overview", "terminal_accumulators", "search", "match_centre",
              "daily_games", "price_check", "risky_picks", "prediction_tracker", "dashboard")


@pytest.mark.parametrize("page", POOL_PAGES)
def test_pages_share_one_cached_pool(page):
    src = (ROOT / "app_pages" / f"{page}.py").read_text()
    assert "V.acc_pool(" in src
    assert not re.search(r"\bA\.pool\(", src)                # no page keeps its own copy of the pool


def test_the_shared_pool_is_built_once(db_path, monkeypatch):
    from nba_edge import accumulator as A
    from nba_edge.ui import terminal_view as V
    calls, now = [], pd.Timestamp.now(tz="UTC")
    monkeypatch.setattr(A, "pool", lambda days, *a, **k: calls.append(days) or pd.DataFrame(
        {"key": ["soon", "later"], "t": [now, now + pd.Timedelta(days=20)]}))
    st.cache_data.clear()
    try:
        first, again, week = (V.acc_pool(V.key(), days) for days in (30, 30, 7))
    finally:
        st.cache_data.clear()
    assert calls == [30] and first.equals(again)
    assert first["key"].tolist() == ["soon", "later"] and week["key"].tolist() == ["soon"]


def test_the_overview_glance_uses_the_shared_pool_for_its_database():
    src = (ROOT / "app_pages" / "terminal_overview.py").read_text()
    assert "pool_fn=lambda days: V.acc_pool(db_key, days)" in src


# ---------------------------------------------------------------- League Overview's daily panel

def test_daily_coverage_is_cached_between_clicks(db_path, monkeypatch):
    from nba_edge import collection
    from nba_edge.ui import daily_panel
    calls = []
    monkeypatch.setattr(collection, "coverage", lambda *a, **k: calls.append(1) or {"predictions": len(calls)})
    st.cache_data.clear()
    try:
        first, again = daily_panel._coverage("k"), daily_panel._coverage("k")
        st.cache_data.clear()                              # what every panel button does after its job
        after_a_job = daily_panel._coverage("k")
    finally:
        st.cache_data.clear()
    assert first == again == {"predictions": 1} and after_a_job == {"predictions": 2}


def test_evidence_sides_read_records_and_frames_alike():
    from nba_edge.markets.evidence import _sides
    rows = pd.DataFrame([
        {"selection": "home", "snapshot_id": 9, "market_status": "complete", "no_vig_probability": 0.55,
         "decimal_odds": 1.7, "implied_probability": 0.588, "overround": 1.04},
        {"selection": "away", "snapshot_id": 9, "market_status": "complete", "no_vig_probability": 0.45,
         "decimal_odds": 2.2, "implied_probability": 0.455, "overround": 1.04}])
    assert _sides(rows) == _sides(rows.to_dict(orient="records"))
    assert _sides(rows)["complete"] and _sides(rows)["snapshot_id"] == 9
    assert _sides(rows.iloc[:1]) == _sides(rows.iloc[:1].to_dict(orient="records"))
    assert not _sides(rows.iloc[:1])["complete"]
    assert _sides(None) is None and _sides([]) is None and _sides(rows.iloc[0:0]) is None
