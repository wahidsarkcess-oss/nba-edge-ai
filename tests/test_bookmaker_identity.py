"""Bookmaker identity (provider + region + canonical bookmaker): the same brand from another source or region is
never merged. Temporary databases and synthetic snapshots only."""

from datetime import UTC, datetime, timedelta

import pytest

from nba_edge.db import get_connection
from nba_edge.totals import market_config as mc
from nba_edge.totals import markets as M

TIP = datetime(2031, 3, 1, 0, 30, tzinfo=UTC)
GAME = "0099900001"
NOW = TIP - timedelta(minutes=30)


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.mark.parametrize("provider,name,key,region", [
    ("the_odds_api", "unibet_uk", "the_odds_api:uk:Unibet", "uk"),
    ("the_odds_api", "betfair_sb_uk", "the_odds_api:uk:Betfair Sportsbook", "uk"),
    ("the_odds_api", "betway", "the_odds_api:-:Betway", None),
    ("the_odds_api", "pinnacle", "the_odds_api:-:Pinnacle", None),
    ("the_odds_api", "williamhill_us", "the_odds_api:us:Caesars", "us"),
    ("manual_csv", "Betway (GH)", "manual_csv:gh:Betway", "gh"),
    ("manual_csv", "SportyBet", "manual_csv:-:SportyBet", None),
    ("manual_csv", "unibet_uk", "manual_csv:-:Unibet", None),      # key suffixes are only read for the API provider
    ("nba_cdn", "FanDuel (US)", "nba_cdn:us:FanDuel", "us"),
])
def test_identity_keys(provider, name, key, region):
    ident = mc.bookmaker_identity(provider, name)
    assert ident["key"] == key and ident["region"] == region and ident["provider"] == provider
    assert ident["source_bookmaker"] == name and ident["bookmaker_name"] == key.rsplit(":", 1)[1]


def test_unknown_bookmaker_or_missing_provider_has_no_identity():
    assert mc.bookmaker_identity("the_odds_api", "marathonbet") is None
    assert mc.bookmaker_identity("the_odds_api", "unibet_fr") is None      # region keys are added only after review
    assert mc.bookmaker_identity(None, "pinnacle") is None and mc.bookmaker_identity("", "pinnacle") is None


def test_same_brand_from_other_sources_or_regions_has_different_identities():
    keys = {mc.bookmaker_identity(p, n)["key"] for p, n in (("the_odds_api", "betway"), ("manual_csv", "Betway (GH)"),
                                                            ("manual_csv", "Betway"), ("the_odds_api", "unibet_uk"),
                                                            ("manual_csv", "Unibet (FR)"))}
    assert len(keys) == 5


def test_reference_rank_orders_by_brand_then_identity():
    ks = ["manual_csv:-:Betway", "the_odds_api:-:Pinnacle", "the_odds_api:-:Betway", "x:-:Unlisted"]
    assert sorted(ks, key=mc.reference_rank) == ["the_odds_api:-:Pinnacle", "manual_csv:-:Betway",
                                                 "the_odds_api:-:Betway", "x:-:Unlisted"]


# ---------------------------------------------------------------- E1 reader: separation in a temporary database

@pytest.fixture
def idb(db_path, monkeypatch):
    books = {**mc.BOOKMAKERS, "Unibet": (*mc.BOOKMAKERS["Unibet"], "unibet_fr")}   # test-only reviewed region key
    monkeypatch.setattr(mc, "BOOKMAKERS", books)
    monkeypatch.setattr(mc, "_ALIAS", {a: c for c, al in books.items() for a in (c.lower(), *al)})
    with get_connection(db_path) as conn:
        conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                        home_team, away_team, status, updated_at) VALUES (?, '2030-31', '2031-02-28', ?, 1, 2,
                        'HHH', 'AAA', 'scheduled', ?)""", (GAME, _iso(TIP), _iso(TIP)))
    return db_path


def _snap(db, provider, book, line, over, under, captured):
    with get_connection(db) as conn:
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES (?, ?, 'success')",
                           (provider, _iso(captured))).lastrowid
        sid = conn.execute("""INSERT INTO odds_snapshots(refresh_id, provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                              created_at_utc) VALUES (?,?,?,?,?,?,?,1,'{}',?, 'mapped', ?)""",
                           (rid, provider, book, f"ev-{provider}", GAME, _iso(captured), _iso(TIP),
                            f"{provider}{book}{line}", _iso(captured))).lastrowid
        for sel, odds in (("over", over), ("under", under)):
            conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name,
                            selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                            VALUES (?,?,?, 'total','totals',?,?,?,?,?,?)""",
                         (sid, GAME, book, sel, line, odds, 1 / odds, _iso(captured), f"ev-{provider}"))
        conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) VALUES "
                     "(?,?,?, 'first_capture')", (sid, rid, _iso(captured)))
    return sid


def test_cross_provider_same_brand_is_not_merged(idb):
    api = _snap(idb, "the_odds_api", "betway", 221.5, 1.91, 1.91, NOW - timedelta(minutes=10))
    csv = _snap(idb, "manual_csv", "Betway (GH)", 223.5, 1.85, 1.97, NOW - timedelta(minutes=5))
    loaded = M.load_total_snapshots(GAME, idb, NOW)
    assert {k: [s["snapshot_id"] for s in v] for k, v in loaded["valid"].items()} == {
        "the_odds_api:-:Betway": [api], "manual_csv:gh:Betway": [csv]}
    sel = M.select_total_lines(GAME, _iso(NOW), idb, NOW)
    dec = {k: (v["decision"]["snapshot_id"], v["decision"]["line"]) for k, v in sel["bookmakers"].items()}
    # the newer CSV quote does NOT replace the API quote: both are kept, each with its own line
    assert dec == {"the_odds_api:-:Betway": (api, 221.5), "manual_csv:gh:Betway": (csv, 223.5)}
    e = sel["bookmakers"]["manual_csv:gh:Betway"]["decision"]
    assert (e["bookmaker_name"], e["provider"], e["region"], e["source_bookmaker"]) == \
        ("Betway", "manual_csv", "gh", "Betway (GH)")


def test_cross_region_same_brand_is_not_merged(idb):
    uk = _snap(idb, "the_odds_api", "unibet_uk", 222.5, 1.90, 1.92, NOW - timedelta(minutes=8))
    fr = _snap(idb, "the_odds_api", "unibet_fr", 224.0, 1.88, 1.94, NOW - timedelta(minutes=2))
    sel = M.select_total_lines(GAME, _iso(NOW), idb, NOW)
    assert {k: v["decision"]["snapshot_id"] for k, v in sel["bookmakers"].items()} == {
        "the_odds_api:uk:Unibet": uk, "the_odds_api:fr:Unibet": fr}
    ref = M.reference_line(sel)
    assert ref["bookmaker"] == "the_odds_api:fr:Unibet" and ref["snapshot_id"] == fr   # deterministic tie-break


def test_reference_prefers_brand_order_across_identities(idb):
    _snap(idb, "manual_csv", "SportyBet", 220.5, 1.9, 1.9, NOW - timedelta(minutes=3))
    p = _snap(idb, "the_odds_api", "pinnacle", 221.0, 1.93, 1.93, NOW - timedelta(minutes=20))
    ref = M.reference_line(M.select_total_lines(GAME, _iso(NOW), idb, NOW))
    assert ref["bookmaker"] == "the_odds_api:-:Pinnacle" and ref["snapshot_id"] == p


def test_unlisted_region_key_stays_rejected_with_its_provider(idb, monkeypatch):
    monkeypatch.setattr(mc, "_ALIAS", {k: v for k, v in mc._ALIAS.items() if k != "unibet_fr"})
    _snap(idb, "the_odds_api", "unibet_fr", 224.0, 1.88, 1.94, NOW - timedelta(minutes=2))
    loaded = M.load_total_snapshots(GAME, idb, NOW)
    assert loaded["valid"] == {}
    assert [(r["provider"], r["bookmaker"], r["reason"]) for r in loaded["rejected"]] == [
        ("the_odds_api", "unibet_fr", "unverified bookmaker")]
