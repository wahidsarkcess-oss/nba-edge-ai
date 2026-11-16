"""E5a: offline The Odds API adapter (NBA full-game totals). SYNTHETIC responses (tests/data) and temporary
databases only; no network access and no API key."""

import copy
import hashlib
import json
import socket
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.markets import ingest as I
from nba_edge.markets.providers import the_odds_api as T
from nba_edge.markets.providers.base import ProviderError
from nba_edge.totals import market_config as mc
from nba_edge.totals import markets as M

DATA = Path(__file__).parent / "data"
RETRIEVED = "2031-02-28T23:40:00Z"
NOW = datetime(2031, 2, 28, 23, 45, tzinfo=UTC)
FIXTURES = (("0099900101", "2031-03-01T00:30:00Z", "LAL", 1610612747, "BOS", 1610612738),
            ("0099900102", "2031-03-01T03:00:00Z", "LAC", 1610612746, "GSW", 1610612744))


def _raw(name):
    return (DATA / f"odds_api_nba_totals_{name}.json").read_bytes()


def _provider(name="valid", **kw):
    return T.TheOddsApiProvider(_raw(name), RETRIEVED, source_file=f"odds_api_nba_totals_{name}.json",
                                request=kw.pop("request", T.request_params(["pinnacle", "williamhill"])), **kw)


@pytest.fixture(autouse=True)
def no_network(monkeypatch):
    """Any attempt to open a network connection fails the test."""
    def refuse(*a, **k):
        raise AssertionError("network access attempted")
    monkeypatch.setattr(socket.socket, "connect", refuse)
    monkeypatch.setattr(socket, "create_connection", refuse)


@pytest.fixture
def adb(db_path):
    with get_connection(db_path) as conn:
        for gid, tip, h, hid, a, aid in FIXTURES:
            conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                            home_team, away_team, status, updated_at) VALUES (?, '2030-31', '2031-02-28', ?, ?, ?, ?, ?,
                            'scheduled', ?)""", (gid, tip, hid, aid, h, a, tip))
    return db_path


# ---------------------------------------------------------------- request and safety

def test_module_is_offline_only():
    src = Path(T.__file__).read_text(encoding="utf-8")
    for banned in ("import requests", "urllib", "http.client", "import socket", "httpx", "aiohttp", "apiKey="):
        assert banned not in src


def test_request_params_ask_for_full_game_totals_only_without_credentials():
    p = T.request_params(["pinnacle", "betway"])
    assert p == {"markets": "totals", "oddsFormat": "decimal", "dateFormat": "iso", "bookmakers": "pinnacle,betway"}
    assert not any("key" in k.lower() for k in p)
    for bad in ([], ["Pinnacle"], ["pinnacle", "pinnacle"], [f"b{i}" for i in range(11)], ["bet way"]):
        with pytest.raises(ValueError):
            T.request_params(bad)


@pytest.mark.parametrize("request_,match", [({"apiKey": "x"}, "credentials"), ({"oddsFormat": "american"}, "decimal"),
                                            ({"markets": "h2h,totals"}, "only markets=totals")])
def test_unsafe_request_metadata_is_refused(request_, match):
    with pytest.raises(ProviderError, match=match):
        T.TheOddsApiProvider(_raw("valid"), RETRIEVED, request=request_).fetch()


@pytest.mark.parametrize("retrieved", ["2031-02-28T23:40:00", "", None, "yesterday"])
def test_retrieval_time_needs_an_explicit_timezone(retrieved):
    with pytest.raises(T.InvalidRetrievalTime):
        T.TheOddsApiProvider(_raw("valid"), retrieved)


@pytest.mark.parametrize("body,match", [(b"not json", "not valid JSON"), (b'{"message": "quota"}', "not a list")])
def test_malformed_response_is_a_provider_error(body, match):
    with pytest.raises(ProviderError, match=match):
        T.TheOddsApiProvider(body, RETRIEVED).fetch()


# ---------------------------------------------------------------- parsing

def test_valid_response_one_event_per_game_and_bookmaker():
    p = _provider()
    events = p.fetch()
    assert p.rejected == [] and p.row_errors == []
    got = {(e.external_event_id[-1], e.bookmaker): [(q.selection, q.line, q.decimal_odds) for q in e.quotes]
           for e in events}
    assert got == {
        ("1", "pinnacle"): [("over", 228.5, 1.95), ("under", 228.5, 1.93)],
        ("1", "williamhill"): [("over", 228.0, 1.91), ("under", 228.0, 1.91)],
        ("1", "unibet_uk"): [("over", 229.5, 1.87), ("under", 229.5, 1.95)],   # source listed Under first
        ("1", "betfair_sb_uk"): [("over", 228.5, 1.9), ("under", 228.5, 1.9)],
        ("2", "pinnacle"): [("over", 221.0, 1.92), ("under", 221.0, 1.94)],
        ("2", "betway"): [("over", 220.5, 1.83), ("under", 220.5, 2.0)]}
    e = events[0]
    assert (e.provider, e.captured_at_utc, e.commence_time_utc) == ("the_odds_api", RETRIEVED, "2031-03-01T00:30:00Z")
    assert (e.home_team, e.home_team_id, e.away_team, e.away_team_id) == ("LAL", 1610612747, "BOS", 1610612738)
    clip = next(x for x in events if x.external_event_id.endswith("2"))
    assert (clip.home_team, clip.home_team_id) == ("LAC", 1610612746)       # "Los Angeles Clippers" alias
    assert all(q.market_key == "total" and q.market_name == "totals" for x in events for q in x.quotes)


def test_decimal_prices_and_points_are_converted_exactly():
    events = {(e.external_event_id[-1], e.bookmaker): e for e in _provider().fetch()}
    bw = events[("2", "betway")].quotes
    assert bw[1].decimal_odds == 2.0 and isinstance(bw[1].decimal_odds, float)       # JSON integer 2
    pin = events[("2", "pinnacle")].quotes
    assert pin[0].line == 221.0 and isinstance(pin[0].line, float)                    # JSON integer 221
    assert events[("1", "pinnacle")].quotes[0].decimal_odds == 1.95


def test_raw_payload_and_provenance_are_preserved():
    raw = _raw("valid")
    p = _provider()
    src = json.loads(raw)
    events = p.fetch()
    e = next(x for x in events if x.bookmaker == "unibet_uk")
    pl = e.raw_payload
    assert pl["response_sha256"] == hashlib.sha256(raw).hexdigest() == p.response_sha256
    assert pl["source_file"] == "odds_api_nba_totals_valid.json" and pl["source"] == T.SOURCE
    assert pl["request"] == T.request_params(["pinnacle", "williamhill"])
    assert pl["event"] == {k: src[0].get(k) for k in ("id", "sport_key", "sport_title", "commence_time", "home_team",
                                                      "away_team")}
    book = next(b for b in src[0]["bookmakers"] if b["key"] == "unibet_uk")
    assert pl["bookmaker"] == {"key": "unibet_uk", "title": "Unibet", "region": "uk", "last_update": None}
    assert pl["market"] == book["markets"][0]                       # verbatim, incl. provider last_update
    assert pl["market"]["last_update"] == "2031-02-28T23:39:30Z" != e.captured_at_utc   # kept separate


def test_no_moneyline_or_spread_contamination():
    events = _provider().fetch()
    bf = next(e for e in events if e.bookmaker == "betfair_sb_uk")
    assert [q.selection for q in bf.quotes] == ["over", "under"]
    assert bf.raw_payload["ignored_markets"] == ["h2h", "spreads"]
    text = json.dumps(bf.raw_payload)
    assert "-4.5" not in text and "1.62" not in text and '"h2h"' in text      # only the NAME of ignored markets
    assert {q.market_key for e in events for q in e.quotes} == {"total"}


def test_malformed_markets_are_rejected_with_reasons():
    p = _provider("invalid")
    events = p.fetch()
    reasons = {(r["event_id"], r["bookmaker"]): r["reason"] for r in p.rejected}
    assert reasons == {
        ("synthetic-bad-books", "pinnacle"): "incomplete over/under pair: missing Over",
        ("synthetic-bad-books", "williamhill"): "incomplete over/under pair: missing Under",
        ("synthetic-bad-books", "betway"): "mismatched lines",
        ("synthetic-bad-books", "onexbet"): "invalid price for over, under (need a decimal number > 1)",
        ("synthetic-bad-books", "unibet_uk"): "invalid price for over (need a decimal number > 1)",
        ("synthetic-bad-books", "betfair_sb_uk"): "invalid timestamp: market last_update: timestamp "
                                                  "'2031-02-28T23:39:00' has no timezone",
        ("synthetic-bad-books", "marathonbet"): "bookmaker not on the allowlist (review before adding)",
        ("synthetic-more-books", "pinnacle"): "invalid timestamp: market last_update is after our retrieval time",
        ("synthetic-more-books", "williamhill"): "no full-game totals market",
        ("synthetic-more-books", "betway"): "ambiguous: several totals markets",
        ("synthetic-more-books", "onexbet"): "outcome has a participant description (not a full-game total)",
        ("synthetic-more-books", "draftkings"): "line missing",
        ("synthetic-more-books", "betfair_sb_uk"): "unexpected outcome name(s) ['push']",
        ("synthetic-more-books", "fanduel"): "duplicate bookmaker in event",
        ("synthetic-unknown-team", None): "unknown home team 'Seattle SuperSonics'",
        ("synthetic-nickname-only", None): "unknown home team 'Lakers'",
        ("synthetic-naive-commence", None): "invalid timestamp: commence_time: timestamp '2031-03-01T00:00:00' has "
                                            "no timezone",
        ("synthetic-not-nba", None): "not an NBA event (sport_key 'basketball_wnba')",
        ("synthetic-same-team", None): "home and away team are the same",
    }
    assert sum(1 for r in p.rejected if r["bookmaker"] == "fanduel") == 2      # both copies rejected
    assert [(e.external_event_id, e.bookmaker) for e in events] == [("synthetic-more-books", "unibet_uk")]
    assert len(p.row_errors) == len(p.rejected)


def test_duplicate_events_are_all_rejected():
    p = _provider("duplicates")
    events = p.fetch()
    assert [r["reason"] for r in p.rejected] == ["duplicate event id in response"] * 2
    assert [e.external_event_id for e in events] == ["synthetic-unique"]


def test_fetch_is_repeatable():
    p = _provider()
    first = [(e.external_event_id, e.bookmaker, e.raw_payload) for e in p.fetch()]
    assert first == [(e.external_event_id, e.bookmaker, e.raw_payload) for e in p.fetch()]


# ---------------------------------------------------------------- through the EXISTING ingestion into a temp database

def test_ingest_stores_totals_only_with_identity_and_provenance(adb):
    p = _provider()
    rep = I.ingest(p, adb)
    assert rep["status"] == "success" and rep["snapshots_inserted"] == 6 and rep["quotes_inserted"] == 12
    assert rep["events_mapped"] == 2 and rep["events_unmapped"] == 0 and rep["row_errors"] == []
    q = read_sql("SELECT * FROM market_quotes", path=adb)
    assert set(q["market_key"]) == {"total"} and set(q["selection"]) == {"over", "under"}
    assert (q["implied_probability"] - 1 / q["decimal_odds"]).abs().max() < 1e-12
    s = read_sql("SELECT * FROM odds_snapshots ORDER BY snapshot_id", path=adb)
    assert set(s["provider"]) == {"the_odds_api"} and set(s["captured_at_utc"]) == {RETRIEVED}
    assert set(s["game_id"]) == {"0099900101", "0099900102"} and set(s["pre_tipoff"]) == {1}
    stored = json.loads(s.loc[s["bookmaker"] == "unibet_uk", "raw_payload"].iloc[0])
    assert stored["market"]["last_update"] == "2031-02-28T23:39:30Z" and stored["response_sha256"] == p.response_sha256
    sid = int(s.loc[s["bookmaker"] == "unibet_uk", "snapshot_id"].iloc[0])
    prov = M.snapshot_provenance([sid], adb)[sid]
    assert (prov["provider"], prov["source_file"], prov["source"]) == ("the_odds_api", "odds_api_nba_totals_valid.json",
                                                                       T.SOURCE)
    # E1 reads it per identity (provider + region + brand)
    loaded = M.load_total_snapshots("0099900101", adb, NOW)
    assert sorted(loaded["valid"]) == ["the_odds_api:-:Pinnacle", "the_odds_api:-:William Hill",
                                       "the_odds_api:uk:Betfair Sportsbook", "the_odds_api:uk:Unibet"]
    assert loaded["rejected"] == []
    sel = M.select_total_lines("0099900102", RETRIEVED, adb, NOW)
    assert {k: v["decision"]["line"] for k, v in sel["bookmakers"].items()} == {"the_odds_api:-:Pinnacle": 221.0,
                                                                                "the_odds_api:-:Betway": 220.5}


def test_reingesting_the_same_response_is_idempotent(adb):
    I.ingest(_provider(), adb)
    before = read_sql("SELECT * FROM odds_snapshots ORDER BY snapshot_id", path=adb)
    rep = I.ingest(_provider(), adb)
    assert rep["snapshots_inserted"] == 0 and rep["duplicates_skipped"] == 6
    after = read_sql("SELECT * FROM odds_snapshots ORDER BY snapshot_id", path=adb)
    assert before.equals(after)                                              # nothing overwritten or added
    obs = read_sql("SELECT kind, COUNT(*) n FROM odds_observations GROUP BY kind", path=adb)
    assert dict(zip(obs["kind"], obs["n"])) == {"first_capture": 6, "reconfirmed": 6}


def test_rejected_rows_are_reported_by_ingest_and_not_stored(adb):
    rep = I.ingest(_provider("invalid"), adb)
    assert rep["snapshots_inserted"] == 1 and rep["events_unmapped"] == 1 and rep["events_mapped"] == 0
    assert len(rep["row_errors"]) == 20
    stored = read_sql("SELECT bookmaker FROM odds_snapshots", path=adb)["bookmaker"].tolist()
    assert stored == ["unibet_uk"]                                           # the one valid pair (game unmapped)
    assert read_sql("SELECT game_id FROM odds_snapshots", path=adb)["game_id"].isna().all()


def _variant(mutate):
    data = json.loads(_raw("valid"))
    data = [copy.deepcopy(data[0])]
    mutate(data[0])
    return T.TheOddsApiProvider(json.dumps(data).encode(), RETRIEVED)


def test_map_event_safeguards_still_apply(adb):
    def reverse(e):
        e["home_team"], e["away_team"] = e["away_team"], e["home_team"]

    def far(e):
        e["commence_time"] = "2031-03-01T06:00:00Z"                          # 5.5 h from the fixture's tipoff
    for mutate, issue in ((reverse, "orientation_reversed"), (far, "no_fixture")):
        rep = I.ingest(_variant(mutate), adb)
        assert rep["events_mapped"] == 0 and rep["events_unmapped"] == 1
        types = set(read_sql("SELECT issue_type FROM market_mapping_issues", path=adb)["issue_type"])
        assert issue in types
    assert read_sql("SELECT game_id FROM odds_snapshots", path=adb)["game_id"].isna().all()
    assert M.load_total_snapshots("0099900101", adb, NOW)["valid"] == {}     # unmapped odds never reach the reader


def test_odds_api_and_csv_quotes_for_the_same_brand_stay_separate(adb):
    from nba_edge.markets.providers.csv_provider import CsvOddsProvider
    I.ingest(_provider(), adb)
    csv = ("event_id,game_id,commence_time_utc,home_team,away_team,bookmaker,market,selection,line,decimal_odds,"
           "captured_at_utc,source\n"
           "e1,0099900102,2031-03-01T03:00:00Z,LAC,GSW,Betway (GH),total,over,222.5,1.88,2031-02-28T23:42:00Z,synthetic\n"
           "e1,0099900102,2031-03-01T03:00:00Z,LAC,GSW,Betway (GH),total,under,222.5,1.94,2031-02-28T23:42:00Z,synthetic\n")
    rep = I.ingest(CsvOddsProvider(csv.encode(), "synthetic.csv"), adb)       # existing CSV path, unchanged
    assert rep["snapshots_inserted"] == 1
    sel = M.select_total_lines("0099900102", "2031-02-28T23:44:00Z", adb, NOW)
    lines = {k: v["decision"]["line"] for k, v in sel["bookmakers"].items()}
    assert lines == {"the_odds_api:-:Pinnacle": 221.0, "the_odds_api:-:Betway": 220.5, "manual_csv:gh:Betway": 222.5}


def test_retrieval_time_accepts_aware_datetime_and_is_ours_not_the_providers():
    p = T.TheOddsApiProvider(_raw("valid"), datetime(2031, 2, 28, 23, 40, tzinfo=UTC) + timedelta(seconds=7))
    events = p.fetch()
    assert {e.captured_at_utc for e in events} == {"2031-02-28T23:40:07Z"}
    assert {e.raw_payload["market"]["last_update"] for e in events} != {"2031-02-28T23:40:07Z"}


def test_documented_assumptions_are_listed_for_confirmation():
    assert set(T.ASSUMPTIONS) == {"totals_outcomes", "totals_point", "decimal_prices", "market_last_update",
                                  "team_names", "event_id"}
    assert T.TheOddsApiProvider.info.supported_markets == ("total",)
    from nba_edge.markets.providers import PROVIDERS
    assert "the_odds_api" not in PROVIDERS                                   # not registered for automatic refresh
    assert mc.bookmaker_identity("the_odds_api", "pinnacle")["key"] == "the_odds_api:-:Pinnacle"
