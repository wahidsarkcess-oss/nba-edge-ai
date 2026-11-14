"""Read-only betting-market ingestion, mapping, odds maths and model comparison."""

import sqlite3
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge.db import get_connection, read_sql
from nba_edge.fixtures import upsert_fixtures
from nba_edge.markets.compare import model_vs_market
from nba_edge.markets.ingest import confirm_mapping, import_csv, ingest, load_quotes, open_issues, refresh_status
from nba_edge.markets.odds_math import InvalidOdds, implied_probability, market_summary, overround, parse_decimal_odds
from nba_edge.markets.providers import CsvOddsProvider, NbaCdnOddsProvider, ProviderError
from nba_edge.tracker import load_predictions, record_prediction

BOS, LAL, NYK = 1610612738, 1610612747, 1610612752


def _iso(hours: float) -> str:
    return (datetime.now(UTC) + timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture
def mkt_db(db_path):
    """Fixtures: G1 LAL @ BOS in 5 h, G2 NYK @ BOS tomorrow; team names come from team_games."""
    with get_connection(db_path) as conn:
        for tid, ab, name in ((BOS, "BOS", "Boston Celtics"), (LAL, "LAL", "Los Angeles Lakers"),
                              (NYK, "NYK", "New York Knicks")):
            # complete seed rows (one past game BOS-LAL-NYK round) so every page renders realistic data
            conn.execute("INSERT INTO team_games(game_id, team_id, season, team_abbreviation, team_name, game_date, "
                         "is_home, wl, pts, fgm, fga, fg3m, fg3a, ftm, fta, oreb, dreb, reb, ast, stl, blk, tov, pf, "
                         "min, row_hash) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                         (f"seed{tid}", tid, "2029-30", ab, name, "2029-11-01", 1, "W", 110, 40, 85, 12, 33, 18, 22,
                          10, 34, 44, 25, 7, 5, 13, 19, 240, "x"))
    rows = [("0022600901", BOS, LAL, "BOS", "LAL", _iso(5)), ("0022600902", BOS, NYK, "BOS", "NYK", _iso(30))]
    upsert_fixtures(pd.DataFrame([{
        "game_id": g, "season": "2029-30", "game_date": t[:10], "tipoff_utc": t, "home_team_id": h, "away_team_id": a,
        "home_team": hh, "away_team": aa, "status": "scheduled", "status_text": "", "home_score": None,
        "away_score": None, "arena": "X", "is_neutral": 0, "game_type": "regular", "source": "test",
        "updated_at": _iso(0)} for g, h, a, hh, aa, t in rows]), db_path)
    return db_path


def _cdn_payload(game_id="0022600901", home=BOS, away=LAL, ml=("1.50", "2.70"), spread=("-4.5", "4.5"),
                 book="TestBook", country="US"):
    return {"games": [{"gameId": game_id, "sr_id": "sr:match:1", "homeTeamId": str(home), "awayTeamId": str(away),
                       "markets": [
                           {"name": "2way", "odds_type_id": 1, "group_name": "regular", "books": [
                               {"id": "b1", "name": book, "countryCode": country, "outcomes": [
                                   {"type": "home", "odds": ml[0]}, {"type": "away", "odds": ml[1]}]}]},
                           {"name": "spread", "odds_type_id": 4, "group_name": "regular", "books": [
                               {"id": "b1", "name": book, "countryCode": country, "outcomes": [
                                   {"type": "home", "odds": "1.91", "spread": spread[0]},
                                   {"type": "away", "odds": "1.91", "spread": spread[1]}]}]}]}]}


def _csv(rows: list[dict]) -> bytes:
    cols = ["event_id", "game_id", "commence_time_utc", "home_team", "away_team", "bookmaker", "market", "selection",
            "line", "decimal_odds", "captured_at_utc", "source"]
    return pd.DataFrame(rows, columns=cols).fillna("").to_csv(index=False).encode()


def _row(**kw):
    base = {"event_id": "", "game_id": "", "commence_time_utc": "", "home_team": "BOS", "away_team": "LAL",
            "bookmaker": "CsvBook", "market": "moneyline", "selection": "home", "line": "", "decimal_odds": "1.80",
            "captured_at_utc": _iso(-1), "source": "test"}
    base.update(kw)
    return base


# ---------------------------------------------------------------- 9. odds maths

def test_implied_overround_and_no_vig():
    assert implied_probability(2.0) == 0.5
    assert overround([1.909, 1.909]) == pytest.approx(2 / 1.909)
    s = market_summary("moneyline", {"home": {"decimal_odds": 1.5, "line": None},
                                     "away": {"decimal_odds": 2.7, "line": None}})
    imp_h, imp_a = 1 / 1.5, 1 / 2.7
    assert s["status"] == "complete" and s["overround"] == pytest.approx(imp_h + imp_a)
    assert s["no_vig"]["home"] == pytest.approx(imp_h / (imp_h + imp_a))
    assert sum(s["no_vig"].values()) == pytest.approx(1.0)
    assert s["implied"]["home"] == pytest.approx(imp_h)  # raw implied kept separate from no-vig


# ---------------------------------------------------------------- 3. invalid odds

@pytest.mark.parametrize("bad", ["1.0", "0.95", "-2", "abc", "", "inf"])
def test_invalid_decimal_odds_rejected(bad):
    with pytest.raises(InvalidOdds):
        parse_decimal_odds(bad)


def test_invalid_odds_rejected_at_ingestion(mkt_db):
    r = ingest(NbaCdnOddsProvider(payload=_cdn_payload(ml=("1.00", "2.70"))), mkt_db)
    assert r["quotes_rejected"] == 1
    q = load_quotes(mkt_db)
    assert not ((q["market_key"] == "moneyline") & (q["selection"] == "home")).any()
    assert "invalid_odds" in set(open_issues(mkt_db)["issue_type"])
    snap = read_sql("SELECT import_status, raw_payload FROM odds_snapshots", path=mkt_db).iloc[0]
    assert snap["import_status"] == "partial" and "_rejected_quotes" in snap["raw_payload"]
    with pytest.raises(sqlite3.IntegrityError):  # database-level guard as well
        with get_connection(mkt_db) as conn:
            conn.execute("INSERT INTO market_quotes(snapshot_id, bookmaker, market_key, market_name, selection, "
                         "decimal_odds, implied_probability, captured_at_utc, source_event_id) "
                         "VALUES (1,'b','moneyline','x','home',0.9,0.5,'t','e')")


# ---------------------------------------------------------------- 4. missing selections

def test_missing_selection_is_incomplete_and_no_vig_not_computed(mkt_db):
    s = market_summary("moneyline", {"home": {"decimal_odds": 1.5, "line": None}})
    assert s["status"] == "incomplete" and s["no_vig"] is None and s["overround"] is None and s["missing"] == ["away"]
    r = import_csv(_csv([_row(commence_time_utc=_iso(5))]), "one_side.csv", mkt_db)
    assert r["quotes_inserted"] == 1  # only the supplied selection; the other is not invented
    mv = model_vs_market(mkt_db)
    assert mv.empty  # no prediction yet
    sp = market_summary("spread", {"home": {"decimal_odds": 1.9, "line": -4.5}, "away": {"decimal_odds": 1.9, "line": 3.5}})
    assert sp["status"] == "inconsistent" and sp["no_vig"] is None


# ---------------------------------------------------------------- 1 / 2 / 5. ingestion, duplicates, orientation

def test_successful_ingestion_and_orientation(mkt_db):
    r = ingest(NbaCdnOddsProvider(payload=_cdn_payload()), mkt_db)
    assert (r["status"], r["events_received"], r["events_mapped"], r["snapshots_inserted"]) == ("success", 1, 1, 1)
    q = load_quotes(mkt_db)
    assert set(q["effective_game_id"]) == {"0022600901"} and len(q) == 4
    ml = q[q["market_key"] == "moneyline"].set_index("selection")
    assert ml.loc["home", "decimal_odds"] == 1.5 and ml.loc["away", "decimal_odds"] == 2.7  # BOS home price
    sp = q[q["market_key"] == "spread"].set_index("selection")
    assert sp.loc["home", "line"] == -4.5 and sp.loc["away", "line"] == 4.5
    assert q["bookmaker"].iloc[0] == "TestBook (US)"
    snap = read_sql("SELECT * FROM odds_snapshots", path=mkt_db).iloc[0]
    assert snap["pre_tipoff"] == 1 and snap["provider"] == "nba_cdn" and "gameId" in snap["raw_payload"]


def test_repeated_import_creates_no_duplicates(mkt_db):
    p = _cdn_payload()
    ingest(NbaCdnOddsProvider(payload=p), mkt_db)
    r2 = ingest(NbaCdnOddsProvider(payload=p), mkt_db)
    assert (r2["snapshots_inserted"], r2["duplicates_skipped"], r2["quotes_inserted"]) == (0, 1, 0)
    data = _csv([_row(commence_time_utc=_iso(5)), _row(commence_time_utc=_iso(5), selection="away", decimal_odds="2.1")])
    import_csv(data, "a.csv", mkt_db)
    r4 = import_csv(data, "a.csv", mkt_db)
    assert r4["snapshots_inserted"] == 0 and r4["duplicates_skipped"] == 1
    assert read_sql("SELECT COUNT(*) n FROM odds_snapshots", path=mkt_db)["n"][0] == 2


def test_reversed_orientation_is_never_attached(mkt_db):
    r = ingest(NbaCdnOddsProvider(payload=_cdn_payload(home=LAL, away=BOS)), mkt_db)  # game id says BOS home
    assert r["events_mapped"] == 0
    assert load_quotes(mkt_db)["effective_game_id"].isna().all()
    assert "orientation_mismatch" in set(open_issues(mkt_db)["issue_type"])
    import_csv(_csv([_row(home_team="LAL", away_team="BOS", commence_time_utc=_iso(5))]), "rev.csv", mkt_db)
    assert "orientation_reversed" in set(open_issues(mkt_db)["issue_type"])


# ---------------------------------------------------------------- 6 / 7 / 13. ambiguous, wrong ids, review

def test_ambiguous_fixture_not_auto_mapped(mkt_db):
    t = _iso(5)
    upsert_fixtures(pd.DataFrame([{"game_id": "0022600999", "season": "2029-30", "game_date": t[:10],
                                   "tipoff_utc": _iso(6), "home_team_id": BOS, "away_team_id": LAL,
                                   "home_team": "BOS", "away_team": "LAL", "status": "scheduled", "status_text": "",
                                   "home_score": None, "away_score": None, "arena": "X", "is_neutral": 0,
                                   "game_type": "regular", "source": "test", "updated_at": t}]), mkt_db)
    r = import_csv(_csv([_row(commence_time_utc=t)]), "amb.csv", mkt_db)
    assert r["events_mapped"] == 0 and "ambiguous" in set(open_issues(mkt_db)["issue_type"])


def test_team_names_alone_never_match(mkt_db):
    r = import_csv(_csv([_row(commence_time_utc=_iso(24 * 9))]), "far.csv", mkt_db)  # right teams, wrong day
    assert r["events_mapped"] == 0 and "no_fixture" in set(open_issues(mkt_db)["issue_type"])


def test_incorrect_game_id_rejected(mkt_db):
    r = ingest(NbaCdnOddsProvider(payload=_cdn_payload(game_id="0022600902")), mkt_db)  # 902 is NYK @ BOS
    assert r["events_mapped"] == 0 and "game_id_team_mismatch" in set(open_issues(mkt_db)["issue_type"])
    r2 = ingest(NbaCdnOddsProvider(payload=_cdn_payload(game_id="0099999999")), mkt_db)
    assert r2["events_mapped"] == 0 and "unknown_game_id" in set(open_issues(mkt_db)["issue_type"])
    assert load_quotes(mkt_db)["effective_game_id"].isna().all()


def test_unmatched_events_listed_and_manual_mapping_requires_confirmation(mkt_db):
    import_csv(_csv([_row(event_id="EXT1", commence_time_utc=_iso(9))]), "u.csv", mkt_db)  # outside 3 h window
    iss = open_issues(mkt_db)
    assert list(iss["external_event_id"]) == ["EXT1"]
    with pytest.raises(ValueError):
        confirm_mapping("manual_csv", "EXT1", "0022600901", "LAL", "BOS", _iso(5)[:10], db_path=mkt_db)  # reversed
    with pytest.raises(ValueError):
        confirm_mapping("manual_csv", "EXT1", "0022600901", "BOS", "LAL", "1999-01-01", db_path=mkt_db)  # wrong date
    confirm_mapping("manual_csv", "EXT1", "0022600901", "BOS", "LAL", _iso(5)[:10], "checked", db_path=mkt_db)
    assert open_issues(mkt_db).empty
    q = load_quotes(mkt_db)
    assert set(q["effective_game_id"]) == {"0022600901"} and set(q["mapping"]) == {"manual"}
    m = read_sql("SELECT * FROM market_event_mappings", path=mkt_db).iloc[0]
    assert m["confirmed_at_utc"].endswith("Z") and m["note"] == "checked"
    assert read_sql("SELECT game_id FROM odds_snapshots", path=mkt_db)["game_id"].isna().all()  # snapshot untouched


# ---------------------------------------------------------------- 8 / 11. history preserved, provider failure

def test_historical_snapshots_immutable_and_new_odds_appended(mkt_db):
    ingest(NbaCdnOddsProvider(payload=_cdn_payload(ml=("1.50", "2.70"))), mkt_db)
    first = read_sql("SELECT * FROM odds_snapshots", path=mkt_db)
    ingest(NbaCdnOddsProvider(payload=_cdn_payload(ml=("1.45", "2.85"))), mkt_db)  # line moved
    snaps = read_sql("SELECT * FROM odds_snapshots ORDER BY snapshot_id", path=mkt_db)
    assert len(snaps) == 2
    pd.testing.assert_frame_equal(snaps.iloc[[0]].reset_index(drop=True), first)
    for sql in ("UPDATE odds_snapshots SET raw_payload='x'", "DELETE FROM odds_snapshots",
                "UPDATE market_quotes SET decimal_odds=9", "DELETE FROM market_quotes"):
        with pytest.raises(sqlite3.IntegrityError):
            with get_connection(mkt_db) as conn:
                conn.execute(sql)


def test_provider_failure_keeps_existing_records(mkt_db):
    ingest(NbaCdnOddsProvider(payload=_cdn_payload()), mkt_db)
    before = read_sql("SELECT COUNT(*) n FROM market_quotes", path=mkt_db)["n"][0]

    class Broken(NbaCdnOddsProvider):
        def _get(self):
            raise ProviderError("NBA CDN odds request failed: timeout")
    r = ingest(Broken(), mkt_db)
    assert r["status"] == "failed" and "timeout" in r["error"]
    assert read_sql("SELECT COUNT(*) n FROM market_quotes", path=mkt_db)["n"][0] == before
    st_ = refresh_status(mkt_db)
    assert st_["latest_failed"] and st_["last_success"] is not None and st_["last_failure"]["error"]
    bad = ingest(NbaCdnOddsProvider(payload={"unexpected": 1}), mkt_db)
    assert bad["status"] == "failed"


def test_rate_limit(mkt_db, monkeypatch):
    from nba_edge.markets.ingest import RateLimited, check_rate_limit
    ingest(NbaCdnOddsProvider(payload=_cdn_payload()), mkt_db)
    with pytest.raises(RateLimited):
        check_rate_limit("nba_cdn", mkt_db)
    monkeypatch.setenv("NBA_EDGE_ODDS_MIN_INTERVAL", "0")
    check_rate_limit("nba_cdn", mkt_db)


# ---------------------------------------------------------------- 12. UTC

def test_timestamps_stored_in_utc(mkt_db):
    import_csv(_csv([_row(commence_time_utc="2026-11-14T19:30:00-05:00", captured_at_utc="2026-11-14T12:00:00-05:00",
                          event_id="TZ")]), "tz.csv", mkt_db)
    q = read_sql("SELECT captured_at_utc FROM market_quotes", path=mkt_db)
    assert q["captured_at_utc"].iloc[0] == "2026-11-14T17:00:00Z"
    iss = read_sql("SELECT commence_time_utc FROM market_mapping_issues", path=mkt_db)
    assert iss["commence_time_utc"].iloc[0] == "2026-11-15T00:30:00Z"
    ingest(NbaCdnOddsProvider(payload=_cdn_payload()), mkt_db)
    for col in ("captured_at_utc", "created_at_utc"):
        assert read_sql(f"SELECT {col} FROM odds_snapshots", path=mkt_db)[col].str.endswith("Z").all()
    p = CsvOddsProvider(_csv([_row(commence_time_utc="2026-11-14 19:30", captured_at_utc="2026-11-14 12:00")]))
    p.fetch()
    assert any("no timezone" in e for e in p.row_errors)  # naive timestamps are rejected, not guessed


# ---------------------------------------------------------------- 10 / 14. comparisons

def _pred(db, gid="0022600901", p_home=0.62):
    return record_prediction({"version": "v004_test", "model_kind": "production", "game_date": "2029-11-01",
                              "home_team_id": BOS, "away_team_id": LAL, "home_team": "BOS", "away_team": "LAL",
                              "home_win_prob": p_home, "away_win_prob": 1 - p_home, "pred_home_pts": 110.0,
                              "pred_away_pts": 105.0, "pred_total": 215.0, "pred_margin": 5.0, "intervals": {},
                              "lineup": {"complete": False, "notes": []}}, game_id=gid, db_path=db)


def test_model_vs_market_reads_without_modifying_predictions(mkt_db):
    _pred(mkt_db)
    before = load_predictions(mkt_db)
    ingest(NbaCdnOddsProvider(payload=_cdn_payload()), mkt_db)
    mv = model_vs_market(mkt_db)
    pd.testing.assert_frame_equal(load_predictions(mkt_db), before)
    r = mv.iloc[0]
    imp_h, imp_a = 1 / 1.5, 1 / 2.7
    assert r["market"] == "moneyline" and r["model_home_prob"] == 0.62
    assert r["implied_home_prob"] == pytest.approx(imp_h)
    assert r["no_vig_home_prob"] == pytest.approx(imp_h / (imp_h + imp_a))
    assert r["diff_pp_vs_no_vig"] == pytest.approx((0.62 - imp_h / (imp_h + imp_a)) * 100)


def test_only_equivalent_markets_compared(mkt_db):
    _pred(mkt_db)
    data = _csv([_row(commence_time_utc=_iso(5), market="spread", selection="home", line="-4.5", decimal_odds="1.9"),
                 _row(commence_time_utc=_iso(5), market="spread", selection="away", line="4.5", decimal_odds="1.9"),
                 _row(commence_time_utc=_iso(5), market="total", selection="over", line="221.5", decimal_odds="1.9"),
                 _row(commence_time_utc=_iso(5), market="total", selection="under", line="221.5", decimal_odds="1.9")])
    import_csv(data, "lines.csv", mkt_db)
    mv = model_vs_market(mkt_db)
    assert mv["bookmaker"].isna().all() and "no pre-tipoff moneyline" in mv["note"].iloc[0]


def test_post_tipoff_odds_never_compared(mkt_db):
    _pred(mkt_db)
    late = _iso(6)  # after the 5 h tipoff
    import_csv(_csv([_row(commence_time_utc=_iso(5), captured_at_utc=late),
                     _row(commence_time_utc=_iso(5), captured_at_utc=late, selection="away", decimal_odds="2.1")]),
               "late.csv", mkt_db)
    mv = model_vs_market(mkt_db)
    assert mv["bookmaker"].isna().all() and "post-tipoff" in mv["note"].iloc[0]


# ---------------------------------------------------------------- UI

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")


@pytest.fixture
def _clear():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _page(name):
    at = AppTest.from_file(APP, default_timeout=120)
    at.run()
    at.switch_page(f"app_pages/{name}.py").run()
    assert not at.exception, at.exception
    return at


@pytest.mark.parametrize("page", ["markets_dashboard", "odds_explorer", "model_vs_market", "mapping_review"])
def test_market_pages_render_empty(db_path, _clear, page):
    _page(page)


def test_market_pages_with_data(mkt_db, _clear, monkeypatch):
    _pred(mkt_db)
    ingest(NbaCdnOddsProvider(payload=_cdn_payload()), mkt_db)
    import_csv(_csv([_row(event_id="EXT9", commence_time_utc=_iso(40))]), "u.csv", mkt_db)
    at = _page("model_vs_market")
    assert "not a betting recommendation" in " ".join(str(w.proto) for w in at.warning)
    assert len(at.dataframe) == 1
    at = _page("mapping_review")
    assert any("EXT9" in set(d.value.get("external_event_id", [])) for d in at.dataframe)
    at = _page("odds_explorer")
    assert len(at.dataframe) >= 1
    monkeypatch.setattr("nba_edge.markets.providers.nba_cdn.NbaCdnOddsProvider._get",
                        lambda self: (_ for _ in ()).throw(ProviderError("offline")))
    monkeypatch.setenv("NBA_EDGE_ODDS_MIN_INTERVAL", "0")
    at = _page("markets_dashboard")
    at.button(key="btn_odds_refresh").click().run()
    assert not at.exception
    text = " ".join(str(e.proto) for k in ("error", "warning") for e in getattr(at, k))
    assert "offline" in text and "latest refresh failed" in text
    assert read_sql("SELECT COUNT(*) n FROM odds_snapshots", path=mkt_db)["n"][0] >= 2  # nothing deleted
