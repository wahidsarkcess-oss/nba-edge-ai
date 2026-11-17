"""Model vs Market Totals engine and page. Temporary databases, SYNTHETIC projections and synthetic quotes from
fictional allowlisted bookmakers only. Read-only behaviour is checked explicitly."""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge.db import get_connection
from nba_edge.totals import market_config as mc
from nba_edge.totals import model_market as MM
from nba_edge.totals import schema as totals_schema

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
TIP = datetime(2031, 3, 1, 0, 30, tzinfo=UTC)
PRED_AT = TIP - timedelta(hours=6)
NOW = PRED_AT + timedelta(minutes=30)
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
def mdb(db_path):
    with get_connection(db_path) as conn:
        totals_schema.apply(conn, _iso(PRED_AT))
        for gid, tip, hid, h, aid, a in (("G1", TIP, 1, "HHH", 2, "AAA"), ("G2", TIP + timedelta(hours=1), 3, "CCC",
                                                                         4, "DDD")):
            conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                            home_team, away_team, status, updated_at) VALUES (?, '2030-31', '2031-02-28', ?, ?, ?, ?,
                            ?, 'scheduled', ?)""", (gid, _iso(tip), hid, aid, h, a, _iso(tip)))
    return db_path


def _totals_pred(db, total, *, game="G1", at=PRED_AT, version="t002_test", teams=(1, 2), margin=4.0):
    hp, ap = (total + margin) / 2, (total - margin) / 2
    row = {"game_id": game, "game_date": "2031-02-28", "tipoff_utc": _iso(TIP), "home_team_id": teams[0],
           "away_team_id": teams[1], "home_team": "HHH", "away_team": "AAA", "created_at_utc": _iso(at),
           "model_name": "totals:test", "model_version": version, "model_artifact": "x", "model_artifact_sha256": "0" * 64,
           "pred_home_pts": hp, "pred_away_pts": ap, "pred_total": total, "pred_margin": margin, "interval_level": 0.8,
           "total_lo": total - 15, "total_hi": total + 15, "margin_lo": margin - 10, "margin_hi": margin + 10,
           "home_lo": hp - 10, "home_hi": hp + 10, "away_lo": ap - 10, "away_hi": ap + 10, "residual_sd": 15.0,
           "distribution_method": "empirical", "distribution_json": "{}"}
    with get_connection(db) as conn:
        return conn.execute(f"INSERT INTO totals_predictions({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                            tuple(row.values())).lastrowid


def _winner_pred(db, total, *, game="G1", at=PRED_AT, version="v004_test", settled=None):
    with get_connection(db) as conn:
        return conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date,
                               home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob,
                               pred_home_pts, pred_away_pts, pred_total, pred_margin, actual_home_pts, actual_away_pts)
                               VALUES (?,?,?, 'production', '2031-02-28', 1, 2, 'HHH', 'AAA', 0.6, 0.4, ?, ?, ?, 2,
                               ?, ?)""",
                            (game, at.isoformat(), version, None if total is None else total / 2 + 1,
                             None if total is None else total / 2 - 1, total,
                             settled[0] if settled else None, settled[1] if settled else None)).lastrowid


def _snap(db, line, over=1.91, under=1.91, *, game="G1", book="Test Book A", captured=PRED_AT - timedelta(minutes=10),
          observed=(), stored=None):
    """One snapshot as ingestion stores it: each observation belongs to a refresh run at that time. ``stored`` =
    when the snapshot was imported (default: at capture), e.g. later for a CSV file imported after the fact."""
    _N["n"] += 1
    stored = stored or captured
    with get_connection(db) as conn:
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                           "('synthetic', ?, 'success')", (_iso(stored),)).lastrowid
        sid = conn.execute("""INSERT INTO odds_snapshots(refresh_id, provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                              created_at_utc) VALUES (?, 'synthetic',?,?,?,?,?,1,'{}',?, 'mapped', ?)""",
                           (rid, book, f"ev-{game}", game, _iso(captured), _iso(TIP), f"h{_N['n']}",
                            _iso(stored))).lastrowid
        for sel, odds in (("over", over), ("under", under)):
            if odds is not None:
                conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name,
                                selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                                VALUES (?,?,?, 'total','totals',?,?,?,?,?,?)""",
                             (sid, game, book, sel, line, odds, 1 / odds, _iso(captured), f"ev-{game}"))
        conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) VALUES "
                     "(?,?,?, 'first_capture')", (sid, rid, _iso(captured)))
        for t in observed:
            r2 = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                              "('synthetic', ?, 'success')", (_iso(t),)).lastrowid
            conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) VALUES "
                         "(?,?,?, 'reconfirmed')", (sid, r2, _iso(t)))
    return sid


def _cmp(db, **kw):
    return MM.compare(db, now=NOW, **kw)


# ---------------------------------------------------------------- differences and labels

@pytest.mark.parametrize("total,line,edge,label", [(228.4, 223.5, 4.9, MM.ABOVE), (217.2, 221.5, -4.3, MM.BELOW),
                                                   (221.0, 221.5, -0.5, MM.ALIGNED), (223.5, 221.5, 2.0, MM.ALIGNED)])
def test_difference_and_neutral_labels(mdb, total, line, edge, label):
    _totals_pred(mdb, total)
    _snap(mdb, line)
    [r] = _cmp(mdb)["comparisons"].to_dict(orient="records")
    assert r["model_edge"] == pytest.approx(edge) and r["label"] == label
    assert (r["source"], r["model_version"], r["line"], r["pred_total"]) == ("totals_model", "t002_test", line, total)


def test_alignment_threshold_is_configurable(mdb, monkeypatch):
    _totals_pred(mdb, 224.0)
    _snap(mdb, 221.5)
    assert _cmp(mdb)["comparisons"]["label"].iloc[0] == MM.ABOVE                 # 2.5 > default 2.0
    monkeypatch.setenv(MM.ALIGNMENT_ENV, "3")
    out = _cmp(mdb)
    assert out["threshold"] == 3.0 and out["comparisons"]["label"].iloc[0] == MM.ALIGNED
    monkeypatch.setenv(MM.ALIGNMENT_ENV, "-1")
    with pytest.raises(ValueError):
        _cmp(mdb)


# ---------------------------------------------------------------- lines and bookmakers

def test_bookmakers_and_lines_stay_separate_and_best_prices_use_exact_lines(mdb):
    _totals_pred(mdb, 226.0)
    _snap(mdb, 221.5, 1.95, 1.87, book="Test Book A")
    _snap(mdb, 221.5, 1.90, 1.93, book="Test Book B")
    _snap(mdb, 222.5, 2.05, 1.78, book="Test Book C")
    out = _cmp(mdb)
    rows = out["comparisons"].set_index("bookmaker")
    assert len(rows) == 3 and rows.loc["synthetic:-:Test Book C", "model_edge"] == pytest.approx(3.5)
    best = out["best"].set_index("line")
    assert (best.loc[221.5, "best_over"], best.loc[221.5, "best_over_by"]) == (1.95, "synthetic:-:Test Book A")
    assert (best.loc[221.5, "best_under"], best.loc[221.5, "verified_bookmakers"]) == (1.93, 2)
    assert (best.loc[222.5, "best_over"], best.loc[222.5, "verified_bookmakers"]) == (2.05, 1)   # never mixed


def test_unverified_bookmakers_are_excluded(mdb):
    _totals_pred(mdb, 226.0)
    _snap(mdb, 221.5, book="Test Book A")
    _snap(mdb, 220.5, 2.5, 2.5, book="Unlisted Book")
    out = _cmp(mdb)
    assert list(out["comparisons"]["bookmaker"]) == ["synthetic:-:Test Book A"]
    assert out["best"]["verified_bookmakers"].tolist() == [1]


# ---------------------------------------------------------------- missing data and timing

def test_missing_projection_is_reported_not_compared(mdb):
    _winner_pred(mdb, None)
    _snap(mdb, 221.5)
    out = _cmp(mdb)
    assert out["comparisons"].empty and out["unmatched"]["reason"].tolist() == ["missing model projection"]


def test_missing_bookmaker_odds(mdb):
    _totals_pred(mdb, 226.0)
    _snap(mdb, 221.5, over=None)                                          # incomplete pair is not a market
    out = _cmp(mdb)
    assert out["comparisons"].empty
    assert out["unmatched"]["reason"].iloc[0].startswith("no decision-time bookmaker line")


def test_stale_market_is_not_used(mdb):
    _totals_pred(mdb, 226.0)
    _snap(mdb, 221.5, captured=PRED_AT - timedelta(hours=2))
    out = _cmp(mdb)
    assert out["comparisons"].empty and "stale" in out["unmatched"]["reason"].iloc[0]


def test_odds_observed_after_the_prediction_are_never_compared(mdb):
    _totals_pred(mdb, 226.0)
    _snap(mdb, 221.5, captured=PRED_AT + timedelta(minutes=5))
    _snap(mdb, 223.5, book="Test Book B", captured=PRED_AT - timedelta(minutes=40),
          observed=(PRED_AT + timedelta(minutes=10),))                     # re-observed only after the prediction
    out = _cmp(mdb)
    [r] = out["comparisons"].to_dict(orient="records")
    assert r["bookmaker"] == "synthetic:-:Test Book B" and r["observed_at_utc"] == _iso(PRED_AT - timedelta(minutes=40))
    assert r["age_at_prediction_min"] == 40.0


def test_prediction_after_tipoff_and_fixture_mismatch_are_excluded(mdb):
    _totals_pred(mdb, 226.0, at=TIP + timedelta(minutes=1))
    _totals_pred(mdb, 226.0, teams=(2, 1), at=PRED_AT + timedelta(seconds=1))
    _totals_pred(mdb, 226.0, game="NOPE", at=PRED_AT + timedelta(seconds=2))
    _snap(mdb, 221.5)
    reasons = sorted(_cmp(mdb)["unmatched"]["reason"])
    assert reasons == ["fixture mismatch (teams differ from the stored fixture)", "fixture not found",
                       "prediction made at or after tipoff"]
    assert _cmp(mdb)["comparisons"].empty


def test_duplicate_observations_do_not_duplicate_comparisons(mdb):
    _totals_pred(mdb, 226.0)
    _snap(mdb, 221.5, captured=PRED_AT - timedelta(minutes=30),
          observed=(PRED_AT - timedelta(minutes=20), PRED_AT - timedelta(minutes=10)))
    [r] = _cmp(mdb)["comparisons"].to_dict(orient="records")
    assert r["observed_at_utc"] == _iso(PRED_AT - timedelta(minutes=10))


def test_model_versions_and_sources_are_identified_separately(mdb):
    _totals_pred(mdb, 226.0, version="t002_a")
    _totals_pred(mdb, 230.0, version="t003_b", at=PRED_AT + timedelta(seconds=5))
    _winner_pred(mdb, 218.0, version="v004_x")
    _snap(mdb, 221.5)
    c = _cmp(mdb)["comparisons"]
    assert sorted(zip(c["source"], c["model_version"], c["model_edge"])) == [
        ("totals_model", "t002_a", 4.5), ("totals_model", "t003_b", 8.5), ("winner_engine", "v004_x", -3.5)]
    assert set(c["source_label"]) == set(MM.SOURCES.values())


# ---------------------------------------------------------------- history

def test_no_valid_settlements_gives_empty_history(mdb):
    _totals_pred(mdb, 226.0)
    _snap(mdb, 221.5)
    h = _cmp(mdb)["history"]
    assert h["model"] == [] and h["model_vs_market"] == []


def test_history_uses_only_settled_valid_records(mdb):
    _winner_pred(mdb, 220.0, settled=(115, 110))                          # actual 225 -> error -5
    _winner_pred(mdb, 230.0, game="G2", settled=(120, 108))                # fixture mismatch (G2 teams are 3/4)
    _snap(mdb, 222.5)
    h = _cmp(mdb)["history"]
    assert h["model"] == [{"source": "winner_engine", "source_label": MM.SOURCES["winner_engine"],
                           "model_version": "v004_test", "n": 1, "mae": 5.0, "rmse": 5.0, "bias": -5.0}]
    [mm] = h["model_vs_market"]
    assert (mm["comparisons"], mm["games"], mm["model_mae"], mm["market_mae"]) == (1, 1, 5.0, 2.5)


def test_totals_model_history_uses_final_settlements_only(mdb):
    pid = _totals_pred(mdb, 226.0)
    with get_connection(mdb) as conn:
        conn.execute("""INSERT INTO totals_settlements(prediction_id, settled_at_utc, outcome, actual_home_pts,
                        actual_away_pts, actual_total, actual_margin) VALUES (?, ?, 'final', 112, 108, 220, 4)""",
                     (pid, _iso(TIP + timedelta(days=1))))
    [m] = _cmp(mdb)["history"]["model"]
    assert (m["source"], m["n"], m["mae"], m["bias"]) == ("totals_model", 1, 6.0, 6.0)


# ---------------------------------------------------------------- empty and read-only

def test_empty_database(db_path):
    out = MM.compare(db_path, now=NOW)
    assert out["comparisons"].empty and out["unmatched"].empty and out["best"].empty and out["projections"] == 0
    assert out["history"]["model"] == []


def test_database_without_totals_tables_still_works(db_path):
    _winner_pred(db_path, 220.0)
    out = MM.compare(db_path, now=NOW)
    assert out["projections"] == 1 and out["unmatched"]["reason"].tolist() == ["fixture not found"]


def test_engine_is_read_only(mdb):
    _totals_pred(mdb, 226.0)
    _snap(mdb, 221.5)
    before = Path(mdb).read_bytes()
    MM.compare(mdb, now=NOW)
    assert Path(mdb).read_bytes() == before


# ---------------------------------------------------------------- page

def _page():
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.switch_page("app_pages/model_vs_market_totals.py").run()
    assert not at.exception, at.exception
    return at


def test_page_empty_state(db_path):
    at = _page()
    assert any("No valid model-vs-market totals comparisons" in str(i.proto) for i in at.info)
    assert not [b for b in at.button]                                      # no operational buttons on this page


def test_page_populated(mdb):
    real_now = datetime.now(UTC)
    with get_connection(mdb) as conn:
        conn.execute("UPDATE fixtures SET tipoff_utc=?", (_iso(real_now + timedelta(hours=6)),))
    _totals_pred(mdb, 226.0, at=real_now - timedelta(minutes=5))
    _snap(mdb, 221.5, 1.95, 1.87, book="Test Book A", captured=real_now - timedelta(minutes=15))
    _snap(mdb, 222.5, 1.90, 1.93, book="Test Book B", captured=real_now - timedelta(minutes=12))
    at = _page()
    main = at.dataframe[0].value
    assert list(main.columns[:8]) == ["Game", "Model total", "Market line", "Difference", "Bookmaker", "Over", "Under",
                                      "Status"]
    assert sorted(main["Market line"]) == [221.5, 222.5] and set(main["Status"]) == {MM.ABOVE}
    labels = {m.label for m in at.metric}
    assert labels >= {"With valid market evidence", "Without market evidence", "Valid bookmaker comparisons",
                      "Rejected snapshots", "Stale bookmaker lines", MM.ABOVE, MM.BELOW, MM.ALIGNED}
    assert next(m.value for m in at.metric if m.label == "Valid bookmaker comparisons") == "2"
    cov = next(d.value for d in at.dataframe if "Why no comparison" in d.value.columns)
    assert cov["Market evidence"].tolist() == [MM.WITH_MARKET] and cov["Valid bookmakers"].tolist() == [2]
    at.multiselect(key="mm_books").select("synthetic:-:Test Book B").run()
    assert not at.exception and at.dataframe[0].value["Bookmaker"].tolist() == ["synthetic:-:Test Book B"]
    assert not [b for b in at.button]


# ---------------------------------------------------------------- later imports (audit correction)

def test_odds_imported_after_the_prediction_never_count(mdb):
    _totals_pred(mdb, 226.0)
    # observed/captured 10 minutes BEFORE the prediction, but imported (stored) 2 hours AFTER it
    _snap(mdb, 221.5, captured=PRED_AT - timedelta(minutes=10), stored=PRED_AT + timedelta(hours=2))
    out = _cmp(mdb)
    assert out["comparisons"].empty
    assert "1 snapshot(s) stored after the prediction not used" in out["unmatched"]["reason"].iloc[0]


def test_later_reconfirmation_of_an_old_snapshot_does_not_make_it_current(mdb):
    _totals_pred(mdb, 226.0)
    sid = _snap(mdb, 221.5, captured=PRED_AT - timedelta(hours=3))          # stale at prediction time
    with get_connection(mdb) as conn:                                        # a later duplicate import re-confirms it
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                           "('synthetic', ?, 'success')", (_iso(PRED_AT + timedelta(hours=1)),)).lastrowid
        conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) VALUES "
                     "(?, ?, ?, 'reconfirmed')", (sid, rid, _iso(PRED_AT - timedelta(minutes=5))))
    assert _cmp(mdb)["comparisons"].empty                                    # the back-dated observation is ignored


def test_reader_without_cutoff_is_unchanged(mdb):
    from nba_edge.totals import markets as M
    _snap(mdb, 221.5, captured=PRED_AT - timedelta(minutes=10), stored=PRED_AT + timedelta(hours=2))
    plain = M.select_total_lines("G1", _iso(PRED_AT), mdb, NOW)
    assert plain["bookmakers"]["synthetic:-:Test Book A"]["decision"]["available"]   # E1 default behaviour kept
    cut = M.select_total_lines("G1", _iso(PRED_AT), mdb, NOW, stored_before=_iso(PRED_AT))
    assert cut["bookmakers"] == {} and len(cut["stored_after"]) == 1



# ---------------------------------------------------------------- F2: predictions are identified by (source, id)

def _two_sources_with_id_1(mdb):
    real_now = datetime.now(UTC)
    with get_connection(mdb) as conn:
        conn.execute("UPDATE fixtures SET tipoff_utc=?", (_iso(real_now + timedelta(hours=6)),))
    tid = _totals_pred(mdb, 232.0, game="G2", teams=(3, 4), at=real_now - timedelta(minutes=5))
    wid = _winner_pred(mdb, 222.0, game="G1", at=real_now - timedelta(minutes=5))
    _snap(mdb, 230.5, book="Test Book A", game="G2", captured=real_now - timedelta(minutes=15))
    _snap(mdb, 219.5, book="Test Book B", game="G1", captured=real_now - timedelta(minutes=12))
    assert tid == wid == 1                               # both tables number their rows independently
    return tid


def test_page_keeps_sources_apart_when_prediction_ids_overlap(mdb):
    _two_sources_with_id_1(mdb)
    at = _page()
    assert not at.exception
    detail = at.selectbox(key="mm_detail")
    assert len(detail.options) == 2                      # one entry per (source, prediction_id), none hidden
    best = next(d.value for d in at.dataframe if "Best OVER" in d.value.columns)
    assert sorted(best["Line"]) == [219.5, 230.5]
    at.multiselect(key="mm_versions").select("Totals model (research) · t002_test").run()
    best = next(d.value for d in at.dataframe if "Best OVER" in d.value.columns)
    assert best["Game"].tolist() == ["DDD @ CCC"] and best["Line"].tolist() == [230.5]
    assert len(at.selectbox(key="mm_detail").options) == 1


def test_game_detail_shows_only_the_selected_prediction(mdb):
    _two_sources_with_id_1(mdb)
    at = _page()
    for i in range(2):
        at.selectbox(key="mm_detail").select_index(i).run()
        assert not at.exception
        lines = next(d.value for d in at.dataframe if "Age at prediction (min)" in d.value.columns)["Line"]
        assert len(lines) == 1                           # never the other source's game under the same id


def test_page_refuses_an_invalid_totals_decision_age(mdb, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_TOTALS_DECISION_MAX_AGE_MINUTES", "120")
    at = _page()
    assert not at.exception and any("NBA_EDGE_TOTALS_DECISION_MAX_AGE_MINUTES" in e.value for e in at.error)
    assert not at.dataframe


def test_page_works_and_explains_an_ignored_weaker_shared_setting(mdb, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_ODDS_STALE_MINUTES", "120")
    at = _page()
    assert not at.exception and not at.error
    assert any("is ignored for totals" in w.value for w in at.warning)


def test_page_shows_a_stricter_decision_age(mdb, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_DECISION_MAX_AGE_MINUTES", "30")
    at = _page()
    assert not at.exception and any("at most 30 min" in w.value for w in at.warning)
