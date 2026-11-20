"""Phase 4: Market Evidence Dashboard - eligibility, lifecycle, identical samples and dashboard metrics.

All data here is synthetic test data in a temporary database (never the application database).
Games are placed in the past so closing prices and settlement are defined; settlement uses the real engine.
"""

from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
from streamlit.testing.v1 import AppTest

from nba_edge.db import get_connection, read_sql
from nba_edge.fixtures import upsert_fixtures
from nba_edge.markets import evidence as E
from nba_edge.markets.ingest import ingest
from nba_edge.markets.providers.base import OddsProvider, ProviderEvent, ProviderInfo, RawQuote
from nba_edge.tracker import settle_detailed

BOS, LAL, NYK, MIA = 1610612738, 1610612747, 1610612752, 1610612748
ABBR = {BOS: "BOS", LAL: "LAL", NYK: "NYK", MIA: "MIA"}
TIP = datetime(2026, 1, 10, 0, 0, tzinfo=UTC)


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


class Book(OddsProvider):
    """One moneyline event for one bookmaker at a fixed capture time (away=None -> one-sided market)."""
    info = ProviderInfo("fixed", "test provider", False, ("moneyline",), "test")

    def __init__(self, gid, home_id, away_id, captured, home="1.80", away="2.10", book="Book A"):
        self.gid, self.h, self.a, self.cap, self.home, self.away, self.book = gid, home_id, away_id, captured, home, away, book

    def fetch(self):
        quotes = [RawQuote("moneyline", "2way", "home", "home", self.home)]
        if self.away is not None:
            quotes.append(RawQuote("moneyline", "2way", "away", "away", self.away))
        return [ProviderEvent(provider="fixed", external_event_id=f"{self.gid}-{self.book}", bookmaker=self.book,
                              captured_at_utc=_iso(self.cap), raw_payload={"h": self.home, "a": self.away},
                              game_id=self.gid, home_team_id=self.h, away_team_id=self.a, quotes=quotes)]


def _fixture(db, gid, home, away, tip=TIP, status="scheduled", hs=None, as_=None):
    upsert_fixtures(pd.DataFrame([{
        "game_id": gid, "season": "2025-26", "game_date": (tip - timedelta(hours=5)).strftime("%Y-%m-%d"),
        "tipoff_utc": _iso(tip), "home_team_id": home, "away_team_id": away, "home_team": ABBR[home],
        "away_team": ABBR[away], "status": status, "status_text": "", "home_score": hs, "away_score": as_,
        "arena": "X", "is_neutral": 0, "game_type": "regular", "source": "test",
        "updated_at": _iso(tip - timedelta(days=1))}]), db)


def _predict(db, gid, home, away, created, p=0.6, version="v_test", tip=TIP):
    with get_connection(db) as conn:
        return int(conn.execute(
            """INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
               home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (gid, _iso(created), version, "production", (tip - timedelta(hours=5)).strftime("%Y-%m-%d"), _iso(tip),
             home, away, ABBR[home], ABBR[away], p, 1 - p)).lastrowid)


def _final(db, gid, home, away, hs, as_, tip=TIP):
    _fixture(db, gid, home, away, tip, "final", hs, as_)
    settle_detailed(db)


@pytest.fixture
def edb(db_path):
    with get_connection(db_path) as conn:
        for tid, ab in ABBR.items():
            conn.execute("INSERT INTO team_games(game_id, team_id, season, team_abbreviation, team_name, game_date, "
                         "row_hash) VALUES (?,?,?,?,?,?,?)", (f"s{tid}", tid, "2025-26", ab, ab, "2025-11-01", "x"))
    return db_path


def _eligible_game(db, gid="0022500001", p=0.6, home_won=True, books=("Book A",), version="v_test",
                   dec_home="1.80", clo_home="1.70"):
    """A complete, eligible game: decision price 30 min before prediction, closing 20 min before tipoff."""
    _fixture(db, gid, BOS, LAL)
    created = TIP - timedelta(hours=3)
    for b in books:
        ingest(Book(gid, BOS, LAL, created - timedelta(minutes=30), dec_home, "2.10", b), db)
        ingest(Book(gid, BOS, LAL, TIP - timedelta(minutes=20), clo_home, "2.25", b), db)
    pid = _predict(db, gid, BOS, LAL, created, p, version)
    _final(db, gid, BOS, LAL, 110 if home_won else 100, 100 if home_won else 110)
    return pid


def _row(ev, pid):
    return ev["predictions"].set_index("prediction_id").loc[pid]


# ---------------------------------------------------------------- 1. decision-time selection

def test_decision_time_uses_latest_price_at_or_before_prediction(edb):
    gid = "0022500010"
    _fixture(edb, gid, BOS, LAL)
    created = TIP - timedelta(hours=3)
    ingest(Book(gid, BOS, LAL, created - timedelta(minutes=50), "1.90", "2.00"), edb)
    ingest(Book(gid, BOS, LAL, created - timedelta(minutes=10), "1.80", "2.10"), edb)   # latest before -> used
    ingest(Book(gid, BOS, LAL, created + timedelta(minutes=5), "1.50", "2.70"), edb)    # after -> never used
    pid = _predict(edb, gid, BOS, LAL, created, 0.6)
    ev = E.build_evidence(edb)
    t = ev["table"].set_index("prediction_id").loc[pid]
    assert t["decision_odds"] == 1.80
    assert t["decision_observed_utc"] == _iso(created - timedelta(minutes=10))
    assert _row(ev, pid)["stage_decision"] == E.VERIFIED


# ---------------------------------------------------------------- 2. post-prediction odds rejected

def test_post_prediction_odds_rejected_and_closing_not_substituted(edb):
    gid = "0022500011"
    _fixture(edb, gid, BOS, LAL)
    created = TIP - timedelta(hours=3)
    ingest(Book(gid, BOS, LAL, created + timedelta(minutes=10)), edb)        # first seen after the prediction
    ingest(Book(gid, BOS, LAL, TIP - timedelta(minutes=15), "1.75"), edb)     # valid closing price
    pid = _predict(edb, gid, BOS, LAL, created)
    _final(edb, gid, BOS, LAL, 110, 100)
    ev = E.build_evidence(edb)
    r = _row(ev, pid)
    assert not r["has_decision_odds"] and r["has_closing_odds"]           # closing exists ...
    assert r["category"] == "missing_decision_odds" and not r["eligible"]  # ... but never substitutes
    assert r["exclusion_reason"] == E.POST_PREDICTION_NOTE
    t = ev["table"].set_index("prediction_id").loc[pid]
    assert pd.isna(t["decision_odds"]) and t["closing_odds"] == 1.75


def test_stale_decision_price_is_not_decision_time(edb):
    gid = "0022500012"
    _fixture(edb, gid, BOS, LAL)
    created = TIP - timedelta(hours=3)
    ingest(Book(gid, BOS, LAL, created - timedelta(minutes=200)), edb)       # far older than the 60-min window
    pid = _predict(edb, gid, BOS, LAL, created)
    r = _row(E.build_evidence(edb), pid)
    assert not r["has_decision_odds"] and "stale" in r["exclusion_reason"]


# ---------------------------------------------------------------- 3. closing selection

def test_closing_is_latest_pre_tipoff_and_ignores_after_tipoff(edb):
    gid = "0022500013"
    _fixture(edb, gid, BOS, LAL)
    created = TIP - timedelta(hours=3)
    ingest(Book(gid, BOS, LAL, created - timedelta(minutes=5)), edb)
    ingest(Book(gid, BOS, LAL, TIP - timedelta(minutes=40), "1.72"), edb)
    ingest(Book(gid, BOS, LAL, TIP - timedelta(minutes=8), "1.66", "2.35"), edb)    # closing
    ingest(Book(gid, BOS, LAL, TIP + timedelta(minutes=10), "1.20", "4.50"), edb)   # in-play: never closing
    pid = _predict(edb, gid, BOS, LAL, created)
    t = E.build_evidence(edb)["table"].set_index("prediction_id").loc[pid]
    assert t["closing_odds"] == 1.66


def test_closing_unknown_before_tipoff_is_pending_not_excluded(edb):
    tip = datetime.now(UTC) + timedelta(hours=6)
    gid = "0022500014"
    _fixture(edb, gid, BOS, LAL, tip=tip)
    created = datetime.now(UTC) - timedelta(minutes=5)
    ingest(Book(gid, BOS, LAL, created - timedelta(minutes=10)), edb)
    pid = _predict(edb, gid, BOS, LAL, created, tip=tip)
    r = _row(E.build_evidence(edb), pid)
    assert r["category"] == "awaiting_closing" and r["evidence_status"] == E.STATUS_PENDING
    assert r["stage_closing"] == E.PENDING


# ---------------------------------------------------------------- 4. incomplete two-sided prices

def test_incomplete_two_sided_price_excluded(edb):
    gid = "0022500015"
    _fixture(edb, gid, BOS, LAL)
    created = TIP - timedelta(hours=3)
    ingest(Book(gid, BOS, LAL, created - timedelta(minutes=10), "1.80", None), edb)   # home price only
    ingest(Book(gid, BOS, LAL, TIP - timedelta(minutes=10), "1.70", "2.25"), edb)
    pid = _predict(edb, gid, BOS, LAL, created)
    _final(edb, gid, BOS, LAL, 110, 100)
    ev = E.build_evidence(edb)
    r = _row(ev, pid)
    assert r["has_decision_odds"] and not r["has_complete_decision_odds"]
    assert r["category"] == "incomplete_prices" and not r["eligible"]
    assert r["stage_decision"] == E.ERROR
    assert pd.isna(ev["table"].set_index("prediction_id").loc[pid, "decision_no_vig_prob"])  # no invented no-vig
    assert E.summary(ev)["excluded_incomplete_prices"] == 1


# ---------------------------------------------------------------- 5. duplicate evidence prevention

def test_duplicates_count_once(edb):
    pid = _eligible_game(edb, books=("Book A", "Book B"))
    # the same payload re-captured later adds an observation, never a second snapshot or comparison
    ingest(Book("0022500001", BOS, LAL, TIP - timedelta(minutes=5), "1.70", "2.25", "Book A"), edb)
    # a second model version predicting the same game counts once toward the target
    with get_connection(edb) as conn:
        conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
                        home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob)
                        SELECT game_id, created_at, 'v_other', model_kind, game_date, tipoff_utc, home_team_id,
                        away_team_id, home_team, away_team, 0.55, 0.45 FROM predictions WHERE prediction_id=?""", (pid,))
    settle_detailed(edb)
    ev = E.build_evidence(edb)
    s = E.summary(ev)
    assert s["eligible_predictions"] == 2 and s["eligible_comparisons"] == 1     # one game
    assert len(E.target_rows(ev)) == 1 and E.target_rows(ev)["prediction_id"].iloc[0] == pid
    assert _row(ev, pid)["eligible_bookmakers"] == 2                           # two books -> still one comparison
    assert E.performance(ev, "v_test")["n"] == 1 and E.performance(ev, "v_other")["n"] == 1
    assert read_sql("SELECT COUNT(*) n FROM odds_snapshots", path=edb)["n"][0] == 4


# ---------------------------------------------------------------- 6. settlement eligibility

def test_unsettled_is_pending_and_settled_becomes_eligible(edb):
    gid = "0022500020"
    _fixture(edb, gid, BOS, LAL)
    created = TIP - timedelta(hours=3)
    ingest(Book(gid, BOS, LAL, created - timedelta(minutes=10)), edb)
    ingest(Book(gid, BOS, LAL, TIP - timedelta(minutes=10), "1.70", "2.25"), edb)
    pid = _predict(edb, gid, BOS, LAL, created)
    r = _row(E.build_evidence(edb), pid)
    assert r["category"] == "awaiting_result" and not r["eligible"] and r["stage_settled"] == E.PENDING
    _final(edb, gid, BOS, LAL, 101, 99)
    r = _row(E.build_evidence(edb), pid)
    assert r["eligible"] and r["stage_eligible"] == E.VERIFIED and r["home_won"] == 1


@pytest.mark.parametrize("status", ["postponed", "cancelled"])
def test_postponed_or_cancelled_never_eligible_nor_loss(edb, status):
    gid = "0022500021"
    _fixture(edb, gid, BOS, LAL)
    created = TIP - timedelta(hours=3)
    ingest(Book(gid, BOS, LAL, created - timedelta(minutes=10)), edb)
    ingest(Book(gid, BOS, LAL, TIP - timedelta(minutes=10)), edb)
    pid = _predict(edb, gid, BOS, LAL, created)
    _fixture(edb, gid, BOS, LAL, status=status)
    settle_detailed(edb)
    ev = E.build_evidence(edb)
    r = _row(ev, pid)
    assert r["evidence_status"] == E.STATUS_WARNING and r["category"] == "data_warning"
    assert not r["settled"] and r["stage_result"] == E.ERROR and status in r["exclusion_reason"]
    assert read_sql("SELECT settled_at, correct FROM predictions", path=edb).iloc[0].isna().all()
    assert E.performance(ev)["n"] == 0


# ---------------------------------------------------------------- 7. exclusion reasons

def test_missing_closing_after_tipoff_excluded_with_reason(edb):
    gid = "0022500022"
    _fixture(edb, gid, BOS, LAL)
    created = TIP - timedelta(hours=3)
    ingest(Book(gid, BOS, LAL, created - timedelta(minutes=10)), edb)   # last price 3 h before tipoff
    pid = _predict(edb, gid, BOS, LAL, created)
    _final(edb, gid, BOS, LAL, 110, 100)
    ev = E.build_evidence(edb)
    r = _row(ev, pid)
    assert r["category"] == "missing_closing_odds" and "Closing odds unavailable" in r["exclusion_reason"]
    s = E.summary(ev)
    assert s["excluded_missing_closing_odds"] == 1 and s["verified_settled_comparisons"] == 1
    assert s["eligible_comparisons"] == 0
    ex = E.exclusion_reasons(ev)
    assert ex["category"].tolist() == ["missing_closing_odds"]


def test_no_odds_at_all_has_explicit_lifecycle_reasons(edb):
    gid = "0022500023"
    _fixture(edb, gid, BOS, LAL)
    pid = _predict(edb, gid, BOS, LAL, TIP - timedelta(hours=3))
    r = _row(E.build_evidence(edb), pid)
    for k, _ in E.STAGES:
        assert r[f"stage_{k}"] in (E.VERIFIED, E.PENDING, E.MISSING, E.ERROR)
        if r[f"stage_{k}"] != E.VERIFIED:
            assert r[f"stage_{k}_detail"], k   # every non-verified stage explains itself
    assert r["stage_odds"] == E.MISSING and r["stage_fixture"] == E.VERIFIED


# ---------------------------------------------------------------- 8. identical samples

def test_model_and_bookmaker_scored_on_identical_games(edb):
    from nba_edge.ml.evaluation import classification_metrics
    p1 = _eligible_game(edb, "0022500030", p=0.70, home_won=True)
    p2 = _eligible_game(edb, "0022500031", p=0.40, home_won=True, dec_home="2.30", clo_home="2.20")
    # a settled game WITHOUT market evidence must not enter either side of the comparison
    _fixture(edb, "0022500032", BOS, LAL)
    _predict(edb, "0022500032", BOS, LAL, TIP - timedelta(hours=3), 0.9)
    _final(edb, "0022500032", BOS, LAL, 90, 120)
    ev = E.build_evidence(edb)
    perf = E.performance(ev)
    assert perf["n"] == 2 and perf["game_ids"] == ["0022500030", "0022500031"]
    e = ev["predictions"].set_index("prediction_id").loc[[p1, p2]]
    y = np.array([1, 1])
    assert perf["model"]["brier"] == pytest.approx(classification_metrics(y, e["home_win_prob"].to_numpy())["brier"])
    assert perf["bookmaker"]["log_loss"] == pytest.approx(
        classification_metrics(y, e["market_home_prob"].to_numpy())["log_loss"])
    assert perf["model"]["n"] == perf["bookmaker"]["n"] == 2
    # bookmaker benchmark is the de-vigged decision-time price, not the closing price
    dec_nv = (1 / 1.80) / (1 / 1.80 + 1 / 2.10)
    assert e.loc[p1, "market_home_prob"] == pytest.approx(dec_nv)
    assert perf["closing_line"]["pairs"] == 2 and perf["over_time"]["cumulative_n"].iloc[-1] == 2
    assert not perf["sufficient"]


# ---------------------------------------------------------------- 9. sample-size calculations

def test_sample_size_progress(edb, monkeypatch):
    _eligible_game(edb, "0022500040")
    _eligible_game(edb, "0022500041")
    s = E.summary(E.build_evidence(edb))
    assert s["target"] == 200 and s["eligible_comparisons"] == 2 and s["remaining"] == 198 and s["pct_complete"] == 1.0
    monkeypatch.setenv("NBA_EDGE_MIN_MARKET_SAMPLE", "2")
    s = E.summary(E.build_evidence(edb))
    assert s["remaining"] == 0 and s["pct_complete"] == 100.0
    assert E.performance(E.build_evidence(edb))["sufficient"]


def test_coverage_uses_same_eligibility(edb):
    from nba_edge.collection import coverage
    _eligible_game(edb, "0022500042")
    c = coverage(edb)
    assert c["eligible_observations"] == 1 == c["evidence"]["eligible_comparisons"]


def test_evidence_is_read_only(edb):
    _eligible_game(edb, "0022500043")
    tables = ("predictions", "odds_snapshots", "market_quotes", "odds_observations", "market_assessments")
    before = {t: read_sql(f"SELECT * FROM {t}", path=edb) for t in tables}
    ev = E.build_evidence(edb)
    E.summary(ev), E.performance(ev), E.coverage_over_time(ev), E.feed_freshness(edb)
    for t in tables:
        pd.testing.assert_frame_equal(before[t], read_sql(f"SELECT * FROM {t}", path=edb))


# ---------------------------------------------------------------- 10. dashboard metric accuracy

def test_dashboard_metrics_match_database(edb):
    _eligible_game(edb, "0022500050", p=0.65)
    gid = "0022500051"                                  # excluded: post-prediction odds only
    _fixture(edb, gid, NYK, MIA)
    ingest(Book(gid, NYK, MIA, TIP - timedelta(hours=2)), edb)
    _predict(edb, gid, NYK, MIA, TIP - timedelta(hours=3))
    at = AppTest.from_file(str(Path(__file__).parents[1] / "app_pages" / "market_evidence.py"), default_timeout=60).run()
    assert not at.exception
    m = {x.label: x.value for x in at.metric}
    s = E.summary(E.build_evidence(edb))
    assert m["Total predictions"] == "2" == str(s["total_predictions"])
    assert m["Decision-time odds"] == "1" and m["Closing odds"] == "1"
    assert m["Eligible comparisons"] == "1" and m["Remaining to target"] == "199"
    assert m["Excl. no decision odds"] == "1"
    assert any('1<span class="edge-of"> / 200' in str(m.value) for m in at.markdown)  # evidence hero
    tbl = next(d.value for d in at.dataframe if "evidence_status" in getattr(d.value, "columns", []) and "exclusion_reason" in d.value.columns)
    assert set(tbl["evidence_status"]) == {E.STATUS_ELIGIBLE, E.STATUS_EXCLUDED}
    assert not any(b.label.lower().startswith(("bet", "place", "stake")) for b in at.button)
