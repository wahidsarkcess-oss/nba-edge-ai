"""Regression: unchanged prices re-confirmed by later refreshes are current at the later time.

Bug found in the Phase 3 live audit: duplicate payloads were skipped without recording that the price had
been seen again, so an unchanged price kept its first-capture time and looked stale - which would have
denied decision-time odds to predictions made right after a refresh whenever prices had not moved.
"""

import sqlite3
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.fixtures import upsert_fixtures
from nba_edge.markets.ingest import ingest
from nba_edge.markets.intelligence import build_alignment, select_aligned
from nba_edge.markets.providers.base import OddsProvider, ProviderEvent, ProviderInfo, RawQuote

BOS, LAL = 1610612738, 1610612747
GID = "0022600901"
TIP = datetime(2030, 1, 10, 0, 0, tzinfo=UTC)


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


class FixedProvider(OddsProvider):
    """Returns one moneyline event with a given capture time; payload excludes the time (like the NBA feed)."""
    info = ProviderInfo("fixed", "test provider", False, ("moneyline",), "test")

    def __init__(self, captured, home="1.80", away="2.10"):
        self.captured, self.home, self.away = captured, home, away

    def fetch(self):
        return [ProviderEvent(provider="fixed", external_event_id=GID, bookmaker="Book", captured_at_utc=_iso(self.captured),
                              raw_payload={"home": self.home, "away": self.away}, game_id=GID, home_team_id=BOS,
                              away_team_id=LAL, quotes=[RawQuote("moneyline", "2way", "home", "home", self.home),
                                                        RawQuote("moneyline", "2way", "away", "away", self.away)])]


@pytest.fixture
def odb(db_path):
    with get_connection(db_path) as conn:
        for tid, ab in ((BOS, "BOS"), (LAL, "LAL")):
            conn.execute("INSERT INTO team_games(game_id, team_id, season, team_abbreviation, team_name, game_date, "
                         "row_hash) VALUES (?,?,?,?,?,?,?)", (f"s{tid}", tid, "2029-30", ab, ab, "2029-11-01", "x"))
    upsert_fixtures(pd.DataFrame([{
        "game_id": GID, "season": "2029-30", "game_date": "2030-01-09", "tipoff_utc": _iso(TIP), "home_team_id": BOS,
        "away_team_id": LAL, "home_team": "BOS", "away_team": "LAL", "status": "scheduled", "status_text": "",
        "home_score": None, "away_score": None, "arena": "X", "is_neutral": 0, "game_type": "regular",
        "source": "test", "updated_at": "2030-01-01T00:00:00Z"}]), db_path)
    return db_path


def _predict(db, created):
    with get_connection(db) as conn:
        return int(conn.execute(
            """INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc,
               home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob)
               VALUES (?,?,?,?,?,?,?,?,?,?,?,?)""",
            (GID, _iso(created), "v_test", "production", "2030-01-09", _iso(TIP), BOS, LAL, "BOS", "LAL", 0.6, 0.4)
        ).lastrowid)


def _decision(db, pid, now):
    av = build_alignment(db, now=now, persist=False)["availability"]
    return av[(av["prediction_id"] == pid) & (av["comparison_type"] == "decision")].iloc[0]


def test_unchanged_price_reconfirmed_is_fresh(odb):
    t0 = TIP - timedelta(hours=5)
    ingest(FixedProvider(t0), odb)
    r2 = ingest(FixedProvider(t0 + timedelta(minutes=90)), odb)     # same prices 90 min later
    assert r2["snapshots_inserted"] == 0 and r2["duplicates_skipped"] == 1
    obs = read_sql("SELECT kind, observed_at_utc FROM odds_observations ORDER BY observation_id", path=odb)
    assert list(obs["kind"]) == ["first_capture", "reconfirmed"]
    pid = _predict(odb, t0 + timedelta(minutes=95))                 # 95 min after first capture
    d = _decision(odb, pid, TIP + timedelta(hours=3))
    assert d["available"] and d["captured_at_utc"] == _iso(t0 + timedelta(minutes=90))
    assert d["first_captured_at_utc"] == _iso(t0)
    assert read_sql("SELECT COUNT(*) n FROM odds_snapshots", path=odb)["n"][0] == 1  # still one immutable snapshot


def test_without_reconfirmation_old_price_is_stale(odb):
    t0 = TIP - timedelta(hours=5)
    ingest(FixedProvider(t0), odb)
    pid = _predict(odb, t0 + timedelta(minutes=95))
    d = _decision(odb, pid, TIP + timedelta(hours=3))
    assert not d["available"] and "stale" in d["reason"]


def test_price_returning_to_earlier_value(odb):
    t0 = TIP - timedelta(hours=6)
    ingest(FixedProvider(t0, "1.80", "2.10"), odb)                   # A
    ingest(FixedProvider(t0 + timedelta(hours=1), "1.70", "2.25"), odb)   # B
    ingest(FixedProvider(t0 + timedelta(hours=2), "1.80", "2.10"), odb)   # A again (existing snapshot)
    assert read_sql("SELECT COUNT(*) n FROM odds_snapshots", path=odb)["n"][0] == 2
    p1 = _predict(odb, t0 + timedelta(hours=1, minutes=10))          # B was current
    a = build_alignment(odb, now=TIP + timedelta(hours=3), persist=False)["assessments"]
    d1 = a[(a["prediction_id"] == p1) & (a["comparison_type"] == "decision") & (a["selection"] == "home")]
    assert d1["decimal_odds"].iloc[0] == 1.70
    with get_connection(odb) as conn:  # second prediction from another model version, after A returned
        p2 = int(conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date,
            tipoff_utc, home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob)
            VALUES (?,?,'v_test2','production','2030-01-09',?,?,?,'BOS','LAL',0.6,0.4)""",
            (GID, _iso(t0 + timedelta(hours=2, minutes=10)), _iso(TIP), BOS, LAL)).lastrowid)
    a = build_alignment(odb, now=TIP + timedelta(hours=3), persist=False)["assessments"]
    d2 = a[(a["prediction_id"] == p2) & (a["comparison_type"] == "decision") & (a["selection"] == "home")]
    assert d2["decimal_odds"].iloc[0] == 1.80


def test_observation_after_tipoff_never_used(odb):
    ingest(FixedProvider(TIP - timedelta(minutes=30)), odb)
    ingest(FixedProvider(TIP + timedelta(minutes=10)), odb)         # same payload seen after tipoff
    snaps = [{"snapshot_id": 1, "captured_at_utc": _iso(TIP - timedelta(minutes=30)),
              "observed": [_iso(TIP - timedelta(minutes=30)), _iso(TIP + timedelta(minutes=10))],
              "quotes": {}, "summary": {}}]
    sel = select_aligned(snaps, _iso(TIP - timedelta(hours=1)), _iso(TIP), now=TIP + timedelta(hours=3))
    assert sel["closing"]["observed_at_utc"] == _iso(TIP - timedelta(minutes=30))
    assert sel["post_prediction"]["observed_at_utc"] == _iso(TIP - timedelta(minutes=30))


def test_observations_immutable_and_backfilled(tmp_path):
    path = tmp_path / "bf.db"
    init_db(path)
    with get_connection(path) as conn:  # simulate a pre-existing snapshot from before observations existed
        conn.execute("DELETE FROM schema_meta WHERE key='migration_odds_observations_v1'")
        conn.execute("""INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, captured_at_utc, raw_payload,
                         payload_hash, import_status, created_at_utc) VALUES ('p','b','e','2030-01-01T00:00:00Z','{}',
                         'h','unmapped','2030-01-01T00:00:00Z')""")
    init_db(path)
    obs = read_sql("SELECT kind, observed_at_utc FROM odds_observations", path=path)
    assert list(obs["kind"]) == ["first_capture"] and obs["observed_at_utc"].iloc[0] == "2030-01-01T00:00:00Z"
    init_db(path)
    assert len(read_sql("SELECT * FROM odds_observations", path=path)) == 1  # not repeated
    for sql in ("UPDATE odds_observations SET observed_at_utc='x'", "DELETE FROM odds_observations"):
        with pytest.raises(sqlite3.IntegrityError):
            with get_connection(path) as conn:
                conn.execute(sql)


def test_readiness_uses_reconfirmation(odb, monkeypatch):
    from nba_edge import daily_orchestrator as orch
    now = datetime.now(UTC)
    upsert_fixtures(pd.DataFrame([{
        "game_id": GID, "season": "2029-30", "game_date": "2030-01-09", "tipoff_utc": _iso(now + timedelta(hours=3)),
        "home_team_id": BOS, "away_team_id": LAL, "home_team": "BOS", "away_team": "LAL", "status": "scheduled",
        "status_text": "", "home_score": None, "away_score": None, "arena": "X", "is_neutral": 0,
        "game_type": "regular", "source": "test", "updated_at": _iso(now)}]), odb)
    ingest(FixedProvider(now - timedelta(minutes=120)), odb)
    assert not orch.odds_readiness(odb, now=now)["odds_ready"].iloc[0]       # 2 h old -> stale
    ingest(FixedProvider(now - timedelta(minutes=2)), odb)                  # same price confirmed now
    r = orch.odds_readiness(odb, now=now).iloc[0]
    assert r["odds_ready"] and r["latest_capture_utc"] == _iso(now - timedelta(minutes=2))
