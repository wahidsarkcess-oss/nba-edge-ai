"""The headline NBA chance: odds and model combined for display, with the stored prediction left alone."""

from datetime import timedelta

import pandas as pd
import pytest

from nba_edge import combined_chance as C
from nba_edge import terminal as T
from nba_edge.db import get_connection, read_sql
from nba_edge.ui import glass as G
from tests.test_glass import NBA_ROW
from tests.test_terminal import DAY, edb, seeded  # noqa: F401 - edb and seeded are fixtures

GID = "0022500901"          # stored home chance 0.66, two bookmakers


def _quote(db, home, away, pre=1, book="Book A", at="2026-01-10T23:59:00Z", gid=GID):
    with get_connection(db) as conn:
        sid = conn.execute(
            "INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id, captured_at_utc, "
            "commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status, created_at_utc) "
            "VALUES ('test', ?, 'ev-901', ?, ?, ?, ?, '{}', ?, 'mapped', ?)",
            (book, gid, at, at, pre, f"x-{gid}-{book}-{home}-{pre}", at)).lastrowid
        for sel, o in (("home", home), ("away", away)):
            conn.execute("INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name, selection, "
                         "provider_selection, decimal_odds, implied_probability, captured_at_utc, source_event_id) "
                         "VALUES (?,?,?,'moneyline','h2h',?,?,?,?,?,'ev-901')", (sid, gid, book, sel, sel, o, 1 / o, at))


def test_combination_leans_on_the_odds_and_can_be_switched_off(monkeypatch):
    p = C.combine(0.70, 0.50)
    assert 0.50 < p < 0.56                                   # a fifth of the way, on the log-odds scale
    assert C.combine(0.70, None) is None                     # no price: the model's chance stands
    monkeypatch.setenv("NBA_EDGE_NBA_MODEL_WEIGHT", "1")
    assert C.combine(0.70, 0.50) is None
    monkeypatch.setenv("NBA_EDGE_NBA_MODEL_WEIGHT", "oops")
    assert C.model_weight() == C.MODEL_WEIGHT_DEFAULT


def test_label_follows_the_combined_chance_and_keeps_the_stored_downgrades():
    assert C.label(0.52, "strong", 0.80) == "toss-up" and C.label(0.20, "strong", 0.24) == "strong"
    assert C.label(0.72, "toss-up", 0.61) == "lean"          # one step lost for a missing lineup, kept
    assert C.label(0.70, None, 0.60) == "moderate"


def test_only_prices_from_before_tipoff_count(seeded):  # noqa: F811
    before = C.market_home([GID], seeded)[GID]
    _quote(seeded, 1.01, 15.0, pre=0)                        # in-play price: ignored
    assert C.market_home([GID], seeded)[GID] == before
    _quote(seeded, 3.0, 1.4)                                 # newer pre-game price from Book A: used
    assert C.market_home([GID], seeded)[GID] < before
    assert C.market_home(["0022500902"], seeded) == {}


def test_terminal_adds_the_combined_chance_and_keeps_the_stored_record(seeded):  # noqa: F811
    stored = read_sql("SELECT * FROM predictions ORDER BY prediction_id", path=seeded)
    p = T.nba_predictions(DAY, db_path=seeded).set_index("game_id")
    a, b = p.loc[GID], p.loc["0022500902"]
    assert a["p_home"] == pytest.approx(0.66) and a["pick_prob"] == pytest.approx(0.66)
    assert a["combined_p_home"] == pytest.approx(C.combine(0.66, C.market_home([GID], seeded)[GID]))
    assert pd.isna(b["combined_p_home"])
    assert T.headline_prob(p).loc["0022500902"] == pytest.approx(0.52)
    old = T.nba_predictions(DAY - timedelta(days=6), db_path=seeded)
    assert len(old) and old["combined_p_home"].isna().all()  # settled games keep the graded pick
    assert read_sql("SELECT * FROM predictions ORDER BY prediction_id", path=seeded).equals(stored)


def test_card_shows_the_combined_pick_and_names_the_models_own():
    html = G.prediction_card_html({**NBA_ROW, "market_p_home": 0.40, "combined_p_home": 0.43})
    assert '<div class="pick">TOR</div>' in html and '<div class="prob">57%</div>' in html
    assert "80% bookmaker odds and 20% model" in html and "The model gives <b>POR</b> a <b>57%</b> chance" in html
    assert "gold-glow" not in html                           # 57% is no longer a strong pick
    done = G.prediction_card_html({**NBA_ROW, "combined_p_home": 0.43, "status": "settled", "correct": True})
    assert '<div class="pick">POR</div>' in done and "bookmaker odds and" not in done


def test_record_compares_both_on_the_same_games(seeded):  # noqa: F811
    assert C.record(seeded) == {"games": 0}                  # settled games without odds are not counted
    _quote(seeded, 1.5, 2.7, at="2026-01-04T20:00:00Z", gid="0022500801")
    r = C.record(seeded)
    assert r["games"] == 1 and r["model"]["won"] == r["combined"]["won"] == 1
    assert r["model"]["brier"] == pytest.approx(0.09)
