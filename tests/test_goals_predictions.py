"""Saved goals predictions (table goals_predictions): saved once ~36 h ahead, immutable, settled once, used by the
Accumulator pool and traced by the AI System Operator. Synthetic league data only."""

import sqlite3
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge import acc_quality as Q
from nba_edge import accumulator as A
from nba_edge.db import read_sql
from nba_edge.leagues import daily, goals, store
from nba_edge.system_operator import engine as E

START = datetime(2026, 8, 1, 15, 0, tzinfo=UTC)
KICK = START + timedelta(days=72)            # the upcoming A v B and C v D
LATER = KICK + timedelta(days=3)             # an upcoming E v F beyond the saving horizon
NOW = KICK - timedelta(hours=5)


def _game(i, home, away, hs, as_, status="final", when=None):
    t = when or START + timedelta(days=3 * i)
    final = status in ("final", "final_et")
    return {"league": "epl", "game_id": f"g{i}", "season": 2027, "game_date": t.date().isoformat(),
            "tipoff_utc": t.strftime("%Y-%m-%dT%H:%MZ"), "home_id": home, "home_name": home, "home_abbr": home,
            "away_id": away, "away_name": away, "away_abbr": away, "neutral": 0, "status": status,
            "home_score": hs if final else None, "away_score": as_ if final else None}


@pytest.fixture
def league(db_path):
    # A and B always play 3-2, C and D always 0-0, E and F 1-1. Then upcoming A v B, C v D (in 5 h) and E v F (later).
    rows, i = [], 0
    for _ in range(12):
        for h, a, hs, as_ in (("A", "B", 3, 2), ("C", "D", 0, 0), ("E", "F", 1, 1)):
            rows.append(_game(i, h, a, hs, as_, when=START + timedelta(days=i)))
            i += 1
    rows += [_game(100, "A", "B", None, None, "scheduled", KICK), _game(101, "C", "D", None, None, "scheduled", KICK),
             _game(102, "E", "F", None, None, "scheduled", LATER)]
    store.upsert_games(rows, db_path)
    with sqlite3.connect(db_path) as con:   # A v B priced at the 2.5 line
        con.execute("UPDATE league_games SET total_line=2.5, total_over=1.80, total_under=2.05, "
                    "odds_provider='DraftKings' WHERE game_id='g100'")
    return db_path


def _saved(db):
    return read_sql("SELECT * FROM goals_predictions ORDER BY goals_prediction_id", path=db)


def test_every_goals_market_is_saved_once_for_games_within_the_horizon(league):
    df = goals.screen_league("epl", league)
    assert goals.record_predictions("epl", league, NOW, hours=36) == 2 * len(goals.SAVED_MARKETS)
    assert goals.record_predictions("epl", league, NOW + timedelta(hours=1), hours=36) == 0   # once only
    s = _saved(league)
    assert set(s["game_id"]) == {"g100", "g101"}                    # E v F is beyond 36 hours: not saved yet
    assert set(s["market"]) == set(goals.SAVED_MARKETS) and not s["market"].str.startswith("dc").any()
    up = df.set_index("game_id")
    for r in s.to_dict("records"):                                   # the screener's estimate at that moment
        assert r["prob"] == pytest.approx(up.loc[r["game_id"], f"p_{r['market']}"])
        assert r["model_version"] == goals.GOALS_VERSION and r["created_at"] == NOW.isoformat(timespec="seconds")
        assert r["settled_at"] is None and pd.isna(r["hit"])
    o25 = s[(s["game_id"] == "g100") & (s["market"] == "o25")].iloc[0]
    assert o25["price"] == 1.80 and o25["total_line"] == 2.5 and o25["odds_provider"] == "DraftKings"
    assert s[(s["market"] != "o25") | (s["game_id"] != "g100")]["price"].isna().all()   # no other market is priced


def test_saved_goals_predictions_cannot_be_changed_or_deleted(league):
    goals.record_predictions("epl", league, NOW)
    with sqlite3.connect(league) as con:
        for sql in ("UPDATE goals_predictions SET prob = 0.99", "UPDATE goals_predictions SET price = 9.0",
                    "UPDATE goals_predictions SET created_at = 'x'", "DELETE FROM goals_predictions"):
            with pytest.raises(sqlite3.IntegrityError):
                con.execute(sql)


def test_saved_goals_predictions_settle_once_from_the_final_score(league):
    goals.record_predictions("epl", league, NOW)
    assert goals.settle_predictions("epl", league, NOW) == 0          # nothing final yet
    with sqlite3.connect(league) as con:
        con.execute("UPDATE league_games SET status='final', home_score=3, away_score=2 WHERE game_id='g100'")
        con.execute("UPDATE league_games SET status='final_et', home_score=1, away_score=1 WHERE game_id='g101'")
    later = KICK + timedelta(hours=3)
    n = goals.settle_predictions("epl", league, later)
    assert n == len(goals.SAVED_MARKETS) - 1                         # first half waits for the half-time score
    s = _saved(league).set_index(["game_id", "market"])
    hit = s.loc["g100", "hit"]
    assert hit["o25"] == 1 and hit["u35"] == 0 and hit["btts"] == 1 and hit["u45"] == 0 and hit["o05"] == 1
    assert s.loc[("g100", "o25"), "home_score"] == 3 and s.loc[("g100", "o25"), "away_score"] == 2
    assert s.loc["g101", "settled_at"].isna().all()                  # decided after extra time: never settled
    assert pd.isna(s.loc[("g100", "h1o05"), "settled_at"])
    with sqlite3.connect(league) as con:
        con.execute("INSERT INTO league_halftime VALUES ('epl', 'g100', 0, 0, '2026-10-12T18:00:00+00:00')")
    assert goals.settle_predictions("epl", league, later) == 1
    assert _saved(league).set_index(["game_id", "market"]).loc[("g100", "h1o05"), "hit"] == 0
    assert goals.settle_predictions("epl", league, later) == 0        # settled once
    with sqlite3.connect(league) as con, pytest.raises(sqlite3.IntegrityError):
        con.execute("UPDATE goals_predictions SET hit = 1 - hit WHERE game_id = 'g100'")


def test_the_pool_uses_the_saved_estimate_and_price_for_saved_goals_markets(league):
    goals.record_predictions("epl", league, NOW - timedelta(hours=1))
    saved = _saved(league).set_index(["game_id", "market"])
    with sqlite3.connect(league) as con:   # after saving, the price moves and new results shift the live estimate
        con.execute("UPDATE league_games SET total_over=2.40 WHERE game_id='g100'")
    # 30 high-scoring results take the competition past 60 games, so its own rate replaces the pooled one
    store.upsert_games([_game(200 + k, "G", "H", 5, 4, when=NOW - timedelta(hours=10 + k)) for k in range(30)], league)
    live = goals.screen_league("epl", league).set_index("game_id")
    assert live.loc["g100", "p_o25"] != pytest.approx(saved.loc[("g100", "o25"), "prob"])
    p = A.pool(5, now=NOW, db_path=league).set_index("key")
    o25 = p.loc["epl:g100:o25"]
    assert o25["source"] == "goals record" and o25["price"] == 1.80
    assert o25["prob"] == saved.loc[("g100", "o25"), "prob"]
    assert p.loc["epl:g101:btts", "source"] == "goals record"
    later = p.loc["epl:g102:o25"]                                     # no saved prediction yet: the live estimate
    assert later["source"] == "goals screener" and later["prob"] == pytest.approx(live.loc["g102", "p_o25"])
    assert (p.loc[p.index.str.contains(":dc"), "source"] == "model").all()   # double chance: the model, unchanged


def test_a_settled_goals_prediction_is_no_longer_used_by_the_pool(league):
    goals.record_predictions("epl", league, NOW)
    with sqlite3.connect(league) as con:   # settled (e.g. a result that arrived early): the record is not reused
        con.execute("UPDATE goals_predictions SET settled_at='2026-10-12T10:00:00+00:00', hit=1 "
                    "WHERE game_id='g100' AND market='o25'")
    p = A.pool(5, now=NOW, db_path=league).set_index("key")
    assert p.loc["epl:g100:o25", "source"] == "goals screener" and p.loc["epl:g100:u35", "source"] == "goals record"


def _op(db, text):
    return E.run(text, now=NOW, db_path=db, pool_fn=lambda days: A.pool(days, now=NOW, db_path=db))


def test_the_operator_returns_saved_over_2_5_goals_selections_traced_to_their_record(league):
    goals.record_predictions("epl", league, NOW - timedelta(hours=1))
    res = _op(league, "Give me 1 football selection over 2.5 goals with minimum probability 50%")
    p = res.proposal
    assert res.kind == "proposal" and len(p.selected) == 1, res.clarification
    s = p.selected.iloc[0]
    rec = _saved(league).set_index(["game_id", "market"]).loc[("g100", "o25")]
    assert s["key"] == "epl:g100:o25" and s["side"] == "o25" and s["source_table"] == "goals_predictions"
    assert s["prediction_id"] == rec["goals_prediction_id"] and s["prob"] == rec["prob"] and s["price"] == 1.80
    assert "goals prediction #" in s["price_source"] and s["confidence"] is None
    assert not any("No saved" in u for u in p.unmet)
    assert next(c for c in p.checks if c["check"] == "Traceable prediction record")["status"] == "pass"
    assert any("saved about 36 hours before kick-off" in d for d in p.disclosures)
    ex = p.excluded.set_index("key")["reason_code"]
    assert ex["epl:g102:o25"] in ("no_record_screener", "below_min_prob")   # E v F has no saved prediction yet


def test_the_operator_never_offers_a_goals_market_whose_prediction_is_not_saved(league):
    res = _op(league, "Give me 2 football selections over 2.5 goals with minimum probability 50%")
    p = res.proposal
    assert p.selected.empty
    assert set(p.excluded.loc[p.excluded["key"].str.endswith(":o25"), "reason_code"]) == {"no_record_screener"}
    assert any("No saved over 2.5 goals prediction qualifies" in u and "No other market was used instead" in u
               for u in p.unmet)


def test_a_goals_leg_that_differs_from_its_record_is_excluded(league):
    goals.record_predictions("epl", league, NOW - timedelta(hours=1))

    def pool(days):
        p = A.pool(days, now=NOW, db_path=league)
        p.loc[p["key"] == "epl:g100:o25", "price"] = 2.40   # a price that is not the saved one
        return p
    res = E.run("Give me 1 football selection over 2.5 goals with minimum probability 50%", now=NOW, db_path=league,
                pool_fn=pool)
    p = res.proposal
    assert p.selected.empty
    row = p.excluded.set_index("key").loc["epl:g100:o25"]
    assert row["reason_code"] == "record_mismatch" and "price differs" in row["reason"]


def test_goals_records_are_judged_with_the_goals_calibration_and_their_own_record_times(league):
    goals.record_predictions("epl", league, NOW - timedelta(hours=2))
    group = Q.calibration_group("Soccer", "o25", "goals record")
    assert group == Q.calibration_group("Soccer", "o25", "goals screener") == ("Soccer goals", "o25")
    p = A.pool(5, now=NOW, db_path=league)
    legs = p[p["key"].isin(["epl:g100:o25", "epl:g102:o25"])]
    checked, _ = Q.check_legs(legs, now=NOW, db_path=league)
    c = checked.set_index("key")
    assert c.loc["epl:g100:o25", "settlement"] == "pass" and c.loc["epl:g100:o25", "fixture"] == "pass"
    assert "prediction is 2 hours old" in c.loc["epl:g100:o25", "prediction_freshness_note"]
    assert "match data behind this estimate" in c.loc["epl:g102:o25", "prediction_freshness_note"]


def test_the_league_cycle_saves_and_settles_goals_predictions(league, monkeypatch):
    for f in ("ensure_history", "refresh", "fetch_stats", "settle", "predict", "fetch_halftime"):
        monkeypatch.setattr(daily, f, lambda *a, **k: 0)
    out = daily.cycle("epl", league, NOW, force=True)
    assert out["goals_predicted"] == 2 * len(goals.SAVED_MARKETS) and out["goals_settled"] == 0
    assert "value_flags" in out and "goals_error" not in out
    assert daily.cycle("epl", league, NOW + timedelta(hours=1), force=True)["goals_predicted"] == 0


def test_a_goals_prediction_failure_never_stops_the_league_cycle(league, monkeypatch):
    for f in ("ensure_history", "refresh", "fetch_stats", "settle", "predict", "fetch_halftime"):
        monkeypatch.setattr(daily, f, lambda *a, **k: 0)

    def boom(*a, **k):
        raise RuntimeError("disk full")
    monkeypatch.setattr(goals, "record_predictions", boom)
    out = daily.cycle("epl", league, NOW, force=True)
    assert out["goals_error"] == "RuntimeError: disk full" and "value_flags" in out and "predicted" in out


def test_a_database_without_saved_goals_predictions_keeps_the_screener_legs(league):
    p = A.pool(5, now=NOW, db_path=league)
    goals_legs = p[p["sport"].eq("Soccer") & ~p["side"].isin(["home", "draw", "away", "dc1x", "dc12", "dcx2"])]
    assert len(goals_legs) and (goals_legs["source"] == "goals screener").all()
