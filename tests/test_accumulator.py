"""Accumulator builder maths (nba_edge.accumulator)."""

import pandas as pd
import pytest

from nba_edge import accumulator as A


def _legs(*rows):
    return pd.DataFrame([{"match_key": m, "prob": p, "price": pr} for m, p, pr in rows])


def test_combine_probability_price_and_ev():
    c = A.combine(_legs(("a", 0.8, 1.30), ("b", 0.7, 1.50), ("c", 0.9, 1.10)))
    assert c["prob"] == pytest.approx(0.504) and c["fair_price"] == pytest.approx(1 / 0.504)
    assert c["price"] == pytest.approx(1.30 * 1.50 * 1.10) and c["ev"] == pytest.approx(0.504 * 2.145 - 1)


def test_combine_without_prices_and_same_match():
    c = A.combine(_legs(("a", 0.8, 1.30), ("b", 0.7, float("nan"))))
    assert c["price"] is None and c["ev"] is None and c["priced_legs"] == 1
    with pytest.raises(ValueError, match="one leg per match"):
        A.combine(_legs(("a", 0.8, 1.3), ("a", 0.6, 1.9)))


def test_history_check_counts_days_where_every_leg_hit():
    t = pd.to_datetime(["2026-11-01T15:00Z", "2026-11-01T18:00Z", "2026-11-02T15:00Z", "2026-11-02T18:00Z"], utc=True)
    df = pd.DataFrame({"t": t, "status": "final", "passes": 6, "league_goals": 2.7,
                       "best_prob": [0.8, 0.8, 0.8, 0.8], "best_hit": [1.0, 1.0, 1.0, 0.0]})
    h = A.history_check(df, 2)
    assert h["days"] == 2 and h["wins"] == 1 and h["win_rate"] == 0.5 and h["avg_estimate"] == pytest.approx(0.64)


import sqlite3  # noqa: E402

from nba_edge.cloud import storage  # noqa: E402
from nba_edge.leagues import health, store  # noqa: E402


@pytest.fixture
def mem_store(monkeypatch):
    box = {}
    monkeypatch.setattr(storage, "read_json", lambda name, token=None: box.get(name))
    monkeypatch.setattr(storage, "write_json", lambda name, obj, token=None: box.__setitem__(name, obj))
    monkeypatch.setenv("NBA_EDGE_STORAGE_WRITE_TOKEN", "w-token")
    return box


def _game(league, gid, status, hs=None, as_=None):
    return {"league": league, "game_id": gid, "season": 2027, "game_date": "2026-12-05",
            "tipoff_utc": "2026-12-05T15:00Z", "home_id": "H", "home_name": "Home FC", "home_abbr": "HOM",
            "away_id": "A", "away_name": "Away FC", "away_abbr": "AWY", "neutral": 0, "status": status,
            "home_score": hs, "away_score": as_}


def _leg(key, side, prob=0.8, price=None):
    league, gid, _ = key.split(":", 2)
    return {"key": key, "match_key": f"{league}:{gid}", "sport": "x", "competition": "x", "match": key,
            "t": pd.Timestamp("2026-12-05T15:00Z"), "market": side, "side": side, "prob": prob, "price": price}


def test_save_grade_notify_and_delete(db_path, mem_store):
    store.upsert_games([_game("epl", "1", "final", 2, 1), _game("epl", "2", "final", 1, 1),
                        _game("nhl", "3", "final", 4, 2), _game("ucl", "4", "final_et", 1, 1),
                        _game("epl", "5", "scheduled")], db_path)
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, home_team,"
                    " away_team, status, home_score, away_score, source, updated_at) VALUES ('0022600999', '2026-27', "
                    "'2026-12-05', '2026-12-05T23:00Z', 1, 2, 'BOS', 'NYK', 'final', 110, 101, 't', 'now')")
    won = pd.DataFrame([_leg("epl:1:o15", "o15", price=1.3), _leg("epl:2:draw", "draw", 0.3, 3.4),
                        _leg("nhl:3:pick", "home", 0.6, 1.7), _leg("nba:0022600999:pick", "home", 0.7, 1.4),
                        _leg("ucl:4:home", "home", 0.5, 2.0)])
    s1 = A.save_slip("Weekend", won)
    s2 = A.save_slip("", pd.DataFrame([_leg("epl:1:btts", "btts"), _leg("epl:5:o25", "o25")]))
    s3 = A.save_slip("", pd.DataFrame([_leg("epl:1:u35", "u35"), _leg("epl:2:dcx2", "dcx2")]))
    assert s2["name"] == "2-leg accumulator" and len(A.load_slips()) == 3
    g = {s["id"]: s for s in A.grade(A.load_slips(), db_path)}
    assert g[s1["id"]]["status"] == "won" and g[s1["id"]]["legs_won"] == 4            # ucl leg void (extra time)
    assert [x["status"] for x in g[s1["id"]]["legs"]][-1] == "void"
    assert g[s2["id"]]["status"] == "pending"                                          # btts won, epl:5 not played
    assert g[s3["id"]]["status"] == "won"
    msgs = A.settled_messages(db_path)
    assert len(msgs) == 2 and msgs[0][0].startswith("🧾 Accumulator 'Weekend' WON (4/5 legs) @ ")
    health.mark_sent([k for _, _, k in msgs], db_path)
    assert A.settled_messages(db_path) == []                                           # sent once
    A.delete_slip(s2["id"])
    assert len(A.load_slips()) == 2 and len(A.load_slips(include_deleted=True)) == 3


def test_lost_leg_loses_slip(db_path, mem_store):
    store.upsert_games([_game("epl", "1", "final", 0, 0)], db_path)
    A.save_slip("", pd.DataFrame([_leg("epl:1:o05", "o05")]))
    assert A.grade(A.load_slips(), db_path)[0]["status"] == "lost"


def test_json_asset_round_trip_with_write_token(db_path, monkeypatch):
    from tests.test_cloud import FakeGitHub
    gh = FakeGitHub()
    gh.release = {"id": 99, "html_url": "x"}
    seen = []
    orig_post = gh.post

    def post(url, headers=None, **k):
        seen.append(headers.get("Authorization"))
        return orig_post(url, headers=headers, **k)

    gh.post = post
    monkeypatch.setattr(storage, "requests", gh)
    monkeypatch.setenv("NBA_EDGE_STORAGE_REPO", "owner/repo")
    monkeypatch.setenv("NBA_EDGE_STORAGE_TOKEN", "read-token")
    assert storage.read_json("accumulators.json") is None
    storage.write_json("accumulators.json", [{"id": "a"}], token="write-token")
    assert storage.read_json("accumulators.json") == [{"id": "a"}] and seen == ["Bearer write-token"]


def test_legs_can_be_added_with_buttons_on_phone(monkeypatch):
    """Phones: the dropdown is hard to use, so each selection has an Add button (one leg per match)."""
    from pathlib import Path
    import streamlit as st
    from streamlit.testing.v1 import AppTest
    from nba_edge import accumulator as A
    t = pd.Timestamp("2030-01-01T20:00:00Z")
    pool = pd.DataFrame([
        {"key": "k1", "match_key": "m1", "t": t, "sport": "NBA", "competition": "NBA", "match": "BOS @ LAL",
         "market": "BOS win", "prob": 0.80, "price": 1.3},
        {"key": "k2", "match_key": "m1", "t": t, "sport": "NBA", "competition": "NBA", "match": "BOS @ LAL",
         "market": "Over 220.5", "prob": 0.75, "price": None},
        {"key": "k3", "match_key": "m2", "t": t, "sport": "NHL", "competition": "NHL", "match": "NYR @ BOS",
         "market": "NYR win", "prob": 0.72, "price": 1.5}])
    monkeypatch.setattr(A, "pool", lambda days=5, **k: pool)
    monkeypatch.setattr(A, "history_check", lambda *a, **k: None)
    st.cache_data.clear()
    at = AppTest.from_file(str(Path(__file__).resolve().parent.parent / "app_pages" / "accumulator.py"),
                           default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    at.button(key="acc_add_k1").click().run()
    assert at.session_state["acc_legs"] == ["k1"]
    assert at.button(key="acc_add_k1").label == "Added"               # a second tap takes it out again
    at.button(key="acc_add_k1").click().run()
    assert at.session_state["acc_legs"] == [] and at.button(key="acc_add_k1").label == "Add"
    at.button(key="acc_add_k1").click().run()
    assert at.button(key="acc_add_k2").disabled                       # same match: not independent
    at.button(key="acc_add_k3").click().run()
    assert at.session_state["acc_legs"] == ["k1", "k3"]
    assert any(m.label == "Combined probability" and m.value == "57.6%" for m in at.metric)
    at.session_state["acc_by_name"] = True                            # the list of names, once it is opened
    assert at.run().multiselect(key="acc_legs").value == ["k1", "k3"]
    at.multiselect(key="acc_legs").unselect("k1").run()                # removing still works
    assert at.session_state["acc_legs"] == ["k3"] and not at.button(key="acc_add_k2").disabled


def test_save_needs_only_the_write_token(db_path, monkeypatch):
    """Saving reads and writes the saved accumulators with the write token, so an expired read token cannot stop a
    save; a refused write token is named in the error."""
    from tests.test_cloud import FakeGitHub, FakeResponse
    gh = FakeGitHub()
    gh.release = {"id": 99, "html_url": "x"}
    bad = {"Bearer expired-read-token"}
    for verb in ("get", "post", "patch", "delete"):
        orig = getattr(gh, verb)

        def guarded(url, *a, _orig=orig, headers=None, **k):
            if headers and headers.get("Authorization") in bad:
                return FakeResponse(401, {"message": "Bad credentials"})
            return _orig(url, *a, headers=headers, **k)
        setattr(gh, verb, guarded)
    monkeypatch.setattr(storage, "requests", gh)
    monkeypatch.setenv("NBA_EDGE_STORAGE_REPO", "owner/repo")
    monkeypatch.setenv("NBA_EDGE_STORAGE_TOKEN", "expired-read-token")
    monkeypatch.setenv("NBA_EDGE_STORAGE_WRITE_TOKEN", "write-token")
    s1 = A.save_slip("First", pd.DataFrame([_leg("epl:1:o15", "o15", price=1.3)]))
    s2 = A.save_slip("", pd.DataFrame([_leg("epl:2:btts", "btts")]))
    saved = A.load_slips(token="write-token")
    assert [s["id"] for s in saved] == [s1["id"], s2["id"]]           # the second save kept the first one
    A.delete_slip(s1["id"])
    assert [s["id"] for s in A.load_slips(token="write-token")] == [s2["id"]]
    with pytest.raises(storage.StorageError, match="NBA_EDGE_STORAGE_TOKEN"):   # showing them still names the read token
        A.load_slips()

    bad.add("Bearer write-token")
    with pytest.raises(storage.StorageError, match="NBA_EDGE_STORAGE_WRITE_TOKEN"):
        A.save_slip("", pd.DataFrame([_leg("epl:3:o25", "o25")]))
