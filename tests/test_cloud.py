"""Cloud deployment: NBA CDN source, GitHub Releases storage (against an in-memory fake API) and the job runner.

No network access: the CDN payloads are synthetic and GitHub's REST API is simulated.
"""

from __future__ import annotations

import json
import sqlite3
from datetime import UTC, datetime
from itertools import count

import pandas as pd
import pytest

from nba_edge.cloud import job as cloud_job
from nba_edge.cloud import storage
from nba_edge.db import read_sql
from nba_edge.ingestion import cdn_source

# ---------------------------------------------------------------- synthetic CDN payloads

HOME, AWAY = 1610612738, 1610612752  # official team ids (BOS, NYK); players are synthetic


def _player(pid, name, minutes, played="1", **s):
    stats = {"minutes": minutes, "points": 0, "fieldGoalsMade": 0, "fieldGoalsAttempted": 0, "threePointersMade": 0,
             "threePointersAttempted": 0, "freeThrowsMade": 0, "freeThrowsAttempted": 0, "reboundsOffensive": 0,
             "reboundsDefensive": 0, "reboundsTotal": 0, "assists": 0, "steals": 0, "blocks": 0, "turnovers": 0,
             "foulsPersonal": 0, "plusMinusPoints": 0.0, **s}
    return {"personId": pid, "name": name, "played": played, "statistics": stats}


def _team(tid, tri, city, name, score, against, players):
    return {"teamId": tid, "teamTricode": tri, "teamCity": city, "teamName": name, "score": score,
            "players": players,
            "statistics": {"minutes": "PT240M00.00S", "points": score, "pointsAgainst": against,
                           "fieldGoalsMade": 40, "fieldGoalsAttempted": 85, "threePointersMade": 12,
                           "threePointersAttempted": 33, "freeThrowsMade": 18, "freeThrowsAttempted": 22,
                           "reboundsOffensive": 10, "reboundsDefensive": 33, "reboundsTotal": 50,
                           "reboundsPersonal": 43, "assists": 25, "steals": 8, "blocks": 5, "turnovers": 12,
                           "turnoversTotal": 14, "foulsPersonal": 19}}


def boxscore_game(gid="0022600101"):
    home = [_player(1, "Home Starter", "PT36M30.00S", points=30, fieldGoalsMade=11, fieldGoalsAttempted=20,
                    plusMinusPoints=9.0),
            _player(2, "Home Bench", "PT203M30.00S"), _player(3, "Home DNP", "PT00M00.00S", played="0")]
    away = [_player(4, "Away Starter", "PT240M00.00S", points=20)]
    return {"gameId": gid, "gameStatus": 3, "gameEt": "2026-11-18T19:30:00-05:00",
            "homeTeam": _team(HOME, "BOS", "Boston", "Celtics", 118, 109, home),
            "awayTeam": _team(AWAY, "NYK", "New York", "Knicks", 109, 118, away)}


def schedule_payload(season="2026-27"):
    def g(gid, status, home=HOME, away=AWAY):
        return {"gameId": gid, "gameStatus": status, "gameStatusText": "Final" if status == 3 else "7:30 pm ET",
                "gameDateEst": "2026-11-18T00:00:00Z", "gameDateTimeUTC": "2026-11-19T00:30:00Z",
                "postponedStatus": "N", "arenaName": "TD Garden", "isNeutral": False,
                "homeTeam": {"teamId": home, "teamTricode": "BOS", "score": 118 if status == 3 else 0},
                "awayTeam": {"teamId": away, "teamTricode": "NYK", "score": 109 if status == 3 else 0}}
    return {"seasonYear": season, "gameDates": [{"games": [g("0022600101", 3), g("0022600102", 1),
                                                            g("0062600001", 3)]}]}


def test_team_rows_match_league_game_finder_format():
    rows = cdn_source.team_rows(boxscore_game())
    home = next(r for r in rows if r["TEAM_ID"] == HOME)
    away = next(r for r in rows if r["TEAM_ID"] == AWAY)
    assert list(home) == cdn_source.TEAM_COLUMNS
    assert home["SEASON_ID"] == "22026" and home["GAME_DATE"] == "2026-11-18"
    assert home["MATCHUP"] == "BOS vs. NYK" and away["MATCHUP"] == "NYK @ BOS"
    assert home["WL"] == "W" and away["WL"] == "L" and home["PLUS_MINUS"] == 9.0 and away["PLUS_MINUS"] == -9.0
    assert home["TEAM_NAME"] == "Boston Celtics"
    # stats.nba.com conventions: personal rebounds, player turnovers, team MIN = sum of rounded player minutes
    assert home["REB"] == 43 and home["TOV"] == 12 and home["PF"] == 19
    assert home["MIN"] == 37 + 204  # 36:30 -> 37 and 203:30 -> 204 (half-up); DNP excluded
    assert home["FG_PCT"] == round(40 / 85, 3)


def test_player_rows_skip_players_who_did_not_play():
    rows = cdn_source.player_rows(boxscore_game())
    assert {r["PLAYER_ID"] for r in rows} == {1, 2, 4}
    star = next(r for r in rows if r["PLAYER_ID"] == 1)
    assert star["MIN"] == 37 and star["PTS"] == 30 and star["WL"] == "W" and star["PLUS_MINUS"] == 9.0


def test_finished_game_ids_filters_status_and_season_type():
    assert cdn_source.finished_game_ids("2026-27", payload=schedule_payload()) == ["0022600101"]
    with pytest.raises(RuntimeError, match="serves season"):
        cdn_source.finished_game_ids("2025-26", payload=schedule_payload())


@pytest.fixture
def fake_cdn(monkeypatch, tmp_path):
    calls = []

    def fake_get_json(url, timeout):
        calls.append(url)
        if url == cdn_source.SCHEDULE_URL:
            return {"leagueSchedule": schedule_payload()}
        return {"game": boxscore_game(url.rsplit("_", 1)[1].split(".")[0])}

    monkeypatch.setattr(cdn_source, "_get_json", fake_get_json)
    monkeypatch.setattr(cdn_source, "BOXSCORE_CACHE", tmp_path / "box")
    monkeypatch.setenv("NBA_EDGE_DATA_SOURCE", "cdn")
    return calls


def test_cdn_results_and_players_import_incrementally(db_path, fake_cdn, tmp_path, monkeypatch):
    from nba_edge.ingestion import nba_api_fetcher
    from nba_edge.players import ingest

    monkeypatch.setattr(nba_api_fetcher, "RAW_DIR", tmp_path / "raw")
    path, rep = nba_api_fetcher.fetch_and_import_cdn("2026-27", db_path=db_path, out_dir=tmp_path / "raw")
    assert rep.status == "success" and rep.rows_inserted == 2 and path.exists()
    _, prep = ingest.fetch_player_season("2026-27", db_path=db_path, out_dir=tmp_path / "players")
    assert prep.inserted == 3
    # the box score was downloaded once and reused from the disk cache by the player import
    assert sum("boxscore_" in u for u in fake_cdn) == 1
    # second run: nothing new, nothing re-downloaded
    path2, rep2 = nba_api_fetcher.fetch_and_import("2026-27", db_path=db_path)
    assert path2 is None and rep2.status == "skipped"
    assert read_sql("SELECT COUNT(*) n FROM team_games", path=db_path)["n"][0] == 2


def test_cdn_schedule_refresh(db_path, fake_cdn):
    from nba_edge.fixtures import refresh_schedule
    r = refresh_schedule("2026-27", db_path)
    assert r["games"] == 3
    fx = read_sql("SELECT game_id, status, source FROM fixtures ORDER BY game_id", path=db_path)
    assert set(fx["source"]) == {"nba_cdn_schedule"}
    assert dict(zip(fx["game_id"], fx["status"]))["0022600102"] == "scheduled"


def test_auto_source_falls_back_to_cdn(db_path, fake_cdn, monkeypatch, tmp_path):
    from nba_edge.ingestion import nba_api_fetcher

    def blocked(*a, **k):
        raise RuntimeError("NBA Stats API request failed: ReadTimeout")

    monkeypatch.setenv("NBA_EDGE_DATA_SOURCE", "auto")
    monkeypatch.setattr(nba_api_fetcher, "fetch_season_csv", blocked)
    monkeypatch.setattr(nba_api_fetcher, "RAW_DIR", tmp_path / "raw")
    _, rep = nba_api_fetcher.fetch_and_import("2026-27", db_path=db_path)
    assert rep.rows_inserted == 2
    monkeypatch.setenv("NBA_EDGE_DATA_SOURCE", "stats")
    with pytest.raises(RuntimeError, match="ReadTimeout"):
        nba_api_fetcher.fetch_and_import("2026-27", db_path=db_path)


def test_scheduler_interval_override(monkeypatch):
    from nba_edge.evidence_monitor import job_intervals
    assert job_intervals()["monitor"] == 15
    monkeypatch.setenv("NBA_EDGE_SCHED_INTERVALS", "monitor=150,status=150,bogus=1,postgame=x")
    iv = job_intervals()
    assert iv["monitor"] == 150 and iv["status"] == 150 and iv["postgame"] == 180


# ---------------------------------------------------------------- fake GitHub Releases API

class FakeResponse:
    def __init__(self, status=200, payload=None, content=b""):
        self.status_code, self._payload, self.content = status, payload, content
        self.text = json.dumps(payload) if payload is not None else ""

    def json(self):
        return self._payload

    def iter_content(self, n):
        for i in range(0, len(self.content), n):
            yield self.content[i:i + n]

    def __enter__(self):
        return self

    def __exit__(self, *exc):
        return False


class FakeGitHub:
    def __init__(self):
        self.drop_next_upload_response = False
        self.token_can_see_repo = True
        self.release = None
        self.assets: dict[int, dict] = {}
        self.ids = count(1)

    def _asset_json(self, a):
        return {k: a[k] for k in ("id", "name", "size", "updated_at")} | {"url": f"asset://{a['id']}",
                                                                          "state": "uploaded"}

    def get(self, url, headers=None, params=None, stream=False, timeout=None):
        if url.startswith("asset://"):
            return FakeResponse(content=self.assets[int(url[8:])]["data"])
        if "/releases/tags/" in url:
            return FakeResponse(200, self.release) if self.release else FakeResponse(404, {"message": "Not Found"})
        if url.endswith("/repos/owner/repo"):
            return FakeResponse(200, {}) if self.token_can_see_repo else FakeResponse(404, {"message": "Not Found"})
        if url.endswith("/assets"):
            return FakeResponse(200, [self._asset_json(a) for a in self.assets.values()])
        raise AssertionError(url)

    def post(self, url, headers=None, json=None, params=None, data=None, timeout=None):
        if url.endswith("/releases"):
            self.release = {"id": 99, "html_url": "https://example.invalid/release"}
            return FakeResponse(201, self.release)
        aid = next(self.ids)
        self.assets[aid] = {"id": aid, "name": params["name"], "data": data.read(), "size": 0,
                            "updated_at": datetime.now(UTC).isoformat()}
        self.assets[aid]["size"] = len(self.assets[aid]["data"])
        if self.drop_next_upload_response:  # file stored, but the connection drops before the reply
            self.drop_next_upload_response = False
            raise storage.requests_exceptions.ConnectionError("connection reset")
        return FakeResponse(201, self._asset_json(self.assets[aid]))

    def patch(self, url, headers=None, json=None, timeout=None):
        self.assets[int(url.rsplit("/", 1)[1])]["name"] = json["name"]
        return FakeResponse(200, {})

    def delete(self, url, headers=None, timeout=None):
        del self.assets[int(url.rsplit("/", 1)[1])]
        return FakeResponse(204)


@pytest.fixture
def fake_github(monkeypatch, tmp_path):
    gh = FakeGitHub()
    monkeypatch.setattr(storage, "requests", gh)
    monkeypatch.setenv("NBA_EDGE_STORAGE_REPO", "owner/repo")
    monkeypatch.setenv("NBA_EDGE_STORAGE_TOKEN", "test-token")
    monkeypatch.setenv("NBA_EDGE_MODELS_DIR", str(tmp_path / "models"))
    monkeypatch.setenv("NBA_EDGE_LOGS_DIR", str(tmp_path / "logs"))
    monkeypatch.setenv("NBA_EDGE_BACKUP_KEEP_DAYS", "0")  # daily backups tested separately
    return gh


def _make_models(root):
    for v in ("v001_a", "v002_b", "v003_c"):
        (root / v).mkdir(parents=True)
        (root / v / "metadata.json").write_text("{}")
        (root / v / "models.joblib").write_bytes(b"x" * 100)
    (root / "registry.json").write_text(json.dumps({"active": "v002_b", "active_production": "v003_c",
                                                    "versions": ["v001_a", "v002_b", "v003_c"]}))


def test_storage_round_trip_and_replace(db_path, fake_github, tmp_path, monkeypatch):
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO schema_meta(key, value) VALUES ('marker', 'first')")
    _make_models(tmp_path / "models")
    (tmp_path / "logs" / "scheduler").mkdir(parents=True)
    (tmp_path / "logs" / "scheduler" / "2026-11-19.log").write_text("[2026-11-19T10:00:00Z] START daily run\n")

    with pytest.raises(storage.StorageError, match="create-release"):
        storage.push(("db",))
    storage.push(("db", "models", "logs"), create_release=True)
    pushed = sorted(storage.ASSETS[k] for k in ("db", "models", "logs"))
    assert sorted(a["name"] for a in fake_github.assets.values()) == pushed

    # a second push replaces the asset (no leftovers, still one file per bundle)
    with sqlite3.connect(db_path) as con:
        con.execute("UPDATE schema_meta SET value='second' WHERE key='marker'")
    storage.push(("db",))
    assert sorted(a["name"] for a in fake_github.assets.values()) == pushed

    # pull into a fresh machine
    new_db = tmp_path / "fresh" / "nba_edge.db"
    monkeypatch.setenv("NBA_EDGE_DB_PATH", str(new_db))
    monkeypatch.setenv("NBA_EDGE_MODELS_DIR", str(tmp_path / "fresh_models"))
    monkeypatch.setenv("NBA_EDGE_LOGS_DIR", str(tmp_path / "fresh_logs"))
    res = storage.pull()
    assert all("MB" in v for v in res.values())
    assert read_sql("SELECT value FROM schema_meta WHERE key='marker'", path=new_db)["value"][0] == "second"
    m = tmp_path / "fresh_models"
    assert (m / "v001_a" / "metadata.json").exists() and not (m / "v001_a" / "models.joblib").exists()
    assert (m / "v002_b" / "models.joblib").exists() and (m / "v003_c" / "models.joblib").exists()
    assert (tmp_path / "fresh_logs" / "scheduler" / "2026-11-19.log").exists()
    # unchanged assets are not downloaded again
    assert set(storage.pull(only_if_changed=True).values()) == {"unchanged"}


def _make_market_models(root, champions=None, served_bundle=True):
    v_old, v_new = "m000_old", "m001_new"
    for v in (v_old, v_new):
        (root / v).mkdir(parents=True)
        (root / v / "metadata.json").write_text(json.dumps({"version": v}))
        (root / v / "validation_predictions.csv").write_text("game_id,pred\n1,2\n")
        if v != v_new or served_bundle:
            (root / v / "bundle.joblib").write_bytes(b"m" * 100)
    reg = {"champion": None, "versions": [v_old, v_new], "history": [],
           "market_champions": {"total": v_new} if champions is None else champions}
    (root / "registry.json").write_text(json.dumps(reg))
    return reg


def test_market_models_round_trip_preserves_registry_and_legacy_models(db_path, fake_github, tmp_path, monkeypatch):
    """The market registry travels as its own bundle: per-market pointers arrive intact, only served versions
    carry their model file, and the legacy models bundle (moneyline/spread champion) is never touched."""
    mm = tmp_path / "market_models"
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(mm))
    _make_models(tmp_path / "models")
    reg = _make_market_models(mm)
    res = storage.push(("db", "models"), create_release=True)
    legacy_before = next(a for a in fake_github.assets.values() if a["name"] == storage.ASSETS["models"])
    legacy_bytes = bytes(legacy_before["data"]) if "data" in legacy_before else None
    res = storage.push(("market_models",))
    assert "served: m001_new" in res["market_models"]
    names = sorted(a["name"] for a in fake_github.assets.values())
    assert storage.ASSETS["market_models"] in names and storage.ASSETS["models"] in names
    legacy_after = next(a for a in fake_github.assets.values() if a["name"] == storage.ASSETS["models"])
    assert legacy_after["id"] == legacy_before["id"]          # legacy bundle not re-uploaded
    if legacy_bytes is not None:
        assert bytes(legacy_after["data"]) == legacy_bytes

    # a fresh machine (scheduled job / app) pulls it
    monkeypatch.setenv("NBA_EDGE_DB_PATH", str(tmp_path / "fresh" / "nba_edge.db"))
    monkeypatch.setenv("NBA_EDGE_MODELS_DIR", str(tmp_path / "fresh_models"))
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path / "fresh_mm"))
    storage.pull(("db", "models", "market_models"))
    f = tmp_path / "fresh_mm"
    assert json.loads((f / "registry.json").read_text()) == reg
    assert (f / "m001_new" / "bundle.joblib").exists() and (f / "m001_new" / "metadata.json").exists()
    assert not (f / "m000_old" / "bundle.joblib").exists() and (f / "m000_old" / "metadata.json").exists()
    from nba_edge.ml import promotion
    assert {m: promotion.market_champion(m) for m in promotion.MARKETS} == \
        {"moneyline": None, "spread": None, "total": "m001_new"}
    # the legacy deployment still comes from the legacy bundle
    assert json.loads((tmp_path / "fresh_models" / "registry.json").read_text())["active_production"] == "v003_c"


def test_market_models_push_refuses_registry_without_served_model(db_path, fake_github, tmp_path, monkeypatch):
    mm = tmp_path / "market_models"
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(mm))
    _make_market_models(mm, served_bundle=False)
    fake_github.release = {"id": 99, "html_url": "x"}
    with pytest.raises(storage.StorageError, match="bundle.joblib is missing"):
        storage.push(("market_models",))
    assert not any(a["name"].startswith("market_models") for a in fake_github.assets.values())


def test_missing_market_models_bundle_is_optional(db_path, fake_github, tmp_path, monkeypatch):
    """Before the first market push (or if it is removed) jobs still run: every market falls back to legacy."""
    storage.push(("db",), create_release=True)
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(tmp_path / "none"))
    res = storage.pull(("db", "market_models"), required=("db",))
    assert res["market_models"] == "missing"
    from nba_edge.ml import promotion
    assert all(promotion.market_champion(m) is None for m in promotion.MARKETS)


def test_jobs_pull_market_models_but_never_push_them(monkeypatch):
    seen = {}
    monkeypatch.setattr(storage, "pull", lambda what, required: seen.update(pull=what, required=required) or {})
    monkeypatch.setattr(storage, "push", lambda what: seen.setdefault("push", []).append(what) or {})
    from nba_edge import scheduler_job
    monkeypatch.setattr(scheduler_job, "main", lambda argv: 0)
    assert cloud_job.main(["run"]) == 0
    assert "market_models" in seen["pull"] and "market_models" not in seen["required"]
    assert all("market_models" not in w and "models" not in w for w in seen["push"])


def test_pull_refuses_without_database(db_path, fake_github):
    with pytest.raises(storage.StorageError, match="not found"):
        storage.pull()
    fake_github.release = {"id": 99, "html_url": "x"}
    with pytest.raises(storage.StorageError, match="required bundle"):
        storage.pull()


def test_job_runs_nothing_when_download_fails(monkeypatch):
    ran = []
    monkeypatch.setattr(storage, "pull", lambda *a, **k: (_ for _ in ()).throw(storage.StorageError("boom")))
    monkeypatch.setattr(storage, "push", lambda *a, **k: ran.append("push"))
    from nba_edge import scheduler_job
    monkeypatch.setattr(scheduler_job, "main", lambda argv: ran.append(argv) or 0)
    assert cloud_job.main(["cycle"]) == 1 and ran == []


@pytest.mark.parametrize("codes, expected", [({"monitor": 0, "postgame": 4, "status": 1}, 0),
                                             ({"monitor": 6, "postgame": 0, "status": 0}, 0),
                                             ({"monitor": 0, "postgame": 3, "status": 0}, 1)])
def test_job_cycle_runs_all_jobs_and_pushes(monkeypatch, codes, expected):
    ran, pulled = [], {}
    monkeypatch.setattr(storage, "pull", lambda what, required: pulled.update(required=required) or {})
    monkeypatch.setattr(storage, "push", lambda what: ran.append(("push", what)) or {})
    from nba_edge import scheduler_job
    monkeypatch.setattr(scheduler_job, "main", lambda argv: ran.append(argv[0]) or codes[argv[0]])
    assert cloud_job.main(["cycle"]) == expected
    assert ran == ["monitor", "postgame", "status", ("push", ("db", "logs"))]
    assert pulled["required"] == ("db",)


def test_job_run_requires_models(monkeypatch):
    pulled = {}
    monkeypatch.setattr(storage, "pull", lambda what, required: pulled.update(required=required) or {})
    monkeypatch.setattr(storage, "push", lambda what: {})
    from nba_edge import scheduler_job
    monkeypatch.setattr(scheduler_job, "main", lambda argv: 0)
    assert cloud_job.main(["run"]) == 0 and pulled["required"] == ("db", "models")
    assert cloud_job.main(["bogus"]) == 2


def test_frames_have_expected_columns():
    df = pd.DataFrame(cdn_source.player_rows(boxscore_game()), columns=cdn_source.PLAYER_COLUMNS)
    assert not df.empty and list(df.columns) == cdn_source.PLAYER_COLUMNS


def test_upload_survives_dropped_connection_after_store(db_path, fake_github, monkeypatch):
    monkeypatch.setattr(storage, "RETRY_DELAY", 0)
    storage.push(("db",), create_release=True)
    fake_github.drop_next_upload_response = True
    storage.push(("db",))  # the stored .part is recognised as complete and renamed; no duplicate
    assert [a["name"] for a in fake_github.assets.values()] == ["nba_edge.db.gz"]


def test_cleanup_after_upload_survives_a_github_5xx(db_path, fake_github, monkeypatch):
    monkeypatch.setattr(storage, "RETRY_DELAY", 0)
    storage.push(("db",), create_release=True)
    real_delete, failures = fake_github.delete, [502]

    def flaky_delete(url, headers=None, timeout=None):
        if failures:  # GitHub answers "Server Error" once while removing the previous file
            return FakeResponse(failures.pop(), {"message": "Server Error"})
        return real_delete(url, headers=headers, timeout=timeout)

    monkeypatch.setattr(fake_github, "delete", flaky_delete)
    storage.push(("db",))
    assert not failures
    assert [a["name"] for a in fake_github.assets.values()] == ["nba_edge.db.gz"]


def test_network_errors_become_storage_errors(db_path, fake_github, monkeypatch):
    def boom(*a, **k):
        raise storage.requests_exceptions.ConnectionError("down")
    monkeypatch.setattr(fake_github, "get", boom)
    with pytest.raises(storage.StorageError, match="network error"):
        storage.status()


def test_token_without_repo_access_is_reported(db_path, fake_github):
    fake_github.token_can_see_repo = False
    with pytest.raises(storage.StorageError, match="token cannot see owner/repo"):
        storage.pull()


def test_daily_backup_created_once_and_pruned(db_path, fake_github, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_BACKUP_KEEP_DAYS", "14")
    storage.push(("db",), create_release=True)
    storage.push(("db",))
    names = sorted(a["name"] for a in fake_github.assets.values())
    today = datetime.now(UTC).date()
    assert names == [f"backup-{today:%Y-%m-%d}.db.gz", "nba_edge.db.gz"]
    # an expired backup is removed on the next push
    old = next(fake_github.ids)
    fake_github.assets[old] = {"id": old, "name": "backup-2020-01-01.db.gz", "data": b"x", "size": 1,
                               "updated_at": "2020-01-01T00:00:00Z"}
    storage.push(("db",))
    assert "backup-2020-01-01.db.gz" not in {a["name"] for a in fake_github.assets.values()}
    # restore makes the backup the current database
    assert storage._restore_backup_impl(f"{today:%Y-%m-%d}")["restored"].startswith("backup-")


def test_tapping_a_message_opens_its_app_page(db_path, monkeypatch):
    from nba_edge import scheduler_job
    from nba_edge.cloud import notify
    posts = []

    class R:
        status_code = 200
    monkeypatch.setattr(notify.requests, "post", lambda url, data, timeout, headers: posts.append(headers) or R())
    monkeypatch.setenv("NBA_EDGE_NTFY_TOPIC", "test-topic")
    monkeypatch.delenv("NBA_EDGE_APP_URL", raising=False)
    assert notify.send("t", "b", page="match_centre")
    assert "Click" not in posts[-1] and "Actions" not in posts[-1]          # no app address: as before
    for bad in ("", "   ", "not-a-url", "javascript:alert(1)"):
        monkeypatch.setenv("NBA_EDGE_APP_URL", bad)
        notify.send("t", "b", page="match_centre")
        assert "Click" not in posts[-1]
    monkeypatch.setenv("NBA_EDGE_APP_URL", "https://edge.example.app/")
    notify.send("t", "b", page="match_centre")
    assert posts[-1]["Click"] == "https://edge.example.app/match_centre"
    assert posts[-1]["Actions"] == "view, Open in app, https://edge.example.app/match_centre"
    assert posts[-1]["Markdown"] == "yes" and posts[-1]["Tags"] == "agent,basketball"
    notify.send("t", "b")
    assert "Click" not in posts[-1]                                         # no page: no link
    # the pipeline sends each message to its page: picks -> Match Centre, failures -> Data Collection
    pages = []
    monkeypatch.setattr(notify, "send", lambda title, msg, **k: pages.append((title, k.get("page"))) or True)
    monkeypatch.setattr(notify, "predictions_message", lambda since, db_path=None: ("picks", "x"))
    monkeypatch.setattr(storage, "pull", lambda *a, **k: {})
    monkeypatch.setattr(storage, "push", lambda *a, **k: {})
    monkeypatch.setattr(scheduler_job, "main", lambda argv: 0)
    cloud_job.main(["run"])
    assert ("picks", "match_centre") in pages
    pages.clear()
    monkeypatch.setattr(scheduler_job, "main", lambda argv: 3)
    cloud_job.main(["cycle"])
    assert pages == [("NBA EDGE: cycle job failed", "data_collection")]


def test_message_pages_exist():
    from pathlib import Path
    import re
    root = Path(__file__).resolve().parent.parent
    used = set(re.findall(r'page="(\w+)"', (root / "nba_edge/cloud/job.py").read_text(encoding="utf-8")))
    assert used >= {"match_centre", "performance_record", "goals_screener"}
    for page in used:                                                       # every link points at a real page
        assert (root / "app_pages" / f"{page}.py").exists(), page
        assert f"app_pages/{page}.py" in (root / "streamlit_app.py").read_text(encoding="utf-8"), page


def test_notifications_after_run_and_on_failure(db_path, monkeypatch):
    from nba_edge import scheduler_job
    from nba_edge.cloud import notify
    sent = []
    monkeypatch.setenv("NBA_EDGE_NTFY_TOPIC", "test-topic")
    monkeypatch.setattr(notify, "send", lambda title, msg, **k: sent.append((title, k.get("priority"))) or True)
    monkeypatch.setattr(notify, "predictions_message", lambda since, db_path=None: ("2 prediction(s)", "x"))
    monkeypatch.setattr(storage, "pull", lambda *a, **k: {})
    monkeypatch.setattr(storage, "push", lambda *a, **k: {})
    monkeypatch.setattr(scheduler_job, "main", lambda argv: 0)
    assert cloud_job.main(["run"]) == 0 and sent == [("2 prediction(s)", None)]
    sent.clear()
    monkeypatch.setattr(scheduler_job, "main", lambda argv: 3)
    assert cloud_job.main(["cycle"]) == 1 and sent == [("NBA EDGE: cycle job failed", "high")]
    sent.clear()
    monkeypatch.delenv("NBA_EDGE_NTFY_TOPIC")
    assert cloud_job.main(["cycle"]) == 1 and sent == []


def test_notification_messages_from_database(db_path):
    import sqlite3
    from nba_edge.cloud import notify
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc, "
                    "home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, pred_total) "
                    "VALUES ('0022600001', '2026-11-19T16:41:00+00:00', 'v1', 'production', '2026-11-19', "
                    "'2026-11-20T01:00:00Z', 1, 2, 'MEM', 'GSW', 0.62, 0.38, 231.0)")
    title, body = notify.predictions_message("2026-11-19T16:40:00+00:00")
    assert title == "NBA picks · Thu Nov 19: 1 game"
    assert "Tracking only" not in body                                   # nothing tracked: no legend for it
    assert body.startswith("**Memphis Grizzlies vs Golden State Warriors**  \nFri 01:00 Ghana time  \n")
    assert "Memphis Grizzlies to win** · 62% likely" in body and "Total points: about 231" in body
    assert notify.predictions_message("2026-11-19T17:00:00+00:00") is None


def test_predictions_message_includes_predicted_score(db_path):
    import sqlite3
    from nba_edge.cloud import notify
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc, "
                    "home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, pred_total, "
                    "pred_home_pts, pred_away_pts) VALUES ('0022600002', '2026-11-19T16:41:00+00:00', 'v1', "
                    "'production', '2026-11-19', '2026-11-20T01:00:00Z', 1, 2, 'MEM', 'GSW', 0.62, 0.38, 231.0, "
                    "118.4, 112.6)")
    _, body = notify.predictions_message("2026-11-19T16:40:00+00:00")
    assert "Predicted score: Grizzlies 118 – 113 Warriors" in body and "Total points: about 231" in body
