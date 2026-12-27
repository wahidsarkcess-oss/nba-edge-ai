"""Saved mixed slips (nba_edge.mixed_slip_store): own file, safe concurrent saves, duplicate codes refused."""

import json
import os
import time
from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest
import requests

from nba_edge import accumulator as A
from nba_edge import mixed_slip as M
from nba_edge import mixed_slip_store as S
from nba_edge.cloud import storage

NOW = datetime(2026, 12, 11, 12, 0, tzinfo=UTC)
LATER = pd.Timestamp("2026-12-12T19:00Z")


def _row(key, sport, match, market, side, prob, price=None, competition=None):
    league, gid, _ = key.split(":", 2)
    return {"key": key, "match_key": f"{league}:{gid}", "sport": sport, "competition": competition or league,
            "match": match, "t": LATER, "market": market, "side": side, "prob": prob,
            "price": float("nan") if price is None else price, "source": "model"}


NBA = _row("nba:0022600111:pick", "NBA", "New York Knicks @ Boston Celtics", "Boston Celtics to win", "home", 0.72,
           1.45, competition="NBA")
LIGA = _row("laliga:9:home", "Soccer", "Barcelona vs Getafe", "Barcelona to win", "home", 0.78, 1.30,
            competition="La Liga")
EPL = _row("epl:701:o15", "Soccer", "Arsenal vs Everton", "Over 1.5", "o15", 0.81, None, competition="Premier League")


def _record(code="ABC123", rows=(NBA, LIGA), stake=10, minutes=0):
    slip, _ = M.build([r["key"] for r in rows], pd.DataFrame(list(rows), columns=A.COLS))
    v = M.validate(slip, {r["key"]: 1.5 for r in rows}, now=NOW)
    return M.new_record(v, code, stake, now=NOW + timedelta(minutes=minutes))


@pytest.fixture(autouse=True)
def _fast(monkeypatch):
    monkeypatch.setattr(S, "WAIT_SECONDS", 0)
    monkeypatch.setattr(storage, "RETRY_DELAY", 0)


@pytest.fixture
def local(tmp_path, monkeypatch):
    for name in ("NBA_EDGE_STORAGE_REPO", "NBA_EDGE_STORAGE_TOKEN", "NBA_EDGE_STORAGE_WRITE_TOKEN", "GITHUB_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    path = tmp_path / "slips" / "mixed_slips.json"
    monkeypatch.setenv("NBA_EDGE_MIXED_SLIPS_PATH", str(path))
    return path


# ---------------------------------------------------------------- local file

def test_save_and_load_round_trip_newest_first(local):
    assert S.load() == [] and S.can_save()
    first, second = _record("ABC123"), _record("XYZ789", rows=(EPL,), minutes=5)
    assert S.save(first) == {"record": first, "warning": None}
    S.save(second)
    assert [r["booking_code"] for r in S.load()] == ["XYZ789", "ABC123"]
    stored = json.loads(local.read_text(encoding="utf-8"))
    assert stored[0] == first and stored[0]["booking_code_verified"] is False
    assert stored[0]["legs"][0]["sportybet_odds"] == 1.5 and stored[0]["legs"][0]["reference_price"] == 1.45
    assert sorted(p.name for p in local.parent.iterdir()) == ["mixed_slips.json"]   # no lock or temp file left


def test_booking_code_kept_exactly_as_pasted(local):
    S.save(_record("  aBc-12/x  "))
    assert S.load()[0]["booking_code"] == "aBc-12/x"            # outer spaces trimmed, case and symbols kept


def test_duplicate_booking_code_is_refused_and_nothing_changes(local):
    S.save(_record("ABC123"))
    before = local.read_bytes()
    with pytest.raises(S.DuplicateSlip, match="already saved"):
        S.save(_record("ABC123", rows=(EPL,)))
    assert local.read_bytes() == before
    S.save(_record("abc123", rows=(EPL,)))                     # a different code (case differs) is a different slip
    assert len(S.load()) == 2


def test_same_selections_under_another_code_warns_but_keeps_both(local):
    S.save(_record("ABC123"))
    out = S.save(_record("NEW999"))
    assert "ABC123" in out["warning"] and "Both slips are kept" in out["warning"]
    assert {r["booking_code"] for r in S.load()} == {"ABC123", "NEW999"}
    assert S.save(_record("OTHER1", rows=(EPL,)))["warning"] is None


def test_saving_the_same_record_twice_keeps_one(local):
    rec = _record()
    S.save(rec)
    S.save(rec)                                                 # e.g. repeated after a lost reply
    assert len(S.load()) == 1


def test_remove_hides_the_slip_and_frees_its_code(local):
    rec = _record("ABC123")
    S.save(rec)
    S.remove(rec["id"])
    assert S.load() == []
    kept = S.load(include_removed=True)
    assert kept[0]["id"] == rec["id"] and kept[0]["removed_at"]
    S.save(_record("ABC123"))                                   # removed slips do not block their code
    assert len(S.load()) == 1
    with pytest.raises(S.StoreError, match="no longer saved"):
        S.remove("missing")


def test_damaged_file_is_never_overwritten(local):
    local.parent.mkdir(parents=True)
    local.write_text('[{"id": "x"}]', encoding="utf-8")         # not a complete record
    before = local.read_bytes()
    with pytest.raises(S.StoreError, match="damaged"):
        S.load()
    with pytest.raises(S.StoreError, match="damaged"):
        S.save(_record())
    local.write_text("{not json", encoding="utf-8")
    before = local.read_bytes()
    with pytest.raises(S.StoreError):
        S.save(_record())
    assert local.read_bytes() == before


def test_incomplete_records_are_refused(local):
    with pytest.raises(ValueError):
        S.save({})
    rec = _record()
    with pytest.raises(ValueError):
        S.save({**rec, "booking_code": "two codes"})
    with pytest.raises(ValueError):
        S.save({**rec, "booking_code": " ABC123"})             # must be stored exactly as checked
    assert not local.exists()


def test_a_save_that_lands_meanwhile_is_kept(local, monkeypatch):
    """Another save lands between this save's read and its write: this save starts again from the newest file."""
    S.save(_record("FIRST1", rows=(EPL,)))
    real, calls = S._local_replace, []

    def racing(records, version):
        calls.append(version)
        if len(calls) == 1:                                      # the other save writes first
            other = S.load() + [_record("OTHER1", rows=(LIGA,))]
            local.write_text(M.dumps_records(other), encoding="utf-8")
        return real(records, version)
    monkeypatch.setattr(S, "_local_replace", racing)
    S.save(_record("MINE01"))
    assert {r["booking_code"] for r in S.load()} == {"FIRST1", "OTHER1", "MINE01"}
    assert len(calls) == 2 and calls[0] != calls[1]


def test_saves_that_keep_clashing_are_refused_not_forced(local, monkeypatch):
    S.save(_record("FIRST1"))
    before = local.read_bytes()
    monkeypatch.setattr(S, "_local_replace", lambda records, version: (_ for _ in ()).throw(S.ConflictError("x")))
    with pytest.raises(S.ConflictError, match="nothing was saved"):
        S.save(_record("MINE01", rows=(EPL,)))
    assert local.read_bytes() == before


def test_local_lock_waits_for_another_save_and_clears_a_stale_one(local, monkeypatch):
    local.parent.mkdir(parents=True)
    lock = local.with_name(local.name + ".lock")
    lock.write_text("1")
    monkeypatch.setattr(S, "LOCK_TIMEOUT", 0.2)
    with pytest.raises(S.ConflictError):
        S.save(_record())
    assert not local.exists()
    old = time.time() - S.LOCK_STALE - 5
    os.utime(lock, (old, old))                                   # left behind by a crashed save
    S.save(_record())
    assert len(S.load()) == 1 and not lock.exists()


# ---------------------------------------------------------------- cloud (data-store release)

class FakeResponse:
    def __init__(self, status=200, payload=None, content=b""):
        self.status_code, self._payload, self.content = status, payload, content
        self.text = json.dumps(payload) if payload is not None else content.decode("utf-8", "replace")

    def json(self):
        return self._payload

    def iter_content(self, size):
        yield self.content

    def __enter__(self):
        return self

    def __exit__(self, *a):
        return False


class FakeRelease:
    """A data-store release: assets keyed by id. GitHub's rules that matter here: deleting a missing asset is 404,
    renaming onto a name another asset has is 422. Hooks inject other saves at chosen moments."""

    def __init__(self):
        self.assets, self.next_id, self.calls = {}, 100, []
        self.on_upload = self.on_delete = None
        self.cut_off_delete = 0      # deletes that go through but whose reply is lost
        self.fail_rename = 0         # renames that fail with 500

    def add(self, name, data: bytes):
        self.next_id += 1
        self.assets[self.next_id] = {"id": self.next_id, "name": name, "state": "uploaded", "size": len(data),
                                     "updated_at": f"2026-12-11T12:00:{self.next_id % 60:02d}Z",
                                     "url": f"https://api.github.com/assets/{self.next_id}", "data": data}
        return self.assets[self.next_id]

    def named(self, name):
        return [a for a in self.assets.values() if a["name"] == name]

    def _public(self, a):
        return {k: v for k, v in a.items() if k != "data"}

    def get(self, url, headers=None, params=None, stream=False, timeout=None):
        self.calls.append(("get", url, headers["Authorization"]))
        if url.endswith("/releases/tags/data-store"):
            return FakeResponse(200, {"id": 1})
        if url.endswith("/releases/1/assets"):
            return FakeResponse(200, [self._public(a) for a in self.assets.values()])
        aid = int(url.rsplit("/", 1)[1])
        return FakeResponse(200, content=self.assets[aid]["data"]) if aid in self.assets else FakeResponse(404, {})

    def post(self, url, headers=None, params=None, data=None, timeout=None):
        self.calls.append(("post", params["name"], headers["Authorization"]))
        body = data.read()
        if self.on_upload:
            hook, self.on_upload = self.on_upload, None
            hook()
        return FakeResponse(201, self._public(self.add(params["name"], body)))

    def delete(self, url, headers=None, timeout=None):
        aid = int(url.rsplit("/", 1)[1])
        self.calls.append(("delete", aid, headers["Authorization"]))
        if self.on_delete:
            hook, self.on_delete = self.on_delete, None
            hook()
        if aid not in self.assets:
            return FakeResponse(404, {"message": "Not Found"})
        del self.assets[aid]
        if self.cut_off_delete:
            self.cut_off_delete -= 1
            raise requests.exceptions.ConnectionError("connection reset")
        return FakeResponse(204)

    def patch(self, url, headers=None, json=None, timeout=None):
        aid = int(url.rsplit("/", 1)[1])
        self.calls.append(("patch", aid, headers["Authorization"]))
        if self.fail_rename:
            self.fail_rename -= 1
            return FakeResponse(500, {})
        if aid not in self.assets:
            return FakeResponse(404, {})
        if any(a["name"] == json["name"] and a["id"] != aid for a in self.assets.values()):
            return FakeResponse(422, {"message": "already_exists"})
        self.assets[aid]["name"] = json["name"]
        return FakeResponse(200, self._public(self.assets[aid]))

    def slips(self):
        (a,) = self.named(S.ASSET)
        return json.loads(a["data"])

    def writes(self):
        return [c for c in self.calls if c[0] in ("post", "delete", "patch")]


@pytest.fixture
def gh(monkeypatch):
    fake = FakeRelease()
    monkeypatch.setattr(storage, "requests", fake)
    monkeypatch.setenv("NBA_EDGE_STORAGE_REPO", "owner/data")
    monkeypatch.setenv("NBA_EDGE_STORAGE_TOKEN", "read-token")
    monkeypatch.setenv("NBA_EDGE_STORAGE_WRITE_TOKEN", "write-token")
    monkeypatch.delenv("GITHUB_TOKEN", raising=False)
    return fake


def test_cloud_without_write_token_never_writes(gh, monkeypatch):
    monkeypatch.delenv("NBA_EDGE_STORAGE_WRITE_TOKEN")
    gh.add(S.ASSET, M.dumps_records([_record("OLD111")]).encode())
    assert not S.can_save()
    assert [r["booking_code"] for r in S.load()] == ["OLD111"]     # reading works with the read token
    with pytest.raises(S.StoreError, match="NBA_EDGE_STORAGE_WRITE_TOKEN"):
        S.save(_record("NEW222", rows=(EPL,)))
    with pytest.raises(S.StoreError, match="NBA_EDGE_STORAGE_WRITE_TOKEN"):
        S.remove(S.load()[0]["id"])
    assert gh.writes() == []


def test_cloud_save_creates_then_replaces_the_file_with_the_write_token(gh):
    acc = gh.add("accumulators.json", b"[]")
    notes = gh.add("research_notes.json", b'[{"id": "n"}]')
    db = gh.add("nba_edge.db.gz", b"db")
    S.save(_record("ABC123"))
    S.save(_record("XYZ789", rows=(EPL,)))
    assert [r["booking_code"] for r in gh.slips()] == ["ABC123", "XYZ789"]
    assert sorted(a["name"] for a in gh.assets.values()) == ["accumulators.json", "mixed_slips.json",
                                                             "nba_edge.db.gz", "research_notes.json"]
    for other in (acc, notes, db):                                  # other files untouched
        assert gh.assets[other["id"]]["data"] == other["data"]
    assert {c[2] for c in gh.writes()} == {"Bearer write-token"}
    assert all(c[1] not in (acc["id"], notes["id"], db["id"]) for c in gh.writes())
    assert {c[2] for c in gh.calls if c[0] == "get"} == {"Bearer read-token"} | {"Bearer write-token"}


def test_cloud_concurrent_save_is_kept_not_overwritten(gh):
    """Another save replaces the file while this one uploads: the old version is gone (delete answers 404), so this
    save drops its upload and starts again from the newest file. Both slips are kept."""
    S.save(_record("FIRST1", rows=(EPL,)))
    gh.on_upload = lambda: S.save(_record("OTHER1", rows=(LIGA,)))
    S.save(_record("MINE01"))
    assert {r["booking_code"] for r in gh.slips()} == {"FIRST1", "OTHER1", "MINE01"}
    assert [a["name"] for a in gh.assets.values()] == [S.ASSET]      # the dropped upload was removed
    assert any(c[0] == "delete" for c in gh.calls)


def test_cloud_first_file_created_by_two_saves_at_once(gh):
    gh.on_upload = lambda: S.save(_record("OTHER1", rows=(LIGA,)))
    S.save(_record("MINE01"))
    assert {r["booking_code"] for r in gh.slips()} == {"OTHER1", "MINE01"}
    assert [a["name"] for a in gh.assets.values()] == [S.ASSET]


def test_cloud_duplicate_code_from_a_concurrent_save_is_refused(gh):
    S.save(_record("FIRST1", rows=(EPL,)))
    gh.on_upload = lambda: S.save(_record("SAME01", rows=(LIGA,)))
    with pytest.raises(S.DuplicateSlip):
        S.save(_record("SAME01"))
    assert {r["booking_code"] for r in gh.slips()} == {"FIRST1", "SAME01"}
    assert [a["name"] for a in gh.assets.values()] == [S.ASSET]


def test_cloud_keeps_refusing_rather_than_forcing(gh, monkeypatch):
    S.save(_record("FIRST1", rows=(EPL,)))
    before = gh.slips()
    n = iter(range(100))

    def other():
        S.save(_record(f"OTHER{next(n)}", rows=(LIGA,)))
        gh.on_upload = other                                        # every attempt meets another save
    gh.on_upload = other
    with pytest.raises(S.ConflictError, match="nothing was saved"):
        S.save(_record("MINE01"))
    gh.on_upload = None
    codes = {r["booking_code"] for r in gh.slips()}
    assert "MINE01" not in codes and {r["booking_code"] for r in before} <= codes


def test_cloud_reader_waits_while_another_save_renames(gh):
    S.save(_record("FIRST1"))
    (asset,) = gh.named(S.ASSET)
    asset["name"] = f"{S.ASSET}.20261211T120000.abcd1234.part"     # between delete and rename
    with pytest.raises(S.StoreError, match="still updating"):
        S.load()                                                    # never read as "no slips"
    with pytest.raises(S.StoreError, match="still updating"):
        S.save(_record("MINE01", rows=(EPL,)))
    assert gh.named(S.ASSET) == []
    asset["name"] = S.ASSET
    assert [r["booking_code"] for r in S.load()] == ["FIRST1"]


def test_cloud_damaged_file_is_never_overwritten(gh):
    gh.add(S.ASSET, b"{broken")
    with pytest.raises(S.StoreError, match="damaged"):
        S.save(_record())
    assert gh.writes() == [] and gh.named(S.ASSET)[0]["data"] == b"{broken"


def test_cloud_lost_delete_reply_still_saves(gh):
    """The old file is deleted but the reply is lost; the retry answers 404. The save goes on and is confirmed."""
    S.save(_record("FIRST1", rows=(EPL,)))
    gh.cut_off_delete = 1
    S.save(_record("MINE01"))
    assert {r["booking_code"] for r in gh.slips()} == {"FIRST1", "MINE01"}


def test_cloud_interrupted_rename_keeps_every_slip(gh):
    S.save(_record("FIRST1", rows=(EPL,)))
    gh.fail_rename = 99
    with pytest.raises(S.StoreError, match="safe in mixed_slips.json.*part"):
        S.save(_record("MINE01"))
    (part,) = [a for a in gh.assets.values() if a["name"].endswith(".part")]
    assert {r["booking_code"] for r in json.loads(part["data"])} == {"FIRST1", "MINE01"}
    gh.fail_rename = 0
    with pytest.raises(S.StoreError, match="still updating"):     # saving stays paused, nothing overwritten
        S.save(_record("LATER1", rows=(LIGA,)))
    assert len([a for a in gh.assets.values() if a["name"].startswith(S.ASSET)]) == 1


def test_cloud_remove_marks_the_slip(gh):
    rec = _record("ABC123")
    S.save(rec)
    S.remove(rec["id"])
    assert S.load() == [] and gh.slips()[0]["removed_at"]


# ---------------------------------------------------------------- phase 4: actual return from SportyBet

def test_set_return_changes_only_that_slip(local):
    a, b = _record("AAA111"), _record("BBB222", rows=(EPL,), minutes=1)
    S.save(a)
    S.save(b)
    before = {r["id"]: r for r in S.load()}
    out = S.set_return(a["id"], "51.604")
    assert out["actual_return"] == 51.6
    after = {r["id"]: r for r in S.load()}
    assert after[a["id"]] == {**before[a["id"]], "actual_return": 51.6}
    assert after[b["id"]] == before[b["id"]]                           # the other slip is untouched
    assert S.set_return(a["id"], 0)["actual_return"] == 0               # a lost slip pays 0
    assert S.set_return(a["id"], None)["actual_return"] is None         # cleared
    assert {r["id"]: r for r in S.load()}[a["id"]] == before[a["id"]]


@pytest.mark.parametrize("bad", [-1, "abc", float("nan"), float("inf"), True, ""])
def test_set_return_refuses_bad_amounts_and_changes_nothing(local, bad):
    rec = _record()
    S.save(rec)
    before = local.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="0 or more"):
        S.set_return(rec["id"], bad)
    assert local.read_text(encoding="utf-8") == before


def test_set_return_on_a_removed_or_unknown_slip_is_refused(local):
    rec = _record()
    S.save(rec)
    S.remove(rec["id"])
    before = local.read_text(encoding="utf-8")
    for slip_id in (rec["id"], "nope"):
        with pytest.raises(S.StoreError, match="no longer saved"):
            S.set_return(slip_id, 10)
    assert local.read_text(encoding="utf-8") == before


def test_set_return_keeps_a_slip_saved_meanwhile(local, monkeypatch):
    rec, other = _record("AAA111"), _record("BBB222", rows=(EPL,), minutes=1)
    S.save(rec)
    real = S._local_replace
    state = {"done": False}

    def racing(records, version):
        if not state["done"]:                      # another save lands between this read and this replace
            state["done"] = True
            S.save(other)
        real(records, version)
    monkeypatch.setattr(S, "_local_replace", racing)
    S.set_return(rec["id"], 12.5)
    got = {r["booking_code"]: r for r in S.load()}
    assert set(got) == {"AAA111", "BBB222"} and got["AAA111"]["actual_return"] == 12.5


def test_cloud_set_return_needs_the_write_token(gh, monkeypatch):
    rec = _record("ABC123")
    S.save(rec)
    assert S.set_return(rec["id"], 20)["actual_return"] == 20 and gh.slips()[0]["actual_return"] == 20
    monkeypatch.delenv("NBA_EDGE_STORAGE_WRITE_TOKEN")
    n = len(gh.writes())
    with pytest.raises(S.StoreError, match="NBA_EDGE_STORAGE_WRITE_TOKEN"):
        S.set_return(rec["id"], 30)
    assert len(gh.writes()) == n and gh.slips()[0]["actual_return"] == 20


def test_set_stake_changes_only_that_slip(local):
    a, b = _record("AAA111"), _record("BBB222", rows=(EPL,), minutes=1)
    S.save(a)
    S.save(b)
    before = {r["id"]: r for r in S.load()}
    assert S.set_stake(a["id"], "20.504")["stake"] == 20.5
    assert {r["id"]: r for r in S.load()} == {**before, a["id"]: {**before[a["id"]], "stake": 20.5}}
    assert S.set_stake(a["id"], None)["stake"] is None
    assert {r["id"]: r for r in S.load()} == {**before, a["id"]: {**before[a["id"]], "stake": None}}


@pytest.mark.parametrize("bad", [-1, 0, 0.004, "abc", float("nan"), float("inf"), True, ""])
def test_set_stake_refuses_bad_amounts_and_changes_nothing(local, bad):
    rec = _record()
    S.save(rec)
    before = local.read_text(encoding="utf-8")
    with pytest.raises(ValueError, match="positive amount"):
        S.set_stake(rec["id"], bad)
    assert local.read_text(encoding="utf-8") == before


def test_set_stake_on_a_removed_or_unknown_slip_is_refused(local):
    rec = _record()
    S.save(rec)
    S.remove(rec["id"])
    before = local.read_text(encoding="utf-8")
    for slip_id in (rec["id"], "nope"):
        with pytest.raises(S.StoreError, match="no longer saved"):
            S.set_stake(slip_id, 10)
    assert local.read_text(encoding="utf-8") == before


@pytest.mark.parametrize("change", [S.set_stake, S.set_return])
def test_an_amount_that_did_not_arrive_is_not_called_saved(local, monkeypatch, change):
    """The file is read once more after the change. It still holds the old amount here."""
    rec = _record()
    S.save(rec)
    before = local.read_text(encoding="utf-8")
    monkeypatch.setattr(S, "_local_replace", lambda *a: None)
    monkeypatch.setattr(S, "WAIT_SECONDS", 0)
    with pytest.raises(S.ConflictError, match="could not be confirmed"):
        change(rec["id"], 20)
    assert local.read_text(encoding="utf-8") == before


def test_cloud_set_stake_needs_the_write_token(gh, monkeypatch):
    rec = _record("ABC123")
    S.save(rec)
    assert S.set_stake(rec["id"], 20)["stake"] == 20 and gh.slips()[0]["stake"] == 20
    monkeypatch.delenv("NBA_EDGE_STORAGE_WRITE_TOKEN")
    n = len(gh.writes())
    with pytest.raises(S.StoreError, match="NBA_EDGE_STORAGE_WRITE_TOKEN"):
        S.set_stake(rec["id"], 30)
    assert len(gh.writes()) == n and gh.slips()[0]["stake"] == 20


def test_pipeline_token_reads_slips_but_cannot_change_them(gh, monkeypatch):
    """The pipeline has only its own token as NBA_EDGE_STORAGE_TOKEN and no write token: it reads, never writes."""
    rec = _record("ABC123")
    S.save(rec)
    monkeypatch.delenv("NBA_EDGE_STORAGE_WRITE_TOKEN")
    monkeypatch.setenv("NBA_EDGE_STORAGE_TOKEN", "pipeline-token")
    n = len(gh.writes())
    assert [r["id"] for r in S.load()] == [rec["id"]]
    for change in (lambda: S.set_return(rec["id"], 1), lambda: S.set_stake(rec["id"], 1), lambda: S.remove(rec["id"]),
                   lambda: S.save(_record("X1"))):
        with pytest.raises(S.StoreError):
            change()
    assert len(gh.writes()) == n
