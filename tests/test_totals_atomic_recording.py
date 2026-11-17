"""All-or-nothing recording for ``predict-day --require-market`` (D1). Temporary databases, a small SYNTHETIC model,
SYNTHETIC fixtures and quotes from FICTIONAL allowlisted bookmakers only. No network, no real database."""

from datetime import UTC, datetime, timedelta

import pandas as pd
import pytest

from nba_edge.db import get_connection, read_sql
from nba_edge.totals import cli, tracking
from nba_edge.totals.config import TotalsConfig
from nba_edge.totals.tracking import TotalsPredictor as _TotalsPredictor
from tests.test_totals_tracking import (_fixture, _teams, predictor_version, synthetic_allowlist,  # noqa: F401
                                        tdb)

G1, G2 = "0029999991", "0029999992"
_N = {"n": 0}


def _iso(t):
    return pd.Timestamp(t).strftime("%Y-%m-%dT%H:%M:%SZ")


def _snap(db, game, book, line, captured, tip):
    """One complete synthetic Over/Under snapshot, stored as ingestion would."""
    _N["n"] += 1
    with get_connection(db) as conn:
        rid = conn.execute("INSERT INTO odds_refresh_log(provider, started_at_utc, status) VALUES "
                           "('synthetic', ?, 'success')", (_iso(captured),)).lastrowid
        sid = conn.execute("""INSERT INTO odds_snapshots(refresh_id, provider, bookmaker, external_event_id, game_id,
                              captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status,
                              created_at_utc) VALUES (?, 'synthetic', ?, ?, ?, ?, ?, 1, '{}', ?, 'mapped', ?)""",
                           (rid, book, f"ev-{game}", game, _iso(captured), _iso(tip), f"atomic{_N['n']}",
                            _iso(captured))).lastrowid
        for sel in ("over", "under"):
            conn.execute("""INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name,
                            selection, line, decimal_odds, implied_probability, captured_at_utc, source_event_id)
                            VALUES (?, ?, ?, 'total', 'totals', ?, ?, 1.91, ?, ?, ?)""",
                         (sid, game, book, sel, line, 1 / 1.91, _iso(captured), f"ev-{game}"))
        conn.execute("INSERT INTO odds_observations(snapshot_id, refresh_id, observed_at_utc, kind) VALUES "
                     "(?, ?, ?, 'first_capture')", (sid, rid, _iso(captured)))
    return sid


def _rows(db):
    return read_sql("SELECT prediction_id, game_id, created_at_utc, details_json FROM totals_predictions "
                    "ORDER BY prediction_id", path=db)


@pytest.fixture
def run(tdb, predictor_version, monkeypatch):  # noqa: F811
    """Two predictable fixtures on one day, each with a valid decision-time line 10 minutes before ``now``."""
    teams = _teams(tdb)
    last = read_sql("SELECT MAX(game_date) d FROM team_games", path=tdb)["d"].iloc[0]
    day = (pd.Timestamp(last) + pd.Timedelta(days=3)).strftime("%Y-%m-%d")
    tip = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=23)
    _fixture(tdb, G1, teams[0], teams[1], tip=tip.to_pydatetime(), date=day)
    _fixture(tdb, G2, teams[2], teams[3], tip=tip.to_pydatetime(), date=day)
    orig = tracking.TotalsPredictor
    monkeypatch.setattr(tracking, "TotalsPredictor", lambda v: orig(v, TotalsConfig(min_games_per_season=50)))
    now = (tip - pd.Timedelta(hours=6)).to_pydatetime()
    _snap(tdb, G1, "Test Book A", 221.5, now - timedelta(minutes=10), tip)
    _snap(tdb, G2, "Test Book B", 230.5, now - timedelta(minutes=10), tip)
    return {"db": tdb, "day": day, "now": now, "version": predictor_version, "tip": tip}


def _predict(r):
    return tracking.predict_day(r["day"], r["version"], r["db"], now=r["now"], require_market=True)


# ---------------------------------------------------------------- success

def test_atomic_recording_when_every_fixture_passes(run):
    out = _predict(run)
    rows = _rows(run["db"])
    assert rows["game_id"].tolist() == [G1, G2] and out["recorded_ids"] == rows["prediction_id"].tolist()
    assert rows["created_at_utc"].nunique() == 1 and rows["created_at_utc"].iloc[0] == _iso(run["now"])
    assert all(p["market"]["bookmakers"] for p in out["predictions"])


# ---------------------------------------------------------------- evidence changes during the run

def _drop_book_b(monkeypatch):
    from nba_edge.totals import market_config as mc
    books = {k: v for k, v in mc.BOOKMAKERS.items() if k != "Test Book B"}
    monkeypatch.setattr(mc, "BOOKMAKERS", books)
    monkeypatch.setattr(mc, "_ALIAS", {a: c for c, al in books.items() for a in (c.lower(), *al)})


def test_evidence_invalidated_after_readiness_rolls_back_everything(run, monkeypatch):
    """Readiness passes; the final fixture's bookmaker is then removed from the allowlist before recording, so its
    evidence is no longer valid (quotes themselves are immutable in the database)."""
    real = tracking.predict_fixtures

    def invalidate_then_predict(*a, **k):
        _drop_book_b(monkeypatch)
        return real(*a, **k)
    monkeypatch.setattr(tracking, "predict_fixtures", invalidate_then_predict)
    built = []
    real_build = tracking.build_totals_row
    monkeypatch.setattr(tracking, "build_totals_row", lambda p, *a, **k: built.append(p["fixture"]["game_id"]) or
                        real_build(p, *a, **k))
    with pytest.raises(tracking.RecordingRefused) as exc:
        _predict(run)
    assert built == [G1, G2]                                   # the earlier fixture was processed first
    assert exc.value.game_id == G2 and exc.value.recorded == 0
    assert "validation failed" in str(exc.value) and "nothing was recorded" in str(exc.value)
    assert _rows(run["db"]).empty                              # no partial rows


def test_fixture_no_longer_predictable_mid_run_leaves_no_rows(run, monkeypatch):
    """The final fixture is postponed in the database after readiness: its fixture check fails at build time."""
    real = tracking.predict_fixtures

    def postpone_then_predict(*a, **k):
        with get_connection(run["db"]) as conn:
            conn.execute("UPDATE fixtures SET status='postponed' WHERE game_id=?", (G2,))
        return real(*a, **k)
    monkeypatch.setattr(tracking, "predict_fixtures", postpone_then_predict)
    with pytest.raises(tracking.RecordingRefused) as exc:
        _predict(run)
    assert exc.value.game_id == G2 and "validation failed" in str(exc.value) and _rows(run["db"]).empty


def test_final_fixture_failing_after_earlier_fixtures_leaves_no_rows(run, monkeypatch):
    real = tracking.market_evidence

    def lose_g2(game_id, *a, **k):
        ev = real(game_id, *a, **k)
        return {**ev, "bookmakers": [], "reference_bookmaker": None} if game_id == G2 else ev
    monkeypatch.setattr(tracking, "market_evidence", lose_g2)
    with pytest.raises(tracking.RecordingRefused) as exc:
        _predict(run)
    assert exc.value.game_id == G2 and _rows(run["db"]).empty


# ---------------------------------------------------------------- insertion failure halfway

def test_insertion_failure_halfway_rolls_back_the_transaction(run, monkeypatch):
    real = tracking._insert_row
    calls = {"n": 0}

    def fail_second(conn, row):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated disk error")
        return real(conn, row)                                 # the first row IS inserted inside the transaction
    monkeypatch.setattr(tracking, "_insert_row", fail_second)
    with pytest.raises(tracking.RecordingRefused) as exc:
        _predict(run)
    assert calls["n"] == 2 and exc.value.game_id == G2
    assert "insertion failed: simulated disk error" in str(exc.value)
    assert _rows(run["db"]).empty                              # the first insert was rolled back


# ---------------------------------------------------------------- CLI

def test_cli_reports_rollback_with_exit_code_5_and_no_traceback(tdb, predictor_version, monkeypatch, capsys):  # noqa: F811
    teams = _teams(tdb)
    tip = datetime.now(UTC) + timedelta(hours=6)
    day = (tip - timedelta(hours=6)).strftime("%Y-%m-%d")
    _fixture(tdb, G1, teams[0], teams[1], tip=tip, date=day)
    _fixture(tdb, G2, teams[2], teams[3], tip=tip, date=day)
    _snap(tdb, G1, "Test Book A", 221.5, datetime.now(UTC) - timedelta(minutes=10), tip)
    _snap(tdb, G2, "Test Book B", 230.5, datetime.now(UTC) - timedelta(minutes=10), tip)
    orig = tracking.TotalsPredictor
    monkeypatch.setattr(tracking, "TotalsPredictor", lambda v: orig(v, TotalsConfig(min_games_per_season=50)))
    real = tracking._insert_row
    calls = {"n": 0}

    def fail_second(conn, row):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("simulated disk error")
        return real(conn, row)
    monkeypatch.setattr(tracking, "_insert_row", fail_second)
    code = cli.main(["predict-day", "--date", day, "--version", predictor_version, "--require-market"])
    out = capsys.readouterr().out
    assert code == 5
    assert "refused: insertion failed: simulated disk error" in out
    assert "nothing was recorded (the whole run was rolled back)" in out
    assert _rows(tdb).empty


def test_cli_validation_refusal_message(monkeypatch, capsys, db_path):
    def refuse(*a, **k):
        raise tracking.RecordingRefused("validation failed: no valid decision-time totals line at X", G2)
    monkeypatch.setattr(tracking, "predict_day", refuse)
    assert cli.main(["predict-day", "--date", "2031-01-20", "--require-market"]) == 5
    out = capsys.readouterr().out
    assert f"refused: validation failed: no valid decision-time totals line at X ({G2}); nothing was recorded" in out


# ---------------------------------------------------------------- ordinary runs are unchanged

def test_ordinary_run_records_per_row_without_market_requirement(run, monkeypatch):
    _drop_book_b(monkeypatch)                                  # G2 has no valid line: still recorded, as before
    out = tracking.predict_day(run["day"], run["version"], run["db"], now=run["now"])
    rows = _rows(run["db"])
    assert rows["game_id"].tolist() == [G1, G2] and len(out["recorded_ids"]) == 2
    import json
    assert json.loads(rows["details_json"].iloc[1])["market"]["bookmakers"] == []



# ---------------------------------------------------------------- F4: unexpected build-phase errors are refusals

def test_runtime_error_from_model_verification_is_an_accurate_refusal(run, monkeypatch):
    calls = {"n": 0}
    real_verify = _TotalsPredictor.verify

    def verify_fails_on_second_fixture(self):
        calls["n"] += 1
        if calls["n"] == 2:
            raise RuntimeError("totals artifact changed on disk after loading")
        return real_verify(self)
    monkeypatch.setattr(_TotalsPredictor, "verify", verify_fails_on_second_fixture)
    with pytest.raises(tracking.RecordingRefused) as exc:
        _predict(run)
    msg = str(exc.value)
    assert exc.value.game_id == G2 and exc.value.recorded == 0
    assert "validation failed: RuntimeError: totals artifact changed on disk" in msg and "nothing was recorded" in msg
    assert _rows(run["db"]).empty


def test_cli_reports_build_phase_runtime_error_without_traceback(run, monkeypatch, capsys):
    monkeypatch.setattr(_TotalsPredictor, "verify",
                        lambda self: (_ for _ in ()).throw(RuntimeError("totals artifact changed on disk")))
    monkeypatch.setattr(tracking, "_now", lambda: run["now"])
    code = cli.main(["predict-day", "--date", run["day"], "--version", run["version"], "--require-market"])
    out = capsys.readouterr().out
    assert code == 5 and "refused: validation failed: RuntimeError" in out and "rolled back" in out
    assert _rows(run["db"]).empty


# ---------------------------------------------------------------- F6: the recorder stores the metadata hash

def test_recorded_prediction_carries_the_metadata_hash(run):
    import hashlib
    import json
    _predict(run)
    meta = tracking.models_dir() / run["version"] / "metadata.json"
    want = hashlib.sha256(meta.read_bytes()).hexdigest()
    dists = [json.loads(d) for d in read_sql("SELECT distribution_json FROM totals_predictions",
                                            path=run["db"])["distribution_json"]]
    assert dists and all(d["metadata_sha256"] == want for d in dists)


def test_metadata_change_after_loading_fails_verification(predictor_version, tmp_path, monkeypatch):  # noqa: F811
    p = _TotalsPredictor(predictor_version, TotalsConfig(min_games_per_season=50))
    monkeypatch.setattr(p, "metadata_sha256", "0" * 64)          # as if metadata.json changed after loading
    with pytest.raises(RuntimeError, match="changed on disk"):
        p.verify()



# ---------------------------------------------------------------- N1: pinned VERSIONS refuse any changed file

def _sha(path):
    import hashlib
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _genuine_pin(vdir):
    return {"holdout_sha256": _sha(vdir / "holdout_predictions.csv"), "metadata_sha256": _sha(vdir / "metadata.json"),
            "model_sha256": _sha(vdir / "model.joblib")}


def _pinned_copy(predictor_version, tmp_path, monkeypatch):
    """A TEMPORARY copy of the synthetic model version in its own models folder, pinned to its genuine hashes."""
    import shutil
    from nba_edge.totals import integrity
    src = tracking.models_dir() / predictor_version
    root = tmp_path / "models"
    shutil.copytree(src, root / predictor_version)
    monkeypatch.setenv("NBA_EDGE_TOTALS_MODELS_DIR", str(root))
    monkeypatch.setitem(integrity.TRUSTED_VERSIONS, predictor_version, _genuine_pin(root / predictor_version))
    return root / predictor_version


def _tamper(vdir, which):
    import json
    if which in ("metadata", "both"):
        m = json.loads((vdir / "metadata.json").read_text(encoding="utf-8"))
        m["tampered"] = True
        (vdir / "metadata.json").write_text(json.dumps(m), encoding="utf-8")
    if which in ("holdout", "both"):
        h = pd.read_csv(vdir / "holdout_predictions.csv", dtype={"game_id": str})
        h.loc[h.index[0], "pred_total"] += 0.001
        h.to_csv(vdir / "holdout_predictions.csv", index=False)
    if which == "model":
        with open(vdir / "model.joblib", "ab") as f:
            f.write(b"\0")


def test_genuine_pinned_version_loads(predictor_version, tmp_path, monkeypatch):  # noqa: F811
    _pinned_copy(predictor_version, tmp_path, monkeypatch)
    p = _TotalsPredictor(predictor_version, TotalsConfig(min_games_per_season=50))
    p.verify()


@pytest.mark.parametrize("which,files", [("metadata", "metadata_sha256"), ("holdout", "holdout_sha256"),
                                         ("both", "holdout_sha256, metadata_sha256"), ("model", "model_sha256")])
def test_pinned_version_with_any_changed_file_refuses_to_load(predictor_version, tmp_path, monkeypatch,  # noqa: F811
                                                              which, files):
    vdir = _pinned_copy(predictor_version, tmp_path, monkeypatch)
    _tamper(vdir, which)
    with pytest.raises(RuntimeError, match=f"{files} do not match the trusted pin"):
        _TotalsPredictor(predictor_version, TotalsConfig(min_games_per_season=50))


@pytest.mark.parametrize("which", ["metadata", "holdout", "both", "model"])
def test_change_after_loading_fails_verification_before_recording(predictor_version, tmp_path, monkeypatch,  # noqa: F811
                                                                  which):
    vdir = _pinned_copy(predictor_version, tmp_path, monkeypatch)
    p = _TotalsPredictor(predictor_version, TotalsConfig(min_games_per_season=50))
    _tamper(vdir, which)
    with pytest.raises(RuntimeError, match="changed on disk"):
        p.verify()


def test_pin_tightened_after_loading_fails_verification(predictor_version, tmp_path, monkeypatch):  # noqa: F811
    from nba_edge.totals import integrity
    _pinned_copy(predictor_version, tmp_path, monkeypatch)
    p = _TotalsPredictor(predictor_version, TotalsConfig(min_games_per_season=50))
    monkeypatch.setitem(integrity.TRUSTED_VERSIONS, predictor_version,
                        {**integrity.TRUSTED_VERSIONS[predictor_version], "model_sha256": "0" * 64})
    with pytest.raises(RuntimeError, match="model_sha256 do not match the trusted pin"):
        p.verify()


def test_pinned_version_mismatch_refuses_recording(run, monkeypatch):
    from nba_edge.totals import integrity
    vdir = tracking.models_dir() / run["version"]
    monkeypatch.setitem(integrity.TRUSTED_VERSIONS, run["version"], {**_genuine_pin(vdir), "metadata_sha256": "0" * 64})
    with pytest.raises(RuntimeError, match="trusted pin"):
        tracking.predict_day(run["day"], run["version"], run["db"], now=run["now"])
    assert _rows(run["db"]).empty


def test_new_predictions_of_a_pinned_version_record_the_trusted_hashes(run, monkeypatch):
    import json
    from nba_edge.totals import integrity
    vdir = tracking.models_dir() / run["version"]
    pin = _genuine_pin(vdir)
    monkeypatch.setitem(integrity.TRUSTED_VERSIONS, run["version"], pin)
    _predict(run)
    rows = read_sql("SELECT model_artifact_sha256, distribution_json FROM totals_predictions", path=run["db"])
    assert len(rows) == 2
    for r in rows.itertuples():
        d = json.loads(r.distribution_json)
        assert (d["residual_sha256"], d["metadata_sha256"], r.model_artifact_sha256) == (
            pin["holdout_sha256"], pin["metadata_sha256"], pin["model_sha256"])


T002_DIR = __import__("pathlib").Path(__import__("os").environ.get("NBA_EDGE_T002_HOLDOUT") or "missing").parent


@pytest.mark.skipif(not (T002_DIR / "model.joblib").exists(), reason="t002 artifacts not present on this machine")
def test_real_t002_copy_genuine_loads_and_simultaneous_tampering_is_refused(tmp_path, monkeypatch):
    """On a TEMPORARY COPY of the locked t002 version (the real artifacts are only read)."""
    import shutil
    src = T002_DIR
    root = tmp_path / "models"
    shutil.copytree(src, root / src.name)
    monkeypatch.setenv("NBA_EDGE_TOTALS_MODELS_DIR", str(root))
    _TotalsPredictor(src.name).verify()                                   # genuine files pass the real pin
    _tamper(root / src.name, "both")
    with pytest.raises(RuntimeError, match="holdout_sha256, metadata_sha256 do not match the trusted pin"):
        _TotalsPredictor(src.name)



# ---------------------------------------------------------------- Windows path-alias safety of model loading

def _aliases(version):
    return [version.upper(), version + ".", version + " ", version.upper() + ".", version + "..", version.title()]


@pytest.mark.parametrize("i", range(6))
def test_loader_requires_the_exact_folder_name(predictor_version, tmp_path, monkeypatch, i):  # noqa: F811
    _pinned_copy(predictor_version, tmp_path, monkeypatch)
    alias = _aliases(predictor_version)[i]
    if alias == predictor_version:
        pytest.skip("alias equals the exact name for this version string")
    with pytest.raises(tracking.ModelVersionError, match="does not exactly match an existing model folder"):
        _TotalsPredictor(alias, TotalsConfig(min_games_per_season=50))


def test_loader_refuses_alias_even_for_unpinned_versions(predictor_version, tmp_path, monkeypatch):  # noqa: F811
    import shutil
    root = tmp_path / "models"
    shutil.copytree(tracking.models_dir() / predictor_version, root / predictor_version)
    monkeypatch.setenv("NBA_EDGE_TOTALS_MODELS_DIR", str(root))
    _TotalsPredictor(predictor_version, TotalsConfig(min_games_per_season=50))      # exact name: fine (unpinned)
    with pytest.raises(tracking.ModelVersionError):
        _TotalsPredictor(predictor_version.upper(), TotalsConfig(min_games_per_season=50))


@pytest.mark.parametrize("bad", ["", "../models", "x/y"])
def test_loader_refuses_non_folder_names(predictor_version, tmp_path, monkeypatch, bad):  # noqa: F811
    _pinned_copy(predictor_version, tmp_path, monkeypatch)
    with pytest.raises(tracking.ModelVersionError):
        _TotalsPredictor(bad, TotalsConfig(min_games_per_season=50))


def test_cli_predict_day_alias_is_a_controlled_refusal(run, monkeypatch, capsys):
    monkeypatch.setattr(tracking, "_now", lambda: run["now"])
    code = cli.main(["predict-day", "--date", run["day"], "--version", run["version"].upper()])
    out = capsys.readouterr().out
    assert code == cli.MODEL_EXIT == 7 and "refused: model version not accepted" in out and "Nothing was" in out
    assert _rows(run["db"]).empty


def test_cli_predict_day_pin_mismatch_is_a_controlled_refusal(run, monkeypatch, capsys):
    from nba_edge.totals import integrity
    vdir = tracking.models_dir() / run["version"]
    monkeypatch.setitem(integrity.TRUSTED_VERSIONS, run["version"], {**_genuine_pin(vdir), "model_sha256": "0" * 64})
    monkeypatch.setattr(tracking, "_now", lambda: run["now"])
    assert cli.main(["predict-day", "--date", run["day"], "--version", run["version"]]) == 7
    assert "model_sha256 do not match the trusted pin" in capsys.readouterr().out and _rows(run["db"]).empty


@pytest.mark.skipif(not (T002_DIR / "model.joblib").exists(), reason="t002 artifacts not present on this machine")
@pytest.mark.parametrize("variant", ["T002_20261116-111426", "t002_20261116-111426.", "t002_20261116-111426 "])
def test_real_t002_copy_aliases_are_rejected(tmp_path, monkeypatch, variant):
    """On a TEMPORARY COPY of t002 (the real artifacts are only read): the exact name loads with genuine files; every
    Windows alias is refused before anything is loaded - with genuine files and with both files tampered."""
    import shutil
    root = tmp_path / "models"
    shutil.copytree(T002_DIR, root / T002_DIR.name)
    monkeypatch.setenv("NBA_EDGE_TOTALS_MODELS_DIR", str(root))
    _TotalsPredictor(T002_DIR.name).verify()
    with pytest.raises((tracking.ModelVersionError, tracking.PinIntegrityError)):
        _TotalsPredictor(variant)
    _tamper(root / T002_DIR.name, "both")
    with pytest.raises((tracking.ModelVersionError, tracking.PinIntegrityError)):
        _TotalsPredictor(variant)
    with pytest.raises(tracking.PinIntegrityError, match="holdout_sha256, metadata_sha256 do not match"):
        _TotalsPredictor(T002_DIR.name)



# ---------------------------------------------------------------- registry: alias-safe, pin-checked, read-only

def _registry():
    from nba_edge.totals import registry
    return registry


@pytest.mark.parametrize("make_alias", [str.upper, lambda v: v + ".", lambda v: v + " ", lambda v: "..\\" + v,
                                        lambda v: "../" + v, lambda v: ""])
def test_registry_loaders_refuse_aliases_and_paths(predictor_version, tmp_path, monkeypatch, make_alias):  # noqa: F811
    _pinned_copy(predictor_version, tmp_path, monkeypatch)
    alias = make_alias(predictor_version)
    reg = _registry()
    if alias == "":
        latest = reg._read().get("latest")                                 # empty -> the registry's own latest
        assert latest is None or reg.load_metadata(alias)["version"] == latest
        return
    for loader in (reg.load_metadata, reg.load_model, lambda v: reg.load_frame("holdout_predictions", v)):
        with pytest.raises((tracking.ModelVersionError, tracking.PinIntegrityError)):
            loader(alias)


def test_registry_loaders_work_for_the_exact_name(predictor_version, tmp_path, monkeypatch):  # noqa: F811
    _pinned_copy(predictor_version, tmp_path, monkeypatch)
    reg = _registry()
    assert reg.load_metadata(predictor_version)["version"] == predictor_version
    assert reg.load_model(predictor_version) is not None
    csv = next(p.stem for p in (tracking.models_dir() / predictor_version).glob("*.csv"))
    assert len(reg.load_frame(csv, predictor_version)) > 0


@pytest.mark.parametrize("which", ["metadata", "holdout", "both", "model"])
def test_registry_refuses_a_tampered_pinned_version_before_reading(predictor_version, tmp_path, monkeypatch,  # noqa: F811
                                                                   which):
    vdir = _pinned_copy(predictor_version, tmp_path, monkeypatch)
    _tamper(vdir, which)
    reg = _registry()
    loaded = []
    monkeypatch.setattr(reg.joblib, "load", lambda p: loaded.append(p))
    for loader in (reg.load_metadata, reg.load_model):
        with pytest.raises(tracking.PinIntegrityError, match="do not match the trusted pin"):
            loader(predictor_version)
    assert loaded == []                                                   # joblib never deserialised anything


def test_registry_loaders_are_read_only(predictor_version, tmp_path, monkeypatch):  # noqa: F811
    vdir = _pinned_copy(predictor_version, tmp_path, monkeypatch)
    before = {p.name: p.read_bytes() for p in vdir.iterdir() if p.is_file()}
    reg = _registry()
    reg.load_metadata(predictor_version)
    reg.load_model(predictor_version)
    assert {p.name: p.read_bytes() for p in vdir.iterdir() if p.is_file()} == before


def test_cli_show_alias_and_tampering_are_controlled(predictor_version, tmp_path, monkeypatch, capsys):  # noqa: F811
    vdir = _pinned_copy(predictor_version, tmp_path, monkeypatch)
    assert cli.main(["show", predictor_version.upper()]) == cli.MODEL_EXIT
    assert "refused: model version not accepted" in capsys.readouterr().out
    assert cli.main(["show", predictor_version]) == 0                    # exact name: displays as before
    assert predictor_version in capsys.readouterr().out
    _tamper(vdir, "metadata")
    assert cli.main(["show", predictor_version]) == cli.MODEL_EXIT
    assert "do not match the trusted pin" in capsys.readouterr().out


def test_cli_show_handles_locked_holdout_metadata(predictor_version, tmp_path, monkeypatch, capsys):  # noqa: F811
    """Phase C locked versions (like t002) have hold-out metrics instead of a train/test split."""
    import json
    import shutil
    root = tmp_path / "models"
    shutil.copytree(tracking.models_dir() / predictor_version, root / predictor_version)
    monkeypatch.setenv("NBA_EDGE_TOTALS_MODELS_DIR", str(root))
    meta_path = root / predictor_version / "metadata.json"
    metrics = {"selected": {"n": 100, "total_mae": 15.2, "total_rmse": 19.1, "total_bias": 1.1, "within_10": 0.4,
                            "margin_mae": 10.0, "home_mae": 8.0, "away_mae": 8.0}}
    locked = {"version": predictor_version, "kind": "research_phase_c_locked", "fit_seasons": ["2019-20"],
              "holdout_metrics": metrics, "disclosure": "synthetic"}
    meta_path.write_text(json.dumps(locked), encoding="utf-8")            # temporary copy only (unpinned)
    assert cli.main(["show", predictor_version]) == 0
    out = capsys.readouterr().out
    assert "research_phase_c_locked" in out and "HOLD-OUT" in out
