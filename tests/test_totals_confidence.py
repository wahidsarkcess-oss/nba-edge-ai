"""Prediction Confidence Layer (audit-corrected). Temporary databases and SYNTHETIC evaluation evidence only."""

import hashlib
import json
import math
import os
from datetime import UTC, datetime, timedelta
from pathlib import Path

import numpy as np
import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge.db import get_connection
from nba_edge.totals import confidence as K
from nba_edge.totals import market_config as mc
from nba_edge.totals import schema as totals_schema

APP = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
T0 = datetime(2031, 1, 20, 12, tzinfo=UTC)
FRESH = {"prediction_date": "2031-01-20", "expected_games": 300, "postponed_or_cancelled": 0,
         "latest_complete_date": "2031-01-19"}
CFG = K.ConfidenceConfig()
SMALL = K.ConfidenceConfig(prospective_precision=0.5, min_check=5, min_clusters=8)   # small needs for HIGH tests
# Real t002 hold-out file for the replica test: NBA_EDGE_T002_HOLDOUT, else the repository's artifacts folder.
# The test is skipped when the file is not present (artifacts are not under version control).
T002 = Path(os.environ.get("NBA_EDGE_T002_HOLDOUT") or Path(__file__).resolve().parent.parent / "artifacts"
            / "totals_models" / "t002_20261116-111426" / "holdout_predictions.csv")


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


@pytest.fixture(autouse=True)
def _cache(monkeypatch):
    books = {f"Test Book {i}": (f"test book {i}",) for i in range(4)}      # fictional allowlist (synthetic tests)
    monkeypatch.setattr(mc, "BOOKMAKERS", books)
    monkeypatch.setattr(mc, "_ALIAS", {a: c for c, al in books.items() for a in (c.lower(), *al)})
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _evidence(tmp_path, name="ev", n=3000, model_sd=15.0, base_sd=18.0, coverage=0.80, seed=0, metadata=True,
              date_shock=0.0, bias=0.0, dates=True, days=150):
    """Synthetic hold-out file. ``date_shock`` adds a common error to every game of a date (clustered errors)."""
    rng = np.random.default_rng(seed)
    total = rng.normal(225, 20, n)
    game_dates = pd.date_range("2030-10-20", periods=days, freq="D")[np.arange(n) % days].strftime("%Y-%m-%d")
    shock = pd.Series(rng.normal(0, date_shock, days))[np.arange(n) % days].to_numpy() if date_shock else 0.0
    ids = [f"g{i:05d}" for i in range(n)]
    frames = []
    for model, sd in (("selected", model_sd), *[(b, base_sd) for b in K.SIMPLE_BASELINES]):
        extra = (shock + bias) if model == "selected" else 0.0
        f = pd.DataFrame({"game_id": ids, "season": "2030-31", "total": total,
                          "pred_total": total + rng.normal(0, sd, n) + extra, "model": model})
        if dates:
            f.insert(1, "game_date", game_dates)
        frames.append(f)
    d = tmp_path / name
    d.mkdir()
    csv = d / "holdout_predictions.csv"
    pd.concat(frames).to_csv(csv, index=False)
    if metadata:
        (d / "metadata.json").write_text(json.dumps({"kind": "test", "holdout_metrics": {"selected": {
            "interval_coverage": {"total": coverage, "level": 0.8, "residual_source": "earlier season residuals"}}}}))
    return json.dumps({"residual_source": str(csv), "residual_sha256": hashlib.sha256(csv.read_bytes()).hexdigest(),
                       "method": "empirical"})


@pytest.fixture
def cdb(db_path):
    with get_connection(db_path) as conn:
        totals_schema.apply(conn, _iso(T0))
    return db_path


_N = {"n": 0}


def _book(i, created, minutes_before=10, **over):
    ident = mc.bookmaker_identity("synthetic", f"Test Book {i}")
    e = {"bookmaker": ident["key"], "bookmaker_name": ident["bookmaker_name"], "provider": "synthetic",
         "region": ident["region"], "source_bookmaker": f"Test Book {i}", "snapshot_id": 100 + i, "line": 221.5,
         "over_odds": 1.91, "under_odds": 1.91, "captured_at_utc": _iso(created - timedelta(minutes=minutes_before)),
         "observed_at_utc": _iso(created - timedelta(minutes=minutes_before))}
    return {**e, **over}


def _stored_market(created, minutes_before=10, books=1, **over):
    """SYNTHETIC decision-time evidence in the E3 storage format (fictional bookmakers, temporary databases only)."""
    return {"version": "e3-1", "prediction_created_at_utc": _iso(created),
            "bookmakers": [_book(i, created, minutes_before, **over) for i in range(books)]}


def _with_snapshots(db, game, tipoff, market):
    """Store the SYNTHETIC fixture and one bare snapshot row per stored bookmaker entry, so the evidence references
    real rows of the same fixture (the stored-evidence check resolves every snapshot)."""
    entries = []
    with get_connection(db) as conn:
        conn.execute("""INSERT OR IGNORE INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id,
                        away_team_id, home_team, away_team, status, updated_at) VALUES (?, '2030-31', ?, ?, 1, 2,
                        'HHH', 'AAA', 'scheduled', ?)""", (game, tipoff.strftime("%Y-%m-%d"), _iso(tipoff), _iso(T0)))
        for e in market["bookmakers"]:
            _N["n"] += 1
            sid = conn.execute("""INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id,
                                  captured_at_utc, commence_time_utc, pre_tipoff, raw_payload, payload_hash,
                                  import_status, created_at_utc) VALUES ('synthetic', ?, ?, ?, ?, ?, 1, '{}', ?,
                                  'mapped', ?)""",
                               (e["source_bookmaker"], f"ev{_N['n']}", game, e["captured_at_utc"], _iso(tipoff),
                                f"h{_N['n']}", e["captured_at_utc"])).lastrowid
            entries.append({**e, "snapshot_id": sid})
    return {**market, "bookmakers": entries}


def _pred(db, dist, *, total=225.0, width=40.0, version="t_test", created=T0, tipoff=None, game=None,
          freshness=FRESH, actual=None, settled=None, market=None):
    _N["n"] += 1
    game = game or f"G{_N['n']}"
    tipoff = tipoff or created + timedelta(hours=8)
    if market and market.get("bookmakers"):
        market = _with_snapshots(db, game, tipoff, market)
    row = {"game_id": game, "game_date": tipoff.strftime("%Y-%m-%d"), "tipoff_utc": _iso(tipoff), "home_team_id": 1, "away_team_id": 2,
           "home_team": "HHH", "away_team": "AAA", "created_at_utc": _iso(created), "model_name": "totals:test",
           "model_version": version, "model_artifact": "x", "model_artifact_sha256": "0" * 64,
           "pred_home_pts": total / 2 + 2, "pred_away_pts": total / 2 - 2, "pred_total": total, "pred_margin": 4.0,
           "interval_level": 0.8, "total_lo": total - width / 2, "total_hi": total + width / 2, "margin_lo": -10,
           "margin_hi": 18, "home_lo": 100, "home_hi": 130, "away_lo": 95, "away_hi": 125, "residual_sd": 15.0,
           "distribution_method": "empirical", "distribution_json": dist,
           "details_json": json.dumps({"research_only": True, "results_freshness": freshness,
                                       "market": market or {"bookmakers": []}})}
    with get_connection(db) as conn:
        pid = conn.execute(f"INSERT INTO totals_predictions({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                           tuple(row.values())).lastrowid
        if actual is not None:
            conn.execute("""INSERT INTO totals_settlements(prediction_id, settled_at_utc, outcome, actual_home_pts,
                            actual_away_pts, actual_total, actual_margin) VALUES (?, ?, 'final', ?, ?, ?, ?)""",
                         (pid, _iso(settled or tipoff + timedelta(hours=3)), actual / 2 + 1, actual / 2 - 1, actual, 2))
    return pid


def _one(db, pid, comparisons=None, cfg=CFG):
    return K.assess_all(db, comparisons, cfg).set_index("prediction_id").loc[pid].to_dict()


def _prospective(db, dist, k=60, seed=1, spread=15.0, version="t_test", shift=0.0):
    """k settled predictions on k consecutive days ending the day before T0 (about k/7 weekly clusters)."""
    rng = np.random.default_rng(seed)
    for i in range(k):
        created = T0 - timedelta(days=k + 1 - i)
        _pred(db, dist, version=version, created=created, actual=225 + shift + rng.normal(0, spread))


# ---------------------------------------------------------------- classifications and explanations

def test_medium_historical_evidence_only(cdb, tmp_path):
    pid = _pred(cdb, _evidence(tmp_path))
    r = _one(cdb, pid)
    assert r["classification"] == K.MEDIUM and r["evidence_basis"] == "historical evidence only"
    assert r["explanation"].startswith("MEDIUM (historical evidence only): available - out-of-sample evaluation")
    assert "Missing - prospective validation (0 settled game(s)" in r["explanation"]
    assert r["explanation"].endswith("market evidence (none valid stored with the prediction).")
    assert r["historical_evidence"].startswith("out-of-sample: 3000 games")
    assert r["market"] == K.MARKET_UNAVAILABLE


def test_high_explanation_names_prospective_and_stored_market_evidence(cdb, tmp_path):
    dist = _evidence(tmp_path)
    _prospective(cdb, dist)
    pid = _pred(cdb, dist, market=_stored_market(T0))
    r = _one(cdb, pid, cfg=SMALL)
    assert r["classification"] == K.HIGH and r["prospective_n"] == 60 and r["prospective_clusters"] >= 8
    assert "adequate prospective record" in r["explanation"] and "upper bound below the" in r["explanation"]
    assert r["prospective_ci"][1] < r["thresholds"]["noninferiority_margin"]
    assert "genuine decision-time market evidence stored with the prediction" in r["explanation"]
    assert K.HIGH_NOTE in r["explanation"] and "guarantee" in r["explanation"]
    assert r["market"].startswith("decision-time line stored with prediction")


def test_missing_stored_market_cannot_produce_high_even_with_comparisons(cdb, tmp_path):
    dist = _evidence(tmp_path)
    _prospective(cdb, dist)
    pid = _pred(cdb, dist)                                               # nothing stored with the prediction
    recomputed = pd.DataFrame([{"source": "totals_model", "prediction_id": pid, "bookmaker": "x",
                                "age_at_prediction_min": 5.0}])
    r = _one(cdb, pid, recomputed, cfg=SMALL)
    assert r["classification"] == K.MEDIUM and r["market"] == K.MARKET_UNAVAILABLE
    assert r["evidence_basis"] == "historical and prospective evidence; market evidence unavailable"


def test_stored_market_observed_after_prediction_does_not_count(cdb, tmp_path):
    dist = _evidence(tmp_path)
    _prospective(cdb, dist)
    pid = _pred(cdb, dist, market=_stored_market(T0, minutes_before=-5))
    assert _one(cdb, pid, cfg=SMALL)["classification"] == K.MEDIUM


def test_low_when_any_simple_baseline_is_not_beaten(cdb, tmp_path):
    pid = _pred(cdb, _evidence(tmp_path, model_sd=18.0, base_sd=18.0, seed=3))
    r = _one(cdb, pid)
    assert r["classification"] == K.LOW and "not significantly more accurate than simple baseline(s)" in r["explanation"]


def test_missing_game_dates_means_no_superiority_claim(cdb, tmp_path):
    pid = _pred(cdb, _evidence(tmp_path, dates=False))
    r = _one(cdb, pid)
    assert r["classification"] == K.LOW and "comparison with simple baseline(s) unavailable" in r["explanation"]


def test_every_baseline_must_be_beaten(tmp_path):
    ev, _ = K.evaluation_evidence(_evidence(tmp_path), CFG)
    assert set(ev["baselines"]) == set(K.SIMPLE_BASELINES)
    assert all(v["mean_diff"] + 1.96 * v["se"] < 0 for v in ev["baselines"].values())
    assert "ridge_base" not in ev["baselines"]


def test_low_when_interval_method_miscalibrated(cdb, tmp_path):
    r = _one(cdb, _pred(cdb, _evidence(tmp_path, coverage=0.60)))
    assert r["classification"] == K.LOW and "interval method covered 60.0% of games one season ahead" in r["explanation"]


def test_interval_method_wording(cdb, tmp_path):
    r = _one(cdb, _pred(cdb, _evidence(tmp_path)))
    text = " ".join(r["reasons"])
    assert "interval method covered 80.0% of games one season ahead (earlier season residuals; nominal 80%)" in text
    assert "out of sample (calibrated)" not in text
    assert any("not a per-prediction uncertainty measure" in w for w in r["warnings"])


def test_low_when_prospective_error_is_elevated(cdb, tmp_path):
    dist = _evidence(tmp_path)
    for i in range(10):
        _pred(cdb, dist, created=T0 - timedelta(days=15 - i), actual=225 + (40 if i % 2 else -40))
    r = _one(cdb, _pred(cdb, dist, market=_stored_market(T0)), cfg=SMALL)
    assert r["classification"] == K.LOW and "prospective error is elevated" in r["explanation"]


def test_prospective_interval_coverage_is_reported_and_tested(cdb, tmp_path):
    dist = _evidence(tmp_path)
    for i in range(40):                                                  # all actuals far outside the intervals
        _pred(cdb, dist, created=T0 - timedelta(days=41 - i), actual=225 + (30 if i % 2 else -30), width=20)
    r = _one(cdb, _pred(cdb, dist), cfg=SMALL)
    assert r["prospective_coverage"] == 0.0 and "prospective interval coverage 0% on 40 games" in r["explanation"]


@pytest.mark.parametrize("n,expected", [(3000, K.MEDIUM), (60, K.INSUFFICIENT)])
def test_small_evaluation_sample_is_insufficient(cdb, tmp_path, n, expected):
    r = _one(cdb, _pred(cdb, _evidence(tmp_path, n=n)))
    assert r["classification"] == expected


def test_missing_or_changed_evaluation_evidence_is_insufficient(cdb, tmp_path):
    bad = _pred(cdb, "not json")
    nometa = _pred(cdb, _evidence(tmp_path, name="nometa", metadata=False))
    dist = _evidence(tmp_path, name="changed")
    changed = _pred(cdb, dist)
    Path(json.loads(dist)["residual_source"]).write_text("tampered")
    out = K.assess_all(cdb, None, CFG).set_index("prediction_id")
    assert set(out.loc[[bad, nometa, changed], "classification"]) == {K.INSUFFICIENT}
    assert "model metadata missing" in out.loc[nometa, "explanation"]
    assert "changed since the prediction" in out.loc[changed, "explanation"]


def test_wide_and_narrow_intervals(cdb, tmp_path):
    dist = _evidence(tmp_path)
    wide, narrow = _pred(cdb, dist, width=70.0), _pred(cdb, dist, width=20.0, market=_stored_market(T0))
    out = K.assess_all(cdb, None, CFG).set_index("prediction_id")
    assert out.loc[wide, "classification"] == K.LOW and "no narrower than the spread" in out.loc[wide, "explanation"]
    assert out.loc[narrow, "classification"] == K.MEDIUM                  # narrow interval alone is never HIGH


@pytest.mark.parametrize("freshness,msg", [(None, "not recorded"),
                                           ({**FRESH, "latest_complete_date": None}, "incomplete")])
def test_stale_or_unrecorded_freshness_is_insufficient(cdb, tmp_path, freshness, msg):
    dist = _evidence(tmp_path)
    _prospective(cdb, dist)
    r = _one(cdb, _pred(cdb, dist, freshness=freshness, market=_stored_market(T0)), cfg=SMALL)
    assert r["classification"] == K.INSUFFICIENT and msg in r["explanation"]


def test_winner_engine_projections_are_insufficient(cdb):
    with get_connection(cdb) as conn:
        pid = conn.execute("""INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date,
                              home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, pred_total,
                              total_lo, total_hi) VALUES ('W1', ?, 'v004', 'production', '2031-01-20', 1, 2, 'HHH', 'AAA',
                              0.6, 0.4, 220, 195, 245)""", (T0.isoformat(),)).lastrowid
    out = K.assess_all(cdb, None, CFG)
    r = out[(out["source"] == "winner_engine") & (out["prediction_id"] == pid)].iloc[0]
    assert r["classification"] == K.INSUFFICIENT and "exact model version" in r["explanation"]


def test_model_versions_are_kept_separate(cdb, tmp_path):
    good, weak = _evidence(tmp_path, name="good"), _evidence(tmp_path, name="weak", model_sd=18.0, seed=3)
    for i in range(10):
        _pred(cdb, good, version="vA", created=T0 - timedelta(days=15 - i), actual=225 + (40 if i % 2 else -40))
    a, b, c = (_pred(cdb, good, version="vA"), _pred(cdb, good, version="vB"), _pred(cdb, weak, version="vC"))
    out = K.assess_all(cdb, None, SMALL).set_index("prediction_id")
    assert out.loc[a, "classification"] == K.LOW and out.loc[a, "prospective_n"] == 10
    assert out.loc[b, "prospective_n"] == 0 and out.loc[b, "classification"] == K.MEDIUM
    assert out.loc[c, "classification"] == K.LOW


# ---------------------------------------------------------------- prospective leakage

def test_prospective_counts_only_results_available_before_the_prediction(cdb, tmp_path):
    dist = _evidence(tmp_path)
    ok = _pred(cdb, dist, created=T0 - timedelta(days=2), actual=230)    # settled ~1.6 days before T0
    _pred(cdb, dist, created=T0 - timedelta(hours=10), tipoff=T0 - timedelta(hours=1), actual=231,
          settled=T0 + timedelta(hours=2))                               # tipped off before, settled after T0
    _pred(cdb, dist, created=T0 - timedelta(hours=10), tipoff=T0 - timedelta(hours=1))   # in progress, unsettled
    _pred(cdb, dist, created=T0 - timedelta(days=1), tipoff=T0 + timedelta(hours=1), actual=300)   # future game
    pid = _pred(cdb, dist, actual=150, settled=T0 - timedelta(minutes=1))   # own outcome (even if "settled")
    preds = K.load_predictions(cdb)
    row = preds.set_index("prediction_id").loc[pid].to_dict() | {"prediction_id": pid}
    pr = K.prospective_record(preds, row)
    assert pr["prediction_id"].tolist() == [ok]
    assert _one(cdb, pid)["prospective_n"] == 1


# ---------------------------------------------------------------- clustered inference

def test_clustered_se_formula():
    x = np.array([1.0, 2.0, 3.0, 4.0, 5.0, 6.0])
    g = np.array(["a", "a", "b", "b", "c", "c"])
    sums = pd.Series(x - x.mean()).groupby(g).sum()
    expected = math.sqrt((sums ** 2).sum()) / 6 * math.sqrt(3 / 2)
    assert K.clustered_se(x, g) == pytest.approx(expected)
    iid = x.std(ddof=1) / math.sqrt(6)
    assert K.clustered_se(x, g) > iid                                     # correlated within clusters -> larger
    assert K.clustered_se(x, ["a"] * 6) == float("inf")


def test_bias_warning_requires_significance_under_clustering(cdb, tmp_path):
    # a common per-date shock makes an iid bias test look significant while the clustered test does not
    dist = _evidence(tmp_path, name="clustered", date_shock=12.0, bias=1.0, seed=5)
    ev, _ = K.evaluation_evidence(dist, CFG)
    errs = pd.read_csv(json.loads(dist)["residual_source"]).query("model == 'selected'")
    e = errs["pred_total"] - errs["total"]
    iid_se = e.std(ddof=1) / math.sqrt(len(e))
    assert abs(ev["bias"]) > 1.96 * iid_se and abs(ev["bias"]) <= 1.96 * ev["bias_se"]
    r = _one(cdb, _pred(cdb, dist))
    assert not any(w.startswith("projections averaged") for w in r["warnings"])
    strong = _evidence(tmp_path, name="strong", bias=6.0)
    ev_s, _ = K.evaluation_evidence(strong, CFG)
    assert abs(ev_s["bias"]) > 1.96 * ev_s["bias_se"]                     # significant even when clustered
    warns = _one(cdb, _pred(cdb, strong))["warnings"]
    assert any(w.startswith(f"projections averaged {ev_s['bias']:+.1f} points") for w in warns)


def test_paired_baseline_comparisons_use_clustered_se(tmp_path):
    dist = _evidence(tmp_path, date_shock=8.0, seed=7)
    ev, _ = K.evaluation_evidence(dist, CFG)
    h = pd.read_csv(json.loads(dist)["residual_source"])
    sel = h[h.model == "selected"].set_index("game_id")
    groups = K.cluster_labels(sel["game_date"], "week")
    for b, v in ev["baselines"].items():
        bb = h[h.model == b].set_index("game_id").reindex(sel.index)
        diff = (sel.pred_total - sel.total).abs() - (bb.pred_total - bb.total).abs()
        assert v["se"] == pytest.approx(K.clustered_se(diff, groups))
    assert ev["cluster"] == "week" and ev["clusters"] == len(set(groups))


def test_thresholds_are_derived_and_configurable(tmp_path, monkeypatch):
    ev, _ = K.evaluation_evidence(_evidence(tmp_path), CFG)
    t = ev["thresholds"]
    n_iid = (1.96 * ev["sd_abs_error"] / (0.05 * ev["mae"])) ** 2
    assert t["min_eval_games_iid"] == math.ceil(n_iid)
    assert t["min_eval_games"] == math.ceil(n_iid * ev["deff_mae"]) and ev["deff_mae"] >= 1
    assert t["coverage_tolerance"] == pytest.approx(ev["t_crit"] * math.sqrt(0.8 * 0.2 / 3000 * ev["deff_coverage"]))
    assert ev["t_crit"] == pytest.approx(K.t_crit(CFG, ev["clusters"])) and ev["t_crit"] > 1.96
    monkeypatch.setenv("NBA_EDGE_CONF_CLUSTER", "date")
    assert K.ConfidenceConfig.from_env().cluster == "date"
    monkeypatch.setenv("NBA_EDGE_CONF_CLUSTER", "month")
    with pytest.raises(ValueError):
        K.ConfidenceConfig.from_env()


# ---------------------------------------------------------------- the eight recorded t002 predictions (replica)

@pytest.mark.skipif(not T002.exists(), reason="t002 artifacts not present on this machine")
def test_t002_recorded_predictions_stay_medium_historical_only(cdb):
    """Replica of the 8 live rows (same evidence reference, freshness and empty market) in a TEMPORARY database -
    the live database is not accessed."""
    dist = json.dumps({"residual_source": T002.as_posix(), "method": "empirical",
                       "residual_sha256": "e1cbe8b7bf30d43afe9ea05c785c2423483b6856884ae7bee11db6b9f4ff4af5"})
    created = datetime(2026, 11, 16, 20, 5, 59, tzinfo=UTC)
    fr = {"prediction_date": "2026-11-16", "expected_games": 197, "postponed_or_cancelled": 0,
          "latest_complete_date": "2026-11-15"}
    totals = [220.13, 241.98, 235.75, 220.88, 239.65, 230.43, 236.92, 229.36]
    pids = [_pred(cdb, dist, total=t, width=48.8, version="t002_20261116-111426", created=created, freshness=fr,
                  game=f"00226002{45 + i}") for i, t in enumerate(totals)]
    out = K.assess_all(cdb, None, CFG).set_index("prediction_id").loc[pids]
    assert set(out["classification"]) == {K.MEDIUM} and set(out["evidence_basis"]) == {"historical evidence only"}
    r = out.iloc[0]
    assert r["explanation"].startswith("MEDIUM (historical evidence only): available - out-of-sample evaluation on "
                                       "1230 games, 25 week clusters (2025-26)")
    assert "every simple baseline" in " ".join(r["reasons"])
    assert not any(w.startswith("projections averaged") for w in r["warnings"])   # bias not significant (clustered)
    t = r["thresholds"]
    assert t["min_eval_games_iid"] == 884 and t["min_eval_games"] == 1081 and t["min_prospective_games"] == 1193
    assert t["design_effect"] == pytest.approx(1.223, abs=0.001) and r["eval_clusters"] == 25


# ---------------------------------------------------------------- empty and read-only

def test_empty_database(db_path):
    assert K.assess_all(db_path, None, CFG).empty


def test_assessment_never_modifies_records_or_evidence(cdb, tmp_path):
    dist = _evidence(tmp_path)
    _pred(cdb, dist, created=T0 - timedelta(days=3), actual=230)
    _pred(cdb, dist, market=_stored_market(T0))
    csv = Path(json.loads(dist)["residual_source"])
    before_db, before_csv = Path(cdb).read_bytes(), csv.read_bytes()
    K.assess_all(cdb, None, CFG)
    assert Path(cdb).read_bytes() == before_db and csv.read_bytes() == before_csv


# ---------------------------------------------------------------- page

def test_page_shows_confidence_section(cdb, tmp_path):
    _pred(cdb, _evidence(tmp_path))
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.switch_page("app_pages/model_vs_market_totals.py").run()
    assert not at.exception, at.exception
    conf = next(d.value for d in at.dataframe if "Confidence" in d.value.columns)
    assert list(conf.columns) == ["Match", "Projected total", "80% interval", "Model", "Confidence", "Evidence basis",
                                  "Why", "Historical evidence", "Prospective evidence", "Market evidence",
                                  "Data freshness", "Main warnings"]
    assert conf["Confidence"].tolist() == [K.MEDIUM] and conf["Evidence basis"].tolist() == ["historical evidence only"]
    assert any(e.label == "How confidence is calculated" for e in at.expander)
    assert not [b for b in at.button]


def test_dedicated_confidence_page(cdb, tmp_path):
    _pred(cdb, _evidence(tmp_path))
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.switch_page("app_pages/prediction_confidence.py").run()
    assert not at.exception, at.exception
    conf = next(d.value for d in at.dataframe if "Confidence" in d.value.columns)
    assert conf["Confidence"].tolist() == [K.MEDIUM]
    text = " ".join(e.value for e in at.markdown)
    assert ", ".join(K.NOT_SIMPLE) in text and ", ".join(K.SIMPLE_BASELINES) in text
    assert not [b for b in at.button]


def test_dedicated_confidence_page_empty(cdb):
    at = AppTest.from_file(APP, default_timeout=30)
    at.run()
    at.switch_page("app_pages/prediction_confidence.py").run()
    assert not at.exception, at.exception
    assert any("No stored projections to assess" in i.value for i in at.info)
    assert not [b for b in at.button]


# ---------------------------------------------------------------- cluster-aware sample sizes

def test_design_effect_clustered_and_independent():
    rng = np.random.default_rng(11)
    groups = np.repeat(np.arange(300), 10)
    iid = np.abs(rng.normal(0, 15, 3000))
    assert K.design_effect(iid, groups) < 1.3 and K.design_effect(iid, None) == 1.0
    clustered = np.abs(rng.normal(0, 15, 3000) + np.repeat(rng.normal(0, 15, 300), 10))
    assert K.design_effect(clustered, groups) > 2.0
    assert K.design_effect(np.full(10, 3.0), np.repeat([0, 1], 5)) == 1.0                # no variation


def test_cluster_adjusted_minimum_can_make_a_sample_insufficient(cdb, tmp_path):
    dist = _evidence(tmp_path, n=1500, date_shock=20.0, seed=4)
    ev, _ = K.evaluation_evidence(dist, CFG)
    t = ev["thresholds"]
    assert ev["deff_mae"] > 2 and t["min_eval_games"] > t["min_eval_games_iid"]
    assert t["min_eval_games_iid"] < ev["n"] < t["min_eval_games"]                       # passes only if iid assumed
    r = _one(cdb, _pred(cdb, dist))
    assert r["classification"] == K.INSUFFICIENT and "cluster-adjusted minimum" in r["explanation"]


def test_too_few_clusters_is_insufficient(cdb, tmp_path):
    r = _one(cdb, _pred(cdb, _evidence(tmp_path, days=60)))
    assert r["classification"] == K.INSUFFICIENT and "spans only" in r["explanation"]


# ---------------------------------------------------------------- prospective degradation

def test_prospective_degradation_is_low(cdb, tmp_path):
    dist = _evidence(tmp_path)
    _prospective(cdb, dist, shift=20.0)
    r = _one(cdb, _pred(cdb, dist, market=_stored_market(T0)), cfg=SMALL)
    assert r["classification"] == K.LOW and "prospective error is elevated" in r["explanation"]
    assert r["prospective_ci"][0] > 0 and "95% CI" in r["explanation"]


def test_stable_but_small_prospective_record_is_inconclusive(cdb, tmp_path):
    dist = _evidence(tmp_path)
    _prospective(cdb, dist)
    r = _one(cdb, _pred(cdb, dist, market=_stored_market(T0)), cfg=K.ConfidenceConfig(min_check=5))
    assert r["classification"] == K.MEDIUM
    assert r["evidence_basis"] == "historical and market evidence; prospective validation incomplete"
    w = " ".join(r["warnings"])
    assert "prospective validation inconclusive" in w and "cannot be reliably detected" in w
    assert r["prospective_mdd"] > 0


def test_prospective_sample_below_minimum_check(cdb, tmp_path):
    dist = _evidence(tmp_path)
    _prospective(cdb, dist, k=3)
    r = _one(cdb, _pred(cdb, dist), cfg=SMALL)
    assert r["classification"] == K.MEDIUM and "prospective validation: 3 settled game(s)" in " ".join(r["warnings"])


# ---------------------------------------------------------------- missing prediction intervals

def _assess_with_missing_intervals(cdb, tmp_path, missing):
    dist = _evidence(tmp_path)
    _prospective(cdb, dist)
    pid = _pred(cdb, dist, market=_stored_market(T0))
    preds = K.load_predictions(cdb)
    others = preds.index[preds["prediction_id"] != pid][:missing]
    preds.loc[others, ["total_lo", "total_hi"]] = np.nan                                 # e.g. legacy rows
    row = preds[preds["prediction_id"] == pid].iloc[0].to_dict()
    return K.assess(row, preds, None, SMALL)


def test_missing_intervals_are_not_counted_as_misses(cdb, tmp_path):
    r = _assess_with_missing_intervals(cdb, tmp_path, 30)
    assert r["prospective_interval_missing"] == 30
    assert r["prospective_coverage"] > 0.6                                               # ~0.8, not ~0.4
    assert any("without a valid stored interval" in w for w in r["warnings"])
    assert r["classification"] == K.HIGH


def test_high_requires_assessed_prospective_coverage(cdb, tmp_path):
    r = _assess_with_missing_intervals(cdb, tmp_path, 60)
    assert "prospective_coverage" not in r or pd.isna(r.get("prospective_coverage"))
    assert r["classification"] == K.MEDIUM and "assessed prospective interval coverage" in r["missing_evidence"]


# ---------------------------------------------------------------- stored market evidence in confidence

def test_stale_stored_market_is_rejected_and_reported(cdb, tmp_path):
    dist = _evidence(tmp_path)
    _prospective(cdb, dist)
    r = _one(cdb, _pred(cdb, dist, market=_stored_market(T0, minutes_before=75)), cfg=SMALL)
    assert r["classification"] == K.MEDIUM and r["market"].startswith("stored market evidence rejected: stale")
    assert r["evidence_basis"] == "historical and prospective evidence; market evidence unavailable"


def test_inconsistent_market_timestamps_are_rejected(cdb, tmp_path):
    dist = _evidence(tmp_path)
    _prospective(cdb, dist)
    bad = _stored_market(T0, observed_at_utc="2031-01-20T11:50:00")                      # no timezone
    r = _one(cdb, _pred(cdb, dist, market=bad), cfg=SMALL)
    assert r["classification"] == K.MEDIUM and "invalid observation timestamp" in r["market"]
