"""Totals research tracking: immutable predictions, verified-only settlement, performance data.

Research only - nothing here places bets, promotes a model or touches the winner engine's tables.

Recording
    * only fixtures that are 'scheduled' with a future tipoff (same rule as the winner engine) are predicted;
    * every call adds NEW rows; a game may be predicted again (same or other model version) - earlier rows are kept
      (database triggers forbid UPDATE / DELETE);
    * the model artifact is identified by path + sha256 and verified every time it is loaded;
    * bookmaker lines are attached automatically at decision time (Phase E3, ``market_evidence``): per allowlisted
      bookmaker the latest valid, complete, pre-tipoff snapshot observed at or before the prediction and not stale
      (E1 reader). All bookmakers' evidence is kept separately in ``details_json['market']``; the market_* columns
      hold the reference bookmaker (REFERENCE_ORDER tie-break) and prob_* are the model's probabilities at exactly
      that stored line. Without a usable genuine line the market and probability columns are NULL.

Settlement (verified final scores only)
    * sources: imported results (both rows complete: W/L set, >= 235 team minutes, consistent) and the official
      final fixture. If both exist they must agree; an incomplete or disagreeing results row blocks settlement.
    * outcomes stored: 'final' or 'cancelled' (void). Pending reasons are evaluated, never stored.
    * over/under result only against a recorded genuine line; a lean "win/loss" only when the line AND both prices
      were recorded. Model accuracy and market results are separate columns.
"""

from __future__ import annotations

import hashlib
import json
from datetime import UTC, datetime
from functools import lru_cache
from pathlib import Path

import joblib
import numpy as np
import pandas as pd

from nba_edge.config import PROJECT_ROOT
from nba_edge.db import get_connection, read_sql
from nba_edge.totals import evaluation as ev
from nba_edge.totals import market_config as mc
from nba_edge.totals import markets as M
from nba_edge.totals import schema
from nba_edge.totals.config import FEATURE_VERSION, TotalsConfig, models_dir
from nba_edge.totals.data import eligible_games
from nba_edge.totals.integrity import (ModelVersionError, PinIntegrityError, exact_version_folder,  # noqa: F401
                                       pin_mismatches, version_pin)
from nba_edge.totals.probability import TotalDistribution, pit_summary

DEFAULT_VERSION = "t002_20261116-111426"
INTERVAL_LEVEL = 0.8
PENDING_REASONS = ("not started", "in progress", "awaiting results import", "postponed", "missing result",
                   "unverified result")


def _now() -> datetime:
    return datetime.now(UTC)


def _iso(t) -> str:
    t = pd.Timestamp(t)
    t = t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def _sha256(path: Path) -> str:
    return hashlib.sha256(path.read_bytes()).hexdigest()


def _rel(path: Path) -> str:
    try:
        return Path(path).resolve().relative_to(PROJECT_ROOT.resolve()).as_posix()
    except ValueError:
        return Path(path).resolve().as_posix()


# ---------------------------------------------------------------- model artifact + residual distribution

def _exact_version_folder(version: str) -> str:
    """``version`` if it exactly names an existing folder in the models directory (``integrity.exact_version_folder``)."""
    return exact_version_folder(models_dir(), version)


class TotalsPredictor:
    """A saved totals research version: model + out-of-sample residuals of that exact model."""

    def __init__(self, version: str = DEFAULT_VERSION, cfg: TotalsConfig | None = None):
        vdir = models_dir() / _exact_version_folder(version)
        version_pin(version)                  # an alias of a pinned name raises PinIntegrityError (never "unpinned")
        mpath = vdir / "model.joblib"
        if not mpath.exists():
            raise ModelVersionError(f"totals model {version} not found in {models_dir()}")
        self.version, self.cfg = version, cfg or TotalsConfig()
        self.metadata_path = vdir / "metadata.json"
        self.metadata_sha256 = _sha256(self.metadata_path)
        self.artifact, self.artifact_sha256 = mpath, _sha256(mpath)
        self.residual_path, resid = self._residual_frame(vdir)
        self.residual_sha256 = _sha256(self.residual_path)
        self._check_pin()                 # a pinned version with ANY changed file is refused before anything is loaded
        self.meta = json.loads(self.metadata_path.read_text(encoding="utf-8"))
        self.model = joblib.load(mpath)
        self.name = "totals:" + getattr(self.model, "name", type(self.model).__name__)
        self.q = {k: ev.residual_quantiles(resid[a], resid[p]) for k, a, p in (
            ("total", "total", "pred_total"), ("margin", "margin", "pred_margin"),
            ("home", "home_pts", "pred_home_pts"), ("away", "away_pts", "pred_away_pts"))}
        self.dist = TotalDistribution(resid["total"] - resid["pred_total"], "empirical")
        self.distribution = {"method": "empirical", "residual_source": _rel(self.residual_path),
                             "residual_sha256": self.residual_sha256, "metadata_sha256": self.metadata_sha256,
                             "n": int(len(resid)),
                             "mean": self.dist.mean, "sd": self.dist.sd, "bandwidth": self.dist.bandwidth,
                             "season": sorted(resid["season"].unique().tolist()) if "season" in resid else None,
                             "quantiles_total": self.q["total"]}

    @staticmethod
    def _residual_frame(vdir: Path) -> tuple[Path, pd.DataFrame]:
        """Residuals of THIS model on a season it was not fitted on (Phase C hold-out, else Phase B test)."""
        h = vdir / "holdout_predictions.csv"
        if h.exists():
            df = pd.read_csv(h, dtype={"game_id": str})
            return h, df[df["model"] == "selected"]
        t = vdir / "test_predictions.csv"
        if t.exists():
            return t, pd.read_csv(t, dtype={"game_id": str})
        raise FileNotFoundError(f"no out-of-sample predictions stored for {vdir.name}")

    @property
    def features(self) -> list[str]:
        m = self.model
        if hasattr(m, "total_est"):
            return sorted(set(m.total_est.features) | set(m.margin_est.features))
        return list(m.features)

    def _check_pin(self) -> None:
        """For a pinned version (``integrity.TRUSTED_VERSIONS``) the hold-out file, metadata.json and model.joblib
        must ALL match their trusted hashes."""
        bad = pin_mismatches(self.version, self.residual_sha256, self.metadata_sha256, self.artifact_sha256)
        if bad:
            raise PinIntegrityError(f"pinned totals model {self.version}: {', '.join(bad)} do not match the trusted "
                                    "pin; the model is not loaded and nothing can be predicted or recorded")

    def verify(self) -> None:
        if (_sha256(self.artifact) != self.artifact_sha256 or _sha256(self.residual_path) != self.residual_sha256
                or _sha256(self.metadata_path) != self.metadata_sha256):
            raise RuntimeError(f"totals artifact {self.version} changed on disk after loading")
        self._check_pin()

    def predict_frame(self, frame: pd.DataFrame) -> pd.DataFrame:
        p = self.model.predict(frame)
        out = p.copy()
        for k, col in (("total", "pred_total"), ("margin", "pred_margin"), ("home", "pred_home_pts"),
                       ("away", "pred_away_pts")):
            lo, hi = ev.interval(p[col], self.q[k], INTERVAL_LEVEL)
            out[f"{k}_lo"], out[f"{k}_hi"] = lo, hi
        # enforce exact additivity after floating-point arithmetic
        out["pred_home_pts"] = (out["pred_total"] + out["pred_margin"]) / 2
        out["pred_away_pts"] = out["pred_total"] - out["pred_home_pts"]
        out["pred_margin"] = out["pred_home_pts"] - out["pred_away_pts"]
        return out


@lru_cache(maxsize=8)
def _distribution_from_json(text: str) -> TotalDistribution | None:
    d = json.loads(text)
    path = Path(d["residual_source"])
    path = path if path.is_absolute() else PROJECT_ROOT / path
    if not path.exists() or _sha256(path) != d["residual_sha256"]:
        return None
    df = pd.read_csv(path, dtype={"game_id": str})
    if "model" in df:
        df = df[df["model"] == "selected"]
    return TotalDistribution(df["total"] - df["pred_total"], d["method"])


# ---------------------------------------------------------------- market (genuine recorded lines only)

MARKET_EVIDENCE_VERSION = "e3-1"


def market_evidence(game_id: str, created_at: str, projection: float, predictor: TotalsPredictor,
                    db_path: Path | None = None) -> dict:
    """Decision-time bookmaker TOTAL lines for one prediction, selected per bookmaker by the E1 reader.

    The reader's clock is the prediction time, so a snapshot is usable only if it is valid and complete, from an
    allowlisted bookmaker, captured before tipoff, OBSERVED at or before the prediction (and not stale) and already
    STORED in the database at the prediction time (``stored_before``): a snapshot imported later is never attached,
    whatever its capture timestamp says. Every
    bookmaker's evidence is kept separately with model probabilities at THAT bookmaker's own line; lines and prices
    of different bookmakers are never combined. ``reference_bookmaker`` names the one bookmaker whose line goes
    into the prediction row's market columns (first available in ``market_config.REFERENCE_ORDER``)."""
    sel = M.select_total_lines(game_id, created_at, db_path, now=created_at, stored_before=created_at)
    avail = {b: e["decision"] for b, e in sel["bookmakers"].items() if e["decision"]["available"]}
    prov = M.snapshot_provenance([e["snapshot_id"] for e in avail.values()], db_path)
    books = []
    for book, e in sorted(avail.items()):
        model = predictor.dist.over_under(float(projection), e["line"])
        books.append({
            "bookmaker": book, "bookmaker_name": e["bookmaker_name"], "provider": e["provider"],
            "region": e["region"], "source_bookmaker": e["source_bookmaker"], "snapshot_id": int(e["snapshot_id"]),
            "line": e["line"], "over_odds": e["over_odds"], "under_odds": e["under_odds"],
            "captured_at_utc": e["captured_at_utc"], "observed_at_utc": e["observed_at_utc"],
            "provenance": prov.get(int(e["snapshot_id"]), {}),
            "bookmaker_no_vig": {k: e[k] for k in ("implied_over", "implied_under", "overround", "no_vig_over",
                                                   "no_vig_under")},
            "model_probabilities": {k: float(v) for k, v in model.items()}})
    ref = M.reference_line(sel, "decision")
    ref_name = ref["bookmaker"] if ref else (books[0]["bookmaker"] if books else None)
    return {"version": MARKET_EVIDENCE_VERSION, "prediction_created_at_utc": sel["prediction_created_at_utc"],
            "tipoff_utc": sel["tipoff_utc"], "decision_max_age_minutes": sel["decision_max_age_minutes"],
            "decision_limit_source": mc.decision_limit()["source"],
            "rule": "per bookmaker: latest valid pre-tipoff snapshot observed at or before the prediction time, "
                    "already stored at that time, and no older than decision_max_age_minutes; model probabilities at "
                    "each bookmaker's own line",
            "reference_bookmaker": ref_name,
            "reference_rule": "first available bookmaker in market_config.REFERENCE_ORDER, then identity key "
                              "(tie-break only); bookmaker = identity 'provider:region:Name'",
            "bookmakers": books,
            "unavailable": {b: e["decision"]["reason"] for b, e in sel["bookmakers"].items()
                            if not e["decision"]["available"]},
            "rejected_snapshots": sel["rejected"],
            "stored_after_prediction": sel["stored_after"]}


class MarketEvidenceMissing(RuntimeError):
    """Raised by ``predict_day(require_market=True)`` before anything is recorded when a fixture has no valid
    decision-time totals evidence. ``report`` is the ``market_readiness`` result."""

    def __init__(self, report: dict):
        self.report = report
        missing = [g["game_id"] for g in report["games"] if not g["ready"]]
        super().__init__(f"no valid decision-time totals line for {len(missing)} fixture(s): {', '.join(missing)}")


def market_readiness(game_date: str, db_path: Path | None = None, now=None) -> dict:
    """Read-only check: for each predictable fixture of ``game_date``, the decision-time totals evidence that a
    prediction made at ``now`` would carry (same E1 rules as recording). Each usable line shows when it expires
    (observation + NBA_EDGE_DECISION_MAX_AGE_MINUTES). Nothing is written, fetched or imported."""
    now = now or _now()
    at = _iso(now)
    max_age = mc.decision_max_age_minutes()
    fx, skipped = predictable_fixtures(game_date, db_path, now)
    games = []
    for r in fx.to_dict(orient="records"):
        sel = M.select_total_lines(r["game_id"], at, db_path, now=at, stored_before=at)
        books = []
        for key, e in sorted(sel["bookmakers"].items()):
            d = e["decision"]
            if d["available"]:
                exp = M.parse_utc(d["observed_at_utc"]) + pd.Timedelta(minutes=max_age)
                books.append({"bookmaker": key, "line": d["line"], "over_odds": d["over_odds"],
                              "under_odds": d["under_odds"], "observed_at_utc": d["observed_at_utc"],
                              "usable_until_utc": M._iso(exp)})
        games.append({"game_id": r["game_id"], "matchup": f"{r['away_team']} @ {r['home_team']}",
                      "tipoff_utc": r["tipoff_utc"], "ready": bool(books), "bookmakers": books,
                      "unavailable": {b: e["decision"]["reason"] for b, e in sel["bookmakers"].items()
                                      if not e["decision"]["available"]},
                      "rejected": [{"bookmaker": x.get("bookmaker"), "reason": x.get("reason")}
                                   for x in sel["rejected"]]})
    return {"checked_at_utc": at, "game_date": game_date, "decision_max_age_minutes": max_age, "games": games,
            "skipped": skipped, "ready": sum(g["ready"] for g in games),
            "not_ready": sum(not g["ready"] for g in games)}


def _reference_market(evidence: dict) -> dict | None:
    name = evidence["reference_bookmaker"]
    return next((b for b in evidence["bookmakers"] if b["bookmaker"] == name), None)


# ---------------------------------------------------------------- predicting fixtures

def load_history(db_path: Path | None = None) -> pd.DataFrame:
    tg = read_sql("SELECT * FROM team_games ORDER BY game_date, game_id, team_id", path=db_path)
    try:
        fx = read_sql("SELECT game_id, home_team_id, away_team_id, home_score, away_score FROM fixtures "
                      "WHERE status='final' AND home_score IS NOT NULL", path=db_path)
    except Exception:
        fx = None
    return eligible_games(tg, fx)[0]


def predictable_fixtures(game_date: str, db_path: Path | None = None, now=None) -> tuple[pd.DataFrame, list[dict]]:
    from nba_edge.fixtures import is_predictable
    fx = read_sql("SELECT * FROM fixtures WHERE game_date=? ORDER BY tipoff_utc, game_id", (game_date,), path=db_path)
    ok, skipped = [], []
    for r in fx.to_dict(orient="records"):
        good, why = is_predictable(r, now or _now())
        (ok.append(r) if good else skipped.append({"game_id": r["game_id"], "reason": why}))
    return pd.DataFrame(ok), skipped


def predict_fixtures(fixtures: pd.DataFrame, predictor: TotalsPredictor, history: pd.DataFrame) -> tuple[list, list]:
    """Pre-game projections for fixtures, from history only (placeholder rows have no box score)."""
    from nba_edge.ml.pregame import add_placeholder_games
    from nba_edge.totals.features import build_totals_frame
    preds, skipped, games, keep = [], [], [], []
    last = history.groupby("team_id")["game_date"].max()
    for r in fixtures.to_dict(orient="records"):
        h, a = int(r["home_team_id"]), int(r["away_team_id"])
        if h not in last.index or a not in last.index:
            skipped.append({"game_id": r["game_id"], "reason": "team without history"})
        elif str(r["game_date"]) <= max(str(last[h]), str(last[a])):
            skipped.append({"game_id": r["game_id"], "reason": "a team already has a stored game on/after this date"})
        else:
            games.append((h, a, str(r["game_date"])))
            keep.append(r)
    if not games:
        return preds, skipped
    aug = add_placeholder_games(history, games)
    frame = build_totals_frame(aug, predictor.cfg).set_index("game_id")
    missing = [f for f in predictor.features if f not in frame.columns]
    if missing:
        raise RuntimeError(f"feature mismatch with {predictor.version}: {missing[:5]}")
    rows = frame.loc[[f"PRED{i:06d}" for i in range(len(games))]]
    p = predictor.predict_frame(rows)
    data_through = str(history["game_date"].max())
    for i, r in enumerate(keep):
        preds.append({"fixture": r, "projection": p.iloc[i].to_dict(), "data_through": data_through})
    return preds, skipped


class RecordingRefused(RuntimeError):
    """An all-or-nothing (``require_market``) recording run was refused or rolled back. ``recorded`` is always 0:
    the run's single transaction was never committed. ``game_id`` names the fixture that failed, if any."""

    def __init__(self, reason: str, game_id: str | None = None):
        self.reason, self.game_id, self.recorded = reason, game_id, 0
        where = f" ({game_id})" if game_id else ""
        super().__init__(f"{reason}{where}; nothing was recorded (the whole run was rolled back)")


class EvidenceUnavailable(ValueError):
    """Raised while building a row that requires market evidence when no valid decision-time line exists."""


def _insert_row(conn, row: dict) -> int:
    c = conn.execute(f"INSERT INTO totals_predictions({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                     tuple(row.values()))
    return int(c.lastrowid)


def record_totals_prediction(pred: dict, predictor: TotalsPredictor, db_path: Path | None = None, now=None,
                             require_market: bool = False) -> int:
    """Append one immutable prediction row. ``pred`` comes from ``predict_fixtures``. Decision-time bookmaker
    evidence is attached automatically (``market_evidence``); without a usable genuine line every market and
    probability column is NULL - the projection is never used as a line."""
    row = build_totals_row(pred, predictor, db_path, now, require_market=require_market)
    with get_connection(db_path) as conn:
        return _insert_row(conn, row)


def build_totals_row(pred: dict, predictor: TotalsPredictor, db_path: Path | None = None, now=None,
                     require_market: bool = False) -> dict:
    """The complete prediction row for one fixture (fixture checks, artifact verification, decision-time evidence).
    Nothing is written. With ``require_market`` a fixture without a valid decision-time line raises
    ``EvidenceUnavailable``."""
    from nba_edge.fixtures import is_predictable
    now = now or _now()
    created = _iso(now)
    fx, pr = pred["fixture"], pred["projection"]
    with get_connection(db_path) as conn:
        schema.require(conn)
        cur = conn.execute("SELECT * FROM fixtures WHERE game_id=?", (fx["game_id"],)).fetchone()
    if cur is None:
        raise ValueError(f"fixture {fx['game_id']} not found")
    ok, why = is_predictable(dict(cur), now)
    if not ok:
        raise ValueError(f"{fx['game_id']}: {why}")
    predictor.verify()
    evidence = market_evidence(fx["game_id"], created, pr["pred_total"], predictor, db_path)
    if require_market and not evidence["bookmakers"]:
        raise EvidenceUnavailable(f"no valid decision-time totals line at {created}")
    market = _reference_market(evidence)
    probs = market["model_probabilities"] if market else {"over": None, "under": None, "push": None}
    row = {
        "game_id": fx["game_id"], "game_date": str(cur["game_date"]), "tipoff_utc": cur["tipoff_utc"],
        "home_team_id": int(cur["home_team_id"]), "away_team_id": int(cur["away_team_id"]),
        "home_team": cur["home_team"], "away_team": cur["away_team"], "created_at_utc": created,
        "model_name": predictor.name, "model_version": predictor.version, "model_artifact": _rel(predictor.artifact),
        "model_artifact_sha256": predictor.artifact_sha256, "feature_version": FEATURE_VERSION + "+tf-1.1",
        "data_through": pred.get("data_through"),
        **{k: float(pr[k]) for k in ("pred_home_pts", "pred_away_pts", "pred_total", "pred_margin")},
        "interval_level": INTERVAL_LEVEL,
        **{f"{k}_{b}": float(pr[f"{k}_{b}"]) for k in ("total", "margin", "home", "away") for b in ("lo", "hi")},
        "residual_sd": predictor.dist.sd, "distribution_method": "empirical",
        "distribution_json": json.dumps(predictor.distribution),
        "market_line": market["line"] if market else None, "market_bookmaker": market["bookmaker"] if market else None,
        "market_snapshot_id": market["snapshot_id"] if market else None,
        "market_over_odds": market["over_odds"] if market else None,
        "market_under_odds": market["under_odds"] if market else None,
        "market_captured_at_utc": market["captured_at_utc"] if market else None,
        "prob_over": probs["over"], "prob_under": probs["under"], "prob_push": probs["push"],
        "details_json": json.dumps({"research_only": True, "fixture_status_at_prediction": cur["status"],
                                    "market": evidence, "results_freshness": pred.get("freshness")}, default=str),
    }
    return row


def record_all_or_nothing(preds: list[dict], predictor: TotalsPredictor, db_path: Path | None = None,
                          now=None) -> list[int]:
    """Atomic recording for ``require_market`` runs: every row is built and its market evidence re-validated BEFORE
    anything is written, then all rows are inserted in ONE transaction. Any failure (missing evidence, a fixture
    check, an insertion error) rolls the whole transaction back and raises ``RecordingRefused`` - no partial rows."""
    rows = []
    for p in preds:
        gid = p["fixture"]["game_id"]
        try:
            rows.append(build_totals_row(p, predictor, db_path, now, require_market=True))
        except (EvidenceUnavailable, ValueError) as exc:
            raise RecordingRefused(f"validation failed: {exc}", gid) from exc
        except Exception as exc:                                # e.g. artifact verification, database read errors
            raise RecordingRefused(f"validation failed: {type(exc).__name__}: {exc}", gid) from exc
    ids, current = [], None
    try:
        with get_connection(db_path) as conn:
            for row in rows:
                current = row["game_id"]
                ids.append(_insert_row(conn, row))
    except Exception as exc:                                    # get_connection rolled the transaction back
        raise RecordingRefused(f"insertion failed: {exc}", current) from exc
    return ids


def predict_day(game_date: str, version: str = DEFAULT_VERSION, db_path: Path | None = None, now=None,
                record: bool = True, require_market: bool = False) -> dict:
    """Project (and, if ``record``, record) every predictable fixture of ``game_date``. With ``require_market`` the
    whole run is refused (``MarketEvidenceMissing``, nothing recorded) unless every fixture has valid decision-time
    totals evidence at one fixed prediction time, which is then used for every recorded row; the rows are then
    re-validated and written atomically (``record_all_or_nothing``; failure -> ``RecordingRefused``, nothing
    recorded). Without ``require_market`` each row is recorded on its own, as before."""
    from nba_edge.totals.freshness import require_fresh_results
    mc.decision_max_age_minutes()      # an invalid totals setting refuses the run before anything else (no writes)
    if require_market:
        now = now or _now()
        ready = market_readiness(game_date, db_path, now)
        if ready["not_ready"]:
            raise MarketEvidenceMissing(ready)
    fx, skipped = predictable_fixtures(game_date, db_path, now)
    if not len(fx):
        return {"model_version": version, "predicted": 0, "recorded_ids": [], "skipped": skipped, "predictions": [],
                "freshness": None}
    # results freshness guard: refuse (StaleResults) before any model or feature work if earlier results are missing
    freshness = require_fresh_results(game_date, db_path)
    predictor = TotalsPredictor(version)
    preds, skipped2 = predict_fixtures(fx, predictor, load_history(db_path))
    summary = {k: freshness[k] for k in ("prediction_date", "expected_games", "postponed_or_cancelled",
                                         "latest_complete_date")}
    ids = []
    for p in preds:
        p["freshness"] = summary
    if record and require_market:
        ids = record_all_or_nothing(preds, predictor, db_path, now)
    for i, p in enumerate(preds):
        if record and require_market:
            details = json.loads(read_sql("SELECT details_json FROM totals_predictions WHERE prediction_id=?",
                                          (ids[i],), path=db_path)["details_json"].iloc[0])
            p["market"] = details["market"]
        elif record:
            ids.append(record_totals_prediction(p, predictor, db_path, now))
            details = json.loads(read_sql("SELECT details_json FROM totals_predictions WHERE prediction_id=?",
                                          (ids[-1],), path=db_path)["details_json"].iloc[0])
            p["market"] = details["market"]
        else:                                            # dry run: same selection, read-only
            p["market"] = market_evidence(p["fixture"]["game_id"], _iso(now or _now()),
                                          p["projection"]["pred_total"], predictor, db_path)
    return {"model_version": version, "predicted": len(preds), "recorded_ids": ids, "skipped": skipped + skipped2,
            "predictions": preds, "freshness": freshness}


# ---------------------------------------------------------------- settlement

def _verified_rows(rows: pd.DataFrame, home_id: int, away_id: int) -> tuple[dict | None, str | None]:
    if set(rows["team_id"].astype(int)) != {home_id, away_id} or len(rows) != 2:
        return None, "unverified result: results rows do not match the predicted teams"
    _, excl = eligible_games(rows)
    if len(excl):
        return None, f"unverified result: {excl['reason'].iloc[0]}"
    pts = dict(zip(rows["team_id"].astype(int), rows["pts"].astype(float)))
    return {"home": pts[home_id], "away": pts[away_id]}, None


def evaluate_totals_settlement(db_path: Path | None = None, now=None) -> pd.DataFrame:
    cols = ["prediction_id", "game_id", "decision", "reason", "home_pts", "away_pts", "source", "final_game_date"]
    with get_connection(db_path) as conn:
        schema.require(conn)
    open_ = read_sql("""SELECT p.prediction_id, p.game_id, p.home_team_id, p.away_team_id, p.game_date
                        FROM totals_predictions p LEFT JOIN totals_settlements s USING(prediction_id)
                        WHERE s.prediction_id IS NULL ORDER BY p.prediction_id""", path=db_path)
    if open_.empty:
        return pd.DataFrame(columns=cols)
    ids = tuple(sorted(set(open_["game_id"])))
    ph = ",".join("?" * len(ids))
    tg = read_sql(f"SELECT * FROM team_games WHERE game_id IN ({ph})", ids, path=db_path)
    fx = read_sql(f"SELECT * FROM fixtures WHERE game_id IN ({ph})", ids, path=db_path).set_index("game_id")
    now_ts = pd.Timestamp(now or _now())
    out = []
    for r in open_.itertuples():
        rec = dict(prediction_id=r.prediction_id, game_id=r.game_id, decision="pending", reason=None, home_pts=None,
                   away_pts=None, source=None, final_game_date=None)
        h, a = int(r.home_team_id), int(r.away_team_id)
        f = fx.loc[r.game_id] if r.game_id in fx.index else None
        rows = tg[tg["game_id"] == r.game_id]
        res_tg, why = (_verified_rows(rows, h, a) if len(rows) else (None, None))
        res_fx = None
        if f is not None and {int(f["home_team_id"]), int(f["away_team_id"])} != {h, a}:
            why = "unverified result: fixture teams do not match the prediction"
        elif f is not None and f["status"] == "final":
            if pd.notna(f["home_score"]) and pd.notna(f["away_score"]):
                s = {int(f["home_team_id"]): float(f["home_score"]), int(f["away_team_id"]): float(f["away_score"])}
                res_fx = {"home": s[h], "away": s[a]}
            elif why is None and res_tg is None:
                why = "unverified result: official final without a score"
        if why is None and res_tg and res_fx and res_tg != res_fx:
            why = "unverified result: results table and official final fixture disagree"
        if why:
            rec["reason"] = why
        elif res_tg or res_fx:
            fin = res_tg or res_fx
            src = "results table + official final fixture" if (res_tg and res_fx) else \
                ("results table" if res_tg else "official final fixture")
            fdate = rows["game_date"].iloc[0] if len(rows) else (f["game_date"] if f is not None else None)
            rec.update(decision="settle", home_pts=fin["home"], away_pts=fin["away"], source=src, final_game_date=fdate)
        elif f is None:
            rec["reason"] = "missing result"
        elif f["status"] == "cancelled":
            rec.update(decision="void", reason="cancelled", source="official fixture status")
        elif f["status"] == "postponed":
            rec["reason"] = "postponed"
        elif f["status"] == "live":
            rec["reason"] = "in progress"
        else:
            tip = pd.to_datetime(f["tipoff_utc"], utc=True, errors="coerce")
            rec["reason"] = "awaiting results import" if (pd.notna(tip) and tip <= now_ts) else "not started"
        out.append(rec)
    return pd.DataFrame(out, columns=cols)


def _settlement_row(p: pd.Series, e: dict, now: str) -> dict:
    row = {"prediction_id": int(p["prediction_id"]), "settled_at_utc": now, "result_source": e["source"],
           "details_json": json.dumps({"reason": e["reason"]})}
    if e["decision"] == "void":
        return {**row, "outcome": "cancelled", "final_game_date": None, "game_date_changed": 0}
    h, a = float(e["home_pts"]), float(e["away_pts"])
    t, m = h + a, h - a
    dist = _distribution_from_json(p["distribution_json"])
    mr = None
    if pd.notna(p["market_line"]):
        mr = "over" if t > p["market_line"] else "under" if t < p["market_line"] else "push"
    lean = None
    if pd.notna(p["prob_over"]) and p["prob_over"] != p["prob_under"]:
        lean = "over" if p["prob_over"] > p["prob_under"] else "under"
    lean_res = None
    if lean and mr and pd.notna(p["market_over_odds"]) and pd.notna(p["market_under_odds"]):
        lean_res = "push" if mr == "push" else ("win" if lean == mr else "loss")
    return {**row, "outcome": "final", "final_game_date": e["final_game_date"],
            "game_date_changed": int(str(e["final_game_date"]) != str(p["game_date"])) if e["final_game_date"] else 0,
            "actual_home_pts": h, "actual_away_pts": a, "actual_total": t, "actual_margin": m,
            "err_home": p["pred_home_pts"] - h, "err_away": p["pred_away_pts"] - a, "err_total": p["pred_total"] - t,
            "err_margin": p["pred_margin"] - m, "total_in_interval": int(p["total_lo"] <= t <= p["total_hi"]),
            "margin_in_interval": int(p["margin_lo"] <= m <= p["margin_hi"]),
            "pit_total": float(dist.pit(t, p["pred_total"])[0]) if dist is not None else None,
            "market_result": mr, "model_lean": lean, "lean_result": lean_res}


def settle_totals(db_path: Path | None = None, now=None) -> dict:
    ev_ = evaluate_totals_settlement(db_path, now)
    todo = ev_[ev_["decision"].isin(["settle", "void"])]
    preds = read_sql("SELECT * FROM totals_predictions", path=db_path).set_index("prediction_id", drop=False) \
        if len(todo) else pd.DataFrame()
    stamp = _iso(now or _now())
    written = 0
    with get_connection(db_path) as conn:
        for e in todo.to_dict(orient="records"):
            row = _settlement_row(preds.loc[e["prediction_id"]], e, stamp)
            c = conn.execute(f"INSERT OR IGNORE INTO totals_settlements({','.join(row)}) "
                             f"VALUES ({','.join('?' * len(row))})", tuple(row.values()))
            written += c.rowcount
    pend = ev_[ev_["decision"] == "pending"]
    return {"evaluated": int(len(ev_)), "settled": int((todo["decision"] == "settle").sum()),
            "voided": int((todo["decision"] == "void").sum()), "written": written, "pending": int(len(pend)),
            "pending_by_reason": pend["reason"].value_counts().to_dict(), "details": ev_}


# ---------------------------------------------------------------- performance data

def performance_report(db_path: Path | None = None, latest_only: bool = True) -> dict:
    """Model-accuracy metrics per model version from settled predictions. Market results are counted separately and
    no profitability is computed (that needs genuine historical prices and a betting rule - not part of Phase D)."""
    v = read_sql("SELECT * FROM totals_prediction_status ORDER BY prediction_id", path=db_path)
    out = {"note": "Model accuracy only. Over/under counts refer to recorded genuine bookmaker lines; no profit or "
                   "betting performance is calculated.", "latest_only": latest_only, "versions": {}}
    if v.empty:
        return out
    v["latest"] = ~v.duplicated(["game_id", "model_version"], keep="last")
    for ver, d in v.groupby("model_version"):
        rec = {"predictions": int(len(d)), "games": int(d["game_id"].nunique()),
               "status": d["status"].value_counts().to_dict()}
        s = d[(d["status"] == "settled") & (d["latest"] if latest_only else True)]
        rec["settled_used"] = int(len(s))
        if len(s):
            rec.update({"total_mae": float(s["err_total"].abs().mean()),
                        "total_rmse": float(np.sqrt((s["err_total"] ** 2).mean())),
                        "total_bias": float(s["err_total"].mean()), "home_mae": float(s["err_home"].abs().mean()),
                        "away_mae": float(s["err_away"].abs().mean()), "margin_mae": float(s["err_margin"].abs().mean()),
                        "margin_bias": float(s["err_margin"].mean()),
                        "total_interval_coverage": float(s["total_in_interval"].mean()),
                        "margin_interval_coverage": float(s["margin_in_interval"].mean())})
            pits = s["pit_total"].dropna()
            if len(pits) >= 10:
                rec["pit"] = pit_summary(pits)
            lines = s[s["market_line"].notna() & s["market_result"].isin(["over", "under"])]
            rec["with_genuine_line"] = int(s["market_line"].notna().sum())
            if len(lines):
                y = (lines["market_result"] == "over").astype(float)
                rec["line_calibration"] = {"n_excluding_pushes": int(len(lines)),
                                           "mean_prob_over": float(lines["prob_over"].mean()),
                                           "observed_over_rate": float(y.mean()),
                                           "brier": float(((lines["prob_over"] - y) ** 2).mean())}
                rec["market_results"] = s["market_result"].value_counts().to_dict()
        out["versions"][ver] = rec
    return out
