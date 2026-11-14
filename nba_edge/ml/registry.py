"""Module 9 - versioned model registry in artifacts/models/.

Every training run writes a NEW directory; nothing is overwritten. Each model
kind ("research" = held-out-test evaluated, "production" = trained on every
completed season) has its own active pointer in registry.json, so rolling back
is just re-pointing. Versions saved before kinds existed are research models.

artifacts/models/
    registry.json                 {"active": research, "active_production": ..., "versions": [...]}
    v003_20261113-221500/
        models.joblib             fitted classifiers + regressors + weights
        metadata.json             config, seasons, games, features, metrics
        test_predictions.csv      out-of-sample predictions on the test season
"""

from __future__ import annotations

import json
import os
import re
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from nba_edge import __version__ as app_version
from nba_edge.ml import config as mlconfig

REGISTRY_FILE = "registry.json"


def models_dir() -> Path:
    override = os.environ.get("NBA_EDGE_MODELS_DIR")
    return Path(override) if override else mlconfig.MODELS_DIR


def _read_registry() -> dict:
    p = models_dir() / REGISTRY_FILE
    if not p.exists():
        return {"active": None, "versions": []}
    return json.loads(p.read_text(encoding="utf-8"))


def _write_registry(reg: dict) -> None:
    d = models_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (REGISTRY_FILE + ".tmp")
    tmp.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    tmp.replace(d / REGISTRY_FILE)  # atomic on the same filesystem


def _next_version(reg: dict) -> str:
    nums = [int(m.group(1)) for v in reg["versions"] if (m := re.match(r"v(\d+)_", v))]
    return f"v{(max(nums) + 1) if nums else 1:03d}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"


def _clean(obj):
    """Make metrics JSON-safe (NaN -> None, numpy -> python)."""
    if isinstance(obj, dict):
        return {str(k): _clean(v) for k, v in obj.items()}
    if isinstance(obj, (list, tuple)):
        return [_clean(v) for v in obj]
    if hasattr(obj, "item"):
        obj = obj.item()
    if isinstance(obj, float) and obj != obj:
        return None
    return obj


KINDS = ("research", "production")
POINTER = {"research": "active", "production": "active_production"}


def save_version(res, cfg, audit, matchup_stats: dict, activate: bool = True) -> str:
    reg = _read_registry()
    kind = getattr(res, "kind", "research")
    version = _next_version(reg)
    vdir = models_dir() / version
    vdir.mkdir(parents=True, exist_ok=False)  # never overwrite

    joblib.dump({
        "classifiers": res.classifiers,
        "regressors": res.regressors,
        "class_weights": res.class_weights,
        "score_weights": res.score_weights,
        "feature_columns": res.feature_columns,
    }, vdir / "models.joblib", compress=3)
    res.predictions.to_csv(vdir / "test_predictions.csv", index=False)

    reference = None
    if kind == "production":
        ref_v = reg.get("active")
        ref = load_metadata(ref_v) if ref_v else None
        if ref:
            reference = {"version": ref_v, "split": ref["split"], "test_metrics": ref["test_metrics"],
                         "note": "Held-out test results of the research model; production models have no "
                                 "untouched test season because every completed season is used for fitting."}
    meta = {
        "version": version,
        "kind": kind,
        "reference_evaluation": reference,
        "residual_quantiles": getattr(res, "residual_quantiles", {}),
        "app_version": app_version,
        "trained_at": datetime.now(UTC).isoformat(timespec="seconds"),
        "split": res.split.to_dict(),
        "n_games": res.n_games,
        "data": {"first_date": audit.summary.get("first_date"), "last_date": audit.summary.get("last_date"),
                 "total_games": audit.summary.get("games"), **matchup_stats},
        "features": res.feature_columns,
        "n_features": len(res.feature_columns),
        "config": cfg.to_dict(),
        "class_weights": res.class_weights,
        "score_weights": res.score_weights,
        "validation_metrics": res.validation,
        "test_metrics": res.test,
        "calibration": res.calibration,
        "calibration_info": res.calibration_info,
        "feature_importance": res.importance,
        "training_seconds": round(res.seconds, 1),
    }
    (vdir / "metadata.json").write_text(json.dumps(_clean(meta), indent=2), encoding="utf-8")

    reg["versions"].append(version)
    ptr = POINTER[kind]
    if activate or reg.get(ptr) is None:
        reg[f"previous_{ptr}"] = reg.get(ptr)
        reg[ptr] = version
    _write_registry(reg)
    return version


def list_versions() -> list[dict]:
    reg = _read_registry()
    out = []
    for v in reversed(reg["versions"]):
        p = models_dir() / v / "metadata.json"
        if not p.exists():
            continue
        m = json.loads(p.read_text(encoding="utf-8"))
        kind = m.get("kind", "research")
        if kind == "production":
            ens = m["validation_metrics"].get("ensemble", {})
            seasons = m["split"]["train_seasons"] + [m["split"]["validation_season"]]
            eval_on = f"{m['split']['validation_season']} (out-of-sample pre-refit check)"
        else:
            ens = m["test_metrics"].get("ensemble", {})
            seasons = m["split"]["train_seasons"]
            eval_on = f"{m['split']['test_season']} (held-out test)"
        out.append({
            "version": v, "kind": kind, "active": v == reg.get(POINTER[kind]), "trained_at": m["trained_at"],
            "fit_seasons": f"{seasons[0]} → {seasons[-1]}",
            "validation_season": m["split"]["validation_season"], "test_season": m["split"]["test_season"] or None,
            "train_games": m["n_games"]["train"], "evaluated_on": eval_on,
            "test_accuracy": ens.get("accuracy"), "test_log_loss": ens.get("log_loss"), "test_brier": ens.get("brier"),
            "lineup_features": m["config"].get("lineup_features", False),
            "tuned": bool(m["config"].get("model_params")),
        })
    return out


def active_version(kind: str = "research") -> str | None:
    return _read_registry().get(POINTER[kind])


def deployment_version() -> tuple[str | None, str | None]:
    """Model used for live predictions: active production model, else active research model."""
    reg = _read_registry()
    if reg.get("active_production"):
        return reg["active_production"], "production"
    if reg.get("active"):
        return reg["active"], "research"
    return None, None


def version_kind(version: str) -> str:
    meta = load_metadata(version)
    return (meta or {}).get("kind", "research")


def set_active(version: str) -> None:
    """Point the active pointer of the version's kind at it (rollback = activating an older version)."""
    reg = _read_registry()
    if version not in reg["versions"] or not (models_dir() / version / "models.joblib").exists():
        raise ValueError(f"Unknown or incomplete model version {version}")
    ptr = POINTER[version_kind(version)]
    reg[f"previous_{ptr}"] = reg.get(ptr)
    reg[ptr] = version
    _write_registry(reg)


def load_metadata(version: str | None = None) -> dict | None:
    version = version or active_version()
    if not version:
        return None
    p = models_dir() / version / "metadata.json"
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else None


def load_bundle(version: str | None = None) -> dict | None:
    version = version or active_version()
    if not version:
        return None
    p = models_dir() / version / "models.joblib"
    return joblib.load(p) if p.exists() else None


def load_test_predictions(version: str | None = None) -> pd.DataFrame:
    version = version or active_version()
    p = models_dir() / version / "test_predictions.csv" if version else None
    return pd.read_csv(p) if p and p.exists() else pd.DataFrame()
