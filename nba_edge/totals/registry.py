"""Versioned totals research outputs in artifacts/totals_models/ (separate from the winner-model registry).

artifacts/totals_models/
    registry.json                {"versions": [...], "latest": "t001_..."}
    t001_20261116-120000/
        model.joblib             fitted TotalsModel
        metadata.json            config, split, data summary, metrics, baselines, residual quantiles
        validation_predictions.csv, test_predictions.csv, exclusions.csv

Every run writes a NEW directory; nothing is overwritten. There is no production / active pointer yet:
totals outputs are research only until a later phase deploys them.
"""

from __future__ import annotations

import json
import re
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from nba_edge.totals.config import models_dir

REGISTRY_FILE = "registry.json"


def _read() -> dict:
    p = models_dir() / REGISTRY_FILE
    return json.loads(p.read_text(encoding="utf-8")) if p.exists() else {"versions": [], "latest": None}


def _write(reg: dict) -> None:
    d = models_dir()
    d.mkdir(parents=True, exist_ok=True)
    tmp = d / (REGISTRY_FILE + ".tmp")
    tmp.write_text(json.dumps(reg, indent=2), encoding="utf-8")
    tmp.replace(d / REGISTRY_FILE)


def _clean(o):
    if isinstance(o, dict):
        return {str(k): _clean(v) for k, v in o.items()}
    if isinstance(o, (list, tuple)):
        return [_clean(v) for v in o]
    if hasattr(o, "item"):
        o = o.item()
    if isinstance(o, float) and o != o:
        return None
    return o


def save_version(model, metadata: dict, frames: dict[str, pd.DataFrame]) -> str:
    reg = _read()
    nums = [int(m.group(1)) for v in reg["versions"] if (m := re.match(r"t(\d+)_", v))]
    version = f"t{(max(nums) + 1) if nums else 1:03d}_{datetime.now().strftime('%Y%m%d-%H%M%S')}"
    vdir = models_dir() / version
    vdir.mkdir(parents=True, exist_ok=False)
    joblib.dump(model, vdir / "model.joblib", compress=3)
    for name, df in frames.items():
        df.to_csv(vdir / f"{name}.csv", index=False)
    meta = {"version": version, "saved_at_utc": datetime.now(UTC).isoformat(timespec="seconds"), **metadata}
    (vdir / "metadata.json").write_text(json.dumps(_clean(meta), indent=2), encoding="utf-8")
    reg["versions"].append(version)
    reg["latest"] = version
    _write(reg)
    return version


def list_versions() -> list[str]:
    return list(_read()["versions"])


def load_metadata(version: str | None = None) -> dict | None:
    version = version or _read().get("latest")
    p = models_dir() / version / "metadata.json" if version else None
    return json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else None


def load_model(version: str | None = None):
    version = version or _read().get("latest")
    p = models_dir() / version / "model.joblib" if version else None
    return joblib.load(p) if p and p.exists() else None


def load_frame(name: str, version: str | None = None) -> pd.DataFrame:
    version = version or _read().get("latest")
    p: Path | None = models_dir() / version / f"{name}.csv" if version else None
    return pd.read_csv(p, dtype={"game_id": str}) if p and p.exists() else pd.DataFrame()
