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

import hashlib
import json
import re
from datetime import UTC, datetime
from pathlib import Path

import joblib
import pandas as pd

from nba_edge.totals.config import models_dir
from nba_edge.totals.integrity import PinIntegrityError, exact_version_folder, pin_mismatches, version_pin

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


def _sha256(path: Path) -> str | None:
    return hashlib.sha256(path.read_bytes()).hexdigest() if path.exists() else None


def _safe_version_dir(version: str | None) -> Path | None:
    """The folder of ``version`` (default: the registry's latest), resolved safely: the name must exactly match an
    existing model folder (``integrity.exact_version_folder`` - no case / trailing-character aliases, no paths), an
    alias of a pinned name is refused, and a pinned version must match ALL three trusted hashes before anything in
    it is read. Raises ``ModelVersionError`` / ``PinIntegrityError``; None if there is no version at all."""
    version = version or _read().get("latest")
    if not version:
        return None
    vdir = models_dir() / exact_version_folder(models_dir(), version)
    if version_pin(version):
        bad = pin_mismatches(version, _sha256(vdir / "holdout_predictions.csv"), _sha256(vdir / "metadata.json"),
                             _sha256(vdir / "model.joblib"))
        if bad:
            raise PinIntegrityError(f"pinned totals model {version}: {', '.join(bad)} do not match the trusted pin; "
                                    "nothing was read")
    return vdir


def load_metadata(version: str | None = None) -> dict | None:
    vdir = _safe_version_dir(version)
    p = vdir / "metadata.json" if vdir else None
    return json.loads(p.read_text(encoding="utf-8")) if p and p.exists() else None


def load_model(version: str | None = None):
    vdir = _safe_version_dir(version)            # verified BEFORE joblib deserialises anything
    p = vdir / "model.joblib" if vdir else None
    return joblib.load(p) if p and p.exists() else None


def load_frame(name: str, version: str | None = None) -> pd.DataFrame:
    vdir = _safe_version_dir(version)
    p: Path | None = vdir / f"{name}.csv" if vdir else None
    return pd.read_csv(p, dtype={"game_id": str}) if p and p.exists() else pd.DataFrame()
