"""Persistent storage for the cloud deployment: assets on one GitHub release of the (private) repository.

Bundles (release assets):
  nba_edge.db.gz      consistent SQLite snapshot (sqlite3 backup API, so WAL contents are included)
  models.tar.gz       artifacts/models: registry.json, every version's metadata/test predictions, and the
                      models.joblib of the ACTIVE research and production versions only
  logs.tar.gz         logs/scheduler (last 7 days) and logs/reports (last 30 days)
  market_models.tar.gz  artifacts/market_models: the market registry (per-market champion pointers, history),
                      every version's metadata, and the bundle.joblib of the versions the registry serves.
                      Optional: without it every market is served by the legacy deployment above. Pushed by hand
                      after a promotion or rollback (``push market_models``); scheduled jobs only pull it.

Uploads are replace-safe: the new file is uploaded under a temporary name, the old asset is deleted and the
new one renamed. Readers fall back to the newest "<name>*" asset if they hit the moment between the two.

Configuration (environment, or Streamlit secrets exported as environment variables):
  NBA_EDGE_STORAGE_REPO    owner/name of the repository that holds the release (required)
  NBA_EDGE_STORAGE_TOKEN   GitHub token (falls back to GITHUB_TOKEN); needs Contents read (write to push)
  NBA_EDGE_STORAGE_TAG     release tag (default "data-store")

CLI:
  python -m nba_edge.cloud.storage status
  python -m nba_edge.cloud.storage pull [db models logs]
  python -m nba_edge.cloud.storage push [db models logs] [--create-release]
"""

from __future__ import annotations

import argparse
import gzip
import io
import json
import os
import shutil
import sqlite3
import sys
import tarfile
import tempfile
import time
from datetime import UTC, datetime, timedelta
from pathlib import Path

import requests
import requests.exceptions as requests_exceptions
from requests.exceptions import RequestException

from nba_edge.config import PROJECT_ROOT, get_db_path

API = "https://api.github.com"
UPLOADS = "https://uploads.github.com"
ASSETS = {"db": "nba_edge.db.gz", "models": "models.tar.gz", "logs": "logs.tar.gz",
          "market_models": "market_models.tar.gz"}
LOG_KEEP_DAYS = {"scheduler": 7, "reports": 30}
BACKUP_PREFIX = "backup-"   # daily database copies: backup-YYYY-MM-DD.db.gz
ATTEMPTS = 3          # network operations are retried (GitHub sometimes drops the connection on large uploads)
RETRY_DELAY = 5.0


class StorageError(RuntimeError):
    pass


def configured() -> bool:
    return bool(os.environ.get("NBA_EDGE_STORAGE_REPO"))


def _repo() -> str:
    repo = os.environ.get("NBA_EDGE_STORAGE_REPO", "").strip()
    if not repo or "/" not in repo:
        raise StorageError("NBA_EDGE_STORAGE_REPO is not set (expected owner/name)")
    return repo


def _tag() -> str:
    return os.environ.get("NBA_EDGE_STORAGE_TAG", "data-store").strip() or "data-store"


_TOKEN_OVERRIDE: list[str] = []


def _headers(**extra) -> dict:
    token = ((_TOKEN_OVERRIDE[-1] if _TOKEN_OVERRIDE else None) or os.environ.get("NBA_EDGE_STORAGE_TOKEN")
             or os.environ.get("GITHUB_TOKEN"))
    if not token:
        raise StorageError("No GitHub token: set NBA_EDGE_STORAGE_TOKEN (or GITHUB_TOKEN)")
    return {"Authorization": f"Bearer {token}", "Accept": "application/vnd.github+json",
            "X-GitHub-Api-Version": "2022-11-28", "User-Agent": "nba-edge-ai-storage", **extra}


def _token_name() -> str:
    """The secret whose token the current call uses, so an error names the one to fix."""
    return "NBA_EDGE_STORAGE_WRITE_TOKEN" if _TOKEN_OVERRIDE else "NBA_EDGE_STORAGE_TOKEN"


def _check(r: requests.Response, what: str) -> requests.Response:
    if r.status_code >= 400:
        hint = ""
        if r.status_code in (401, 403) and _TOKEN_OVERRIDE:
            hint = (" - GitHub refused the app's write token (NBA_EDGE_STORAGE_WRITE_TOKEN): it may be expired or "
                    "revoked, or lack 'Contents: Read and write' on this repository")
        raise StorageError(f"{what} failed: HTTP {r.status_code} {r.text[:300]}{hint}")
    return r


def models_dir() -> Path:
    from nba_edge.ml.registry import models_dir as md
    return md()


def market_models_dir() -> Path:
    from nba_edge.ml.promotion import market_models_dir as mmd
    return mmd()


def logs_dir() -> Path:
    return Path(os.environ.get("NBA_EDGE_LOGS_DIR") or PROJECT_ROOT / "logs")


# ---------------------------------------------------------------- release / assets

def get_release(create: bool = False) -> dict | None:
    r = requests.get(f"{API}/repos/{_repo()}/releases/tags/{_tag()}", headers=_headers(), timeout=30)
    if r.status_code == 401:
        raise StorageError(f"GitHub rejected the token (401): it is wrong, expired or revoked - check "
                           f"{_token_name()}")
    if r.status_code == 404:
        repo = requests.get(f"{API}/repos/{_repo()}", headers=_headers(), timeout=30)
        if repo.status_code == 404:  # GitHub hides private repositories the token may not read
            access = "Read and write" if _TOKEN_OVERRIDE else "Read-only"
            raise StorageError(f"the token cannot see {_repo()} ({_token_name()}): give it access to this "
                               f"repository with 'Contents: {access}' (fine-grained token), or check the "
                               f"repository name")
        if not create:
            return None
        body = {"tag_name": _tag(), "name": "NBA EDGE AI data store (automated)", "prerelease": True,
                "body": "Database, active models and logs for the cloud deployment. Managed by "
                        "nba_edge.cloud.storage - do not edit by hand."}
        return _check(requests.post(f"{API}/repos/{_repo()}/releases", headers=_headers(), json=body, timeout=30),
                      "create release").json()
    return _check(r, "get release").json()


def _assets(release: dict) -> list[dict]:
    r = requests.get(f"{API}/repos/{_repo()}/releases/{release['id']}/assets", headers=_headers(),
                     params={"per_page": 100}, timeout=30)
    return _check(r, "list assets").json()


def _find(assets: list[dict], name: str) -> dict | None:
    assets = [a for a in assets if a.get("state", "uploaded") == "uploaded"]  # skip interrupted uploads
    exact = [a for a in assets if a["name"] == name]
    if exact:
        return exact[0]
    partial = sorted((a for a in assets if a["name"].startswith(name)), key=lambda a: a["updated_at"])
    return partial[-1] if partial else None


def _retry(what: str, fn):
    for attempt in range(1, ATTEMPTS + 1):
        try:
            return fn()
        except RequestException as exc:
            if attempt == ATTEMPTS:
                raise StorageError(f"{what} failed after {ATTEMPTS} attempts: {type(exc).__name__}: {exc}") from exc
            time.sleep(RETRY_DELAY * attempt)


def _call(what: str, fn) -> requests.Response:
    """Run a small API call (delete, rename), retrying when GitHub drops the connection or answers 5xx."""
    for attempt in range(1, ATTEMPTS + 1):
        try:
            r = fn()
        except RequestException as exc:
            if attempt == ATTEMPTS:
                raise StorageError(f"{what} failed after {ATTEMPTS} attempts: {type(exc).__name__}: {exc}") from exc
        else:
            if r.status_code < 500 or attempt == ATTEMPTS:
                return _check(r, what)
        time.sleep(RETRY_DELAY * attempt)
    raise AssertionError("unreachable")


def _download(asset: dict, dest: Path) -> None:
    _retry(f"download {asset['name']}", lambda: _download_once(asset, dest))


def _download_once(asset: dict, dest: Path) -> None:
    with requests.get(asset["url"], headers=_headers(Accept="application/octet-stream"), stream=True,
                      timeout=300) as r:
        _check(r, f"download {asset['name']}")
        with open(dest, "wb") as fh:
            for chunk in r.iter_content(1 << 20):
                fh.write(chunk)


def _upload_once(release: dict, tmp_name: str, src: Path) -> dict:
    size = src.stat().st_size
    try:
        with open(src, "rb") as fh:
            r = requests.post(f"{UPLOADS}/repos/{_repo()}/releases/{release['id']}/assets",
                              headers=_headers(**{"Content-Type": "application/octet-stream",
                                                  "Content-Length": str(size)}),
                              params={"name": tmp_name}, data=fh, timeout=900)
        return _check(r, f"upload {tmp_name}").json()
    except RequestException:
        # GitHub sometimes closes the connection after the file was stored: keep a complete upload
        for a in _assets(release):
            if a["name"] == tmp_name:
                if a.get("state") == "uploaded" and a["size"] == size:
                    return a
                _check(requests.delete(f"{API}/repos/{_repo()}/releases/assets/{a['id']}", headers=_headers(),
                                       timeout=30), f"delete incomplete {tmp_name}")
        raise


def _upload(release: dict, name: str, src: Path) -> None:
    tmp_name = f"{name}.{datetime.now(UTC):%Y%m%dT%H%M%S}.part"
    new = _retry(f"upload {name}", lambda: _upload_once(release, tmp_name, src))
    for a in _assets(release):  # remove the previous file and any leftovers from interrupted uploads
        if a["id"] != new["id"] and (a["name"] == name or a["name"].startswith(name + ".")):
            _call(f"delete old {a['name']}",
                  lambda a=a: requests.delete(f"{API}/repos/{_repo()}/releases/assets/{a['id']}",
                                              headers=_headers(), timeout=30))
    _call(f"rename {name}", lambda: requests.patch(f"{API}/repos/{_repo()}/releases/assets/{new['id']}",
                                                   headers=_headers(), json={"name": name}, timeout=30))


# ---------------------------------------------------------------- bundles

def _snapshot_db(db: Path, out_gz: Path) -> None:
    with tempfile.TemporaryDirectory() as td:
        snap = Path(td) / "snapshot.db"
        src = sqlite3.connect(f"file:{db.as_posix()}?mode=ro", uri=True)
        dst = sqlite3.connect(snap)
        try:
            src.backup(dst)
            ok = dst.execute("PRAGMA quick_check").fetchone()[0]
        finally:
            src.close()
            dst.close()
        if ok != "ok":
            raise StorageError(f"database snapshot failed integrity check: {ok}")
        with open(snap, "rb") as fi, gzip.open(out_gz, "wb", compresslevel=6) as fo:
            shutil.copyfileobj(fi, fo, 1 << 20)


def _restore_db(gz: Path, db: Path) -> None:
    db.parent.mkdir(parents=True, exist_ok=True)
    tmp = db.with_suffix(".db.download")
    with gzip.open(gz, "rb") as fi, open(tmp, "wb") as fo:
        shutil.copyfileobj(fi, fo, 1 << 20)
    con = sqlite3.connect(tmp)
    try:
        ok = con.execute("PRAGMA quick_check").fetchone()[0]
    finally:
        con.close()
    if ok != "ok":
        tmp.unlink(missing_ok=True)
        raise StorageError(f"downloaded database failed integrity check: {ok}")
    for side in ("-wal", "-shm"):
        Path(str(db) + side).unlink(missing_ok=True)
    tmp.replace(db)


def _models_tar(out: Path) -> list[str]:
    d = models_dir()
    reg_path = d / "registry.json"
    if not reg_path.exists():
        raise StorageError(f"no model registry at {reg_path}")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    # the side-by-side challenger (nba_edge.shadow) keeps its model file too, so it can keep predicting
    active = {reg.get("active"), reg.get("active_production"), reg.get("challenger")} - {None}
    with tarfile.open(out, "w:gz") as tar:
        tar.add(reg_path, arcname="registry.json")
        for v in reg.get("versions", []):
            vdir = d / v
            if not vdir.is_dir():
                continue
            for f in vdir.iterdir():
                if f.is_file() and (f.name != "models.joblib" or v in active):
                    tar.add(f, arcname=f"{v}/{f.name}")
    return sorted(active)


def _market_models_tar(out: Path) -> list[str]:
    """Bundle the market registry. Refuses a registry whose served versions are missing their model file, so the
    cloud can never point a market at a model it cannot load. Returns the served versions."""
    from nba_edge.ml.promotion import MARKETS, market_champion
    d = market_models_dir()
    reg_path = d / "registry.json"
    if not reg_path.exists():
        raise StorageError(f"no market registry at {reg_path}")
    reg = json.loads(reg_path.read_text(encoding="utf-8"))
    served = {market_champion(m, reg) for m in MARKETS} - {None}
    missing = [v for v in served if not (d / v / "bundle.joblib").is_file()]
    if missing:
        raise StorageError(f"market registry serves {missing} but their bundle.joblib is missing")
    with tarfile.open(out, "w:gz") as tar:
        tar.add(reg_path, arcname="registry.json")
        for v in reg.get("versions", []):
            vdir = d / v
            if not vdir.is_dir():
                continue
            for f in vdir.iterdir():
                if f.is_file() and (f.name != "bundle.joblib" or v in served):
                    tar.add(f, arcname=f"{v}/{f.name}")
    return sorted(served)


def _logs_tar(out: Path) -> None:
    now = datetime.now(UTC)
    with tarfile.open(out, "w:gz") as tar:
        for sub, days in LOG_KEEP_DAYS.items():
            folder = logs_dir() / sub
            if not folder.is_dir():
                continue
            cutoff = (now - timedelta(days=days)).timestamp()
            for f in folder.iterdir():
                if f.is_file() and f.stat().st_mtime >= cutoff:
                    tar.add(f, arcname=f"{sub}/{f.name}")


def _safe_extract(tar_path: Path, dest: Path) -> None:
    dest.mkdir(parents=True, exist_ok=True)
    with tarfile.open(tar_path, "r:gz") as tar:
        tar.extractall(dest, filter="data")  # refuses absolute paths / traversal


# ---------------------------------------------------------------- public API

def _state_file() -> Path:
    return get_db_path().parent / ".storage_state.json"


def _pull_impl(what=("db", "models", "logs"), required=("db",), only_if_changed: bool = False) -> dict:
    """Download bundles into the local paths. Missing optional bundles are skipped; a missing required one
    raises (so a job never runs - and later uploads - on an empty database by accident).
    ``only_if_changed`` skips bundles whose release asset is unchanged since the last pull on this machine."""
    release = get_release()
    if release is None:
        raise StorageError(f"release '{_tag()}' not found in {_repo()} - seed it with "
                           f"'python -m nba_edge.cloud.storage push --create-release'")
    assets = _assets(release)
    state = {}
    if only_if_changed and _state_file().exists():
        state = json.loads(_state_file().read_text(encoding="utf-8"))
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for key in what:
            asset = _find(assets, ASSETS[key])
            if asset is None:
                if key in required:
                    raise StorageError(f"required bundle {ASSETS[key]} is missing from release '{_tag()}'")
                out[key] = "missing"
                continue
            stamp = f"{asset['id']}:{asset['updated_at']}"
            present = {"db": get_db_path().exists(), "models": (models_dir() / "registry.json").exists(),
                       "market_models": (market_models_dir() / "registry.json").exists(), "logs": True}[key]
            if only_if_changed and present and state.get(key) == stamp:
                out[key] = "unchanged"
                continue
            tmp = Path(td) / ASSETS[key]
            t0 = time.monotonic()
            _download(asset, tmp)
            if key == "db":
                _restore_db(tmp, get_db_path())
            elif key == "models":
                _safe_extract(tmp, models_dir())
            elif key == "market_models":
                _safe_extract(tmp, market_models_dir())
            else:
                _safe_extract(tmp, logs_dir())
            out[key] = f"{asset['size'] / 1e6:.1f} MB in {time.monotonic() - t0:.1f}s ({asset['updated_at']})"
            state[key] = stamp
    _state_file().parent.mkdir(parents=True, exist_ok=True)
    _state_file().write_text(json.dumps(state), encoding="utf-8")
    return out


def _push_impl(what=("db", "logs"), create_release: bool = False) -> dict:
    release = get_release(create=create_release)
    if release is None:
        raise StorageError(f"release '{_tag()}' not found in {_repo()} (use --create-release to seed it)")
    out = {}
    with tempfile.TemporaryDirectory() as td:
        for key in what:
            tmp = Path(td) / ASSETS[key]
            t0 = time.monotonic()
            if key == "db":
                db = get_db_path()
                if not db.exists():
                    raise StorageError(f"no database at {db}")
                _snapshot_db(db, tmp)
                note = ""
            elif key == "models":
                note = f" active: {', '.join(_models_tar(tmp))}"
            elif key == "market_models":
                note = f" served: {', '.join(_market_models_tar(tmp)) or 'none (legacy serves every market)'}"
            else:
                _logs_tar(tmp)
                note = ""
            _upload(release, ASSETS[key], tmp)
            out[key] = f"{tmp.stat().st_size / 1e6:.1f} MB in {time.monotonic() - t0:.1f}s{note}"
            if key == "db" and backup_keep_days() > 0:
                out["backup"] = _daily_backup(release, tmp)
    return out


def backup_keep_days() -> int:
    return int(os.environ.get("NBA_EDGE_BACKUP_KEEP_DAYS", "14"))


def _daily_backup(release: dict, db_gz: Path) -> str:
    """Keep one dated copy of the database per UTC day; delete copies older than the retention window."""
    today = datetime.now(UTC).date()
    name = f"{BACKUP_PREFIX}{today:%Y-%m-%d}.db.gz"
    assets = _assets(release)
    note = "exists"
    if not any(a["name"] == name and a.get("state", "uploaded") == "uploaded" for a in assets):
        _upload(release, name, db_gz)
        note = "created"
    cutoff = today - timedelta(days=backup_keep_days())
    pruned = 0
    for a in assets:
        stem = a["name"][len(BACKUP_PREFIX):len(BACKUP_PREFIX) + 10]
        if not a["name"].startswith(BACKUP_PREFIX):
            continue
        try:
            day = datetime.strptime(stem, "%Y-%m-%d").date()
        except ValueError:
            continue
        if day < cutoff:
            _call(f"delete old backup {a['name']}",
                  lambda a=a: requests.delete(f"{API}/repos/{_repo()}/releases/assets/{a['id']}",
                                              headers=_headers(), timeout=30))
            pruned += 1
    return f"{name} {note}" + (f", {pruned} old backup(s) removed" if pruned else "")


def _restore_backup_impl(day: str) -> dict:
    """Make backup-<day> the current database (the replaced copy remains in that day's backup, if any)."""
    release = get_release()
    if release is None:
        raise StorageError(f"release '{_tag()}' not found in {_repo()}")
    name = f"{BACKUP_PREFIX}{day}.db.gz"
    asset = next((a for a in _assets(release) if a["name"] == name), None)
    if asset is None:
        raise StorageError(f"no backup named {name}")
    with tempfile.TemporaryDirectory() as td:
        tmp = Path(td) / name
        _download(asset, tmp)
        _restore_db(tmp, Path(td) / "check.db")  # integrity check before it becomes current
        _upload(release, ASSETS["db"], tmp)
    return {"restored": name}


def _status_impl() -> dict:
    release = get_release()
    if release is None:
        return {"repo": _repo(), "tag": _tag(), "release": "missing"}
    return {"repo": _repo(), "tag": _tag(), "release": release["html_url"],
            "assets": {a["name"]: {"MB": round(a["size"] / 1e6, 1), "updated_at": a["updated_at"]}
                       for a in _assets(release)}}


def _read_json_impl(name: str, token: str | None = None):
    if token:
        _TOKEN_OVERRIDE.append(token)
    try:
        release = get_release()
        if release is None:
            return None
        asset = _find(_assets(release), name)
        if asset is None:
            return None
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / name
            _download(asset, tmp)
            return json.loads(tmp.read_text(encoding="utf-8"))
    finally:
        if token:
            _TOKEN_OVERRIDE.pop()


def _write_json_impl(name: str, obj, token: str | None) -> None:
    if token:
        _TOKEN_OVERRIDE.append(token)
    try:
        release = get_release()
        if release is None:
            raise StorageError(f"release '{_tag()}' not found in {_repo()}")
        with tempfile.TemporaryDirectory() as td:
            tmp = Path(td) / name
            tmp.write_text(json.dumps(obj, indent=1, default=str), encoding="utf-8")
            _upload(release, name, tmp)
    finally:
        if token:
            _TOKEN_OVERRIDE.pop()


def read_json(name: str, token: str | None = None):
    """A small JSON file kept as a release asset (None when it does not exist yet). ``token`` (e.g. the app's write
    token, so a save depends on one token only) overrides the default token."""
    return _wrap(_read_json_impl, name, token)


def write_json(name: str, obj, token: str | None = None) -> None:
    """Replace a small JSON release asset. ``token`` (e.g. the app's write token) overrides the default token."""
    _wrap(_write_json_impl, name, obj, token)


def _wrap(fn, *a, **k):
    try:
        return fn(*a, **k)
    except RequestException as exc:
        raise StorageError(f"network error: {type(exc).__name__}: {exc}") from exc


def pull(what=("db", "models", "logs"), required=("db",), only_if_changed: bool = False) -> dict:
    return _wrap(_pull_impl, what, required, only_if_changed)
pull.__doc__ = _pull_impl.__doc__


def push(what=("db", "logs"), create_release: bool = False) -> dict:
    return _wrap(_push_impl, what, create_release)


def status() -> dict:
    return _wrap(_status_impl)


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(prog="python -m nba_edge.cloud.storage")
    ap.add_argument("action", choices=("status", "pull", "push", "restore-backup"))
    ap.add_argument("bundles", nargs="*", help=f"any of: {' '.join(ASSETS)}; restore-backup: YYYY-MM-DD")
    ap.add_argument("--create-release", action="store_true", help="push: create the release if missing")
    a = ap.parse_args(argv)
    unknown = [b for b in a.bundles if b not in ASSETS]
    if a.action == "restore-backup":
        if len(a.bundles) != 1:
            ap.error("restore-backup takes one date, e.g. restore-backup 2026-11-19")
        unknown = []
    if unknown:
        ap.error(f"unknown bundle(s) {unknown}; choose from {list(ASSETS)}")
    try:
        if a.action == "status":
            res = status()
        elif a.action == "restore-backup":
            res = _wrap(_restore_backup_impl, a.bundles[0])
        elif a.action == "pull":
            res = pull(tuple(a.bundles) or ("db", "models", "market_models", "logs"))
        else:
            res = push(tuple(a.bundles) or ("db", "logs"), create_release=a.create_release)
    except StorageError as exc:
        print(f"storage error: {exc}", file=sys.stderr)
        return 1
    print(json.dumps(res, indent=2))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
