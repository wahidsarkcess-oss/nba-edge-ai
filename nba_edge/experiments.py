"""Research log: every model idea is an experiment with an ID, a hypothesis, a data window, a baseline and a result.

The same walk-forward harness serves any sport and any yes/no market (NBA moneyline, football home win, BTTS,
over 2.5 ...): rows are sorted by date, the challenger and the baseline are fitted only on games before each test
block, and both are scored on exactly the same unseen games. The verdict comes from a paired bootstrap of the
Brier-score difference, so "better" means the 95 % interval is entirely below zero. Number forecasts (points, goals)
use the same harness with ``numeric=True``: the score is the mean absolute error (MAE) instead of the Brier score.

Recording only: an experiment never changes a champion model, a prediction or a setting. Promotion keeps its own
gates in ``nba_edge.ml.promotion``. Nothing here touches a bookmaker, an account or the network.
"""

from __future__ import annotations

import json
import os
import subprocess
from collections.abc import Callable
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db.connection import get_connection, init_db, read_sql

MIN_TEST_ROWS = 200          # fewer unseen games than this: the result is logged as too_few_games
VERDICTS = ("better", "worse", "no_clear_difference", "too_few_games")

# fit_predict(train, test) -> probability of the event (1) for every test row, in test order
FitPredict = Callable[[pd.DataFrame, pd.DataFrame], np.ndarray]


EPS = 1e-6


def prob_metrics(y, p) -> dict:
    """Accuracy, Brier score and log loss of yes/no probabilities (numpy only, so the log stays light to import)."""
    y = np.asarray(y, int)
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return {"n": len(y), "accuracy": float(np.mean((p >= 0.5) == y)), "brier": float(np.mean((p - y) ** 2)),
            "log_loss": float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p))), "event_rate": float(y.mean()),
            "mean_prob": float(p.mean())}


def paired_bootstrap(y, p_new, p_old, n_boot: int = 2000, seed: int = 0) -> dict:
    """95 % interval of (new - old) Brier score and log loss on identical rows (negative = new is better)."""
    y = np.asarray(y, float)
    p_new = np.clip(np.asarray(p_new, float), EPS, 1 - EPS)
    p_old = np.clip(np.asarray(p_old, float), EPS, 1 - EPS)
    db = (p_new - y) ** 2 - (p_old - y) ** 2
    dl = -(y * np.log(p_new) + (1 - y) * np.log(1 - p_new)) + (y * np.log(p_old) + (1 - y) * np.log(1 - p_old))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    out = {}
    for name, d in (("brier", db), ("log_loss", dl)):
        bs = d[idx].mean(axis=1)
        out[name] = {"diff": float(d.mean()), "ci_low": float(np.quantile(bs, 0.025)),
                     "ci_high": float(np.quantile(bs, 0.975)), "p_new_better": float(np.mean(bs < 0))}
    return out


def num_metrics(y, pred) -> dict:
    """Mean absolute error, root mean squared error and average bias of number forecasts."""
    y, pred = np.asarray(y, float), np.asarray(pred, float)
    e = pred - y
    return {"n": len(y), "mae": float(np.mean(np.abs(e))), "rmse": float(np.sqrt(np.mean(e ** 2))),
            "bias": float(e.mean()), "mean_actual": float(y.mean())}


def paired_bootstrap_numeric(y, new, old, n_boot: int = 2000, seed: int = 0) -> dict:
    """95 % interval of (new - old) absolute and squared error on identical rows (negative = new is better)."""
    y, new, old = (np.asarray(a, float) for a in (y, new, old))
    rng = np.random.default_rng(seed)
    idx = rng.integers(0, len(y), (n_boot, len(y)))
    out = {}
    for name, d in (("mae", np.abs(new - y) - np.abs(old - y)), ("squared_error", (new - y) ** 2 - (old - y) ** 2)):
        bs = d[idx].mean(axis=1)
        out[name] = {"diff": float(d.mean()), "ci_low": float(np.quantile(bs, 0.025)),
                     "ci_high": float(np.quantile(bs, 0.975)), "p_new_better": float(np.mean(bs < 0))}
    return out


def _now() -> datetime:
    return datetime.now(UTC)


def code_version() -> str | None:
    """Commit the experiment ran on: GITHUB_SHA in the pipeline, else the local checkout, else unknown."""
    if os.environ.get("GITHUB_SHA"):
        return os.environ["GITHUB_SHA"][:12]
    try:
        out = subprocess.run(["git", "rev-parse", "--short=12", "HEAD"], capture_output=True, text=True, timeout=5, check=False,
                             cwd=Path(__file__).resolve().parent)
        return out.stdout.strip() or None
    except (OSError, subprocess.SubprocessError):
        return None


def new_id(db_path: Path | None = None, now: datetime | None = None) -> str:
    day = (now or _now()).strftime("%Y%m%d")
    with get_connection(db_path) as c:
        n = c.execute("SELECT COUNT(*) FROM research_experiments WHERE experiment_id LIKE ?",
                      (f"EXP-{day}-%",)).fetchone()[0]
    return f"EXP-{day}-{n + 1:03d}"


def register(hypothesis: str, sport: str, market: str, baseline: str, challenger: str,
             db_path: Path | None = None, now: datetime | None = None, notes: str | None = None) -> str:
    """Log an experiment before it runs; returns its ID."""
    if not hypothesis.strip():
        raise ValueError("an experiment needs a hypothesis")
    init_db(db_path)
    now = now or _now()
    exp_id = new_id(db_path, now)
    with get_connection(db_path) as c:
        c.execute("""INSERT INTO research_experiments(experiment_id, created_at_utc, sport, market, hypothesis,
                     baseline, challenger, status, code_version, notes) VALUES (?, ?, ?, ?, ?, ?, ?, 'planned', ?, ?)""",
                  (exp_id, now.isoformat(), sport, market, hypothesis.strip(), baseline, challenger, code_version(),
                   notes))
    return exp_id


def expanding_folds(dates, n_folds: int = 4, min_train_frac: float = 0.4) -> list[tuple[np.ndarray, np.ndarray]]:
    """Time-ordered expanding-window folds. Rows sharing a date stay in one block, every training row is dated
    strictly before every row of its test block, and the test blocks never overlap."""
    d = pd.to_datetime(pd.Series(dates)).dt.normalize().to_numpy()
    days = np.unique(d)
    if len(days) < n_folds + 1:
        raise ValueError("not enough distinct dates for walk-forward folds")
    start = max(1, int(len(days) * min_train_frac))
    blocks = np.array_split(days[start:], n_folds)
    folds = []
    for b in blocks:
        if len(b) == 0:
            continue
        train = np.flatnonzero(d < b[0])
        test = np.flatnonzero((d >= b[0]) & (d <= b[-1]))
        if len(train) and len(test):
            folds.append((train, test))
    return folds


def walk_forward(df: pd.DataFrame, target: str, baseline: FitPredict, challenger: FitPredict,
                 date_col: str = "game_date", n_folds: int = 4, min_train_frac: float = 0.4,
                 numeric: bool = False) -> pd.DataFrame:
    """Out-of-sample probabilities (or, with ``numeric``, number forecasts) from both models on identical rows."""
    df = df.sort_values(date_col, kind="stable").reset_index(drop=True)
    out = []
    for i, (tr, te) in enumerate(expanding_folds(df[date_col], n_folds, min_train_frac)):
        train, test = df.iloc[tr], df.iloc[te]
        pb = np.asarray(baseline(train, test), float)
        pc = np.asarray(challenger(train, test), float)
        if len(pb) != len(test) or len(pc) != len(test):
            raise ValueError("fit_predict must return one probability per test row")
        out.append(pd.DataFrame({"fold": i, "row": te, date_col: test[date_col].to_numpy(),
                                 "y": test[target].astype(float if numeric else int).to_numpy(), "p_baseline": pb, "p_challenger": pc}))
    if not out:
        raise ValueError("walk-forward produced no folds")
    return pd.concat(out, ignore_index=True)


def verdict(n: int, comparison: dict, min_rows: int = MIN_TEST_ROWS, key: str = "brier") -> str:
    if n < min_rows:
        return "too_few_games"
    b = comparison[key]
    if b["ci_high"] < 0:
        return "better"
    if b["ci_low"] > 0:
        return "worse"
    return "no_clear_difference"


def score(oos: pd.DataFrame, min_rows: int = MIN_TEST_ROWS, numeric: bool = False) -> dict:
    y = oos["y"].to_numpy()
    if numeric:
        comp = paired_bootstrap_numeric(y, oos["p_challenger"].to_numpy(), oos["p_baseline"].to_numpy())
        return {"n_test": len(oos), "baseline": num_metrics(y, oos["p_baseline"]),
                "challenger": num_metrics(y, oos["p_challenger"]), "comparison": comp,
                "verdict": verdict(len(oos), comp, min_rows, "mae")}
    comp = paired_bootstrap(y, oos["p_challenger"].to_numpy(), oos["p_baseline"].to_numpy())
    return {"n_test": len(oos), "baseline": prob_metrics(y, oos["p_baseline"]),
            "challenger": prob_metrics(y, oos["p_challenger"]), "comparison": comp,
            "verdict": verdict(len(oos), comp, min_rows)}


def record(exp_id: str, oos: pd.DataFrame, db_path: Path | None = None, date_col: str = "game_date",
           now: datetime | None = None, min_rows: int = MIN_TEST_ROWS, numeric: bool = False) -> dict:
    """Score a finished walk-forward and store the result against its experiment ID."""
    res = score(oos, min_rows, numeric)
    dates = pd.to_datetime(oos[date_col])
    with get_connection(db_path) as c:
        cur = c.execute("""UPDATE research_experiments SET status='done', n_test=?, baseline_json=?, challenger_json=?,
                           comparison_json=?, verdict=?, data_start=?, data_end=?, completed_at_utc=?
                           WHERE experiment_id=?""",
                        (res["n_test"], json.dumps(res["baseline"]), json.dumps(res["challenger"]),
                         json.dumps(res["comparison"]), res["verdict"], dates.min().date().isoformat(),
                         dates.max().date().isoformat(), (now or _now()).isoformat(), exp_id))
        if cur.rowcount != 1:
            raise KeyError(f"unknown experiment {exp_id}")
    return res


def fail(exp_id: str, reason: str, db_path: Path | None = None, now: datetime | None = None) -> None:
    with get_connection(db_path) as c:
        c.execute("""UPDATE research_experiments SET status='failed', notes=?, completed_at_utc=?
                     WHERE experiment_id=?""", (reason[:500], (now or _now()).isoformat(), exp_id))


def run(hypothesis: str, sport: str, market: str, df: pd.DataFrame, target: str, baseline: tuple[str, FitPredict],
        challenger: tuple[str, FitPredict], db_path: Path | None = None, date_col: str = "game_date",
        n_folds: int = 4, now: datetime | None = None, min_rows: int = MIN_TEST_ROWS) -> tuple[str, dict]:
    """Register, walk forward, score and record in one call. Failures are logged, then re-raised."""
    exp_id = register(hypothesis, sport, market, baseline[0], challenger[0], db_path, now)
    try:
        oos = walk_forward(df, target, baseline[1], challenger[1], date_col, n_folds)
    except Exception as e:
        fail(exp_id, f"{type(e).__name__}: {e}", db_path, now)
        raise
    return exp_id, record(exp_id, oos, db_path, date_col, now, min_rows)


def load(db_path: Path | None = None) -> pd.DataFrame:
    """Every experiment, newest first, with the headline numbers unpacked for display."""
    try:
        df = read_sql("SELECT * FROM research_experiments ORDER BY created_at_utc DESC, experiment_id DESC",
                      path=db_path)
    except Exception:  # noqa: BLE001 - older database copy without the table
        return pd.DataFrame()
    def metric(j):
        return "MAE" if isinstance(j, str) and "mae" in json.loads(j) else "Brier"

    def get(j, key, sub=None):
        if not isinstance(j, str):
            return None
        v = json.loads(j).get(key)
        return v.get(sub) if sub and isinstance(v, dict) else v

    df["metric"] = [metric(j) for j in df["baseline_json"]]
    for side in ("baseline", "challenger"):
        df[f"{side}_brier"] = [get(j, "brier") for j in df[f"{side}_json"]]
        df[f"{side}_score"] = [get(j, "mae" if m == "MAE" else "brier") for j, m in zip(df[f"{side}_json"], df["metric"])]
    df["brier_diff"] = [get(j, "brier", "diff") for j in df["comparison_json"]]
    df["score_diff"] = [get(j, "mae" if m == "MAE" else "brier", "diff") for j, m in zip(df["comparison_json"], df["metric"])]
    return df


# ------------------------------------------------------------------ simple reference models for any yes/no market

def base_rate(train: pd.DataFrame, test: pd.DataFrame, target: str = "y") -> np.ndarray:
    """Baseline that knows nothing about the teams: the training-period frequency of the event."""
    return np.full(len(test), float(train[target].mean()))
