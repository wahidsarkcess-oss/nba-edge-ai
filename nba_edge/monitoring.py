"""Phase 3 Module 8 - performance monitoring.

Works on any frame of settled, genuinely out-of-sample predictions with columns
    game_date, home_team, away_team, p_home, home_win, [elo_home_prob], [pred_home_pts,
    pred_away_pts, home_pts, away_pts], [season], [model]
Two sources feed it:
    * live      settled rows from the prediction tracker (made before tipoff)
    * historical  research-model held-out test seasons and saved backtest folds
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.ingestion.schema_map import season_label
from nba_edge.ml.evaluation import calibration_table, classification_metrics

CONF_BANDS = [0.5, 0.55, 0.6, 0.65, 0.7, 0.8, 1.0]


def summary_metrics(df: pd.DataFrame, prob_col: str = "p_home") -> dict:
    if df.empty:
        return {}
    m = classification_metrics(df["home_win"].astype(int), df[prob_col])
    if {"pred_home_pts", "home_pts"} <= set(df.columns) and df["pred_home_pts"].notna().any():
        d = df.dropna(subset=["pred_home_pts", "home_pts"])
        m["home_mae"] = float((d["pred_home_pts"] - d["home_pts"]).abs().mean())
        m["away_mae"] = float((d["pred_away_pts"] - d["away_pts"]).abs().mean())
        m["total_mae"] = float(((d["pred_home_pts"] + d["pred_away_pts"]) - (d["home_pts"] + d["away_pts"])).abs().mean())
    return m


def rolling_accuracy(df: pd.DataFrame, windows=(30, 100)) -> pd.DataFrame:
    d = df.sort_values(["game_date"]).reset_index(drop=True)
    correct = ((d["p_home"] >= 0.5) == (d["home_win"] == 1)).astype(float)
    out = pd.DataFrame({"n": np.arange(1, len(d) + 1), "game_date": d["game_date"]})
    for w in windows:
        out[f"rolling_{w}"] = correct.rolling(w, min_periods=w).mean()
    out["cumulative"] = correct.expanding().mean()
    return out


def by_confidence(df: pd.DataFrame) -> pd.DataFrame:
    conf = np.maximum(df["p_home"], 1 - df["p_home"])
    correct = (df["p_home"] >= 0.5) == (df["home_win"] == 1)
    band = pd.cut(conf, CONF_BANDS, include_lowest=True)
    g = pd.DataFrame({"band": band, "conf": conf, "correct": correct}).groupby("band", observed=True)
    out = g.agg(games=("correct", "size"), mean_confidence=("conf", "mean"), accuracy=("correct", "mean")).reset_index()
    out["band"] = out["band"].astype(str)
    out["gap"] = out["accuracy"] - out["mean_confidence"]
    return out


def by_group(df: pd.DataFrame, col: str) -> pd.DataFrame:
    rows = []
    for key, d in df.groupby(col):
        m = summary_metrics(d)
        rows.append({col: key, "games": len(d), "accuracy": m["accuracy"], "log_loss": m["log_loss"],
                     "brier": m["brier"], **({"total_mae": m["total_mae"]} if "total_mae" in m else {})})
    return pd.DataFrame(rows).sort_values("games", ascending=False).reset_index(drop=True)


def by_team(df: pd.DataFrame) -> pd.DataFrame:
    """Accuracy when each team was the home side and when it was the away side."""
    correct = (df["p_home"] >= 0.5) == (df["home_win"] == 1)
    home = df.assign(c=correct).groupby("home_team")["c"].agg(home_games="size", home_accuracy="mean")
    away = df.assign(c=correct).groupby("away_team")["c"].agg(away_games="size", away_accuracy="mean")
    return home.join(away, how="outer").reset_index(names="team").sort_values("team")


def calibration(df: pd.DataFrame, prob_col: str = "p_home") -> pd.DataFrame:
    return calibration_table(df["home_win"].astype(int), df[prob_col])


def vs_elo(df: pd.DataFrame) -> dict:
    d = df.dropna(subset=["elo_home_prob"]) if "elo_home_prob" in df else pd.DataFrame()
    if d.empty:
        return {}
    return {"model": summary_metrics(d), "elo": summary_metrics(d, "elo_home_prob"), "games": len(d)}


# ---------------------------------------------------------------- sources

def live_records(db_path: Path | None = None) -> pd.DataFrame:
    """Settled tracker predictions (last pre-tipoff prediction per game and model version)."""
    from nba_edge.tracker import latest_per_game, load_predictions
    p = latest_per_game(load_predictions(db_path, settled_only=True))
    if p.empty:
        return pd.DataFrame()
    return pd.DataFrame({
        "game_date": p["game_date"], "home_team": p["home_team"], "away_team": p["away_team"],
        "p_home": p["home_win_prob"], "home_win": (p["actual_home_pts"] > p["actual_away_pts"]).astype(int),
        "elo_home_prob": p["elo_home_prob"], "pred_home_pts": p["pred_home_pts"], "pred_away_pts": p["pred_away_pts"],
        "home_pts": p["actual_home_pts"], "away_pts": p["actual_away_pts"], "model": p["model_version"],
        "season": season_label(pd.to_datetime(p["game_date"])).to_numpy(), "source": "live",
    })


def historical_records() -> pd.DataFrame:
    """Out-of-sample predictions from research test seasons and saved backtest folds."""
    from nba_edge.ml import registry
    from nba_edge.ml.backtest import list_backtests, load_backtest
    frames = []
    for v in registry.list_versions():
        if v["kind"] != "research":
            continue
        p = registry.load_test_predictions(v["version"])
        if not p.empty:
            frames.append(_std(p, f"{v['version']} (test)", "research test"))
    for path in list_backtests():
        bt = load_backtest(path)
        preds = bt.get("predictions")
        if preds is not None and len(preds):
            frames.append(_std(pd.DataFrame(preds), f"backtest {path.stem.replace('backtest_', '')}", "backtest"))
    return pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()


def _std(p: pd.DataFrame, model: str, source: str) -> pd.DataFrame:
    return pd.DataFrame({
        "game_date": p["game_date"].astype(str), "home_team": p["home_team"], "away_team": p["away_team"],
        "p_home": p["p_ensemble"], "home_win": p["home_win"].astype(int), "elo_home_prob": p["elo_home_prob"],
        "pred_home_pts": p.get("pred_home_pts"), "pred_away_pts": p.get("pred_away_pts"),
        "home_pts": p["home_pts"], "away_pts": p["away_pts"], "model": model, "season": p["season"],
        "source": source,
    })
