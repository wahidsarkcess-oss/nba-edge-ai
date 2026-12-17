"""Does lineup / injury information actually improve NBA predictions? (master prompt 3, validation)

Every test here compares two sets of chances on the SAME games, in time order, using only what was known
before tipoff (paired bootstrap of the Brier score and log loss, ``experiments.paired_bootstrap``). Nothing here
changes a model or a stored prediction.

Live record (stored predictions, numpy only):

* ``scenario_test``   the saved headline chance (confirmed 'out' players removed) against the same model's saved
                      "no absences" and "questionable and doubtful sit" chances for the same game, worked out at the
                      same moment from the same injury feed.
* ``recheck_test``    the pre-tipoff re-check (fresher injury report) against the original prediction.
* ``discrepancy``     why picks made with a complete lineup won far more often than picks made with an incomplete
                      one: the two groups are compared with the Elo baseline on the same games, and within bands of
                      hours before tipoff (comparable samples).
* ``report_edge_test`` walk-forward: does the official injury report's missing-minutes edge, learned only from
                      earlier games, improve the stored chance or the Elo chance?

Historical (needs the trained model, run by ``scripts/lineup_validation.py``):

* ``historical_variants`` the model's chances for past games with its lineup inputs worked out five ways: who
  actually played (hindsight, the training input), the official report known 30 minutes before tipoff (out only;
  out, doubtful and questionable), the previous game's values and no absences at all.

Lower Brier / log loss is better. A difference counts only when its 95 % interval excludes zero.
"""

from __future__ import annotations

import json
import math
from datetime import timedelta
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql
from nba_edge.experiments import EPS, expanding_folds, paired_bootstrap, prob_metrics

HOUR_BANDS = ((0, 3), (3, 8), (8, 16), (16, 1000))


def _verdict(comp: dict, n: int, min_rows: int = 100) -> str:
    if n < min_rows:
        return "too_few_games"
    b, ll = comp["brier"], comp["log_loss"]
    if b["ci_high"] < 0 and ll["ci_high"] < 0:
        return "better"
    if b["ci_low"] > 0 and ll["ci_low"] > 0:
        return "worse"
    return "no_clear_difference"


def compare(y, p_new, p_old, label_new: str, label_old: str, min_rows: int = 100, seed: int = 7) -> dict:
    """Metrics of both, the paired difference (new - old, negative = new better) and a plain verdict."""
    y = np.asarray(y, int)
    comp = paired_bootstrap(y, p_new, p_old, seed=seed)
    v = _verdict(comp, len(y), min_rows)
    words = {"better": f"{label_new} beats {label_old}", "worse": f"{label_new} is worse than {label_old}",
             "no_clear_difference": f"no clear difference between {label_new} and {label_old}",
             "too_few_games": f"too few games ({len(y)}) to compare {label_new} with {label_old}"}[v]
    return {"n": int(len(y)), "new": label_new, "old": label_old, "new_metrics": prob_metrics(y, p_new),
            "old_metrics": prob_metrics(y, p_old), "comparison": comp, "verdict": v, "text": words}


# ---------------------------------------------------------------- live record

def _settled(db_path: Path | None = None) -> pd.DataFrame:
    p = read_sql("""SELECT prediction_id, game_id, created_at, tipoff_utc, game_date, model_version, home_win_prob,
                           elo_home_prob, lineup_complete, lineup_notes, details_json, actual_winner, home_team,
                           away_team, correct
                    FROM predictions WHERE settled_at IS NOT NULL AND actual_winner IS NOT NULL
                    ORDER BY game_date, prediction_id""", path=db_path)
    if p.empty:
        return p
    p["y"] = (p["actual_winner"] == p["home_team"]).astype(int)
    created = pd.to_datetime(p["created_at"], utc=True, errors="coerce")
    tip = pd.to_datetime(p["tipoff_utc"], utc=True, errors="coerce")
    p["hours_before_tip"] = (tip - created).dt.total_seconds() / 3600
    det = p["details_json"].map(lambda s: json.loads(s) if s else {})
    sc = det.map(lambda d: d.get("lineup_scenarios") or {})
    p["p_no_absences"] = sc.map(lambda d: (d.get("no_absences") or {}).get("home_win_prob"))
    p["p_qd_sit"] = sc.map(lambda d: (d.get("questionable_and_doubtful_sit") or {}).get("home_win_prob"))
    p["raw_home_win_prob"] = det.map(lambda d: d.get("raw_home_win_prob"))
    return p


def scenario_test(db_path: Path | None = None, df: pd.DataFrame | None = None) -> dict:
    """Headline (confirmed outs removed) vs no absences, and questionable/doubtful sitting vs headline."""
    p = _settled(db_path) if df is None else df
    p = p.dropna(subset=["p_no_absences", "p_qd_sit"])
    if p.empty:
        return {"state": "no data"}
    y = p["y"].to_numpy()
    moved = (p["home_win_prob"] - p["p_no_absences"]).abs()
    return {
        "headline_vs_no_absences": compare(y, p["home_win_prob"], p["p_no_absences"],
                                           "lineup-adjusted chance", "no-absences chance"),
        "qd_sit_vs_headline": compare(y, p["p_qd_sit"], p["home_win_prob"],
                                      "questionable/doubtful sit", "lineup-adjusted chance"),
        "mean_abs_move": float(moved.mean()), "max_abs_move": float(moved.max()),
        "games_moved_2pts": int((moved >= 0.02).sum()),
    }


def recheck_test(db_path: Path | None = None) -> dict:
    """Pre-tipoff re-check (fresh injury report) vs the original saved chance, same games."""
    from nba_edge.pregame import load_updates
    u = load_updates(db_path)
    if u.empty:
        return {"state": "no data"}
    s = read_sql("SELECT prediction_id, actual_winner, home_team FROM predictions WHERE actual_winner IS NOT NULL",
                 path=db_path)
    u = u.merge(s[["prediction_id", "actual_winner"]], on="prediction_id", how="inner")
    if u.empty:
        return {"state": "no settled re-checks"}
    y = (u["actual_winner"] == u["home_team"]).astype(int).to_numpy()
    lead = (pd.to_datetime(u["tipoff_utc"], utc=True) - pd.to_datetime(u["orig_created_at"], utc=True))
    out = compare(y, u["home_win_prob"], u["orig_home_win_prob"], "pre-tipoff re-check", "original prediction",
                  min_rows=60)
    out["median_hours_original_before_tip"] = float(lead.dt.total_seconds().median() / 3600)
    out["mean_abs_move"] = float((u["home_win_prob"] - u["orig_home_win_prob"]).abs().mean())
    return out


def _brier(y, p) -> np.ndarray:
    return (np.asarray(p, float) - np.asarray(y, float)) ** 2


def discrepancy(db_path: Path | None = None, df: pd.DataFrame | None = None) -> dict:
    """Complete vs incomplete lineup records: raw gap, the gap for the Elo baseline on the same games (game
    difficulty), the model's skill over Elo in each group, and the gap within bands of hours before tipoff."""
    p = _settled(db_path) if df is None else df
    p = p.dropna(subset=["elo_home_prob"])
    if p.empty:
        return {"state": "no data"}
    p = p.assign(b_model=_brier(p["y"], p["home_win_prob"]), b_elo=_brier(p["y"], p["elo_home_prob"]),
                 hit_model=((p["home_win_prob"] >= 0.5) == (p["y"] == 1)).astype(int),
                 hit_elo=((p["elo_home_prob"] >= 0.5) == (p["y"] == 1)).astype(int))
    p["skill"] = p["b_elo"] - p["b_model"]       # positive = model better than Elo on that game

    def grp(g: pd.DataFrame) -> dict:
        return {"games": int(len(g)), "model_accuracy": float(g["hit_model"].mean()) if len(g) else None,
                "elo_accuracy": float(g["hit_elo"].mean()) if len(g) else None,
                "model_brier": float(g["b_model"].mean()) if len(g) else None,
                "elo_brier": float(g["b_elo"].mean()) if len(g) else None,
                "model_skill_over_elo": float(g["skill"].mean()) if len(g) else None,
                "median_hours_before_tip": float(g["hours_before_tip"].median()) if len(g) else None,
                "mean_confidence": float(np.maximum(g["home_win_prob"], 1 - g["home_win_prob"]).mean())
                if len(g) else None}

    comp = p[p["lineup_complete"] == 1]
    inc = p[p["lineup_complete"] != 1]
    bands = []
    for lo, hi in HOUR_BANDS:
        b = p[(p["hours_before_tip"] >= lo) & (p["hours_before_tip"] < hi)]
        bands.append({"hours": f"{lo}-{hi if hi < 1000 else '+'}", "complete": grp(b[b["lineup_complete"] == 1]),
                      "incomplete": grp(b[b["lineup_complete"] != 1])})
    # comparable sample: re-weight the incomplete games to the complete games' timing (band shares)
    w_c = []
    for lo, hi in HOUR_BANDS:
        in_c = ((comp["hours_before_tip"] >= lo) & (comp["hours_before_tip"] < hi)).sum()
        in_i = ((inc["hours_before_tip"] >= lo) & (inc["hours_before_tip"] < hi)).sum()
        w_c.append((lo, hi, in_c, in_i))
    weighted = {"model_accuracy": 0.0, "elo_accuracy": 0.0, "model_brier": 0.0, "elo_brier": 0.0}
    covered = 0
    for lo, hi, n_c, n_i in w_c:
        if n_c == 0 or n_i == 0:
            continue
        b = inc[(inc["hours_before_tip"] >= lo) & (inc["hours_before_tip"] < hi)]
        covered += n_c
        for k, col in (("model_accuracy", "hit_model"), ("elo_accuracy", "hit_elo"), ("model_brier", "b_model"),
                       ("elo_brier", "b_elo")):
            weighted[k] += n_c * b[col].mean()
    weighted = {k: (v / covered if covered else None) for k, v in weighted.items()}
    # bootstrap of the difference in the model's skill over Elo (complete - incomplete)
    rng = np.random.default_rng(7)
    sc, si = comp["skill"].to_numpy(), inc["skill"].to_numpy()
    diffs = []
    if len(sc) and len(si):
        for _ in range(2000):
            diffs.append(rng.choice(sc, len(sc)).mean() - rng.choice(si, len(si)).mean())
    skill_gap = ({"diff": float(sc.mean() - si.mean()), "ci_low": float(np.quantile(diffs, 0.025)),
                  "ci_high": float(np.quantile(diffs, 0.975))} if diffs else None)
    reasons = inc["lineup_notes"].fillna("").map(_incomplete_reason).value_counts().to_dict()
    # comparable sample 2: only weeks in which both kinds of record were made (5+ games each)
    wk = pd.to_datetime(p["game_date"]).dt.to_period("W")
    counts = p.groupby([wk, p["lineup_complete"] == 1]).size().unstack(fill_value=0)
    both = [w for w in counts.index if counts.loc[w].min() >= 5] if counts.shape[1] == 2 else []
    same = p[wk.isin(both)]
    same_weeks = {"weeks": [str(w) for w in both], "complete": grp(same[same["lineup_complete"] == 1]),
                  "incomplete": grp(same[same["lineup_complete"] != 1])}
    return {"complete": grp(comp), "incomplete": grp(inc), "by_hours_before_tip": bands, "same_weeks": same_weeks,
            "incomplete_reweighted_to_complete_timing": weighted, "model_skill_gap": skill_gap,
            "incomplete_reasons": reasons}


def _incomplete_reason(note: str) -> str:
    n = note.lower()
    if "stale" in n or "no injury report has been pulled" in n:
        return "injury report stale or missing"
    if "questionable" in n or "doubtful" in n:
        return "rotation player questionable/doubtful"
    return "other"


# ---------------------------------------------------------------- official report edge, walk-forward

def _logit(p) -> np.ndarray:
    p = np.clip(np.asarray(p, float), EPS, 1 - EPS)
    return np.log(p / (1 - p))


def _fit_logit(X: np.ndarray, y: np.ndarray, ridge: float = 1.0, iters: int = 50) -> np.ndarray:
    """Ridge logistic regression by Newton steps (intercept not penalised)."""
    b = np.zeros(X.shape[1])
    R = ridge * np.eye(X.shape[1])
    R[0, 0] = 0.0
    for _ in range(iters):
        p = 1 / (1 + np.exp(-X @ b))
        g = X.T @ (y - p) - R @ b
        H = X.T @ (X * (p * (1 - p))[:, None]) + R + 1e-9 * np.eye(X.shape[1])
        step = np.linalg.solve(H, g)
        b += step
        if np.max(np.abs(step)) < 1e-8:
            break
    return b


def walk_forward_add(df: pd.DataFrame, base_col: str, extra_cols: list[str], n_folds: int = 4) -> pd.DataFrame:
    """Out-of-sample chances: baseline = recalibrated ``base_col`` (intercept + slope on its log-odds), challenger
    = the same plus ``extra_cols``, both fitted only on earlier games (expanding time folds)."""
    df = df.sort_values("game_date", kind="stable").reset_index(drop=True)
    out = []
    for tr, te in expanding_folds(df["game_date"], n_folds, 0.4):
        a, b = df.iloc[tr], df.iloc[te]
        Xa0 = np.column_stack([np.ones(len(a)), _logit(a[base_col])])
        Xb0 = np.column_stack([np.ones(len(b)), _logit(b[base_col])])
        Xa1 = np.column_stack([Xa0, a[extra_cols].to_numpy(float)])
        Xb1 = np.column_stack([Xb0, b[extra_cols].to_numpy(float)])
        y = a["y"].to_numpy(float)
        p0 = 1 / (1 + np.exp(-Xb0 @ _fit_logit(Xa0, y)))
        p1 = 1 / (1 + np.exp(-Xb1 @ _fit_logit(Xa1, y)))
        out.append(pd.DataFrame({"game_date": b["game_date"].to_numpy(), "y": b["y"].to_numpy(),
                                 "p_base": p0, "p_new": p1}))
    return pd.concat(out, ignore_index=True)


def report_edges(db_path: Path | None = None) -> pd.DataFrame:
    """Finished games with an official report known 30 minutes before tipoff: home result, the report's missing
    minutes edge (away share - home share; questionable/doubtful at their usual weights) and a strict out-only
    edge, plus the Elo chance and the stored live chance when there is one."""
    from nba_edge.players import injury_impact as ii
    h = ii.history(db_path)
    if h.empty:
        return h
    pred = read_sql("SELECT game_id, home_win_prob, elo_home_prob FROM predictions WHERE game_id IS NOT NULL",
                    path=db_path).drop_duplicates("game_id")
    tg = read_sql("SELECT game_id, game_date FROM team_games WHERE is_home = 1", path=db_path)
    h = h.merge(tg, on="game_id", how="left").merge(pred, on="game_id", how="left")
    return h.rename(columns={"home_win": "y"})


def report_edge_test(db_path: Path | None = None, df: pd.DataFrame | None = None) -> dict:
    """Walk-forward: does the official report's edge add to the stored live chance, and to the Elo chance?"""
    h = report_edges(db_path) if df is None else df
    out: dict = {"games_with_report": int(len(h))}
    for base, label in (("home_win_prob", "stored live chance"), ("elo_home_prob", "Elo chance")):
        d = h.dropna(subset=[base, "edge"])
        if len(d) < 60 or d["game_date"].nunique() < 6:
            out[base] = {"state": "too few games", "games": int(len(d))}
            continue
        oos = walk_forward_add(d, base, ["edge"])
        out[base] = compare(oos["y"], oos["p_new"], oos["p_base"], f"{label} + report edge", label)
    return out


# ---------------------------------------------------------------- historical: model chances under lineup variants

VARIANTS = ("hindsight", "report_out", "report_out_qd", "previous_game", "no_absences")


def player_expectations(tg: pd.DataFrame, pg: pd.DataFrame) -> pd.DataFrame:
    """Pre-game expectation of every rostered player for every stored team game (long format): expected minutes,
    value per minute, expected value (Game Score) and whether he actually played. Same rules as the lineup
    features (``ml.lineup``), so summing the 'missed' rows reproduces the training input."""
    from nba_edge.ml import lineup as lu
    timeline = lu._last_team_lookup(pg)
    covered = set(pg["game_id"])
    out = []
    for (tid, season), games in tg.groupby(["team_id", "season"]):
        games = games[games["game_id"].isin(covered)]
        rows = pg[(pg["team_id"] == tid) & (pg["season"] == season)]
        if games.empty or rows.empty:
            continue
        d = lu.team_season_players(games, rows, int(tid), timeline)
        if not d.empty:
            out.append(d)
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame(
        columns=["game_id", "team_id", "player_id", "expected_minutes", "value_per_minute", "expected_value",
                 "played", "first_game"])


def report_status_table(db_path: Path | None = None, lead: timedelta = timedelta(minutes=30)) -> pd.DataFrame:
    """For every (game, team, normalised player name): his status on the latest official report published at
    least ``lead`` before tipoff (tipoff from fixtures; 19:00 ET when unknown)."""
    from nba_edge.players.injury_impact import ET, norm_name
    e = read_sql("SELECT report_ts_et, game_date, team, player_name, status FROM injury_report_entries", path=db_path)
    if e.empty:
        return pd.DataFrame(columns=["game_date", "team", "key", "status"])
    fx = read_sql("SELECT game_date, home_team, away_team, tipoff_utc FROM fixtures", path=db_path)
    tips: dict[tuple[str, str], pd.Timestamp] = {}
    from nba_edge.teams import tricode_for
    for r in fx.itertuples():
        t = pd.to_datetime(r.tipoff_utc, utc=True, errors="coerce")
        if pd.isna(t):
            continue
        for team in (r.home_team, r.away_team):
            tips[(r.game_date, tricode_for(abbr=team) or team)] = t.tz_convert(ET)
    e["rep"] = pd.to_datetime(e["report_ts_et"]).dt.tz_localize(ET)

    def cutoff(row) -> pd.Timestamp:
        t = tips.get((row.game_date, row.team))
        if t is None:
            t = pd.Timestamp(row.game_date + " 19:00").tz_localize(ET)
        return t - lead

    keys = e[["game_date", "team"]].drop_duplicates()
    keys["cutoff"] = [cutoff(r) for r in keys.itertuples()]
    e = e.merge(keys, on=["game_date", "team"])
    e = e[e["rep"] <= e["cutoff"]]
    latest = e.groupby(["game_date", "team"])["rep"].transform("max")
    e = e[(e["rep"] == latest) & (e["player_name"] != "")]
    e["key"] = e["player_name"].map(norm_name)
    return e[["game_date", "team", "key", "status"]].drop_duplicates(["game_date", "team", "key"])


def variant_lineup_values(exp: pd.DataFrame, names: pd.Series, abbr: pd.DataFrame,
                          reports: pd.DataFrame) -> dict[str, pd.DataFrame]:
    """Per (game_id, team_id) lineup inputs under each variant. ``names``: player_id -> name; ``abbr``: game_id,
    team_id, team (tricode), game_date. Games whose team has no pre-tipoff report are dropped from the report
    variants (and so from the paired comparison)."""
    from nba_edge.ml.lineup import ROTATION_MINUTES
    from nba_edge.players.injury_impact import _loose, norm_name
    e = exp.merge(abbr, on=["game_id", "team_id"], how="inner")
    e["key"] = e["player_id"].map(names).fillna("").map(norm_name)
    rep = reports.rename(columns={"status": "rstatus"})
    e = e.merge(rep, on=["game_date", "team", "key"], how="left")
    rep_loose = rep.assign(key=rep["key"].map(_loose)).drop_duplicates(["game_date", "team", "key"])
    miss = e["rstatus"].isna()
    if miss.any():
        alt = e.loc[miss, ["game_date", "team", "key"]].assign(key=lambda d: d["key"].map(_loose)).merge(
            rep_loose, on=["game_date", "team", "key"], how="left")["rstatus"].to_numpy()
        e.loc[miss, "rstatus"] = alt
    has_report = set(map(tuple, reports[["game_date", "team"]].drop_duplicates().to_numpy()))
    e["reported"] = [(d, t) in has_report for d, t in zip(e["game_date"], e["team"])]
    elig = e["expected_minutes"] > 0

    def agg(missing: pd.Series, subset: pd.DataFrame) -> pd.DataFrame:
        s = subset.assign(m=missing.loc[subset.index] & elig.loc[subset.index])
        s = s.assign(mv=s["expected_value"] * s["m"], mm=s["expected_minutes"] * s["m"],
                     av=s["expected_value"] * (elig.loc[s.index] & ~s["m"]),
                     ev=s["expected_value"] * elig.loc[s.index],
                     mr=(s["m"] & (s["expected_minutes"] >= ROTATION_MINUTES)).astype(float))
        g = s.groupby(["game_id", "team_id"]).agg(lineup_missing_value=("mv", "sum"),
                                                 lineup_missing_minutes=("mm", "sum"),
                                                 lineup_available_value=("av", "sum"), ev=("ev", "sum"),
                                                 lineup_missing_rotation=("mr", "sum")).reset_index()
        g["lineup_missing_share"] = g["lineup_missing_value"] / g["ev"].where(g["ev"] > 0)
        return g.drop(columns="ev")

    rep_rows = e[e["reported"]]
    out = {
        "hindsight": agg(~e["played"], e),
        "no_absences": agg(pd.Series(False, index=e.index), e),
        "report_out": agg(e["rstatus"].isin(["out"]), rep_rows),
        "report_out_qd": agg(e["rstatus"].isin(["out", "doubtful", "questionable"]), rep_rows),
    }
    return out


def historical_variants(m: pd.DataFrame, bundle: dict, values: dict[str, pd.DataFrame],
                        feature_columns: list[str]) -> pd.DataFrame:
    """The model's raw ensemble home-win chance for each game of ``m`` under each lineup variant (plus
    'previous_game'). Only games present in every variant are returned, so all comparisons are paired."""
    from nba_edge.ml.ensemble import combine
    from nba_edge.ml.lineup import TEAM_COLS, previous_game_lineup
    names = list(bundle["classifiers"])
    w = np.array([bundle["class_weights"].get(n, 0.0) for n in names])

    def chance(frame: pd.DataFrame) -> np.ndarray:
        X = frame[feature_columns]
        P = np.column_stack([bundle["classifiers"][n].predict_proba_home(X) for n in names])
        return combine(P, w)

    base = m.drop(columns=[f"{s}_{c}" for s in ("home", "away") for c in TEAM_COLS], errors="ignore")
    out = pd.DataFrame({"game_id": m["game_id"].to_numpy(), "game_date": m["game_date"].to_numpy(),
                        "y": m["home_win"].astype(int).to_numpy()})
    keep = pd.Series(True, index=out.index)
    for name, vals in values.items():
        f = base
        for side in ("home", "away"):
            f = f.merge(vals.rename(columns={"team_id": f"{side}_team_id", **{c: f"{side}_{c}" for c in TEAM_COLS}}),
                        on=["game_id", f"{side}_team_id"], how="left")
        f["lineup_missing_value_diff"] = f["home_lineup_missing_value"] - f["away_lineup_missing_value"]
        f["lineup_available_value_diff"] = f["home_lineup_available_value"] - f["away_lineup_available_value"]
        have = f[[f"home_lineup_missing_value", "away_lineup_missing_value"]].notna().all(axis=1).to_numpy()
        keep &= have
        p = np.full(len(f), np.nan)
        if have.any():
            p[have] = chance(f[have])
        out[f"p_{name}"] = p
    out["p_previous_game"] = chance(previous_game_lineup(m))
    return out[keep.to_numpy()].reset_index(drop=True)


def historical_summary(chances: pd.DataFrame) -> dict:
    """Paired comparisons of the variants on identical games."""
    if chances.empty:
        return {"state": "no games with a pre-tipoff report"}
    y = chances["y"].to_numpy()
    pairs = [("report_out", "no_absences"), ("report_out", "previous_game"), ("report_out_qd", "report_out"),
             ("hindsight", "report_out"), ("previous_game", "no_absences")]
    labels = {"hindsight": "who actually played (hindsight)", "report_out": "pre-tipoff report, out only",
              "report_out_qd": "pre-tipoff report, out + doubtful + questionable",
              "previous_game": "previous game's lineup values", "no_absences": "no absences"}
    res = {"games": int(len(chances)), "first": str(chances["game_date"].min())[:10],
           "last": str(chances["game_date"].max())[:10],
           "metrics": {k: prob_metrics(y, chances[f"p_{k}"]) for k in labels if f"p_{k}" in chances}}
    res["comparisons"] = [compare(y, chances[f"p_{a}"], chances[f"p_{b}"], labels[a], labels[b])
                          for a, b in pairs if f"p_{a}" in chances and f"p_{b}" in chances]
    return res


# ---------------------------------------------------------------- report

def live_report(db_path: Path | None = None) -> dict:
    df = _settled(db_path)
    return {"scenarios": scenario_test(df=df), "recheck": recheck_test(db_path), "discrepancy": discrepancy(df=df),
            "report_edge": report_edge_test(db_path)}


def _fmt_comp(c: dict) -> str:
    if "comparison" not in c:
        return f"- {c.get('state', 'n/a')} ({c.get('games', 0)} games)"
    b, ll = c["comparison"]["brier"], c["comparison"]["log_loss"]
    return (f"- {c['text']} ({c['n']} games). Brier {c['new_metrics']['brier']:.4f} vs {c['old_metrics']['brier']:.4f}"
            f" (diff {b['diff']:+.4f}, 95% {b['ci_low']:+.4f} to {b['ci_high']:+.4f}); log loss "
            f"{c['new_metrics']['log_loss']:.4f} vs {c['old_metrics']['log_loss']:.4f} (diff {ll['diff']:+.4f}, "
            f"95% {ll['ci_low']:+.4f} to {ll['ci_high']:+.4f}).")


def markdown(live: dict, hist: dict | None = None) -> str:
    lines = ["# Lineup validation", ""]
    sc = live.get("scenarios", {})
    if "headline_vs_no_absences" in sc:
        lines += ["## Live record: saved scenarios (same model, same moment)",
                  _fmt_comp(sc["headline_vs_no_absences"]), _fmt_comp(sc["qd_sit_vs_headline"]),
                  f"- Average move from absences: {sc['mean_abs_move']:.3f} (largest {sc['max_abs_move']:.3f}; "
                  f"{sc['games_moved_2pts']} games moved 2 points or more).", ""]
    rc = live.get("recheck", {})
    if "comparison" in rc:
        lines += ["## Live record: pre-tipoff re-check vs original", _fmt_comp(rc), ""]
    d = live.get("discrepancy", {})
    if "complete" in d:
        c, i = d["complete"], d["incomplete"]
        lines += ["## Complete vs incomplete lineup records",
                  f"- Complete: {c['games']} games, model {c['model_accuracy']:.1%} right (Brier {c['model_brier']:.4f}),"
                  f" Elo {c['elo_accuracy']:.1%} (Brier {c['elo_brier']:.4f}), median {c['median_hours_before_tip']:.1f} h before tip.",
                  f"- Incomplete: {i['games']} games, model {i['model_accuracy']:.1%} right (Brier {i['model_brier']:.4f}),"
                  f" Elo {i['elo_accuracy']:.1%} (Brier {i['elo_brier']:.4f}), median {i['median_hours_before_tip']:.1f} h before tip."]
        if d.get("model_skill_gap"):
            g = d["model_skill_gap"]
            lines.append(f"- Model's Brier edge over Elo, complete minus incomplete: {g['diff']:+.4f} "
                         f"(95% {g['ci_low']:+.4f} to {g['ci_high']:+.4f}).")
        sw = d.get("same_weeks") or {}
        if sw.get("weeks"):
            c2, i2 = sw["complete"], sw["incomplete"]
            lines.append(f"- Same weeks only ({len(sw['weeks'])} weeks): complete {c2['games']} g, model "
                         f"{c2['model_accuracy']:.1%} / Elo {c2['elo_accuracy']:.1%}; incomplete {i2['games']} g, model "
                         f"{i2['model_accuracy']:.1%} / Elo {i2['elo_accuracy']:.1%}.")
        lines.append(f"- Reasons for incomplete: {d['incomplete_reasons']}")
        for b in d["by_hours_before_tip"]:
            cc, ii = b["complete"], b["incomplete"]
            fmt = lambda g: (f"{g['games']} g, model {g['model_accuracy']:.0%}, Elo {g['elo_accuracy']:.0%}"
                             if g["games"] else "0 g")
            lines.append(f"  - {b['hours']} h before tip: complete {fmt(cc)}; incomplete {fmt(ii)}")
        lines.append("")
    re_ = live.get("report_edge", {})
    lines += ["## Official injury report edge, walk-forward", f"- Games with a pre-tipoff report: "
              f"{re_.get('games_with_report', 0)}"]
    for k in ("home_win_prob", "elo_home_prob"):
        if k in re_:
            lines.append(_fmt_comp(re_[k]))
    lines.append("")
    if hist:
        lines += ["## Historical: model chances with lineup inputs worked out different ways"]
        if "games" in hist:
            lines.append(f"- {hist['games']} games, {hist['first']} to {hist['last']}, model {hist.get('version', '?')}.")
            for k, mtr in hist["metrics"].items():
                lines.append(f"  - {k}: Brier {mtr['brier']:.4f}, log loss {mtr['log_loss']:.4f}, "
                             f"{mtr['accuracy']:.1%} right")
            lines += [_fmt_comp(c) for c in hist["comparisons"]]
        else:
            lines.append(f"- {hist.get('state')}")
    return "\n".join(lines) + "\n"


def _finite(x):
    if isinstance(x, float) and not math.isfinite(x):
        return None
    return x
