"""Advanced prediction engine (Phase 3 Module 6).

Pre-game features are produced by appending a placeholder game (no box score) after each
team's latest stored game and running the exact same feature code used for training.

Outputs: calibrated home/away win probabilities, individual model probabilities, model
disagreement, projected home/away scores, total and margin with intervals estimated from
genuine out-of-sample residuals, lineup information (if the model uses it) and an
uncertainty assessment.

The win chance shown and recorded is the ensemble's chance adjusted for this model version's own
live record (nba_edge.ml.live_calibration); the raw ensemble chance is kept as raw_home_win_prob.

Confidence is derived from that adjusted probability only and is *downgraded* (never
upgraded) when models disagree or lineup information is incomplete. Agreement between
models is reported as a descriptive statistic; it is not evidence of correctness.
"""

from __future__ import annotations

from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge import score_engine, uncertainty
from nba_edge.features import load_team_games
from nba_edge.ml import registry
from nba_edge.ml.config import TrainingConfig
from nba_edge.ml.ensemble import summarize_game
from nba_edge.ml import live_calibration as livecal
from nba_edge.ml.evaluation import residual_quantiles, score_interval, wilson_interval
from nba_edge.ml.matchups import build_matchups
from nba_edge.ml.pregame import add_placeholder_games
from nba_edge.ml.training import elo_kwargs

INTERVAL_LEVEL = 0.8
CONFIDENCE_LEVELS = ("toss-up", "lean", "moderate", "strong")


class NoModelError(RuntimeError):
    pass


def confidence_level(p_home: float, spread: float, lineup_complete: bool) -> tuple[str, list[str]]:
    """Level from calibrated probability; downgraded for disagreement / incomplete lineups."""
    c = max(p_home, 1 - p_home)
    idx = 0 if c < 0.55 else 1 if c < 0.65 else 2 if c < 0.75 else 3
    reasons = []
    if spread > 0.08 and idx > 0:
        idx -= 1
        reasons.append(f"models disagree (σ={spread:.3f})")
    if not lineup_complete and idx > 0:
        idx -= 1
        reasons.append("lineup information incomplete")
    return CONFIDENCE_LEVELS[idx], reasons


def _availability_confidence(level: str, lineup: dict) -> tuple[str, list[str]]:
    """One level lower when sources disagree about a rotation player, or when a rotation player's status is
    unknown with no fresh official report. Labels only: the probability is not changed."""
    av = lineup.get("availability") or {}
    reasons = []
    for side, t in (av.get("teams") or {}).items():
        s = t.get("summary", {})
        rot = {p["player"] for p in t.get("players", []) if p.get("rotation")}
        for c in s.get("conflicts", []):
            if c["player"] in rot:
                reasons.append(f"sources disagree about {c['player']}")
        if s.get("unknown_rotation_players"):
            reasons.append("no current status for " + ", ".join(s["unknown_rotation_players"][:3]))
    idx = CONFIDENCE_LEVELS.index(level) if level in CONFIDENCE_LEVELS else 0
    if reasons and idx > 0:
        return CONFIDENCE_LEVELS[idx - 1], reasons[:3]
    return level, []


def _residuals(meta: dict) -> dict:
    q = meta.get("residual_quantiles") or {}
    if q.get("home"):
        return q
    preds = registry.load_test_predictions(meta["version"])  # versions saved before intervals existed
    if preds.empty:
        return {}
    q = residual_quantiles(preds["home_pts"], preds["away_pts"], preds["pred_home_pts"], preds["pred_away_pts"])
    q["source"] = f"held-out test season {meta['split']['test_season']}"
    return q


def _reliability(meta: dict, confidence: float, record: pd.DataFrame | None = None) -> dict | None:
    """Record of earlier picks at a similar confidence.

    The live record of this model version comes first. The 2025-26 test season is used only when
    there are too few live picks in the band, and it is labelled as scored with lineups known after
    the game (so it tends to look better than live play)."""
    live = livecal.live_band(confidence, record) if record is not None else None
    if live:
        return live
    preds = registry.load_test_predictions(meta["version"])
    if preds.empty:
        return None
    conf = np.maximum(preds["p_ensemble"], 1 - preds["p_ensemble"])
    sub = preds[(conf >= confidence - 0.05) & (conf <= confidence + 0.05)]
    if sub.empty:
        return None
    correct = int(((sub["p_ensemble"] >= 0.5) == (sub["home_win"] == 1)).sum())
    lo, hi = wilson_interval(correct, len(sub))
    season = meta["split"]["test_season"] or meta["split"]["validation_season"]
    return {"games": int(len(sub)), "correct": correct, "accuracy": correct / len(sub), "ci_low": lo, "ci_high": hi,
            "band": [confidence - 0.05, confidence + 0.05], "test_season": season, "source": "test_season",
            "label": f"Test season {season}, scored with lineups known after the game (likely better than live)"}


def _apply_live(summary: dict, cal: dict) -> dict:
    """Swap in the chance adjusted for the live record (same picked side, never further from 50%)."""
    p = livecal.adjust(summary["home_win_prob"], cal)
    return {**summary, "home_win_prob": p, "away_win_prob": 1.0 - p, "confidence": max(p, 1 - p)}


def _score(bundle: dict, X: pd.DataFrame) -> dict:
    out = {}
    for target, models in bundle["regressors"].items():
        per = {n: float(r.predict(X)[0]) for n, r in models.items()}
        w = bundle["score_weights"][target]
        out[target] = {"models": per, "ensemble": float(sum(per[n] * w.get(n, 0) for n in per))}
    return out


def _evaluate(bundle: dict, X: pd.DataFrame) -> tuple[dict, dict, dict]:
    probs = {name: float(mdl.predict_proba_home(X)[0]) for name, mdl in bundle["classifiers"].items()}
    return probs, summarize_game(probs, bundle["class_weights"]), _score(bundle, X)


def _matchup_row(cfg: TrainingConfig, home_id: int, away_id: int, game_date: str, tg: pd.DataFrame) -> pd.DataFrame:
    aug = add_placeholder_games(tg, [(home_id, away_id, game_date)])
    m, _ = build_matchups(aug, elo_kwargs=elo_kwargs(cfg))
    row = m[m["game_id"] == "PRED000000"].reset_index(drop=True)
    if row.empty:
        raise ValueError("Could not build matchup features for this game.")
    return row


def _set_lineup(frame: pd.DataFrame, vals: dict) -> None:
    for side in ("home", "away"):
        for k, v in vals[side].items():
            frame[f"{side}_{k}"] = v
    frame["lineup_missing_value_diff"] = frame["home_lineup_missing_value"] - frame["away_lineup_missing_value"]
    frame["lineup_available_value_diff"] = frame["home_lineup_available_value"] - frame["away_lineup_available_value"]


def _swap_sides(vals: dict) -> dict:
    return {"home": vals["away"], "away": vals["home"]}


def _evaluate_site(bundle: dict, X: pd.DataFrame, X_swap: pd.DataFrame | None) -> tuple[dict, dict, dict]:
    """Probabilities and scores for the listed home team. With ``X_swap`` (the same game with the teams' sides
    swapped) the game is on a neutral court: each model's chance and each score is the average of the two
    orientations, which removes the home-court effect the models learned."""
    probs, summary, scores = _evaluate(bundle, X)
    if X_swap is None:
        return probs, summary, scores
    p2, _, s2 = _evaluate(bundle, X_swap)
    probs = {n: (probs[n] + 1.0 - p2[n]) / 2 for n in probs}
    out = {}
    for target, other in (("home_pts", "away_pts"), ("away_pts", "home_pts")):
        per = {n: (scores[target]["models"][n] + s2[other]["models"][n]) / 2 for n in scores[target]["models"]}
        out[target] = {"models": per, "ensemble": (scores[target]["ensemble"] + s2[other]["ensemble"]) / 2}
    return probs, summarize_game(probs, bundle["class_weights"]), out


def predict_matchup(home_team_id: int, away_team_id: int, game_date: str, version: str | None = None,
                    db_path: Path | None = None, tg: pd.DataFrame | None = None,
                    statuses: pd.DataFrame | None = None, neutral: bool = False,
                    stale_reasons: list | None = None) -> dict:
    if home_team_id == away_team_id:
        raise ValueError("Home and away teams must be different.")
    kind = None
    if version is None:
        version, kind = registry.deployment_version()
    meta = registry.load_metadata(version)
    bundle = registry.load_bundle(version)
    if meta is None or bundle is None:
        raise NoModelError("No trained model is available. Train one in the Model Training Center.")
    kind = kind or meta.get("kind", "research")
    cfg = TrainingConfig.from_dict(meta["config"])
    tg = load_team_games(db_path) if tg is None else tg
    row = _matchup_row(cfg, home_team_id, away_team_id, game_date, tg)
    lineup = _lineup_block(cfg, home_team_id, away_team_id, game_date, db_path, tg, statuses)
    if lineup["uses_lineup"]:
        _set_lineup(row, lineup["headline"])
    X = row[bundle["feature_columns"]]
    X_swap = None
    if neutral:   # no home court: score both orientations and average them (works for any model version)
        row_swap = _matchup_row(cfg, away_team_id, home_team_id, game_date, tg)
        if lineup["uses_lineup"]:
            _set_lineup(row_swap, _swap_sides(lineup["headline"]))
        X_swap = row_swap[bundle["feature_columns"]]
    probs, summary, scores = _evaluate_site(bundle, X, X_swap)
    record = livecal.load_live_record(meta["version"], before=game_date, db_path=db_path)
    cal = livecal.live_calibration(meta["version"], before=game_date, record=record)
    raw_p = summary["home_win_prob"]
    summary = _apply_live(summary, cal)

    scenarios = {}
    if lineup["uses_lineup"]:
        for name, vals in lineup["scenarios"].items():
            Xs = X.copy()
            _set_lineup(Xs, vals)
            Xs_swap = None
            if X_swap is not None:
                Xs_swap = X_swap.copy()
                _set_lineup(Xs_swap, _swap_sides(vals))
            _, s2, sc2 = _evaluate_site(bundle, Xs, Xs_swap)
            scenarios[name] = {"home_win_prob": livecal.adjust(s2["home_win_prob"], cal),
                               "pred_home_pts": sc2["home_pts"]["ensemble"],
                               "pred_away_pts": sc2["away_pts"]["ensemble"]}
        for kp in lineup.get("key_players", []):
            miss = scenarios.get(kp["scenario_misses"])
            if miss:
                kp["home_win_prob_if_plays"] = summary["home_win_prob"]
                kp["home_win_prob_if_misses"] = miss["home_win_prob"]
                kp["effect_on_home_win_prob"] = miss["home_win_prob"] - summary["home_win_prob"]
        if scenarios:
            ps = [summary["home_win_prob"]] + [v["home_win_prob"] for v in scenarios.values()]
            lineup["information_range"] = {"low": min(ps), "high": max(ps),
                                           "note": "lowest and highest home win chance across the lineup scenarios; "
                                                   "a wide range means missing lineup information matters"}
        if "no_absences" in scenarios:
            base = scenarios["no_absences"]
            lineup["estimated_effect"] = {
                "home_win_prob": summary["home_win_prob"] - base["home_win_prob"],
                "margin": (scores["home_pts"]["ensemble"] - scores["away_pts"]["ensemble"])
                - (base["pred_home_pts"] - base["pred_away_pts"]),
            }

    hp, ap = scores["home_pts"]["ensemble"], scores["away_pts"]["ensemble"]
    q = _residuals(meta)
    intervals = {}
    if q:
        for key, point in (("home", hp), ("away", ap), ("total", hp + ap), ("margin", hp - ap)):
            intervals[key] = score_interval(point, q[key], INTERVAL_LEVEL)
    level, downgrades = confidence_level(summary["home_win_prob"], summary["model_spread"], lineup["complete"])
    level, more = _availability_confidence(level, lineup)
    downgrades = downgrades + more
    r = row.iloc[0]
    data_through = str(pd.to_datetime(tg["game_date"]).max().date())
    # part 2: what is missing or old, wider ranges when information is incomplete (raw ranges kept)
    fresh = lineup.get("injury_freshness") or {}
    unc = uncertainty.assess(game_date, data_through=data_through,
                             lineup_complete=lineup["complete"] if lineup["uses_lineup"] else None,
                             injury_stale=fresh.get("stale") if fresh else None,
                             games_played=(r["home_games_played_season"], r["away_games_played_season"]),
                             neutral=neutral, calibration_active=bool(cal.get("active")),
                             stale_reasons=stale_reasons)
    intervals_raw = dict(intervals)
    intervals = uncertainty.widen_intervals(intervals, unc["widen"])
    level, more = uncertainty.adjust_confidence(level, CONFIDENCE_LEVELS, unc["info_quality"])
    downgrades = downgrades + more
    reliability = _reliability(meta, max(raw_p, 1 - raw_p), record)
    score_challenger = None
    try:   # side-by-side NBA score challenger; never allowed to break the prediction
        score_challenger = score_engine.nba_score_challenger(tg, home_team_id, away_team_id, game_date, hp, ap,
                                                             neutral=neutral, widen=unc["widen"])
    except Exception as exc:  # noqa: BLE001
        score_challenger = {"error": f"{type(exc).__name__}: {exc}"}
    champion_scores = {"pred_home_pts": hp, "pred_away_pts": ap}
    score_source = "champion"
    if score_engine.nba_score_mode() == "blend" and score_challenger and "pred_home_pts" in score_challenger:
        hp, ap = score_challenger["pred_home_pts"], score_challenger["pred_away_pts"]
        intervals = {k: tuple(v) for k, v in score_challenger["intervals"].items()}
        score_source = "blend"
    return {
        "version": meta["version"], "model_kind": kind,
        "home_team": r["home_team"], "away_team": r["away_team"], "game_date": game_date,
        "home_team_id": int(home_team_id), "away_team_id": int(away_team_id),
        "model_probs": probs, "weights": bundle["class_weights"], **summary,
        "confidence_level": level, "confidence_downgrades": downgrades,
        "pred_home_pts": hp, "pred_away_pts": ap, "pred_total": hp + ap, "pred_margin": hp - ap,
        "intervals": intervals, "interval_level": INTERVAL_LEVEL,
        "interval_source": q.get("source") if q else None, "interval_n": q.get("n") if q else None,
        "intervals_raw": intervals_raw, "score_source": score_source, "champion_scores": champion_scores,
        "score_challenger": score_challenger,
        "uncertainty": unc, "uncertainty_report": uncertainty.report(summary["home_win_prob"], probs,
                                                                     summary.get("model_spread"), reliability, unc),
        "score_models": scores, "reliability": reliability,
        "raw_home_win_prob": raw_p, "live_calibration": cal, "neutral_site": bool(neutral),
        "lineup": {k: v for k, v in lineup.items() if k not in ("headline", "scenarios")},
        "lineup_scenarios": scenarios,
        "data_through": data_through,
        "inputs": {"home_elo": r["home_elo_pre"], "away_elo": r["away_elo_pre"],
                   "elo_home_prob": r["elo_home_prob"], "home_net_rtg_l10": r["home_net_rtg_l10"],
                   "away_net_rtg_l10": r["away_net_rtg_l10"], "home_rest_days": r["home_rest_days"],
                   "away_rest_days": r["away_rest_days"],
                   "home_games_played_season": r["home_games_played_season"],
                   "away_games_played_season": r["away_games_played_season"]},
    }


def _lineup_block(cfg, home_id, away_id, game_date, db_path, tg, statuses) -> dict:
    from nba_edge.ml.lineup import TEAM_COLS, expected_lineup, lineup_values_from_statuses, load_player_rows
    from nba_edge.players.availability import current_statuses
    block = {"uses_lineup": bool(cfg.lineup_features), "complete": False, "notes": [], "teams": {}}
    try:
        pg = load_player_rows(db_path)
    except Exception:
        pg = pd.DataFrame()
    if pg.empty:
        block["notes"].append("No player data stored; lineup information unavailable.")
        if cfg.lineup_features:
            raise ValueError("This model needs player data; import player game logs first.")
        return block
    from nba_edge.players.availability import injury_freshness, unmatched_listed
    st = current_statuses(db_path, as_of=game_date) if statuses is None else statuses
    fresh = injury_freshness(db_path)
    # a fresh ESPN pull lists every injured player, so a player missing from it is not on the injury report
    unlisted_ok = statuses is None and not fresh["stale"]
    unmatched = unmatched_listed(db_path) if unlisted_ok else {}
    headline, sit, none = {}, {}, {}
    key_candidates, lineups = [], {}
    complete = True
    for side, tid in (("home", home_id), ("away", away_id)):
        lu = expected_lineup(int(tid), game_date, db_path, tg=tg, pg=pg)
        v = lineup_values_from_statuses(lu, st, ("out",), unlisted_available=unlisted_ok)
        v_sit = lineup_values_from_statuses(lu, st, ("out", "doubtful", "questionable"), unlisted_available=unlisted_ok)
        v_none = lineup_values_from_statuses(lu, st, (), unlisted_available=unlisted_ok)
        if unmatched.get(int(tid)):
            # an unmatched name has no stored box score (e.g. a rookie or two-way player who has not played), so
            # it carries no expected minutes; reported, but it does not make the lineup incomplete
            block["notes"].append(f"ESPN lists player(s) with no stored games for team {tid} (no effect on the "
                                  "lineup values): " + ", ".join(unmatched[int(tid)]) + ".")
        headline[side] = {k: v[k] for k in TEAM_COLS}
        sit[side] = {k: v_sit[k] for k in TEAM_COLS}
        none[side] = {k: v_none[k] for k in TEAM_COLS}
        complete &= v["complete"]
        # part 3: one scenario per key uncertain player (questionable / doubtful rotation player): he misses
        for pr in v["players"][v["players"]["rotation"] & v["players"]["status"].isin(["questionable", "doubtful"])
                               ].itertuples():
            st_m = pd.concat([st[st["player_id"] != pr.player_id] if not st.empty else st,
                              pd.DataFrame([{"player_id": pr.player_id, "status": "out"}])], ignore_index=True)
            vm = lineup_values_from_statuses(lu, st_m, ("out",), unlisted_available=unlisted_ok)
            key_candidates.append((float(pr.expected_value), side, pr.player_name, pr.status,
                                   {k: vm[k] for k in TEAM_COLS}))
        lineups[side] = lu
        players = v["players"][["player_name", "expected_minutes", "expected_value", "rotation", "status"]]
        block["teams"][side] = {"players": players.to_dict(orient="records"),
                                "uncertain_rotation_players": v["uncertain_rotation_players"],
                                "out": players.loc[players["status"] == "out", "player_name"].tolist(),
                                "season_of_data": lu["season_of_data"].iloc[0] if len(lu) else None}
    block["injury_freshness"] = fresh
    block["unlisted_treated_as_available"] = unlisted_ok
    if statuses is None and fresh["stale"]:
        complete = False
        block["notes"].append(fresh["message"])
    block["complete"] = bool(complete) and cfg.lineup_features
    if not cfg.lineup_features:
        block["notes"].append("The active model does not use lineup features; absences are not reflected.")
    if not complete:
        block["notes"].append("Lineup information incomplete: some rotation players are questionable / doubtful"
                              + ("" if unlisted_ok else " or have no confirmed status (no fresh injury report)")
                              + ". The headline assumes only confirmed 'out' players miss the game.")
    block["headline"] = headline
    block["scenarios"] = {"questionable_and_doubtful_sit": sit, "no_absences": none}
    # part 3: "questionable player plays" is the headline (only confirmed 'out' players miss); "misses" re-runs the
    # model with that player out, for the top KEY_PLAYER_SCENARIOS uncertain players by expected value
    block["key_players"] = []
    for ev, side, name, status, vals_side in sorted(key_candidates, key=lambda x: -x[0])[:KEY_PLAYER_SCENARIOS]:
        vals = {s_: dict(headline[s_]) for s_ in headline}
        vals[side] = vals_side
        key = f"misses: {name}"
        block["scenarios"][key] = vals
        block["key_players"].append({"player": name, "side": side, "status": status, "expected_value": round(ev, 2),
                                     "scenario_plays": "headline", "scenario_misses": key})
    block["availability"] = _availability(home_id, away_id, game_date, db_path, tg, pg, lineups,
                                          live=statuses is None, feed_fresh=not fresh["stale"])
    conf = (block["availability"] or {}).get("confirmed_scenario")
    if conf:
        block["scenarios"]["confirmed_lineup"] = conf
    return block


KEY_PLAYER_SCENARIOS = 3


def confirmed_lineup_mode() -> str:
    """NBA_EDGE_CONFIRMED_LINEUP: 'scenario' (default) shows the confirmed-lineup prediction beside the headline;
    'headline' would use it as the headline once a confirmed lineup is stored. Left off by default until the
    stored revisions show that it improves accuracy (part 3 validation)."""
    import os
    return "headline" if os.environ.get("NBA_EDGE_CONFIRMED_LINEUP", "").strip().lower() == "headline" else "scenario"


def _availability(home_id, away_id, game_date, db_path, tg, pg, lineups: dict, live: bool,
                  feed_fresh: bool | None = None) -> dict | None:
    """Six-class availability per player with sources, freshness and conflicts (``players.lineups``), the
    transparent player-impact table (``players.impact``) and, when a confirmed lineup is stored, the lineup values
    for a confirmed-lineup scenario. Never breaks a prediction: on any error it returns the error."""
    if not live:
        return None
    try:
        from nba_edge.db import read_sql
        from nba_edge.ml.lineup import TEAM_COLS, lineup_values_from_statuses
        from nba_edge.players import impact
        from nba_edge.players import lineups as avail
        from nba_edge.teams import tricode_for
        fx = read_sql("SELECT game_id, tipoff_utc FROM fixtures WHERE game_date = ? AND home_team_id = ? "
                      "AND away_team_id = ?", (game_date, int(home_id), int(away_id)), path=db_path)
        gid = fx["game_id"].iloc[0] if len(fx) else None
        tip = fx["tipoff_utc"].iloc[0] if len(fx) else None
        out = {"game_id": gid, "tipoff_utc": tip, "teams": {}, "confirmed_scenario": None}
        confirmed_vals, all_confirmed = {}, True
        for side, tid in (("home", home_id), ("away", away_id)):
            abbr = tg.loc[tg["team_id"] == tid, "team_abbreviation"]
            team = (tricode_for(abbr=abbr.iloc[-1]) or abbr.iloc[-1]) if len(abbr) else str(tid)
            lu = lineups.get(side)
            a = avail.team_availability(team, game_date, team_id=int(tid), game_id=gid, tipoff_utc=tip,
                                        roster=lu, feed_fresh=feed_fresh, db_path=db_path)
            imp = impact.team_impact(lu, pg, int(tid), game_date)
            out_ids = {p["player_id"] for p in a["players"] if p["class"] == "confirmed_out" and p.get("player_id")}
            a["summary"]["depth"] = impact.depth_summary(lu, out_ids)
            a["summary"].update(impact.back_to_back(tg, int(tid), game_date))
            out["teams"][side] = {**a, "impact": imp}
            if a["summary"]["lineup_confirmed"] and lu is not None:
                v = lineup_values_from_statuses(lu, avail.statuses_for_model(a, int(tid)), ("out",),
                                                unlisted_available=True)
                confirmed_vals[side] = {k: v[k] for k in TEAM_COLS}
            else:
                all_confirmed = False
        if all_confirmed and confirmed_vals:
            out["confirmed_scenario"] = confirmed_vals
        out["fingerprint"] = avail.fingerprint(out["teams"]["home"], out["teams"]["away"])
        return out
    except Exception as exc:  # noqa: BLE001 - availability detail must never stop a prediction
        return {"error": f"{type(exc).__name__}: {exc}"}
