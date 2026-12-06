"""Live three-market predictions (engine v2) with the strict selection filter.

For one scheduled fixture:
  1. pre-game features from exactly the code used in training (placeholder game appended after each team's
     last imported game; ratings with the champion's parameters; previous-game absence proxy);
  2. champion market models -> P(home), predicted margin +- SD, predicted total +- SD;
  3. decision-time prices: per bookmaker, the latest complete snapshot confirmed at or before now (the
     market-intelligence rule), reference quote = modal line at the median price (never the best price);
  4. selection filter per market (``selection.classify``) - NO BET unless a priced market offers value;
  5. one immutable ``market_predictions`` row per market, NO BET rows included (a skipped game is a decision).

Nothing is predicted when inputs are stale (``daily.input_readiness``). Unavailable data is stated, never filled.
"""

from __future__ import annotations

import json
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import get_connection, init_db, read_sql
from nba_edge.ml.market_models import ENGINE, add_derived, add_absence_proxy, spread_probabilities, \
    total_probabilities, raw_predictions
from nba_edge.ml.ratings import RatingParams, add_rating_features
from nba_edge.selection import SelectionRules, classify

METHOD_VERSION = "mp-1.0"


class NoMarketModel(RuntimeError):
    pass


def build_features(home_id: int, away_id: int, game_date: str, bundle: dict, tg: pd.DataFrame,
                   lineup_table: pd.DataFrame | None) -> pd.DataFrame:
    from nba_edge.ml.matchups import build_matchups
    from nba_edge.ml.pregame import add_placeholder_games
    aug = add_placeholder_games(tg, [(int(home_id), int(away_id), str(game_date))])
    m, _ = build_matchups(aug)
    m = add_rating_features(m, aug, RatingParams(**bundle["rating_params"]))
    if bundle["config"].get("absence_proxy"):
        if lineup_table is None:
            raise ValueError("this market model needs player box scores (absence proxy); none are available")
        m = add_absence_proxy(m, lineup_table)
    m = add_derived(m)
    row = m[m["game_id"] == "PRED000000"].reset_index(drop=True)
    if row.empty:
        raise ValueError("could not build features for this game")
    return row


def model_outputs(bundle: dict, row: pd.DataFrame) -> dict:
    raw = raw_predictions(bundle["models"], row[bundle["feature_columns"]])
    out = bundle["combiner"].apply(raw).iloc[0].to_dict()
    comps = [out[k] for k in ("p_logistic", "p_xgboost", "p_normal") if k in out]
    out["uncertainty"] = float(np.std(comps)) if comps else None   # component disagreement (descriptive)
    return out


def news_not_in_model(home_id: int, away_id: int, game_date: str, db_path=None, pg: pd.DataFrame | None = None,
                      tg: pd.DataFrame | None = None) -> dict:
    """Rotation players now listed out / doubtful / questionable who PLAYED in their team's last game.

    The absence proxy only knows who missed the previous game, so such news is not reflected in the model and
    the selection is capped (availability incomplete). Players with no status are not counted as news.
    """
    from nba_edge.ml.lineup import expected_lineup, load_player_rows
    from nba_edge.players.availability import current_statuses
    pg = load_player_rows(db_path) if pg is None else pg
    st = current_statuses(db_path, as_of=game_date)
    flagged, ok = {}, True
    status = st.set_index("player_id")["status"].to_dict() if not st.empty else {}
    for side, tid in (("home", home_id), ("away", away_id)):
        lu = expected_lineup(int(tid), game_date, db_path, tg=tg, pg=pg)
        last_gid = pg[pg["team_id"] == tid].sort_values("game_date")["game_id"].iloc[-1] if len(pg) else None
        played_last = set(pg.loc[(pg["game_id"] == last_gid) & (pg["team_id"] == tid) & (pg["min"] > 0),
                                 "player_id"])
        names = [r.player_name for r in lu[lu["rotation"]].itertuples()
                 if status.get(r.player_id) in ("out", "doubtful", "questionable") and r.player_id in played_last]
        flagged[side] = names
        ok &= not names
    return {"complete": bool(ok), "players": flagged}


def decision_quotes(game_id: str, market: str, now, tipoff, db_path=None) -> list[dict]:
    from nba_edge.markets.ingest import load_quotes
    from nba_edge.markets.intelligence import load_observations
    from nba_edge.performance import _aligned
    quotes = load_quotes(db_path, game_id)
    if quotes.empty:
        return []
    return _aligned(quotes, market, now, tipoff, load_observations(quotes["sid"], db_path), now)


def evaluate_markets(out: dict, game_id: str, tipoff, now, db_path=None, inputs_ready=True,
                     availability_complete=True, track_records: dict | None = None,
                     rules: SelectionRules | None = None,
                     markets: tuple[str, ...] = ("moneyline", "spread", "total")) -> list[dict]:
    """One candidate per market: the side with the higher EV at the reference decision-time quote."""
    from nba_edge.performance import SIDES, reference_quote
    rows = []
    for market in markets:
        al = decision_quotes(game_id, market, now, tipoff, db_path) if game_id else []
        pred_value = {"moneyline": out["p_home"], "spread": out["pred_margin"], "total": out["pred_total"]}[market]
        sigma = {"moneyline": None, "spread": out["sigma_margin"], "total": out["sigma_total"]}[market]
        base = {"market": market, "pred_value": float(pred_value), "sigma": sigma}
        best = None
        for sel in SIDES[market]:
            q = reference_quote(al, market, sel)
            if q is None:
                continue
            line = q["line"]
            if market == "moneyline":
                p_win = out["p_home"] if sel == "home" else 1 - out["p_home"]
                p_push = 0.0
            elif market == "spread":
                pr = spread_probabilities(out["pred_margin"], out["sigma_margin"], float(line))
                p_win, p_push = float(pr[sel]), float(pr["push"])
            else:
                pr = total_probabilities(out["pred_total"], out["sigma_total"], float(line))
                p_win, p_push = float(pr[sel]), float(pr["push"])
            c = classify(p_win, q["decimal_odds"], q["other_odds"], push_prob=p_push,
                         uncertainty=(out.get("uncertainty") or 0.0) if market == "moneyline" else 0.0,
                         inputs_ready=inputs_ready, availability_complete=availability_complete,
                         track_record=(track_records or {}).get(market), rules=rules)
            cand = {**base, "selection": sel, "line": None if market == "moneyline" else float(line),
                    "model_prob": p_win, "push_prob": p_push, "bookmaker": q["bookmaker"],
                    "snapshot_id": q["snapshot_id"], "decision_observed_utc": q["decision_observed_utc"],
                    "decimal_odds": q["decimal_odds"], "other_odds": q["other_odds"], "fair_prob": c["fair_prob"],
                    "expected_value": c["ev"], "tier": c["tier"], "reasons": c["reasons"]}
            if best is None or (c["ev"] or -9) > (best["expected_value"] or -9):
                best = cand
        if best is None:
            best = {**base, "selection": None, "line": None, "model_prob": None, "push_prob": None,
                    "bookmaker": None, "snapshot_id": None, "decision_observed_utc": None, "decimal_odds": None,
                    "other_odds": None, "fair_prob": None, "expected_value": None, "tier": "NO BET",
                    "reasons": ["no complete decision-time price for this market" if inputs_ready
                                else "inputs not up to date"]}
        rows.append(best)
    return rows


def record_market_predictions(fx: dict, rows: list[dict], version: str, details: dict, db_path=None) -> list[int]:
    init_db(db_path)
    now = datetime.now(UTC).isoformat(timespec="seconds")
    ids = []
    with get_connection(db_path) as conn:
        for r in rows:
            cur = conn.execute(
                """INSERT OR IGNORE INTO market_predictions (game_id, created_at, tipoff_utc, game_date, home_team_id,
                   away_team_id, home_team, away_team, model_version, method_version, market, pred_value, sigma,
                   selection, line, model_prob, push_prob, bookmaker, snapshot_id, decision_observed_utc,
                   decimal_odds, other_odds, fair_prob, expected_value, tier, reasons_json, details_json)
                   VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                (fx["game_id"], now, fx.get("tipoff_utc"), str(fx["game_date"]), int(fx["home_team_id"]),
                 int(fx["away_team_id"]), fx.get("home_team"), fx.get("away_team"), version, METHOD_VERSION,
                 r["market"], r["pred_value"], r["sigma"], r["selection"], r["line"], r["model_prob"],
                 r["push_prob"], r["bookmaker"], r["snapshot_id"], r["decision_observed_utc"], r["decimal_odds"],
                 r["other_odds"], r["fair_prob"], r["expected_value"], r["tier"], json.dumps(r["reasons"]),
                 json.dumps(details, default=float)))
            ids.append(cur.lastrowid if cur.rowcount else None)
    return ids


def market_assignments(reg: dict | None = None) -> dict[str, str]:
    """market -> market-model version serving it. Markets absent here stay with the legacy production model
    (v004 path, ``predictions`` table), which this engine never writes to."""
    from nba_edge.ml.promotion import MARKETS, market_champion
    out = {}
    for mk in MARKETS:
        v = market_champion(mk, reg)
        if v:
            out[mk] = v
    return out


def predict_markets(fx: dict, db_path=None, tg=None, lineup_table=None, pg=None, now=None, record=True,
                    track_records: dict | None = None) -> dict:
    """Market predictions for one fixture. Each market uses its own champion (per-market pointer, else the
    overall champion); a market with neither is not predicted here. A totals-only promotion therefore produces
    only ``total`` rows and cannot change moneyline or spread output."""
    from nba_edge.daily import input_readiness
    from nba_edge.fixtures import is_predictable
    from nba_edge.features import load_team_games
    from nba_edge.ml.promotion import load_market_bundle
    now = now or datetime.now(UTC)
    ok, why = is_predictable(fx, now)
    if not ok:
        return {"game_id": fx["game_id"], "error": why}
    assign = market_assignments()
    if not assign:
        raise NoMarketModel("No champion market model. Train one (markets train) and pass the acceptance gate.")
    by_version: dict[str, list[str]] = {}
    for mk, v in assign.items():
        by_version.setdefault(v, []).append(mk)
    if record:
        done = read_sql("SELECT market, model_version FROM market_predictions WHERE game_id=?",
                        params=(fx["game_id"],), path=db_path)
        done = set(zip(done["market"], done["model_version"])) if len(done) else set()
        if all((mk, v) in done for mk, v in assign.items()):
            versions = ", ".join(sorted(by_version))
            return {"game_id": fx["game_id"], "duplicate": True, "error": f"already predicted by {versions}"}
    ready = input_readiness(fx, db_path)
    if not ready["ready"]:
        return {"game_id": fx["game_id"], "error": "Inputs not up to date: " + " ".join(ready["reasons"])}
    tg = load_team_games(db_path) if tg is None else tg
    try:
        news = news_not_in_model(int(fx["home_team_id"]), int(fx["away_team_id"]), str(fx["game_date"]),
                                 db_path, pg=pg, tg=tg)
    except Exception as exc:  # no player data: availability cannot be confirmed
        news = {"complete": False, "players": {}, "error": str(exc)}
    res = {"game_id": fx["game_id"], "versions": dict(assign), "outputs": {}, "markets": [], "availability": news,
           "ids": []}
    for version, mks in by_version.items():
        bundle, meta = load_market_bundle(version)
        if bundle is None:
            raise NoMarketModel(f"market model {version} is registered as champion but its files are missing")
        if lineup_table is None and bundle["config"].get("absence_proxy"):
            from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
            pg = load_player_rows(db_path) if pg is None else pg
            lineup_table = compute_lineup_table(tg, pg)
        row = build_features(fx["home_team_id"], fx["away_team_id"], fx["game_date"], bundle, tg, lineup_table)
        out = model_outputs(bundle, row)
        markets = tuple(mk for mk in ("moneyline", "spread", "total") if mk in mks)
        rows = evaluate_markets(out, fx["game_id"], fx.get("tipoff_utc"), now, db_path,
                                availability_complete=news["complete"], track_records=track_records,
                                markets=markets)
        details = {"engine": ENGINE, "outputs": out, "availability": news, "markets_served": list(markets),
                   "data_through": str(pd.to_datetime(tg["game_date"]).max().date())}
        res["outputs"][version] = out
        res["markets"] += rows
        if record:
            res["ids"] += record_market_predictions(fx, rows, version, details, db_path)
    res["version"] = next(iter(by_version)) if len(by_version) == 1 else None
    if len(by_version) == 1:
        res["outputs"] = res["outputs"][res["version"]]
    return res
