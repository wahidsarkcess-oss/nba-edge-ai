"""Totals-only evaluation of a saved market model against the production (legacy) totals on unseen live games.

* ``live_totals_frame``: the saved artifact's total for every settled game it never saw (season after its last
  training season, dates after its data cut-off), joined to the legacy model's total as RECORDED before tip-off.
  The artifact's numbers are produced now from pre-game features only (pseudo-live); the legacy numbers are the
  real immutable records.
* ``market_totals_comparison``: both models at the SAME decision-time bookmaker total (the price/line stored when
  the legacy prediction was made, median price at the modal line - never the best price), Over/Under
  probabilities, the market's no-vig probability, flat-unit ROI and closing-line value.
"""

from __future__ import annotations

from datetime import UTC, datetime

import numpy as np
import pandas as pd
from scipy.stats import norm

from nba_edge.db import read_sql


def legacy_total_sigma(meta: dict) -> float:
    """SD implied by the legacy model's stored out-of-sample total residual quantiles (10 %-90 % range)."""
    q = meta["residual_quantiles"]["total"]
    return float((q["0.90"] - q["0.10"]) / (2 * norm.ppf(0.9)))


def live_totals_frame(version: str, db_path=None, tg: pd.DataFrame | None = None,
                      lineup_table: pd.DataFrame | None = None) -> pd.DataFrame:
    from nba_edge.features import load_team_games
    from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
    from nba_edge.ml.market_models import build_dataset, raw_predictions
    from nba_edge.ml.matchups import build_matchups
    from nba_edge.ml.promotion import load_market_bundle
    from nba_edge.ml.ratings import RatingParams
    bundle, meta = load_market_bundle(version)
    if bundle is None:
        raise ValueError(f"market model {version} not found")
    tg = load_team_games(db_path) if tg is None else tg
    m, _ = build_matchups(tg)
    if lineup_table is None and bundle["config"].get("absence_proxy"):
        lineup_table = compute_lineup_table(tg, load_player_rows(db_path))
    d = build_dataset(tg, RatingParams(**bundle["rating_params"]), matchups=m,
                      lineup_table=lineup_table if bundle["config"].get("absence_proxy") else None)
    trained = set(meta["seasons"])
    d = d[~d["season"].isin(trained) & d["home_win"].notna()].reset_index(drop=True)
    if meta.get("data_through"):
        d = d[pd.to_datetime(d["game_date"]) > pd.to_datetime(meta["data_through"])].reset_index(drop=True)
    out = bundle["combiner"].apply(raw_predictions(bundle["models"], d[bundle["feature_columns"]]))
    d = pd.concat([d[["game_id", "game_date", "season", "total"]], out[["pred_total", "sigma_total"]]], axis=1)
    p = read_sql("""SELECT p.game_id, p.created_at, COALESCE(f.tipoff_utc, p.tipoff_utc) tipoff_utc,
                           p.model_version legacy_version, p.pred_total legacy_total
                    FROM predictions p LEFT JOIN fixtures f ON f.game_id = p.game_id
                    WHERE p.game_id IS NOT NULL AND p.pred_total IS NOT NULL ORDER BY p.prediction_id""",
                 path=db_path)
    p = p[pd.to_datetime(p["created_at"], utc=True) < pd.to_datetime(p["tipoff_utc"], utc=True)]
    p = p.drop_duplicates("game_id", keep="first")            # the first pre-tip-off record is the decision
    j = d.merge(p, on="game_id", how="inner")
    return j.rename(columns={"pred_total": "total_challenger", "legacy_total": "total_champion",
                             "sigma_total": "sigma_challenger"}).reset_index(drop=True)


def _ll(y, p):
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def market_totals_comparison(frame: pd.DataFrame, legacy_sigma: float, db_path=None, now=None) -> dict:
    """Same games, same decision-time quote, same side rule (over if predicted total > line) for both models."""
    from nba_edge.markets.ingest import load_quotes
    from nba_edge.markets.intelligence import load_observations
    from nba_edge.performance import _aligned, clv, line_move, reference_quote, settle_selection, units, \
        verified_finals
    from nba_edge.ml.market_models import total_probabilities
    now = now or datetime.now(UTC)
    finals = {r.game_id: (r.home_pts, r.away_pts) for r in verified_finals(db_path).itertuples()}
    games, bets = [], []
    for r in frame.itertuples():
        if r.game_id not in finals:
            continue
        q = load_quotes(db_path, r.game_id)
        if q.empty:
            continue
        al = _aligned(q, "total", r.created_at, r.tipoff_utc, load_observations(q["sid"], db_path), now)
        ref_o = reference_quote(al, "total", "over")
        if ref_o is None:
            continue
        line = float(ref_o["line"])
        hp, ap = finals[r.game_id]
        a, b = 1 / ref_o["decimal_odds"], 1 / ref_o["other_odds"]
        pr_new = total_probabilities(r.total_challenger, r.sigma_challenger, line)
        pr_old = total_probabilities(r.total_champion, legacy_sigma, line)
        games.append({"game_id": r.game_id, "line": line, "total": hp + ap, "closing_line": ref_o["closing_line"],
                      "nv_over": a / (a + b), "p_over_challenger": float(pr_new["over"]),
                      "p_over_champion": float(pr_old["over"]), "push": (hp + ap) == line,
                      "total_challenger": r.total_challenger, "total_champion": r.total_champion})
        for model, pred in (("challenger", r.total_challenger), ("champion", r.total_champion)):
            sel = "over" if pred > line else "under"
            rq = reference_quote(al, "total", sel)
            res = settle_selection("total", sel, rq["line"], hp, ap)
            same = rq["closing_line"] is not None and float(rq["closing_line"]) == float(rq["line"])
            bets.append({"model": model, "game_id": r.game_id, "selection": sel, "line": float(rq["line"]),
                         "decimal_odds": rq["decimal_odds"], "result": res, "units": units(res, rq["decimal_odds"]),
                         "clv": clv(rq["decimal_odds"], rq["closing_odds"], rq["closing_other_odds"], same),
                         "line_move": line_move("total", sel, rq["line"], rq["closing_line"])})
    G, B = pd.DataFrame(games), pd.DataFrame(bets)
    out = {"n_priced_games": int(len(G)), "games": G, "bets": B}
    if G.empty:
        return out
    dec = G[~G["push"]]
    y = (dec["total"] > dec["line"]).astype(float).to_numpy()
    probs = {}
    for name, col in (("market_no_vig", "nv_over"), ("challenger", "p_over_challenger"),
                      ("champion", "p_over_champion")):
        p = dec[col].to_numpy()
        probs[name] = {"n": int(len(dec)), "brier": float(np.mean((p - y) ** 2)), "log_loss": float(_ll(y, p).mean()),
                       "side_accuracy": float(np.mean((p > 0.5) == (y == 1)))}
    out["probabilities"] = probs
    out["line_mae"] = {"market_line": float(np.mean(np.abs(G["total"] - G["line"]))),
                       "challenger": float(np.mean(np.abs(G["total"] - G["total_challenger"]))),
                       "champion": float(np.mean(np.abs(G["total"] - G["total_champion"])))}
    rng = np.random.default_rng(0)
    ledger = {}
    for model, g in B.groupby("model"):
        u = g["units"].to_numpy()
        boots = u[rng.integers(0, len(u), (2000, len(u)))].mean(axis=1)
        c = g["clv"].dropna()
        lm = g["line_move"].dropna()
        ledger[model] = {"bets": int(len(g)), "wins": int((g["result"] == "win").sum()),
                         "losses": int((g["result"] == "loss").sum()), "pushes": int((g["result"] == "push").sum()),
                         "units": float(u.sum()), "roi": float(u.mean()),
                         "roi_ci": [float(np.quantile(boots, 0.025)), float(np.quantile(boots, 0.975))],
                         "clv_n": int(len(c)), "mean_clv": float(c.mean()) if len(c) else None,
                         "line_move_n": int(len(lm)), "mean_line_move": float(lm.mean()) if len(lm) else None,
                         "beat_close_pct": float((lm > 0).mean()) if len(lm) else None}
    out["ledger"] = ledger
    same_side = B.pivot(index="game_id", columns="model", values="selection")
    out["same_side_pct"] = float((same_side["challenger"] == same_side["champion"]).mean())
    return out
