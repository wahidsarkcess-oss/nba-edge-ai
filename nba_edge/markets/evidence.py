"""Market evidence: per-prediction lifecycle, eligibility and model-vs-bookmaker scoring. Read-only.

Built on the time-aligned engine (``intelligence.build_alignment(persist=False)``), so decision-time,
closing and post-prediction snapshots are selected by exactly the same rules everywhere:

* decision-time odds = latest price confirmed at or before the prediction's created_at, no older than the
  decision window; prices first seen after the prediction are never decision-time odds
* closing odds       = latest price confirmed before tipoff, within the closing gap, known only after tipoff
* closing odds are never substituted for missing decision-time odds

ELIGIBLE COMPARISON (one per game, counted toward the research target):
  1. the saved prediction is settled from a verified final score (settlement engine, unchanged)
  2. at least one bookmaker has a COMPLETE two-sided decision-time moneyline (both prices, no-vig defined)
  3. that same bookmaker has a COMPLETE two-sided closing moneyline
  4. the game is not postponed / cancelled and has no result data warning

The bookmaker benchmark for an eligible prediction is the median decision-time no-vig home probability
across the bookmakers that satisfy 2+3. Model and bookmaker are always scored on the identical set of
games and outcomes. Several predictions of one game (different model versions) count once toward the target.
"""

from __future__ import annotations

from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db import read_sql
from nba_edge.markets import config

STAGES = (
    ("fixture", "Fixture identified"),
    ("odds", "Bookmaker odds captured"),
    ("prediction", "Prediction generated"),
    ("decision", "Decision-time odds linked"),
    ("closing", "Closing odds captured"),
    ("result", "Final result verified"),
    ("settled", "Prediction settled"),
    ("eligible", "Market comparison eligible"),
)
VERIFIED, PENDING, MISSING, ERROR = "verified", "pending", "missing", "error"

STATUS_ELIGIBLE, STATUS_PENDING, STATUS_EXCLUDED, STATUS_WARNING = "Eligible", "Pending", "Excluded", "Data warning"
CATEGORY_LABEL = {
    "eligible": "Eligible",
    "awaiting_closing": "Pending: closing odds not yet known (game not started)",
    "awaiting_result": "Pending: awaiting verified result",
    "missing_decision_odds": "Excluded: missing decision-time odds",
    "incomplete_prices": "Excluded: incomplete two-sided decision-time prices",
    "missing_closing_odds": "Excluded: missing closing odds",
    "data_warning": "Data warning (postponed / cancelled / result conflict)",
}
RESULT_WARNINGS = ("game id mismatch", "result conflict", "incomplete result")
POST_PREDICTION_NOTE = ("Odds were first captured after the prediction; post-prediction prices are never used as "
                        "decision-time odds.")


def min_sample() -> int:
    return config.min_backtest_sample()


def _ts(x):
    if x is None or (not isinstance(x, pd.Timestamp) and pd.isna(x)):
        return None
    t = pd.Timestamp(x)
    return t.tz_localize("UTC") if t.tzinfo is None else t.tz_convert("UTC")


def _sides(rows: pd.DataFrame | list[dict] | None) -> dict | None:
    """Moneyline sides of one bookmaker snapshot (assessment rows for home/away, as a frame or its records)."""
    if rows is None or len(rows) == 0:
        return None
    records = rows.to_dict(orient="records") if isinstance(rows, pd.DataFrame) else rows
    by = {r["selection"]: r for r in records}
    h, a = by.get("home"), by.get("away")
    nv_h = h.get("no_vig_probability") if h else None
    nv_a = a.get("no_vig_probability") if a else None
    complete = bool(h and a and h.get("market_status") == "complete" and nv_h is not None and pd.notna(nv_h)
                    and nv_a is not None and pd.notna(nv_a))
    return {"snapshot_id": int(records[0]["snapshot_id"]), "complete": complete,
            "home_odds": h["decimal_odds"] if h else None, "away_odds": a["decimal_odds"] if a else None,
            "home_implied": h["implied_probability"] if h else None,
            "away_implied": a["implied_probability"] if a else None,
            "home_nv": nv_h if complete else None, "away_nv": nv_a if complete else None,
            "overround": (h or a or {}).get("overround")}


def _settlement_reasons(db_path) -> dict:
    from nba_edge.tracker import evaluate_settlement
    ev = evaluate_settlement(db_path)
    return ev.set_index("prediction_id")["reason"].to_dict() if len(ev) else {}


def build_evidence(db_path: Path | None = None, now=None, alignment: dict | None = None) -> dict:
    """Return {"predictions": one row per prediction (lifecycle, status, benchmark),
               "table": one row per prediction x bookmaker (evidence table),
               "pairs": eligible decision/closing pairs per bookmaker, "computed_at_utc": str}."""
    from nba_edge.markets.intelligence import build_alignment
    now = _ts(now or datetime.now(UTC))
    res = alignment or build_alignment(db_path, now=now, persist=False)
    preds, av, a = res["predictions"], res["availability"], res["assessments"]
    fx = read_sql("SELECT game_id, season, status, home_score, away_score FROM fixtures", path=db_path)
    fx = {r["game_id"]: r for r in fx.to_dict(orient="records")}
    reasons = _settlement_reasons(db_path) if len(preds) else {}
    # assessment records per (prediction, bookmaker, type), rows in stored order: the records of a groupby,
    # built in one pass (a frame per group made _sides the slowest part of this function)
    groups: dict[tuple, list[dict]] = {}
    for r in (a.to_dict(orient="records") if len(a) else []):
        k = (r["prediction_id"], r["bookmaker"], r["comparison_type"])
        if not any(pd.isna(x) for x in k):
            groups.setdefault(k, []).append(r)
    books_by = ({pid: sorted(g["bookmaker"].unique()) for pid, g in av[av["bookmaker"].notna()].groupby(
        "prediction_id")} if len(av) else {})
    av_idx = ({k: g.iloc[0] for k, g in av.dropna(subset=["bookmaker"]).groupby(
        ["prediction_id", "bookmaker", "comparison_type"])} if len(av) else {})

    prows, trows, pairs = [], [], []
    detail: dict[int, list[dict]] = {}
    for p in preds.to_dict(orient="records"):
        pid, gid = int(p["prediction_id"]), p["game_id"]
        f = fx.get(gid)
        tip = _ts(p["tipoff_utc"])
        started = tip is not None and tip <= now
        books = books_by.get(pid, [])
        settled = bool(pd.notna(p["settled_at"]) and pd.notna(p["actual_home_pts"]) and pd.notna(p["actual_away_pts"]))
        fstatus = (f or {}).get("status") or p.get("fixture_status")
        sreason = reasons.get(pid, "")
        data_error = None
        if not settled:
            if fstatus in ("postponed", "cancelled"):
                data_error = f"Game {fstatus}: never settled and never counted as a loss."
            elif sreason in RESULT_WARNINGS:
                data_error = f"Result data warning: {sreason}."
        pick = "home" if float(p["home_win_prob"]) >= 0.5 else "away"
        pick_team = p["home_team"] if pick == "home" else p["away_team"]

        book_info = []
        for b in books:
            dec = _sides(groups.get((pid, b, "decision")))
            clo = _sides(groups.get((pid, b, "closing")))
            dav, cav, pav = (av_idx.get((pid, b, t)) for t in ("decision", "closing", "post_prediction"))
            dreason = None if dec else (dav["reason"] if dav is not None else "Decision-time odds unavailable.")
            if dec is None and pav is not None and bool(pav["available"]) and dreason == "Decision-time odds unavailable.":
                dreason = POST_PREDICTION_NOTE
            creason = None if clo else (cav["reason"] if cav is not None else "Closing odds unavailable.")
            if dec is None:
                breason = dreason
            elif not dec["complete"]:
                breason = "Incomplete two-sided decision-time prices."
            elif clo is None:
                breason = creason
            elif not clo["complete"]:
                breason = "Incomplete two-sided closing prices."
            else:
                breason = None
            pair_ok = breason is None
            book_info.append({"bookmaker": b, "dec": dec, "clo": clo, "dreason": dreason, "creason": creason,
                              "pair_ok": pair_ok, "reason": breason,
                              "dec_observed": dav["captured_at_utc"] if dav is not None and dec else None,
                              "clo_observed": cav["captured_at_utc"] if cav is not None and clo else None})

        detail[pid] = book_info
        has_dec = any(bi["dec"] for bi in book_info)
        has_complete_dec = any(bi["dec"] and bi["dec"]["complete"] for bi in book_info)
        has_clo = any(bi["clo"] for bi in book_info)
        ok_books = [bi for bi in book_info if bi["pair_ok"]]
        cdec = [bi for bi in book_info if bi["dec"] and bi["dec"]["complete"]]

        if data_error:
            status, cat, why = STATUS_WARNING, "data_warning", data_error
        elif not has_dec:
            status, cat = STATUS_EXCLUDED, "missing_decision_odds"
            why = next((bi["dreason"] for bi in book_info if bi["dreason"] == POST_PREDICTION_NOTE), None) or \
                (book_info[0]["dreason"] if book_info else "No bookmaker odds were captured for this game.")
        elif not has_complete_dec:
            status, cat, why = STATUS_EXCLUDED, "incomplete_prices", "Incomplete two-sided decision-time prices."
        elif not ok_books:
            if not started:
                status, cat, why = STATUS_PENDING, "awaiting_closing", "Game has not started; closing price not yet known."
            else:
                status, cat = STATUS_EXCLUDED, "missing_closing_odds"
                why = next((bi["reason"] for bi in cdec if bi["reason"]), "Closing odds unavailable.")
        elif not settled:
            status, cat, why = STATUS_PENDING, "awaiting_result", (
                "Awaiting verified final result." if started else "Game not yet played.")
        else:
            status, cat, why = STATUS_ELIGIBLE, "eligible", None
        eligible = cat == "eligible"

        # ---- lifecycle (8 stages), each with an explicit state and reason
        life = {}
        life["fixture"] = (VERIFIED, f"Official fixture {gid} ({fstatus})") if f else \
            (MISSING, "No official fixture record for this game ID.")
        life["odds"] = (VERIFIED, f"{len(books)} bookmaker(s) with pre-tipoff moneyline odds") if books else \
            ((PENDING, "No odds captured yet.") if not started else
             (MISSING, "No pre-tipoff moneyline odds were captured for this game."))
        life["prediction"] = (VERIFIED, f"{p['model_version']} at {p['created_at']}")
        if has_dec:
            nd = sum(1 for bi in book_info if bi["dec"])
            life["decision"] = (VERIFIED, f"{nd} bookmaker(s); confirmed at or before the prediction") \
                if has_complete_dec else (ERROR, "Decision-time prices are incomplete (one side missing).")
        else:
            life["decision"] = (MISSING, why if cat == "missing_decision_odds" else "Decision-time odds unavailable.")
        if has_clo:
            life["closing"] = (VERIFIED, f"{sum(1 for bi in book_info if bi['clo'])} bookmaker(s) before tipoff")
        elif not started:
            life["closing"] = (PENDING, "Game has not started; closing price not yet known.")
        else:
            life["closing"] = (MISSING, next((bi["creason"] for bi in book_info if bi["creason"]),
                                             "No pre-tipoff odds were captured."))
        has_score = f is not None and fstatus == "final" and pd.notna(f.get("home_score")) and pd.notna(f.get("away_score"))
        if settled or has_score:
            life["result"] = (VERIFIED, "Verified final score")
        elif data_error:
            life["result"] = (ERROR, data_error)
        else:
            life["result"] = (PENDING, "Awaiting verified final score." if started else "Game not yet played.")
        if settled:
            life["settled"] = (VERIFIED, f"Settled {p['settled_at']}")
        elif data_error:
            life["settled"] = (ERROR, "Not settled: " + data_error)
        else:
            life["settled"] = (PENDING, "Awaiting settlement" + (f" ({sreason})." if sreason else "."))
        life["eligible"] = (VERIFIED, "Counts toward the research sample") if eligible else \
            ((PENDING if status == STATUS_PENDING else ERROR if status == STATUS_WARNING else MISSING), why)

        mkt_home = float(np.median([bi["dec"]["home_nv"] for bi in ok_books])) if ok_books else None
        clo_home = float(np.median([bi["clo"]["home_nv"] for bi in ok_books])) if ok_books else None
        home_won = (None if not settled else int(p["actual_home_pts"] > p["actual_away_pts"]))
        row = {"prediction_id": pid, "game_id": gid, "season": (f or {}).get("season"), "game_date": p["game_date"],
               "matchup": f"{p['away_team']} @ {p['home_team']}", "home_team": p["home_team"],
               "away_team": p["away_team"], "created_at": p["created_at"], "tipoff_utc": p["tipoff_utc"],
               "model_version": p["model_version"], "home_win_prob": float(p["home_win_prob"]),
               "predicted_winner": pick_team, "has_decision_odds": has_dec,
               "has_complete_decision_odds": has_complete_dec, "has_closing_odds": has_clo,
               "settled": settled, "started": started, "home_won": home_won,
               "actual_home_pts": p["actual_home_pts"], "actual_away_pts": p["actual_away_pts"],
               "evidence_status": status, "category": cat, "exclusion_reason": why, "eligible": eligible,
               "eligible_bookmakers": len(ok_books), "market_home_prob": mkt_home, "closing_home_prob": clo_home,
               "bookmakers": len(books)}
        for k, _ in STAGES:
            row[f"stage_{k}"], row[f"stage_{k}_detail"] = life[k]
        prows.append(row)

        # ---- evidence table rows (one per bookmaker; one placeholder row if none)
        if settled:
            winner = p["home_team"] if home_won else p["away_team"]
            hi, lo = sorted((int(p["actual_home_pts"]), int(p["actual_away_pts"])), reverse=True)
            result_txt = f"{winner} won {hi}-{lo}"
            settle_txt = "Settled"
        elif data_error:
            result_txt, settle_txt = "-", "Data warning"
        else:
            result_txt, settle_txt = "-", "Awaiting result" if started else "Not started"
        for bi in (book_info or [None]):
            dec, clo = (bi or {}).get("dec"), (bi or {}).get("clo")
            pair_eligible = bool(bi and bi["pair_ok"] and settled and not data_error)
            if bi is None:
                rreason = why
            elif data_error:
                rreason = data_error
            elif bi["reason"]:
                rreason = bi["reason"] if (bi["clo"] or started or bi["dec"] is None or not bi["dec"]["complete"]) \
                    else "Game has not started; closing price not yet known."
            elif not settled:
                rreason = "Awaiting verified final result." if started else "Game not yet played."
            else:
                rreason = None
            trows.append({
                "prediction_id": pid, "game_date": p["game_date"], "season": (f or {}).get("season"),
                "matchup": row["matchup"], "game_id": gid, "prediction_time_utc": p["created_at"],
                "model_version": p["model_version"],
                "model_win_prob": float(p["home_win_prob"]) if pick == "home" else 1 - float(p["home_win_prob"]),
                "predicted_winner": pick_team, "bookmaker": (bi or {}).get("bookmaker"),
                "decision_observed_utc": (bi or {}).get("dec_observed"),
                "decision_odds": dec[f"{pick}_odds"] if dec else None,
                "decision_implied_prob": dec[f"{pick}_implied"] if dec else None,
                "decision_no_vig_prob": dec[f"{pick}_nv"] if dec else None,
                "closing_odds": clo[f"{pick}_odds"] if clo else None,
                "closing_implied_prob": clo[f"{pick}_implied"] if clo else None,
                "closing_no_vig_prob": clo[f"{pick}_nv"] if clo else None,
                "actual_result": result_txt, "settlement_status": settle_txt,
                "evidence_eligible": pair_eligible,
                "evidence_status": STATUS_ELIGIBLE if pair_eligible else (
                    STATUS_WARNING if data_error else STATUS_PENDING if (rreason or "").startswith(
                        ("Awaiting", "Game not yet", "Game has not")) else STATUS_EXCLUDED),
                "exclusion_reason": rreason})
            if bi and bi["pair_ok"]:
                pairs.append({"prediction_id": pid, "bookmaker": bi["bookmaker"], "game_id": gid,
                              "model_version": p["model_version"], "home_win_prob": float(p["home_win_prob"]),
                              "dec_home_nv": bi["dec"]["home_nv"], "clo_home_nv": bi["clo"]["home_nv"],
                              "dec_snapshot_id": bi["dec"]["snapshot_id"], "clo_snapshot_id": bi["clo"]["snapshot_id"],
                              "settled": settled and not data_error, "home_won": home_won,
                              "game_date": p["game_date"]})
    pcols = ["prediction_id", "game_id", "season", "game_date", "matchup", "model_version", "evidence_status",
             "category", "eligible", "exclusion_reason"]
    return {"predictions": pd.DataFrame(prows) if prows else pd.DataFrame(columns=pcols),
            "table": pd.DataFrame(trows), "pairs": pd.DataFrame(pairs), "book_detail": detail,
            "computed_at_utc": now.strftime("%Y-%m-%dT%H:%M:%SZ")}


def target_rows(ev: dict) -> pd.DataFrame:
    """Eligible predictions de-duplicated to one per game (earliest prediction), the unit of the target."""
    p = ev["predictions"]
    if p.empty:
        return p
    e = p[p["eligible"]].sort_values(["created_at", "prediction_id"])
    return e.drop_duplicates("game_id", keep="first")


def summary(ev: dict) -> dict:
    p = ev["predictions"]
    n = int(len(p))
    target = min_sample()
    eligible = int(len(target_rows(ev)))

    def cnt(mask):
        return int(mask.sum()) if n else 0
    cat = p["category"] if n else pd.Series(dtype=object)
    return {
        "computed_at_utc": ev["computed_at_utc"],
        "total_predictions": n,
        "with_decision_odds": cnt(p["has_decision_odds"]) if n else 0,
        "with_closing_odds": cnt(p["has_closing_odds"]) if n else 0,
        "with_complete_two_sided": cnt(p["has_complete_decision_odds"]) if n else 0,
        "verified_settled_comparisons": cnt(p["settled"] & p["has_complete_decision_odds"]) if n else 0,
        "settled": cnt(p["settled"]) if n else 0,
        "eligible_comparisons": eligible,
        "eligible_predictions": cnt(p["eligible"]) if n else 0,
        "target": target,
        "pct_complete": round(100.0 * min(eligible, target) / target, 1) if target else None,
        "remaining": max(0, target - eligible),
        "awaiting_results": cnt(cat == "awaiting_result"),
        "awaiting_closing": cnt(cat == "awaiting_closing"),
        "excluded_missing_decision_odds": cnt(cat == "missing_decision_odds"),
        "excluded_incomplete_prices": cnt(cat == "incomplete_prices"),
        "excluded_missing_closing_odds": cnt(cat == "missing_closing_odds"),
        "data_warnings": cnt(cat == "data_warning"),
    }


def performance(ev: dict, model_version: str | None = None, bins: int = 5) -> dict:
    """Model vs bookmaker on IDENTICAL eligible games and outcomes. Every block carries its sample size."""
    from nba_edge.ml.evaluation import calibration_table, classification_metrics, expected_calibration_error
    p = ev["predictions"]
    e = p[p["eligible"]] if len(p) else p
    if model_version and len(e):
        e = e[e["model_version"] == model_version]
    e = e.sort_values(["created_at", "prediction_id"]).drop_duplicates("game_id", keep="first") if len(e) else e
    out = {"n": int(len(e)), "model_version": model_version, "min_sample": min_sample(),
           "sufficient": int(len(e)) >= min_sample()}
    if e.empty:
        return out
    y = e["home_won"].astype(int).to_numpy()
    pm, pb = e["home_win_prob"].to_numpy(float), e["market_home_prob"].to_numpy(float)
    assert len(pm) == len(pb) == len(y)  # identical sample by construction
    out["model"] = classification_metrics(y, pm)
    out["bookmaker"] = classification_metrics(y, pb)
    out["model"]["ece"] = expected_calibration_error(y, pm, bins)
    out["bookmaker"]["ece"] = expected_calibration_error(y, pb, bins)
    out["game_ids"] = sorted(e["game_id"])
    cm = calibration_table(y, pm, bins).assign(source="Model")
    cb = calibration_table(y, pb, bins).assign(source="Bookmaker (decision-time no-vig)")
    out["calibration"] = pd.concat([cm, cb], ignore_index=True)
    # closing-line movement on the same eligible predictions (per bookmaker pair)
    pr = ev["pairs"]
    pr = pr[pr["prediction_id"].isin(e["prediction_id"])] if len(pr) else pr
    if len(pr):
        move = (pr["clo_home_nv"] - pr["dec_home_nv"]) * 100
        toward = np.sign(pr["home_win_prob"] - pr["dec_home_nv"]) == np.sign(move)
        nz = move != 0
        out["closing_line"] = {"pairs": int(len(pr)), "mean_move_pp": float(move.mean()),
                               "mean_abs_move_pp": float(move.abs().mean()), "moved_pairs": int(nz.sum()),
                               "share_toward_model": float(toward[nz].mean()) if nz.any() else None}
        rows = []
        for b, g in pr.groupby("bookmaker"):
            g = g[g["settled"]]
            if g.empty:
                continue
            yb = g["home_won"].astype(int).to_numpy()
            mm, bm = classification_metrics(yb, g["home_win_prob"].to_numpy(float)), \
                classification_metrics(yb, g["dec_home_nv"].to_numpy(float))
            rows.append({"bookmaker": b, "n": int(len(g)), "model_log_loss": mm["log_loss"],
                         "bookmaker_log_loss": bm["log_loss"], "model_brier": mm["brier"],
                         "bookmaker_brier": bm["brier"], "model_accuracy": mm["accuracy"],
                         "bookmaker_accuracy": bm["accuracy"]})
        out["by_bookmaker"] = pd.DataFrame(rows)
    # cumulative performance by game date (identical games for both lines)
    d = e.assign(y=y).sort_values(["game_date", "prediction_id"])
    eps = 1e-15
    for col, key in (("home_win_prob", "model"), ("market_home_prob", "book")):
        q = np.clip(d[col].to_numpy(float), eps, 1 - eps)
        d[f"ll_{key}"] = -(d["y"] * np.log(q) + (1 - d["y"]) * np.log(1 - q))
        d[f"br_{key}"] = (q - d["y"]) ** 2
    g = d.groupby("game_date").agg(n=("y", "size"), ll_model=("ll_model", "sum"), ll_book=("ll_book", "sum"),
                                   br_model=("br_model", "sum"), br_book=("br_book", "sum")).cumsum()
    for c in ("ll_model", "ll_book", "br_model", "br_book"):
        g[c] = g[c] / g["n"]
    out["over_time"] = g.reset_index().rename(columns={"n": "cumulative_n"})
    return out


def coverage_over_time(ev: dict) -> pd.DataFrame:
    """Per US-Eastern game date: decision-time coverage (all predictions) and closing coverage (started games)."""
    p = ev["predictions"]
    if p.empty:
        return pd.DataFrame(columns=["game_date", "predictions", "decision_pct", "started", "closing_pct", "eligible"])
    g = p.groupby("game_date").agg(predictions=("prediction_id", "size"), with_decision=("has_decision_odds", "sum"),
                                   started=("started", "sum"), eligible=("eligible", "sum")).reset_index()
    clo = p[p["started"]].groupby("game_date")["has_closing_odds"].sum()
    g["with_closing"] = g["game_date"].map(clo).fillna(0).astype(int)
    g["decision_pct"] = 100.0 * g["with_decision"] / g["predictions"]
    g["closing_pct"] = np.where(g["started"] > 0, 100.0 * g["with_closing"] / g["started"].clip(lower=1), np.nan)
    return g


def bookmaker_eligibility(ev: dict) -> pd.DataFrame:
    t = ev["table"]
    if t.empty or t["bookmaker"].isna().all():
        return pd.DataFrame(columns=["bookmaker", "evidence_status", "rows"])
    t = t[t["bookmaker"].notna()]
    return t.groupby(["bookmaker", "evidence_status"]).size().reset_index(name="rows")


def exclusion_reasons(ev: dict) -> pd.DataFrame:
    p = ev["predictions"]
    if p.empty:
        return pd.DataFrame(columns=["category", "label", "predictions"])
    g = p[p["category"] != "eligible"].groupby("category").size().reset_index(name="predictions")
    g["label"] = g["category"].map(CATEGORY_LABEL)
    return g.sort_values("predictions", ascending=False)


def feed_freshness(db_path: Path | None = None, now=None, hours: int = 48) -> dict:
    """Per upcoming fixture x bookmaker: is the latest confirmed price within the stale window? (no API calls)"""
    from nba_edge.daily_orchestrator import upcoming_fixtures
    from nba_edge.markets.ingest import load_quotes
    from nba_edge.markets.intelligence import load_observations
    now = _ts(now or datetime.now(UTC))
    up = upcoming_fixtures(db_path, hours, now)
    fresh = stale = 0
    latest = None
    no_odds = 0
    stale_list: list[dict] = []
    if len(up):
        q = load_quotes(db_path)
        for f in up.itertuples():
            g = q[(q["effective_game_id"] == f.game_id) & (q["pre_tipoff"] == 1)] if len(q) else q
            if g.empty:
                no_odds += 1
                continue
            obs = load_observations(g["sid"], db_path)
            for _, gb in g.groupby("bookmaker"):
                seen = max([t for sid in gb["sid"].unique() for t in obs.get(int(sid), [])]
                           + gb["captured_at_utc"].tolist())
                latest = max(latest, seen) if latest else seen
                if now - pd.Timestamp(seen) > pd.Timedelta(minutes=config.stale_minutes()):
                    stale += 1
                    stale_list.append({"game_id": f.game_id, "bookmaker": _, "last_confirmed_utc": seen,
                                       "tipoff_utc": f.tipoff_utc})
                else:
                    fresh += 1
    return {"upcoming_fixtures": int(len(up)), "fresh_feeds": fresh, "stale_feeds": stale,
            "fixtures_without_odds": no_odds, "latest_confirmation_utc": latest,
            "stale_minutes": config.stale_minutes(), "stale": stale_list}
