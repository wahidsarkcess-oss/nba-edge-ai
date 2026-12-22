"""Prediction Terminal (part 6): the data behind the seven terminal sections.

Every function here reads stored records only (the database, the model registry and the engines that already
compute from them). Nothing is invented: a figure without stored data is returned as missing (None / empty frame)
and the page says so. Nothing here writes, places bets or changes saved accumulators.

Every number belongs to exactly one of three kinds, and the pages label each block with it:

* ``prediction``   - a forecast for a game that has not been graded yet.
* ``settled``      - a stored forecast graded against a verified final result (accuracy, Brier, log loss, errors).
* ``hypothetical`` - paper money: flat 1-unit stakes, ROI, units, drawdown and replays at stored prices. No real
                     bet was ever placed by the app.
"""

from __future__ import annotations

import json
from datetime import UTC, date, datetime, timedelta
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from nba_edge.db import init_db, read_sql

ET = ZoneInfo("America/New_York")
EPS = 1e-6

KINDS = {
    "prediction": ("Prediction", "A forecast for a game that has not finished. Nothing is graded yet."),
    "settled": ("Settled result", "Stored forecasts graded against verified final scores."),
    "hypothetical": ("Hypothetical", "Paper stakes of 1 unit at stored prices. The app never places real bets."),
}

# a source is "stale" when its newest stored record is older than this (hours). Fixtures and results refresh
# once or twice a day; odds and live scores refresh every few minutes on game days.
STALE_HOURS = {"fixtures": 30, "live_scores": 30, "odds": 30, "injuries": 30, "results": 36, "players": 48,
               "database": 30, "prediction": 30, "settlement": 36, "monitoring": 30, "football_predictions": 36,
               "football_results": 48, "nba_predictions": 48, "injury_reports": 30}
RESULT_OVERDUE_HOURS = 6.0       # after the start time: a game still without a final result is stale
UNCERTAIN_SPREAD = 0.08          # NBA: the four models' home-win chances spread wider than this
FOOTBALL_OPEN_MAX = 0.45         # football: no outcome above this chance is an open game


def _now(now=None) -> pd.Timestamp:
    t = pd.Timestamp(now or datetime.now(UTC))
    return t.tz_localize(UTC) if t.tzinfo is None else t.tz_convert(UTC)


def et_day(now=None) -> date:
    return _now(now).tz_convert(ET).date()


def _utc(s: pd.Series) -> pd.Series:
    return pd.to_datetime(s, utc=True, errors="coerce", format="mixed")


def _on_days(df: pd.DataFrame, start: date, end: date, col: str = "tipoff_utc", date_col: str = "game_date"
             ) -> pd.DataFrame:
    """Rows whose start time (US Eastern day) falls in [start, end]; rows without a time use their game date."""
    if df.empty:
        return df
    t = _utc(df[col]) if col in df else pd.Series(pd.NaT, index=df.index)
    d = t.dt.tz_convert(ET).dt.date
    fallback = pd.to_datetime(df[date_col], errors="coerce").dt.date if date_col in df else d
    d = d.where(t.notna(), fallback)
    keep = ((d >= start) & (d <= end)).fillna(False).astype(bool)
    out = df[keep].copy()
    out["_t"] = t[keep]
    return out


def soccer_leagues() -> list[str]:
    from nba_edge.leagues import LEAGUES
    return [k for k, v in LEAGUES.items() if v.get("three_way")]


def league_label(key: str) -> str:
    from nba_edge.leagues import LEAGUES
    return LEAGUES.get(key, {}).get("label", key)


# ================================================================== fixtures

def nba_fixtures(start: date, end: date | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """Official NBA fixtures on the US-Eastern day(s), with whether a stored prediction exists."""
    end = end or start
    lo, hi = (start - timedelta(days=1)).isoformat(), (end + timedelta(days=1)).isoformat()
    fx = read_sql("SELECT game_id, game_date, tipoff_utc, home_team, away_team, status, status_text, home_score, "
                  "away_score FROM fixtures WHERE game_date BETWEEN ? AND ?", (lo, hi), path=db_path)
    fx = _on_days(fx, start, end)
    if fx.empty:
        return pd.DataFrame(columns=["sport", "competition", "game_id", "start_utc", "match", "status", "score",
                                     "has_prediction"])
    ids = tuple(fx["game_id"])
    preds = read_sql(f"SELECT DISTINCT game_id FROM predictions WHERE game_id IN ({','.join('?' * len(ids))})",
                     ids, path=db_path)
    has = set(preds["game_id"])
    out = pd.DataFrame({
        "sport": "NBA", "competition": "NBA", "game_id": fx["game_id"], "start_utc": fx["_t"],
        "match": fx["away_team"] + " @ " + fx["home_team"], "status": fx["status"].fillna("scheduled"),
        "score": [f"{int(a)}-{int(h)}" if pd.notna(a) and pd.notna(h) else "" for a, h in
                  zip(fx["away_score"], fx["home_score"])],
        "has_prediction": fx["game_id"].isin(has)})
    return out.sort_values("start_utc").reset_index(drop=True)


def football_fixtures(start: date, end: date | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """Football fixtures (the soccer competitions the app follows) on the US-Eastern day(s)."""
    end = end or start
    leagues = soccer_leagues()
    lo, hi = (start - timedelta(days=1)).isoformat(), (end + timedelta(days=1)).isoformat()
    q = (f"SELECT league, game_id, game_date, tipoff_utc, home_name, away_name, status, home_score, away_score "
         f"FROM league_games WHERE league IN ({','.join('?' * len(leagues))}) AND game_date BETWEEN ? AND ?")
    fx = _on_days(read_sql(q, (*leagues, lo, hi), path=db_path), start, end)
    if fx.empty:
        return pd.DataFrame(columns=["sport", "competition", "game_id", "start_utc", "match", "status", "score",
                                     "has_prediction"])
    keys = list(zip(fx["league"], fx["game_id"]))
    preds = read_sql(f"SELECT DISTINCT league, game_id FROM league_predictions WHERE league IN "
                     f"({','.join('?' * len(leagues))})", tuple(leagues), path=db_path)
    has = set(zip(preds["league"], preds["game_id"]))
    out = pd.DataFrame({
        "sport": "Football", "competition": fx["league"].map(league_label), "league": fx["league"],
        "game_id": fx["game_id"], "start_utc": fx["_t"], "match": fx["home_name"] + " v " + fx["away_name"],
        "status": fx["status"].fillna("scheduled"),
        "score": [f"{int(h)}-{int(a)}" if pd.notna(a) and pd.notna(h) else "" for h, a in
                  zip(fx["home_score"], fx["away_score"])],
        "has_prediction": [k in has for k in keys]})
    return out.sort_values(["start_utc", "competition"]).reset_index(drop=True)


# ================================================================== predictions

PRED_COLS = ["sport", "competition", "league", "game_id", "start_utc", "match", "home", "away", "p_home", "p_draw",
             "p_away", "pick", "pick_prob", "pred_home", "pred_away", "pred_total", "total_lo", "total_hi",
             "confidence", "agreement", "agreement_note", "lineup", "lineup_note", "challenger_p_home",
             "market_p_home", "warnings", "status", "result", "correct", "model_version", "created_at",
             "combined_p_home"]   # headline chance of an upcoming NBA game (nba_edge.combined_chance)


def _details(js) -> dict:
    try:
        return json.loads(js) if js else {}
    except (TypeError, ValueError):
        return {}


def _names(players: dict | None) -> int:
    return sum(len(v or []) for v in (players or {}).values())


def nba_predictions(start: date, end: date | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """Latest stored NBA prediction per game on the day(s): win chances, score and total with the stored interval,
    the confidence label, how many of the ensemble's models agree, lineup status, the hidden challenger's chance,
    warnings and (when graded) the result."""
    end = end or start
    lo, hi = (start - timedelta(days=1)).isoformat(), (end + timedelta(days=1)).isoformat()
    p = read_sql("SELECT * FROM predictions WHERE game_id IS NOT NULL AND game_date BETWEEN ? AND ? "
                 "ORDER BY prediction_id", (lo, hi), path=db_path)
    p = _on_days(p, start, end)
    if p.empty:
        return pd.DataFrame(columns=PRED_COLS)
    p = p.drop_duplicates("game_id", keep="last")
    sh = read_sql("SELECT game_id, home_win_prob FROM shadow_predictions", path=db_path)
    shadow = dict(zip(sh["game_id"], sh["home_win_prob"])) if len(sh) else {}
    from nba_edge import combined_chance as CC
    market = nba_market_home(db_path, list(p["game_id"]))
    pregame = CC.market_home(p.loc[p["settled_at"].isna(), "game_id"], db_path)
    rows = []
    for r in p.to_dict("records"):
        d = _details(r.get("details_json"))
        ph = float(r["home_win_prob"])
        agree, total = d.get("models_agreeing"), d.get("models_total")
        spread = d.get("model_spread")
        lineup = d.get("lineup") or {}
        complete = r.get("lineup_complete")
        out_n, unsure_n = _names(lineup.get("out")), _names(lineup.get("uncertain"))
        lineup_state = ("confirmed out listed" if out_n else "no absences listed") if complete == 1 else \
            ("incomplete" if complete == 0 else "unknown")
        warnings = []
        if r.get("uncertainty") == "toss-up":
            warnings.append("toss-up: neither side clear")
        if agree is not None and total and agree < total:
            warnings.append(f"models split ({agree} of {total} agree)")
        if spread is not None and spread > UNCERTAIN_SPREAD:
            warnings.append(f"models {spread:.0%} apart")
        if complete == 0:
            warnings.append("lineup incomplete")
        if unsure_n:
            warnings.append(f"{unsure_n} questionable player(s)")
        for dg in d.get("confidence_downgrades") or []:
            if complete == 0 and "lineup" in str(dg).lower():
                continue
            warnings.append(str(dg))
        settled = pd.notna(r.get("settled_at"))
        result = (f"{int(r['actual_away_pts'])}-{int(r['actual_home_pts'])}" if settled
                  and pd.notna(r.get("actual_home_pts")) and pd.notna(r.get("actual_away_pts")) else "")
        pick_home = ph >= 0.5
        rows.append({
            "sport": "NBA", "competition": "NBA", "league": "nba", "game_id": r["game_id"], "start_utc": r["_t"],
            "match": f"{r['away_team']} @ {r['home_team']}", "home": r["home_team"], "away": r["away_team"],
            "p_home": ph, "p_draw": None, "p_away": 1 - ph,
            "pick": r["home_team"] if pick_home else r["away_team"], "pick_prob": max(ph, 1 - ph),
            "pred_home": r.get("pred_home_pts"), "pred_away": r.get("pred_away_pts"),
            "pred_total": r.get("pred_total"), "total_lo": r.get("total_lo"), "total_hi": r.get("total_hi"),
            "confidence": r.get("uncertainty") or "",
            "agreement": (agree / total) if agree is not None and total else None,
            "agreement_note": f"{agree} of {total} models" if agree is not None and total else "not stored",
            "lineup": lineup_state,
            "lineup_note": (f"{out_n} out, {unsure_n} questionable" if complete is not None else ""),
            "challenger_p_home": shadow.get(r["game_id"]), "market_p_home": market.get(r["game_id"]),
            "warnings": "; ".join(warnings), "status": "settled" if settled else "prediction", "result": result,
            "correct": (bool(r["correct"]) if settled and pd.notna(r.get("correct")) else None),
            "model_version": r.get("model_version"), "created_at": r.get("created_at"),
            "combined_p_home": None if settled else CC.combine(ph, pregame.get(str(r["game_id"])))})
    return pd.DataFrame(rows, columns=PRED_COLS).sort_values("start_utc").reset_index(drop=True)


def _fair3(h, d, a) -> tuple[float, float, float] | None:
    try:
        odds = [float(x) for x in (h, d, a)]
    except (TypeError, ValueError):
        return None
    if any(not np.isfinite(o) or o <= 1 for o in odds):
        return None
    inv = [1 / o for o in odds]
    s = sum(inv)
    return tuple(x / s for x in inv)



def football_predictions(start: date, end: date | None = None, db_path: Path | None = None) -> pd.DataFrame:
    """Latest stored football prediction per match on the day(s): home / draw / away chances, expected goals,
    agreement with the bookmaker's stored 1X2 decimal price (margin removed), confirmed lineups and warnings."""
    end = end or start
    leagues = soccer_leagues()
    lo, hi = (start - timedelta(days=1)).isoformat(), (end + timedelta(days=1)).isoformat()
    q = (f"SELECT * FROM league_predictions WHERE league IN ({','.join('?' * len(leagues))}) "
         f"AND game_date BETWEEN ? AND ? ORDER BY prediction_id")
    p = _on_days(read_sql(q, (*leagues, lo, hi), path=db_path), start, end)
    if p.empty:
        return pd.DataFrame(columns=PRED_COLS)
    p = p.drop_duplicates(["league", "game_id"], keep="last")
    ls = read_sql("SELECT league, game_id, COUNT(*) AS n FROM lineup_snapshots WHERE sport='football' "
                  "AND lineup_status='confirmed' GROUP BY league, game_id", path=db_path)
    confirmed = {(a, b): n for a, b, n in zip(ls["league"], ls["game_id"], ls["n"])} if len(ls) else {}
    rows = []
    for r in p.to_dict("records"):
        ph = float(r["home_win_prob"])
        pd_ = float(r["draw_prob"]) if pd.notna(r.get("draw_prob")) else None
        pa = 1 - ph - (pd_ or 0.0)
        probs = {"home": ph, "draw": pd_ if pd_ is not None else -1, "away": pa}
        best = max(probs, key=probs.get)
        fair = _fair3(*(r.get(k) for k in ("ml_home", "ml_draw", "ml_away")))
        if fair:
            mbest = ("home", "draw", "away")[int(np.argmax(fair))]
            agreement, note = (1.0 if mbest == best else 0.0), (
                "same favourite as the market" if mbest == best else f"market favours {mbest}")
        else:
            agreement, note = None, "no stored price"
        warnings = []
        if max(ph, pa, pd_ or 0) < FOOTBALL_OPEN_MAX:
            warnings.append(f"open game: no outcome above {FOOTBALL_OPEN_MAX:.0%}")
        if fair and mbest != best:
            warnings.append("model and market disagree on the favourite")
        n_conf = confirmed.get((r["league"], r["game_id"]), 0)
        settled = pd.notna(r.get("settled_at"))
        rows.append({
            "sport": "Football", "competition": league_label(r["league"]), "league": r["league"],
            "game_id": r["game_id"], "start_utc": r["_t"], "match": f"{r['home_name']} v {r['away_name']}",
            "home": r["home_name"], "away": r["away_name"], "p_home": ph, "p_draw": pd_, "p_away": pa,
            "pick": {"home": r["home_name"], "away": r["away_name"], "draw": "Draw"}[best],
            "pick_prob": probs[best], "pred_home": r.get("pred_home_pts"), "pred_away": r.get("pred_away_pts"),
            "pred_total": r.get("pred_total"), "total_lo": None, "total_hi": None,
            "confidence": _football_confidence(probs[best]), "agreement": agreement, "agreement_note": note,
            "lineup": "confirmed" if n_conf else "not yet confirmed",
            "lineup_note": f"{n_conf} confirmed players stored" if n_conf else "",
            "challenger_p_home": None, "market_p_home": fair[0] if fair else None,
            "warnings": "; ".join(warnings), "status": "settled" if settled else "prediction",
            "result": (f"{int(r['home_score'])}-{int(r['away_score'])}" if settled and pd.notna(r.get("home_score"))
                       and pd.notna(r.get("away_score")) else ""),
            "correct": (bool(r["correct"]) if settled and pd.notna(r.get("correct")) else None),
            "model_version": r.get("model_version"), "created_at": r.get("created_at")})
    return pd.DataFrame(rows, columns=PRED_COLS).sort_values(["start_utc", "competition"]).reset_index(drop=True)


def _football_confidence(p: float) -> str:
    return "strong" if p >= 0.65 else "moderate" if p >= 0.55 else "lean" if p >= FOOTBALL_OPEN_MAX else "toss-up"


def headline_prob(df: pd.DataFrame) -> pd.Series:
    """The chance a card shows for its pick: the combined chance when there is one, else the stored one."""
    c = pd.to_numeric(df["combined_p_home"], errors="coerce")
    return c.where(c >= 0.5, 1 - c).fillna(pd.to_numeric(df["pick_prob"], errors="coerce"))


def predictions(start: date, end: date | None = None, db_path: Path | None = None,
                sports: tuple[str, ...] = ("NBA", "Football")) -> pd.DataFrame:
    parts = []
    if "NBA" in sports:
        parts.append(nba_predictions(start, end, db_path))
    if "Football" in sports:
        parts.append(football_predictions(start, end, db_path))
    parts = [x for x in parts if len(x)]
    if not parts:
        return pd.DataFrame(columns=PRED_COLS)
    return pd.concat(parts, ignore_index=True).sort_values("start_utc", kind="stable").reset_index(drop=True)


def filter_predictions(df: pd.DataFrame, sport: str = "All", confidence: list[str] | None = None,
                       warnings_only: bool = False, competition: list[str] | None = None,
                       status: str = "All") -> pd.DataFrame:
    """The Predictions page filters (pure, so they can be tested)."""
    if df.empty:
        return df
    v = df
    if sport in ("NBA", "Football"):
        v = v[v["sport"] == sport]
    if confidence:
        v = v[v["confidence"].isin(confidence)]
    if competition:
        v = v[v["competition"].isin(competition)]
    if warnings_only:
        v = v[v["warnings"].fillna("") != ""]
    if status == "Upcoming":
        v = v[v["status"] == "prediction"]
    elif status == "Settled":
        v = v[v["status"] == "settled"]
    return v.reset_index(drop=True)


def uncertainty_warnings(preds: pd.DataFrame) -> pd.DataFrame:
    """Upcoming predictions that carry at least one stored warning."""
    if preds.empty:
        return preds
    w = preds[(preds["warnings"].fillna("") != "") & (preds["status"] == "prediction")]
    return w[["sport", "competition", "start_utc", "match", "pick", "pick_prob", "confidence", "warnings"]]


# ================================================================== freshness and model health

def _latest(sql: str, db_path) -> str | None:
    try:
        v = read_sql(sql, path=db_path).iloc[0, 0]
    except Exception:  # noqa: BLE001 - a missing table means no record
        return None
    return None if v is None or (isinstance(v, float) and np.isnan(v)) else str(v)


def freshness(db_path: Path | None = None, now=None) -> pd.DataFrame:
    """Newest stored record per data source, its age and whether it is stale (``STALE_HOURS``)."""
    now = _now(now)
    from nba_edge.collection import source_health
    rows = []
    try:
        sh = source_health(db_path)
    except Exception:  # noqa: BLE001
        sh = pd.DataFrame()
    labels = {"fixtures": "NBA fixtures", "live_scores": "NBA live scores", "odds": "Odds (NBA + football feeds)",
              "injuries": "NBA injuries", "results": "NBA results", "players": "NBA player stats",
              "database": "Database maintenance", "prediction": "Prediction run", "settlement": "Settlement run",
              "monitoring": "Monitoring run"}
    for r in sh.to_dict("records") if len(sh) else []:
        rows.append({"key": r["source"], "source": labels.get(r["source"], r["source"]),
                     "last_success_utc": r.get("last_success_utc"), "last_failure_utc": r.get("last_failure_utc"),
                     "status_reported": r.get("status")})
    extra = {
        "nba_predictions": ("NBA predictions saved", "SELECT MAX(created_at) FROM predictions"),
        "football_predictions": ("Football predictions saved", "SELECT MAX(created_at) FROM league_predictions WHERE "
                                 "draw_prob IS NOT NULL"),
        "injury_reports": ("Official NBA injury report", "SELECT MAX(fetched_at_utc) FROM injury_report_files"),
    }
    extra["football_results"] = ("Football results", "SELECT MAX(updated_at) FROM league_games WHERE status IN "
                                 "('final','final_et') AND home_score IS NOT NULL")
    for key, (label, sql) in extra.items():
        rows.append({"key": key, "source": label, "last_success_utc": _latest(sql, db_path),
                     "last_failure_utc": None, "status_reported": None})
    out = pd.DataFrame(rows, columns=["key", "source", "last_success_utc", "last_failure_utc", "status_reported"])
    if out.empty:
        return out.assign(age_hours=pd.Series(dtype=float), state=pd.Series(dtype=str))
    t = _utc(out["last_success_utc"])
    age = (now - t).dt.total_seconds() / 3600
    lim = out["key"].map(STALE_HOURS).fillna(30)
    state = np.where(t.isna(), "no record", np.where(age > lim, "stale", "fresh"))
    return out.assign(age_hours=age.round(1), limit_hours=lim, state=state)


def model_health(db_path: Path | None = None) -> dict:
    """Active champions, the hidden challenger's progress and the live record of the stated chances (settled NBA
    moneyline and football 1X2 picks: average stated chance against the share that won)."""
    from nba_edge.active_models import active_champions
    out: dict = {}
    try:
        out["champions"] = active_champions()
    except Exception:  # noqa: BLE001 - no registry (fresh install)
        out["champions"] = {}
    try:
        from nba_edge import shadow
        sbs = shadow.side_by_side(db_path)
        out["challenger"] = {k: sbs.get(k) for k in ("challenger", "champion", "games", "min_games", "verdict",
                                                     "note")} if isinstance(sbs, dict) else None
    except Exception:  # noqa: BLE001
        out["challenger"] = None
    out["nba"] = stated_vs_won(settled_nba(db_path))
    out["football"] = stated_vs_won(settled_football(db_path))
    return out


def stated_vs_won(df: pd.DataFrame) -> dict:
    """For the model's pick (its most likely outcome): number settled, average stated chance, share won."""
    if df is None or df.empty:
        return {"n": 0, "stated": None, "won": None, "gap": None}
    stated, won = float(df["pick_prob"].mean()), float(df["pick_won"].mean())
    return {"n": int(len(df)), "stated": stated, "won": won, "gap": won - stated}


# ================================================================== settled records (model intelligence)

def settled_nba(db_path: Path | None = None) -> pd.DataFrame:
    """Settled NBA predictions, the first one per game (the record the model made first), decisive results."""
    p = read_sql("SELECT prediction_id, game_id, game_date, model_version, home_win_prob, pred_home_pts, "
                 "pred_away_pts, pred_total, actual_home_pts, actual_away_pts, created_at FROM predictions "
                 "WHERE settled_at IS NOT NULL AND actual_home_pts IS NOT NULL AND actual_away_pts IS NOT NULL "
                 "ORDER BY prediction_id", path=db_path)
    if p.empty:
        return pd.DataFrame(columns=["game_id", "game_date", "sport", "model_version", "p_home", "home_won",
                                     "pick_prob", "pick_won", "probs", "outcome"])
    p = p.drop_duplicates("game_id", keep="first")
    p = p[p["actual_home_pts"] != p["actual_away_pts"]]
    ph = p["home_win_prob"].astype(float)
    hw = (p["actual_home_pts"] > p["actual_away_pts"]).astype(int)
    pick_home = ph >= 0.5
    return pd.DataFrame({
        "game_id": p["game_id"], "game_date": pd.to_datetime(p["game_date"]), "sport": "NBA",
        "model_version": p["model_version"], "p_home": ph, "home_won": hw,
        "pick_prob": np.where(pick_home, ph, 1 - ph), "pick_won": np.where(pick_home, hw, 1 - hw),
        "pred_home": p["pred_home_pts"], "pred_away": p["pred_away_pts"], "pred_total": p["pred_total"],
        "act_home": p["actual_home_pts"], "act_away": p["actual_away_pts"]}).reset_index(drop=True)


def settled_football(db_path: Path | None = None) -> pd.DataFrame:
    """Settled football predictions (first per match): three-way chances, the 90-minute result, expected goals."""
    leagues = soccer_leagues()
    p = read_sql(f"SELECT league, game_id, game_date, model_version, home_win_prob, draw_prob, pred_home_pts, "
                 f"pred_away_pts, pred_total, home_score, away_score FROM league_predictions WHERE league IN "
                 f"({','.join('?' * len(leagues))}) AND settled_at IS NOT NULL AND home_score IS NOT NULL AND "
                 f"away_score IS NOT NULL AND draw_prob IS NOT NULL ORDER BY prediction_id", tuple(leagues),
                 path=db_path)
    if p.empty:
        return pd.DataFrame(columns=["game_id", "game_date", "sport", "model_version", "pick_prob", "pick_won",
                                     "p_home", "p_draw", "p_away", "outcome"])
    p = p.drop_duplicates(["league", "game_id"], keep="first")
    ph, pdr = p["home_win_prob"].astype(float), p["draw_prob"].astype(float)
    pa = (1 - ph - pdr).clip(lower=0)
    outcome = np.where(p["home_score"] > p["away_score"], 0, np.where(p["home_score"] == p["away_score"], 1, 2))
    probs = np.column_stack([ph, pdr, pa])
    pick = probs.argmax(axis=1)
    return pd.DataFrame({
        "game_id": p["game_id"], "league": p["league"], "game_date": pd.to_datetime(p["game_date"]),
        "sport": "Football", "model_version": p["model_version"], "p_home": ph, "p_draw": pdr, "p_away": pa,
        "outcome": outcome, "pick_prob": probs.max(axis=1), "pick_won": (pick == outcome).astype(int),
        "pred_home": p["pred_home_pts"], "pred_away": p["pred_away_pts"], "pred_total": p["pred_total"],
        "act_home": p["home_score"], "act_away": p["away_score"]}).reset_index(drop=True)


def probability_scores(df: pd.DataFrame) -> dict:
    """Accuracy, Brier and log loss on settled rows. NBA: two-way home-win chance. Football: three-way (the Brier
    score is summed over home / draw / away, so it is not on the same scale as the NBA figure)."""
    if df is None or df.empty:
        return {"n": 0, "accuracy": None, "brier": None, "log_loss": None}
    if "outcome" in df and df["outcome"].notna().all() and "p_draw" in df and df["p_draw"].notna().all():
        P = np.clip(df[["p_home", "p_draw", "p_away"]].to_numpy(float), EPS, 1)
        Y = np.eye(3)[df["outcome"].astype(int).to_numpy()]
        brier = float(np.mean(np.sum((P - Y) ** 2, axis=1)))
        ll = float(-np.mean(np.log(np.sum(P * Y, axis=1))))
    else:
        p = np.clip(df["p_home"].to_numpy(float), EPS, 1 - EPS)
        y = df["home_won"].to_numpy(float)
        brier = float(np.mean((p - y) ** 2))
        ll = float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))
    return {"n": int(len(df)), "accuracy": float(df["pick_won"].mean()), "brier": brier, "log_loss": ll}


def calibration_table(df: pd.DataFrame, bins=(0.0, 0.4, 0.5, 0.55, 0.6, 0.65, 0.7, 0.75, 0.8, 1.0001)
                      ) -> pd.DataFrame:
    """Stated chance of the model's pick against the share that won, per band, with sample sizes."""
    cols = ["bucket", "n", "avg_prob", "hit_rate", "gap"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    b = pd.cut(df["pick_prob"], bins=list(bins), right=False)
    g = df.groupby(b, observed=True).agg(n=("pick_won", "size"), avg_prob=("pick_prob", "mean"),
                                         hit_rate=("pick_won", "mean")).reset_index()
    g["bucket"] = [f"{iv.left:.0%}-{min(iv.right, 1):.0%}" for iv in g["pick_prob"]]
    g["gap"] = g["hit_rate"] - g["avg_prob"]
    return g[cols]


def score_errors(df: pd.DataFrame) -> dict:
    """Score prediction error on settled games: mean absolute error of each side, the total and the margin, and
    the bias (predicted minus actual) of the total."""
    if df is None or df.empty or "pred_home" not in df:
        return {"n": 0}
    d = df.dropna(subset=["pred_home", "pred_away", "act_home", "act_away"])
    if d.empty:
        return {"n": 0}
    ph, pa = d["pred_home"].astype(float), d["pred_away"].astype(float)
    ah, aa = d["act_home"].astype(float), d["act_away"].astype(float)
    return {"n": int(len(d)), "mae_home": float((ph - ah).abs().mean()), "mae_away": float((pa - aa).abs().mean()),
            "mae_total": float(((ph + pa) - (ah + aa)).abs().mean()),
            "mae_margin": float(((ph - pa) - (ah - aa)).abs().mean()),
            "bias_total": float(((ph + pa) - (ah + aa)).mean())}


def drift(df: pd.DataFrame, freq: str = "W-SUN", recent_days: int = 14, now=None) -> dict:
    """Weekly accuracy, Brier score and average stated chance, and the last ``recent_days`` against everything
    before. A change is only reported as drift when both windows hold at least 30 games."""
    cols = ["week", "n", "accuracy", "avg_stated", "brier"]
    if df is None or df.empty:
        return {"weekly": pd.DataFrame(columns=cols), "recent": None, "earlier": None, "verdict": "no settled games"}
    d = df.copy()
    d["sq"] = _row_brier(d)
    d["week"] = d["game_date"].dt.to_period(freq).dt.start_time
    w = d.groupby("week").agg(n=("pick_won", "size"), accuracy=("pick_won", "mean"), avg_stated=("pick_prob", "mean"),
                              brier=("sq", "mean")).reset_index()
    cut = pd.Timestamp(et_day(now)) - pd.Timedelta(days=recent_days)
    rec, ear = d[d["game_date"] >= cut], d[d["game_date"] < cut]

    def block(x):
        return None if x.empty else {"n": int(len(x)), "accuracy": float(x["pick_won"].mean()),
                                     "brier": float(x["sq"].mean()), "avg_stated": float(x["pick_prob"].mean())}
    r, e = block(rec), block(ear)
    if not r or not e or r["n"] < 30 or e["n"] < 30:
        verdict = "too few games to judge drift"
    else:
        diff = r["brier"] - e["brier"]
        verdict = ("recent games scored worse (higher Brier)" if diff > 0.02 else
                   "recent games scored better (lower Brier)" if diff < -0.02 else "no clear change")
    return {"weekly": w[cols], "recent": r, "earlier": e, "verdict": verdict}


def _row_brier(d: pd.DataFrame) -> pd.Series:
    if "p_draw" in d and d["p_draw"].notna().all() and "outcome" in d:
        P = d[["p_home", "p_draw", "p_away"]].to_numpy(float)
        Y = np.eye(3)[d["outcome"].astype(int).to_numpy()]
        return pd.Series(np.sum((P - Y) ** 2, axis=1), index=d.index)
    return (d["p_home"].astype(float) - d["home_won"].astype(float)) ** 2


# ================================================================== market intelligence helpers

def latest_odds(db_path: Path | None = None, game_ids: list[str] | None = None) -> pd.DataFrame:
    """Latest stored pre-game NBA quote per game, bookmaker, market and selection with its implied chance and
    capture time."""
    q = ("SELECT q.game_id, q.bookmaker, q.market_key, q.selection, q.line, q.decimal_odds, q.implied_probability, "
         "q.captured_at_utc FROM market_quotes q JOIN (SELECT game_id, bookmaker, market_key, selection, "
         "MAX(captured_at_utc) t FROM market_quotes GROUP BY 1,2,3,4) m ON q.game_id=m.game_id AND "
         "q.bookmaker=m.bookmaker AND q.market_key=m.market_key AND q.selection=m.selection AND "
         "q.captured_at_utc=m.t")
    d = read_sql(q, path=db_path)
    if game_ids is not None:
        d = d[d["game_id"].isin(game_ids)]
    return d.drop_duplicates(["game_id", "bookmaker", "market_key", "selection"]).reset_index(drop=True)


def nba_market_home(db_path: Path | None, game_ids: list[str]) -> dict:
    """Median over bookmakers of the margin-free home-win chance from each bookmaker's latest stored moneyline."""
    if not game_ids:
        return {}
    q = latest_odds(db_path, game_ids)
    q = q[q["market_key"] == "moneyline"]
    if q.empty:
        return {}
    w = q.pivot_table(index=["game_id", "bookmaker"], columns="selection", values="decimal_odds", aggfunc="last")
    if not {"home", "away"} <= set(w.columns):
        return {}
    w = w.dropna(subset=["home", "away"])
    w = w[(w["home"] > 1) & (w["away"] > 1)]
    fair = (1 / w["home"]) / (1 / w["home"] + 1 / w["away"])
    return fair.groupby(level=0).median().to_dict()


def board_summary(rows: pd.DataFrame) -> dict:
    """Counts behind the Market Intelligence headline, from the value board rows."""
    if rows is None or rows.empty:
        return {"selections": 0, "priced": 0, "value": 0, "noise": 0, "no_edge": 0, "blocked": 0,
                "median_age_min": None, "newest_odds_utc": None}
    st = rows["status"].value_counts()
    priced = rows[rows["odds"].notna()]
    return {"selections": int(len(rows)), "priced": int(len(priced)), "value": int(st.get("value", 0)),
            "noise": int(st.get("edge within noise", 0)), "no_edge": int(st.get("no edge", 0)),
            "blocked": int(st.get("blocked", 0)),
            "median_age_min": float(priced["odds_age_minutes"].median()) if len(priced) else None,
            "newest_odds_utc": str(priced["odds_time_utc"].max()) if len(priced) else None}


# ================================================================== performance

def period_table(df: pd.DataFrame, period: str) -> pd.DataFrame:
    """Settled picks by day / week / month: games, accuracy, average stated chance. ``df`` from ``settled_nba`` or
    ``settled_football``."""
    cols = ["period", "sport", "games", "accuracy", "avg_stated"]
    if df is None or df.empty:
        return pd.DataFrame(columns=cols)
    freq = {"daily": "D", "weekly": "W-SUN", "monthly": "M"}.get(period)
    d = df.copy()
    d["period"] = "all-time" if freq is None else d["game_date"].dt.to_period(freq).astype(str)
    g = d.groupby(["period", "sport"]).agg(games=("pick_won", "size"), accuracy=("pick_won", "mean"),
                                          avg_stated=("pick_prob", "mean")).reset_index()
    return g.sort_values(["period", "sport"], ascending=[False, True])[cols].reset_index(drop=True)


def drawdown_series(units: pd.Series) -> pd.DataFrame:
    """Cumulative units and the drawdown from the running peak (both in units), selection by selection."""
    u = pd.Series(units, dtype=float).fillna(0).reset_index(drop=True)
    cum = u.cumsum()
    peak = cum.cummax().clip(lower=0)
    return pd.DataFrame({"n": np.arange(1, len(u) + 1), "cumulative": cum, "drawdown": cum - peak})


def sport_comparison(nba: pd.DataFrame, football: pd.DataFrame, strategies: pd.DataFrame | None = None
                     ) -> pd.DataFrame:
    """NBA against football on settled picks, with the backtest's flat-stake simulation (hypothetical) of the
    model's raw expected-value picks at stored prices beside it."""
    rows = []
    for sport, df in (("NBA", nba), ("Football", football)):
        s = probability_scores(df)
        sv = stated_vs_won(df)
        row = {"sport": sport, "settled": s["n"], "accuracy": s["accuracy"], "avg_stated": sv["stated"],
               "brier": s["brier"], "log_loss": s["log_loss"], "sim_bets": None, "sim_units": None, "sim_roi": None}
        if strategies is not None and len(strategies):
            m = strategies[(strategies["strategy"] == "model_ev_raw")
                           & (strategies["sport"] == sport.lower())]
            if len(m):
                row.update(sim_bets=int(m["settled"].sum()), sim_units=float(m["units"].sum()),
                           sim_roi=float(m["units"].sum() / m["settled"].sum()) if m["settled"].sum() else None)
        rows.append(row)
    return pd.DataFrame(rows)


# ================================================================== data health

def stale_fixtures(db_path: Path | None = None, now=None, hours: float = RESULT_OVERDUE_HOURS) -> pd.DataFrame:
    """Games whose start time passed more than ``hours`` ago and that still have no final result stored."""
    now = _now(now)
    cut = (now - pd.Timedelta(hours=hours)).strftime("%Y-%m-%dT%H:%M:%SZ")
    since = (now - pd.Timedelta(days=14)).date().isoformat()
    nba = read_sql("SELECT 'NBA' AS sport, 'NBA' AS competition, game_id, tipoff_utc, away_team || ' @ ' || "
                   "home_team AS match, status FROM fixtures WHERE game_date >= ? AND tipoff_utc < ? AND "
                   "COALESCE(status,'') NOT IN ('final','postponed','cancelled')", (since, cut), path=db_path)
    leagues = soccer_leagues()
    fb = read_sql(f"SELECT 'Football' AS sport, league AS competition, game_id, tipoff_utc, home_name || ' v ' || "
                  f"away_name AS match, status FROM league_games WHERE league IN ({','.join('?' * len(leagues))}) "
                  f"AND game_date >= ? AND tipoff_utc < ? AND COALESCE(status,'') NOT IN "
                  f"('final','final_et','postponed','cancelled')", (*leagues, since, cut), path=db_path)
    fb["competition"] = fb["competition"].map(league_label)
    out = pd.concat([x for x in (nba, fb) if len(x)], ignore_index=True) if len(nba) or len(fb) else \
        pd.DataFrame(columns=["sport", "competition", "game_id", "tipoff_utc", "match", "status"])
    if len(out):
        out["hours_since_start"] = ((now - _utc(out["tipoff_utc"])).dt.total_seconds() / 3600).round(1)
    return out.sort_values("tipoff_utc").reset_index(drop=True) if len(out) else out


def settlement_status(db_path: Path | None = None, now=None, hours: float = RESULT_OVERDUE_HOURS) -> pd.DataFrame:
    """Stored predictions by state: settled, waiting (game not over yet) and overdue (started more than ``hours``
    ago, still not settled)."""
    now = _now(now)
    leagues = soccer_leagues()
    nba = read_sql("SELECT game_id, tipoff_utc, settled_at FROM predictions WHERE game_id IS NOT NULL", path=db_path)
    fb = read_sql(f"SELECT game_id, tipoff_utc, settled_at FROM league_predictions WHERE league IN "
                  f"({','.join('?' * len(leagues))})", tuple(leagues), path=db_path)
    rows = []
    for sport, d in (("NBA", nba), ("Football", fb)):
        if d.empty:
            rows.append({"sport": sport, "predictions": 0, "settled": 0, "waiting": 0, "overdue": 0})
            continue
        d = d.drop_duplicates("game_id", keep="last")
        t = _utc(d["tipoff_utc"])
        settled = d["settled_at"].notna()
        overdue = ~settled & (t < now - pd.Timedelta(hours=hours))
        rows.append({"sport": sport, "predictions": int(len(d)), "settled": int(settled.sum()),
                     "waiting": int((~settled & ~overdue).sum()), "overdue": int(overdue.sum())})
    return pd.DataFrame(rows)


def missing_information(db_path: Path | None = None, now=None, hours_ahead: float = 36) -> pd.DataFrame:
    """Upcoming games (next ``hours_ahead`` hours) that lack something the predictions use: no stored prediction,
    lineup incomplete, or no stored price."""
    now = _now(now)
    start, end = et_day(now), (now + pd.Timedelta(hours=hours_ahead)).tz_convert(ET).date()
    rows = []
    fx = nba_fixtures(start, end, db_path)
    fx = fx[(fx["status"] == "scheduled") & (fx["start_utc"] > now)
            & (fx["start_utc"] <= now + pd.Timedelta(hours=hours_ahead))] if len(fx) else fx
    preds = nba_predictions(start, end, db_path)
    odds_ids = set(read_sql("SELECT DISTINCT game_id FROM market_quotes WHERE game_id IS NOT NULL",
                            path=db_path)["game_id"])
    pmap = preds.set_index("game_id") if len(preds) else pd.DataFrame()
    for r in fx.to_dict("records"):
        gaps = []
        if not r["has_prediction"]:
            gaps.append("no prediction yet (made about 24 hours before tip-off)")
        elif r["game_id"] in pmap.index and pmap.loc[r["game_id"], "lineup"] in ("incomplete", "unknown"):
            gaps.append("lineup information incomplete")
        if r["game_id"] not in odds_ids:
            gaps.append("no stored price")
        if gaps:
            rows.append({"sport": "NBA", "competition": "NBA", "start_utc": r["start_utc"], "match": r["match"],
                         "missing": "; ".join(gaps)})
    ff = football_fixtures(start, end, db_path)
    ff = ff[(ff["status"] == "scheduled") & (ff["start_utc"] > now)
            & (ff["start_utc"] <= now + pd.Timedelta(hours=hours_ahead))] if len(ff) else ff
    fp = football_predictions(start, end, db_path)
    fmap = fp.set_index("game_id") if len(fp) else pd.DataFrame()
    for r in ff.to_dict("records"):
        gaps = []
        if not r["has_prediction"]:
            gaps.append("no prediction yet")
        elif r["game_id"] in fmap.index and fmap.loc[r["game_id"], "agreement_note"] == "no stored price":
            gaps.append("no stored price")
        if gaps:
            rows.append({"sport": "Football", "competition": r["competition"], "start_utc": r["start_utc"],
                         "match": r["match"], "missing": "; ".join(gaps)})
    return pd.DataFrame(rows, columns=["sport", "competition", "start_utc", "match", "missing"])


def failed_feeds(db_path: Path | None = None, now=None, days: int = 7) -> pd.DataFrame:
    """Pipeline operations and odds refreshes that failed in the last ``days`` days (newest first)."""
    since = (_now(now) - pd.Timedelta(days=days)).strftime("%Y-%m-%dT%H:%M:%SZ")
    ops = read_sql("SELECT started_at_utc AS at_utc, source AS feed, operation, status, error FROM "
                   "pipeline_operations WHERE status IN ('failed','error') AND started_at_utc >= ?", (since,),
                   path=db_path)
    odds = read_sql("SELECT started_at_utc AS at_utc, provider AS feed, 'odds refresh' AS operation, status, error "
                    "FROM odds_refresh_log WHERE status NOT IN ('success','skipped') AND started_at_utc >= ?",
                    (since,), path=db_path)
    out = pd.concat([x for x in (ops, odds) if len(x)], ignore_index=True) if len(ops) or len(odds) else \
        pd.DataFrame(columns=["at_utc", "feed", "operation", "status", "error"])
    return out.sort_values("at_utc", ascending=False).reset_index(drop=True) if len(out) else out


def open_alerts(db_path: Path | None = None) -> pd.DataFrame:
    try:
        return read_sql("SELECT severity, category, subject, message, first_seen_utc, last_seen_utc FROM "
                        "evidence_alerts WHERE status='open' ORDER BY CASE severity WHEN 'critical' THEN 0 "
                        "WHEN 'warning' THEN 1 ELSE 2 END, last_seen_utc DESC", path=db_path)
    except Exception:  # noqa: BLE001
        return pd.DataFrame(columns=["severity", "category", "subject", "message", "first_seen_utc",
                                     "last_seen_utc"])


def ensure_db(db_path: Path | None = None) -> None:
    init_db(db_path)
