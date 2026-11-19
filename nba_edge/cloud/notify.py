"""Phone notifications through ntfy (https://ntfy.sh - free, no account; install the ntfy app and subscribe).

Configured by ``NBA_EDGE_NTFY_TOPIC`` (a long random topic name - anyone who knows it can read the messages)
and optionally ``NBA_EDGE_NTFY_SERVER`` (default https://ntfy.sh). Without a topic nothing is sent.
Notification failures never fail a pipeline job.

Messages: new predictions after the daily run, yesterday's settled record after the daily report, and an
urgent alert when a job fails.
"""

from __future__ import annotations

import os
from datetime import datetime, timedelta
from zoneinfo import ZoneInfo

import requests

from nba_edge.db import read_sql

ET = ZoneInfo("America/New_York")


def configured() -> bool:
    return bool(os.environ.get("NBA_EDGE_NTFY_TOPIC", "").strip())


def send(title: str, message: str, priority: str = "default", tags: str = "basketball") -> bool:
    topic = os.environ.get("NBA_EDGE_NTFY_TOPIC", "").strip()
    if not topic:
        return False
    server = os.environ.get("NBA_EDGE_NTFY_SERVER", "https://ntfy.sh").rstrip("/")
    try:
        r = requests.post(f"{server}/{topic}", data=message.encode("utf-8"), timeout=15,
                          headers={"Title": title.encode("utf-8"), "Priority": priority, "Tags": f"agent,{tags}",
                                   "Markdown": "yes"})
        return r.status_code < 300
    except requests.RequestException:
        return False


def predictions_message(since_iso: str, db_path=None, game_date: str | None = None) -> tuple[str, str] | None:
    sql = ("SELECT prediction_id, game_id, game_date, tipoff_utc, home_team, away_team, home_win_prob, "
           "pred_total, pred_margin, confidence FROM predictions WHERE created_at >= ?")
    params: tuple = (since_iso,)
    if game_date:
        sql, params = sql + " AND game_date = ?", params + (game_date,)
    p = read_sql(sql + " ORDER BY tipoff_utc", params, path=db_path)
    if p.empty:
        return None
    totals = {}
    try:
        from nba_edge.markets.lines import lines_vs_model
        lv = lines_vs_model(db_path)
        if not lv.empty:
            t = lv[(lv["market"] == "total") & lv["prediction_id"].isin(p["prediction_id"])]
            totals = {r.prediction_id: r for r in t.itertuples()}
    except Exception:  # lines are optional context
        totals = {}
    lines = []
    for r in p.itertuples():
        pick, prob = (r.home_team, r.home_win_prob) if r.home_win_prob >= 0.5 else (r.away_team, 1 - r.home_win_prob)
        tip = ""
        if r.tipoff_utc:
            t_et = datetime.fromisoformat(str(r.tipoff_utc).replace("Z", "+00:00")).astimezone(ET)
            tip = t_et.strftime("%I:%M %p").lstrip("0") + " ET"
        line = f"**{r.away_team} @ {r.home_team}** {tip} - {pick} {prob:.0%}"
        if r.pred_total == r.pred_total and r.pred_total is not None:
            line += f", total {r.pred_total:.0f}"
            t = totals.get(r.prediction_id)
            if t is not None:
                line += f" (O/U {t.line:g}: {t.model_lean} {t.lean_prob:.0%})"
        lines.append(line)
    day = p["game_date"].iloc[0]
    return f"NBA EDGE: {len(p)} prediction(s) for {day}", "\n".join(lines) + "\n\n_Informational only._"


def results_message(db_path=None, today=None) -> tuple[str, str] | None:
    day = (today or datetime.now(ET).date()) - timedelta(days=1)
    p = read_sql("SELECT home_team, away_team, home_win_prob, actual_home_pts, actual_away_pts, correct "
                 "FROM predictions WHERE game_date = ? AND settled_at IS NOT NULL", (f"{day:%Y-%m-%d}",),
                 path=db_path)
    p = p.dropna(subset=["correct"])
    if p.empty:
        return None
    hits = int(p["correct"].sum())
    rows = [f"{'✅' if c else '❌'} {a} {ap:.0f} @ {h} {hp:.0f}" for a, h, ap, hp, c in
            zip(p["away_team"], p["home_team"], p["actual_away_pts"], p["actual_home_pts"], p["correct"])]
    body = "\n".join(rows)
    record = running_record_line(db_path)
    if record:
        body += "\n\n" + record
    return f"NBA EDGE: {hits}/{len(p)} correct on {day:%b %d}", body


def running_record_line(db_path=None) -> str | None:
    """All-time simulated moneyline record of the model's picks (flat 1 unit at the best decision-time price)
    and closing-line value. None when there is nothing to report or the computation fails."""
    try:
        from nba_edge.markets.bankroll import run
        s = run(db_path)["summary"]
    except Exception:  # noqa: BLE001 - context only; never block the results message
        return None
    parts = []
    if s["placed"]:
        parts.append(f"{s['wins']}-{s['losses']}, {s['profit']:+.2f}u, ROI {s['roi_pct']:+.1f}%")
    if s["clv_bets"]:
        beat = round(s["beat_close_rate"] * s["clv_bets"])
        parts.append(f"beat the close {beat}/{s['clv_bets']} (avg CLV {s['avg_clv_price_pct']:+.2f}%)")
    return ("_Moneyline picks to date (flat stakes): " + "; ".join(parts) + "._") if parts else None


def failure_message(job: str, codes: dict, error: str | None = None) -> tuple[str, str]:
    detail = error or ", ".join(f"{k}: exit {v}" for k, v in codes.items())
    run = os.environ.get("GITHUB_SERVER_URL", "") + "/" + os.environ.get("GITHUB_REPOSITORY", "") + \
        "/actions/runs/" + os.environ.get("GITHUB_RUN_ID", "") if os.environ.get("GITHUB_RUN_ID") else ""
    return f"NBA EDGE: {job} job failed", detail + (f"\n\n{run}" if run else "")
