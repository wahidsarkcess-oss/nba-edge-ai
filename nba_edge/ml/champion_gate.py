"""Champion / challenger decisions for the live NBA win model (part 2 of the engine review).

The live model (the champion) stays active until a challenger passes every check below **on identical settled
games** (the side-by-side record in ``shadow_predictions`` next to the live ``predictions``). Each review is
written to ``model_decisions`` with its reasons, whatever the outcome. Nothing here promotes by itself:
``promote`` is a manual step that refuses unless the newest review of that challenger passed, and a forced
promotion has to record why.

Checks (fixed before any review was run):
  * at least ``min_games`` paired games (200, the research log's minimum);
  * log loss better, with a paired bootstrap probability of at least 0.95;
  * Brier score not worse;
  * calibration error (ECE) not worse than the champion's by more than 0.01;
  * no single month worse by more than 0.02 log loss (a challenger that wins on average but fails in one
    stretch is not trusted);
  * accuracy is reported but **never** decides: a challenger that only picks more winners does not pass.

The market models (moneyline / spread / totals) keep their own gates in ``nba_edge.ml.promotion``; this module
covers the legacy deployment pointer that the daily NBA predictions use.
"""

from __future__ import annotations

import json
import sys
from dataclasses import asdict, dataclass
from datetime import UTC, datetime
from pathlib import Path

import numpy as np
import pandas as pd

from nba_edge.db.connection import get_connection, init_db, read_sql
from nba_edge.experiments import code_version, paired_bootstrap, prob_metrics
from nba_edge.ml.reliability import ece

DECISIONS = ("passed", "rejected", "too_few_games", "promoted", "promotion_refused")


@dataclass(frozen=True)
class GateCriteria:
    min_games: int = 200
    min_prob_better: float = 0.95          # paired bootstrap P(log loss lower)
    max_brier_regression: float = 0.0
    ece_tolerance: float = 0.01
    max_period_regression: float = 0.02    # log loss, any single calendar month
    min_period_games: int = 30             # months with fewer games are reported, not judged

    def to_dict(self) -> dict:
        return asdict(self)


def _ll(y: np.ndarray, p: np.ndarray) -> np.ndarray:
    p = np.clip(p, 1e-6, 1 - 1e-6)
    return -(y * np.log(p) + (1 - y) * np.log(1 - p))


def evaluate(df: pd.DataFrame, criteria: GateCriteria | None = None, n_boot: int = 2000, seed: int = 0) -> dict:
    """``df``: one row per settled game with home_win, p_champion, p_challenger and game_date (identical games
    for both by construction). Returns the decision, every check and the reasons."""
    c = criteria or GateCriteria()
    cols = ["home_win", "p_champion", "p_challenger"]
    d = df.dropna(subset=cols) if set(cols).issubset(df.columns) else df.iloc[0:0]
    n = int(len(d))
    out = {"games": n, "criteria": c.to_dict()}
    if n < c.min_games:
        out.update(decision="too_few_games", passed=False, checks={"enough_games": False},
                   reasons=[f"{n} paired games; at least {c.min_games} are needed before any judgement."])
        if n:
            y = d["home_win"].to_numpy(float)
            out["metrics"] = {"champion": prob_metrics(y, d["p_champion"]),
                              "challenger": prob_metrics(y, d["p_challenger"])}
        return out
    y = d["home_win"].to_numpy(float)
    pc, pn = d["p_champion"].to_numpy(float), d["p_challenger"].to_numpy(float)
    comp = paired_bootstrap(y, pn, pc, n_boot=n_boot, seed=seed)
    m_old, m_new = prob_metrics(y, pc), prob_metrics(y, pn)
    e_old, e_new = ece(y, pc), ece(y, pn)
    month = pd.to_datetime(d["game_date"]).dt.strftime("%Y-%m").to_numpy()
    diff = _ll(y, pn) - _ll(y, pc)
    periods = {}
    for mth in sorted(set(month)):
        k = month == mth
        periods[mth] = {"games": int(k.sum()), "log_loss_diff": float(diff[k].mean())}
    judged = [v for v in periods.values() if v["games"] >= c.min_period_games]
    worst = max((v["log_loss_diff"] for v in judged), default=0.0)
    checks = {
        "enough_games": True,
        "log_loss_better": comp["log_loss"]["diff"] < 0 and comp["log_loss"]["p_new_better"] >= c.min_prob_better,
        "brier_not_worse": comp["brier"]["diff"] <= c.max_brier_regression,
        "calibration_ok": e_new <= e_old + c.ece_tolerance,
        "no_period_regression": worst <= c.max_period_regression,
    }
    reasons = []
    labels = {
        "log_loss_better": (f"log loss {comp['log_loss']['diff']:+.4f}, chance it is really better "
                            f"{comp['log_loss']['p_new_better']:.0%} (needs {c.min_prob_better:.0%})"),
        "brier_not_worse": f"Brier score {comp['brier']['diff']:+.4f}",
        "calibration_ok": f"calibration error {e_new:.3f} vs {e_old:.3f}",
        "no_period_regression": f"worst month log loss {worst:+.4f} (limit {c.max_period_regression:+.3f})",
    }
    for k, ok in checks.items():
        if k in labels:
            reasons.append(("passed: " if ok else "failed: ") + labels[k])
    passed = all(checks.values())
    if not passed and m_new["accuracy"] > m_old["accuracy"]:
        reasons.append(f"accuracy {m_new['accuracy']:.1%} vs {m_old['accuracy']:.1%} is higher, but accuracy "
                       "alone never promotes a model")
    out.update(decision="passed" if passed else "rejected", passed=passed, checks=checks, reasons=reasons,
               metrics={"champion": {**m_old, "ece": e_old}, "challenger": {**m_new, "ece": e_new}},
               comparison=comp, periods=periods)
    return out


def _now() -> str:
    return datetime.now(UTC).isoformat(timespec="seconds")


def record_decision(result: dict, champion: str | None, challenger: str, sport: str = "nba",
                    market: str = "moneyline", decision: str | None = None, refers_to: int | None = None,
                    db_path: Path | None = None) -> int:
    decision = decision or result["decision"]
    if decision not in DECISIONS:
        raise ValueError(f"unknown decision {decision}")
    init_db(db_path)
    metrics = {k: result.get(k) for k in ("metrics", "comparison", "periods", "criteria", "checks") if k in result}
    with get_connection(db_path) as conn:
        cur = conn.execute(
            "INSERT INTO model_decisions(decided_at, sport, market, champion, challenger, games, decision, "
            "reasons_json, metrics_json, code_version, refers_to) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
            (_now(), sport, market, champion, challenger, int(result.get("games", 0)), decision,
             json.dumps(result.get("reasons", [])), json.dumps(metrics, default=float), code_version(), refers_to))
        return int(cur.lastrowid)


def decisions(db_path: Path | None = None, challenger: str | None = None) -> pd.DataFrame:
    init_db(db_path)
    q, params = "SELECT * FROM model_decisions", ()
    if challenger:
        q, params = q + " WHERE challenger = ?", (challenger,)
    return read_sql(q + " ORDER BY decision_id", params, path=db_path)


def review(db_path: Path | None = None, version: str | None = None, criteria: GateCriteria | None = None,
           record: bool = True) -> dict:
    """Judge the side-by-side challenger on its paired games and (by default) record the decision."""
    from nba_edge import shadow
    version = version or shadow.challenger_version()
    if not version:
        return {"decision": "too_few_games", "passed": False, "games": 0, "reasons": ["No challenger is set."]}
    d = shadow.paired_games(db_path, version)
    res = evaluate(d, criteria)
    res["challenger"] = version
    res["champion"] = ", ".join(sorted(d["champion"].dropna().unique())) if len(d) else None
    if record:
        res["decision_id"] = record_decision(res, res["champion"], version, db_path=db_path)
    return res


def promote(version: str, reason: str, force_reason: str | None = None, db_path: Path | None = None,
            activate=None) -> dict:
    """Make ``version`` the live model. Manual only. Refuses unless the newest recorded review of this
    challenger passed; ``force_reason`` overrides that and is written down. Every attempt is recorded."""
    if not reason or not reason.strip():
        raise ValueError("A promotion needs a written reason.")
    hist = decisions(db_path, challenger=version)
    reviews = hist[hist["decision"].isin(["passed", "rejected", "too_few_games"])]
    last = reviews.iloc[-1] if len(reviews) else None
    ok = last is not None and last["decision"] == "passed"
    base = {"games": int(last["games"]) if last is not None else 0}
    if not ok and not (force_reason and force_reason.strip()):
        why = "no recorded review" if last is None else f"newest review was '{last['decision']}'"
        res = {**base, "reasons": [f"refused: {why}; the live model stays active.", reason]}
        rid = record_decision(res, None, version, decision="promotion_refused",
                              refers_to=int(last["decision_id"]) if last is not None else None, db_path=db_path)
        return {"promoted": False, "decision_id": rid, "reasons": res["reasons"]}
    if activate is None:
        from nba_edge.ml import registry
        activate = registry.set_active
    activate(version)
    reasons = [reason] + ([f"forced without a passed review: {force_reason}"] if not ok else [])
    rid = record_decision({**base, "reasons": reasons}, None, version, decision="promoted",
                          refers_to=int(last["decision_id"]) if last is not None else None, db_path=db_path)
    return {"promoted": True, "decision_id": rid, "reasons": reasons}


def main(argv: list[str] | None = None) -> int:
    argv = list(sys.argv[1:] if argv is None else argv)
    if argv[:1] == ["review"]:
        res = review(record="--no-record" not in argv)
        print(json.dumps({k: res.get(k) for k in ("challenger", "champion", "games", "decision", "reasons",
                                                   "decision_id")}, indent=2, default=str))
    elif argv[:1] == ["history"]:
        print(decisions().to_string(index=False))
    else:
        print("usage: python -m nba_edge.ml.champion_gate {review [--no-record]|history}\n"
              "promotion is done in code with promote(version, reason) after a passed review", file=sys.stderr)
        return 2
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
