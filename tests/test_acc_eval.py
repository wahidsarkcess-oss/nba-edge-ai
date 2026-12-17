"""Accumulator evaluation (upgrade part 5): read-only tracking of saved accumulators and replays of past days."""

import numpy as np
import pandas as pd
import pytest

from nba_edge import acc_eval as E


def test_max_drawdown_and_profit_rules():
    assert E.max_drawdown([]) == 0
    assert E.max_drawdown([1, -1, -1, 2, -3]) == pytest.approx(3)
    assert E.slip_profit("won", 3.0) == pytest.approx(2.0)
    assert E.slip_profit("lost", 3.0) == -1.0
    assert E.slip_profit("lost", None) is None                     # no price: no return is invented
    assert E.slip_profit("pending", 3.0) is None
    assert E.slip_profit("won", 3.0, [{"status": "won"}, {"status": "void"}]) is None


def _slip(i, status, legs, prob, price=None, created="2030-01-0{}T00:00:00Z"):
    return {"id": str(i), "name": f"s{i}", "created_at": created.format(i), "status": status, "prob": prob,
            "price": price, "legs": [{"status": s, "prob": p} for s, p in legs]}


def test_saved_accumulator_summary():
    graded = [_slip(1, "won", [("won", 0.9), ("won", 0.8)], 0.72, 1.6),
              _slip(2, "lost", [("won", 0.9), ("lost", 0.7)], 0.63, 1.8),
              _slip(3, "won", [("won", 0.95)], 0.95),
              _slip(4, "pending", [("pending", 0.9)], 0.9)]
    df = E.evaluate_slips(graded)
    s = E.summarize(df, graded)
    assert (s["won"], s["lost"], s["pending"], s["settled"]) == (2, 1, 1, 3)
    assert s["legs_won"] == 4 and s["legs_settled"] == 5 and s["leg_accuracy"] == pytest.approx(0.8)
    assert s["avg_settled_leg_prob"] == pytest.approx(np.mean([0.9, 0.8, 0.9, 0.7, 0.95]))
    assert s["hit_rate"] == pytest.approx(2 / 3) and s["avg_combined_prob"] == pytest.approx((0.72 + 0.63 + 0.95) / 3)
    assert s["priced"] == 2 and s["units"] == pytest.approx(0.6 - 1) and s["max_drawdown"] == pytest.approx(1.0)
    assert df.loc[0, "ev"] == pytest.approx(0.72 * 1.6 - 1)
    assert df.loc[0, "correlation_adjustment"] == pytest.approx(1.0)


def test_removed_accumulators_are_left_out(db_path):
    slips = [{"id": "a", "name": "a", "created_at": "2030-01-01T00:00:00Z", "prob": 0.5, "legs": []},
             {"id": "b", "name": "b", "created_at": "2030-01-01T00:00:00Z", "prob": 0.5, "legs": [], "deleted": True}]
    df, _ = E.saved_accumulators(slips, db_path)
    assert df["id"].tolist() == ["a"]


def _day(day, rows):
    t = pd.Timestamp(day, tz="UTC") + pd.Timedelta(hours=20)
    return [{"key": k, "match_key": k.rsplit(":", 1)[0], "sport": s, "competition": "x", "match": k, "t": t,
             "market": k, "side": "o25" if s == "Soccer" else "pick", "prob": p, "price": pr,
             "source": "goals screener" if s == "Soccer" else "model",
             "status": st, "day": pd.Timestamp(day).date()} for k, s, p, pr, st in rows]


def test_build_day_rules():
    g = pd.DataFrame(_day("2030-01-01", [("epl:1:o25", "Soccer", 0.95, None, "won"),
                                         ("epl:1:u35", "Soccer", 0.90, None, "won"),
                                         ("epl:2:o25", "Soccer", 0.85, 1.3, "lost"),
                                         ("nba:3:pick", "NBA", 0.75, 1.5, "won"),
                                         ("epl:4:o25", "Soccer", 0.65, 1.6, "won")]))
    acc = E.build_day(g, 2, 0.70)
    assert acc["key"].tolist() == ["epl:1:o25", "epl:2:o25"]                 # one leg per match, strongest first
    assert E.build_day(g, 2, 0.70, mixed=True)["key"].tolist() == ["nba:3:pick", "epl:1:o25"]
    assert E.build_day(g, 2, 0.70, priced_only=True)["key"].tolist() == ["epl:2:o25", "nba:3:pick"]
    assert E.build_day(g, 4, 0.70) is None


def test_replay_and_record_adjusted_chance():
    legs = pd.DataFrame(_day("2030-01-02", [("epl:1:o25", "Soccer", 0.9, 1.2, "won"),
                                            ("epl:2:o25", "Soccer", 0.8, 1.4, "won")])
                        + _day("2030-01-03", [("epl:5:o25", "Soccer", 0.9, 1.2, "won"),
                                              ("epl:6:o25", "Soccer", 0.8, 1.4, "lost")]))
    cal = pd.DataFrame({"sport": "Soccer goals", "kind": "o25", "p": [0.9] * 40, "y": [1.0] * 20 + [0.0] * 20,
                        "game_date": "2030-01-01"})
    r = E.replay(legs, 2, 0.7, cal_rows=cal)
    assert r["status"].tolist() == ["won", "lost"]
    assert r["price"].iloc[0] == pytest.approx(1.68) and r["profit"].tolist() == pytest.approx([0.68, -1.0])
    p9 = (20 + 20 * 0.9) / 60
    assert r["record_prob"].iloc[0] == pytest.approx(p9 * 0.8)     # 0.8 legs have no record near them
    t = E.replay_table(legs, n_list=(2,), thresholds=(0.7,), mixed_options=(False,), cal_rows=cal)
    assert t.loc[0, "settled"] == 2 and t.loc[0, "legs_per_slip"] == 2 and "brier_record" in t
