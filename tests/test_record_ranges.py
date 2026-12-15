"""Confidence ranges on the value-bet record: win rate, ROI and CLV, with a plain verdict."""

from __future__ import annotations

import pandas as pd
import pytest

from nba_edge import edge_today as et
from nba_edge import record_ranges as R
from nba_edge.markets import sharp
from nba_edge.performance import summarize, units


def test_wilson_matches_known_values_and_handles_edges():
    lo, hi = R.wilson(6, 10)
    assert lo == pytest.approx(0.3127, abs=1e-3) and hi == pytest.approx(0.8318, abs=1e-3)
    assert R.wilson(0, 10)[0] == 0.0 and R.wilson(10, 10)[1] == 1.0
    assert R.wilson(0, 0) is None


def test_small_records_cant_tell_and_large_ones_can():
    # 12 wins from 20 at even money: +20 % ROI, but luck easily does that
    small = [1.0] * 12 + [-1.0] * 8
    rng = R.roi_range(small)
    assert rng[0] < 0 < rng[1] and R.verdict(rng, 20) == "can't tell yet"
    assert R.bets_to_tell(small) > 20
    # the same rate over 2,000 bets is clear
    big = small * 100
    assert R.verdict(R.roi_range(big), len(big)) == "likely profitable"
    assert R.verdict(R.roi_range([-x for x in big]), len(big)) == "likely losing"


def test_too_few_bets_and_blanks():
    assert R.roi_range([1.0, -1.0, 0.5]) is None
    assert R.verdict(None, 3) == "too few bets (3 of 10)"
    assert R.mean_range([0.01, None, float("nan")] + [0.02] * 5) is None
    assert R.fmt(None) == "-" and R.fmt((-0.05, 0.1)) == "-5.0% to +10.0%"
    assert R.fmt((0.3, 0.8), signed=False) == "30.0% to 80.0%"
    u = [float("nan")] + [-1.0, 1.0] * 6
    assert R.roi_range(u) is not None and R.bets_to_tell(u) is None   # mean of zero: no estimate


def test_ranges_are_stable_between_loads():
    u = [0.9, -1.0, 0.8, -1.0, 1.1] * 10
    assert R.roi_range(u) == R.roi_range(u)


def test_roi_line_is_plain():
    assert "can't be judged yet" in R.roi_line([1.0, -1.0])
    line = R.roi_line([1.0] * 12 + [-1.0] * 8)
    assert line.startswith("Return range (95%):") and "can't tell yet" in line and "bets to tell" in line


def _rows(n_win, n_loss, market="moneyline", clv=0.01):
    return [{"source": "v2", "tier": "HIGH", "active_for_market": True, "market": market, "status": "settled",
             "result": r, "units": 0.9 if r == "win" else -1.0, "staked": 1.0, "clv": clv, "sharp_clv": clv}
            for r in ["win"] * n_win + ["loss"] * n_loss]


def test_record_table_adds_ranges_and_keeps_old_columns():
    t = et.record_table(pd.DataFrame(_rows(7, 5) + _rows(2, 1, "total"))).set_index("Market")
    assert {"Units", "CLV vs Pinnacle", "ROI range (95%)", "Verdict", "CLV vs Pinnacle range"} <= set(t.columns)
    assert " to " in t.loc["Moneyline", "ROI range (95%)"] and t.loc["Moneyline", "Verdict"] == "can't tell yet"
    assert t.loc["Total", "ROI range (95%)"] == "-" and t.loc["Total", "Verdict"] == "too few bets (3 of 10)"


def test_summarize_adds_ranges():
    rows = []
    for i in range(12):
        res = "win" if i < 7 else "loss"
        rows.append({"source": "v2", "tier": "X", "market": "moneyline", "status": "settled", "result": res,
                     "decimal_odds": 1.9, "units": units(res, 1.9), "staked": 1.0, "model_prob": 0.6,
                     "clv": 0.01 * (i % 3), "game_date": pd.Timestamp("2026-11-01") + pd.Timedelta(days=i),
                     "tipoff_utc": None})
    s = summarize(pd.DataFrame(rows)).iloc[0]
    assert s["win_pct_low"] < s["win_pct"] < s["win_pct_high"]
    assert s["roi_low"] < s["roi"] < s["roi_high"]
    assert s["clv_low"] <= s["clv_high"] and s["roi_verdict"] == "can't tell yet"


def test_sharp_verdict_gives_the_clv_range_only_when_asked():
    df = pd.DataFrame(_rows(30, 20, "total", clv=None))
    df["sharp_clv"] = [0.02 + 0.001 * (i % 5) for i in range(len(df))]
    summ = sharp.summary(df, ("market",))
    plain = sharp.verdict(summ, min_picks=10)
    assert plain["state"] == "passing" and "range" not in plain["text"] and plain["clv_low"] is None
    v = sharp.verdict(summ, min_picks=10, clv_values=df["sharp_clv"])
    assert v["clv_low"] > 0 and "luck alone is unlikely" in v["text"]
    assert sharp.verdict(pd.DataFrame())["clv_low"] is None
