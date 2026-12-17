"""Per-market evaluation (upgrade part 5): each sport scored on its own rows; no-price markets get no comparison."""

import numpy as np
import pandas as pd
import pytest

from nba_edge import market_eval as M


def _rows(sport, market, p, y, q=None, line=np.nan, group=False):
    n = len(p)
    return pd.DataFrame({"sport": sport, "market": market, "line": line, "game_id": [f"{sport}{i}" for i in range(n)],
                         "game_date": "2030-01-01", "p": p, "y": y, "q": q if q is not None else [np.nan] * n,
                         "group": [f"{sport}{i}" for i in range(n)] if group else None})


def test_each_sport_is_scored_on_its_own_rows():
    nba = _rows("nba", "moneyline", [0.9] * 10, [1.0] * 10, q=[0.8] * 10)
    fb = _rows("football", "h2h3", [0.9] * 10, [0.0] * 10, q=[0.5] * 10)
    out = M.evaluate(pd.concat([nba, fb], ignore_index=True)).set_index(["sport", "market"])
    ml = out.loc[("NBA", "Moneyline (overtime included)")]
    assert ml["games"] == 10 and ml["accuracy"] == 1.0 and ml["brier"] == pytest.approx(0.01)
    assert ml["model_beats_market"]
    h2h = out.loc[("Football", "1X2 (90 minutes)")]
    assert h2h["brier"] == pytest.approx(0.81) and not h2h["model_beats_market"]
    assert ml["calibration"] == "too few"


def test_markets_without_a_free_price_get_no_market_comparison():
    btts = _rows("football", "btts", [0.6] * 5, [1, 0, 1, 1, 0])
    out = M.evaluate(btts).set_index("market")
    row = out.loc["Both teams to score"]
    assert row["free_price"] == "no" and row["market_rows"] == 0 and pd.isna(row["model_beats_market"])
    assert out.loc["Spread" if "Spread" in out.index else out.index[1], "games"] == 0


def test_asian_handicap_lines_are_scored_separately():
    ah = pd.concat([_rows("football", "asian_handicap", [0.7] * 4, [1, 1, 0, 1], line=-0.25),
                    _rows("football", "asian_handicap", [0.4] * 3, [0, 0, 1], line=1.0)], ignore_index=True)
    out = M.evaluate(ah)
    names = out[out["market"].str.contains("handicap")].set_index("market")["games"].to_dict()
    assert names["Asian handicap home -0.25"] == 4 and names["Asian handicap home +1"] == 3
    assert names["Asian handicap home -1"] == 0


def test_pushes_are_left_out():
    assert M._won("push") is None and M._won("half won") == 1.0 and M._won("half lost") == 0.0
