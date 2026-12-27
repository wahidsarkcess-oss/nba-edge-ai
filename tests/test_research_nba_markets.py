"""Isolated tests of research/nba_market_research. Made-up games only: no network, no app database, no third-party rows."""
from __future__ import annotations

import ast
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd
import pytest

from research.nba_market_research import app_pool, catalogue, dataset, factors, players, run, settle, sportybet, stats, validate
from research.nba_market_research.rules import evaluate, shares

CODE = Path(app_pool.__file__).parent


def games(n: int = 900, seed: int = 3) -> pd.DataFrame:
    """Made-up games over three seasons with quarter scores that add up."""
    r = np.random.default_rng(seed)
    q = {f"q{i}{k}": r.integers(18, 38, n).astype(float) for i in range(1, 5) for k in "ha"}
    g = pd.DataFrame(q)
    g["rh"], g["ra"] = (g[[f"q{i}{k}" for i in range(1, 5)]].sum(axis=1) for k in "ha")
    level = g.rh == g.ra
    g["hs"], g["as_"] = g.rh + np.where(level, 12.0, 0), g.ra + np.where(level, 7.0, 0)
    g["game_id"], g["season_end"] = np.arange(n), 2014 + np.arange(n) * 3 // n
    g["season"] = g.season_end.map(dataset.season_name)
    g["date"] = pd.to_datetime((g.season_end - 1).astype(str) + "-11-01") + pd.to_timedelta(np.arange(n) % (n // 3) // 5, unit="D")
    g["sp"], g["tot"] = r.integers(-12, 13, n) + 0.5, r.integers(200, 240, n).astype(float)
    p = 1 / (1 + np.exp(g.sp / 6))
    g["mlh"], g["mla"] = 1 / (p * 1.04), 1 / ((1 - p) * 1.04)
    g["sp_h2"], g["tot_h2"] = np.nan, np.nan
    teams = np.array(list(dataset.TRI))
    i = r.integers(0, 30, n)
    g["home"], g["away"] = teams[i], teams[(i + r.integers(1, 30, n)) % 30]
    g["phase"], g["neutral"] = "regular", False
    for x in (10, 15, 20, 25, 30, 50):
        g[f"race{x}"] = r.integers(0, 2, n).astype(float)
    return g


@pytest.fixture(scope="module")
def tested():
    g = games()
    rules, res, odds = evaluate(g)
    return g, {r.key: r for r in rules}, res, odds


# ------------------------------------------------------------------------------------------------ settlement
@pytest.mark.parametrize(("own", "other", "line", "result"), [(110, 100, -9.5, 1), (110, 100, -10, 0.5), (110, 100, -10.5, 0), (100, 110, 10.5, 1), (100, 110, 9.5, 0)])
def test_handicap(own, other, line, result):
    assert settle.handicap(own, other, line) == result


@pytest.mark.parametrize(("points", "line", "over", "result"), [(221, 220.5, True, 1), (221, 220.5, False, 0), (220, 220, True, 0.5), (220, 220, False, 0.5), (200, 220.5, False, 1)])
def test_total(points, line, over, result):
    assert settle.total(points, line, over) == result


def test_three_way_and_draw_no_bet():
    h, a = np.array([25.0, 25, 20, np.nan]), np.array([20.0, 25, 25, 20])
    assert settle.three_way(h, a, "home")[:3].tolist() == [1, 0, 0]
    assert settle.three_way(h, a, "draw")[:3].tolist() == [0, 1, 0]
    assert settle.two_way(h, a)[:3].tolist() == [1, 0.5, 0]                      # a draw is void, not lost
    assert np.isnan(settle.two_way(h, a)[3]) and np.isnan(settle.three_way(h, a, "draw")[3])


def test_missing_line_is_no_bet():
    assert np.isnan(settle.total(210, np.nan, True)) and np.isnan(settle.handicap(100, 90, np.nan))


def one_game(**kw):
    g = games(3)
    base = {"q1h": 25, "q2h": 25, "q3h": 25, "q4h": 25, "q1a": 30, "q2a": 20, "q3a": 24, "q4a": 26, "rh": 100, "ra": 100, "hs": 112, "as_": 108, "sp": -3.5, "tot": 215.0, "mlh": 1.6, "mla": 2.4}
    for k, v in (base | kw).items():
        g.loc[2, k] = v
    _, res, _ = evaluate(g)
    return res.loc[2]


def test_overtime_counts_only_where_the_market_says_so():
    r = one_game()                                                              # 100-100 after 48 minutes, 112-108 after overtime
    assert r.winner_home == 1 and r.winner_favourite == 1
    assert r["1x2_draw"] == 1 and r["1x2_favourite"] == 0 and r.dnb_favourite == 0.5
    assert r.total_over == 1 and r.total_rt_over == 0                           # 220 against 200 points at 215
    assert r.handicap_favourite == 1 and r.handicap_rt_favourite == 0           # by 4 against level at -3.5
    assert r.overtime_yes == 1 and r.overtime_no == 0


def test_quarters_and_halves():
    r = one_game()
    assert r.q1_1x2_favourite == 0 and r.q2_1x2_favourite == 1 and r.q3_1x2_home == 1 and r.q4_1x2_home == 0
    assert r.h1_1x2_draw == 1 and r.h1_dnb_favourite == 0.5                     # 50-50 at half-time
    assert r.h2_1x2_draw == 1                                                   # 50-50 without overtime
    assert r.q1_odd == 1 and r.q2_odd == 1 and r.q3_odd == 1 and r.q4_odd == 1  # 55, 45, 49, 51


def test_team_totals_use_the_final_score():
    r = one_game(tot=215.0, sp=-3.5)                                            # expected 109.25 and 105.75: lines 109.5 and 105.5
    assert r.team_total_home_over == 1 and r.team_total_away_over == 1
    r = one_game(hs=110, as_=105)
    assert r.team_total_home_over == 1 and r.team_total_away_under == 1


def test_both_sides_of_a_market_are_opposites(tested):
    _, _, res, _ = tested
    for a, b in (("total_over", "total_under"), ("handicap_home", "handicap_away"), ("winner_home", "winner_away"), ("handicap_favourite", "handicap_underdog"), ("q1_total_over", "q1_total_under")):
        k = res[a].notna() & res[b].notna()
        assert k.any() and np.allclose(res[a][k] + res[b][k], 1)


def test_1x2_has_exactly_one_winner(tested):
    _, _, res, _ = tested
    for p in ("", "h1_", "q1_", "q4_"):
        x = res[[f"{p}1x2_favourite", f"{p}1x2_underdog", f"{p}1x2_draw"]].dropna()
        assert (x.sum(axis=1) == 1).all()


# ------------------------------------------------------------------------------------------------ odds and money
def test_odds():
    assert dataset.american(-110) == pytest.approx(1.9091, abs=1e-4) and dataset.american(150) == 2.5
    assert np.isnan(dataset.american(0)) and np.isnan(dataset.american(50))
    assert settle.margin(1.909, 1.909) == pytest.approx(0.0477, abs=1e-4)
    assert settle.fair(1.5, 3.0) == pytest.approx(2 / 3)


def test_profit_and_roi():
    r, o = np.array([1, 0, 0.5, 1, np.nan]), np.array([2.0, 1.9, 1.9, 1.5, 2.0])
    assert settle.profit(r, o)[:4].tolist() == [1.0, -1.0, 0.0, 0.5]
    s = stats.summary(r, o, np.arange(5))
    assert (s["selections"], s["wins"], s["losses"], s["pushes_voids"]) == (4, 2, 1, 1)
    assert s["win_pct"] == pytest.approx(2 / 3)                                 # a returned stake is not in the rate
    assert s["profit_units"] == pytest.approx(0.5) and s["roi"] == pytest.approx(0.125)     # but its stake is in the return


def test_no_price_means_no_money_figures(tested):
    _, rules, res, odds = tested
    for k, r in rules.items():
        if r.basis in ("derived", "result"):
            assert odds[k].isna().all(), k
            assert "roi" not in stats.summary(res[k], odds[k], np.arange(len(res))), k


def test_drawdown_and_streaks():
    assert stats.drawdown(np.array([1, -1, -1, -1, 2.0])) == 3
    assert stats.streaks(np.array([1, 1, 0.5, 1, 0, 0])) == (3, 2)


def test_wilson_range():
    lo, hi = stats.wilson(50, 100)
    assert lo == pytest.approx(0.4038, abs=1e-3) and hi == pytest.approx(0.5962, abs=1e-3)


def test_adjusted_p_values():
    q = stats.bh(np.array([0.01, 0.02, 0.03, np.nan, 0.5]))
    assert q[:3] == pytest.approx([0.04, 0.04, 0.04]) and np.isnan(q[3]) and q[4] == 0.5


def test_a_coin_flip_is_called_overfitting_and_a_real_edge_is_not():
    tables = [np.random.default_rng(i).normal(0, 0.05, (12, 30)) for i in range(12)]
    assert 0.35 < np.mean([stats.pbo(x, limit=200)["pbo"] for x in tables]) < 0.65
    noise = tables[0]
    noise[:, 4] += 0.3
    assert stats.pbo(noise)["pbo"] == 0


# ------------------------------------------------------------------------------------------------ data
def test_sheet_cells():
    assert dataset._pair("197.5", "6.5") == (6.5, 197.5, 1) and dataset._pair("pk", "201") == (0.0, 201, 0)
    assert dataset._pair("NL", "201") is None and dataset._pair("12", "15") is None


def test_team_names():
    for x, t in (("LAClippers", "LAC"), ("LALakers", "LAL"), ("Golden State", "GSW"), ("Seventysixers", "PHI"), ("Trailblazers", "POR"), ("Oklahoma City Thunder", "OKC")):
        assert dataset.tri(x) == t
    assert dataset.tri("Team Giannis") is None


def test_prices_go_only_to_the_same_game():
    g = games(30).drop_duplicates(["home", "away"]).head(5)
    x = g.iloc[2]
    row = {"date": x.date, "t1": x.away, "t2": x.home, "s1": x.as_, "s2": x.hs, "ml1": 2.0, "ml2": 1.8, "sp2_close": -2.5, "src": "sbr"}
    turned = row | {"t1": x.home, "t2": x.away, "s1": x.hs, "s2": x.as_, "ml1": 1.8, "ml2": 2.0, "sp2_close": 2.5}
    for r in (row, turned):                                                      # neutral courts: the sheet can list them the other way round
        m = dataset.attach(g, pd.DataFrame([r]))
        assert len(m) == 1 and m.iloc[0].game_id == x.game_id and m.iloc[0].ml2 == 1.8 and m.iloc[0].sp2_close == -2.5
    assert dataset.attach(g, pd.DataFrame([row | {"s1": x.as_ + 1}])).empty      # another score is another game
    assert dataset.attach(g, pd.DataFrame([row | {"date": x.date + pd.Timedelta(days=5)}])).empty


# ------------------------------------------------------------------------------------------------ SportyBet's own prices
@pytest.fixture
def prices(tmp_path):
    """A small database as the app's: 12 games, away favourites in the even ones, SportyBet and Pinnacle."""
    db = tmp_path / "copy.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE fixtures(game_id, game_date, home_team, away_team, home_score, away_score)")
        c.execute("CREATE TABLE sharp_quotes(game_id, bookmaker, market, line, first_odds, second_odds, quoted_at_utc, tipoff_utc)")
        for i in range(12):
            c.execute("INSERT INTO fixtures VALUES (?,?,?,?,?,?)", (str(i), "2026-12-16", "H", "A", 100, 110 if i % 2 == 0 else 90))
            main, t = (4.5, ("2026-12-16T10:00:00Z", "2026-12-17T00:00:00Z")) if i % 2 == 0 else (-4.5, ("2026-12-16T10:00:00Z", "2026-12-17T00:00:00Z"))
            for b, m, line, x, y in (("sportybet", "moneyline", None, *((2.5, 1.57) if i % 2 == 0 else (1.57, 2.5))), ("pinnacle", "moneyline", None, *((2.6, 1.6) if i % 2 == 0 else (1.6, 2.6))),
                                     ("sportybet", "spread", main, 1.92, 1.92), ("sportybet", "spread", main + 3, 1.6, 2.4), ("sportybet", "spread", main - 3, 2.4, 1.6),
                                     ("sportybet", "total", 225.5, 1.9, 1.9), ("sportybet", "total", 112.5, 1.9, 1.88)):
                c.execute("INSERT INTO sharp_quotes VALUES (?,?,?,?,?,?,?,?)", (str(i), b, m, line, x, y, *t))
        c.execute("INSERT INTO sharp_quotes VALUES ('0','sportybet','moneyline',NULL,9.0,9.0,'2026-12-17T00:30:00Z','2026-12-17T00:00:00Z')")
    return sportybet.load(db)


def test_sportybet_prices_are_kept_apart(prices):
    s = prices[prices.bookmaker == "sportybet"]
    assert not (s.first_odds == 9).any()                                         # taken after tip-off
    assert (s[s.market == "team total"].line == 112.5).all() and (s[s.market == "total"].line == 225.5).all()
    assert sorted(sportybet.main_line(s[s.market == "spread"]).line.unique()) == [-4.5, 4.5]


def test_sportybet_results_and_value(prices):
    r = sportybet.results(prices).set_index(["market", "pick"])
    w = r.loc[("Winner (incl. overtime)", "Favourite")]
    assert w.wins == 12 and w.avg_odds == pytest.approx(1.57)
    assert r.loc[("Handicap (incl. overtime)", "Favourite, main line")].wins == 12
    assert r.loc[("Over/Under (incl. overtime)", "Under, main line")].wins == 12
    v = sportybet.against_pinnacle(prices)
    assert v[v.market == "moneyline"].value.max() == pytest.approx(max(1.57 * 2.6 / 4.2, 2.5 * 1.6 / 4.2) - 1)
    assert set(v.bookmaker) == {"sportybet"}


def test_easier_line_goes_the_right_way(prices):
    g = pd.DataFrame({"hs": 100.0, "as_": [98.0, 90.0] * 200, "sp": -4.5, "tot": 200.0})     # the favourite wins by 2 or 10
    lad = sportybet.ladder(prices, g).set_index(["market", "side", "points_easier"])
    assert lad.loc[("handicap", "Favourite", 0)].hit_rate == 0.5 and lad.loc[("handicap", "Favourite", 3)].hit_rate == 1
    for side in ("Favourite", "Underdog"):
        assert lad.loc[("handicap", side, 3)].sportybet_avg_price == pytest.approx(1.6), side


# ------------------------------------------------------------------------------------------------ no look ahead
def test_a_player_line_knows_only_earlier_games(tmp_path, monkeypatch):
    monkeypatch.setattr(players, "SEASONS", [2014])
    rows = [{"game_id": i, "season": 2014, "athlete_id": 1, "minutes": 30.0, "points": float(i), "rebounds": 5.0, "assists": 5.0, "three_point_field_goals_made": 1.0, "steals": 1.0, "blocks": 1.0}
            for i in range(12)]
    monkeypatch.setattr(players.pd, "read_parquet", lambda *a, **k: pd.DataFrame(rows))
    g = pd.DataFrame({"game_id": range(12), "date": pd.date_range("2013-11-01", periods=12)})
    p = players.load(tmp_path, g)
    assert p.points_line.tolist() == [4.5, 5.5]                                  # games 0-9 for game 10, games 1-10 for game 11


def test_derived_lines_know_only_earlier_seasons():
    g = games()
    before = shares(g)
    late = g.season_end == 2016
    g.loc[late, ["q1h", "q1a"]] += 40
    pd.testing.assert_frame_equal(before, shares(g))                             # 2016 changes nothing for 2015 and 2016
    assert 2014 not in before.index
    _, res, _ = evaluate(g)
    assert res.loc[g.season_end == 2014, "h1_total_over"].isna().all()


def test_context_uses_only_the_schedule():
    g = games()
    a = run.context(g)
    g[["hs", "as_", "q1h", "rh"]] = 0.0
    pd.testing.assert_frame_equal(a, run.context(g))


def test_walk_forward_never_sees_the_season_it_bets():
    r = np.random.default_rng(5)
    n = 4000
    x, day = pd.DataFrame({"a": r.normal(size=n)}), np.arange(n)
    season = np.repeat([2014, 2015, 2016, 2017], n // 4)
    miss = r.normal(size=n)
    leak = np.where(season == 2017, 5 * x.a, miss)                               # a perfect link that exists in the season itself only
    cuts = (0, 0.005, 0.01, 0.02, 0.04)
    a, b = (factors.walk(x, ["a"], m, season, day, cuts)[0] for m in (miss, leak))
    assert [i["selections"] for i in a] == [i["selections"] for i in b]          # so the forecasts for 2017 are the same
    assert a[0]["selections"] == n // 4 > a[-1]["selections"]


def test_rule_of_a_season_is_chosen_on_earlier_seasons():
    g = pd.DataFrame({"season": np.repeat([f"s{i}" for i in range(5)], 1000), "date": pd.date_range("2014-01-01", periods=5000)})
    p = pd.DataFrame({"steady": np.full(5000, -0.02), "late": np.where(np.arange(5000) >= 4000, 5.0, -0.5)})
    w, _ = validate.walk_forward(g, p)
    assert w.rule_chosen.tolist() == ["steady", "steady"]


# ------------------------------------------------------------------------------------------------ the app: read only, and compatible
def test_catalogue_matches_what_the_app_can_book():
    workflow = pytest.importorskip("nba_edge.booking.workflow")
    booked = {v[0] for (sport, _), v in workflow.MARKETS.items() if sport == "NBA"}
    t = catalogue.table()
    assert booked == {catalogue.PROVIDER_KEY[m] for m in t[t.app_books == "yes"].market}
    assert not t.duplicated("market").any()


def test_no_market_number_is_claimed_without_a_source(tested):
    seen = {"219", "223", "225", "227", "228", "60", "68", "235", "236", "290", "768", "770", "772", "not seen", "227/228"}
    assert set(catalogue.table().sportybet_number) <= seen and {r.sporty_id for r in tested[1].values()} <= seen


def pool():
    return pd.DataFrame([["nba:1:pick", "nba:1", "NBA", "NBA", "A @ B", pd.Timestamp("2026-12-28", tz="UTC"), "B to win", "home", 0.7, 1.4, "model"],
                         ["nba:2:pick", "nba:2", "NBA", "NBA", "C @ D", pd.Timestamp("2026-12-28", tz="UTC"), "C to win", "away", 0.52, 2.3, "model"],
                         ["nba:3:pick", "nba:3", "NBA", "NBA", "E @ F", pd.Timestamp("2026-12-28", tz="UTC"), "F to win", "home", 0.6, np.nan, "model"],
                         ["epl:4:o15", "epl:4", "Soccer", "Premier League", "G vs H", pd.Timestamp("2026-12-28", tz="UTC"), "Over 1.5", "o15", 0.8, 1.3, "goals screener"]],
                        columns=list(app_pool.POOL_COLUMNS), index=[7, 3, 9, 1])


def test_pool_is_labelled_and_otherwise_untouched():
    p = pool()
    before = p.copy(deep=True)
    out = app_pool.label_pool(p, {"winner_favourite": app_pool.NO_BET, "winner_underdog": app_pool.WATCH})
    pd.testing.assert_frame_equal(p, before)
    pd.testing.assert_frame_equal(out[list(before)], before)
    assert out.evidence.tolist() == ["NO BET", "WATCH", "NO BET", "not covered"]
    with pytest.raises(ValueError, match="missing"):
        app_pool.label_pool(p.drop(columns="side"), {})


def test_pool_columns_are_those_of_the_app():
    accumulator = pytest.importorskip("nba_edge.accumulator")
    assert tuple(accumulator.COLS) == app_pool.POOL_COLUMNS


def test_a_label_needs_prices_a_sample_and_a_range_above_zero():
    row = {"key": "a", "basis": "price", "priced": 5000, "seasons_with_price": 10, "roi": 0.05, "roi_lo": 0.02, "roi_hi": 0.08, "p_adjusted": 0.01}
    cases = [row, row | {"key": "b", "priced": 200}, row | {"key": "c", "basis": "line"}, row | {"key": "d", "roi_lo": -0.01}, row | {"key": "e", "roi": -0.05, "roi_lo": -0.08, "roi_hi": -0.02},
             row | {"key": "f", "p_adjusted": 0.3}, {"key": "g", "basis": "result"}]
    assert app_pool.evidence(pd.DataFrame(cases)) == {"a": "SUPPORTED", "b": "NO BET", "c": "NO BET", "d": "WATCH", "e": "NO BET", "f": "WATCH", "g": "NO BET"}


def test_the_database_is_opened_for_reading_only(tmp_path):
    db = tmp_path / "copy.db"
    with sqlite3.connect(db) as c:
        c.execute("CREATE TABLE market_settlements(status, game_date, game_id)")
        c.execute("INSERT INTO market_settlements VALUES ('settled', '2026-12-01', '1')")
    before = db.read_bytes()
    assert len(app_pool.settled(db)) == 1
    assert db.read_bytes() == before
    for f in CODE.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            if isinstance(node, ast.Call) and getattr(node.func, "attr", "") == "connect":
                assert "mode=ro" in ast.unparse(node), f.name


def test_the_research_touches_neither_the_app_nor_the_network():
    allowed = {"__future__", "argparse", "ast", "dataclasses", "glob", "itertools", "json", "math", "numpy", "pandas", "pathlib", "sqlite3"}
    for f in CODE.glob("*.py"):
        for node in ast.walk(ast.parse(f.read_text(encoding="utf-8"))):
            names = [a.name for a in node.names] if isinstance(node, ast.Import) else [node.module or ""] if isinstance(node, ast.ImportFrom) and not node.level else []
            assert {n.split(".")[0] for n in names} <= allowed, f.name
    app = Path(__file__).resolve().parents[1]
    for f in [*(app / "nba_edge").rglob("*.py"), *(app / "app_pages").glob("*.py"), app / "streamlit_app.py"]:
        assert "nba_market_research" not in f.read_text(encoding="utf-8"), f"{f.name} uses the research"
