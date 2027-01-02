"""AI System Operator (phase 1, read-only): parsing, retrieval, traceability, filtering, validation, read-only.

The operator must only retrieve, filter and combine predictions the existing engines stored. These tests seed a
temporary database, run the real ``accumulator.pool`` and check that every proposed selection is a stored prediction,
in the pool's own order, and that nothing is ever written.
"""

from __future__ import annotations

import hashlib
import importlib
import json
import math
import re
import sqlite3
from datetime import UTC, datetime
from pathlib import Path

import pandas as pd
import pytest

from nba_edge import accumulator as A
from nba_edge.leagues import store
from nba_edge.system_operator import constraints as C
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import parser as P
from nba_edge.system_operator import proposal as PR
from nba_edge.system_operator import retrieval as R
from nba_edge.system_operator import saved as SV

ROOT = Path(__file__).resolve().parents[1]
NOW = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)      # Accra is UTC+0 all year


# ---------------------------------------------------------------- seeded data
NBA = [  # game_id, tipoff, home, away, home_win_prob, uncertainty
    ("0022600101", "2026-12-18T20:00:00Z", "BOS", "NYK", 0.80, "strong"),      # today, home pick 80%
    ("0022600102", "2026-12-19T00:30:00Z", "LAL", "MIA", 0.25, "moderate"),    # tomorrow (Accra), away pick 75%
    ("0022600103", "2026-12-18T23:30:00Z", "DEN", "PHX", 0.60, "lean"),        # today, 60% (below 70%)
    ("0022600104", "2026-12-18T21:00:00Z", "MIL", "CHI", 0.90, "strong"),      # today, 90%
]
SOCCER = [  # game_id, tipoff, home, away, p_home, p_draw, ml_home, ml_draw, ml_away
    ("501", "2026-12-18T15:00:00Z", "Arsenal", "Fulham", 0.72, 0.18, 1.30, 5.0, 9.0),     # today
    ("502", "2026-12-18T17:30:00Z", "Leeds", "Wolves", 0.55, 0.25, 1.80, 3.6, 4.5),      # today: dc1x 80% unpriced
    ("503", "2026-12-20T15:00:00Z", "Chelsea", "Ipswich", 0.85, 0.10, 1.15, 8.0, 15.0),  # in 2 days
    ("504", "2026-12-18T19:45:00Z", "Everton", "Burnley", 0.74, 0.16, 1.45, 4.4, 7.0),   # today
]
# stored NBA moneylines (two bookmakers; the pool takes the best price per side)
NBA_QUOTES = {  # game_id: [(bookmaker, home price, away price)]
    "0022600101": [("BookA", 1.22, 4.40), ("BookB", 1.25, 4.10)],    # home pick -> 1.25 (BookB)
    "0022600102": [("BookA", 2.90, 1.40), ("BookB", 3.00, 1.38)],    # away pick -> 1.40 (BookA)
    "0022600103": [("BookA", 1.70, 2.20)],
    "0022600104": [("BookA", 1.12, 7.00), ("BookB", 1.10, 7.50)],    # home pick -> 1.12 (BookA)
}
NBA_PRICES = {"nba:0022600101:pick": 1.25, "nba:0022600102:pick": 1.40, "nba:0022600103:pick": 1.70,
              "nba:0022600104:pick": 1.12}


def _seed(db: Path) -> None:
    with sqlite3.connect(db) as con:
        for gid, t, h, a, p, unc in NBA:
            con.execute(
                "INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc, "
                "home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, uncertainty, "
                "details_json, source) VALUES (?, '2026-12-18T06:00:00Z', 'vtest', 'ensemble', ?, ?, 1, 2, ?, ?, ?, ?, "
                "?, ?, 'fixture')",
                (gid, t[:10], t, h, a, p, 1 - p, unc, json.dumps({"raw_home_win_prob": round(p + 0.03, 4)})))
            con.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, "
                        "home_team, away_team, status, source, updated_at) VALUES (?, '2026-27', ?, ?, 1, 2, ?, ?, "
                        "'scheduled', 't', '2026-12-18T06:00:00Z')", (gid, t[:10], t, h, a))
        for gid, t, h, a, ph, pdw, mh, md, ma in SOCCER:
            con.execute(
                "INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, tipoff_utc, "
                "home_id, home_name, away_id, away_name, home_win_prob, draw_prob, ml_home, ml_draw, ml_away, "
                "odds_provider) VALUES ('epl', ?, '2026-12-18T06:00:00Z', 'soccer-test', ?, ?, 'H', ?, 'A', ?, ?, ?, "
                "?, ?, ?, 'DraftKings')", (gid, t[:10], t, h, a, ph, pdw, mh, md, ma))
    from nba_edge.markets.ingest import import_csv
    rows = [{"event_id": "", "game_id": gid, "commence_time_utc": t, "home_team": h, "away_team": a, "bookmaker": book,
             "market": "moneyline", "selection": side, "line": "", "decimal_odds": f"{price:.2f}",
             "captured_at_utc": "2026-12-18T08:00:00Z", "source": "test"}
            for gid, t, h, a, *_ in NBA for book, ph, pa in NBA_QUOTES[gid] for side, price in (("home", ph),
                                                                                                 ("away", pa))]
    res = import_csv(pd.DataFrame(rows).to_csv(index=False).encode(), "test.csv", db)
    assert res["quotes_inserted"] == len(rows), res
    store.upsert_games([{"league": "epl", "game_id": gid, "season": 2027, "game_date": t[:10], "tipoff_utc": t,
                         "home_id": "H", "home_name": h, "home_abbr": h[:3].upper(), "away_id": "A",
                         "away_name": a, "away_abbr": a[:3].upper(), "neutral": 0, "status": "scheduled",
                         "home_score": None, "away_score": None} for gid, t, h, a, *_ in SOCCER], db)


@pytest.fixture
def db(db_path):
    _seed(db_path)
    return db_path


def _pool_fn(db, extra: pd.DataFrame | None = None, prices: dict | None = None, unpriced_nba: bool = False):
    """The real accumulator.pool on the seeded database (NBA prices come from the stored quotes). ``prices`` overrides
    a leg's price with one that is NOT stored anywhere, ``unpriced_nba`` removes the NBA prices, ``extra`` adds rows
    (e.g. a goals-screener estimate)."""
    def f(days):
        p = A.pool(days, now=NOW, db_path=db)
        if unpriced_nba:
            p.loc[p["sport"] == "NBA", "price"] = float("nan")
        if prices:
            p["price"] = [prices.get(k, x) for k, x in zip(p["key"], p["price"])]
        if extra is not None:
            p = pd.concat([p, extra], ignore_index=True).sort_values(["prob", "t"], ascending=[False, True])
        return p.reset_index(drop=True)
    return f


def _run(db, text, **kw):
    return E.run(text, now=NOW, db_path=db, pool_fn=kw.pop("pool_fn", _pool_fn(db)), **kw)


def _snapshot(db) -> str:
    with sqlite3.connect(db) as con:
        rows = [con.execute(f"SELECT * FROM {t} ORDER BY 1").fetchall()
                for t in ("predictions", "league_predictions", "league_games", "fixtures")]
    return hashlib.sha256(repr(rows).encode()).hexdigest()


# ---------------------------------------------------------------- parsing
@pytest.mark.parametrize("text,expect", [
    ("Give me 12 predictions today.", {"intent": "proposal", "count": 12, "scope": "today"}),
    ("Maximum individual odds 1.35.", {"intent": "list", "max_odds": 1.35}),
    ("Find system predictions between 1.10 and 1.35.", {"min_odds": 1.10, "max_odds": 1.35}),
    ("Show me the strongest 8 system predictions.", {"intent": "list", "count": 8}),
    ("Give me 12 NBA and football selections today, minimum combined odds 10.00 and maximum individual odds 1.35.",
     {"intent": "proposal", "count": 12, "scope": "today", "sports": ("NBA", "Soccer"), "min_combined_odds": 10.0,
      "max_odds": 1.35}),
    ("Build a 5-leg NBA accumulator for the next 3 days", {"count": 5, "days": 3, "sports": ("NBA",)}),
    ("8 football picks at least 80% probability", {"count": 8, "sports": ("Soccer",), "min_prob": 0.80}),
    ("6 legs with combined odds between 3 and 6 tomorrow",
     {"count": 6, "min_combined_odds": 3.0, "max_combined_odds": 6.0, "scope": "tomorrow"}),
    ("4 selections, maximum combined odds 2.5", {"max_combined_odds": 2.5, "intent": "proposal"}),
    ("5 nba picks minimum odds 1.2", {"min_odds": 1.2, "sports": ("NBA",)}),
    ("Show me my saved accumulator.", {"intent": "saved"}),
    ("Walk through my accumulator.", {"intent": "walkthrough"}),
])
def test_parse_supported_requests(text, expect):
    r = P.parse(text)
    assert r.ok, r.clarification
    for k, v in expect.items():
        assert getattr(r.constraints, k) == pytest.approx(v) if isinstance(v, float) else getattr(r.constraints, k) == v


def test_parse_10_plus_combined_odds_needs_a_count():
    r = P.parse("Give me 10+ combined odds.")
    assert not r.ok and r.constraints.min_combined_odds == 10.0 and "How many selections" in r.clarification


@pytest.mark.parametrize("text,fragment", [
    ("", "Tell me what to retrieve"), ("hello", "couldn't find a request"),
    ("Build a mixed accumulator.", "How many selections"), ("Combine NBA and football.", "How many selections"),
    ("odds 2", "minimum or a maximum"), ("10 combined odds, 6 legs", "minimum or a maximum"),
    ("6 legs over 9 days", "1 to 5 days"), ("51 selections", "1 to 50"),
    ("NFL picks today", "NBA, football and college basketball predictions only"), ("4 picks this weekend", "today, tomorrow"),
    ("5 legs 7", "couldn't tell what '7'"), ("5 selections minimum odds 1.5 maximum odds 1.2", "above the maximum"),
    ("5 selections at least 30% probability", "minimum probability must be between 50% and 99%"),
])
def test_parse_asks_instead_of_guessing(text, fragment):
    r = P.parse(text)
    assert not r.ok and fragment in r.clarification


def test_defaults_are_the_accumulator_labs_and_are_disclosed():
    c = P.parse("Give me 3 selections").constraints
    assert (c.days, c.min_prob, c.sports) == (5, 0.70, ("NBA", "Soccer"))
    assert set(c.defaults_used) == {"days", "min_prob", "sports", "min_odds"} and c.min_odds == c.starts_at == 1.25
    text = "\n".join(C.describe(c))
    assert "Accumulator Lab default" in text and "5 days" in text and "70%" in text
    assert "at least 1.25 (1.25 is the default minimum, as in the Accumulator Builder; say 'any odds' to see" in text
    assert "days" not in P.parse("Give me 3 selections today").constraints.defaults_used


def test_constraint_schema_is_strict():
    assert C.from_dict({"intent": "list", "max_odds": 1.35}).max_odds == 1.35
    for bad in ({"pick": "BOS"}, {"intent": "predict"}, {"max_odds": 0.9}, {"count": 0}, {"count": True},
                {"sports": ["NFL"]}, {"min_prob": 0.3}, {"days": 9}, {"timezone": "UTC"}, {"sports": "NBA"},
                {"intent": "proposal"}, {"min_combined_odds": float("nan"), "intent": "list"}):
        with pytest.raises(C.ConstraintError):
            C.from_dict(bad)


# ---------------------------------------------------------------- timezone
def test_today_is_the_accra_calendar_day():
    c = C.Constraints(intent="list", scope="today")
    w = R.window(c, NOW)
    assert w.start == pd.Timestamp(NOW) and w.end == pd.Timestamp("2026-12-19T00:00:00Z") and w.pool_days == 1
    late = R.window(c, datetime(2026, 12, 18, 23, 50, tzinfo=UTC))
    assert late.end == pd.Timestamp("2026-12-19T00:00:00Z")          # 23:50 Accra: ten minutes of "today" left
    tom = R.window(C.Constraints(intent="list", scope="tomorrow"), NOW)
    assert (tom.start, tom.end, tom.pool_days) == (pd.Timestamp("2026-12-19T00:00Z"),
                                                    pd.Timestamp("2026-12-20T00:00Z"), 2)


def test_window_converts_between_local_and_utc():
    # the same instant is still "Dec 17" in New York: local midnight boundaries are converted, not assumed UTC
    w = R.window(C.Constraints(intent="list", scope="today"), datetime(2026, 12, 18, 3, 0, tzinfo=UTC),
                 tz="America/New_York")
    assert w.end == pd.Timestamp("2026-12-18T05:00:00Z")
    naive = R.window(C.Constraints(intent="list", scope="today"), datetime(2026, 12, 18, 10, 0))
    assert naive.start == pd.Timestamp(NOW)                          # naive times are read as UTC


def test_today_includes_late_fixtures_and_excludes_after_midnight(db):
    p = _run(db, "Show me NBA predictions today").proposal
    keys = list(p.selected["key"])
    assert "nba:0022600101:pick" in keys and "nba:0022600104:pick" in keys
    assert "nba:0022600102:pick" not in keys                          # 00:30 Accra tomorrow
    row = p.excluded[p.excluded["key"] == "nba:0022600102:pick"].iloc[0]
    assert row["reason_code"] == "outside_dates"


# ---------------------------------------------------------------- retrieval, order, traceability
def test_proposal_keeps_pool_order_and_traces_every_selection(db):
    pool = A.favourites_first(_pool_fn(db)(5))
    p = _run(db, "Give me 4 NBA and football selections at any odds").proposal
    ranks = list(p.selected["rank"])
    assert ranks == sorted(ranks) and len(ranks) == 4
    # the selections are exactly the first 4 qualifying pool rows in pool order (one per match, >= 70%)
    expect, seen = [], set()
    for r in pool.to_dict("records"):
        if r["sport"] in ("NBA", "Soccer") and r["source"] == "model" and r["prob"] >= 0.70 \
                and r["match_key"] not in seen:
            seen.add(r["match_key"])
            expect.append(r["key"])
    assert list(p.selected["key"]) == expect[:4]
    with sqlite3.connect(db) as con:
        for r in p.selected.to_dict("records"):
            table = r["source_table"]
            assert table in ("predictions", "league_predictions")
            assert con.execute(f"SELECT COUNT(*) FROM {table} WHERE prediction_id=?",
                               (r["prediction_id"],)).fetchone()[0] == 1
    # probabilities are the pool's own values, untouched
    by_key = pool.set_index("key")
    for r in p.selected.to_dict("records"):
        assert r["prob"] == by_key.loc[r["key"], "prob"]


def test_nba_shows_adjusted_and_raw_probability_without_changing_either(db):
    p = _run(db, "Show me NBA predictions today").proposal
    r = p.selected.set_index("key").loc["nba:0022600101:pick"]
    assert r["prob"] == pytest.approx(0.80)                           # stored (already adjusted) chance
    assert r["nba_raw_prob"] == pytest.approx(0.83)                   # details_json raw_home_win_prob
    away = _run(db, "Show me NBA predictions tomorrow").proposal.selected.iloc[0]
    assert away["side"] == "away" and away["prob"] == pytest.approx(0.75) and away["nba_raw_prob"] == pytest.approx(0.72)
    fb = _run(db, "Show me football predictions today").proposal.selected
    assert fb["nba_raw_prob"].isna().all()


def test_untraceable_and_screener_legs_are_excluded_with_a_reason(db):
    t = pd.Timestamp("2026-12-18T16:00Z")
    extra = pd.DataFrame([
        {"key": "epl:999:home", "match_key": "epl:999", "sport": "Soccer", "competition": "Premier League",
         "match": "Ghost FC vs Phantom", "t": t, "market": "Ghost FC to win", "side": "home", "prob": 0.95,
         "price": 1.05, "source": "model"},                            # no stored record
        {"key": "epl:501:o15", "match_key": "epl:501", "sport": "Soccer", "competition": "Premier League",
         "match": "Arsenal vs Fulham", "t": pd.Timestamp("2026-12-18T15:00Z"), "market": "Over 1.5 goals",
         "side": "o15", "prob": 0.97, "price": 1.08, "source": "goals screener"},
        {"key": "epl:504:home", "match_key": "epl:504", "sport": "Soccer", "competition": "Premier League",
         "match": "Everton vs Burnley", "t": pd.Timestamp("2026-12-18T19:45Z"), "market": "Everton to win",
         "side": "home", "prob": 0.99, "price": 1.45, "source": "model"},   # probability differs from the record
    ])
    p = _run(db, "Give me 3 football selections today", pool_fn=_pool_fn(db, extra)).proposal
    reasons = dict(zip(p.excluded["key"] + "|" + p.excluded["prob"].astype(str), p.excluded["reason_code"]))
    assert reasons["epl:999:home|0.95"] == "no_record"
    assert reasons["epl:501:o15|0.97"] == "no_record_screener"
    assert reasons["epl:504:home|0.99"] == "record_mismatch"
    assert "epl:999:home" not in set(p.selected["key"])
    assert p.selected["prediction_id"].notna().all()
    assert any("goals-screener" in d for d in p.disclosures)


def test_settled_prediction_is_not_offered(db):
    pool = _pool_fn(db)(5)
    with sqlite3.connect(db) as con:   # settle the Arsenal prediction after the pool was read (stale cached pool)
        con.execute("UPDATE league_predictions SET home_score=1, away_score=0, correct=1, "
                    "settled_at='2026-12-18T09:00Z' WHERE game_id='501'")
    p = _run(db, "Give me 2 football selections today", pool_fn=lambda d: pool).proposal
    assert "epl:501:home" not in set(p.selected["key"])
    assert p.excluded.set_index("key").loc["epl:501:home", "reason_code"] == "record_settled"


# ---------------------------------------------------------------- filters
def test_sport_filters(db):
    nba = _run(db, "Show me NBA predictions").proposal.selected
    fb = _run(db, "Show me football predictions").proposal.selected
    both = _run(db, "Give me 6 mixed NBA and football selections").proposal.selected
    assert set(nba["sport"]) == {"NBA"} and set(fb["sport"]) == {"Soccer"}
    assert set(both["sport"]) == {"NBA", "Soccer"}


def test_individual_odds_limits_and_missing_prices(db):
    p = _run(db, "Find system predictions between 1.10 and 1.35").proposal
    assert len(p.selected) and p.selected["price"].between(1.10, 1.35).all()
    codes = dict(zip(p.excluded["key"], p.excluded["reason_code"]))
    assert codes["epl:504:home"] == "above_max_odds"                    # 1.45
    assert codes["epl:502:dc1x"] == "no_price"                          # double chance has no stored price
    lo = _run(db, "Show me predictions minimum odds 1.2").proposal
    assert (lo.selected["price"] >= 1.2).all()
    assert dict(zip(lo.excluded["key"], lo.excluded["reason_code"]))["nba:0022600104:pick"] == "below_min_odds"


def test_invalid_odds_are_excluded(db):
    bad = dict(NBA_PRICES, **{"nba:0022600104:pick": 0.95})
    p = _run(db, "Show me NBA predictions today", pool_fn=_pool_fn(db, prices=bad)).proposal
    assert dict(zip(p.excluded["key"], p.excluded["reason_code"]))["nba:0022600104:pick"] == "invalid_price"


def test_minimum_probability_default_and_override(db):
    p = _run(db, "Show me NBA predictions today").proposal
    assert "nba:0022600103:pick" not in set(p.selected["key"])         # 60% < 70% default
    assert p.excluded.set_index("key").loc["nba:0022600103:pick", "reason_code"] == "below_min_prob"
    p2 = _run(db, "Show me NBA predictions today at least 55% probability").proposal
    assert "nba:0022600103:pick" in set(p2.selected["key"])


def test_one_selection_per_match_keeps_the_highest_ranked(db):
    p = _run(db, "Give me 3 football selections today at any odds").proposal
    assert not p.selected["match_key"].duplicated().any()
    arsenal = p.selected[p.selected["match_key"] == "epl:501"].iloc[0]
    assert arsenal["side"] == "home"                                    # a strong favourite at 1.30 ranks above its 90% 1X
    assert p.excluded.set_index("key").loc["epl:501:dc1x", "reason_code"] == "same_match"


# ---------------------------------------------------------------- phase 1.1: the four approved behaviours
def test_behaviour1_odds_filter_runs_before_one_per_match(db):
    """Arsenal's 90% double chance has no stored price: under an odds filter it is excluded for that, and Arsenal's
    priced home win (1.30) is used for the match instead."""
    p = _run(db, "Give me 4 football selections today maximum odds 1.35").proposal
    codes = dict(zip(p.excluded["key"], p.excluded["reason_code"]))
    assert codes["epl:501:dc1x"] == "no_price"
    assert "epl:501:home" in set(p.selected["key"])


def test_behaviour2_prediction_search_keeps_every_market_of_a_match(db):
    p = _run(db, "Show me football predictions today").proposal
    assert p.constraints.intent == "list"
    assert p.selected["match_key"].duplicated().any()                 # several markets of one match
    arsenal = set(p.selected.loc[p.selected["match_key"] == "epl:501", "side"])
    assert {"dc1x", "dc12", "home"} <= arsenal                         # 90%, 82%, 72%: all >= 70%
    assert not (p.excluded["reason_code"] == "same_match").any()
    assert p.combined["independent_price"] is None and p.combined["target"] is None   # not an accumulator
    names = {c["check"] for c in p.checks}
    assert "One selection per match" not in names and "Combined odds arithmetic" not in names
    assert any("several markets of the same match" in x for x in C.describe(p.constraints))
    # the same pool built as an accumulator keeps one per match
    acc = _run(db, "Give me 3 football selections today").proposal
    assert not acc.selected["match_key"].duplicated().any()


# ---------------------------------------------------------------- one selection per fixture for a requested count
# synthetic fixtures: (prediction_id, league, game_id, tipoff, home, away, p_home, p_draw); double chance has no price
FIXTURES = [
    (1710, "eredivisie", "9101", "2026-12-19T19:00:00Z", "PSV Eindhoven", "PEC Zwolle", 0.70, 0.18),    # 1X 88%, 12 82%
    (1557, "laliga", "9201", "2026-12-19T20:00:00Z", "Barcelona", "Real Sociedad", 0.72, 0.15),        # 1X 87%, 12 85%
]


def _seed_fixtures(db, rows):
    """Stored football predictions and their scheduled games (synthetic; double chance stays unpriced)."""
    with sqlite3.connect(db) as con:
        for pid, lg, gid, t, h, a, ph, pdw in rows:
            con.execute(
                "INSERT INTO league_predictions(prediction_id, league, game_id, created_at, model_version, game_date, "
                "tipoff_utc, home_id, home_name, away_id, away_name, home_win_prob, draw_prob, ml_home, ml_draw, "
                "ml_away, odds_provider) VALUES (?, ?, ?, '2026-12-18T06:00:00Z', 'soccer-test', ?, ?, 'H', ?, 'A', "
                "?, ?, ?, 1.40, 4.5, 7.0, 'DraftKings')", (pid, lg, gid, t[:10], t, h, a, ph, pdw))
    store.upsert_games([{"league": lg, "game_id": gid, "season": 2027, "game_date": t[:10], "tipoff_utc": t,
                         "home_id": "H", "home_name": h, "home_abbr": h[:3].upper(), "away_id": "A", "away_name": a,
                         "away_abbr": a[:3].upper(), "neutral": 0, "status": "scheduled", "home_score": None,
                         "away_score": None} for _pid, lg, gid, t, h, a, *_ in rows], db)


def _fixture(r):
    return (r["sport"], r["competition"], r["match"], str(r["t"])[:10])


def _no_fixture_twice(sel):
    fx = [_fixture(r) for r in sel.to_dict("records")]
    return len(fx) == len(set(fx)) and not sel["match_key"].duplicated().any()


@pytest.mark.parametrize("text", ["Show me 20 football selections at any odds",
                                  "Find 10 football selections over 75%, any odds",
                                  "Give me 20 football selections, whatever the odds",
                                  "List 6 football selections for tomorrow at any odds"])
def test_psv_and_barcelona_double_chance_never_appear_twice(db, text):
    """The export bug: PSV (#1710) and Barcelona (#1557) each appeared as both 1X and 12."""
    _seed_fixtures(db, FIXTURES)
    sel = _run(db, text).proposal.selected
    assert _no_fixture_twice(sel)
    for pid in (1710, 1557):
        assert (sel["prediction_id"] == pid).sum() <= 1
    psv = sel[sel["prediction_id"] == 1710]
    # the win at 1.40 ranks first; it is under 75%, and there the 88% 1X ranks above the 82% 12
    kept = ["dc1x"] if "75%" in text else ["home"]
    assert list(psv["side"]) == kept
    assert list(sel.loc[sel["prediction_id"] == 1557, "side"]) == kept


def test_the_highest_ranked_selection_is_kept_even_if_a_later_one_has_a_higher_probability(db):
    _seed_fixtures(db, FIXTURES)
    base = _pool_fn(db)

    def reordered(days):                         # the system's order puts PSV's 12 above its 1X
        p = base(days)
        i, j = p.index[p["key"] == "eredivisie:9101:dc12"][0], p.index[p["key"] == "eredivisie:9101:dc1x"][0]
        order = list(p.index)
        order.remove(i)
        order.insert(order.index(j), i)
        return p.loc[order].reset_index(drop=True)
    # from 75%, so that PSV's win (70%), a strong favourite, does not come before both
    p = _run(db, "Show me 20 football selections over 75%, any odds", pool_fn=reordered).proposal
    psv = p.selected[p.selected["match_key"] == "eredivisie:9101"]
    assert list(psv["side"]) == ["dc12"] and float(psv["prob"].iloc[0]) == pytest.approx(0.82)
    codes = dict(zip(p.excluded["key"], p.excluded["reason_code"], strict=True))
    assert codes["eredivisie:9101:dc1x"] == "same_match"         # 88%, but ranked below the kept 12


def test_the_same_teams_on_different_dates_are_different_fixtures(db):
    _seed_fixtures(db, [(3001, "eredivisie", "9301", "2026-12-19T19:00:00Z", "Ajax", "Twente", 0.75, 0.15),
                        (3002, "eredivisie", "9302", "2026-12-21T19:00:00Z", "Ajax", "Twente", 0.75, 0.15)])
    sel = _run(db, "Show me 20 football selections").proposal.selected
    ajax = sel[sel["match"] == "Ajax vs Twente"]
    assert sorted(ajax["match_key"]) == ["eredivisie:9301", "eredivisie:9302"]     # both kept, one row each


def test_the_same_team_names_in_different_competitions_are_different_fixtures(db):
    _seed_fixtures(db, [(3101, "serie_a", "9401", "2026-12-19T19:45:00Z", "Inter", "Milan", 0.74, 0.16),
                        (3102, "ucl", "9402", "2026-12-19T19:45:00Z", "Inter", "Milan", 0.74, 0.16)])
    sel = _run(db, "Show me 20 football selections").proposal.selected
    inter = sel[sel["match"] == "Inter vs Milan"]
    assert sorted(inter["competition"]) == ["Champions League", "Serie A"] and len(inter) == 2


def test_two_records_of_the_same_fixture_count_as_one_match(db):
    """Different prediction ids (and game ids) for one fixture: same sport, competition, teams and date."""
    _seed_fixtures(db, [(1710, "eredivisie", "9101", "2026-12-19T19:00:00Z", "PSV Eindhoven", "PEC Zwolle", 0.70, 0.18),
                        (1711, "eredivisie", "9102", "2026-12-19T19:00:00Z", "PSV  Eindhoven", "pec zwolle", 0.70,
                         0.18)])
    sel = _run(db, "Show me 20 football selections").proposal.selected
    psv = sel[sel["competition"] == "Eredivisie"]
    assert len(psv) == 1


def _many(n, start=4000):
    return [(start + i, "championship", str(start + i), f"2026-12-{19 + i % 3}T{12 + i % 8}:00:00Z", f"Home {i}",
             f"Away {i}", 0.72, 0.16) for i in range(n)]


def test_twenty_requested_selections_are_twenty_unique_fixtures(db):
    _seed_fixtures(db, _many(25))
    p = _run(db, "Show me 20 football selections").proposal
    assert len(p.selected) == 20 and _no_fixture_twice(p.selected)
    assert list(p.selected["rank"]) == sorted(p.selected["rank"])                  # the pool's order
    assert (p.excluded["reason_code"] == "same_match").any()
    assert {c["check"]: c["status"] for c in p.checks}["One selection per match"] == "pass"


def test_twelve_unique_fixtures_give_twelve_selections_not_twenty(db):
    sel0 = _run(db, "Show me 20 football selections").proposal.selected
    _seed_fixtures(db, _many(12 - len(sel0)))                          # with the seeded matches: 12 fixtures in all
    p = _run(db, "Show me 20 football selections").proposal
    assert len(p.selected) == 12 and _no_fixture_twice(p.selected)
    assert any("only 12 qualify" in u for u in p.unmet)
    assert {c["check"]: c["status"] for c in p.checks}["Selection count"] == "warn"


def _ranked_keys(db, text):
    sel = _run(db, text).proposal.selected
    return list(zip(sel["rank"], sel["key"], strict=True))


def test_nba_only_results_are_unchanged(db, monkeypatch):
    texts = ["Show me 3 NBA predictions today", "Give me 2 NBA selections today", "Show me NBA predictions"]
    now = [_ranked_keys(db, t) for t in texts]
    monkeypatch.setattr(PR, "one_selection_per_match", lambda c: c.intent == "proposal")   # the earlier rule
    before = [_ranked_keys(db, t) for t in texts]
    assert now == before and all(now)


def test_mixed_nba_and_football_still_hold_one_selection_per_match(db):
    _seed_fixtures(db, FIXTURES)
    for text in ("Show me 12 NBA and football selections", "Give me 10 NBA and football selections"):
        sel = _run(db, text).proposal.selected
        assert set(sel["sport"]) == {"NBA", "Soccer"} and _no_fixture_twice(sel)


def test_missing_odds_stay_unavailable(db):
    _seed_fixtures(db, FIXTURES)
    p = _run(db, "Show me 20 football selections").proposal
    dc = p.selected[p.selected["side"].isin(["dc1x", "dc12", "dcx2"])]
    assert len(dc) and dc["price"].isna().all()                        # double chance has no stored price
    assert any("have no stored price" in d for d in p.disclosures)


def test_kept_selections_keep_their_ids_markets_probabilities_competitions_and_ranks(db):
    _seed_fixtures(db, FIXTURES)
    pool = R.load_pool(R.window(P.parse("Show me 20 football selections").constraints, now=NOW), now=NOW,
                       pool_fn=_pool_fn(db)).set_index("key")
    sel = _run(db, "Show me 20 football selections at any odds").proposal.selected.set_index("key")
    psv = sel.loc["eredivisie:9101:home"]                               # a strong favourite: its win ranks first
    assert int(psv["prediction_id"]) == 1710 and psv["competition"] == "Eredivisie"
    assert psv["market"] == "PSV Eindhoven to win" and float(psv["prob"]) == pytest.approx(0.70)
    assert int(sel.loc["laliga:9201:home", "prediction_id"]) == 1557
    for k, r in sel.iterrows():
        assert int(r["rank"]) == int(pool.loc[k, "rank"]) and float(r["prob"]) == pytest.approx(pool.loc[k, "prob"])
        assert r["market"] == pool.loc[k, "market"] and r["competition"] == pool.loc[k, "competition"]


def test_deduplication_is_deterministic_and_follows_the_pool_order(db):
    _seed_fixtures(db, FIXTURES + _many(6))
    runs = [list(_run(db, "Show me 20 football selections").proposal.selected["key"]) for _ in range(3)]
    assert runs[0] == runs[1] == runs[2]
    pool = R.load_pool(R.window(P.parse("Show me 20 football selections").constraints, now=NOW), now=NOW,
                       pool_fn=_pool_fn(db))
    p = _run(db, "Show me 20 football selections").proposal
    kept_rank = dict(zip(p.selected["match_key"], p.selected["rank"], strict=True))
    match_of = dict(zip(pool["key"], pool["match_key"], strict=True))
    same = p.excluded[p.excluded["reason_code"] == "same_match"]
    assert len(same)
    for r in same.to_dict("records"):                # every dropped duplicate ranks below the kept row of its match
        assert r["rank"] > kept_rank[match_of[r["key"]]]
    assert list(p.selected["rank"]) == sorted(p.selected["rank"])


def test_an_open_prediction_search_still_lists_every_market(db):
    """Unchanged: without a requested number, a prediction search keeps several markets of one match."""
    _seed_fixtures(db, FIXTURES)
    p = _run(db, "Show me football predictions").proposal
    assert p.constraints.count is None and p.selected["match_key"].duplicated().any()
    assert set(p.selected.loc[p.selected["match_key"] == "eredivisie:9101", "side"]) >= {"dc1x", "dc12", "home"}


# ---------------------------------------------------------------- football markets and their lines
def _screener(rows):
    """Goals-screener pool rows (estimates with no stored prediction record), as accumulator.pool builds them."""
    return pd.DataFrame([{"key": f"{mk}:{side}", "match_key": mk, "sport": "Soccer", "competition": "Premier League",
                          "match": m, "t": pd.Timestamp(t), "market": label, "side": side, "prob": pr,
                          "price": float("nan"), "source": "goals screener"}
                         for mk, m, t, side, label, pr in rows])


SCREENER = _screener([
    ("epl:501", "Arsenal vs Fulham", "2026-12-18T15:00Z", "o05", "Over 0.5", 0.95),
    ("epl:501", "Arsenal vs Fulham", "2026-12-18T15:00Z", "o15", "Over 1.5", 0.86),
    ("epl:504", "Everton vs Burnley", "2026-12-18T19:45Z", "o15", "Over 1.5", 0.81),
    ("epl:503", "Chelsea vs Ipswich", "2026-12-20T15:00Z", "u35", "Under 3.5", 0.78),
    ("epl:502", "Leeds vs Wolves", "2026-12-18T17:30Z", "btts", "Both Teams to Score", 0.72),
])


@pytest.mark.parametrize("text, market, count", [
    ("Show me 10 football selections over 0.5", "goals_o05", 10),
    ("Give me 5 over 1.5 goals selections", "goals_o15", 5),
    ("Show me 8 football selections over 1.5", "goals_o15", 8),
    ("Give me 6 football legs under 3.5", "goals_u35", 6),
    ("Give me 4 legs under 3.5 goals", "goals_u35", 4),
    ("Show me 4 first half over 0.5 selections", "goals_h1o05", 4),
    ("Give me 4 BTTS selections", "btts", 4),
    ("Give me 3 both teams to score selections", "btts", 3),
    ("Give me 5 double chance 1X selections", "dc_1x", 5),
    ("Give me 3 football selections double chance 12", "dc_12", 3),
    ("Give me 3 X2 selections", "dc_x2", 3),
    ("Show me 5 1X2 football selections", "result", 5),
])
def test_market_lines_and_terms_are_read_as_markets(text, market, count):
    c = P.parse(text).constraints
    assert c.markets == (market,) and c.count == count
    assert c.min_odds == c.starts_at and c.max_odds is None and c.min_combined_odds is None and \
        c.max_combined_odds is None                                      # no odds limit but the default
    assert c.min_prob == 0.7                                           # the default, untouched by the line


def test_goals_lines_come_from_the_screeners_own_markets():
    from nba_edge.leagues import goals as G
    labels = {**G.MARKETS, **G.EXTRA}
    for (half, kind, line), side in C.GOAL_LINES.items():
        assert labels[side].lower() == f"{'first-half ' if half == 'first_half' else ''}{kind} {line:g}"
    assert C.GOAL_LINES[("match", "under", 3.5)] == "u35" and ("match", "under", 2.5) not in C.GOAL_LINES


@pytest.mark.parametrize("text, said", [("Give me 5 under 2.5 selections", "Under 2.5"),
                                        ("Give me 3 legs over 3.5 goals", "Over 3.5"),
                                        ("Give me 3 legs over 2 goals", "Over 2")])
def test_a_goals_line_the_predictions_do_not_have_is_named_not_replaced(db, text, said):
    r = P.parse(text)
    assert r.clarification.startswith(f"{said} goals is not a line in the stored predictions")
    assert "Under 3.5" in r.clarification and "no other line was used instead" in r.clarification
    res = _run(db, text)
    assert res.kind == "clarification" and res.proposal is None


@pytest.mark.parametrize("text, max_odds, markets", [
    ("Give me 4 legs under 3.5 goals with maximum odds 1.40", 1.40, ("goals_u35",)),
    ("Give me 3 football selections with odds under 1.5", 1.5, ()),
    ("Give me 3 football selections maximum individual odds 1.35 tomorrow", 1.35, ()),
])
def test_market_lines_are_never_odds_limits(text, max_odds, markets):
    c = P.parse(text).constraints
    assert c.max_odds == pytest.approx(max_odds) and c.markets == markets and c.min_odds == c.starts_at


def test_a_bare_line_that_is_not_a_goals_line_is_asked_about_never_taken_as_odds():
    r = P.parse("Give me 5 selections under 1.5")
    assert "Under 1.5 goals is not a line" in r.clarification and "If you meant odds" in r.clarification
    assert r.constraints is None or r.constraints.max_odds is None


@pytest.mark.parametrize("text, count", [("Give me 5 over 2.5 goals selections", 5), ("Give me 3 legs over 1.5", 3),
                                         ("Give me 6 under 3.5 legs", 6)])
def test_market_lines_are_never_leg_counts(text, count):
    c = P.parse(text).constraints
    assert c.count == count and len(c.markets) == 1


@pytest.mark.parametrize("text, prob, markets", [
    ("Give me 6 selections over 1.5 goals at least 80% probability", 0.80, ("goals_o15",)),
    ("Give me 5 legs over 75%", 0.75, ()),
    ("Give me 5 legs probability over 0.75", 0.75, ()),
])
def test_probability_thresholds_stay_apart_from_market_lines(text, prob, markets):
    c = P.parse(text).constraints
    assert c.min_prob == pytest.approx(prob) and c.markets == markets


@pytest.mark.parametrize("text, sides", [("Give me 3 double chance 1X selections", {"dc1x"}),
                                         ("Give me 3 football selections double chance 12", {"dc12"}),
                                         ("Show me 5 1X2 football selections", {"home", "draw", "away"})])
def test_a_requested_market_returns_exactly_that_market(db, text, sides):
    p = _run(db, text).proposal
    assert len(p.selected) and set(p.selected["side"]) <= sides
    assert p.selected["market"].str.len().gt(0).all()                  # the market is shown on every selection
    other = p.excluded[~p.excluded["key"].str.split(":").str[-1].isin(sides)]
    assert set(other["reason_code"]) <= {"market_not_requested", "sport_not_requested", "below_min_prob",
                                         "outside_dates", "unsupported_sport", "kicked_off"}


def test_a_market_with_only_screener_estimates_is_never_filled_with_another_market(db):
    # no goals prediction saved for these fixtures yet: only the live screener's estimates, which are never offered
    p = _run(db, "Show me 10 football selections over 1.5", pool_fn=_pool_fn(db, SCREENER)).proposal
    assert p.selected.empty                                            # nothing substituted for Over 1.5
    codes = dict(zip(p.excluded["key"], p.excluded["reason_code"], strict=True))
    assert codes["epl:501:o15"] == codes["epl:504:o15"] == "no_record_screener"
    assert codes["epl:501:dc1x"] == "market_not_requested"
    assert codes["epl:501:o05"] in ("no_record_screener", "market_not_requested")   # never selected either way
    assert any("No saved over 1.5 goals prediction qualifies" in u and "No other market was used instead" in u
               for u in p.unmet)


@pytest.mark.parametrize("text, name", [
    ("Give me 4 draw no bet selections", "Draw No Bet"), ("Show me 5 corners picks", "Corners"),
    ("Give me 3 cards selections", "Cards"), ("Give me 4 BTTS no selections", "Both Teams To Score: No"),
    ("Give me 3 half time full time selections", "Half-time/Full-time"),
    ("Give me 3 half-time result selections", "Half-time result"),
    ("Give me 3 home team over 1.5 selections", "Team goals"),
])
def test_unsupported_markets_are_never_fabricated(db, text, name):
    r = P.parse(text)
    assert r.clarification.startswith(f"{name} is not a market in the stored predictions")
    res = _run(db, text)
    assert res.kind == "clarification" and res.proposal is None


@pytest.mark.parametrize("text", ["Show me booking code QWERTY", "Show me booking code ZZZZ9999",
                                  "Walk me through my saved slip with booking code BC12345"])
def test_a_booking_code_is_not_the_cards_market(text):
    assert "Cards is not a market" not in (P.parse(text).clarification or "")


@pytest.mark.parametrize("text,market,sides", [
    ("Remove the over 1.5 goals games and give me 5 legs", "goals_o15", {"o15"}),
    ("Give me 5 legs without BTTS", "btts", {"btts"}),
    ("Give me 3 legs except 1X2", "result", {"home", "draw", "away"}),
    ("Show me football predictions, no double chance, any odds", "double_chance", {"dc1x", "dc12", "dcx2"})])
def test_leaving_out_a_market_never_turns_into_that_market(db, text, market, sides):
    """It was asked about before; now it is left out, and the reason is listed."""
    c = P.parse(text).constraints
    assert (c.markets, c.not_markets) == ((), (market,))
    p = _run(db, text).proposal
    football = p.selected[p.selected["sport"] == "Soccer"]
    assert len(p.selected) and not set(football["side"]) & sides
    gone = p.excluded[p.excluded["reason_code"] == "market_left_out"]
    assert {key.rpartition(":")[2] for key in gone["key"]} <= sides and set(gone["sport"]) <= {"Soccer"}
    assert len(gone) or market in ("goals_o15", "btts")          # the made-up day has no such pick likely enough


@pytest.mark.parametrize("text", ["Show me 6 football selections double chance",
                                  "Show me 8 football selections 1X2 and double chance",
                                  "Give me 6 football selections 1X2 and double chance"])
def test_several_markets_of_one_match_never_give_that_match_twice(db, text):
    _seed_fixtures(db, FIXTURES)
    p = _run(db, text).proposal
    assert len(p.selected) and _no_fixture_twice(p.selected)
    assert (p.excluded["reason_code"] == "same_match").any()


@pytest.mark.parametrize("text", ["Show me 3 NBA predictions today", "Give me 2 NBA selections today",
                                  "Show me 6 NBA and football selections", "Give me 4 NBA and football selections",
                                  "Give me 3 football selections maximum odds 1.35 today"])
def test_requests_without_market_words_are_unchanged(db, monkeypatch, text):
    before = _run(db, text).proposal
    monkeypatch.setattr(P, "_football_markets", lambda t, asks: [])   # no market reading at all
    after = _run(db, text).proposal
    assert before.constraints == after.constraints
    assert list(before.selected["key"]) == list(after.selected["key"])


def test_odds_and_accumulator_constraints_still_work_beside_a_market():
    c = P.parse("Give me 6 legs minimum combined odds 10 over 1.5 goals for the next 3 days").constraints
    assert (c.count, c.min_combined_odds, c.days, c.markets) == (6, 10.0, 3, ("goals_o15",))
    c = P.parse("Give me 4 football legs under 3.5 goals maximum individual odds 1.40 tomorrow").constraints
    assert (c.count, c.max_odds, c.scope, c.sports, c.markets) == (4, 1.40, "tomorrow", ("Soccer",), ("goals_u35",))


@pytest.mark.parametrize("text", ["Delete my over 1.5 accumulator", "Delete my BTTS accumulator",
                                  "Cancel my double chance slip", "Delete my under 3.5 goals acca",
                                  "Change my latest slip to over 2.5 goals",
                                  "Show me my latest accumulator and swap leg 2 for BTTS"])
def test_read_only_protection_holds_with_market_words(db, text):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "clarification" and res.clarification.startswith("The operator is read-only")
    assert res.saved is None and res.walkthrough is None and res.proposal is None


def _postpone(db, game_id):
    with sqlite3.connect(db) as con:
        con.execute("UPDATE league_games SET status='postponed' WHERE game_id=?", (game_id,))


def test_behaviour3_failed_check_is_excluded_and_replaced(db):
    before = _run(db, "Give me 3 football selections at any odds").proposal
    assert "epl:504" in set(before.selected["match_key"])
    _postpone(db, "504")
    p = _run(db, "Give me 3 football selections at any odds").proposal
    assert "epl:504" not in set(p.selected["match_key"])               # never enters the accumulator
    ex = p.excluded.set_index("key")
    assert ex.loc["epl:504:dc1x", "reason_code"] == "failed_check"
    assert "postponed" in ex.loc["epl:504:dc1x", "reason"]             # the exact reason
    assert len(p.selected) == 3 and "epl:503" in set(p.selected["match_key"])   # next qualifying leg took its place
    ranks = list(p.selected["rank"])
    assert ranks == sorted(ranks)                                      # still the pool's own order
    assert p.status != "failed"
    assert any("failed a mandatory check" in d for d in p.disclosures)
    # prediction searches drop failing legs too
    s = _run(db, "Show me football predictions today").proposal
    assert "epl:504" not in set(s.selected["match_key"])


def test_behaviour3_finished_or_settled_fixture_is_excluded(db):
    with sqlite3.connect(db) as con:
        con.execute("UPDATE fixtures SET status='final' WHERE game_id='0022600104'")
    p = _run(db, "Give me 2 NBA selections at any odds").proposal
    assert "nba:0022600104:pick" not in set(p.selected["key"])
    row = p.excluded.set_index("key").loc["nba:0022600104:pick"]
    assert row["reason_code"] == "failed_check" and "finished" in row["reason"]


def test_behaviour3_mandatory_checks_fail_closed(db, monkeypatch):
    from nba_edge import acc_quality as Q

    def broken(*a, **k):
        raise RuntimeError("fixture list unreadable")
    monkeypatch.setattr(Q, "check_legs", broken)
    p = _run(db, "Give me 3 selections").proposal
    assert p.selected.empty and p.status == "empty"
    assert set(p.excluded["reason_code"]) >= {"checks_unavailable"}
    assert "fixture list unreadable" in p.excluded[p.excluded["reason_code"] == "checks_unavailable"]["reason"].iloc[0]


def test_behaviour4_nba_without_price_only_excluded_under_odds_filters(db):
    unpriced = _pool_fn(db, unpriced_nba=True)
    with_filter = _run(db, "Show me NBA predictions today maximum odds 1.35", pool_fn=unpriced).proposal
    assert with_filter.selected.empty
    assert set(with_filter.excluded.set_index("key").loc[["nba:0022600101:pick", "nba:0022600104:pick"],
                                                          "reason_code"]) == {"no_price"}
    target = _run(db, "Give me 2 NBA selections minimum combined odds 1.5", pool_fn=unpriced).proposal
    assert target.selected.empty
    without = _run(db, "Show me NBA predictions today", pool_fn=unpriced).proposal
    assert set(without.selected["key"]) == {"nba:0022600101:pick", "nba:0022600104:pick"}


# ---------------------------------------------------------------- phase 1.1: price traceability, football confidence
def test_nba_price_is_traced_to_the_exact_stored_quote(db):
    p = _run(db, "Show me NBA predictions minimum odds 1.1").proposal
    sel = p.selected.set_index("key")
    for key, (book, price) in {"nba:0022600101:pick": ("BookB", 1.25), "nba:0022600104:pick": ("BookA", 1.12),
                               "nba:0022600102:pick": ("BookA", 1.40)}.items():
        r = sel.loc[key]
        assert r["price"] == pytest.approx(price) and r["price_bookmaker"] == book
        with sqlite3.connect(db) as con:
            stored = con.execute("SELECT bookmaker, decimal_odds, selection FROM market_quotes WHERE quote_id=?",
                                 (int(r["price_quote_id"]),)).fetchone()
        assert stored[0] == book and stored[1] == pytest.approx(price) and stored[2] == r["side"]
        assert f"stored quote #{int(r['price_quote_id'])}" in r["price_source"] and book in r["why"]


def test_nba_price_not_in_the_stored_quotes_is_excluded(db):
    fake = {"nba:0022600101:pick": 1.31}               # no bookmaker quote holds 1.31
    p = _run(db, "Show me NBA predictions today", pool_fn=_pool_fn(db, prices=fake)).proposal
    assert "nba:0022600101:pick" not in set(p.selected["key"])
    row = p.excluded.set_index("key").loc["nba:0022600101:pick"]
    assert row["reason_code"] == "record_mismatch" and "stored NBA bookmaker quotes" in row["reason"]


def test_football_price_is_traced_to_its_prediction_record(db):
    p = _run(db, "Show me football match winners today minimum odds 1.1").proposal
    r = p.selected.set_index("key").loc["epl:501:home"]
    assert r["price"] == pytest.approx(1.30) and r["price_bookmaker"] == "DraftKings"
    assert f"prediction #{int(r['prediction_id'])} (ml_home)" in r["price_source"]


def test_football_confidence_is_the_terminal_label(db):
    from nba_edge import terminal as T
    term = T.football_predictions(NOW.date(), NOW.date(), db_path=db).set_index("game_id")["confidence"]
    p = _run(db, "Show me football predictions today at least 60% probability").proposal
    assert len(p.selected)
    for r in p.selected.to_dict("records"):
        assert r["confidence"] == term[r["match_key"].split(":")[1]]          # exactly the Terminal's label
        assert r["confidence_basis"].startswith("Terminal label for the match pick")
    leeds = p.selected[p.selected["match_key"] == "epl:502"].iloc[0]       # the 80% double chance of a 55% pick
    assert leeds["side"] == "dc1x" and leeds["confidence"] == "moderate" and "Leeds, 55%" in leeds["confidence_basis"]
    assert any("match pick" in d for d in p.disclosures)
    nba = _run(db, "Show me NBA predictions today").proposal.selected.set_index("key")
    assert nba.loc["nba:0022600101:pick", "confidence"] == "strong"          # stored NBA label, unchanged
    t = E.selected_table(p)
    assert {"Price source", "Confidence", "Confidence basis"} <= set(t.columns)


def test_markets_filter(db):
    p = _run(db, "Show me football match winners today").proposal
    assert set(p.selected["side"]) <= {"home", "away"}


# ---------------------------------------------------------------- counts, targets, combined odds
def test_shortfall_is_reported_never_filled(db):
    res = _run(db, "Give me 12 NBA and football selections today, minimum combined odds 10.00 and maximum "
                   "individual odds 1.35")
    p = res.proposal
    assert 0 < len(p.selected) < 12
    assert any(f"only {len(p.selected)}" in u and "No selections were added" in u for u in p.unmet)
    assert p.combined["target"] == "not_met"
    assert any("not changed to reach it" in u for u in p.unmet)
    assert set(p.selected["key"]) <= set(_pool_fn(db)(1)["key"])        # nothing synthetic
    assert p.status == "verified_with_disclosures"


def test_count_truncates_in_pool_order(db):
    p = _run(db, "Give me 2 selections").proposal
    assert len(p.selected) == 2 and p.qualifying > 2
    assert (p.excluded["reason_code"] == "beyond_count").sum() == p.qualifying - 2


def test_combined_odds_are_checked_independently(db):
    p = _run(db, "Give me 3 selections minimum odds 1.1 minimum combined odds 1.3").proposal
    prices = list(p.selected["price"])
    assert p.combined["independent_price"] == pytest.approx(math.prod(prices))
    assert p.combined["price"] == pytest.approx(math.prod(prices)) and p.combined["agree"] is True
    assert p.combined["prob"] == pytest.approx(math.prod(p.selected["prob"]))
    assert any(c["check"] == "Combined odds arithmetic" and c["status"] == "pass" for c in p.checks)


def test_combined_target_met_and_maximum(db):
    p = _run(db, "Give me 2 selections minimum combined odds 1.2 minimum odds 1.1").proposal
    assert p.combined["target"] == "met"
    p2 = _run(db, "Give me 3 selections maximum combined odds 1.5 minimum odds 1.1").proposal
    assert p2.combined["target"] == "not_met" and len(p2.selected) == 3     # selections unchanged


def test_unpriced_selection_blocks_the_combined_price(db):
    p = _run(db, "Give me 3 football selections today", pool_fn=_pool_fn(db, unpriced_nba=True)).proposal
    assert p.selected["price"].isna().any() and p.combined["independent_price"] is None
    assert any("no stored price" in d for d in p.disclosures)


def test_empty_pool(db_path):
    p = E.run("Give me 5 selections today", now=NOW, db_path=db_path, pool_fn=lambda d: A.pool(d, NOW, db_path)).proposal
    assert p.pool_rows == 0 and p.selected.empty and p.status == "empty"
    assert "no upcoming selections" in E.headline(p)
    assert any("only 0" in u for u in p.unmet)


def test_expired_fixture_is_never_presented_as_upcoming(db):
    pool = _pool_fn(db)(5)                         # read at 10:00; Arsenal kicks off 15:00
    later = datetime(2026, 12, 18, 16, 0, tzinfo=UTC)
    p = E.run("Show me football predictions today", now=later, db_path=db, pool_fn=lambda d: pool).proposal
    assert not p.selected["match_key"].eq("epl:501").any()
    assert p.excluded.set_index("key").loc["epl:501:dc1x", "reason_code"] == "kicked_off"
    assert (p.selected["t"] > pd.Timestamp(later)).all()


def test_stale_prediction_is_disclosed(db, monkeypatch):
    monkeypatch.setenv("NBA_EDGE_ACC_PREDICTION_MAX_AGE_HOURS", "1")
    from nba_edge import acc_quality as Q
    monkeypatch.setattr(Q, "prediction_max_age_hours", lambda: 1.0)
    p = _run(db, "Show me NBA predictions today").proposal
    fresh = next(c for c in p.checks if c["check"] == "Data freshness")
    assert fresh["status"] == "warn" and "hours old" in fresh["note"]
    assert any("stale" in d for d in p.disclosures) and p.status == "verified_with_disclosures"


def test_missing_model_probability_is_excluded(db):
    def f(days):
        p = _pool_fn(db)(days)
        p.loc[p["key"] == "nba:0022600104:pick", "prob"] = float("nan")
        return p
    p = _run(db, "Show me NBA predictions today", pool_fn=f).proposal
    assert dict(zip(p.excluded["key"], p.excluded["reason_code"]))["nba:0022600104:pick"] == "invalid_prob"


def test_unsupported_pool_sports_are_excluded(db):
    extra = pd.DataFrame([{"key": "nhl:77:pick", "match_key": "nhl:77", "sport": "NHL", "competition": "NHL",
                           "match": "A @ B", "t": pd.Timestamp("2026-12-18T23:00Z"), "market": "B to win",
                           "side": "home", "prob": 0.99, "price": 1.1, "source": "model"}])
    p = _run(db, "Give me 3 selections today", pool_fn=_pool_fn(db, extra)).proposal
    assert "nhl:77:pick" not in set(p.selected["key"])
    assert p.excluded.set_index("key").loc["nhl:77:pick", "reason_code"] == "unsupported_sport"


def test_validation_checks_and_mixed_slip_rules_pass(db):
    p = _run(db, "Give me 4 selections minimum odds 1.1").proposal
    status = {c["check"]: c["status"] for c in p.checks}
    for k in ("Exists in the system pool", "Traceable prediction record", "Within requested dates", "Not kicked off",
              "Odds present and valid", "Individual odds limits", "One selection per match", "Supported sports only",
              "Combined odds arithmetic", "Mixed-slip rules", "Fixture, start time and settlement"):
        assert status[k] == "pass", (k, p.checks)
    assert p.status in ("verified", "verified_with_disclosures")
    assert any("NOT live SportyBet odds" in d for d in p.disclosures)


# ---------------------------------------------------------------- saved slips (read-only)
def test_saved_and_walkthrough_read_only(db):
    acc = [{"id": "a1", "name": "Friday", "created_at": "2026-12-17T10:00:00+00:00", "prob": 0.5, "price": 2.0,
            "legs": [{"key": "epl:501:home", "match_key": "epl:501", "sport": "Soccer", "competition": "EPL",
                      "match": "Arsenal vs Fulham", "t": "2026-12-18T15:00:00+00:00", "market": "Arsenal to win",
                      "side": "home", "prob": 0.72, "price": 1.30}]}]
    loaders = {"load_accumulators": lambda: acc, "load_mixed": lambda: []}
    res = _run(db, "Show me my saved accumulator", saved_loaders=loaders)
    assert res.kind == "saved" and res.saved["accumulators"][0]["legs"][0]["status"] == "pending"
    walk = _run(db, "Walk through my accumulator", saved_loaders=loaders)
    assert walk.kind == "walkthrough" and "Friday" in walk.walkthrough_title
    assert "Arsenal vs Fulham" in walk.walkthrough[0] and "72.0%" in walk.walkthrough[0]
    broken = _run(db, "Show me my saved accumulator",
                  saved_loaders={"load_accumulators": lambda: 1 / 0, "load_mixed": lambda: []})
    assert "ZeroDivisionError" in broken.saved["errors"]["accumulators"]
    assert SV.latest({"accumulators": [], "mixed": []}) is None



def test_walkthrough_says_when_storage_cannot_be_read(db):
    def broken():
        raise RuntimeError("NBA_EDGE_STORAGE_REPO is not set")
    both = _run(db, "Walk through my accumulator", saved_loaders={"load_accumulators": broken, "load_mixed": broken})
    assert both.walkthrough == [] and "No saved accumulator or mixed slip was found" not in both.walkthrough_title
    assert both.walkthrough_title.startswith("No walkthrough available: saved accumulators and mixed slips could "
                                             "not be read")
    one = _run(db, "Walk through my accumulator", saved_loaders={"load_accumulators": broken, "load_mixed": lambda: []})
    assert "saved accumulators could not be read" in one.walkthrough_title
    empty = _run(db, "Walk through my accumulator", saved_loaders={"load_accumulators": lambda: [],
                                                                  "load_mixed": lambda: []})
    assert empty.walkthrough_title == "No saved accumulator or mixed slip was found."
    acc = [{"id": "a1", "name": "Friday", "created_at": "2026-12-17T10:00:00+00:00", "prob": 0.72, "price": 1.3,
            "legs": [{"key": "epl:501:home", "match_key": "epl:501", "sport": "Soccer", "competition": "EPL",
                      "match": "Arsenal vs Fulham", "t": "2026-12-18T15:00:00+00:00", "market": "Arsenal to win",
                      "side": "home", "prob": 0.72, "price": 1.30}]}]
    partial = _run(db, "Walk through my accumulator", saved_loaders={"load_accumulators": lambda: acc,
                                                                    "load_mixed": broken})
    assert "Friday" in partial.walkthrough_title
    assert "saved mixed slips could not be read" in partial.walkthrough[-1]



# ---------------------------------------------------------------- a particular saved slip (never the latest instead)
def _slip(sid, created, n, name=None, base=0):
    return {"id": sid, "name": name or f"{n}-leg accumulator", "created_at": created, "prob": 0.5, "price": 2.0,
            "legs": [{"key": f"epl:{900 + base + i}:home", "match_key": f"epl:{900 + base + i}", "sport": "Soccer",
                      "competition": "EPL", "match": f"Team {base + i} vs Rival {base + i}",
                      "t": "2026-12-13T15:00:00+00:00", "market": f"Team {base + i} to win", "side": "home",
                      "prob": 0.8, "price": 1.25} for i in range(n)]}


OLD4 = _slip("a1b2c3d4e5f6", "2026-12-12T07:59:00+00:00", 4, base=0)
EVENING4 = _slip("0f1e2d3c4b5a", "2026-12-12T18:20:00+00:00", 4, base=10)
NEW20 = _slip("9a8b7c6d5e4f", "2026-12-17T21:10:00+00:00", 20, base=100)


def _saved(accs, mixed=None):
    return {"load_accumulators": lambda: accs, "load_mixed": lambda: mixed or []}


def test_walkthrough_latest_saved_slip_when_none_is_named(db):
    res = _run(db, "Walk me through my saved accumulator", saved_loaders=_saved([OLD4, NEW20]))
    assert res.saved_status == "latest" and res.saved_filter is None
    assert res.walkthrough_title.startswith("Your latest saved accumulator: 20-leg accumulator, saved 2026-12-17 21:10")
    assert len(res.walkthrough) == 20
    assert _run(db, "Walk me through my last accumulator", saved_loaders=_saved([OLD4, NEW20])).saved_status == "latest"


def test_walkthrough_specific_saved_slip_by_date(db):
    res = _run(db, "Walk me through my accumulator saved on 12 December 2026", saved_loaders=_saved([OLD4, NEW20]))
    assert res.saved_status == "match" and "saved on 12 December 2026" in res.saved_filter
    assert "2026-12-12 07:59" in res.walkthrough_title and "20-leg" not in res.walkthrough_title
    assert len(res.walkthrough) == 4 and not any("Team 100" in line for line in res.walkthrough)
    for text in ("Walk me through my accumulator from December 12th",
                 "Walk me through the accumulator saved on 2026-12-12",
                 "Walk me through my accumulator saved yesterday"):
        r = _run(db, text, saved_loaders=_saved([OLD4, _slip("b" * 12, "2026-12-17T08:00:00+00:00", 3, base=50)]))
        assert r.saved_status == "match", text
        want = "2026-12-17 08:00" if "yesterday" in text else "2026-12-12 07:59"
        assert want in r.walkthrough_title, text


def test_walkthrough_specific_saved_slip_by_leg_count_date_and_time(db):
    accs = [OLD4, EVENING4, NEW20]
    text = "Walk me through the 4-leg accumulator saved on 12 December 2026 at 07:59 UTC."
    res = _run(db, text, saved_loaders=_saved(accs))
    assert res.kind == "walkthrough" and res.saved_status == "match"
    assert res.walkthrough_title.startswith("Saved accumulator matching your request (saved on 12 December 2026, at "
                                            "07:59 UTC (Ghana time), 4 legs)")
    assert "2026-12-12 07:59" in res.walkthrough_title and len(res.walkthrough) == 4
    assert not any("Team 100" in line for line in res.walkthrough)           # never the 20-leg latest slip
    assert _run(db, "Walk me through my accumulator saved on 12 December at 6:20pm",
                saved_loaders=_saved(accs)).walkthrough_title.count("2026-12-12 18:20") == 1
    assert _run(db, "Walk me through the accumulator with ID a1b2c3d4e5f6",
                saved_loaders=_saved(accs)).saved_status == "match"
    latest4 = _run(db, "Walk me through my latest 4-leg accumulator", saved_loaders=_saved(accs))
    assert latest4.saved_status == "match" and "2026-12-12 18:20" in latest4.walkthrough_title


def test_walkthrough_missing_saved_slip_is_never_replaced_by_the_latest(db):
    accs = [OLD4, EVENING4, NEW20]
    for text in ("Walk me through the 5-leg accumulator saved on 12 December 2026",
                 "Walk me through my accumulator saved on 3 December 2026",
                 "Walk me through the 4-leg accumulator saved on 12 December 2026 at 09:00 UTC"):
        res = _run(db, text, saved_loaders=_saved(accs))
        assert res.saved_status == "none" and res.walkthrough == [], text
        assert res.walkthrough_title.startswith("No saved slip matches your request"), text
        assert "Nothing else was shown in its place" in res.walkthrough_title
        assert "latest" not in res.walkthrough_title.lower()
    near = _run(db, "Walk me through the 5-leg accumulator saved on 12 December 2026", saved_loaders=_saved(accs))
    assert [s["id"] for _k, s in near.saved_matches] == [EVENING4["id"], OLD4["id"]]   # same date, newest first
    empty = _run(db, "Walk me through my accumulator saved on 12 December", saved_loaders=_saved([]))
    assert empty.saved_status == "empty" and empty.walkthrough == [] and "none matches" in empty.walkthrough_title


def test_walkthrough_ambiguous_saved_slip_asks_which_one(db):
    res = _run(db, "Walk me through the 4-leg accumulator saved on 12 December 2026",
               saved_loaders=_saved([OLD4, EVENING4, NEW20]))
    assert res.saved_status == "ambiguous" and res.walkthrough == []
    assert res.walkthrough_title.startswith("2 saved slips match your request") and "Which one" in res.walkthrough_title
    assert {s["id"] for _k, s in res.saved_matches} == {OLD4["id"], EVENING4["id"]}


def test_specific_saved_slip_with_partly_unreadable_storage(db):
    def broken():
        raise RuntimeError("storage unreachable")
    miss = _run(db, "Walk me through the 4-leg accumulator saved on 12 December 2026 at 07:59",
                saved_loaders={"load_accumulators": lambda: [NEW20], "load_mixed": broken})
    assert miss.saved_status == "none" and miss.walkthrough_title.startswith("No saved slip that could be read")
    assert any("saved mixed slips could not be read, so a matching slip may be among them" in x
               for x in miss.walkthrough)
    hit = _run(db, "Walk me through the 4-leg accumulator saved on 12 December 2026 at 07:59",
               saved_loaders={"load_accumulators": lambda: [OLD4, NEW20], "load_mixed": broken})
    assert hit.saved_status == "match" and any("another slip matching your request may exist" in x
                                               for x in hit.walkthrough)


def test_specific_mixed_slip_by_date(db):
    mixed = {"id": "c0ffee123456", "bookmaker": "SportyBet", "booking_code": "BC12345", "created_at":
             "2026-12-12T07:59:00+00:00", "stake": 10, "legs": OLD4["legs"][:3]}
    res = _run(db, "Walk me through my mixed slip saved on 12 December 2026",
               saved_loaders={"load_accumulators": lambda: [OLD4, NEW20], "load_mixed": lambda: [mixed]})
    assert res.saved_status == "match" and res.walkthrough_title.startswith("Saved mixed slip matching your request")
    assert len(res.walkthrough) == 3
    code = _run(db, "Walk me through my saved slip with booking code BC12345",
                saved_loaders={"load_accumulators": lambda: [OLD4, NEW20], "load_mixed": lambda: [mixed]})
    assert code.saved_status == "match" and "mixed slip" in code.walkthrough_title


def test_saved_listing_filters_to_the_named_slips(db):
    res = _run(db, "Show me my saved accumulators from 12 December", saved_loaders=_saved([OLD4, EVENING4, NEW20]))
    assert res.kind == "saved" and [s["id"] for s in res.saved["accumulators"]] == [OLD4["id"], EVENING4["id"]]
    assert any("Showing only saved slips that match" in n for n in res.notes)
    none = _run(db, "Show me my saved accumulators from 1 December", saved_loaders=_saved([OLD4, NEW20]))
    assert none.saved["accumulators"] == [] and none.saved_status == "none"
    every = _run(db, "Show me my saved accumulators", saved_loaders=_saved([OLD4, NEW20]))
    assert len(every.saved["accumulators"]) == 2 and every.saved_filter is None


@pytest.mark.parametrize("text, asks", [
    ("Walk me through the accumulator from 12/12", "month as a word"),
    ("Walk me through my accumulator saved at 07:59 EST", "UTC"),
    ("Walk me through my accumulator saved last Friday", "date rather than a weekday"),
    ("Show me my saved accumulator 7", "could not tell what 7 refers to"),
    ("Walk me through my accumulator saved on 12 December and 13 December", "one date"),
    ("Walk me through my accumulator saved on 31 February", "not a real calendar date"),
    ("Walk me through my accumulator saved at 25:10", "not valid"),
])
def test_unclear_saved_slip_details_are_asked_about(db, text, asks):
    res = _run(db, text, saved_loaders=_saved([OLD4, NEW20]))
    assert res.kind == "clarification" and asks in res.clarification
    assert res.walkthrough is None and res.saved is None                 # nothing shown in its place


MIX_BC = {"id": "c0ffee123456", "bookmaker": "SportyBet", "booking_code": "BC12345",
          "created_at": "2026-12-11T09:00:00+00:00", "stake": 10, "legs": _slip("x", "", 3, base=200)["legs"]}
MIX_QW = {"id": "beef00112233", "bookmaker": "SportyBet", "booking_code": "QWERTY",
          "created_at": "2026-12-16T09:00:00+00:00", "stake": 10, "legs": _slip("y", "", 2, base=300)["legs"]}


@pytest.mark.parametrize("text, asks", [
    ("Walk me through my accumulator from December", "day as well as the month"),
    ("Walk me through my accumulator saved in December 2026", "day as well as the month"),
    ("Walk me through my four-leg accumulator", "number 'four' in digits"),
    ("Walk me through my oldest accumulator", "by 'oldest'"),
    ("Walk me through the first accumulator I saved", "by 'first'"),
    ("Walk me through my previous accumulator", "by 'previous'"),
    ("Walk me through my second last accumulator", "by 'second'"),
    ("Walk me through the accumulator saved before 12 December", "by 'before'"),
    ("Walk me through the earliest slip I saved", "by 'earliest'"),
    ("Walk me through the accumulator I saved last night", "rather than 'last night'"),
    ("Walk me through the accumulator I saved this morning", "rather than 'morning'"),
    ("Walk me through the accumulator I saved tonight", "rather than 'tonight'"),
    ("Walk me through the accumulator called Friday", "cannot be looked up by name"),
    ("Walk me through my accumulator named Evening", "cannot be looked up by name"),
    ("Walk me through my saved slip with booking code", "straight after the words"),
])
def test_unresolved_descriptions_are_asked_about_never_answered_with_the_latest(db, text, asks):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "clarification" and asks in res.clarification, res.clarification
    assert res.walkthrough is None and res.saved is None                 # no slip of any kind was shown


def test_last_means_latest_only_without_a_time_word(db):
    res = _run(db, "Walk me through my last accumulator", saved_loaders=_saved([OLD4, NEW20]))
    assert res.saved_status == "latest" and "2026-12-17 21:10" in res.walkthrough_title
    assert _run(db, "Walk me through the slip I saved last week",
                saved_loaders=_saved([OLD4, NEW20])).kind == "clarification"
    # "the one" is a pronoun, not the number one
    one = _run(db, "Walk me through the one I saved on 12 December 2026 at 07:59", saved_loaders=_saved([OLD4, NEW20]))
    assert one.saved_status == "match" and "2026-12-12 07:59" in one.walkthrough_title


def test_letter_only_booking_code_after_the_words_booking_code(db):
    for text in ("Walk me through my saved slip with booking code QWERTY",
                 "Walk me through my saved slip, booking code is QWERTY"):
        res = _run(db, text, saved_loaders=_saved([OLD4, NEW20], [MIX_BC, MIX_QW]))
        assert res.saved_status == "match" and "QWERTY, saved 2026-12-16 09:00" in res.walkthrough_title, text
        assert len(res.walkthrough) == 2 and all("Team 30" in line for line in res.walkthrough)
    # letters only without "booking code" is not taken as an ID
    assert _run(db, "Walk me through my saved slip with booking code BC12345",
                saved_loaders=_saved([OLD4], [MIX_BC, MIX_QW])).walkthrough_title.count("BC12345") >= 1


def test_my_mixed_slip_is_the_latest_mixed_slip(db):
    loaders = _saved([OLD4, NEW20], [MIX_BC, MIX_QW])
    for text in ("Walk me through my mixed slip", "Walk me through my latest mixed slip"):
        res = _run(db, text, saved_loaders=loaders)
        assert res.saved_status == "latest", text
        assert res.walkthrough_title.startswith("Your latest saved mixed slip, saved 2026-12-16 09:00")
        assert len(res.walkthrough) == 2 and not any("Team 10" in x for x in res.walkthrough)   # never the 20-leg
    listing = _run(db, "Show me my saved mixed slips", saved_loaders=loaders)
    assert listing.saved["accumulators"] == [] and {s["id"] for s in listing.saved["mixed"]} == {MIX_BC["id"],
                                                                                                 MIX_QW["id"]}
    none = _run(db, "Walk me through my mixed slip", saved_loaders=_saved([OLD4, NEW20], []))
    assert none.saved_status == "empty" and none.walkthrough_title == "No saved mixed slip was found."


def test_several_matches_example_fits_the_slip_type(db):
    twin = {**MIX_BC, "id": "c0ffee654321", "booking_code": "BC99999", "created_at": "2026-12-11T15:00:00+00:00"}
    mixed = _run(db, "Walk me through my mixed slip saved on 11 December 2026",
                 saved_loaders=_saved([OLD4], [MIX_BC, twin]))
    assert mixed.saved_status == "ambiguous"
    assert "'Walk me through the mixed slip with booking code BC99999'" in mixed.walkthrough_title
    acc = _run(db, "Walk me through my accumulator saved on 12 December 2026",
               saved_loaders=_saved([OLD4, EVENING4]))
    assert f"'Walk me through the accumulator with ID {EVENING4['id']}'" in acc.walkthrough_title


def test_saved_query_schema_is_strict():
    q = C.from_dict({"intent": "walkthrough", "saved_query": {"month": 12, "day": 12, "legs": 4, "time": "07:59"}})
    assert q.saved_query == C.SavedQuery(month=12, day=12, legs=4, time="07:59") and q.saved_query.specific
    for bad in ({"intent": "walkthrough", "saved_query": {"colour": "red"}},
                {"intent": "list", "saved_query": {"legs": 4}},
                {"intent": "walkthrough", "saved_query": {"month": 2, "day": 30}},
                {"intent": "walkthrough", "saved_query": {"time": "7:59"}},
                {"intent": "walkthrough", "saved_query": {"legs": True}}):
        with pytest.raises(C.ConstraintError):
            C.from_dict(bad)
    assert P.parse("Give me 4 football selections").constraints.saved_query is None   # proposals are unchanged


def test_page_walkthrough_of_a_specific_saved_slip(_page_env, monkeypatch):
    from nba_edge import accumulator as acc
    from nba_edge import mixed_slip_store as store
    monkeypatch.setattr(acc, "load_slips", lambda *a, **k: [OLD4, EVENING4, NEW20])
    monkeypatch.setattr(store, "load", lambda *a, **k: [])
    at = _page_run("Walk me through the 4-leg accumulator saved on 12 December 2026 at 07:59 UTC.")
    heads = [h.value for h in at.subheader]
    assert any("2026-12-12 07:59" in h for h in heads) and not any("20-leg" in h for h in heads)
    body = "\n".join(m.value for m in at.markdown)
    assert "Team 0 vs Rival 0" in body and "Team 100" not in body
    at = _page_run("Walk me through the 4-leg accumulator saved on 12 December 2026")
    assert any("2 saved slips match" in w.value for w in at.warning) and at.dataframe
    assert "Team 0 vs Rival 0" not in "\n".join(m.value for m in at.markdown)


# ---------------------------------------------------------------- "the latest slip" and unnamed slips
MIX_NEWEST = {**MIX_QW, "id": "feed00998877", "booking_code": "NEWEST", "created_at": "2026-12-18T09:00:00+00:00"}
LATEST_WORDING = ("The latest slip", "Latest slip", "Show the latest slip", "My latest slip", "My newest accumulator",
                  "My most recent mixed slip")


@pytest.mark.parametrize("text", LATEST_WORDING)
def test_latest_slip_wording_is_a_saved_slip_never_a_new_proposal(db, text):
    assert P.parse(text).constraints.intent == "walkthrough"
    res = _run(db, text, saved_loaders=_saved([OLD4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "walkthrough" and res.saved_status == "latest", res.clarification
    assert res.clarification is None and res.proposal is None and res.walkthrough


@pytest.mark.parametrize("text, newest, legs", [
    # the newest overall is the 20-leg accumulator (17 Dec) unless a newer mixed slip exists
    ("The latest slip", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10", 20),
    ("Latest slip", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10", 20),
    ("Show the latest slip", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10", 20),
    ("My latest slip", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10", 20),
    ("My newest accumulator", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10", 20),
    ("My most recent mixed slip", "mixed slip, saved 2026-12-16 09:00", 2),      # an older mixed slip, not the acca
])
def test_latest_slip_selection_by_type(db, text, newest, legs):
    res = _run(db, text, saved_loaders=_saved([OLD4, NEW20], [MIX_BC, MIX_QW]))
    assert res.walkthrough_title.startswith(f"Your latest saved {newest}"), res.walkthrough_title
    assert len(res.walkthrough) == legs


def test_latest_accumulator_skips_a_newer_mixed_slip_but_latest_slip_does_not(db):
    loaders = _saved([OLD4, NEW20], [MIX_BC, MIX_NEWEST])                  # the mixed slip is newest overall
    for text in ("My newest accumulator", "My last accumulator", "Walk me through my latest accumulator"):
        res = _run(db, text, saved_loaders=loaders)
        assert res.walkthrough_title.startswith("Your latest saved accumulator: 20-leg accumulator"), text
    for text in ("The latest slip", "My latest slip"):
        res = _run(db, text, saved_loaders=loaders)
        assert res.walkthrough_title.startswith("Your latest saved mixed slip, saved 2026-12-18 09:00"), text
    mixed = _run(db, "My most recent mixed slip", saved_loaders=_saved([OLD4, NEW20], [MIX_BC]))
    assert mixed.walkthrough_title.startswith("Your latest saved mixed slip, saved 2026-12-11 09:00")
    none = _run(db, "My newest accumulator", saved_loaders=_saved([], [MIX_NEWEST]))
    assert none.saved_status == "empty" and none.walkthrough_title == "No saved accumulator was found."
    assert _run(db, "My most recent mixed slip", saved_loaders=_saved([NEW20], [])).walkthrough_title == \
        "No saved mixed slip was found."


@pytest.mark.parametrize("text, kind, count", [
    ("Show me NBA predictions from the last 3 days", "list", None),
    ("Show me predictions for the last 7 days", "list", None),
    ("Show me the latest predictions", "list", None),
    ("Show me the most recent NBA predictions", "list", None),
    ("Find the newest system predictions between 1.10 and 1.35", "list", None),
    ("Give me 5 selections from the last 3 days", "proposal", 5),
    ("Give me my last 4 football selections", "proposal", 4),
    ("Give me the latest 6 NBA selections", "proposal", 6),
])
def test_latest_words_in_prediction_requests_are_unchanged(text, kind, count):
    c = P.parse(text).constraints
    assert c.intent == kind and c.saved_query is None
    assert c.count == count


@pytest.mark.parametrize("text, word", [
    ("A nonexistent saved accumulator", "nonexistent"),
    ("Show me a non-existent accumulator", "non-existent"),
    ("Show me a saved accumulator that does not exist", "does not exist"),
    ("Walk me through my other accumulator", "other"),
    ("Show me my deleted accumulator", "deleted"),
    ("A nonexistent accumulator", "nonexistent"),
    ("Show me a non-existent slip", "non-existent"),
    ("Show me my missing accumulator", "missing"),
    ("Find my missing slip", "missing"),
    ("Show me my deleted slips", "deleted"),
    ("Show me my removed mixed slip", "removed"),
    ("Show me a saved accumulator that doesn't exist", "doesn't exist"),
    ("Show me the slip that does not exist", "does not exist"),
    ("Show me the accumulator I deleted", "deleted"),
    ("Show me an accumulator that never existed", "never existed"),
    ("Walk me through an accumulator that was never saved", "never saved"),
    ("Show me a slip that isn't saved", "isn't saved"),
    ("Show me a fake saved accumulator", "fake"),
    ("Show me an imaginary accumulator", "imaginary"),
    ("Walk me through a specific saved slip", "specific"),
])
def test_unnamed_saved_slip_is_asked_about_never_listed(db, text, word):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "clarification" and f"by '{word}'" in res.clarification, res.clarification
    assert "date, time, number of legs, ID or booking code" in res.clarification
    assert res.saved is None and res.walkthrough is None and not res.saved_matches
    assert res.proposal is None and "How many" not in res.clarification       # never a new accumulator


@pytest.mark.parametrize("text", [
    "Remove the missing-odds games and build a 4-leg accumulator",
    "Give me 4 selections, exclude removed fixtures, as an accumulator",
    "Give me 6 NBA selections with no missing prices for a slip",
    "Build a 5-leg accumulator and skip games with missing odds",
    "Build an accumulator from games not deleted from the schedule",
    "Build me a 3-leg accumulator, missing nothing",
    "Give me 5 selections for my latest accumulator",
    "Build another accumulator",
    "Give me a different accumulator",
    "Give me the last 5 NBA predictions as an accumulator",
    "Build a slip with the latest predictions",
])
def test_gone_and_latest_words_about_fixtures_or_prices_stay_proposals(text):
    r = P.parse(text)
    assert r.constraints is not None and r.constraints.intent == "proposal", r.clarification
    assert r.constraints.saved_query is None and "saved slip" not in (r.clarification or "")


@pytest.mark.parametrize("text, count", [
    # merge blocker 1: a latest-slip phrase inside a request for a new accumulator (parsed as on main)
    ("Give me a 4-leg accumulator like my last slip", 4),
    ("Build 4 legs for my latest accumulator", 4),
    ("Give me 5 NBA selections, unlike my last accumulator", 5),
    ("Build an accumulator; my last accumulator lost", None),
    ("Build my last slip again with new games", None),
    ("Build me the latest accumulator for tonight", None),
    ("Build a last accumulator before the weekend", None),
    ("Make the newest accumulator from today's games", None),
    ("Give me 4 selections like my latest slip", 4),
    # merge blocker 2: a gone word that says what to leave out
    ("Build an accumulator excluding deleted slips", None),
    ("Give me 4 selections without removed accumulators", 4),
])
def test_new_accumulator_requests_mentioning_saved_slips_stay_proposals(text, count):
    r = P.parse(text)
    assert r.constraints is not None and r.constraints.intent == "proposal", r.clarification
    assert r.constraints.saved_query is None and r.constraints.count == count
    assert "saved slip" not in (r.clarification or "") and not any("described the slip" in n for n in r.notes)


@pytest.mark.parametrize("text", ["Give me the latest accumulator", "Show me the latest acca tips",
                                  "Give me today's latest slip of NBA picks"])
def test_ambiguous_latest_wording_asks_for_predictions_as_on_main(text):
    r = P.parse(text)
    assert r.constraints is not None and r.constraints.intent == "proposal" and r.constraints.saved_query is None
    assert "How many selections" in r.clarification                     # main's answer: a new accumulator


def test_give_me_my_latest_slip_is_the_users_own_saved_slip(db):
    res = _run(db, "Give me my latest slip", saved_loaders=_saved([OLD4, NEW20]))
    assert res.kind == "walkthrough" and res.saved_status == "latest" and "2026-12-17 21:10" in res.walkthrough_title


@pytest.mark.parametrize("text, word, removed", [
    ("Show me an accumulator that was deleted", "deleted", None),
    ("A non existent accumulator", "non existent", None),
    ("The accumulator that went missing", "missing", None),
    ("My slip got removed", "removed", None),
    ("The slip I removed yesterday", "removed", "yesterday"),
    ("The slip I deleted last night", "deleted", "last night"),
    ("My accumulator was deleted on 12 December 2026", "deleted", "12 December 2026"),
    ("Walk me through the accumulator I removed on 12 December 2026 at 07:59", "removed", "12 December 2026 at 07:59"),
])
def test_deleted_or_missing_slip_without_saved_details_is_asked_about(db, text, word, removed):
    # a slip saved yesterday (NEW20) and one saved on 12 December at 07:59 (OLD4) exist: neither is shown instead
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == "clarification" and f"by '{word}'" in res.clarification, res.clarification
    assert res.proposal is None and res.saved is None and res.walkthrough is None
    assert "How many" not in res.clarification                            # never a new accumulator
    if removed:
        assert res.clarification.startswith(f"'{removed}' is when the slip was removed, not when it was saved")


def test_removal_date_is_never_used_as_the_saved_date(db):
    loaders = _saved([OLD4, EVENING4, NEW20], [MIX_BC])
    # the 4-leg slips were saved on 12 December, not "yesterday" (17 December, when only the 20-leg slip was saved)
    # a leg count alone may describe the deleted slip itself, so it is asked about rather than listed (nothing shown)
    res = _run(db, "Show me the 4-leg accumulator I deleted yesterday", saved_loaders=loaders)
    assert res.kind == "clarification" and res.saved is None and not res.saved_matches
    assert res.clarification.startswith("'yesterday' is when the slip was removed")
    assert "add the time it was saved" in res.clarification
    # saved details given as well: the slip is found by them, the removal date is set aside
    res = _run(db, "Walk me through the accumulator saved on 12 December 2026 at 07:59 that I deleted yesterday",
               saved_loaders=loaders)
    assert res.saved_status == "match" and "2026-12-12 07:59" in res.walkthrough_title
    assert any(n.startswith("'yesterday' is when the slip was removed") for n in res.notes)


@pytest.mark.parametrize("text", [
    # merge blocker: a latest-slip phrase with prediction filters asks for new predictions, exactly as on main
    "Show me the latest accumulator with odds under 1.40",
    "Show me the latest acca for tonight",
    "Show me the latest slip for the next 3 days",
    "Show me the latest slip today",
    "Find me the latest accumulator for tomorrow at 20:00",
    "Show me the latest accumulator excluding deleted fixtures",
    "Find me the newest slip with minimum combined odds 10",
    "Show me the last accumulator for NBA",
    "Show me the latest mixed slip between 1.10 and 1.35",
])
def test_latest_slip_phrase_with_prediction_filters_is_parsed_as_on_main(text):
    r = P.parse(text)
    assert r.constraints is not None and r.constraints.intent == "proposal" and r.constraints.saved_query is None
    assert "saved slip" not in (r.clarification or "")
    assert not any("slip" in n or "removed" in n for n in r.notes)           # only main's own notes, if any


@pytest.mark.parametrize("text, newest", [
    ("Show me the latest saved slip", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10"),
    ("Show me my latest slip", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10"),
    ("Show me the latest accumulator", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10"),
    ("Show me the latest slip with 4 legs", "accumulator"),
])
def test_bare_latest_saved_slip_requests_still_show_the_saved_slip(db, text, newest):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == "walkthrough" and res.saved_status in ("latest", "match"), res.clarification
    assert newest in res.walkthrough_title


@pytest.mark.parametrize("text, removed", [
    # merge blocker: a removal time is never a save time (OLD4 was saved at 07:59, EVENING4 at 18:20)
    ("Show me the slip I removed at 07:59", "at 07:59"),
    ("Show me the accumulator I deleted at 18:20 today", "at 18:20 today"),
    ("Show me the slip I deleted yesterday at 07:59", "yesterday at 07:59"),
    ("Show me the slip I removed on 12 December 2026 at 18:20 UTC", "12 December 2026 at 18:20 UTC"),
    ("Show me the slip I deleted 2 days ago", "2 days ago"),
    ("Show me the slip I removed yesterday morning", "yesterday morning"),
])
def test_removal_time_or_period_never_selects_a_slip(db, text, removed):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == "clarification" and res.saved is None and res.walkthrough is None, res.walkthrough_title
    assert res.clarification.startswith(f"'{removed}' is when the slip was removed, not when it was saved")


@pytest.mark.parametrize("text, slip, removed", [
    # genuine save details alongside a separate removal date or time: found by the save details only
    ("Walk me through the accumulator saved on 12 December 2026 at 07:59 that I deleted yesterday at 18:20",
     OLD4, "yesterday at 18:20"),
    ("Walk me through the 4-leg accumulator I saved at 18:20 and removed at 07:59", EVENING4, "at 07:59"),
])
def test_save_details_with_a_separate_removal_time_find_the_saved_slip(db, text, slip, removed):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.saved_status == "match" and slip["created_at"][:16].replace("T", " ") in res.walkthrough_title
    assert any(n.startswith(f"'{removed}' is when the slip was removed") for n in res.notes), res.notes


@pytest.mark.parametrize("text, word", [
    ("Show me the slip I accidentally deleted", "deleted"),
    ("Find the accumulator my friend deleted", "deleted"),
    ("Show me a slip which no longer exists", "no longer exists"),
    ("Show me the erased accumulator", "erased"),
])
def test_more_deleted_wording_is_asked_about(db, text, word):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == "clarification" and f"by '{word}'" in res.clarification, res.clarification
    assert res.proposal is None and res.saved is None and res.walkthrough is None


@pytest.mark.parametrize("text", ["Undo the deletion of my accumulator", "Restore my deleted accumulator",
                                  "Recover my removed mixed slip"])
def test_undo_or_restore_is_refused_as_read_only(db, text):
    res = _run(db, text, saved_loaders=_saved([OLD4, NEW20], [MIX_BC]))
    assert res.kind == "clarification" and res.clarification.startswith("The operator is read-only")
    assert res.saved is None and res.walkthrough is None and res.proposal is None
    assert P.parse("Build an accumulator to restore my losses").constraints.intent == "proposal"


@pytest.mark.parametrize("text, removed", [
    # merge blocker: a removal date or time before the deletion clause is never read as the saved date or time
    ("At 07:59 I deleted the slip", "at 07:59"),
    ("Yesterday I removed my accumulator", "yesterday"),
    ("On 12 December 2026 at 18:20 I deleted my accumulator", "12 December 2026 at 18:20"),
    ("At 18:20 yesterday I removed the mixed slip", "at 18:20 yesterday"),
    ("Last Friday I deleted my accumulator", "last Friday"),
    ("Yesterday at 07:59 my friend accidentally deleted my accumulator", "yesterday at 07:59"),
    ("12 December 2026 at 07:59 I removed the slip", "12 December 2026 at 07:59"),
    ("On Friday I deleted my accumulator", "Friday"),
    # ... and after it, with the slip named between the verb and the time
    ("I deleted the slip at 07:59", "at 07:59"),
    ("I removed my accumulator on 12 December 2026", "12 December 2026"),
    ("I deleted the mixed slip yesterday at 09:00", "yesterday at 09:00"),
    ("Someone deleted my saved accumulator at 18:20", "at 18:20"),
])
def test_removal_time_before_or_after_the_verb_never_selects_a_slip(db, text, removed):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "clarification" and res.saved is None and res.walkthrough is None, res.walkthrough_title
    assert res.proposal is None and not res.saved_matches
    assert res.clarification.startswith(f"'{removed}' is when the slip was removed, not when it was saved")


@pytest.mark.parametrize("text, slip, removed", [
    # a genuine save time or date still identifies the slip, whatever the removal time
    ("The 07:59 slip I deleted", OLD4, None),
    ("Show me the 07:59 slip I deleted", OLD4, None),
    ("The slip saved at 07:59 that I deleted yesterday", OLD4, "yesterday"),
    ("The slip saved at 07:59 I deleted yesterday", OLD4, "yesterday"),
    ("The slip saved on 12 December at 18:20 and deleted yesterday", EVENING4, "yesterday"),
    ("The slip saved on 12 December at 18:20 I deleted at 07:59", EVENING4, "at 07:59"),
    ("Show me the 07:59 slip I cleared", OLD4, None),
])
def test_save_identifiers_next_to_a_removal_find_only_that_slip(db, text, slip, removed):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "saved" and res.saved_status == "match", res.clarification
    assert [s["id"] for s in res.saved["accumulators"] + res.saved["mixed"]] == [slip["id"]]
    assert any("described the slip" in n for n in res.notes), res.notes
    if removed:
        assert any(n.startswith(f"'{removed}' is when the slip was removed") for n in res.notes), res.notes


@pytest.mark.parametrize("text", [
    "Delete my latest accumulator", "Remove my saved accumulator",
    "Delete the 4-leg accumulator saved on 12 December 2026",
    "Please delete my mixed slip", "Clear my slip", "Get rid of my accumulator", "Trash the slip",
    "Remove 2 legs from my accumulator", "Take out the NBA legs from my latest accumulator",
])
def test_delete_or_remove_commands_are_refused_as_read_only(db, text):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == "clarification" and res.clarification.startswith(
        "The operator is read-only, so it cannot delete, remove or change saved slips, and nothing was deleted")
    assert res.saved is None and res.walkthrough is None and res.proposal is None and not res.saved_matches


@pytest.mark.parametrize("text, word", [
    ("Show me the slip I trashed", "trashed"), ("Show me the trashed slip", "trashed"),
    ("Show me the accumulator I cleared", "cleared"), ("Show me the accumulator I got rid of", "got rid of"),
    ("At 07:59 I cleared the slip", "cleared"), ("Yesterday I got rid of my accumulator", "got rid of"),
    ("I trashed my accumulator at 07:59", "trashed"),
])
def test_trashed_cleared_and_got_rid_of_are_asked_about(db, text, word):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == "clarification" and f"by '{word}'" in res.clarification, res.clarification
    assert res.proposal is None and res.saved is None and res.walkthrough is None


@pytest.mark.parametrize("text, intent", [
    ("Give me 4 legs where the favourite cleared the spread", "proposal"),
    ("Which teams got rid of their coach", "list"),
    ("Build an accumulator that cleared the line", "proposal"),
    ("Give me 5 legs and remove the NBA games from the slip", "proposal"),
])
def test_cleared_and_removal_wording_in_prediction_requests_stays_a_prediction_request(text, intent):
    r = P.parse(text)
    assert r.constraints is not None and r.constraints.intent == intent and r.constraints.saved_query is None
    assert "read-only" not in (r.clarification or "") and "saved slip" not in (r.clarification or "")
    assert not any("slip" in n or "removed" in n for n in r.notes)


@pytest.mark.parametrize("text, removed", [
    # review blocker 1: a removal date or time before a passive clause is never a saved-slip filter
    ("At 07:59 the slip was deleted", "at 07:59"),
    ("At 07:59 my accumulator was deleted", "at 07:59"),
    ("Yesterday the accumulator went missing", "yesterday"),
    ("On 12 December 2026 at 18:20 the accumulator was removed", "12 December 2026 at 18:20"),
    ("Yesterday my slip got removed", "yesterday"),
    ("At 07:59 the 4-leg accumulator was deleted", "at 07:59"),
    # ... nor with a leg count, before or after the verb
    ("I deleted my 4-leg accumulator yesterday", "yesterday"),
    ("I deleted the 4-leg accumulator at 18:20", "at 18:20"),
    ("I deleted my saved 4-leg accumulator on 12 December", "12 December"),
    ("Show me the slip from 12 December I deleted yesterday", "yesterday"),
])
def test_passive_or_leg_count_removal_times_never_select_a_slip(db, text, removed):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "clarification" and res.saved is None and res.walkthrough is None, res.walkthrough_title
    assert res.proposal is None and not res.saved_matches and "How many" not in res.clarification
    assert res.clarification.startswith(f"'{removed}' is when the slip was removed, not when it was saved")
    assert "I cannot tell which saved slip you mean by" in res.clarification


@pytest.mark.parametrize("text", [
    # review blocker 2: a statement that a slip was deleted is asked about, never a new accumulator
    "Show me the slip from 12 December I deleted yesterday", "I deleted my saved 4-leg accumulator on 12 December",
    "I deleted my saved 4-leg accumulator", "I deleted my 4-leg accumulator yesterday",
    "I removed the 4-leg accumulator", "Show me the 4-leg accumulator I deleted",
])
def test_deletion_statements_with_a_leg_count_are_asked_about_not_proposed(db, text):
    r = P.parse(text)
    assert r.constraints is None and "I cannot tell which saved slip you mean by" in r.clarification, r.clarification
    assert "How many selections" not in r.clarification
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == "clarification" and res.proposal is None and res.saved is None and not res.saved_matches


@pytest.mark.parametrize("text, slip, removed", [
    # save details still find the slip, next to a removal time and a leg count
    ("Yesterday I deleted the 4-leg accumulator saved at 18:20", EVENING4, "yesterday"),
    ("The 07:59 slip I deleted", OLD4, None),
    ("The slip saved at 07:59 that I deleted yesterday", OLD4, "yesterday"),
    ("The slip saved on 12 December at 18:20 and deleted yesterday", EVENING4, "yesterday"),
    ("The slip from 07:59 I deleted yesterday", OLD4, "yesterday"),
    ("The slip created on 12 December at 18:20 that I removed", EVENING4, None),
    ("Show me my slip with booking code QWERTY that I deleted", MIX_QW, None),
])
def test_save_time_or_reference_finds_a_slip_described_as_deleted(db, text, slip, removed):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "saved" and res.saved_status == "match", res.clarification
    assert [s["id"] for s in res.saved["accumulators"] + res.saved["mixed"]] == [slip["id"]]
    assert any("described the slip" in n for n in res.notes), res.notes
    if removed:
        assert any(n.startswith(f"'{removed}' is when the slip was removed") for n in res.notes), res.notes


@pytest.mark.parametrize("text", [
    # review blocker 3: changes to saved slips or their legs are refused, nothing is shown
    "Remove the third leg of my accumulator", "Show me my latest accumulator and delete it",
    "Walk me through my latest accumulator then delete it", "Delete my 07:59 slip",
    "Remove leg 3 from the accumulator saved on 12 December", "Delete the 12 December accumulator",
    "Delete booking code BC12345", "Delete the OLD-Home1 leg from the 07:59 slip",
    "Cancel my accumulator", "Void my latest slip", "Edit my accumulator", "Change the stake on my mixed slip",
    "Add a leg to my latest accumulator", "Swap the 3rd leg in my latest accumulator",
    "Replace leg 2 of my accumulator",
    "Update my saved accumulator", "Cash out my latest slip",
])
def test_modifying_requests_are_refused_as_read_only(db, text):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == "clarification" and res.clarification.startswith(
        "The operator is read-only, so it cannot delete, remove or change saved slips, and nothing was deleted")
    assert res.saved is None and res.walkthrough is None and res.proposal is None and not res.saved_matches


@pytest.mark.parametrize("text", [
    # prediction requests with the same verbs are parsed exactly as on main
    "Remove NBA from the accumulator", "Update the accumulator with tonight's NBA games",
    "Give me 8 selections and change the minimum odds to 1.20", "Give me an accumulator and add 2 more legs to it",
    "Cancel that and give me 6 NBA selections", "Give me 5 legs to add to an accumulator",
    "Take the Lakers out of the accumulator and give me 5 legs", "Clear my filters and give me 5 NBA selections",
    "Give me 4 selections like the accumulator I deleted",
    "Find me a 3-leg accumulator from missing-odds games removed",
    "Give me the latest accumulator from missing-odds games removed",
])
def test_modifying_verbs_in_prediction_requests_stay_prediction_requests(text):
    r = P.parse(text)                                    # as on main: a new accumulator (or main's question about it)
    assert r.constraints is not None and r.constraints.intent == "proposal" and r.constraints.saved_query is None
    assert "read-only" not in (r.clarification or "") and "saved slip" not in (r.clarification or "")
    assert not any("slip" in n or "removed" in n for n in r.notes)


@pytest.mark.parametrize("text, kind, status", [
    # "cleared", "trashed" and "binned" about teams, results or other things never block a saved-slip request
    ("Show me my saved slips, I cleared my cache", "saved", "latest"),
    ("Walk me through my latest accumulator, did the Lakers get trashed", "walkthrough", "latest"),
    ("Show me my saved accumulator from 12 December 2026 where the Lakers got trashed", "saved", "ambiguous"),
    ("Walk me through the accumulator saved at 07:59, the one where Arsenal got binned", "walkthrough", "match"),
])
def test_cleared_or_trashed_about_other_things_is_not_a_deleted_slip(db, text, kind, status):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == kind and res.saved_status == status, res.clarification
    assert not any("described the slip" in n for n in res.notes), res.notes


@pytest.mark.parametrize("text", [
    # review 3, priority 1: every destructive or modifying request on a saved slip is refused, nothing is shown
    "Wipe out my accumulators", "Clear out my saved slips", "Throw away my latest slip",
    "Double the stake on my latest accumulator", "Mark my accumulator as won", "Duplicate my latest accumulator",
    "Copy my accumulator", "Split my 20-leg accumulator", "Merge my two accumulators",
    "Show me my latest accumulator and remove leg 2", "Delete everything I saved",
    "Set the stake on my mixed slip to 10", "Cancel my bet", "Void my bet slip", "Mark the 07:59 slip as lost",
    "Move the Arsenal leg to my other slip", "Show me my latest accumulator and change the stake",
    "Walk me through my 07:59 slip and mark it as won", "Show me the slip saved at 07:59 and duplicate it",
    "Discard my mixed slip", "Settle my latest accumulator", "Rename my latest accumulator to Weekend",
    "Increase the stake on my accumulator", "Cash out the 07:59 slip", "Swap leg 2 and leg 3 in my accumulator",
    "Drop leg 4 from the 07:59 accumulator", "Save the 07:59 slip again", "Amend my accumulator",
])
def test_every_change_to_a_saved_slip_is_refused(db, text):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "clarification" and res.clarification.startswith(
        "The operator is read-only, so it cannot delete, remove or change saved slips, and nothing was deleted")
    assert res.saved is None and res.walkthrough is None and res.proposal is None and not res.saved_matches


@pytest.mark.parametrize("text, removed", [
    # review 3, priority 2: deleted slips, singular or plural, one or several leg counts, active or passive, with the
    # date or time before or after the verb: always asked about, never a new accumulator
    ("I deleted both my 4-leg accumulators", None),
    ("I deleted my 4-leg and 20-leg accumulators", None),
    ("The 4-leg slip from 12 December was deleted", None),
    ("I saved my 4-leg accumulator at 18:20 and deleted it yesterday", "yesterday"),
    ("I saved a slip at 07:59 and deleted it at 18:20", "at 18:20"),
    ("My 4-leg and 20-leg accumulators were deleted", None),
    ("Yesterday I deleted both of my 4-leg accumulators", "yesterday"),
    ("At 07:59 my 4-leg accumulators were removed", "at 07:59"),
    ("I removed my 4-leg accumulators on 12 December", "12 December"),
    ("I deleted my 4-leg accumulator", None),
    ("My 20-leg acca was removed at 21:10", "at 21:10"),
])
def test_deleted_slips_with_leg_counts_are_asked_about_never_proposed(db, text, removed):
    r = P.parse(text)
    assert r.constraints is None and "I cannot tell which saved slip you mean by" in r.clarification, r.clarification
    if removed:
        assert r.clarification.startswith(f"'{removed}' is when the slip was removed")
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == "clarification" and res.proposal is None and res.saved is None and not res.saved_matches
    assert "How many selections" not in res.clarification


def test_a_slip_said_to_be_saved_and_then_deleted_is_explained():
    r = P.parse("I saved my 4-leg accumulator at 18:20 and deleted it yesterday")
    assert "You said you saved this slip and then deleted it, so it cannot be shown" in r.clarification
    # asked to be shown, the same details still find the slip that is saved at that time
    assert P.parse("Show me the accumulator I saved at 18:20 and deleted yesterday").constraints.saved_query.time \
        == "18:20"


@pytest.mark.parametrize("text", [
    # review 3, priority 3: ordinary prediction requests with these words keep main's behaviour
    "Give me 5 legs, I cleared my old slips from my phone",
    "Give me 6 legs, I deleted my old accumulators", "Give me 5 legs, my bookmaker cleared my old bets",
    "Give me 6 NBA selections, double chance markets only", "Give me 10 selections split between NBA and football",
    "Merge NBA and football into one accumulator of 8 legs", "Set the stake to 10 and give me a 5-leg accumulator",
    "Throw away the NBA games and give me 6 football selections", "Wipe out the football games and give me 5 NBA picks",
    "Give me 6 legs; cancel any game with missing odds", "Give me 4 football selections; my bet yesterday was voided",
    "Give me 6 legs; the Lakers game was cancelled", "Give me 3 legs where teams cleared 110 points",
    "Cancel my previous request and give me 5 NBA picks", "Remove my odds limit and give me 6 legs",
    "Give me an accumulator I can cash out early", "Increase the minimum odds to 1.30 and give me 6 selections",
])
def test_prediction_requests_with_change_words_keep_mains_behaviour(text):
    r = P.parse(text)
    assert r.constraints is not None and r.constraints.intent == "proposal" and r.constraints.saved_query is None
    assert "read-only" not in (r.clarification or "") and "saved slip" not in (r.clarification or "")
    assert not any("slip" in n or "removed" in n for n in r.notes)


def test_cleared_old_slips_in_a_new_accumulator_request_is_parsed_as_on_main():
    r = P.parse("Give me 5 legs, I cleared my old slips from my phone")
    assert r.clarification is None and r.notes == [] and r.constraints.count == 5


@pytest.mark.parametrize("text", [
    # PR #27 review: a change asked for after the slip is named, slang deletes, and building a changed copy of a saved
    # slip are refused; none of them shows the latest slip
    "My latest slip needs to be cancelled", "My latest accumulator needs cancelling",
    "I'd like the stake on my latest accumulator doubled", "I want the stake on my latest slip increased",
    "I'd like my latest accumulator duplicated", "Please get my latest slip settled",
    "Show me my latest accumulator, it needs to be cancelled", "My most recent accumulator, please void",
    "My latest acca should be split in two", "My latest accumulator should be deleted",
    "I want my latest accumulator deleted", "Can my latest accumulator be deleted?",
    "Please have my 4-leg accumulator removed", "Kill my latest slip", "Nuke my latest slip", "Nuke my accumulators",
    "Make a copy of my latest accumulator", "Create a duplicate of my 07:59 slip",
    "Make the stake on my latest accumulator 10", "Make my latest accumulator a 6-leg one",
    "Generate a new version of my latest slip without leg 2", "Delete my betslip", "Delete my latest ticket",
    "Cancel my betslip", "Get my latest slip settled",
])
def test_changes_worded_after_the_slip_are_refused_and_show_nothing(db, text):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "clarification" and res.clarification.startswith(
        "The operator is read-only, so it cannot delete, remove or change saved slips, and nothing was deleted")
    assert res.saved is None and res.walkthrough is None and res.proposal is None and not res.saved_matches


@pytest.mark.parametrize("text", [
    # PR #27 review: contractions, adverbs and statements without a subject are still deletion statements
    "I've deleted my 4-leg accumulator", "We've removed both 4-leg accas", "I just deleted my 4-leg accumulator",
    "I already deleted my 20-leg accumulator", "I also removed my 4-leg acca yesterday", "I'd deleted my 20-leg slip",
    "Deleted my 4-leg accumulator yesterday", "I\u2019ve deleted my 4-leg accumulator",
    "The 4-leg accas I saved on 12 December were removed",
])
def test_deletion_statements_with_contractions_or_no_subject_are_asked_about(db, text):
    r = P.parse(text)
    assert r.constraints is None and "I cannot tell which saved slip you mean by" in r.clarification, r.clarification
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.kind == "clarification" and res.proposal is None and res.saved is None and not res.saved_matches
    assert "How many selections" not in res.clarification


@pytest.mark.parametrize("text, _count", [
    # PR #27 review: an explicit request for a number of legs, outside the deletion statement, is a new accumulator,
    # as on main, even when the deleted slip's own leg count is mentioned
    ("Give me 6 NBA legs, my 4-leg acca was deleted", 6), ("Give me 5 legs, I deleted my 4-leg accumulator", 5),
    ("I need 4 legs tonight, my 20-leg accumulator was deleted", 4),
    ("Suggest 5 NBA picks since my 4-leg slip was trashed", 5), ("Give me 5 NBA legs, I've deleted my old slips", 5),
])
def test_an_explicit_request_for_legs_beside_a_deleted_slip_is_a_new_accumulator(text, _count):
    r = P.parse(text)
    # the requested count wins over the deleted slip's own leg count
    assert r.ok and r.constraints.intent == "proposal" and r.constraints.count == _count
    assert r.constraints.saved_query is None and "read-only" not in (r.clarification or "")


@pytest.mark.parametrize("text, count", [
    # the leg count of an existing or deleted slip ("my 4-leg acca") never replaces the requested number
    ("My 4-leg acca was deleted, build me a 6-leg acca", 6),
    ("Build 8 selections from my old 4-leg slip", 8),
    ("Give me 6 legs like my last 4 leg slip", 6),
    ("Give me 7 NBA picks, my previous 3-leg accumulator lost", 7),
    ("Suggest 5 legs since my saved 12-fold parlay was deleted", 5),
    # a single count, or the same number twice, is read as before
    ("Give me a 6-leg accumulator", 6), ("Give me 6 legs", 6), ("Top 5 NBA picks, 5 legs", 5),
])
def test_the_requested_number_of_selections_wins_over_an_existing_slips_leg_count(text, count):
    r = P.parse(text)
    assert r.constraints is not None and r.constraints.count == count
    assert "one number of selections" not in (r.clarification or "")


@pytest.mark.parametrize("text, said", [
    # two different requested numbers are asked about, never silently resolved to one of them
    ("Give me 5 legs or 6 legs", "5 and 6"), ("Build a 4-leg acca with 6 selections", "4 and 6"),
])
def test_two_different_requested_numbers_of_selections_are_asked_about(text, said):
    r = P.parse(text)
    assert not r.ok and r.clarification and f"Please give one number of selections (you mentioned {said})" \
        in r.clarification


def test_numbers_for_different_sports_are_numbers_per_sport():
    # "3 NBA legs and 2 football legs" names one number per sport (tests/test_operator_market_mix.py), not two totals
    c = P.parse("Give me 3 NBA legs and 2 football legs").constraints
    assert c.count == 5 and c.market_counts == (("NBA", 3), ("Soccer", 2))


def test_a_lone_slip_leg_count_is_still_read_as_before():
    # with no other count, "my 4-leg acca" keeps main's reading (nothing else could be the number)
    assert P.parse("Build an acca like my 4-leg acca").constraints.count == 4


@pytest.mark.parametrize("text", [
    # change words that describe predictions or a slip's state, not a requested change, keep the earlier behaviour
    "Can you show me the latest accumulator with minimum combined odds 10",
    "Can you show me the latest slip excluding deleted fixtures",
    "Can you show me the latest acca skipping removed games",
    "Please show me my latest accumulator, my stake was doubled by a boost",
    "Can you show me my latest accumulator please",
    "I want to see my latest accumulator", "I'd like to see my latest slip",
])
def test_show_requests_with_change_words_are_not_refused(text):
    r = P.parse(text)
    assert "read-only" not in (r.clarification or ""), r.clarification


def test_latest_slip_with_a_leg_count_and_a_show_verb_is_still_a_saved_slip(db):
    res = _run(db, "Show me the latest slip with 4 legs", saved_loaders=_saved([OLD4, EVENING4, NEW20]))
    assert res.kind == "walkthrough" and "2026-12-12 18:20" in res.walkthrough_title     # the newest 4-leg slip


@pytest.mark.parametrize("text", ["Show me my saved slips except the deleted ones",
                                  "Show me my saved accumulators with missing results"])
def test_excluded_or_unrelated_gone_words_list_saved_slips_without_a_note(db, text):
    res = _run(db, text, saved_loaders=_saved([OLD4, NEW20], [MIX_BC]))
    assert res.kind == "saved" and len(res.saved["accumulators"]) == 2
    assert not any("described the slip" in n for n in res.notes)


@pytest.mark.parametrize("text, status, word", [
    # merge blocker 3: details between the gone word and the slip; the word is never dropped silently
    ("Walk me through the missing 4-leg accumulator saved on 12 December 2026 at 07:59", "match", "missing"),
    ("Walk me through the deleted 4-leg accumulator", "ambiguous", "deleted"),
    ("Walk me through my accumulator saved on 12 December 2026 at 07:59, the deleted one", "match", "deleted"),
    ("Walk me through the fake 20-leg accumulator", "match", "fake"),
    ("Walk me through the removed 7-leg accumulator", "none", "removed"),
])
def test_gone_word_with_details_is_always_disclosed(db, text, status, word):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC]))
    assert res.saved_status == status, res.clarification or res.walkthrough_title
    assert any(f"described the slip as '{word}'" in n and "cannot be shown" in n for n in res.notes), res.notes
    if status == "none":
        assert res.walkthrough == []                                       # nothing shown in its place


def test_page_shows_the_gone_note_next_to_a_matching_slip(_page_env, monkeypatch):
    from nba_edge import accumulator as acc
    from nba_edge import mixed_slip_store as store
    monkeypatch.setattr(acc, "load_slips", lambda *a, **k: [OLD4, EVENING4, NEW20])
    monkeypatch.setattr(store, "load", lambda *a, **k: [])
    at = _page_run("Walk me through the missing 4-leg accumulator saved on 12 December 2026 at 07:59")
    assert "described the slip as 'missing'" in _page_text(at)
    assert any("2026-12-12 07:59" in h.value for h in at.subheader)


@pytest.mark.parametrize("text, slip", [
    ("Walk me through the other 4-leg accumulator saved on 12 December 2026 at 18:20", EVENING4),
    ("Walk me through my older accumulator from 12 December 2026 at 07:59", OLD4),
    ("Walk me through the other accumulator with ID 0f1e2d3c4b5a", EVENING4),
    ("Walk me through a specific 20-leg accumulator", NEW20),
])
def test_identified_saved_slip_is_found_despite_vague_words(db, text, slip):
    res = _run(db, text, saved_loaders=_saved([OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "walkthrough" and res.saved_status == "match", res.clarification or res.walkthrough_title
    assert slip["created_at"][:16].replace("T", " ") in res.walkthrough_title


def test_listing_of_old_saved_slips_lists_them_as_before(db):
    res = _run(db, "Show me my old saved accumulators", saved_loaders=_saved([OLD4, NEW20], [MIX_BC]))
    assert res.kind == "saved" and len(res.saved["accumulators"]) == 2 and len(res.saved["mixed"]) == 1


def test_gone_slip_with_details_shows_only_matching_slips_and_says_so(db):
    loaders = _saved([OLD4, EVENING4, NEW20], [MIX_BC])
    res = _run(db, "Show me my deleted accumulator from 12 December 2026", saved_loaders=loaders)
    assert any("described the slip as 'deleted'" in n and "cannot be shown" in n for n in res.notes)
    assert {s["id"] for s in res.saved["accumulators"]} == {OLD4["id"], EVENING4["id"]} and not res.saved["mixed"]
    none = _run(db, "Walk me through the deleted accumulator saved on 3 December 2026", saved_loaders=loaders)
    assert none.saved_status == "none" and none.walkthrough == []          # never replaced by another slip


@pytest.mark.parametrize("text, newest", [
    ("my latest saved slip", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10"),
    ("the latest saved slip", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10"),
    ("Show me my latest saved accumulator", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10"),
    ("My newest saved accumulator", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10"),
    ("Walk me through my latest saved accumulator", "accumulator: 20-leg accumulator, saved 2026-12-17 21:10"),
    ("my most recent saved mixed slip", "mixed slip, saved 2026-12-16 09:00"),
])
def test_latest_saved_wording_is_the_latest_record_of_the_named_type(db, text, newest):
    res = _run(db, text, saved_loaders=_saved([OLD4, NEW20], [MIX_BC, MIX_QW]))
    assert res.kind == "walkthrough" and res.saved_status == "latest", res.clarification
    assert res.walkthrough_title.startswith(f"Your latest saved {newest}"), res.walkthrough_title
    # an accumulator word skips a newer mixed slip; "slip" alone takes the newest of either type
    newer_mixed = _run(db, text, saved_loaders=_saved([OLD4, NEW20], [MIX_NEWEST]))
    expect = "accumulator: 20-leg" if "accumulator" in text else "mixed slip, saved 2026-12-18 09:00"
    assert newer_mixed.walkthrough_title.startswith(f"Your latest saved {expect}"), newer_mixed.walkthrough_title


# ---------------------------------------------------------------- stale operator modules after an update
def _modules(**over):
    mods = {"constraints": C, "retrieval": R, "proposal": PR, "saved": SV, "parser": P, "engine": E}
    mods.update(over)
    return mods


def test_current_operator_modules_are_not_stale():
    from nba_edge.system_operator import freshness as F
    assert F.stale_reasons() == [] and F.stale_reasons(_modules()) == []
    assert all(getattr(m, "API", None) == F.EXPECTED_API for n, m in _modules().items() if n in F.API_MODULES)
    assert F.stale_reasons({}) == []                                        # nothing imported yet is current


def test_stale_operator_modules_are_detected():
    import dataclasses
    from types import SimpleNamespace

    from nba_edge.system_operator import freshness as F

    @dataclasses.dataclass
    class OldResult:                                                        # the pre-update Result
        kind: str
    old_engine = SimpleNamespace(Result=OldResult)                          # no API marker, no saved_filter
    reasons = F.stale_reasons(_modules(engine=old_engine))
    assert "engine.Result has no saved_filter field" in reasons and any("engine is version" in r for r in reasons)
    old_saved = SimpleNamespace(API=F.EXPECTED_API, load=SV.load)           # no select()
    assert F.stale_reasons(_modules(saved=old_saved)) == ["saved has no select()"]
    expected = [f"parser is version 2, expected {F.EXPECTED_API}"]
    assert F.stale_reasons(_modules(parser=SimpleNamespace(API=2))) == expected
    with_saved_filter = dataclasses.make_dataclass("R3", ["kind", "saved_filter"])  # API 3: before answers
    assert "engine.Result has no answer field" in F.stale_reasons(
        _modules(engine=SimpleNamespace(API=F.EXPECTED_API, Result=with_saved_filter)))


_RELOAD_CHECK = r"""
import importlib, sys
from nba_edge.system_operator import engine, freshness, parser, saved
calls = []
real = importlib.reload
importlib.reload = lambda m: (calls.append(m.__name__.rsplit(".", 1)[1]), real(m))[1]
e, p = freshness.current_modules()
assert calls == [] and e is engine and p is parser, calls                       # current: nothing is reloaded
engine.API = 0
del saved.select
e, p = freshness.current_modules()
assert calls == list(freshness.RELOAD_ORDER), calls                             # stale: all, in dependency order
assert e is sys.modules["nba_edge.system_operator.engine"] and engine.API == freshness.EXPECTED_API
assert hasattr(saved, "select") and "saved_filter" in e.Result.__dataclass_fields__ and freshness.stale_reasons() == []
calls.clear()
freshness.current_modules()
assert calls == []                                                              # once only
print("ok")
"""


def test_stale_operator_modules_are_reloaded_once_in_dependency_order():
    import subprocess
    import sys
    # a fresh interpreter, so reloading never swaps the classes this test session uses
    out = subprocess.run([sys.executable, "-c", _RELOAD_CHECK], cwd=ROOT, capture_output=True, text=True, check=False,
                         timeout=120)
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_every_operator_module_records_the_source_it_was_imported_from():
    from nba_edge.system_operator import freshness as F
    for name, m in _modules().items():
        assert m.SOURCE_DIGEST == F.file_digest(m.__file__), name


def test_modules_with_an_unchanged_api_marker_but_older_source_are_stale():
    """The review's case: modules from 6de23d9 carry API = 3 but predate the source check, so the API marker alone
    let them stay loaded; a module whose file changed after it was imported is stale too."""
    import types

    from nba_edge.system_operator import freshness as F
    old_parser = types.ModuleType("nba_edge.system_operator.parser")      # API 3, as at 6de23d9, but no digest
    old_parser.__file__, old_parser.API = P.__file__, F.EXPECTED_API
    assert F.stale_reasons(_modules(parser=old_parser)) == ["parser was imported before source checks existed"]
    edited = types.ModuleType("nba_edge.system_operator.parser")         # imported, then its file changed
    edited.__file__, edited.API, edited.SOURCE_DIGEST = P.__file__, F.EXPECTED_API, "0" * 64
    assert F.stale_reasons(_modules(parser=edited)) == ["parser changed on disk after it was imported"]
    assert F.file_digest(None) is None and F.file_digest("/nonexistent/operator.py") is None


_EDIT_CHECK = r"""
import importlib, os, sys
from pathlib import Path
from nba_edge.system_operator import engine, freshness, parser, saved
assert parser.__file__.startswith(os.environ["PYTHONPATH"]), parser.__file__     # the copy, never the repository
calls = []
real = importlib.reload
importlib.reload = lambda m: (calls.append(m.__name__.rsplit(".", 1)[1]), real(m))[1]
assert freshness.current_modules() == (engine, parser) and calls == []           # current: nothing is reloaded
src = Path(parser.__file__)
src.write_text(src.read_text().replace("I cannot tell which saved slip you mean by", "EDITED: which slip by"))
assert freshness.stale_reasons() == ["parser changed on disk after it was imported"], freshness.stale_reasons()
e, p = freshness.current_modules()                                              # API unchanged, source changed
assert calls == list(freshness.RELOAD_ORDER), calls
assert "EDITED" in p.parse("Show me the slip I deleted").clarification and freshness.stale_reasons() == []
calls.clear()
for _ in range(3):
    freshness.current_modules()
assert calls == [], calls                                                       # reloaded once: no loop
print("ok")
"""


def test_a_source_change_without_an_api_change_reloads_the_modules_once(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    # a copy of the package, so the edit never touches the repository; a fresh interpreter keeps this session's classes
    shutil.copytree(ROOT / "nba_edge", tmp_path / "nba_edge", ignore=shutil.ignore_patterns("__pycache__"))
    out = subprocess.run([sys.executable, "-c", _EDIT_CHECK], cwd=tmp_path, capture_output=True, text=True,
                         check=False, timeout=120,
                         env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"})
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_unchanged_source_files_are_not_read_again(monkeypatch):
    from nba_edge.system_operator import freshness as F
    F.stale_reasons()                                                      # fills the cache
    reads = []
    real = F.file_digest
    monkeypatch.setattr(F, "file_digest", lambda path: (reads.append(path), real(path))[1])
    for _ in range(5):
        assert F.stale_reasons() == []
    assert reads == []                                                     # stat only: no file is re-read
    monkeypatch.setitem(F._DIGESTS, P.__file__, ((0, 0, 0, 0), "0" * 64))  # a signature that no longer matches
    assert F.stale_reasons() == [] and reads == [P.__file__]              # re-read once, still current


_SAME_SIZE_EDIT = r"""
import os, sys
from pathlib import Path
from nba_edge.system_operator import freshness, parser
assert parser.__file__.startswith(os.environ["PYTHONPATH"]), parser.__file__
assert freshness.stale_reasons() == []
p = Path(parser.__file__); st = os.stat(p); src = p.read_text()
new = src.replace("I cannot tell which saved slip you mean by", "I cannot tell which saved slip you meen by")
assert len(new) == len(src)
p.write_text(new)
os.utime(p, ns=(st.st_atime_ns, st.st_mtime_ns))                      # same size, modification time set back
assert freshness.stale_reasons() == ["parser changed on disk after it was imported"], freshness.stale_reasons()
freshness.current_modules()
assert "meen" in parser.parse("Show me the slip I deleted").clarification and freshness.stale_reasons() == []
print("ok")
"""


def test_a_same_size_edit_with_the_old_modification_time_is_still_detected(tmp_path):
    import os
    import shutil
    import subprocess
    import sys
    shutil.copytree(ROOT / "nba_edge", tmp_path / "nba_edge", ignore=shutil.ignore_patterns("__pycache__"))
    out = subprocess.run([sys.executable, "-c", _SAME_SIZE_EDIT], cwd=tmp_path, capture_output=True, text=True,
                         check=False, timeout=120,
                         env={**os.environ, "PYTHONPATH": str(tmp_path), "PYTHONDONTWRITEBYTECODE": "1"})
    assert out.returncode == 0 and out.stdout.strip() == "ok", out.stderr


def test_freshness_module_notices_its_own_update(monkeypatch):
    from nba_edge.system_operator import freshness as F
    assert not F.outdated()
    monkeypatch.setattr(F, "SOURCE_MTIME", -1.0)
    assert F.outdated()


# ---------------------------------------------------------------- no writes, no invention
def test_running_the_operator_changes_nothing(db, monkeypatch):
    from nba_edge import mixed_slip_store as S
    from nba_edge.cloud import storage

    def boom(*a, **k):
        raise AssertionError("the operator must not write")
    for mod, name in ((A, "save_slip"), (A, "delete_slip"), (A, "_write"), (S, "save"), (S, "remove"),
                      (S, "set_return"), (S, "set_stake"), (storage, "write_json")):
        monkeypatch.setattr(mod, name, boom)
    before = _snapshot(db)
    pool_before = _pool_fn(db)(5)
    for text in ("Give me 12 NBA and football selections today, minimum combined odds 10.00 and maximum individual "
                 "odds 1.35", "Show me the strongest 8 system predictions", "Find system predictions between 1.10 "
                 "and 1.35", "Show me my saved accumulator", "Walk through my accumulator"):
        _run(db, text, saved_loaders={"load_accumulators": lambda: [], "load_mixed": lambda: []})
    slips, mixed = [OLD4, EVENING4, NEW20], [MIX_BC, MIX_QW]
    slips_before = json.dumps([slips, mixed], sort_keys=True)
    for text in ("Walk me through the 4-leg accumulator saved on 12 December 2026 at 07:59 UTC.",
                 "Walk me through the 4-leg accumulator saved on 12 December 2026",
                 "Walk me through my accumulator saved on 3 December",
                 "Show me my saved accumulators from 12 December", *LATEST_WORDING,
                 "A nonexistent saved accumulator", "Walk me through my other accumulator",
                 "Show me the accumulator I deleted", "Show me my deleted accumulator from 12 December 2026",
                 "my latest saved slip", "Show me my old saved accumulators",
                 "Walk me through the missing 4-leg accumulator saved on 12 December 2026 at 07:59",
                 "Give me a 4-leg accumulator like my last slip", "The slip I removed yesterday",
                 "Show me the 4-leg accumulator I deleted yesterday", "Give me the latest accumulator",
                 "Show me the slip I removed at 07:59", "Undo the deletion of my accumulator",
                 "Show me the latest accumulator with odds under 1.40", "At 07:59 I deleted the slip",
                 "Yesterday I removed my accumulator", "On 12 December 2026 at 18:20 I deleted my accumulator",
                 "At 18:20 yesterday I removed the mixed slip", "Last Friday I deleted my accumulator",
                 "I deleted the slip at 07:59", "The 07:59 slip I deleted",
                 "The slip saved at 07:59 that I deleted yesterday",
                 "The slip saved on 12 December at 18:20 and deleted yesterday", "Delete my latest accumulator",
                 "Remove my saved accumulator", "Delete the 4-leg accumulator saved on 12 December 2026",
                 "Show me the slip I trashed", "Show me the accumulator I cleared",
                 "Show me the accumulator I got rid of", "Remove 2 legs from my accumulator",
                 "At 07:59 the slip was deleted", "Yesterday the accumulator went missing",
                 "Yesterday I deleted the 4-leg accumulator saved at 18:20", "I deleted my saved 4-leg accumulator",
                 "Show me the slip from 12 December I deleted yesterday", "Remove the third leg of my accumulator",
                 "Show me my latest accumulator and delete it", "Delete my 07:59 slip", "Cancel my accumulator",
                 "Void my latest slip", "Change the stake on my mixed slip", "Add a leg to my latest accumulator",
                 "Wipe out my accumulators", "Throw away my latest slip", "Double the stake on my latest accumulator",
                 "Mark my accumulator as won", "Duplicate my latest accumulator", "Split my 20-leg accumulator",
                 "Merge my two accumulators", "Show me my latest accumulator and remove leg 2",
                 "Delete everything I saved", "I deleted both my 4-leg accumulators",
                 "I saved my 4-leg accumulator at 18:20 and deleted it yesterday",
                 "My latest slip needs to be cancelled", "I'd like the stake on my latest accumulator doubled",
                 "Make a copy of my latest accumulator", "Kill my latest slip", "I've deleted my 4-leg accumulator"):
        _run(db, text, saved_loaders=_saved(slips, mixed))
    assert json.dumps([slips, mixed], sort_keys=True) == slips_before          # saved records are read, never changed
    assert _snapshot(db) == before
    pd.testing.assert_frame_equal(_pool_fn(db)(5), pool_before)


def test_operator_source_has_no_write_paths():
    src = "\n".join(p.read_text() for p in (ROOT / "nba_edge/system_operator").glob("*.py"))
    page = (ROOT / "app_pages/ai_operator.py").read_text()
    for text in (src, page):
        for pat in (r"\bsave_slip\b", r"\bdelete_slip\b", r"write_json", r"\bS\.save\b", r"set_return", r"set_stake",
                    r"\bINSERT\b", r"\bUPDATE\b", r"\bDELETE\b", r"\.to_sql\(", r"\bexecute\(", r"requests\.",
                    r"urllib", r"anthropic", r"openai", r"place_bet"):
            assert not re.search(pat, text), pat
    # the page's only writes are the saved requests' own (request text as one-tap buttons), through their module;
    # the operator package never imports it
    assert sorted(set(re.findall(r"\bSR\.(\w+)\(", page))) == ["can_save", "load", "remove", "save"]
    assert "saved_requests" not in src
    store = (ROOT / "nba_edge/saved_requests.py").read_text()
    assert re.findall(r"write_json\((\w+)", store) == ["ASSET", "ASSET"] and 'ASSET = "operator_requests.json"' in store
    assert not re.search(r"\bINSERT\b|\bUPDATE\b|\bDELETE\b|execute\(|save_slip|delete_slip|accumulators\.json", store)


def test_no_selection_without_a_pool_row(db):
    """Whatever the request, every selection is a pool row with a stored prediction ID (no AI-made picks)."""
    pool_keys = set(_pool_fn(db)(5)["key"])
    for text in ("Give me 20 selections", "Show me the strongest 8 system predictions", "Give me 5 NBA selections",
                 "Give me 10 football selections minimum combined odds 50"):
        p = _run(db, text).proposal
        assert set(p.selected["key"]) <= pool_keys and p.selected["prediction_id"].notna().all()


# ---------------------------------------------------------------- presentation
def test_headline_table_and_exclusion_summary(db):
    p = _run(db, "Give me 12 NBA and football selections today, maximum individual odds 1.35, minimum combined "
                 "odds 10").proposal
    assert "of 12 requested" in E.headline(p) and "combined odds" in E.headline(p)
    t = E.selected_table(p)
    assert {"Prediction ID", "System probability", "NBA raw probability", "Reference odds", "Kick-off (Accra)",
            "Why it passed"} <= set(t.columns)
    summary = E.exclusion_summary(p)
    assert summary and all(s["count"] > 0 for s in summary)


def test_exclusion_summary_labels_are_complete():
    assert set(PR.REASON_LABELS) == set(PR.REASONS)
    for code, label in PR.REASON_LABELS.items():
        assert label and "{" not in label and not label.endswith((":", ",", "the first")), code
    rows = [("below_min_prob", "System probability 62.0% is below the 70% minimum."),
            ("below_min_odds", "Odds 1.05 are below the 1.10 minimum."),
            ("above_max_odds", "Odds 1.36 are above the 1.35 maximum."),
            ("failed_check", "Failed a mandatory check: The match is postponed."),
            ("beyond_count", "Qualifies, but the first 12 qualifying selections were already taken."),
            ("unsupported_sport", "NFL is not supported by the operator."),
            ("record_mismatch", "Does not match its stored prediction record (price differs)."),
            ("checks_unavailable", "The mandatory checks could not run (x), so it cannot be offered.")]
    ex = pd.DataFrame([{"rank": i, "key": f"k{i}", "match": "A vs B", "market": "A to win", "reason_code": c,
                        "reason": r} for i, (c, r) in enumerate(rows)])
    p = PR.Proposal.__new__(PR.Proposal)
    p.excluded = ex
    got = {s["code"]: s for s in E.exclusion_summary(p)}
    assert got["below_min_prob"]["reason"] == "System probability below the requested minimum"
    assert got["below_min_odds"]["reason"] == "Odds below the requested minimum"
    assert got["above_max_odds"]["reason"] == "Odds above the requested maximum"
    assert got["failed_check"]["reason"] == "Failed a mandatory check"
    assert got["beyond_count"]["reason"] == "Qualifies, but the requested number of selections was already reached"
    assert got["unsupported_sport"]["reason"] == "Sport not supported by the operator"
    assert got["below_min_prob"]["first"] == "System probability 62.0% is below the 70% minimum."   # exact text kept


# ---------------------------------------------------------------- regression: existing logic untouched
def test_existing_combine_and_mixed_slip_behaviour_unchanged():
    legs = pd.DataFrame([{"match_key": m, "prob": p, "price": pr} for m, p, pr in
                         (("a", 0.8, 1.30), ("b", 0.7, 1.50), ("c", 0.9, 1.10))])
    c = A.combine(legs)
    assert c["prob"] == pytest.approx(0.504) and c["price"] == pytest.approx(2.145)
    from nba_edge import mixed_slip as M
    pool = pd.DataFrame([{"key": "nba:1:pick", "match_key": "nba:1", "sport": "NBA", "competition": "NBA",
                          "match": "New York Knicks @ Boston Celtics", "t": pd.Timestamp("2026-12-18T20:00Z"),
                          "market": "Boston Celtics to win", "side": "home", "prob": 0.8, "price": 1.25,
                          "source": "model"}])
    slip, missing = M.build(["nba:1:pick"], pool)
    v = M.validate(slip, now=NOW)
    assert missing == [] and v["status"].iloc[0] == "odds_missing" and not v["blocking"].iloc[0]
    assert (C.DEFAULT_DAYS, C.DEFAULT_MIN_PROB, C.MAX_LEGS) == (5, 0.70, 50)
    from nba_edge.ui import slip as picked
    page = (ROOT / "app_pages/accumulator.py").read_text()       # the window is the operator's own: saved picks only
    assert "0.50, 0.99, 0.70" in page and picked.MAX_LEGS == C.MAX_LEGS


# ---------------------------------------------------------------- the page
PAGE = str(ROOT / "app_pages/ai_operator.py")


@pytest.fixture
def _page_env(db_path, monkeypatch):
    import streamlit as st
    for name in ("NBA_EDGE_STORAGE_REPO", "NBA_EDGE_STORAGE_TOKEN", "NBA_EDGE_STORAGE_WRITE_TOKEN"):
        monkeypatch.delenv(name, raising=False)
    st.cache_data.clear()
    soon = pd.Timestamp.now(tz="UTC").floor("min") + pd.Timedelta(hours=4)   # the page runs on the real clock
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc, "
                    "home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, uncertainty, "
                    "details_json, source) VALUES ('0022600900', ?, 'vtest', 'ensemble', ?, ?, 1, 2, 'BOS', 'NYK', "
                    "0.82, 0.18, 'strong', '{\"raw_home_win_prob\": 0.85}', 'fixture')",
                    (pd.Timestamp.now(tz="UTC").isoformat(), soon.strftime("%Y-%m-%d"), soon.isoformat()))
        con.execute("INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id, "
                    "home_team, away_team, status, source, updated_at) VALUES ('0022600900', '2026-27', ?, ?, 1, 2, "
                    "'BOS', 'NYK', 'scheduled', 't', ?)",
                    (soon.strftime("%Y-%m-%d"), soon.isoformat(), pd.Timestamp.now(tz="UTC").isoformat()))
    yield db_path
    st.cache_data.clear()


def _page_run(text=None):
    from streamlit.testing.v1 import AppTest
    at = AppTest.from_file(PAGE, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    if text is not None:
        at.text_area(key="op_text").input(text)
        at.button[0].click().run()
        assert not at.exception, at.exception
    return at


def _page_text(at) -> str:
    return "\n".join([m.value for m in at.markdown] + [c.value for c in at.caption] + [w.value for w in at.warning]
                     + [e.value for e in at.error] + [s.value for s in at.success] + [i.value for i in at.info])


def test_page_is_read_only_and_asks_for_clarification(_page_env):
    at = _page_run()
    assert "Read-only" in _page_text(at) and not at.dataframe
    at = _page_run("Build a mixed accumulator")
    assert any("How many selections" in w.value for w in at.warning)
    assert not any("save" in b.label.lower() for b in at.button)


def test_page_shows_a_traced_proposal(_page_env):
    at = _page_run("Give me 1 NBA selection at any odds")                 # 82% without a price is worth 1.22
    assert at.dataframe, _page_text(at)
    table = at.dataframe[0].value
    assert list(table["Prediction ID"]) == [1] and table["System probability"].iloc[0] == pytest.approx(0.82)
    assert table["NBA raw probability"].iloc[0] == pytest.approx(0.85)
    text = _page_text(at)
    assert "1 selection retrieved" in text and "NOT live SportyBet odds" in text
    assert not any("save" in b.label.lower() for b in at.button)


def test_page_search_shows_no_accumulator_figures(_page_env):
    at = _page_run("Show me NBA predictions")
    assert at.dataframe and not any("Combined" in m.label for m in at.metric)
    assert any("Retrieved predictions" in h.value for h in at.subheader)
    acc = _page_run("Give me 1 NBA selection at any odds")
    assert any("Combined reference odds" in m.label for m in acc.metric)


def test_page_walkthrough_with_unavailable_storage_is_not_contradictory(_page_env):
    at = _page_run("Walk through my accumulator")             # storage env vars are unset by _page_env
    heads = [h.value for h in at.subheader]
    assert not any("No saved accumulator or mixed slip was found" in h for h in heads)
    assert any(h.startswith("No walkthrough available") for h in heads)
    assert any("could not be read" in w.value for w in at.warning)


def _stale_engine(monkeypatch):
    """What Streamlit Cloud held after the PR #26 update: the old Result (no saved_filter) and no saved.select."""
    import dataclasses
    fields = [(f.name, f.type, dataclasses.field(default=f.default, default_factory=f.default_factory))
              for f in dataclasses.fields(E.Result) if f.name not in ("saved_filter", "saved_status", "saved_matches")]
    monkeypatch.setattr(E, "Result", dataclasses.make_dataclass("Result", fields))
    monkeypatch.setattr(E, "API", 2)
    monkeypatch.delattr(SV, "select")


@pytest.mark.parametrize("text", ["A nonexistent saved accumulator", "The latest slip"])
def test_page_renders_after_an_update_left_stale_modules(_page_env, monkeypatch, text):
    from nba_edge import accumulator as acc
    from nba_edge import mixed_slip_store as store
    from nba_edge.system_operator import freshness as F
    monkeypatch.setattr(acc, "load_slips", lambda *a, **k: [OLD4, NEW20])
    monkeypatch.setattr(store, "load", lambda *a, **k: [MIX_BC])
    real_reload = importlib.reload
    reloaded = []
    monkeypatch.setattr(F.importlib, "reload", lambda m: (reloaded.append(m.__name__), real_reload(m))[1])
    _stale_engine(monkeypatch)
    assert F.stale_reasons()
    at = _page_run(text)                                                   # raises on any AttributeError
    assert reloaded and F.stale_reasons() == []
    body = _page_text(at) + "\n".join(h.value for h in at.subheader)
    if text.startswith("A nonexistent"):
        assert "cannot tell which saved slip you mean by 'nonexistent'" in body
        assert "Team 0 vs Rival 0" not in body and not at.dataframe        # nothing listed
    else:
        assert "Your latest saved accumulator: 20-leg accumulator" in body and "How many" not in body


def test_page_reloads_modules_with_the_current_api_but_older_source(_page_env, monkeypatch):
    """Modules as at 6de23d9: API 3 and every interface in place, but older behaviour ("Delete my latest
    accumulator" showed the slip). Without a source digest they are reloaded, and the page refuses the deletion."""
    from nba_edge import accumulator as acc
    from nba_edge import mixed_slip_store as store
    from nba_edge.system_operator import freshness as F
    monkeypatch.setattr(acc, "load_slips", lambda *a, **k: [OLD4, NEW20])
    monkeypatch.setattr(store, "load", lambda *a, **k: [])
    real_run = E.run
    monkeypatch.setattr(E, "run", lambda text, **k: real_run("Show me my latest accumulator", **k))   # old answer
    for m in (E, P, SV):
        monkeypatch.delattr(m, "SOURCE_DIGEST")
    assert all(m.API == F.EXPECTED_API for m in (E, P, SV)) and F.stale_reasons()
    at = _page_run("Delete my latest accumulator")
    assert F.stale_reasons() == [] and E.run is not real_run
    body = _page_text(at) + "\n".join(h.value for h in at.subheader)
    assert "The operator is read-only, so it cannot delete" in body and "Your latest saved accumulator" not in body


def test_page_does_not_reload_current_modules(_page_env, monkeypatch):
    from nba_edge.system_operator import freshness as F

    def boom(m):
        raise AssertionError(f"{m.__name__} was reloaded although it is current")
    monkeypatch.setattr(F.importlib, "reload", boom)
    at = _page_run("Show me NBA predictions")
    assert at.dataframe


def test_page_with_an_old_engine_reproduces_the_live_error_and_the_guard_fixes_it(_page_env, monkeypatch):
    """The real mismatch: an old engine whose run() returns the old Result, which has no saved_filter at all."""
    import dataclasses

    from nba_edge import accumulator as acc
    from nba_edge import mixed_slip_store as store
    from nba_edge.system_operator import freshness as F
    monkeypatch.setattr(acc, "load_slips", lambda *a, **k: [OLD4, NEW20])
    monkeypatch.setattr(store, "load", lambda *a, **k: [])
    new_fields = ("saved_filter", "saved_status", "saved_matches")
    old_fields = [f for f in dataclasses.fields(E.Result) if f.name not in new_fields]
    OldResult = dataclasses.make_dataclass("Result", [(f.name, f.type, dataclasses.field(
        default=f.default, default_factory=f.default_factory)) for f in old_fields])
    real_run = E.run

    def old_run(*a, **k):
        r = real_run(*a, **k)
        return OldResult(**{f.name: getattr(r, f.name) for f in old_fields})
    monkeypatch.setattr(E, "Result", OldResult)
    monkeypatch.setattr(E, "run", old_run)
    monkeypatch.delattr(E, "API")
    assert "engine.Result has no saved_filter field" in F.stale_reasons()
    # without the guard (the page before this fix): exactly the error seen on the live app
    with monkeypatch.context() as m:
        m.setattr(F, "current_modules", lambda: (E, P))
        from streamlit.testing.v1 import AppTest
        at = AppTest.from_file(PAGE, default_timeout=60)
        at.run()
        at.text_area(key="op_text").input("Show me my saved accumulators")    # any saved-slip result
        at.button[0].click().run()
        assert at.exception and "has no attribute 'saved_filter'" in at.exception[0].message
    # with the guard: the operator modules are reloaded from disk and the page renders
    at = _page_run("Show me my saved accumulators")
    assert F.stale_reasons() == [] and E.run is not old_run and at.dataframe
    at = _page_run("A nonexistent saved accumulator")
    assert "cannot tell which saved slip you mean by 'nonexistent'" in _page_text(at)
