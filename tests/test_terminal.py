"""Prediction Terminal (upgrade part 6): the data behind the seven sections comes only from stored records, empty
stores show empty states (never invented numbers), the filters work, every page renders on an empty and a seeded
database, and the phone layout and light / dark themes are wired up."""

import json
import re
import sqlite3
import tomllib
from datetime import UTC, date, datetime, timedelta
from pathlib import Path

import pandas as pd
import pytest
import streamlit as st
from streamlit.testing.v1 import AppTest

from nba_edge import terminal as T
from nba_edge.db import get_connection
from nba_edge.ui import theme
from tests.test_market_evidence import BOS, LAL, MIA, NYK, _fixture
from tests.test_market_evidence import edb as _edb_fixture

edb = _edb_fixture
ROOT = Path(__file__).resolve().parent.parent
APP = str(ROOT / "streamlit_app.py")
PAGES = ["terminal_overview", "terminal_predictions", "terminal_models", "terminal_markets",
         "terminal_accumulators", "terminal_performance", "terminal_data_health"]
NOW = datetime(2026, 1, 10, 17, 0, tzinfo=UTC)          # Jan 10 noon US Eastern
DAY = date(2026, 1, 10)
TIP = datetime(2026, 1, 11, 0, 30, tzinfo=UTC)           # Jan 10, 7:30 PM ET


@pytest.fixture(autouse=True)
def _clear_cache():
    st.cache_data.clear()
    yield
    st.cache_data.clear()


def _iso(t):
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


ABBR = {BOS: "BOS", LAL: "LAL", NYK: "NYK", MIA: "MIA"}


def _nba(db, gid, home, away, p, tip=TIP, details=None, **cols):
    """A stored NBA prediction with every field the terminal reads (stored predictions are immutable, so the row is
    written whole)."""
    row = {"game_id": gid, "created_at": _iso(tip - timedelta(hours=20)), "model_version": "v_test",
           "model_kind": "production", "game_date": (tip - timedelta(hours=5)).strftime("%Y-%m-%d"),
           "tipoff_utc": _iso(tip), "home_team_id": home, "away_team_id": away, "home_team": ABBR[home],
           "away_team": ABBR[away], "home_win_prob": p, "away_win_prob": 1 - p,
           "details_json": json.dumps(details or {}), **cols}
    with get_connection(db) as conn:
        conn.execute(f"INSERT INTO predictions({','.join(row)}) VALUES ({','.join('?' * len(row))})",
                     tuple(row.values()))


def _football(db, gid, ph, pd_, tip=TIP, league="epl", odds=(2.0, 3.4, 4.0), score=None, created=None):
    """A stored football fixture and prediction (decimal 1X2 prices, as the free feed stores them)."""
    created = created or tip - timedelta(hours=20)
    with get_connection(db) as conn:
        conn.execute(
            "INSERT INTO league_games(league, game_id, season, game_date, tipoff_utc, home_id, home_name, away_id, "
            "away_name, status, home_score, away_score, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (league, gid, "2026", (tip - timedelta(hours=5)).strftime("%Y-%m-%d"), _iso(tip), 1, f"Home {gid}",
             2, f"Away {gid}", "final" if score else "scheduled", score[0] if score else None,
             score[1] if score else None, _iso(tip + timedelta(hours=2)) if score else _iso(created)))
        conn.execute(
            "INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, tipoff_utc, "
            "home_id, home_name, away_id, away_name, home_win_prob, draw_prob, pred_home_pts, pred_away_pts, "
            "pred_total, ml_home, ml_draw, ml_away, home_score, away_score, correct, settled_at) "
            "VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
            (league, gid, _iso(created), "epl-goals-v1", (tip - timedelta(hours=5)).strftime("%Y-%m-%d"), _iso(tip),
             1, f"Home {gid}", 2, f"Away {gid}", ph, pd_, 1.6, 1.0, 2.6, *odds,
             score[0] if score else None, score[1] if score else None,
             (1 if score[0] > score[1] else 0) if score else None, _iso(tip + timedelta(hours=3)) if score else None))


def _settled_nba(db, gid, home, away, p, tip, hs, as_):
    _nba(db, gid, home, away, p, tip=tip, actual_home_pts=hs, actual_away_pts=as_, pred_home_pts=110.0,
         pred_away_pts=104.0, pred_total=214.0, correct=int((p >= 0.5) == (hs > as_)),
         settled_at=_iso(tip + timedelta(hours=3)))


@pytest.fixture
def seeded(edb):
    """Tonight: two NBA games and two football matches with stored predictions; earlier: two settled NBA games and
    one settled football match."""
    _fixture(edb, "0022500901", BOS, LAL, TIP)
    _nba(edb, "0022500901", BOS, LAL, 0.66, details={"models_agreeing": 4, "models_total": 4, "model_spread": 0.03},
         uncertainty="moderate", lineup_complete=1, pred_total=221.5, total_lo=205.0, total_hi=238.0)
    tip2 = TIP + timedelta(hours=1)
    _fixture(edb, "0022500902", NYK, MIA, tip2)
    _nba(edb, "0022500902", NYK, MIA, 0.52, tip=tip2, uncertainty="toss-up", lineup_complete=0,
         details={"models_agreeing": 2, "models_total": 4, "model_spread": 0.11,
                  "lineup": {"uncertain": {"NYK": ["Player A"]}, "out": {}}})
    with get_connection(edb) as conn:
        conn.execute("INSERT INTO shadow_predictions(game_id, model_version, champion_version, created_at, game_date, "
                     "home_win_prob) VALUES (?,?,?,?,?,?)", ("0022500901", "v_chal", "v_test", _iso(NOW), "2026-01-10",
                                                             0.61))
        for book, h, a in (("Book A", 1.50, 2.70), ("Book B", 1.55, 2.60)):
            sid = conn.execute(
                "INSERT INTO odds_snapshots(provider, bookmaker, external_event_id, game_id, captured_at_utc, "
                "commence_time_utc, pre_tipoff, raw_payload, payload_hash, import_status, created_at_utc) "
                "VALUES ('test', ?, 'ev-901', '0022500901', ?, ?, 1, '{}', ?, 'mapped', ?)",
                (book, _iso(NOW), _iso(TIP), f"h-{book}", _iso(NOW))).lastrowid
            for sel, o in (("home", h), ("away", a)):
                conn.execute("INSERT INTO market_quotes(snapshot_id, game_id, bookmaker, market_key, market_name, "
                             "selection, provider_selection, decimal_odds, implied_probability, captured_at_utc, "
                             "source_event_id) VALUES (?,?,?,?,?,?,?,?,?,?,?)",
                             (sid, "0022500901", book, "moneyline", "h2h", sel, sel, o, 1 / o, _iso(NOW), "ev-901"))
    _football(edb, "9001", 0.55, 0.25, odds=(1.80, 3.6, 4.5))
    _football(edb, "9002", 0.36, 0.30, odds=(3.2, 3.2, 2.3))      # open game, market favours the away side
    old = datetime(2026, 1, 5, 0, 0, tzinfo=UTC)
    _fixture(edb, "0022500801", BOS, MIA, old, "final", 110, 100)
    _settled_nba(edb, "0022500801", BOS, MIA, 0.70, old, 110, 100)
    _fixture(edb, "0022500802", LAL, NYK, old, "final", 99, 101)
    _settled_nba(edb, "0022500802", LAL, NYK, 0.60, old, 99, 101)
    _football(edb, "8001", 0.50, 0.30, tip=old, score=(2, 0))
    return edb


# ================================================================== data: stored records only

def test_fixtures_and_prediction_availability(seeded):
    nba = T.nba_fixtures(DAY, db_path=seeded)
    fb = T.football_fixtures(DAY, db_path=seeded)
    assert list(nba["match"]) == ["LAL @ BOS", "MIA @ NYK"] and nba["has_prediction"].all()
    assert set(fb["game_id"]) == {"9001", "9002"} and fb["has_prediction"].all()
    assert set(fb["competition"]) == {"Premier League"}
    assert T.nba_fixtures(DAY + timedelta(days=3), db_path=seeded).empty     # nothing stored that day


def test_nba_predictions_carry_stored_fields_and_warnings(seeded):
    p = T.nba_predictions(DAY, db_path=seeded).set_index("game_id")
    a, b = p.loc["0022500901"], p.loc["0022500902"]
    assert a["p_home"] == pytest.approx(0.66) and a["pick"] == "BOS" and a["agreement_note"] == "4 of 4 models"
    assert a["total_lo"] == 205.0 and a["total_hi"] == 238.0 and a["warnings"] == ""
    assert a["challenger_p_home"] == pytest.approx(0.61)
    fair = [(1 / h) / (1 / h + 1 / x) for h, x in ((1.50, 2.70), (1.55, 2.60))]
    assert a["market_p_home"] == pytest.approx(sum(fair) / 2)          # median of the two books
    assert b["confidence"] == "toss-up" and b["lineup"] == "incomplete"
    for w in ("toss-up", "models split (2 of 4 agree)", "lineup incomplete", "1 questionable"):
        assert w in b["warnings"]
    assert pd.isna(b["market_p_home"]) or b["market_p_home"] is None   # no stored price: nothing invented


def test_football_predictions_three_way_and_market_check(seeded):
    f = T.football_predictions(DAY, db_path=seeded).set_index("game_id")
    one, two = f.loc["9001"], f.loc["9002"]
    assert one["p_draw"] == pytest.approx(0.25) and one["p_away"] == pytest.approx(0.20)
    assert one["agreement_note"] == "same favourite as the market" and one["confidence"] == "moderate"
    assert two["confidence"] == "toss-up" and "open game" in two["warnings"]
    assert two["agreement_note"] == "market favours away"
    inv = [1 / 1.80, 1 / 3.6, 1 / 4.5]
    assert one["market_p_home"] == pytest.approx(inv[0] / sum(inv))


def test_filters(seeded):
    p = T.predictions(DAY, db_path=seeded)
    assert len(p) == 4
    assert set(T.filter_predictions(p, "NBA")["sport"]) == {"NBA"}
    assert set(T.filter_predictions(p, "Football")["sport"]) == {"Football"}
    assert list(T.filter_predictions(p, confidence=["toss-up"])["game_id"]) == ["0022500902", "9002"] or \
        set(T.filter_predictions(p, confidence=["toss-up"])["game_id"]) == {"0022500902", "9002"}
    assert set(T.filter_predictions(p, warnings_only=True)["game_id"]) == {"0022500902", "9002"}
    assert T.filter_predictions(p, status="Settled").empty
    assert len(T.filter_predictions(p, status="Upcoming")) == 4
    assert set(T.filter_predictions(p, competition=["Premier League"])["sport"]) == {"Football"}
    assert len(T.uncertainty_warnings(p)) == 2


def test_settled_scores_match_the_stored_records(seeded):
    nba = T.settled_nba(seeded)
    assert len(nba) == 2 and list(nba["pick_won"]) == [1, 0]
    s = T.probability_scores(nba)
    assert s["n"] == 2 and s["accuracy"] == 0.5
    assert s["brier"] == pytest.approx(((0.70 - 1) ** 2 + (0.60 - 0) ** 2) / 2)
    hv = T.stated_vs_won(nba)
    assert hv["stated"] == pytest.approx(0.65) and hv["won"] == 0.5
    e = T.score_errors(nba)
    assert e["n"] == 2 and e["mae_home"] == pytest.approx((0 + 11) / 2)
    fb = T.settled_football(seeded)
    assert len(fb) == 1 and fb["pick_won"].iloc[0] == 1
    fs = T.probability_scores(fb)
    assert fs["brier"] == pytest.approx((0.5 - 1) ** 2 + 0.3 ** 2 + 0.2 ** 2)
    cal = T.calibration_table(nba)
    assert cal["n"].sum() == 2


def test_empty_store_shows_nothing_invented(db_path):
    for frame in (T.predictions(DAY, db_path=db_path), T.nba_fixtures(DAY, db_path=db_path),
                  T.football_fixtures(DAY, db_path=db_path), T.settled_nba(db_path), T.settled_football(db_path),
                  T.stale_fixtures(db_path, NOW), T.missing_information(db_path, NOW), T.failed_feeds(db_path, NOW),
                  T.open_alerts(db_path), T.calibration_table(pd.DataFrame())):
        assert frame.empty
    assert T.probability_scores(T.settled_nba(db_path)) == {"n": 0, "accuracy": None, "brier": None,
                                                              "log_loss": None}
    assert T.stated_vs_won(pd.DataFrame())["won"] is None
    assert T.score_errors(pd.DataFrame()) == {"n": 0}
    assert T.drift(pd.DataFrame())["verdict"] == "no settled games"
    assert T.board_summary(pd.DataFrame())["value"] == 0
    st_ = T.settlement_status(db_path, NOW)
    assert st_["predictions"].sum() == 0 and st_["settled"].sum() == 0
    f = T.freshness(db_path, NOW)
    assert len(f) and set(f.loc[f["key"].isin(["nba_predictions", "football_predictions"]), "state"]) == {"no record"}
    sc = T.sport_comparison(pd.DataFrame(), pd.DataFrame())
    assert sc["accuracy"].isna().all() and sc["sim_roi"].isna().all()


def test_data_health_finds_stale_and_overdue_games(seeded):
    later = TIP + timedelta(hours=10)                     # both tonight's games started; no result stored
    stale = T.stale_fixtures(seeded, later)
    assert {"0022500901", "0022500902", "9001", "9002"} <= set(stale["game_id"])
    s = T.settlement_status(seeded, later).set_index("sport")
    assert s.loc["NBA", "settled"] == 2 and s.loc["NBA", "overdue"] == 2
    assert s.loc["Football", "overdue"] == 2 and s.loc["Football", "settled"] == 1
    now_s = T.settlement_status(seeded, NOW).set_index("sport")
    assert now_s.loc["NBA", "waiting"] == 2 and now_s.loc["NBA", "overdue"] == 0
    miss = T.missing_information(seeded, NOW)
    assert "MIA @ NYK" in set(miss["match"])           # incomplete lineup and no stored price
    assert "LAL @ BOS" not in set(miss["match"])       # prediction, lineup and price all stored


def test_period_and_drawdown_helpers():
    df = pd.DataFrame({"game_date": pd.to_datetime(["2026-01-05", "2026-01-06", "2026-01-13"]), "sport": "NBA",
                       "pick_won": [1, 0, 1], "pick_prob": [0.6, 0.7, 0.8]})
    w = T.period_table(df, "weekly")
    assert list(w["games"]) == [1, 2] and w["accuracy"].iloc[1] == 0.5
    assert T.period_table(df, "monthly")["games"].sum() == 3
    dd = T.drawdown_series(pd.Series([1.0, -2.0, 0.5, 3.0]))
    assert list(dd["cumulative"]) == [1.0, -1.0, -0.5, 2.5] and dd["drawdown"].min() == -2.0


def test_sport_comparison_uses_the_backtest_simulation():
    strat = pd.DataFrame([{"strategy": "model_ev_raw", "sport": "football", "market": "h2h3", "settled": 10,
                           "units": -2.0}, {"strategy": "other", "sport": "nba", "market": "x", "settled": 5,
                                            "units": 9.0}])
    sc = T.sport_comparison(pd.DataFrame(), pd.DataFrame(), strat).set_index("sport")
    assert sc.loc["Football", "sim_roi"] == pytest.approx(-0.2) and pd.isna(sc.loc["NBA", "sim_roi"])


# ================================================================== pages render

def _app() -> AppTest:
    at = AppTest.from_file(APP, default_timeout=60)
    at.run()
    assert not at.exception, at.exception
    return at


def _goto(at, page):
    at.switch_page(f"app_pages/{page}.py").run()
    assert not at.exception, at.exception
    return at


def _text(at) -> str:
    return " ".join(str(e.value) for kind in ("info", "warning", "success", "caption", "markdown")
                    for e in getattr(at, kind))


def test_terminal_overview_is_the_home_page(db_path):
    at = _app()
    assert at.title[0].value == "Home"
    assert any("No NBA or football fixtures" in str(i.value) for i in at.info)


TABS = {
    "terminal_overview": ["Fixtures", "Uncertainty", "Data freshness", "Model health"],
    "terminal_models": ["Champion vs challenger", "Historical accuracy", "Calibration", "Score errors", "Drift"],
    "terminal_markets": ["Prices and value", "Model vs market", "Closing-line movement"],
    "terminal_accumulators": ["Build and check", "Saved accumulators' record"],
    "terminal_performance": ["By period", "NBA vs Football", "By market and model", "Return simulations",
                             "Drawdown"],
    "terminal_data_health": ["Sources", "Failed feeds", "Missing information", "Stale fixtures", "Settlement",
                             "Alerts"],
}


@pytest.mark.parametrize("page", PAGES)
def test_every_section_renders_on_an_empty_store(db_path, page):
    at = _goto(_app(), page)
    for tab in TABS.get(page, []):
        at.session_state[f"term_{page.removeprefix('terminal_')}_tab"] = tab
        at.run()
        assert not at.exception, (tab, at.exception)
    # no percentage or ROI appears without stored data behind it
    assert not re.search(r"ROI[^\n]{0,20}[-+]?\d+(\.\d+)?%", _text(at))


def test_sections_render_on_seeded_data(seeded, monkeypatch):
    monkeypatch.setattr(T, "et_day", lambda now=None: DAY)
    at = _app()
    assert sum(len(d.value) for d in at.dataframe) >= 4           # fixtures tables
    at.session_state["term_overview_tab"] = "Uncertainty"
    at.run()
    assert "New York Knicks vs Miami Heat" in at.dataframe[0].value["Match"].tolist()
    at = _goto(at, "terminal_predictions")
    at.segmented_control(key="term_pr_view").set_value("Table").run()     # the original tables
    nba = at.dataframe[0].value.set_index("Game")
    assert set(nba.index) == {"Boston Celtics vs Los Angeles Lakers", "New York Knicks vs Miami Heat"}
    assert nba.loc["Boston Celtics vs Los Angeles Lakers", "Home win"] == pytest.approx(0.66)
    at = _goto(at, "terminal_models")
    at.session_state["term_models_tab"] = "Historical accuracy"
    at.run()
    assert any("n=2" in m.label for m in at.metric)
    at = _goto(at, "terminal_data_health")
    assert not at.exception


def test_prediction_filters_on_the_page(seeded, monkeypatch):
    monkeypatch.setattr(T, "et_day", lambda now=None: DAY)
    at = _goto(_app(), "terminal_predictions")
    at.segmented_control(key="term_pr_view").set_value("Table").run()
    assert len(at.dataframe) == 2                                       # NBA and football tables
    at.segmented_control(key="term_pr_sport").set_value("Football").run()
    assert len(at.dataframe) == 1 and "Draw" in at.dataframe[0].value
    at.segmented_control(key="term_pr_sport").set_value("All").run()
    at.toggle(key="term_pr_warn").set_value(True).run()
    shown = [m for d in at.dataframe for m in d.value.iloc[:, 2 if "Game" not in d.value else 1].tolist()]
    assert len(at.dataframe) == 2 and len(shown) == 2                   # only the two games with warnings
    at.segmented_control(key="term_pr_days").set_value("Tomorrow").run()
    assert any("No prediction" in str(i.value) or "No predictions" in str(i.value) for i in at.info)


def _html(at) -> str:
    return " ".join(str(getattr(h, "body", h.proto)) for h in at.get("html"))


def test_prediction_cards_show_stored_values_only(seeded, monkeypatch):
    monkeypatch.setattr(T, "et_day", lambda now=None: DAY)
    at = _goto(_app(), "terminal_predictions")
    assert at.segmented_control(key="term_pr_view").value == "Cards" and not at.dataframe
    html = _html(at)
    n_cards = html.count('class="edge-card edge-pcard')
    stored = T.predictions(DAY, DAY, db_path=seeded)
    assert n_cards == len(stored) >= 3                                   # one card per stored prediction
    for team in ("Los Angeles Lakers", "Boston Celtics", "Miami Heat", "New York Knicks"):
        assert team in html
    assert "66%" in html                                                 # LAL @ BOS: stored home chance 0.66
    assert "Predicted winner" in html and "Win probability" in html
    assert "Not available" in html                                       # unstored values are labelled, not guessed
    at.segmented_control(key="term_pr_sport").set_value("Football").run()
    fb_html = _html(at)
    assert fb_html.count('class="edge-card edge-pcard') == int((stored["sport"] == "Football").sum()) >= 1
    assert "Lakers" not in fb_html and "Home " in fb_html
    # the overview shows the day's strongest upcoming predictions as cards too
    at = _goto(at, "terminal_overview")
    assert any(h.value == "Strongest predictions" for h in at.subheader)


def test_accumulator_hands_legs_to_the_builder_without_saving(db_path, monkeypatch):
    from nba_edge import accumulator as A
    soon = pd.Timestamp.now(tz="UTC") + pd.Timedelta(hours=3)
    legs = pd.DataFrame([
        {"key": "soccer:1:over", "match_key": "soccer:1", "sport": "Soccer", "competition": "Premier League",
         "match": "A v B", "t": soon, "market": "Over 1.5 goals", "side": "over",
         "prob": 0.8, "price": 1.3, "source": "goals", "value": None, "beats_market": False},
        {"key": "nba:2:home", "match_key": "nba:2", "sport": "NBA", "competition": "NBA", "match": "C @ D",
         "t": soon, "market": "D to win", "side": "home", "prob": 0.7, "price": 1.5,
         "source": "model", "value": None, "beats_market": False}])
    monkeypatch.setattr(A, "pool", lambda days=5, now=None, db_path=None, goals=None: legs)
    saved = []
    monkeypatch.setattr(A, "save_slip", lambda *a, **k: saved.append(a))
    at = _goto(_app(), "terminal_accumulators")
    at.multiselect(key="term_acc_legs").set_value(["soccer:1:over", "nba:2:home"]).run()
    assert not at.exception
    assert any(m.value == f"{0.8 * 0.7:.1%}" for m in at.metric)       # combined chance of unrelated legs
    at.button[0].click().run()
    assert at.session_state["acc_legs"] == ["soccer:1:over", "nba:2:home"] and not saved


# ================================================================== navigation, phone layout and themes

def test_navigation_keeps_every_existing_page_and_adds_the_terminal():
    src = (ROOT / "streamlit_app.py").read_text()
    for page in PAGES:
        assert f'"app_pages/{page}.py"' in src and (ROOT / "app_pages" / f"{page}.py").exists()
    for existing in ("dashboard", "edge_today", "today", "accumulator", "mixed_slip", "value_board",
                     "market_intelligence", "performance_ledger", "data_collection", "workspace"):
        assert f'"app_pages/{existing}.py"' in src
    assert src.index('"Main": [') < src.index('"Prediction Terminal": [') < src.index('"Overview": [')


def test_phone_tab_bar_points_at_terminal_sections():
    src = (ROOT / "streamlit_app.py").read_text()
    assert len(theme.MOBILE_TABS) == 5
    for path, label, icon in theme.MOBILE_TABS:
        assert (ROOT / path).exists() and f'"{path}"' in src and label and icon.startswith(":material/")
    assert theme.MOBILE_TABS[0][0] == "app_pages/terminal_overview.py"


def test_phone_rules_cover_metrics_and_tab_bar():
    css = theme.CSS
    phone = css[css.index("@media (max-width: 640px)"):]
    assert "grid-template-columns: repeat(2, minmax(0, 1fr))" in phone      # 2-up stat cards
    assert "edge_mobile_nav" in css and "overflow-x: clip" in css               # tab bar, no sideways scroll


def _contrast(fg, bg):
    def lum(hexc):
        rgb = [int(hexc[i:i + 2], 16) / 255 for i in (1, 3, 5)]
        lin = [c / 12.92 if c <= 0.04045 else ((c + 0.055) / 1.055) ** 2.4 for c in rgb]
        return 0.2126 * lin[0] + 0.7152 * lin[1] + 0.0722 * lin[2]
    hi, lo = sorted((lum(fg), lum(bg)), reverse=True)
    return (hi + 0.05) / (lo + 0.05)


def test_config_is_one_dark_black_and_gold_look():
    cfg = tomllib.loads((ROOT / ".streamlit" / "config.toml").read_text())
    theme_cfg = cfg["theme"]
    assert theme_cfg["base"] == "dark"                          # the same look on every device and system setting
    assert "light" not in theme_cfg and "dark" not in theme_cfg
    assert theme_cfg["primaryColor"] == "#D4AF37"               # metallic gold accent
    assert theme_cfg["greenColor"] == "#22C55E" and theme_cfg["redColor"] == "#EF4444"   # gains and losses
    assert theme_cfg["backgroundColor"] == "#08090B" and theme_cfg["secondaryBackgroundColor"] == "#101114"
    assert theme_cfg["textColor"] == "#F5F5F5"
    assert theme_cfg["backgroundColor"].startswith("#0") and theme_cfg["sidebar"]["backgroundColor"].startswith("#0")
    assert _contrast(theme_cfg["textColor"], theme_cfg["backgroundColor"]) >= 7         # readable body text
    assert _contrast(theme_cfg["textColor"], theme_cfg["secondaryBackgroundColor"]) >= 7
    assert _contrast(theme_cfg["primaryColor"], theme_cfg["backgroundColor"]) >= 4.5    # gold text and links
    chart = theme_cfg["chartCategoricalColors"]
    assert len(chart) == len(set(chart)) >= 6
    # the rest of the production settings are untouched
    assert cfg["server"]["maxUploadSize"] == 200 and cfg["client"]["toolbarMode"] == "minimal"
    assert cfg["browser"]["gatherUsageStats"] is False


def test_css_is_black_and_gold_glass_with_no_old_ember():
    css = theme.CSS.upper()
    for old in ("#C2410C", "#EA580C", "#FB923C", "#F97316", "#2DD4BF"):
        assert old not in css
    for colour in ("#08090B", "#101114", "#D4AF37", "#FFD700", "#F5F5F5", "#A1A1AA", "#71717A", "#22C55E", "#EF4444",
                   "RGBA(255,255,255,0.045)", "RGBA(255,255,255,0.12)", "RGBA(212,175,55,0.15)"):
        assert colour in css, colour
    assert not hasattr(theme, "dark_css")                       # no light/dark split any more


def test_glass_design_system_classes_and_motion_rules():
    css = theme.CSS
    for cls in (".glass-panel", ".glass-card", ".glass-sidebar", ".glass-button", ".gold-glow",
                ".glass-navigation-item", ".glass-stat-card"):
        assert cls in css, cls
    blurs = [int(b) for b in re.findall(r"blur\((\d+)px\)", css)]
    assert blurs and all(16 <= b <= 24 for b in blurs)                    # 16-24 px backdrop blur only
    assert "@media (prefers-reduced-motion: reduce)" in css
    assert '[data-glass="card"]' in css and "dataset.glass" in theme.GLASS_JS   # bordered containers become glass
    assert "MutationObserver" in theme.GLASS_JS and "fetch(" not in theme.GLASS_JS
    assert theme.css() == theme.CSS                                       # read from edge.css


def _snapshot(db):
    with sqlite3.connect(db) as c:
        tables = [r[0] for r in c.execute("SELECT name FROM sqlite_master WHERE type='table'")]
        return {t: c.execute(f"SELECT * FROM {t}").fetchall() for t in tables}


def test_terminal_writes_nothing(seeded):
    before = _snapshot(seeded)
    T.predictions(DAY, db_path=seeded)
    T.freshness(seeded, NOW)
    T.missing_information(seeded, NOW)
    T.settlement_status(seeded, NOW)
    T.stale_fixtures(seeded, NOW)
    T.model_health(seeded)
    assert _snapshot(seeded) == before
