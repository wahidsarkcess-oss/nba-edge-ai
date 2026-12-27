"""Theme CSS safety and the Home 'Tonight' spotlight."""

import re
from datetime import timedelta

from nba_edge.ui import spotlight, theme
from tests.test_market_evidence import (
    BOS,
    LAL,
    MIA,
    NYK,
    TIP,
    _final,
    _fixture,
    _predict,
)
from tests.test_market_evidence import edb as _edb_fixture

edb = _edb_fixture


def test_css_has_no_tag_like_text():
    # Streamlit's HTML sanitizer drops a whole <style> block that contains tag-like text such as '<number>'
    body = theme.CSS.replace("<style>", "").replace("</style>", "")
    assert not re.search(r"<[a-zA-Z/!]", body)


def test_a_menu_always_fits_above_or_below_its_button():
    """One of the two has at least half the screen without half the button. A menu that was higher, such as the ten picks of a football
    match on a phone, stuck out of the screen, and its first picks could not be tapped."""
    rule = re.search(r'\[data-testid="stMenuButtonBody"\] \{([^}]*)\}', theme.CSS)[1]
    assert re.findall(r"max-height: calc\((\d+)(s?vh) - ([\d.]+)rem\) !important", rule) == [("50", "vh", "3.5"), ("50", "svh", "3.5")]


def test_spotlight_record_form_and_top_pick(edb):
    # two settled games (one win, one loss), two upcoming ones the next day
    _fixture(edb, "0022500501", BOS, LAL, TIP)
    _predict(edb, "0022500501", BOS, LAL, TIP - timedelta(hours=3), 0.6)
    _final(edb, "0022500501", BOS, LAL, 110, 100)
    _fixture(edb, "0022500502", NYK, MIA, TIP)
    _predict(edb, "0022500502", NYK, MIA, TIP - timedelta(hours=3), 0.7)
    _final(edb, "0022500502", NYK, MIA, 95, 101)
    nxt = TIP + timedelta(days=1)
    _fixture(edb, "0022500503", BOS, MIA, nxt)
    _predict(edb, "0022500503", BOS, MIA, nxt - timedelta(hours=5), 0.58, tip=nxt)
    _fixture(edb, "0022500504", LAL, NYK, nxt + timedelta(hours=2))
    _predict(edb, "0022500504", LAL, NYK, nxt - timedelta(hours=5), 0.25, tip=nxt + timedelta(hours=2))
    d = spotlight.build(edb, now=TIP + timedelta(hours=6))
    assert d["record"] == {"wins": 1, "losses": 1, "rate": 0.5} and d["form"] == [1, 0]
    assert [p["pick"] for p in d["picks"]] == ["NYK", "BOS"]          # 75% away pick first, then by tipoff
    assert d["picks"][0]["spotlight"] == "Most confident" and not d["picks"][0]["pick_home"]
    out = spotlight.html_for(d)
    assert "1-1" in out and "75%" in out and "Los Angeles Lakers vs New York Knicks" in out and "More picks" in out
    assert out.count('class="edge-mini"') == 1


def test_spotlight_empty_and_escaping(edb):
    d = spotlight.build(edb, now=TIP)
    assert d == {"record": None, "form": [], "day": None, "picks": []}
    assert "No upcoming games" in spotlight.html_for(d)
    d = {"record": None, "form": [], "day": None, "picks": [{
        "pick": "<b>X</b>", "opp": "Y", "pick_home": True, "prob": 0.6, "tip": "Sat Jan 10 0:00", "total": None,
        "margin": None, "confidence": "", "lineup_complete": True, "edge_pp": None, "odds": None,
        "spotlight": "Most confident"}]}
    assert "<b>X</b>" not in spotlight.html_for(d) and "&lt;b&gt;X&lt;/b&gt;" in spotlight.html_for(d)


def test_prediction_and_bet_cards():
    from nba_edge.ui import cards
    base = {"prediction_id": 7, "game_date": "2026-11-20", "away_team": "CHA", "home_team": "ATL",
            "home_win_prob": 0.69, "pred_away_pts": 108.2, "pred_home_pts": 113.4, "uncertainty": "lean",
            "model_version": "v1", "actual_home_pts": None, "actual_away_pts": None, "settled_at": None,
            "correct": None}
    pend = cards.prediction_card(base)
    assert "Pending" in pend and "pick <b>Atlanta Hawks</b>" in pend and "Pred 113–108" in pend and "lean" in pend
    assert 'Atlanta Hawks<span class="at">vs</span>Charlotte Hornets' in pend            # home first, like the scores
    assert pend.index("Atlanta Hawks 69%") < pend.index("Charlotte Hornets 31%")
    won = cards.prediction_card(base | {"actual_home_pts": 120, "actual_away_pts": 101, "settled_at": "x", "correct": 1})
    assert "Won" in won and "Final <b>120–101</b>" in won
    bet = {"team": "ATL", "decision_odds": 1.55, "game_date": "2026-11-20", "matchup": "CHA @ ATL",
           "bookmaker": "<Book>", "model_prob": 0.69, "decision_no_vig": 0.62, "ev": 0.07, "won": 0,
           "profit": -1.0, "clv_price_pct": 2.5, "closing_odds": 1.51}
    b = cards.bet_card(bet)
    assert "Lost -1.00u" in b and "CLV +2.5%" in b and "edge-chip green" in b and "&lt;Book&gt;" in b
    assert "Pending" in cards.bet_card(bet | {"won": None, "clv_price_pct": None, "closing_odds": None})
    assert cards.cards_html([base, base], cards.prediction_card).count('class="edge-card"') == 2


def test_evidence_hero():
    from nba_edge.ui import cards
    s = {"target": 200, "eligible_comparisons": 12, "remaining": 188}
    h = cards.evidence_hero(s)
    assert '12<span class="edge-of"> / 200' in h and "188 to go" in h and "--p:6.0" in h
    perf = {"n": 12, "sufficient": False, "model": {"log_loss": 0.61, "brier": 0.21, "accuracy": 0.67},
            "bookmaker": {"log_loss": 0.63, "brier": 0.22, "accuracy": 0.58}}
    h = cards.evidence_hero(s, perf)
    assert "Same 12 games" in h and "anecdotal until 200" in h and h.count('class="win"') == 3


def test_evidence_hero_tie_has_no_winner():
    from nba_edge.ui import cards
    perf = {"n": 5, "sufficient": False, "model": {"accuracy": 0.6712}, "bookmaker": {"accuracy": 0.6698}}
    assert 'class="win"' not in cards.evidence_hero({"target": 200, "eligible_comparisons": 5, "remaining": 195}, perf)
