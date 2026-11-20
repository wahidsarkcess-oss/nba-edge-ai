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
    assert "1-1" in out and "75%" in out and "@ LAL" in out and "More picks" in out
    assert out.count('class="edge-mini"') == 1


def test_spotlight_empty_and_escaping(edb):
    d = spotlight.build(edb, now=TIP)
    assert d == {"record": None, "form": [], "day": None, "picks": []}
    assert "No upcoming games" in spotlight.html_for(d)
    d = {"record": None, "form": [], "day": None, "picks": [{
        "pick": "<b>X</b>", "opp": "Y", "pick_home": True, "prob": 0.6, "tip_et": "7:00 PM", "total": None,
        "margin": None, "confidence": "", "lineup_complete": True, "edge_pp": None, "odds": None,
        "spotlight": "Most confident"}]}
    assert "<b>X</b>" not in spotlight.html_for(d) and "&lt;b&gt;X&lt;/b&gt;" in spotlight.html_for(d)
