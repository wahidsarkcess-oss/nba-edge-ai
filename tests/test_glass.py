"""Glass UI pieces: cards show stored values only, label what is missing, escape names and count records exactly."""

from datetime import date

import pandas as pd

from nba_edge.ui import glass as G

NBA_ROW = {
    "sport": "NBA", "competition": "NBA", "game_id": "1", "start_utc": pd.Timestamp("2026-12-21 00:30", tz="UTC"),
    "match": "TOR @ POR", "home": "POR", "away": "TOR", "p_home": 0.5747, "p_draw": None, "p_away": 0.4253,
    "pick": "POR", "pick_prob": 0.5747, "pred_home": 112.0, "pred_away": 108.0, "pred_total": 220.0,
    "total_lo": None, "total_hi": None, "confidence": "strong", "agreement_note": "not stored", "lineup": "unknown",
    "lineup_note": "", "challenger_p_home": 0.5847, "market_p_home": None, "warnings": "", "status": "prediction",
    "result": "", "correct": None, "model_version": "v005",
}


def test_card_uses_only_stored_values_and_labels_the_rest():
    html = G.prediction_card_html(NBA_ROW)
    assert "57%" in html and "POR" in html and "TOR" in html
    assert "Challenger model: POR 58%" in html
    assert "No bookmaker price is stored." in html            # missing market: said, not guessed
    assert html.count("Not available") == 2                   # market and lineups
    assert "gold-glow" in html                                # strong confidence is highlighted
    assert "Upcoming" in html and "Mon Dec 21 0:30 (Ghana time)" in html     # still Sunday evening in New York
    assert "Start time not stored" in G.prediction_card_html({**NBA_ROW, "start_utc": None})


def test_settled_cards_show_the_result_and_outcome():
    won = G.prediction_card_html({**NBA_ROW, "status": "settled", "result": "101-109", "correct": True})
    lost = G.prediction_card_html({**NBA_ROW, "status": "settled", "result": "112-99", "correct": False,
                                   "confidence": "lean"})
    assert "Final 101-109 · won" in won and 'edge-chip green">Won' in won
    assert "Final 112-99 · lost" in lost and 'edge-chip red">Lost' in lost and "gold-glow" not in lost


def test_football_card_lists_three_way_chances_and_escapes_names():
    row = {**NBA_ROW, "sport": "Football", "competition": "Premier League", "home": "<b>Arsenal</b>",
           "away": "Chelsea", "pick": "Chelsea", "p_home": 0.3, "p_draw": 0.25, "p_away": 0.45, "pick_prob": 0.45,
           "pred_home": 1.2, "pred_away": 1.6, "pred_total": 2.8, "agreement_note": "market favours home",
           "market_p_home": 0.4, "confidence": "lean"}
    html = G.prediction_card_html(row)
    assert "<b>Arsenal</b>" not in html and "&lt;b&gt;Arsenal&lt;/b&gt;" in html
    assert "Home 30% · draw 25% · away 45%." in html
    assert "1.2-1.6" in html and "Market favours home." in html


def test_monogram_and_stat_cards():
    assert G.monogram("POR") == "POR" and G.monogram("Manchester City") == "MC"
    assert G.monogram("eredivisie_T3") == "ET" and G.monogram(None) == "?"
    html = G.stat_cards_html([("Accuracy", "51.2%", "100 games", "up"), ("Units", None)])
    assert 'class="v up">51.2%' in html and 'class="v na">Not available' in html


def test_record_items_count_settled_picks_exactly():
    nba = pd.DataFrame({"game_date": pd.to_datetime(["2026-12-01", "2026-12-18", "2026-12-19"]),
                        "pick_won": [1, 0, 1]})
    fb = pd.DataFrame({"game_date": pd.to_datetime(["2026-12-19"]), "pick_won": [0]})
    items = {k: (v, n) for k, v, n in G.record_items(nba, fb, date(2026, 12, 21))}
    assert items["Settled picks"][0] == "4" and items["Won - lost"][0] == "2 - 2"
    assert items["Pick accuracy"][0] == "50.0%"
    assert items["Last 7 days"] == ("33.3%", "1 - 2")
    assert items["NBA"][0] == "66.7%" and items["Football"][0] == "0.0%"
    empty = G.record_items(pd.DataFrame(), pd.DataFrame(), date(2026, 12, 21))
    assert all(v is None for _, v, _ in empty[:3])            # nothing settled: nothing invented
    form = G.form_html(nba, fb)
    assert form.count('<i class="w">') == 2 and form.count('<i class="l">') == 2
    assert G.form_html(pd.DataFrame(), pd.DataFrame()) == ""


def test_pages_survive_a_cloud_process_holding_old_ui_modules(db_path, monkeypatch):
    """Streamlit Cloud keeps the Python process across a deploy: a palette or glass module imported before the
    update must be refreshed before a page asks for a colour or helper the old copy lacks."""
    from pathlib import Path

    from streamlit.testing.v1 import AppTest

    from nba_edge.ui import glass, palette
    monkeypatch.delattr(palette, "GREEN")                      # an old copy without the new colour
    monkeypatch.setattr(palette, "_edge_source_mtime", 0, raising=False)
    monkeypatch.delattr(glass, "record_items")
    monkeypatch.setattr(glass, "_edge_source_mtime", 0, raising=False)
    app = str(Path(__file__).resolve().parent.parent / "streamlit_app.py")
    at = AppTest.from_file(app, default_timeout=60)
    at.run()
    for page in ("market_evidence", "team_analytics", "terminal_performance"):
        at.switch_page(f"app_pages/{page}.py").run()
        assert not at.exception, (page, at.exception)
