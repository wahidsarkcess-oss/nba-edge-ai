"""The AI System Operator's picks on a phone: pick, chance, odds and match as rows like the Accumulator Builder's, and
every detail in a table with the technical columns last. Synthetic data only."""

import json
import re
from dataclasses import replace

import numpy as np
import pandas as pd

from nba_edge.system_operator import engine as E
from nba_edge.ui import cards
from tests.test_system_operator import _page_env, _page_run, _page_text, _run, db  # noqa: F401 - seeded data

LEG = {"market": "Over 1.5", "prob": .8, "price": np.nan, "match": "A & B vs C", "competition": "X",
       "t": pd.Timestamp("2026-12-26 15:00", tz="UTC")}
TECHNICAL = ["NBA raw probability", "Confidence basis", "Pool rank", "Prediction ID", "Source", "Model version", "Predicted at"]


def _rows(at) -> list[str]:
    """The listed picks as plain text, in order."""
    body = "".join(h.proto.body for h in at.get("html") if "edge-legs" in h.proto.body)
    return [" ".join(re.sub(r"<[^>]+>", " ", x).split()) for x in body.split('<div class="edge-leg">')[1:]]


def _table(at):
    return next(e for e in at.expander if e.label == "All details as a table")


def _fits_a_phone(table) -> bool:
    """The match, the pick and the chance have fixed widths that fit beside each other in a fold-out on a phone, and
    the rows are high enough for names to wrap."""
    set_up = json.loads(table.proto.columns)
    return sum(set_up[c]["width"] for c in list(table.value)[:3]) <= 328 and table.proto.row_height > 64


def test_a_row_shows_the_stored_price_or_says_that_there_is_none():
    html = cards.operator_picks([LEG, {**LEG, "market": "Under 4.5", "price": 1.29}])
    first, second = html.split('<div class="edge-leg">')[1:]
    assert "Over 1.5 <b>80%</b>" in first and "no stored price" in first and "A &amp; B vs C" in first
    assert "Under 4.5 <b>80%</b> @ 1.29" in second and "no stored price" not in second
    assert "fair 1" not in html and "Sat Dec 26 15:00 · X" in first            # the operator gives no odds of its own
    assert "fair 1.25" in cards.leg_row(LEG) and cards.operator_picks([]) == '<div class="edge-legs"></div>'


def test_the_table_starts_with_the_pick_and_ends_with_the_technical_columns(db):  # noqa: F811
    p = _run(db, "Show me the strongest 8 system predictions at any odds").proposal
    t = E.selected_table(p)
    assert list(t)[:4] == ["Fixture", "Market / system selection", "System probability", "Reference odds"]
    assert list(t)[-7:] == TECHNICAL and len(t) == len(p.selected) > 1
    assert set(t) - set(TECHNICAL) == {"Fixture", "Market / system selection", "System probability", "Reference odds",
                                       "Kick-off (Accra)", "Competition", "Sport", "Confidence", "Price source",
                                       "Why it passed"}
    assert list(t["Pool rank"]) == sorted(p.selected["rank"]) and list(t["Prediction ID"]) == list(p.selected["prediction_id"])


def test_the_page_lists_the_picks_and_folds_the_table(_page_env):  # noqa: F811
    at = _page_run("Give me 1 NBA selection at any odds")
    [row] = _rows(at)
    assert row.startswith("Boston Celtics to win 82% no stored price Boston Celtics vs New York Knicks")
    table = _table(at)
    assert not table.proto.expanded and list(table.dataframe[0].value["Prediction ID"]) == [1]
    assert _fits_a_phone(table.dataframe[0])
    text = _page_text(at)
    assert "Start times are Ghana time." in text and "The number after @" not in text          # no price is stored
    assert "Nothing is re-ranked or re-scored" in text and not any("Show more" in b.label for b in at.button)
    left_out = next(e for e in at.expander if e.label.startswith("Excluded ("))
    assert not left_out.dataframe


def test_a_long_search_shows_the_first_picks_and_more_on_request(_page_env, monkeypatch):  # noqa: F811
    real = E.run

    def many(text, **k):
        r = real(text, **k)
        rows = pd.concat([r.proposal.selected] * 95, ignore_index=True)
        rows["market"], rows["price"] = [f"Pick {i}" for i in range(95)], [1.3, np.nan] * 47 + [1.3]
        return replace(r, proposal=replace(r.proposal, selected=rows))
    monkeypatch.setattr(E, "run", many)
    at = _page_run("Show me NBA predictions")
    first = _rows(at)
    assert len(first) == 20 and first[0].startswith("Pick 0 82% @ 1.30") and first[1].startswith("Pick 1 82% no stored")
    assert "The number after @ is a stored bookmaker price, not SportyBet's." in _page_text(at)
    assert _table(at).proto.expanded and len(_table(at).dataframe[0].value) == 95       # every prediction, as before
    for left, shown in ((75, 60), (35, 95)):
        [more] = [b for b in at.button if b.label.startswith("Show more")]
        assert more.label == f"Show more ({left} left)"
        more.click().run()
        assert not at.exception and [r.split(" 82%")[0] for r in _rows(at)] == [f"Pick {i}" for i in range(shown)]
    assert not any("Show more" in b.label for b in at.button) and _table(at).proto.expanded
    at.text_area(key="op_text").input("Show me NBA predictions for the next 3 days")    # another request starts again
    at.button[0].click().run()
    assert not at.exception and len(_rows(at)) == 20


def test_what_was_left_out_names_the_match_first(_page_env):  # noqa: F811
    at = _page_run("Give me 1 NBA selection with odds of at least 2")
    assert not _rows(at)
    left_out = next(e for e in at.expander if e.label.startswith("Excluded ("))
    assert list(left_out.dataframe[0].value) == ["Fixture", "Market", "System probability", "Reference odds",
                                                 "Why excluded", "Sport", "Pool rank"]
    assert _fits_a_phone(left_out.dataframe[0])
