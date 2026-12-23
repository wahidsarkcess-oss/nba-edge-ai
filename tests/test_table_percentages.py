"""A percentage in a table says what its value is: a 0.75 chance reads 75%, not 1%, and never an error mark."""

import ast
import json
import re
from datetime import UTC, datetime, timedelta
from pathlib import Path

import pytest

from nba_edge.markets import lines
from tests import test_leagues as college
from tests.test_college_over_under import _put
from tests.test_lines import _pred, _q, patch  # noqa: F401 - patch: made-up predictions and prices for the lines page
from tests.test_sportybet_names_shown import _game, _open, _own_files, db  # noqa: F401

ROOT = Path(__file__).resolve().parent.parent
# what a table's printf format may hold (sprintf-js, as Streamlit uses it); anything else shows the raw number in red
PLACEHOLDER = re.compile(r"%(?:%|\+?(?:0|'[^$])?-?\d*(?:\.\d+)?[b-gijostTuvxX])")


def _formats(source: str):
    """(line, column type, format, highest value) of every number and bar column in a page's code."""
    for call in ast.walk(ast.parse(source)):
        kind = getattr(getattr(call, "func", None), "attr", None)
        if kind in ("NumberColumn", "ProgressColumn"):
            args = {k.arg: k.value.value for k in call.keywords if isinstance(k.value, ast.Constant)}
            if args.get("format"):
                yield call.lineno, kind, args["format"], args.get("max_value")


def _wrong(source: str) -> list[int]:
    """Lines whose format can't be printed, or adds a % sign to a value that isn't known to run from 0 to 100."""
    return [line for line, _, fmt, top in _formats(source)
            if "%" in PLACEHOLDER.sub("", fmt) or ("%%" in fmt and top != 100)]


def test_the_check_finds_the_old_mistakes():
    column = "st.column_config.{}(format='{}', min_value=0, max_value={})".format
    assert _wrong(column("ProgressColumn", "%.0f%%", 1)) and _wrong(column("NumberColumn", "%+.1%", 1))
    assert not _wrong(column("ProgressColumn", "percent", 1)) and not _wrong(column("ProgressColumn", "%.1f%%", 100))
    assert not _wrong(column("NumberColumn", "%+.2f", 1))


def test_no_page_formats_a_percentage_wrongly():
    files = [*(ROOT / "app_pages").glob("*.py"), *(ROOT / "nba_edge").rglob("*.py")]
    sources = {p.relative_to(ROOT).as_posix(): p.read_text(encoding="utf-8") for p in files}
    assert sum(len(list(_formats(s))) for s in sources.values()) > 200                  # the check does see the columns
    assert {f: _wrong(s) for f, s in sources.items() if _wrong(s)} == {}


def _bars(at) -> dict[str, list[float]]:
    """The numbers beside every bar on the page, as Streamlit prints them ("percent" multiplies by 100)."""
    out = {}
    for d in at.dataframe:
        for name, c in json.loads(d.proto.columns or "{}").items():
            c = c.get("type_config") or {}
            if c.get("type") == "progress":
                values = d.value[name].dropna().astype(float)
                assert values.between(c["min_value"], c["max_value"]).all()
                out.setdefault(name, []).extend(round(v * 100, 2) if c["format"] == "percent" else
                                                float((c["format"] % v).rstrip("%")) for v in values)
    return out


@pytest.mark.parametrize(("page", "session", "names"), [
    ("goals_screener", {}, {"Estimated probability"}),
    ("leagues", {"lg_league": "laliga"}, {"Both score", "Over 2.5", "Home 2+ goals", "Away 2+ goals"})])
def test_football_bars_say_the_chance(db, page, session, names):  # noqa: F811 - the imported fixture
    if page == "leagues":                                  # its score model wants 50 earlier matches, not only 24
        start = datetime.now(UTC) - timedelta(days=80)
        pairs = (("Barcelona", "Getafe"), ("Levante", "Athletic Club"))
        college.store.upsert_games([_game(f"old{i}{home}", home, away, (2, 1), start + timedelta(days=i))
                                    for i in range(20) for home, away in pairs], db)
    bars = _bars(_open(page, **session))
    assert set(bars) == names and all(max(v) > 20 for v in bars.values()), bars


def test_a_top_ten_estimate_reads_as_its_chance(db):  # noqa: F811 - the imported fixture
    from nba_edge.leagues import goals
    best = goals.screen(["laliga"], db).set_index("game_id").loc["up", "best_prob"]
    [table] = [d for d in _open("goals_screener").dataframe if "Best selection" in d.value]
    [card] = [h.proto.body for h in _open("today").get("html") if "Screens passed" in h.proto.body]
    column = json.loads(table.proto.columns)["Estimate"]["type_config"]                 # "percent" multiplies by 100
    assert 0.5 < best < 1 and table.value["Estimate"].tolist() == [best] and column["format"] == "percent"
    assert f'<div class="k">Chance</div><div class="v">{best:.0%}</div>' in card


def test_a_college_chance_reads_as_one(db_path):
    _put(db_path)
    table = _open("leagues", lg_league="ncaab").dataframe[-1]
    column = json.loads(table.proto.columns)["Chance"]["type_config"]                   # "percent" multiplies by 100
    assert table.value["Chance"].tolist() == [.66] and column["format"] == "percent"


def test_other_leagues_and_nba_lines(db_path, patch):  # noqa: F811 - the imported fixture
    _put(db_path, league="nfl", pred=(27., 20.), line=43.5)
    [chance] = _bars(_open("leagues", lg_league="nfl"))["Prob."]
    assert 50 < chance < 100
    patch([_pred()], [_q(1, "total", "over", 225.5, 1.87, "2026-11-19T14:30:00Z"),
                      _q(1, "total", "under", 225.5, 1.95, "2026-11-19T14:30:00Z")])
    [lean] = lines.lines_vs_model()["lean_prob"]
    assert _bars(_open("totals_spreads"))["lean_prob"] == [round(lean * 100, 2)] and 0.5 < lean < 1
