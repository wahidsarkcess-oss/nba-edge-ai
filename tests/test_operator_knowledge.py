"""Questions about the app answered by the AI System Operator (nba_edge.system_operator.knowledge): rules-based,
read-only, from stored records and the app's own page descriptions. Synthetic data only."""

import hashlib
import re
import sqlite3
from datetime import UTC, date, datetime, timedelta

import pandas as pd
import pytest

from nba_edge import terminal as T
from nba_edge.leagues import goals, store
from nba_edge.system_operator import engine as E
from nba_edge.system_operator import freshness as F
from nba_edge.system_operator import knowledge as K
from tests.test_system_operator import _page_env, _page_run, _page_text  # noqa: F401 - page fixture

NOW = datetime(2026, 12, 18, 10, 0, tzinfo=UTC)
START = datetime(2026, 11, 1, 15, 0, tzinfo=UTC)


# ---------------------------------------------------------------- recognising questions
@pytest.mark.parametrize("text, topic", [
    ("help", "help"), ("What can you do?", "help"), ("What can I ask?", "help"),
    ("How accurate are NBA picks this month?", "accuracy"), ("What's the hit rate of over 2.5 goals?", "accuracy"),
    ("How good are the football predictions?", "accuracy"), ("How often do the NBA picks win?", "accuracy"),
    ("Show me the track record for BTTS", "accuracy"), ("What is the win rate of the predictions", "accuracy"),
    ("How did my accumulators do?", "slips"), ("How have my slips been doing this week?", "slips"),
    ("My accumulator record", "slips"), ("How many of my accas won?", "slips"),
    ("Why did my last accumulator lose?", "slip_loss"), ("Why did my mixed slip lose", "slip_loss"),
    ("Which leg lost?", "slip_loss"), ("What went wrong with my last acca", "slip_loss"),
    ("When was the data last updated?", "freshness"), ("Is the data up to date?", "freshness"),
    ("When were the odds last refreshed", "freshness"), ("Which models are active?", "models"),
    ("What model version is used", "models"), ("List all pages", "pages"), ("What pages are there", "pages"),
    ("What does the Market Evidence page show?", "page"), ("What is the Accumulator Builder page", "page"),
    ("Which page shows closing-line value?", "page"), ("Where can I see my saved slips?", "page"),
    ("Explain the Feature Lab page", "page"), ("Where can I follow my slip live?", "page"),
    ("Is my slip winning right now?", "page"), ("Are my last two accumulators still winning?", "page"),
    ("Follow my mixed slip", "page"),
    ("What's today looking like?", "briefing"), ("daily briefing", "briefing"), ("Brief me", "briefing"),
    ("Morning briefing please", "briefing"), ("Catch me up", "briefing"), ("What is on today?", "briefing"),
    ("How does today look?", "briefing"), ("Today's summary", "briefing"), ("Give me a rundown", "briefing"),
])
def test_questions_about_the_app_are_recognised(text, topic):
    assert K.detect(text) == topic


@pytest.mark.parametrize("text", [
    # requests for predictions and saved slips keep going to the existing operator, unchanged
    "Give me 6 NBA legs", "Show me my latest accumulator", "Give me 5 legs, my 4-leg acca was deleted",
    "Show me 10 football selections over 1.5 with minimum probability 60%", "Walk me through my mixed slip",
    "Give me the most accurate NBA picks for tonight", "Build me an accumulator of the best picks",
    "Delete my last accumulator", "Show me my accumulators", "What are today's NBA picks",
    "Show me my saved accumulator from 12 December", "Give me 3 football selections double chance 12",
    "Give me today's 5 best legs", "What's on today in the NBA, give me 4 legs", "Show me today's football picks",
])
def test_requests_for_predictions_and_saved_slips_are_not_taken_as_questions(text):
    assert K.detect(text) is None


def test_the_engine_answers_questions_and_leaves_requests_to_the_parser(db_path):
    res = E.run("help", now=NOW, db_path=db_path)
    assert res.kind == "answer" and res.answer.topic == "help" and res.proposal is None
    res = E.run("Give me 6 NBA legs", now=NOW, db_path=db_path, pool_fn=lambda days: pd.DataFrame(
        columns=["key", "match_key", "sport", "competition", "match", "t", "market", "side", "prob", "price",
                 "source"]))
    assert res.kind == "proposal" and res.answer is None and res.proposal.constraints.count == 6


# ---------------------------------------------------------------- periods
@pytest.mark.parametrize("text, start, end", [
    ("how accurate today", date(2026, 12, 18), date(2026, 12, 18)),
    ("how accurate yesterday", date(2026, 12, 17), date(2026, 12, 17)),
    ("accuracy this week", date(2026, 12, 14), date(2026, 12, 18)),          # Monday 14 December
    ("accuracy last week", date(2026, 12, 7), date(2026, 12, 13)),
    ("accuracy in the last 30 days", date(2026, 11, 19), date(2026, 12, 18)),
    ("accuracy this month", date(2026, 12, 1), date(2026, 12, 18)),
    ("accuracy last month", date(2026, 11, 1), date(2026, 11, 30)),
    ("accuracy in november", date(2026, 11, 1), date(2026, 11, 30)),
    ("accuracy in december", date(2026, 12, 1), date(2026, 12, 18)),
    ("accuracy", None, None),
])
def test_periods_named_in_a_question(text, start, end):
    s, e, label = K.period(text, NOW)
    assert (s, e) == (start, end) and label


# ---------------------------------------------------------------- accuracy
def _settled(sport, dates_won_prob):
    return pd.DataFrame({"game_date": pd.to_datetime([d for d, _w, _p in dates_won_prob]), "sport": sport,
                         "pick_won": [w for _d, w, _p in dates_won_prob],
                         "pick_prob": [p for _d, _w, p in dates_won_prob]})


def test_accuracy_uses_the_settled_records_for_the_period_asked(db_path, monkeypatch):
    monkeypatch.setattr(T, "settled_nba", lambda db=None: _settled("NBA", [
        ("2026-12-02", 1, .70), ("2026-12-10", 0, .60), ("2026-12-15", 1, .80), ("2026-11-20", 0, .65)]))
    monkeypatch.setattr(T, "settled_football", lambda db=None: _settled("Football", [("2026-12-05", 1, .5)]))
    a = K.answer("How accurate are NBA picks this month?", now=NOW, db_path=db_path)
    assert a.topic == "accuracy" and "this month" in a.title
    row = a.table.set_index("Predictions").loc["NBA match winner"]
    assert row["Settled"] == 3 and row["Won"] == pytest.approx(2 / 3)
    assert row["Average stated chance"] == pytest.approx(.7)
    assert list(a.table["Predictions"]) == ["NBA match winner"]              # only NBA was asked about
    every = K.answer("How accurate are the predictions?", now=NOW, db_path=db_path).table.set_index("Predictions")
    assert every.loc["NBA match winner", "Settled"] == 4 and every.loc["Football match result (1X2)", "Settled"] == 1


def _goals_db(db_path):
    rows, i = [], 0
    for _ in range(12):
        for h, a, hs, as_ in (("A", "B", 3, 2), ("C", "D", 0, 0)):
            t = START + timedelta(days=i)
            rows.append({"league": "epl", "game_id": f"g{i}", "season": 2027, "game_date": t.date().isoformat(),
                         "tipoff_utc": t.strftime("%Y-%m-%dT%H:%MZ"), "home_id": h, "home_name": h, "home_abbr": h,
                         "away_id": a, "away_name": a, "away_abbr": a, "neutral": 0, "status": "final",
                         "home_score": hs, "away_score": as_})
            i += 1
    kick = NOW - timedelta(days=2)
    rows.append({**rows[0], "game_id": "g100", "game_date": kick.date().isoformat(),
                 "tipoff_utc": kick.strftime("%Y-%m-%dT%H:%MZ"), "status": "scheduled", "home_score": None,
                 "away_score": None})
    store.upsert_games(rows, db_path)
    goals.record_predictions("epl", db_path, kick - timedelta(hours=5))
    with sqlite3.connect(db_path) as con:
        con.execute("UPDATE league_games SET status='final', home_score=0, away_score=1 WHERE game_id='g100'")
    goals.settle_predictions("epl", db_path, kick + timedelta(hours=3))
    return kick


def test_goals_accuracy_comes_from_settled_saved_goals_predictions(db_path):
    _goals_db(db_path)
    a = K.answer("What's the hit rate of over 2.5 goals?", now=NOW, db_path=db_path)
    assert list(a.table["Predictions"]) == ["Goals: Over 2.5"]               # "2.5" is read as the 2.5 line
    r = a.table.iloc[0]
    assert r["Settled"] == 1 and r["Won"] == 0                               # 0-1: under 2.5 goals
    both = K.answer("Track record of first half over 0.5 and BTTS", now=NOW, db_path=db_path)
    assert list(both.table["Predictions"]) == ["Goals: First-half Over 0.5", "Goals: Both Teams to Score"]
    assert both.table.iloc[0]["Settled"] == 0 and both.table.iloc[1]["Won"] == 0
    assert "no settled saved predictions" in both.lines[0]                   # first half waits for half-time scores


# ---------------------------------------------------------------- saved slips
def _leg(gid, side, p):
    return {"key": f"epl:{gid}:{side}", "match_key": f"epl:{gid}", "sport": "Soccer", "competition": "EPL",
            "match": "A vs B", "t": "2026-12-16T10:00:00+00:00", "market": f"label {side}", "side": side, "prob": p,
            "price": 1.5}


def _loaders(db_path):
    kick = _goals_db(db_path)
    slips = [{"id": "s1", "name": "Weekend acca", "created_at": (kick - timedelta(hours=8)).isoformat(),
              "legs": [_leg("g100", "o25", .56), _leg("g100", "u35", .68)]},
             {"id": "s2", "name": "Old double", "created_at": "2026-11-02T10:00:00+00:00",
              "legs": [_leg("g1", "u35", .7), _leg("g0", "o25", .6)]},
             {"id": "s3", "name": "Pending", "created_at": (NOW - timedelta(hours=1)).isoformat(),
              "legs": [{**_leg("g999", "o15", .8), "match": "X vs Y"}]}]
    mixed = [{"id": "m1", "booking_code": "BC1", "created_at": "2026-12-10T09:00:00+00:00", "stake": 5,
              "legs": [_leg("g1", "u35", .7)]},
             {"id": "m2", "booking_code": "GONE", "created_at": "2026-12-11T09:00:00+00:00", "stake": 5,
              "removed_at": "2026-12-12T09:00:00+00:00", "legs": [_leg("g1", "u35", .7)]}]
    return {"load_accumulators": lambda: slips, "load_mixed": lambda: mixed}


def test_saved_slip_results_are_counted_from_the_existing_graders(db_path):
    a = K.answer("How did my accumulators do?", now=NOW, db_path=db_path, saved_loaders=_loaders(db_path))
    assert a.topic == "slips"
    # s1 lost (Over 2.5 lost), s2 won (C v D 0-0 under 3.5; A v B 3-2 over 2.5), s3 pending, m1 won; m2 removed
    assert a.lines[0] == "4 saved slip(s) in all time: 2 won, 1 lost, 1 still pending."
    assert "Win rate of settled slips: 66.7%" in a.lines[1]
    assert "GONE" not in set(a.table["Name / code"])
    month = K.answer("How have my slips been doing this month?", now=NOW, db_path=db_path,
                     saved_loaders=_loaders(db_path))
    assert month.lines[0].startswith("3 saved slip(s) in this month")       # the November slip is left out
    mixed_only = K.answer("How did my mixed slips do?", now=NOW, db_path=db_path, saved_loaders=_loaders(db_path))
    assert set(mixed_only.table["Type"]) == {"mixed slip"} and len(mixed_only.table) == 1


def test_why_a_slip_lost_names_the_losing_legs_with_their_final_scores(db_path):
    a = K.answer("Why did my last accumulator lose?", now=NOW, db_path=db_path, saved_loaders=_loaders(db_path))
    assert a.topic == "slip_loss" and "Weekend acca" in a.title and "1 of 2 legs won" in a.title
    assert a.lines[0] == "1 leg(s) lost:"
    assert "label o25" in a.lines[1] and "final score A 0-1 B" in a.lines[1] and "56%" in a.lines[1]
    assert any("about a 38% chance" in x for x in a.lines)                  # 0.56 x 0.68 before kick-off


def test_no_lost_slip_and_unreadable_storage_are_said_plainly(db_path):
    def boom():
        raise OSError("storage offline")
    a = K.answer("Why did my last acca lose?", now=NOW, db_path=db_path,
                 saved_loaders={"load_accumulators": boom, "load_mixed": list})
    assert a.title == "No saved slips were found." and any("could not be read (OSError: storage offline)" in x
                                                           for x in a.lines)


# ---------------------------------------------------------------- data, models and pages
def test_freshness_reports_stale_sources(db_path, monkeypatch):
    f = pd.DataFrame({"key": ["odds", "results"], "source": ["Odds", "NBA results"],
                      "last_success_utc": ["2026-12-18T08:00:00+00:00", "2026-12-15T08:00:00+00:00"],
                      "last_failure_utc": [None, None], "status_reported": [None, None], "age_hours": [2.0, 74.0],
                      "limit_hours": [30.0, 36.0], "state": ["fresh", "stale"]})
    monkeypatch.setattr(T, "freshness", lambda db=None, now=None: f)
    a = K.answer("When was the data last updated?", now=NOW, db_path=db_path)
    assert a.title == "1 of 2 data sources are stale or have no record."
    assert a.lines[0].startswith("NBA results: stale, last update 2026-12-15 08:00 UTC (74 hours ago, limit 36)")


def test_models_lists_the_active_nba_models_and_recent_football_versions(db_path, monkeypatch):
    from nba_edge import active_models
    monkeypatch.setattr(active_models, "champion_banner", lambda short=True: "TOTALS: m001 · MONEYLINE: v004")
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO league_predictions(league, game_id, created_at, model_version, game_date, home_id, "
                    "away_id, home_win_prob, draw_prob) VALUES ('epl','x','2026-12-17T10:00:00+00:00','epl-goals-v1',"
                    "'2026-12-18','A','B',0.5,0.25)")
    a = K.answer("Which models are active?", now=NOW, db_path=db_path)
    assert a.lines[0] == "NBA active models: TOTALS: m001 · MONEYLINE: v004."
    assert "epl-goals-v1 (1)" in a.lines[1]


def test_pages_come_from_the_apps_own_navigation():
    pages = K.nav()
    titles = {p["title"] for p in pages}
    assert len(pages) >= 40 and {"AI System Operator", "System Status", "Market Evidence"} <= titles
    a = K.answer("What does the Market Evidence page show?")
    assert a.title == "Market Evidence (Research Centre)" and "Evidence lifecycle" in a.lines[0]
    which = K.answer("Which page shows closing-line value?")
    assert any("Market Intelligence" in x for x in which.lines)
    dup = K.answer("What does the Market Intelligence page show?")
    assert dup.title == "2 pages are called Market Intelligence" and len(dup.lines) == 2
    slips = K.answer("What does the My Slips page show?")
    assert slips.title == "My Slips (Main)" and "SportyBet" in slips.lines[0]
    for ask in ("Where can I follow my slip live?", "Is my slip winning right now?", "Follow my accumulator"):
        live = K.answer(ask)
        assert live.title == "Live Slips (Main)" and "the score of every leg" in live.lines[0], ask
    every = K.answer("List all pages")
    assert len(every.table) == len(pages) and every.title.startswith(f"{len(pages)} pages")
    none = K.answer("What does the zzqx page show?")
    assert none.title == "I couldn't match that to a page."


def test_the_navigation_is_parsed_never_run(tmp_path):
    nav = tmp_path / "app.py"
    nav.write_text('raise SystemExit("never executed")\n'
                   'PERSONAL_NAV = {"Lab": [P("app_pages/x.py", "X Page", ":material/x:", "Shows X.")]}\n')
    assert K.nav(nav) == [{"section": "Lab", "path": "app_pages/x.py", "title": "X Page", "icon": ":material/x:",
                           "help": "Shows X."}]


# ---------------------------------------------------------------- read-only and freshness guard
def _snapshot(db):
    with sqlite3.connect(db) as con:
        tables = [r[0] for r in con.execute("SELECT name FROM sqlite_master WHERE type='table' ORDER BY 1")]
        return hashlib.sha256(repr([con.execute(f"SELECT * FROM {t}").fetchall() for t in tables]).encode()).hexdigest()


def test_answering_questions_changes_nothing(db_path):
    loaders = _loaders(db_path)
    before = _snapshot(db_path)
    for q in ("help", "What's today looking like?", "How accurate are the predictions?", "How did my accumulators do?",
              "Why did my last accumulator lose?", "When was the data last updated?", "Which models are active?",
              "List all pages", "What does the Market Evidence page show?"):
        assert E.run(q, now=NOW, db_path=db_path, saved_loaders=loaders, pool_fn=_today_pool).kind == "answer"
    assert _snapshot(db_path) == before


def test_the_knowledge_module_is_kept_fresh_with_the_other_operator_modules():
    assert "knowledge" in F.RELOAD_ORDER and F.RELOAD_ORDER.index("knowledge") < F.RELOAD_ORDER.index("engine")
    assert E.API == F.EXPECTED_API and "answer" in E.Result.__dataclass_fields__
    assert K.SOURCE_DIGEST == F.current_digest(K.__file__)


# ---------------------------------------------------------------- the page
def test_the_page_shows_answers_read_only(_page_env):  # noqa: F811 - the imported fixture
    at = _page_run()
    assert "Questions:" in _page_text(at)
    at = _page_run("What can you do?")
    text = _page_text(at)
    assert "What you can ask" in text and "Read-only; nothing was changed." in text and not at.dataframe
    assert not any("save" in b.label.lower() for b in at.button)
    at = _page_run("List all pages")
    assert at.dataframe and "AI System Operator" in set(at.dataframe[0].value["Page"])
    at = _page_run("What's today looking like?")                           # the real clock and the page's pool
    text = _page_text(at)
    assert "Daily briefing:" in text and "Yesterday:" in text and "Read-only; nothing was changed." in text


# ---------------------------------------------------------------- daily briefing
def _today_pool(days):
    rows = [("nba:1:home", "nba:1", "NBA", "BOS vs NYK", "2026-12-18T23:00:00+00:00", "BOS to win", .82, 1.25, "model"),
            ("nba:1:over", "nba:1", "NBA", "BOS vs NYK", "2026-12-18T23:00:00+00:00", "Over 221.5", .61, 1.9,
             "model"),
            ("epl:9:o15", "epl:9", "Soccer", "A vs B", "2026-12-18T15:00:00+00:00", "Over 1.5 goals", .74, None,
             "goals screener"),
            ("epl:8:home", "epl:8", "Soccer", "C vs D", "2026-12-18T17:30:00+00:00", "C to win", .55, 1.8,
             "model"),
            ("nba:2:home", "nba:2", "NBA", "LAL vs MIA", "2026-12-19T01:00:00+00:00", "LAL to win", .9, 1.1,
             "model")]                                                       # tomorrow in Accra: not today
    return pd.DataFrame(rows, columns=["key", "match_key", "sport", "match", "t", "market", "prob", "price",
                                       "source"]).assign(competition="x", side="s")


def _fresh(stale):
    return pd.DataFrame({"key": ["odds"], "source": ["Odds"], "last_success_utc": ["2026-12-18T08:00:00+00:00"],
                         "last_failure_utc": [None], "status_reported": [None], "age_hours": [50.0 if stale else 2.0],
                         "limit_hours": [30.0], "state": ["stale" if stale else "fresh"]})


def test_the_daily_briefing_sums_up_today_from_existing_records(db_path, monkeypatch):
    monkeypatch.setattr(T, "settled_nba", lambda db=None: _settled("NBA", [
        ("2026-12-17", 1, .7), ("2026-12-17", 0, .6), ("2026-12-17", 1, .8), ("2026-12-10", 1, .7)]))
    monkeypatch.setattr(T, "settled_football", lambda db=None: _settled("Football", []))
    monkeypatch.setattr(T, "freshness", lambda db=None, now=None: _fresh(stale=True))
    res = E.run("What's today looking like?", now=NOW, db_path=db_path, saved_loaders=_loaders(db_path),
                pool_fn=_today_pool)
    a = res.answer
    assert res.kind == "answer" and a.topic == "briefing" and a.title == "Daily briefing: Friday 18 December 2026"
    assert a.lines[0].startswith("Today (Fri 18 Dec, Africa/Accra time): 4 selections from 3 matches")
    # strongest per match, most likely first; the second BOS v NYK selection and tomorrow's game are left out
    game = "Boston Celtics vs New York Knicks"                                           # names, not codes
    assert a.lines[1:4] == [f"  {game} - Boston Celtics to win: 82.0%, price 1.25",
                            "  A vs B - Over 1.5 goals: 74.0% - goals-screener estimate, not a saved prediction",
                            "  C vs D - C to win: 55.0%, price 1.80"]
    assert list(a.table["Match"]) == [game, "A vs B", "C vs D"]
    assert "Yesterday: NBA match winner 2 of 3 won." in a.lines
    assert "Slips: 1 saved slip(s) still pending (Pending)." in a.lines
    assert any(x.startswith("Data: 1 of 1 data sources are stale") and "Odds: stale" in x for x in a.lines)


def test_one_unreadable_part_of_the_briefing_does_not_hide_the_others(db_path, monkeypatch):
    def broken_pool(days):
        raise OSError("pool offline")
    monkeypatch.setattr(T, "freshness", lambda db=None, now=None: _fresh(stale=False))
    a = K.answer("daily briefing", now=NOW, db_path=db_path, saved_loaders={"load_accumulators": list,
                                                                            "load_mixed": list}, pool_fn=broken_pool)
    assert a.lines[0] == "Today's selections could not be read (OSError: pool offline)." and a.table is None
    assert "Yesterday: no settled predictions." in a.lines and "Slips: 0 saved slip(s) still pending." in a.lines
    assert "Data: All 1 data sources are fresh." in a.lines
    empty = K.answer("Brief me", now=NOW, db_path=db_path, saved_loaders={"load_accumulators": list,
                                                                          "load_mixed": list},
                     pool_fn=lambda days: _today_pool(days).iloc[0:0])
    assert empty.lines[0] == "Today (Fri 18 Dec, Africa/Accra time): no selections kick off."


def test_what_the_help_says_can_be_said():
    """Every example of the help is understood: as a request, as a question about the app or as a change to a list."""
    from nba_edge.system_operator import changes as CH
    from nba_edge.system_operator import parser as P
    lines = E.run("help", now=NOW).answer.lines
    changing = next(x for x in lines if x.startswith("Changing a list"))
    c = P.parse("Give me 5 football legs").constraints
    shown = [{"key": f"epl:{i}:home", "match_key": f"epl:{i}", "match": f"Home {i} vs Away {i}", "market": f"Home {i} to win", "side": "home",
              "sport": "Soccer", "competition": "England - Premier League", "prob": .8, "price": 1.3, "worth": 1.3}
             for i in range(5)]
    for text in re.findall(r"'([^']+)'", changing):
        got = CH.read(text, c, shown)
        assert got.action or got.constraints is not None and got.constraints != c, (text, got)
        assert not got.ask, (text, got.ask)
    others = " ".join(x for x in lines if x != changing and not x.startswith(("Odds", "Time"))).replace("league's name", "name")
    for text in re.findall(r"'(What's [^']+|[^']+)'", others):
        if text != "Ghana Premier League":              # the country beside a league's name
            assert K.detect(text) or P.parse(text).ok, text
    for text in ("5 legs with odds of at least 1.50", "5 legs any odds", "10 odds", "5 legs this evening", "5 legs tonight", "5 legs after 6pm",
                 "5 legs between 3pm and 6pm"):
        assert P.parse(text).ok, text
