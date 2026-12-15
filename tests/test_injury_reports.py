"""Official NBA injury report: parsing, finding the latest pre-tipoff report, storing it, reading it back."""

from __future__ import annotations

from datetime import UTC, date, datetime
from pathlib import Path

from nba_edge.db import get_connection, read_sql
from nba_edge.players import injury_reports as ir

SAMPLE = (Path(__file__).parent / "fixtures" / "injury_report_sample.txt").read_text(encoding="utf-8")


def test_parse_carries_date_matchup_team_and_joins_wrapped_reasons():
    rows = ir.parse_report(SAMPLE)
    by = {(r["team"], r["player_name"]): r for r in rows}
    assert len(rows) == 22
    assert by[("SAS", "Plumlee, Mason")]["reason"] == "Return to Competition Reconditioning"
    assert by[("SAS", "Waters III, Lindy")] == {"game_date": "2026-02-23", "game_time_et": "07:00",
                                                "matchup": "SAS@DET", "team": "SAS",
                                                "player_name": "Waters III, Lindy", "status": "available",
                                                "reason": None}
    assert by[("DET", "Moore Jr., Wendell")]["status"] == "out"
    assert by[("MEM", "Aldama, Santi")]["reason"] == "Injury/Illness - Right Knee; Injury Management"   # across pages
    assert by[("MEM", "Anderson, Kyle")]["status"] == "doubtful"
    assert by[("LAC", "")]["status"] == "not_submitted"                                      # "LA Clippers"
    assert by[("PHX", "Booker, Devin")]["status"] == "probable"
    assert ir.report_time(SAMPLE) == datetime(2026, 2, 23, 16, 30, tzinfo=ir.ET)


def test_report_urls_cover_both_file_name_styles():
    t = datetime(2026, 2, 23, 18, 0, tzinfo=ir.ET)
    assert ir.report_urls(t) == [f"{ir.BASE_URL}2026-02-23_06_00PM.pdf", f"{ir.BASE_URL}2026-02-23_06PM.pdf"]
    assert ir.report_urls(t.replace(hour=9, minute=45)) == [f"{ir.BASE_URL}2026-02-23_09_45AM.pdf"]


def test_latest_before_steps_back_in_15_minute_slots():
    asked = []

    def fetch(url):
        asked.append(url)
        return b"%PDF-1" if url.endswith("2026-02-23_04_30PM.pdf") else None

    url, data = ir.latest_before(datetime(2026, 2, 23, 17, 2, tzinfo=ir.ET), fetch=fetch, pause=0)
    assert url.endswith("_04_30PM.pdf") and data == b"%PDF-1"
    assert asked[0].endswith("_05_00PM.pdf")                    # never a report from after the cut-off


def _fixture(db_path, game_id, tip_utc, home="DET", away="SAS"):
    with get_connection(db_path) as conn:
        conn.execute("""INSERT INTO fixtures(game_id, season, game_date, tipoff_utc, home_team_id, away_team_id,
                        home_team, away_team, status, updated_at) VALUES (?,?,?,?,?,?,?,?,?,?)""",
                     (game_id, "2025-26", "2026-02-23", tip_utc, 1, 2, home, away, "final", "2026-02-24T05:00:00Z"))


def test_collect_day_stores_the_pre_tipoff_report_once_and_reads_it_back(db_path, monkeypatch):
    _fixture(db_path, "G1", "2026-02-24T00:00:00Z")                         # 7:00 PM ET
    _fixture(db_path, "G2", "2026-02-24T00:00:00Z", "MEM", "SAC")           # same slot -> one report
    monkeypatch.setattr(ir, "pdf_text", lambda data: SAMPLE)
    fetch = lambda url: b"%PDF-1" if url.endswith("_04_30PM.pdf") else None   # noqa: E731
    now = datetime(2026, 2, 24, 12, tzinfo=UTC)
    res = ir.collect_day(date(2026, 2, 23), db_path, fetch=fetch, now=now, pause=0)
    assert res["slots"] == 1 and res["stored"] == 1 and res["entries"] == 22
    again = ir.collect_day(date(2026, 2, 23), db_path, fetch=fetch, now=now, pause=0)
    assert again["stored"] == 0 and again["already"] == 1
    det = ir.known_before("2026-02-23", "DET", datetime(2026, 2, 23, 18, 30, tzinfo=ir.ET), db_path)
    assert set(det["player_name"]) == {"Jones, Isaac", "Klintman, Bobi", "Lanier, Chaz", "Moore Jr., Wendell",
                                       "Stewart, Isaiah"}
    assert ir.known_before("2026-02-23", "DET", datetime(2026, 2, 23, 16, 0, tzinfo=ir.ET), db_path).empty
    assert ir.coverage(db_path)["reports"] == 1


def test_collect_day_skips_slots_that_have_not_happened(db_path):
    _fixture(db_path, "G1", "2026-02-24T00:00:00Z")
    res = ir.collect_day(date(2026, 2, 23), db_path, fetch=lambda u: None,
                         now=datetime(2026, 2, 23, 15, tzinfo=UTC), pause=0)
    assert res["slots"] == 0 and read_sql("SELECT * FROM injury_report_files", path=db_path).empty


def test_daily_run_calls_the_free_extras_and_survives_their_failure(db_path, monkeypatch):
    from nba_edge.cloud import job as J
    from nba_edge.markets import oddspapi
    monkeypatch.setenv("NBA_EDGE_FREE_EXTRAS", "on")
    called = []
    monkeypatch.setattr(ir, "collect_day", lambda day: called.append(("injuries", day)) or {})

    def boom(days=3):
        raise RuntimeError("offline")
    monkeypatch.setattr(oddspapi, "refresh", boom)
    monkeypatch.setattr(oddspapi, "pregame", lambda: called.append(("pregame",)) or {})
    from nba_edge.players import injury_impact
    monkeypatch.setattr(injury_impact, "backfill", lambda: called.append(("backfill",)) or {})
    from nba_edge.leagues import score_experiment
    monkeypatch.setattr(score_experiment, "due", lambda: called.append(("score_model",)) or False)
    from nba_edge.leagues import linked_experiment
    monkeypatch.setattr(linked_experiment, "due", lambda: called.append(("linked",)) or False)
    from nba_edge import points
    monkeypatch.setattr(points, "due", lambda: called.append(("points",)) or False)
    from nba_edge.leagues import live_experiment
    monkeypatch.setattr(live_experiment, "due", lambda: called.append(("live",)) or False)
    J._free_data_extras()                                   # a failure is a warning, never an exception
    assert [c[0] for c in called] == ["injuries", "pregame", "backfill", "score_model", "linked", "points", "live"]
    monkeypatch.setenv("NBA_EDGE_FREE_EXTRAS", "off")
    called.clear()
    J._free_data_extras()
    assert called == []


def test_rows_rebuilt_from_page_positions_put_wrapped_reasons_back():
    """Real reports centre a wrapped reason on its row: part above the player's line, the rest below it."""
    lines = [(120, "Injury Report: 12/14/26 06:45 PM"),
             (110, "Game Date Game Time Matchup Team Player Name Current Status Reason"),
             (100, "12/14/2026 07:00 (ET) BKN@DET Brooklyn Nets Jefferson, Joshua Out G League - On Assignment"),
             (91, "Injury/Illness - Bilateral Patellar"), (86.5, "Murphy III, Trey Out"),
             (82, "Tendinopathy Injury Management"),
             (73, "Traore, Nolan Out Injury/Illness - Right Hamstring Strain"),
             (64, "Injury/Illness - Left Knee Injury"), (59.5, "Wagner, Moritz Out"), (55, "Management"),
             (46, "Saraf, Ben Out G League - Two- Way"),
             (37, "Injury/Illness - Right Knee"), (32.5, "Detroit Pistons Jackson- Davis, Trayce Out"),
             (28, "Tendinopathy"), (20, "Page 1 of 8")]
    text = "\n".join(ir._merge_wrapped(lines))
    assert ir.report_time("Injury\nReport:\n12/14/26\n06:45\nPM").hour == 18
    rows = {r["player_name"]: r for r in ir.parse_report(text)}
    assert list(rows) == ["Jefferson, Joshua", "Murphy III, Trey", "Traore, Nolan", "Wagner, Moritz", "Saraf, Ben",
                          "Jackson-Davis, Trayce"]
    assert rows["Murphy III, Trey"]["reason"] == "Injury/Illness - Bilateral Patellar Tendinopathy Injury Management"
    assert rows["Traore, Nolan"]["reason"] == "Injury/Illness - Right Hamstring Strain"
    assert rows["Wagner, Moritz"]["reason"] == "Injury/Illness - Left Knee Injury Management"
    assert rows["Saraf, Ben"]["reason"] == "G League - Two-Way"
    assert rows["Jackson-Davis, Trayce"]["team"] == "DET"
    assert rows["Jackson-Davis, Trayce"]["reason"] == "Injury/Illness - Right Knee Tendinopathy"
