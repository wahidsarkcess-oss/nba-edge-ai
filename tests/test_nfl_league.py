"""NFL on the league engine: preseason / Pro Bowl filtering, two-season backfill, tuned parameters."""

from datetime import UTC, date, datetime

from nba_edge.leagues import LEAGUES, daily, espn
from nba_edge.leagues.model import params_for


def _ev(gid, stype, home="KC", away="BUF"):
    return {"id": gid, "date": "2026-12-06T18:00Z", "season": {"type": stype},
            "competitions": [{"status": {"type": {"name": "STATUS_SCHEDULED"}}, "competitors": [
                {"homeAway": "home", "team": {"id": "12", "abbreviation": home, "displayName": home}},
                {"homeAway": "away", "team": {"id": "2", "abbreviation": away, "displayName": away}}]}]}


class FakeSession:
    def __init__(self, events):
        self.events, self.calls = events, []

    def get(self, url, params, timeout, headers):
        self.calls.append((url, params))
        events = self.events

        class R:
            def raise_for_status(self):
                pass

            def json(self):
                return {"events": events}
        return R()


def test_fetch_day_skips_preseason_and_pro_bowl():
    s = FakeSession([_ev("1", 1), _ev("2", 2), _ev("3", 3), _ev("4", 3, "AFC", "NFC")])
    rows = espn.fetch_day("nfl", date(2026, 12, 6), s)
    assert [r["game_id"] for r in rows] == ["2", "3"]
    assert s.calls[0][0].endswith("/football/nfl/scoreboard") and s.calls[0][1]["dates"] == "20261206"
    assert rows[0]["season"] == 2027   # 2026-27 season


def test_other_leagues_keep_every_event():
    rows = espn.fetch_day("ncaab", date(2026, 12, 6), FakeSession([_ev("1", 1), _ev("2", 2)]))
    assert len(rows) == 2


def test_nfl_backfill_starts_two_seasons_back(db_path):
    seen = {}
    daily.ensure_history("nfl", db_path, datetime(2026, 12, 3, 17, 0, tzinfo=UTC),
                         fetch=lambda lg, a, b: seen.update(start=a, end=b) or [])
    assert seen == {"start": date(2024, 8, 1), "end": date(2026, 12, 3)}
    assert LEAGUES["nfl"]["min_history"] == 500


def test_nfl_parameters_and_model_version():
    p = params_for("nfl")
    assert (p.half_life, p.prior_weight, p.alpha, p.sigma, p.total_sigma) == (180.0, 0.7, 3.0, 13.5, 13.3)
    assert daily.MODEL_VERSION["nfl"] == "nfl-ratings-v1"
