"""Totals / spread vs model (nba_edge.markets.lines) on synthetic predictions and quotes."""

import pandas as pd
import pytest
from scipy.stats import norm

from nba_edge.markets import lines


def _pred(**kw):
    base = dict(prediction_id=1, game_id="0022600001", created_at="2026-11-19T15:00:00+00:00",
                tipoff_utc="2026-11-20T01:00:00Z", game_date="2026-11-19", home_team="MEM", away_team="GSW",
                model_version="v1", pred_total=231.0, total_lo=206.0, total_hi=256.0, pred_margin=3.6,
                margin_lo=-13.0, margin_hi=20.2, interval_level=0.8, actual_home_pts=None, actual_away_pts=None)
    base.update(kw)
    return base


def _q(sid, market, sel, line, odds, captured):
    return dict(snapshot_id=sid, effective_game_id="0022600001", bookmaker="DK", market_key=market, selection=sel,
                line=line, decimal_odds=odds, captured_at_utc=captured, pre_tipoff=1)


@pytest.fixture
def patch(monkeypatch):
    def apply(preds, quotes):
        monkeypatch.setattr(lines, "read_sql", lambda *a, **k: pd.DataFrame(preds))
        import nba_edge.markets.ingest as ing
        monkeypatch.setattr(ing, "load_quotes", lambda *a, **k: pd.DataFrame(quotes))
    return apply


def test_total_probability_and_decision_time(patch):
    patch([_pred()], [_q(1, "total", "over", 225.5, 1.87, "2026-11-19T14:30:00Z"),
                      _q(1, "total", "under", 225.5, 1.95, "2026-11-19T14:30:00Z")])
    (r,) = lines.lines_vs_model().to_dict("records")
    sigma = 50 / (2 * norm.ppf(0.9))
    assert r["p_model_over"] == pytest.approx(1 - norm.cdf((225.5 - 231.0) / sigma))
    assert r["odds_basis"] == "decision-time" and r["model_lean"] == "over" and r["result"] is None
    assert r["ev_over"] == pytest.approx(r["p_model_over"] * 1.87 - 1)


def test_spread_sign_and_settlement(patch):
    # model: home by 3.6; line home -6.5 -> lean away; final 110-105 (home by 5) -> away covers
    patch([_pred(actual_home_pts=110, actual_away_pts=105)],
          [_q(2, "spread", "home", -6.5, 1.93, "2026-11-19T16:00:00Z"),
           _q(2, "spread", "away", 6.5, 1.89, "2026-11-19T16:00:00Z")])
    (r,) = lines.lines_vs_model().to_dict("records")
    assert r["p_model_home"] < 0.5 and r["model_lean"] == "away"
    assert r["odds_basis"] == "after prediction" and r["result"] == "away" and r["lean_correct"] == 1
    s = lines.summary(lines.lines_vs_model())
    assert s.iloc[0][["graded", "lean_correct"]].tolist() == [1, 1]


def test_push_and_incomplete_market(patch):
    patch([_pred(actual_home_pts=115, actual_away_pts=110.5)],
          [_q(3, "total", "over", 225.5, 1.9, "2026-11-19T14:50:00Z"),
           _q(3, "total", "under", 225.5, 1.9, "2026-11-19T14:50:00Z"),
           _q(4, "spread", "home", -6.5, 1.9, "2026-11-19T14:50:00Z")])  # one-sided spread: ignored
    d = lines.lines_vs_model()
    assert d["market"].tolist() == ["total"] and d.iloc[0]["result"] == "push"
    assert pd.isna(d.iloc[0]["lean_correct"]) or d.iloc[0]["lean_correct"] is None



def test_market_picks_choose_value_side_and_label(patch):
    # model home by 3.6 vs home -6.5: the value is on the away side (+6.5)
    patch([_pred(actual_home_pts=110, actual_away_pts=105)],
          [_q(2, "spread", "home", -6.5, 1.93, "2026-11-19T16:00:00Z"),
           _q(2, "spread", "away", 6.5, 1.89, "2026-11-19T16:00:00Z"),
           _q(3, "total", "over", 225.5, 1.87, "2026-11-19T14:30:00Z"),
           _q(3, "total", "under", 225.5, 1.95, "2026-11-19T14:30:00Z")])
    picks = lines.market_picks(lines.lines_vs_model())[1]
    sp, tot = picks["spread"], picks["total"]
    assert sp["side"] == "away" and sp["label"] == "GSW +6.5" and sp["edge_pp"] > 0 and sp["result"] == "away"
    assert tot["side"] == "over" and tot["label"] == "Over 225.5" and tot["prob"] > 0.5
    assert tot["ev"] == pytest.approx(tot["prob"] * 1.87 - 1)


# ---------------------------------------------------------------- totals follow the active TOTALS champion

CHAMP = "m9_20261206-000000"
PROMOTED = "2026-11-19T12:00:00+00:00"


@pytest.fixture
def totals_champion(tmp_path, monkeypatch):
    """A market registry whose totals champion took over at PROMOTED, and that champion's recorded totals."""
    import json

    from nba_edge import active_models
    mm = tmp_path / "mm"
    mm.mkdir()
    (mm / "registry.json").write_text(json.dumps({
        "champion": None, "versions": [CHAMP], "market_champions": {"total": CHAMP},
        "history": [{"at": PROMOTED, "market": "total", "from": None, "to": CHAMP, "reason": "test"}]}))
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(mm))
    rows = []
    monkeypatch.setattr(active_models, "_market_totals",
                        lambda champ, db_path=None, game_id=None: pd.DataFrame(
                            rows, columns=["game_id", "pred_value", "sigma", "created_at"]))
    return rows


def _total_quotes(captured="2026-11-19T14:30:00Z", line=225.5):
    return [_q(1, "total", "over", line, 1.91, captured), _q(1, "total", "under", line, 1.91, captured),
            _q(1, "spread", "home", -2.5, 1.91, captured), _q(1, "spread", "away", 2.5, 1.91, captured)]


def test_total_pick_uses_the_champions_prediction(patch, totals_champion):
    totals_champion.append(("0022600001", 219.0, 12.0, "2026-11-19T14:45:00+00:00"))
    patch([_pred()], _total_quotes())
    df = lines.lines_vs_model()
    t = df[df["market"] == "total"].iloc[0]
    assert t["model_version"] == CHAMP and t["model_projection"] == 219.0
    assert t["p_model_over"] == pytest.approx(1 - norm.cdf((225.5 - 219.0) / 12.0))
    assert t["model_lean"] == "under"                     # legacy v1 (231) would have leaned over
    assert t["odds_basis"] == "decision-time"             # timed from the champion's own prediction
    s = df[df["market"] == "spread"].iloc[0]
    assert s["model_version"] == "v1"                     # spreads stay with the legacy model
    pick = lines.market_picks(df)[1]["total"]
    assert pick["model_version"] == CHAMP and pick["projection"] == 219.0 and pick["side"] == "under"


def test_pick_projection_is_unrounded_so_messages_match_the_total(patch, totals_champion):
    # 223.46 rounds to 223.5 at one decimal, which formats as "224"; the displayed total formats 223.46 as "223"
    totals_champion.append(("0022600001", 223.46, 12.0, "2026-11-19T14:45:00+00:00"))
    patch([_pred()], _total_quotes())
    pick = lines.market_picks(lines.lines_vs_model())[1]["total"]
    assert f"{pick['projection']:.0f}" == f"{223.46:.0f}" == "223"


def test_one_champion_total_pick_per_game(patch, totals_champion):
    totals_champion.append(("0022600001", 219.0, 12.0, "2026-11-19T14:45:00+00:00"))
    patch([_pred(), _pred(prediction_id=2, model_version="v2", created_at="2026-11-19T16:00:00+00:00")],
          _total_quotes())
    df = lines.lines_vs_model()
    t = df[df["market"] == "total"]
    assert len(t) == 1 and t["prediction_id"].iloc[0] == 2 and t["model_version"].iloc[0] == CHAMP
    assert sorted(df.loc[df["market"] == "spread", "prediction_id"]) == [1, 2]
    picks = lines.market_picks(df)
    assert "total" not in picks[1] and picks[2]["total"]["model_version"] == CHAMP


def test_no_legacy_total_pick_once_the_champion_has_taken_over(patch, totals_champion):
    # legacy prediction made after the promotion, champion has no row (e.g. its run failed): no total pick
    patch([_pred(created_at="2026-11-19T15:00:00+00:00")], _total_quotes())
    df = lines.lines_vs_model()
    assert (df["market"] == "total").sum() == 0 and (df["market"] == "spread").sum() == 1


def test_historical_legacy_total_pick_keeps_its_model(patch, totals_champion):
    # predicted (and settled) before the champion took over: the record keeps v1
    patch([_pred(created_at="2026-11-19T10:00:00+00:00", actual_home_pts=120, actual_away_pts=115)],
          _total_quotes(captured="2026-11-19T09:45:00Z"))
    t = lines.lines_vs_model().query("market == 'total'").iloc[0]
    assert t["model_version"] == "v1" and t["model_projection"] == 231.0 and t["result"] == "over"


def test_without_a_market_champion_totals_stay_legacy(patch):
    patch([_pred()], _total_quotes())
    t = lines.lines_vs_model().query("market == 'total'").iloc[0]
    assert t["model_version"] == "v1" and t["model_projection"] == 231.0


def test_phone_message_total_and_over_under_pick_share_the_champion(db_path, tmp_path, monkeypatch):
    """End to end on a database: the message's 'total' and its over/under pick come from the same model and
    prediction (the totals champion), and the legacy total appears nowhere."""
    import json
    import sqlite3

    import nba_edge.markets.ingest as ing
    from nba_edge.cloud import notify
    mm = tmp_path / "mm"
    mm.mkdir()
    (mm / "registry.json").write_text(json.dumps({
        "champion": None, "versions": [CHAMP], "market_champions": {"total": CHAMP},
        "history": [{"at": PROMOTED, "market": "total", "from": None, "to": CHAMP, "reason": "test"}]}))
    monkeypatch.setenv("NBA_EDGE_MARKET_MODELS_DIR", str(mm))
    with sqlite3.connect(db_path) as con:
        con.execute("INSERT INTO predictions(game_id, created_at, model_version, model_kind, game_date, tipoff_utc, "
                    "home_team_id, away_team_id, home_team, away_team, home_win_prob, away_win_prob, pred_total, "
                    "total_lo, total_hi, pred_margin, margin_lo, margin_hi, interval_level) VALUES "
                    "('0022600001', '2026-11-19T15:00:00+00:00', 'v1_x', 'production', '2026-11-19', "
                    "'2026-11-20T01:00:00Z', 1, 2, 'MEM', 'GSW', 0.6, 0.4, 231.0, 206.0, 256.0, 3.6, -13.0, 20.2, 0.8)")
        con.execute("INSERT INTO market_predictions(game_id, created_at, game_date, home_team_id, away_team_id, "
                    "model_version, method_version, market, pred_value, sigma, tier) VALUES "
                    "('0022600001', '2026-11-19T14:45:00+00:00', '2026-11-19', 1, 2, ?, 'v2', 'total', 219.0, 12.0, "
                    "'NO BET')", (CHAMP,))
    monkeypatch.setattr(ing, "load_quotes", lambda *a, **k: pd.DataFrame(_total_quotes()))
    _, body = notify.predictions_message("2026-11-19T14:00:00+00:00", db_path)
    assert "Total points: about 219 (model m9)" in body                          # the displayed total: champion
    ou = [ln for ln in body.splitlines() if "Under 225.5" in ln or "Over 225.5" in ln]
    assert len(ou) == 1 and "Under 225.5" in ou[0] and "model m9 projects 219" in ou[0]   # same model, same number
    assert "231" not in body and "v1" not in ou[0]
