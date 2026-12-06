"""Which model is active for each market, and the one total every page should display.

The rule is the live predictor's (``market_predict.market_assignments``): a market is served by its per-market
champion, else the overall market champion, else the legacy production model (registry deployment, e.g. v004).
Display code must not choose a model on its own; it calls these helpers so displays and decisions cannot diverge.

Historical records are never rewritten: ``active_total`` READS the totals champion's immutable
``market_predictions`` row if one exists for the game, otherwise the legacy ``predictions`` row - and always says
which version produced the number (and why, when the champion has no prediction for that game).
"""

from __future__ import annotations

import pandas as pd
from scipy.stats import norm

from nba_edge.db import read_sql

MARKET_LABELS = {"total": "TOTALS", "moneyline": "MONEYLINE", "spread": "SPREAD"}
INTERVAL_LEVEL = 0.8                                   # same level as the legacy score intervals
_Z = float(norm.ppf(0.5 + INTERVAL_LEVEL / 2))


def short_version(version: str | None) -> str:
    return version.split("_")[0] if version else "none"


def active_champions(reg: dict | None = None, legacy_version: str | None = None) -> dict[str, dict]:
    """market -> {"version", "engine"}; engine is 'market' (market registry) or 'legacy' (legacy deployment)."""
    from nba_edge.ml import registry
    from nba_edge.ml.promotion import MARKETS, market_champion
    if legacy_version is None:
        legacy_version, _ = registry.deployment_version()
    out = {}
    for mk in MARKETS:
        v = market_champion(mk, reg)
        out[mk] = {"version": v or legacy_version, "engine": "market" if v else "legacy"}
    return out


def champion_banner(champions: dict | None = None, short: bool = True) -> str:
    """'TOTALS: m001 · MONEYLINE: v004 · SPREAD: v004'."""
    ch = champions or active_champions()
    fmt = short_version if short else (lambda v: v or "none")
    return " · ".join(f"{MARKET_LABELS[m]}: {fmt(ch[m]['version'])}" for m in ("total", "moneyline", "spread"))


def totals_champion_since(reg: dict | None = None) -> str | None:
    """When the current totals champion took over (ISO time of the registry entry that made it champion), or
    None when totals are served by the legacy model."""
    from nba_edge.ml.promotion import load_registry, market_champion
    reg = reg if reg is not None else load_registry()
    champ = market_champion("total", reg)
    if not champ:
        return None
    hits = [h for h in reg.get("history", []) if h.get("to") == champ and h.get("market") in ("total", None)]
    return hits[-1]["at"] if hits else None


def _market_totals(champ: str, db_path=None, game_id: str | None = None) -> pd.DataFrame:
    """The champion's recorded totals (read-only). A database without the table simply has none."""
    if read_sql("SELECT 1 FROM sqlite_master WHERE type='table' AND name='market_predictions'", path=db_path).empty:
        return pd.DataFrame(columns=["game_id", "pred_value", "sigma", "created_at"])
    sql = ("SELECT game_id, pred_value, sigma, created_at FROM market_predictions "
           "WHERE market='total' AND model_version=?")
    params: tuple = (champ,)
    if game_id is not None:
        sql, params = sql + " AND game_id=?", (champ, str(game_id))
    return read_sql(sql + " ORDER BY mp_id", params=params, path=db_path).drop_duplicates("game_id")


def _from_market_row(r: dict, version: str) -> dict:
    sig = r.get("sigma")
    val = float(r["pred_value"])
    lo, hi = (val - _Z * sig, val + _Z * sig) if sig else (None, None)
    return {"value": val, "lo": lo, "hi": hi, "sigma": float(sig) if sig else None, "version": version,
            "label": short_version(version), "source": "market_predictions", "is_champion": True, "note": None,
            "created_at": r.get("created_at")}


def _from_legacy(leg: dict, champion: str | None) -> dict:
    v = leg.get("model_version")
    note = (f"totals champion {short_version(champion)} has no prediction for this game; "
            f"showing the {short_version(v)} record") if champion else None
    return {"value": float(leg["pred_total"]) if pd.notna(leg.get("pred_total")) else None,
            "lo": leg.get("total_lo"), "hi": leg.get("total_hi"), "sigma": None, "version": v,
            "label": short_version(v), "source": "predictions", "is_champion": champion is None, "note": note,
            "created_at": leg.get("created_at")}


def active_total(game_id: str, db_path=None, legacy: dict | None = None, reg: dict | None = None) -> dict:
    """The total to display for one game, with the version that produced it.

    ``legacy``: the legacy prediction row already loaded by the page (pred_total, total_lo, total_hi,
    model_version); when omitted the latest legacy row for the game is read."""
    from nba_edge.ml.promotion import market_champion
    champ = market_champion("total", reg)
    if champ:
        mp = _market_totals(champ, db_path, game_id)
        if len(mp):
            return _from_market_row(mp.iloc[0].to_dict(), champ)
    if legacy is None:
        lp = read_sql("""SELECT pred_total, total_lo, total_hi, model_version FROM predictions
                         WHERE game_id=? ORDER BY prediction_id DESC LIMIT 1""", params=(str(game_id),), path=db_path)
        legacy = lp.iloc[0].to_dict() if len(lp) else None
    if legacy is None:
        return {"value": None, "lo": None, "hi": None, "version": champ, "label": short_version(champ),
                "source": None, "is_champion": False, "note": "no prediction recorded for this game"}
    return _from_legacy(legacy, champ)


def active_totals(rows: pd.DataFrame, db_path=None, reg: dict | None = None) -> pd.DataFrame:
    """Vectorised ``active_total`` for a frame of legacy prediction rows (one output row per input row):
    columns active_total, active_total_lo, active_total_hi, active_total_model, active_total_note."""
    from nba_edge.ml.promotion import market_champion
    champ = market_champion("total", reg)
    mp = pd.DataFrame()
    if champ and len(rows):
        mp = _market_totals(champ, db_path).set_index("game_id")
    out = []
    for r in rows.to_dict(orient="records"):
        gid = str(r.get("game_id"))
        a = (_from_market_row(mp.loc[gid].to_dict(), champ) if len(mp) and gid in mp.index
             else _from_legacy(r, champ))
        out.append({"active_total": a["value"], "active_total_lo": a["lo"], "active_total_hi": a["hi"],
                    "active_total_model": a["version"], "active_total_note": a["note"],
                    "active_total_sigma": a["sigma"], "active_total_source": a["source"],
                    "active_total_created_at": a["created_at"]})
    cols = ["active_total", "active_total_lo", "active_total_hi", "active_total_model", "active_total_note",
            "active_total_sigma", "active_total_source", "active_total_created_at"]
    return pd.DataFrame(out, index=rows.index, columns=cols)


def active_total_for_matchup(home_id: int, away_id: int, game_date: str, legacy_result: dict, tg: pd.DataFrame,
                             db_path=None, reg: dict | None = None) -> dict:
    """On-demand total for an ad-hoc matchup (nothing is recorded): the totals champion computed with exactly the
    live predictor's feature and output code, else the legacy result passed in."""
    from nba_edge.ml.promotion import load_market_bundle, market_champion
    champ = market_champion("total", reg)
    if not champ:
        iv = (legacy_result.get("intervals") or {}).get("total") or (None, None)
        return {"value": float(legacy_result["pred_total"]), "lo": iv[0], "hi": iv[1],
                "version": legacy_result.get("version"), "label": short_version(legacy_result.get("version")),
                "source": "legacy (on demand)", "is_champion": True, "note": None}
    from nba_edge.market_predict import build_features, model_outputs
    bundle, _ = load_market_bundle(champ)
    lt = None
    if bundle["config"].get("absence_proxy"):
        from nba_edge.ml.lineup import compute_lineup_table, load_player_rows
        lt = compute_lineup_table(tg, load_player_rows(db_path))
    out = model_outputs(bundle, build_features(home_id, away_id, game_date, bundle, tg, lt))
    val, sig = float(out["pred_total"]), float(out["sigma_total"])
    return {"value": val, "lo": val - _Z * sig, "hi": val + _Z * sig, "version": champ, "label": short_version(champ),
            "source": "market model (on demand)", "is_champion": True, "note": None}


def annotate_ledger(lg: pd.DataFrame, champions: dict | None = None) -> pd.DataFrame:
    """Display-only columns (records untouched): ``model`` (short version) and ``active_for_market`` - whether the
    row's model is the CURRENT champion for its market. Two totals for one game are then always told apart."""
    if lg.empty:
        return lg.assign(model=pd.Series(dtype=str), active_for_market=pd.Series(dtype=bool))
    ch = champions or active_champions()
    out = lg.copy()
    out["model"] = out["model_version"].map(short_version)
    out["active_for_market"] = [ch.get(m, {}).get("version") == v
                                for m, v in zip(out["market"], out["model_version"])]
    return out


def conflicting_totals(lg: pd.DataFrame) -> pd.DataFrame:
    """Games whose ledger holds total selections from more than one model with different sides."""
    t = lg[(lg["market"] == "total") & lg["selection"].notna()]
    if t.empty:
        return t.iloc[0:0]
    g = t.groupby("game_id").agg(models=("model_version", "nunique"), sides=("selection", "nunique"))
    return g[(g["models"] > 1) & (g["sides"] > 1)]
