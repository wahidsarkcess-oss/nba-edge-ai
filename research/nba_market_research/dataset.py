"""One row per NBA game since 2013-14: quarter scores, final scores and every free bookmaker line that could be found.

Sources (read-only clones or copies; nothing is downloaded here and nothing is written back):
  hoopR   sportsdataverse/hoopR-nba-data (CC BY 4.0): ESPN schedules, play-by-play, box scores, consensus closing lines
  sbr     davidbrodkey/nba_betting: the original Sportsbook Review sheets, 2013-14 to 2019-20
  sbr2    flancast90/sportsbookreview-scraper (MIT): the same archive for 2020-21 and 2021-22
  sbr3    kyleskom/NBA-Machine-Learning-Sports-Betting: Sportsbook Review prices, 2022-23 to 7 Jan 2026
  app     a read-only copy of the app's own database, Nov 2026 onwards (the only source with SportyBet prices)

Conventions: ``sp`` is the HOME team's handicap (-5.5: home favoured by 5.5); prices are decimal. A line that a source does
not have stays NaN. Nothing is filled in.
"""
from __future__ import annotations

import argparse
import glob
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

SEASONS = range(2014, 2028)                      # end year: 2014 = 2013-14
TRI = {"ATL": "Atlanta Hawks", "BOS": "Boston Celtics", "BKN": "Brooklyn Nets", "CHA": "Charlotte Hornets", "CHI": "Chicago Bulls",
       "CLE": "Cleveland Cavaliers", "DAL": "Dallas Mavericks", "DEN": "Denver Nuggets", "DET": "Detroit Pistons",
       "GSW": "Golden State Warriors", "HOU": "Houston Rockets", "IND": "Indiana Pacers", "LAC": "Los Angeles Clippers",
       "LAL": "Los Angeles Lakers", "MEM": "Memphis Grizzlies", "MIA": "Miami Heat", "MIL": "Milwaukee Bucks",
       "MIN": "Minnesota Timberwolves", "NOP": "New Orleans Pelicans", "NYK": "New York Knicks", "OKC": "Oklahoma City Thunder",
       "ORL": "Orlando Magic", "PHI": "Philadelphia 76ers", "PHX": "Phoenix Suns", "POR": "Portland Trail Blazers",
       "SAC": "Sacramento Kings", "SAS": "San Antonio Spurs", "TOR": "Toronto Raptors", "UTA": "Utah Jazz", "WAS": "Washington Wizards"}
ESPN = {"GS": "GSW", "SA": "SAS", "NY": "NYK", "WSH": "WAS", "UTAH": "UTA", "NO": "NOP"}
_LOOSE = {**{v.replace(" ", "").lower(): k for k, v in TRI.items()}, **{v.split()[-1].lower(): k for k, v in TRI.items()},
          **{v.rsplit(" ", 1)[0].replace(" ", "").lower(): k for k, v in TRI.items() if not v.startswith("Los")},
          "laclippers": "LAC", "lalakers": "LAL", "trailblazers": "POR", "portland": "POR", "seventysixers": "PHI", "philadelphia": "PHI",
          "charlottebobcats": "CHA", "bobcats": "CHA", "oklahomacity": "OKC", "goldenstate": "GSW", "neworleans": "NOP", "newyork": "NYK",
          "sanantonio": "SAS", "minnesota": "MIN", "washington": "WAS", "brooklyn": "BKN", "newjersey": "BKN"}


def tri(name) -> str | None:
    return _LOOSE.get(str(name).replace(" ", "").replace(".", "").lower())


def american(x) -> float:
    """American price -> decimal; NaN for anything between -100 and 100, which is no price."""
    x = pd.to_numeric(x, errors="coerce")
    return np.nan if pd.isna(x) or abs(x) < 100 else 1 + (x / 100 if x > 0 else 100 / -x)


def season_name(end: int) -> str:
    return f"{end - 1}-{end % 100:02d}"


# ------------------------------------------------------------------------------------------------ results
def schedule(root: Path) -> pd.DataFrame:
    s = pd.concat([pd.read_parquet(root / f"nba/schedules/parquet/nba_schedule_{y}.parquet",
                                   columns=["game_id", "season", "season_type", "status_type_completed", "neutral_site", "date", "game_date",
                                            "home_abbreviation", "away_abbreviation", "home_score", "away_score", "notes_headline"])
                   for y in SEASONS], ignore_index=True)
    s["home"], s["away"] = (s[f"{x}_abbreviation"].replace(ESPN) for x in ("home", "away"))
    s = s[s.home.isin(TRI) & s.away.isin(TRI) & s.status_type_completed & s.season_type.isin([2, 3, 5])]
    s = s.drop_duplicates("game_id")
    s["hs"], s["as_"] = s.home_score.astype(float), s.away_score.astype(float)
    s = s[(s.hs > 0) & (s.as_ > 0) & (s.hs != s.as_)]
    s["date"], s["season_end"] = pd.to_datetime(s.game_date), s.season
    s["season"] = s.season_end.map(season_name)
    s["phase"] = s.season_type.map({2: "regular", 3: "playoffs", 5: "play-in"})
    s["neutral"] = s.neutral_site.fillna(False).astype(bool)
    return s[["game_id", "season", "season_end", "phase", "date", "neutral", "home", "away", "hs", "as_", "notes_headline"]]


def from_pbp(root: Path) -> pd.DataFrame:
    """Score at the end of every period, the first team to 10/15/20/25/30/50 points, and ESPN's own spread."""
    out = []
    for y in SEASONS:
        p = pd.read_parquet(root / f"nba/pbp/parquet/play_by_play_{y}.parquet",
                            columns=["game_id", "order_index", "period_number", "home_score", "away_score", "home_team_spread",
                                     "game_spread_available"]).sort_values(["game_id", "order_index"])
        g = p.groupby(["game_id", "period_number"])[["home_score", "away_score"]].max().unstack()
        r = pd.DataFrame(index=g.index)
        for side, k in (("home", "h"), ("away", "a")):
            t = g[f"{side}_score"].reindex(columns=range(1, 12))
            r[f"end4{k}"] = t[4]
            prev = 0
            for q in (1, 2, 3, 4):
                r[f"q{q}{k}"], prev = t[q] - prev, t[q]
        r["periods"] = p.groupby("game_id").period_number.max()
        for x in (10, 15, 20, 25, 30, 50):
            hit = p[(p.home_score >= x) | (p.away_score >= x)].groupby("game_id").first()
            r[f"race{x}"] = np.where(hit.home_score.reindex(r.index) >= x, 1.0, np.where(hit.away_score.reindex(r.index) >= x, 0.0, np.nan))
        e = p.groupby("game_id").first()
        r["espn_sp"] = -e.home_team_spread.where(e.game_spread_available)         # their sign is the favourite's
        out.append(r.reset_index())
    return pd.concat(out, ignore_index=True)


# ------------------------------------------------------------------------------------------------ prices
def _pair(a, b) -> tuple[float, float] | None:
    """(spread, total) of two cells of an SBR sheet and which cell the spread is in: a total is always the larger number."""
    a, b = (0.0 if str(x).strip().lower() == "pk" else pd.to_numeric(x, errors="coerce") for x in (a, b))
    if pd.isna(a) or pd.isna(b):
        return None
    lo, hi = min(a, b), max(a, b)
    return (lo, hi, 0 if a <= b else 1) if 0 <= lo <= 40 and 60 <= hi <= 300 else None


def sbr_sheets(folder: Path) -> pd.DataFrame:
    rows = []
    for f in sorted(glob.glob(str(folder / "*.xlsx"))):
        end = int(Path(f).stem[-7:-3]) + 1
        if end not in SEASONS:
            continue
        x = pd.read_excel(f, dtype=str)
        for i in range(0, len(x) - 1, 2):
            v, h = x.iloc[i], x.iloc[i + 1]
            md = v["Date"].zfill(4)
            month, day = int(md[:2]), int(md[2:])
            year = end - 1 if month >= 9 and not (end == 2020 and i > len(x) * 0.8) else end
            r = {"date": pd.Timestamp(year, month, day), "t1": tri(v["Team"]), "t2": tri(h["Team"]), "s1": float(v["Final"]),
                 "s2": float(h["Final"]), "ml1": american(v["ML"]), "ml2": american(h["ML"]), "src": "sbr"}
            r |= {f"q{q}_{n}": float(row[c]) for n, row in ((1, v), (2, h)) for q, c in enumerate(("1st", "2nd", "3rd", "4th"), 1)}
            for col, k in (("Open", "open"), ("Close", "close"), ("2H", "h2")):
                if p := _pair(v[col], h[col]):                              # the spread stands in the favourite's row
                    r[f"tot_{k}"], r[f"sp2_{k}"] = p[1], (-p[0] if p[2] == 1 else p[0])       # handicap of the second-listed team
            rows.append(r)
    return pd.DataFrame(rows)


def sbr_json(path: Path) -> pd.DataFrame:
    """2020-21 and 2021-22. The scraper pairs the numbers by the row of the OPENING spread and gives them the sign of the closing
    favourite, so a number that changed rows shows up as a 'spread' above 60. Both are undone here."""
    j = pd.DataFrame(json.loads(Path(path).read_text()))
    j = j[j.season.isin([2020, 2021])]
    rows = []
    for x in j.to_dict("records"):
        if x["home_team"] in (0, "0") or tri(x["home_team"]) is None:
            continue
        r = {"date": pd.Timestamp(str(int(x["date"]))), "t1": tri(x["away_team"]), "t2": tri(x["home_team"]), "s1": float(x["away_final"]),
             "s2": float(x["home_final"]), "ml1": american(x["away_close_ml"]), "ml2": american(x["home_close_ml"]), "src": "sbr2"}
        r |= {f"q{q}_{n}": float(x[f"{s}_{c}Qtr"]) for n, s in ((1, "away"), (2, "home")) for q, c in enumerate(("1st", "2nd", "3rd", "4th"), 1)}
        fav_home = x["home_close_ml"] < x["away_close_ml"]
        cells = {"open": ("home_open_spread", "open_over_under"), "close": ("home_close_spread", "close_over_under"),
                 "h2": ("home_2H_spread", "2H_total")}
        got = {k: _pair(abs(x[a]), x[b]) for k, (a, b) in cells.items()}
        if got["close"] is None or got["open"] is None:
            continue
        moved = got["close"][2] == 1                                        # closing spread is not in the opening spread's row
        open_home = fav_home != moved                                       # the row of the opening spread is the home team's
        for k, p in got.items():
            if p:
                at_home = open_home if p[2] == 0 else not open_home
                r[f"tot_{k}"], r[f"sp2_{k}"] = p[1], (-p[0] if at_home else p[0])
        rows.append(r)
    return pd.DataFrame(rows)


def sbr_sqlite(path: Path) -> pd.DataFrame:
    c = sqlite3.connect(f"file:{path}?mode=ro", uri=True)
    d = pd.concat([pd.read_sql(f'SELECT * FROM "{t}"', c) for t in ("odds_2022-23_new", "2023-24", "2024-25", "odds_2025-26")])
    pts, m = d.Points.astype(float), d.Win_Margin.astype(float)
    sp, tot = pd.to_numeric(d.Spread, errors="coerce"), pd.to_numeric(d.OU, errors="coerce")
    return pd.DataFrame({"date": pd.to_datetime(d.Date), "t1": d.Away.map(tri), "t2": d.Home.map(tri), "s1": (pts - m) / 2, "s2": (pts + m) / 2,
                         "ml1": d.ML_Away.map(american), "ml2": d.ML_Home.map(american), "src": "sbr3",
                         "tot_close": tot.where(tot.between(150, 300)), "sp2_close": -sp.where(sp.abs() <= 40)})


def attach(games: pd.DataFrame, odds: pd.DataFrame) -> pd.DataFrame:
    """Prices put on the game with the same two teams and the same final score, at most a day apart. The score makes a wrong match
    visible: what does not agree is left out and counted."""
    g = games[["game_id", "date", "home", "away", "hs", "as_"]]
    o = odds.reset_index(drop=True).rename_axis("oid").reset_index()
    a = g.merge(o, left_on=["home", "away"], right_on=["t2", "t1"], suffixes=("", "_o"))
    b = g.merge(o, left_on=["home", "away"], right_on=["t1", "t2"], suffixes=("", "_o"))
    flip = b.rename(columns={"s1": "s2", "s2": "s1", "ml1": "ml2", "ml2": "ml1", **{f"q{q}_1": f"q{q}_2" for q in range(1, 5)},
                             **{f"q{q}_2": f"q{q}_1" for q in range(1, 5)}})
    for k in ("open", "close", "h2"):
        if f"sp2_{k}" in flip:
            flip[f"sp2_{k}"] = -flip[f"sp2_{k}"]
    m = pd.concat([a, flip], ignore_index=True)
    m = m[((m.date - m.date_o).abs() <= pd.Timedelta(days=1)) & (m.s2 == m.hs) & (m.s1 == m.as_)]
    return m.sort_values("oid").drop_duplicates("game_id").drop_duplicates("oid")


# ------------------------------------------------------------------------------------------------ the app's own copy
def app_prices(db: Path) -> pd.DataFrame:
    """Last price before tip-off that the app stored for DraftKings (else FanDuel), Nov 2026 onwards, by date and teams."""
    c = sqlite3.connect(f"file:{db}?mode=ro&immutable=1", uri=True)
    q = pd.read_sql("SELECT q.game_id AS nba_id, q.bookmaker, q.market_key, q.selection, q.line, q.decimal_odds, q.captured_at_utc, "
                    "f.game_date, f.home_team, f.away_team FROM market_quotes q JOIN odds_snapshots s USING(snapshot_id) "
                    "JOIN fixtures f ON f.game_id = q.game_id WHERE s.pre_tipoff = 1 AND q.captured_at_utc < f.tipoff_utc", c)
    q["rank"] = q.bookmaker.map(lambda b: 0 if "Draft" in b else 1 if "FanDuel" in b else 9)
    q = q[q["rank"] < 9].sort_values(["rank", "captured_at_utc"], ascending=[True, False])
    first = q.drop_duplicates(["nba_id", "market_key"])[["nba_id", "market_key", "bookmaker", "captured_at_utc"]]
    q = q.merge(first, on=["nba_id", "market_key", "bookmaker", "captured_at_utc"]).drop_duplicates(["nba_id", "market_key", "selection"])
    out = q.drop_duplicates("nba_id")[["nba_id", "game_date", "home_team", "away_team"]].set_index("nba_id")
    for m, sel, price, line in (("moneyline", "home", "mlh", None), ("moneyline", "away", "mla", None), ("spread", "home", "sph_price", "sp"),
                                ("spread", "away", "spa_price", None), ("total", "over", "over_price", "tot"), ("total", "under", "under_price", None)):
        x = q[(q.market_key == m) & (q.selection == sel)].set_index("nba_id")
        out[price] = x.decimal_odds
        if line:
            out[line] = x.line
    return out.reset_index().assign(date=lambda d: pd.to_datetime(d.game_date))


def build(root: Path, sheets: Path, js: Path, sqlite: Path, db: Path) -> tuple[pd.DataFrame, dict]:
    g = schedule(root)
    g = g.merge(from_pbp(root), on="game_id", how="left")
    rep = {"games": len(g)}
    odds = pd.concat([sbr_sheets(sheets), sbr_json(js), sbr_sqlite(sqlite)], ignore_index=True)
    m = attach(g, odds).set_index("game_id")
    rep |= {"sbr rows": len(odds), "sbr rows matched on teams, date and score": len(m), "sbr by source": m.src.value_counts().to_dict()}
    x = g.set_index("game_id")
    for a, b in (("mlh", "ml2"), ("mla", "ml1"), ("sp", "sp2_close"), ("tot", "tot_close"), ("sp_open", "sp2_open"), ("tot_open", "tot_open"),
                 ("sp_h2", "sp2_h2"), ("tot_h2", "tot_h2")):
        x[a] = m[b].reindex(x.index)
    x["src"] = m.src.reindex(x.index)
    # quarter scores: play-by-play first, the SBR sheet where that is incomplete, and how often the two agree
    own = x[[f"q{q}{k}" for q in range(1, 5) for k in "ha"]].notna().all(axis=1)
    ok = own & (x.end4h <= x.hs) & (x.end4a <= x.as_) & ((x.periods > 4) | ((x.end4h == x.hs) & (x.end4a == x.as_))) \
        & ((x.periods <= 4) | (x.end4h == x.end4a))
    s = pd.DataFrame({f"q{q}{k}": m[f"q{q}_{n}"].reindex(x.index) for q in range(1, 5) for k, n in (("h", 2), ("a", 1))})
    s4 = s[[f"q{q}h" for q in range(1, 5)]].sum(axis=1, skipna=False), s[[f"q{q}a" for q in range(1, 5)]].sum(axis=1, skipna=False)
    s_ok = s.notna().all(axis=1) & (((s4[0] == x.hs) & (s4[1] == x.as_)) | ((s4[0] == s4[1]) & (s4[0] < x.hs)))
    both = ok & s_ok
    rep["quarter scores: play-by-play usable"], rep["quarter scores: SBR usable"] = int(ok.sum()), int(s_ok.sum())
    rep["quarter scores: agree where both exist"] = float((x.loc[both, s.columns] == s[both]).all(axis=1).mean())
    for col in s:
        x[col] = x[col].where(ok, s[col].where(s_ok))
    x["q_src"] = np.where(ok, "pbp", np.where(s_ok, "sbr", None))
    x["rh"], x["ra"] = (x[[f"q{q}{k}" for q in range(1, 5)]].sum(axis=1, skipna=False) for k in "ha")
    x["ot"] = np.where(x.rh.notna(), (x.rh == x.ra).astype(float), np.nan)
    x.loc[~ok, [c for c in x if c.startswith("race")]] = np.nan
    # consensus closing lines (no prices)
    c = pd.read_parquet(root / "nba/betting_lines/closing_lines_odds_api.parquet").drop_duplicates("game_id").set_index("game_id")
    x["cons_sp"], x["cons_tot"], x["cons_books"] = (c[k].reindex(x.index) for k in ("home_point", "over_under", "n_books"))
    # the app's copy
    a = app_prices(db)
    k = x.reset_index()[["game_id", "date", "home", "away"]].merge(a, left_on=["date", "home", "away"], right_on=["date", "home_team", "away_team"])
    k = k.drop_duplicates("game_id").set_index("game_id")
    rep["app games with a stored price"] = len(k)
    for col in ("mlh", "mla", "sp", "tot"):
        x[col] = x[col].fillna(k[col].reindex(x.index))
    for col in ("sph_price", "spa_price", "over_price", "under_price"):
        x[col] = k[col].reindex(x.index)
    x["src"] = x.src.where(x.src.notna(), pd.Series("app", index=k.index).reindex(x.index))
    x["sp_src"] = np.where(x.sp.notna(), x.src, np.where(x.cons_sp.notna(), "consensus", np.where(x.espn_sp.notna(), "espn", None)))
    x["tot_src"] = np.where(x.tot.notna(), x.src, np.where(x.cons_tot.notna(), "consensus", None))
    x["sp"] = x.sp.fillna(x.cons_sp).fillna(x.espn_sp)
    x["tot"] = x.tot.fillna(x.cons_tot)
    # a winner price that contradicts the spread by far, or a book margin outside 0-12%, is a typing error of the source
    over = 1 / x.mlh + 1 / x.mla
    fair = (1 / x.mlh) / over
    bad = x.mlh.notna() & (~over.between(1.0, 1.12) | ((fair - 0.5) * -x.sp < 0) & (x.sp.abs() >= 3) & ((fair - 0.5).abs() > 0.08))
    rep["winner prices dropped as impossible"] = int(bad.sum())
    x.loc[bad, ["mlh", "mla"]] = np.nan
    one = x.mlh.isna() != x.mla.isna()
    x.loc[one, ["mlh", "mla"]] = np.nan
    # spreads of SBR against the consensus of up to 21 books
    v = x[x.src.isin(["sbr2", "sbr3"]) & x.cons_sp.notna() & x.sp.notna()]
    rep["SBR vs consensus spread: within 1.5 points"] = float(((v.sp - v.cons_sp).abs() <= 1.5).mean())
    w = x[x.src.notna() & x.espn_sp.notna()]
    rep["SBR/app vs ESPN spread: within 2 points"] = float(((w.sp - w.espn_sp).abs() <= 2).mean())
    far = x.src.notna() & x.cons_sp.notna() & ((x.sp - x.cons_sp).abs() > 6)
    rep["spreads dropped: more than 6 points from the consensus"] = int(far.sum())
    x.loc[far, "sp"], x.loc[far, "sp_src"] = x.cons_sp[far], "consensus"
    far = x.src.notna() & x.cons_tot.notna() & ((x.tot - x.cons_tot).abs() > 12)
    rep["totals dropped: more than 12 points from the consensus"] = int(far.sum())
    x.loc[far, "tot"], x.loc[far, "tot_src"] = x.cons_tot[far], "consensus"
    return x.reset_index().sort_values(["date", "game_id"]).reset_index(drop=True), rep


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    for n in ("hoopr", "sheets", "json", "sqlite", "db", "out"):
        ap.add_argument(f"--{n}", type=Path, required=True)
    a = ap.parse_args()
    games, report = build(a.hoopr, a.sheets, a.json, a.sqlite, a.db)
    a.out.mkdir(parents=True, exist_ok=True)
    games.to_parquet(a.out / "games.parquet")
    (a.out / "dataset_report.json").write_text(json.dumps(report, indent=1))
    print(json.dumps(report, indent=1))
    print(games.groupby("season").agg(n=("game_id", "size"), q=("q1h", "count"), ml=("mlh", "count"), sp=("sp", "count"), tot=("tot", "count"),
                                      op=("sp_open", "count"), h2=("tot_h2", "count"), race=("race20", "count"), ot=("ot", "mean")).round(3))
