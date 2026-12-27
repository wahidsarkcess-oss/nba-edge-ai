"""The markets and the blind rules they are tested with. A market has no win rate of its own: only a rule (which side, which line) has one.

Every rule was written down before a result was looked at, and every two-way market is tested from both sides, so that one side can't be shown
off alone. ``basis`` says what the money figures of a rule rest on:
  price     a stored bookmaker price for that very selection (never SportyBet's, see sportybet.py)
  line      a real bookmaker line without a stored price: -110 (1.909) is assumed
  derived   no bookmaker line exists: the line is worked out from the full-game line. Results only, no money figures
  result    no line is needed. Results only, no money figures
``settlement``: ot = overtime counts, rt = regular time only.
"""
from __future__ import annotations

from dataclasses import dataclass

import numpy as np
import pandas as pd

from . import settle as S


# SportyBet market numbers that an outside programmer's MIT-licensed code names as checked on live NBA events in December 2026
# (github.com/Kodedmiracle/Kodedpunter, api/sporty-book.js). The app itself knows no SportyBet number. Others are not guessed.
SEEN = {"219", "223", "225", "227", "228", "227/228", "60", "68", "235", "236", "290", "768", "770", "772"}


@dataclass(frozen=True)
class Rule:
    key: str
    group: str
    market: str
    pick: str
    sporty_id: str
    settlement: str
    basis: str
    safer: bool = False                # an easier line than the bookmaker's main one: a high hit rate is bought with a low price


def shares(g: pd.DataFrame) -> pd.DataFrame:
    """What part of the full-game total and margin falls into each period, known before the season: averages of all earlier seasons.
    The first season only feeds the later ones, so derived lines begin in 2014-15."""
    ends = sorted(g.season_end.unique())
    rows = {}
    for e in ends[1:]:
        p = g[(g.season_end < e) & g.rh.notna() & g.tot.notna()]
        r, t, fav = {}, p.tot.sum(), np.sign(-p.sp)
        sp = p.sp.abs().sum()
        for q in range(1, 5):
            r[f"t{q}"] = (p[f"q{q}h"] + p[f"q{q}a"]).sum() / t
            r[f"m{q}"] = ((p[f"q{q}h"] - p[f"q{q}a"]) * fav).sum() / sp
        rows[e] = r
    return pd.DataFrame(rows).T


def evaluate(g: pd.DataFrame) -> tuple[list[Rule], pd.DataFrame, pd.DataFrame]:
    """(rules, results, prices): one column per rule, one row per game."""
    rules, res, odds = [], {}, {}
    nan = np.full(len(g), np.nan)
    H, A, rh, ra, sp, tot = (g[c].to_numpy(float) for c in ("hs", "as_", "rh", "ra", "sp", "tot"))
    fav = np.where(sp < 0, 1.0, np.where(sp > 0, 0.0, np.nan))                # 1: the home team is the favourite by the closing handicap
    F = lambda h, a: np.where(fav == 1, h, np.where(fav == 0, a, np.nan))      # noqa: E731
    D = lambda h, a: np.where(fav == 1, a, np.where(fav == 0, h, np.nan))      # noqa: E731
    size = np.where(np.isnan(fav), np.nan, np.abs(sp))
    mlh, mla = g.mlh.to_numpy(float), g.mla.to_numpy(float)
    k = shares(g).reindex(g.season_end).reset_index(drop=True)
    line_price = np.full(len(g), S.ASSUMED)

    def add(key, group, market, pick, sid, st, basis, result, price=None, safer=False):
        rules.append(Rule(key, group, market, pick, sid if sid in SEEN else "not seen", st, basis, safer))
        res[key] = np.asarray(result, float)
        odds[key] = nan if price is None else np.where(np.isnan(res[key]), np.nan, price)

    # A. match result
    w = "Winner (incl. overtime)"
    mf = np.where(np.isnan(mlh) | (mlh == mla), np.nan, (mlh < mla).astype(float))       # favourite by price
    pf, pd_ = np.where(mf == 1, mlh, np.where(mf == 0, mla, np.nan)), np.where(mf == 1, mla, np.where(mf == 0, mlh, np.nan))
    wf = np.where(np.isnan(mf), np.nan, np.where(mf == 1, H > A, A > H))
    add("winner_favourite", "A match result", w, "Favourite", "219", "ot", "price", wf, pf)
    add("winner_underdog", "A match result", w, "Underdog", "219", "ot", "price", 1 - wf, pd_)
    add("winner_home", "A match result", w, "Home team", "219", "ot", "price", S.two_way(H, A), mlh)
    add("winner_away", "A match result", w, "Away team", "219", "ot", "price", S.two_way(A, H), mla)
    x = "1X2 (regular time)"
    add("1x2_favourite", "A match result", x, "Favourite", "", "rt", "result", S.three_way(F(rh, ra), D(rh, ra), "home"))
    add("1x2_underdog", "A match result", x, "Underdog", "", "rt", "result", S.three_way(F(rh, ra), D(rh, ra), "away"))
    add("1x2_draw", "A match result", x, "Draw", "", "rt", "result", S.three_way(rh, ra, "draw"))
    add("dnb_favourite", "A match result", "Draw no bet (regular time)", "Favourite", "", "rt", "result", S.two_way(F(rh, ra), D(rh, ra)))
    add("dnb_underdog", "A match result", "Draw no bet (regular time)", "Underdog", "", "rt", "result", S.two_way(D(rh, ra), F(rh, ra)))

    # B. handicap
    hc = "Handicap (incl. overtime)"
    add("handicap_favourite", "B handicap", hc, "Favourite at the main line", "223", "ot", "line", S.handicap(F(H, A), D(H, A), -size), line_price)
    add("handicap_underdog", "B handicap", hc, "Underdog at the main line", "223", "ot", "line", S.handicap(D(H, A), F(H, A), size), line_price)
    add("handicap_home", "B handicap", hc, "Home team at the main line", "223", "ot", "line", S.handicap(H, A, sp), line_price)
    add("handicap_away", "B handicap", hc, "Away team at the main line", "223", "ot", "line", S.handicap(A, H, -sp), line_price)
    add("handicap_rt_favourite", "B handicap", "Handicap (regular time)", "Favourite at the same line", "", "rt", "derived",
        S.handicap(F(rh, ra), D(rh, ra), -size))
    add("handicap_rt_underdog", "B handicap", "Handicap (regular time)", "Underdog at the same line", "", "rt", "derived",
        S.handicap(D(rh, ra), F(rh, ra), size))
    for d in (3, 5, 7, 10):
        add(f"handicap_favourite_plus{d}", "B handicap", "Alternative handicap (incl. overtime)", f"Favourite, {d} points easier", "223", "ot",
            "derived", S.handicap(F(H, A), D(H, A), -size + d), safer=True)
        add(f"handicap_underdog_plus{d}", "B handicap", "Alternative handicap (incl. overtime)", f"Underdog, {d} points easier", "223", "ot",
            "derived", S.handicap(D(H, A), F(H, A), size + d), safer=True)

    # C. full-game totals
    t, T = "Over/Under (incl. overtime)", H + A
    add("total_over", "C game total", t, "Over the main line", "225", "ot", "line", S.total(T, tot, True), line_price)
    add("total_under", "C game total", t, "Under the main line", "225", "ot", "line", S.total(T, tot, False), line_price)
    add("total_rt_over", "C game total", "Over/Under (regular time)", "Over the same line", "", "rt", "derived", S.total(rh + ra, tot, True))
    add("total_rt_under", "C game total", "Over/Under (regular time)", "Under the same line", "", "rt", "derived", S.total(rh + ra, tot, False))
    for d in (5, 7, 10, 15):
        add(f"total_over_minus{d}", "C game total", "Alternative totals (incl. overtime)", f"Over, {d} points easier", "225", "ot", "derived",
            S.total(T, tot - d, True), safer=True)
        add(f"total_under_plus{d}", "C game total", "Alternative totals (incl. overtime)", f"Under, {d} points easier", "225", "ot", "derived",
            S.total(T, tot + d, False), safer=True)

    # D. team totals: the bookmaker's own full-game numbers give each team's expected points
    lh, la = S.half_line((tot - sp) / 2), S.half_line((tot + sp) / 2)
    for side, pts, ln, sid in (("home", H, lh, "227"), ("away", A, la, "228")):
        for over in (True, False):
            add(f"team_total_{side}_{'over' if over else 'under'}", "D team totals", f"{side.title()} team Over/Under (incl. overtime)",
                "Over" if over else "Under", sid, "ot", "derived", S.total(pts, ln, over))
    add("team_total_favourite_over", "D team totals", "Team Over/Under (incl. overtime)", "Favourite over", "227/228", "ot", "derived",
        S.total(F(H, A), F(lh, la), True))
    add("team_total_underdog_over", "D team totals", "Team Over/Under (incl. overtime)", "Underdog over", "227/228", "ot", "derived",
        S.total(D(H, A), D(lh, la), True))

    # E and F. quarters and halves
    q = {i: (g[f"q{i}h"].to_numpy(float), g[f"q{i}a"].to_numpy(float)) for i in range(1, 5)}
    per = {"h1": ("F halves", "1st half", q[1][0] + q[2][0], q[1][1] + q[2][1], k.t1 + k.t2, k.m1 + k.m2, ("60", "", "68", "", "")),
           **{f"q{i}": ("E quarters", f"Quarter {i}", *q[i], k[f"t{i}"], k[f"m{i}"], ("235", "", "236", "", "") if i == 1 else ("",) * 5) for i in range(1, 5)}}
    per["h2"] = ("F halves", "2nd half (regular time)", q[3][0] + q[4][0], q[3][1] + q[4][1], k.t3 + k.t4, k.m3 + k.m4, ("", "", "", "", ""))
    for p, (grp, name, h, a, kt, km, ids) in per.items():
        add(f"{p}_1x2_favourite", grp, f"{name}: 1X2", "Favourite of the game", ids[0], "rt", "result", S.three_way(F(h, a), D(h, a), "home"))
        add(f"{p}_1x2_underdog", grp, f"{name}: 1X2", "Underdog of the game", ids[0], "rt", "result", S.three_way(F(h, a), D(h, a), "away"))
        add(f"{p}_1x2_home", grp, f"{name}: 1X2", "Home team", ids[0], "rt", "result", S.three_way(h, a, "home"))
        add(f"{p}_1x2_draw", grp, f"{name}: 1X2", "Draw", ids[0], "rt", "result", S.three_way(h, a, "draw"))
        add(f"{p}_dnb_favourite", grp, f"{name}: draw no bet", "Favourite of the game", ids[1], "rt", "result", S.two_way(F(h, a), D(h, a)))
        ln = S.half_line(kt.to_numpy(float) * tot)
        add(f"{p}_total_over", grp, f"{name}: Over/Under", "Over", ids[2], "rt", "derived", S.total(h + a, ln, True))
        add(f"{p}_total_under", grp, f"{name}: Over/Under", "Under", ids[2], "rt", "derived", S.total(h + a, ln, False))
        hl = S.half_line(km.to_numpy(float) * size)
        add(f"{p}_handicap_favourite", grp, f"{name}: handicap", "Favourite of the game", ids[3], "rt", "derived", S.handicap(F(h, a), D(h, a), -hl))
        add(f"{p}_handicap_underdog", grp, f"{name}: handicap", "Underdog of the game", ids[3], "rt", "derived", S.handicap(D(h, a), F(h, a), hl))
        add(f"{p}_odd", grp, f"{name}: odd/even", "Odd", ids[4], "rt", "result", S.odd(h + a))
        add(f"{p}_even", grp, f"{name}: odd/even", "Even", ids[4], "rt", "result", 1 - S.odd(h + a))
    # the only half market with real lines: set at half-time, overtime included
    s2, t2 = g.sp_h2.to_numpy(float), g.tot_h2.to_numpy(float)
    h2h, h2a = H - (q[1][0] + q[2][0]), A - (q[1][1] + q[2][1])
    f2 = np.where(s2 < 0, 1.0, np.where(s2 > 0, 0.0, np.nan))
    fh, fa = np.where(f2 == 1, h2h, np.where(f2 == 0, h2a, np.nan)), np.where(f2 == 1, h2a, np.where(f2 == 0, h2h, np.nan))
    m2 = "2nd half (incl. overtime), line set at half-time"
    add("h2live_total_over", "F halves", f"{m2}: Over/Under", "Over", "", "ot", "line", S.total(h2h + h2a, t2, True), line_price)
    add("h2live_total_under", "F halves", f"{m2}: Over/Under", "Under", "", "ot", "line", S.total(h2h + h2a, t2, False), line_price)
    add("h2live_handicap_favourite", "F halves", f"{m2}: handicap", "Favourite of the half", "", "ot", "line",
        S.handicap(fh, fa, -np.abs(s2)), line_price)
    add("h2live_handicap_underdog", "F halves", f"{m2}: handicap", "Underdog of the half", "", "ot", "line",
        S.handicap(fa, fh, np.abs(s2)), line_price)

    # G. specials
    add("overtime_no", "G specials", "Will there be overtime", "No", "", "rt", "result", S.yes(rh != ra, rh, ra))
    add("overtime_yes", "G specials", "Will there be overtime", "Yes", "", "rt", "result", S.yes(rh == ra, rh, ra))
    add("odd_ot", "G specials", "Odd/Even (incl. overtime)", "Odd", "", "ot", "result", S.odd(T))
    add("even_ot", "G specials", "Odd/Even (incl. overtime)", "Even", "", "ot", "result", 1 - S.odd(T))
    add("odd_rt", "G specials", "Odd/Even (regular time)", "Odd", "", "rt", "result", S.odd(rh + ra))
    add("even_rt", "G specials", "Odd/Even (regular time)", "Even", "", "rt", "result", 1 - S.odd(rh + ra))
    mg = F(H, A) - D(H, A)
    for lo, hi in ((1, 5), (6, 10), (11, 15), (16, 20), (21, 99)):
        add(f"margin_favourite_{lo}_{hi}", "G specials", "Winning margin", f"Favourite by {lo}-{hi}" if hi < 99 else "Favourite by 21 or more", "290",
            "ot", "result", S.yes((mg >= lo) & (mg <= hi), mg))
        add(f"margin_underdog_{lo}_{hi}", "G specials", "Winning margin", f"Underdog by {lo}-{hi}" if hi < 99 else "Underdog by 21 or more", "290",
            "ot", "result", S.yes((-mg >= lo) & (-mg <= hi), mg))
    for n in (10, 15, 20, 25, 30, 50):
        r = g[f"race{n}"].to_numpy(float)
        add(f"race{n}_favourite", "G specials", f"Race to {n} points", "Favourite", "", "ot", "result", np.where(np.isnan(fav) | np.isnan(r), np.nan, r == fav))
        add(f"race{n}_home", "G specials", f"Race to {n} points", "Home team", "", "ot", "result", r)
    half, full = np.sign(F(*per["h1"][2:4]) - D(*per["h1"][2:4])), np.sign(F(rh, ra) - D(rh, ra))
    add("htft_favourite_both", "G specials", "Half-time/full-time", "Favourite leads at both", "", "rt", "result", S.yes((half > 0) & (full > 0), half, full))
    qs = np.vstack([q[i][0] + q[i][1] for i in range(1, 5)])
    top, tie = qs.max(axis=0), (qs == qs.max(axis=0)).sum(axis=0) > 1
    for i in range(4):
        add(f"highest_quarter_{i + 1}", "G specials", "Highest scoring quarter", f"Quarter {i + 1}, alone", "", "rt", "result",
            S.yes((qs[i] == top) & ~tie, *qs))
    add("highest_quarter_tie", "G specials", "Highest scoring quarter", "Two or more level", "", "rt", "result", S.yes(tie, *qs))
    f_over = S.total(T, tot, True)
    add("winner_total_favourite_over", "G specials", "Winner & total (incl. overtime)", "Favourite and over", "", "ot", "result",
        S.yes((mg > 0) & (f_over == 1), mg, f_over))
    add("winner_total_favourite_under", "G specials", "Winner & total (incl. overtime)", "Favourite and under", "", "ot", "result",
        S.yes((mg > 0) & (f_over == 0), mg, f_over))
    return rules, pd.DataFrame(res, index=g.index), pd.DataFrame(odds, index=g.index)
