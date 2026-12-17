"""Settlement rules and expected value that follow them.

Every market is settled from one number about the final score (its "statistic") and the selection's line:

  NBA moneyline       home: margin (home - away; overtime included, never 0)          win if > 0
  NBA / football spread, Asian handicap
                      team side: own margin + own line                                 >0 win, =0 push, <0 lose
  game / goals total  over: total - line;  under: line - total                         >0 win, =0 push, <0 lose
  team total          over: team score - line; under: line - team score
  draw no bet         home: margin; away: -margin                                     draw (0) = stake back
  1X2, double chance, both teams to score: plain yes/no events, no push.

Quarter lines (x.25 / x.75) are two half stakes on the neighbouring lines (e.g. -0.75 = half on -0.5, half on -1),
so a selection can half win or half lose. A whole line (e.g. -1, total 2.0, NBA spread -6) can push: the stake is
returned. A half line (x.5) never pushes.

For a selection the model gives the shares of stake that are won (w), returned (u) and lost (l), w + u + l = 1.
At decimal odds o the expected return per unit staked is  w * o + u , so

  EV per unit   = w * o + u - 1
  fair odds     = (1 - u) / w          (the price at which EV = 0)

This is arithmetic on the model's probabilities, not a forecast of profit.
"""

from __future__ import annotations

from dataclasses import dataclass

import numpy as np

EPS = 1e-9


def is_quarter(line: float) -> bool:
    return abs(round(float(line) * 4) % 2) == 1


def halves(line: float) -> tuple[float, float]:
    """A quarter line split into its two half stakes; any other line is the same line twice."""
    line = float(line)
    if is_quarter(line):
        return line - 0.25, line + 0.25
    return line, line


def payout_from_diff(diff: float, odds: float) -> float:
    """Return per unit stake for one (non-quarter) line: odds on a win, 1 on a push, 0 on a loss."""
    if diff > EPS:
        return float(odds)
    if abs(diff) <= EPS:
        return 1.0
    return 0.0


@dataclass(frozen=True)
class Shares:
    win: float
    push: float
    lose: float

    def ev(self, odds: float) -> float:
        return self.win * float(odds) + self.push - 1.0

    def fair_odds(self) -> float | None:
        return (1.0 - self.push) / self.win if self.win > EPS else None

    def shifted(self, delta: float) -> "Shares":
        """Move ``delta`` of probability from win to lose (delta > 0 = more pessimistic), clipped to [0, 1]."""
        d = max(-self.lose, min(self.win, delta))
        return Shares(self.win - d, self.push, self.lose + d)


def line_shares(values: np.ndarray, probs: np.ndarray, sign: float, line: float) -> Shares:
    """Shares for a line market from a discrete distribution of the statistic.

    ``sign`` = +1 when the selection wins as the statistic goes up (home spread on home margin, over, team over),
    -1 when it wins as it goes down (under). diff = sign * statistic + line for spreads (``line`` = the selection's
    own handicap), and for totals call with the statistic already shifted (see ``total_shares``)."""
    v, p = np.asarray(values, float), np.asarray(probs, float)
    w = u = 0.0
    for h in halves(line):
        d = sign * v + h
        w += 0.5 * p[d > EPS].sum()
        u += 0.5 * p[np.abs(d) <= EPS].sum()
    tot = p.sum()
    w, u = w / tot, u / tot
    return Shares(w, u, max(0.0, 1.0 - w - u))


def spread_shares(margin_values, margin_probs, side: str, line: float) -> Shares:
    """Spread / Asian handicap. ``margin`` is home - away; ``line`` is the selection's own handicap (home -6.5,
    away +6.5)."""
    return line_shares(margin_values, margin_probs, 1.0 if side == "home" else -1.0, line)


def total_shares(total_values, total_probs, side: str, line: float) -> Shares:
    """Game, goals or team total. over wins when total > line; under when total < line."""
    v = np.asarray(total_values, float)
    if side == "over":
        return line_shares(v, total_probs, 1.0, -float(line))
    return line_shares(v, total_probs, -1.0, float(line))


def binary_shares(p_win: float) -> Shares:
    p = min(1.0, max(0.0, float(p_win)))
    return Shares(p, 0.0, 1.0 - p)


def dnb_shares(p_home: float, p_draw: float, p_away: float, side: str) -> Shares:
    win = p_home if side == "home" else p_away
    lose = p_away if side == "home" else p_home
    return Shares(win, p_draw, lose)


# ---------------------------------------------------------------- settle one bet from a final score

def settle(market: str, selection: str, line: float | None, odds: float, home: float, away: float) -> dict:
    """Settle a unit stake on a final score. Returns {"return": units back, "profit": return - 1, "result": label}.

    market keys: moneyline (2-way, no draw), h2h3 (1X2), double_chance (1X | X2 | 12), dnb, spread, asian_handicap,
    total, goals_total, team_total_home, team_total_away, btts (yes | no)."""
    m = home - away
    o = float(odds)
    if market == "moneyline":
        if m == 0:
            raise ValueError("a 2-way moneyline cannot settle on a tie")
        ret = o if (m > 0) == (selection == "home") else 0.0
    elif market == "h2h3":
        outcome = "home" if m > 0 else "away" if m < 0 else "draw"
        ret = o if selection == outcome else 0.0
    elif market == "double_chance":
        outcome = "1" if m > 0 else "2" if m < 0 else "X"
        ret = o if outcome in selection.upper() else 0.0
    elif market == "dnb":
        ret = payout_from_diff(m if selection == "home" else -m, o)
    elif market in ("spread", "asian_handicap"):
        stat = m if selection == "home" else -m
        ret = sum(0.5 * payout_from_diff(stat + h, o) for h in halves(line))
    elif market in ("total", "goals_total", "team_total_home", "team_total_away"):
        tot = home + away if market in ("total", "goals_total") else home if market == "team_total_home" else away
        ret = sum(0.5 * payout_from_diff((tot - h) if selection == "over" else (h - tot), o) for h in halves(line))
    elif market == "btts":
        both = home > 0 and away > 0
        ret = o if both == (selection == "yes") else 0.0
    else:
        raise ValueError(f"unknown market {market!r}")
    ret = float(ret)
    if ret == 0:
        label = "lost"
    elif abs(ret - 1.0) < EPS:
        label = "push"
    elif abs(ret - o) < EPS:
        label = "won"
    elif ret > 1.0:
        label = "half won"
    else:
        label = "half lost"
    return {"return": ret, "profit": ret - 1.0, "result": label}
