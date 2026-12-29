"""What breaks your slips: the saved slips that are over, by the kinds of pick, the competitions, the chances and the lengths that lost
them. Read-only; it counts results that the app has graded already (``slip_live.saved``) and predicts nothing.
"""

from __future__ import annotations

import os
from collections import defaultdict
from collections.abc import Iterable
from dataclasses import dataclass, field

from nba_edge import accumulator as A
from nba_edge import football_markets as F
from nba_edge import sportybet_names as N
from nba_edge.acc_eval import wilson

_edge_source_mtime = os.path.getmtime(__file__)   # for ui.fresh: loaded again only when an update changed this file
FEW = 10                                # picks (or slips) of a group before its share says anything
BANDS = ((0.0, "Under 60%"), (0.6, "60 to 69%"), (0.7, "70 to 79%"), (0.8, "80% and more"))
LENGTHS = ((1, "1 to 3 picks"), (4, "4 to 6 picks"), (7, "7 to 9 picks"), (10, "10 picks or more"))
_GOALS = {"o05": "Over 0.5 goals", "o15": "Over 1.5 goals", "o25": "Over 2.5 goals", "u35": "Under 3.5 goals", "u45": "Under 4.5 goals",
          "u55": "Under 5.5 goals", "btts": "Both teams to score", "h1o05": "A goal in the first half"}


def market(sport, side) -> str:
    """What a pick is about, in words that many picks share."""
    if sport == "Soccer":
        if F.known(side):
            return F.MARKETS[side].name
        return _GOALS.get(side) or ("Draw" if side == "draw" else "Team to win" if side in ("home", "away") else "Double chance")
    if A.points_line(side):
        return "College over/under" if sport == "NCAAB" else f"{sport} over/under"
    return "College winner" if sport == "NCAAB" else f"{sport} winner"


def _chance(leg: dict) -> float | None:
    p = leg.get("prob") if leg.get("prob") is not None else leg.get("model_prob")
    return float(p) if isinstance(p, (int, float)) and 0 < p <= 1 else None


@dataclass
class Group:
    name: str
    picks: int = 0                      # picks with a result
    lost: int = 0
    expected: float | None = None       # so many of them should have lost, by the chances that the app gave them
    broke: int = 0                      # lost slips with a lost pick of this group
    alone: int = 0                      # those that would have won without them
    _p: list = field(default_factory=list, repr=False)

    @property
    def share(self) -> float | None:
        return self.lost / self.picks if self.picks else None

    @property
    def verdict(self) -> str:
        """"few", "worse" or "better" than the app said, or "as said": only where chance alone is an unlikely reason."""
        if self.picks < FEW or self.expected is None:
            return "few"
        low, high = wilson(self.lost, self.picks)
        usual = self.expected / self.picks
        return "worse" if low > usual else "better" if high < usual else "as said"


@dataclass
class Losses:
    slips: int = 0                      # slips that are won or lost, the same picks saved twice counted once
    lost: int = 0
    by_one: int = 0                     # lost, although all other picks won
    by_two: int = 0
    waiting: int = 0                    # still open
    markets: list[Group] = field(default_factory=list)
    leagues: list[Group] = field(default_factory=list)
    chances: list[Group] = field(default_factory=list)
    lengths: list[tuple[str, int, int]] = field(default_factory=list)      # (name, slips, won)


def _band(p: float | None) -> str:
    return next(name for low, name in reversed(BANDS) if p >= low) if p is not None else ""


def _unique(slips: Iterable[dict]) -> list[dict]:
    """One of the slips that have the same picks: a Builder slip is often saved on My Slips too."""
    seen: dict[frozenset, dict] = {}
    for s in slips:
        seen.setdefault(frozenset((x.get("key"), x.get("side")) for x in s["legs"]), s)
    return list(seen.values())


def study(slips: Iterable[dict]) -> Losses:
    """``slips``: graded ones, as ``slip_live.saved`` gives them."""
    out, slips = Losses(), [s for s in _unique(s for s in slips if s.get("legs")) if s["status"] in ("won", "lost", "pending")]
    done = [s for s in slips if s["status"] != "pending"]
    out.slips, out.waiting = len(done), len(slips) - len(done)
    groups: dict[str, dict[str, Group]] = {"markets": {}, "leagues": {}, "chances": {}}
    counted = set()
    for s in done:
        missed = [x for x in s["legs"] if x["status"] == "lost"]
        over = all(x["status"] != "pending" for x in s["legs"])
        if s["status"] == "lost":
            out.lost += 1
            out.by_one += over and len(missed) == 1
            out.by_two += over and len(missed) == 2
        for what, name_of in (("markets", lambda x: market(x.get("sport"), x.get("side"))), ("chances", lambda x: _band(_chance(x))),
                              ("leagues", lambda x: str(N.row(x).get("competition") or ""))):
            names = defaultdict(int)
            for x in missed:
                names[name_of(x)] += 1
            for x in s["legs"]:
                name, at = name_of(x), (what, x.get("key"), x.get("side"))
                if not name or x["status"] not in ("won", "lost") or at in counted:       # a pick on several slips is one pick
                    continue
                counted.add(at)
                g = groups[what].setdefault(name, Group(name))
                g.picks += 1
                g.lost += x["status"] == "lost"
                g._p.append(_chance(x))
            for name, n in names.items():
                if g := groups[what].get(name):
                    g.broke += 1
                    g.alone += over and n == len(missed)
    for what, found in groups.items():
        for g in found.values():
            g.expected = sum(1 - p for p in g._p) if all(p is not None for p in g._p) else None
        setattr(out, what, sorted(found.values(), key=lambda g: (-g.broke, -g.lost, g.name)))
    out.chances.sort(key=lambda g: [name for _, name in BANDS].index(g.name))
    sizes = defaultdict(list)
    for s in done:
        sizes[next(name for low, name in reversed(LENGTHS) if len(s["legs"]) >= low)].append(s["status"] == "won")
    out.lengths = [(name, len(sizes[name]), sum(sizes[name])) for _, name in LENGTHS if sizes[name]]
    return out
