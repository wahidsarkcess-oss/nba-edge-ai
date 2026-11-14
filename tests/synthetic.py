"""SYNTHETIC multi-season league for ML tests only (fictional teams TAA..THH).

Each team has a hidden per-season strength; scores = base + home edge +
strength gap + noise, with internally consistent box scores. The data exists
only so the pipeline can be exercised end-to-end; it says nothing about the NBA.
"""

from __future__ import annotations

import csv
import random
from datetime import date, timedelta
from pathlib import Path

HEADER = ["SEASON_ID", "TEAM_ID", "TEAM_ABBREVIATION", "TEAM_NAME", "GAME_ID", "GAME_DATE", "MATCHUP",
          "WL", "MIN", "PTS", "FGM", "FGA", "FG_PCT", "FG3M", "FG3A", "FG3_PCT", "FTM", "FTA", "FT_PCT",
          "OREB", "DREB", "REB", "AST", "STL", "BLK", "TOV", "PF", "PLUS_MINUS"]


def _box(rng: random.Random, pts: int) -> dict:
    ftm = rng.randint(10, 22)
    fg3m = rng.randint(8, 16)
    rest = pts - ftm - fg3m              # = 2*FGM must be even and >= 2*fg3m
    if rest % 2:
        ftm += 1
        rest -= 1
    fgm = max(rest // 2, fg3m)
    ftm = pts - 2 * fgm - fg3m
    if ftm < 0:
        fgm += ftm // 2
        ftm = pts - 2 * fgm - fg3m
    fga = fgm + rng.randint(40, 50)
    fg3a = fg3m + rng.randint(15, 25)
    fta = ftm + rng.randint(2, 8)
    oreb, dreb = rng.randint(6, 14), rng.randint(28, 38)
    return dict(FGM=fgm, FGA=fga, FG_PCT=round(fgm / fga, 3), FG3M=fg3m, FG3A=fg3a,
                FG3_PCT=round(fg3m / fg3a, 3), FTM=ftm, FTA=fta, FT_PCT=round(ftm / fta, 3),
                OREB=oreb, DREB=dreb, REB=oreb + dreb, AST=rng.randint(18, 30), STL=rng.randint(4, 11),
                BLK=rng.randint(2, 8), TOV=rng.randint(9, 18), PF=rng.randint(15, 23))


PLAYER_HEADER = ["SEASON_ID", "PLAYER_ID", "PLAYER_NAME", "TEAM_ID", "TEAM_ABBREVIATION", "GAME_ID", "GAME_DATE",
                 "MIN", "PTS", "FGM", "FGA", "FG3M", "FG3A", "FTM", "FTA", "OREB", "DREB", "REB", "AST", "STL",
                 "BLK", "TOV", "PF", "PLUS_MINUS"]
STAR_ABSENCE = 0.15   # probability a team's star sits a game
STAR_EFFECT = 6.0     # points the team loses when the star sits (synthetic ground truth)


def _player_rows(rng, tid, ab, game_id, gdate, year, pts, margin, absent_star):
    weights = [3.0, 2.0, 1.6, 1.4, 1.2, 1.0, 0.8, 0.6, 0.4]
    present = [i for i in range(9) if not (i == 0 and absent_star)]
    w = [weights[i] for i in present]
    mins = [int(240 * x / sum(w)) for x in w]
    mins[-1] += 240 - sum(mins)
    split = [int(pts * x / sum(w)) for x in w]
    split[0] += pts - sum(split)
    rows = []
    for i, m, p in zip(present, mins, split):
        fg3m = p // 10
        ftm = (p - 3 * fg3m) % 2
        fgm = (p - 3 * fg3m - ftm) // 2 + fg3m
        oreb, dreb = rng.randint(0, 3), rng.randint(0, 7)
        rows.append({"SEASON_ID": f"2{year}", "PLAYER_ID": tid * 100 + i, "PLAYER_NAME": f"{ab} Player {i + 1}",
                     "TEAM_ID": tid, "TEAM_ABBREVIATION": ab, "GAME_ID": game_id, "GAME_DATE": gdate.isoformat(),
                     "MIN": m, "PTS": p, "FGM": fgm, "FGA": fgm + rng.randint(0, 6), "FG3M": fg3m,
                     "FG3A": fg3m + rng.randint(0, 3), "FTM": ftm, "FTA": ftm + rng.randint(0, 2), "OREB": oreb,
                     "DREB": dreb, "REB": oreb + dreb, "AST": rng.randint(0, 8), "STL": rng.randint(0, 2),
                     "BLK": rng.randint(0, 2), "TOV": rng.randint(0, 4), "PF": rng.randint(0, 4),
                     "PLUS_MINUS": margin})
    return rows


def make_league(path: Path, start_year: int = 2016, n_seasons: int = 4, n_teams: int = 8,
                rounds: int = 2, seed: int = 7, players_path: Path | None = None) -> Path:
    rng = random.Random(seed)
    player_rows: list[dict] = []
    teams = [(1700000000 + i, "T" + chr(64 + i) * 2) for i in range(1, n_teams + 1)]
    strength = {tid: rng.gauss(0, 5) for tid, _ in teams}
    rows, gid = [], 1
    for s in range(n_seasons):
        year = start_year + s
        for tid in strength:  # strengths drift between seasons
            strength[tid] = 0.7 * strength[tid] + rng.gauss(0, 3)
        pairs = [(h, a) for h in teams for a in teams if h != a] * rounds
        rng.shuffle(pairs)
        d = date(year, 10, 20)
        day_games: list = []
        busy: set = set()
        schedule = []
        for h, a in pairs:
            if h[0] in busy or a[0] in busy:
                schedule.append((d, day_games))
                d += timedelta(days=rng.choice([1, 1, 2]))
                day_games, busy = [], set()
            day_games.append((h, a))
            busy |= {h[0], a[0]}
        schedule.append((d, day_games))
        for gdate, games in schedule:
            for (hid, hab), (aid, aab) in games:
                h_out = players_path is not None and rng.random() < STAR_ABSENCE
                a_out = players_path is not None and rng.random() < STAR_ABSENCE
                hp = round(110 + 3 + strength[hid] - strength[aid] - STAR_EFFECT * h_out + rng.gauss(0, 11))
                ap = round(110 - STAR_EFFECT * a_out + rng.gauss(0, 11))
                if hp == ap:
                    hp += 1
                ot = rng.random() < 0.06
                game_id = f"00{year % 100:02d}{gid:06d}"
                gid += 1
                for tid, ab, opp, pts, opts, home in ((hid, hab, aab, hp, ap, True), (aid, aab, hab, ap, hp, False)):
                    rows.append({"SEASON_ID": f"2{year}", "TEAM_ID": tid, "TEAM_ABBREVIATION": ab,
                                 "TEAM_NAME": f"Synthetic {ab}", "GAME_ID": game_id, "GAME_DATE": gdate.isoformat(),
                                 "MATCHUP": f"{ab} vs. {opp}" if home else f"{ab} @ {opp}",
                                 "WL": "W" if pts > opts else "L", "MIN": 265 if ot else 240, "PTS": pts,
                                 **_box(rng, pts), "PLUS_MINUS": pts - opts})
                    if players_path is not None:
                        player_rows += _player_rows(rng, tid, ab, game_id, gdate, year, pts, pts - opts,
                                                    h_out if home else a_out)
    with path.open("w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=HEADER)
        w.writeheader()
        w.writerows(rows)
    if players_path is not None:
        with players_path.open("w", newline="", encoding="utf-8") as f:
            w = csv.DictWriter(f, fieldnames=PLAYER_HEADER)
            w.writeheader()
            w.writerows(player_rows)
    return path
