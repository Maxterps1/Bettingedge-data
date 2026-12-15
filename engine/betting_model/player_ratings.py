"""Player-based team ratings (added 2026-12-15, locksAI model upgrade #1).

Each player gets a point-in-time value from public ESPN box scores (data_cache/boxscores.sqlite, players.py):
  basketball (NBA, NCAAB): recency-weighted, shrunk per-minute box "game score" and on-court plus-minus;
  hockey (NHL): the same for skaters, plus goalie GSAx/60 (goals saved above expected) from MoneyPuck game xG.
A game's lineup strength = sum over the players expected to play of value x expected minutes (scaled to a full game),
so an injured player removes exactly his value. walk_forward() replays this date by date with no lookahead (only games
before the date) and returns per-game features; history/player_value.json is the current table other modules
(injuries.py) can read.

Free, public data only: ESPN public game summaries (box scores), MoneyPuck public team game CSVs (attribution, personal
research use).
"""
from __future__ import annotations

import json
import math
from collections import defaultdict
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent.parent
VALUE_FILE = ROOT / "history" / "player_value.json"
GAME_MIN = {"nba": 240.0, "ncaab": 200.0, "nhl": 300.0}     # skater minutes per team-game (NHL: ~5 skaters x 60)
HALF_LIFE = {"nba": 40.0, "ncaab": 35.0, "nhl": 60.0}       # days
PRIOR_MIN = {"nba": 250.0, "ncaab": 150.0, "nhl": 300.0}     # shrinkage: minutes of league-average play added
GOALIE_PRIOR_MIN = 1200.0


class _EW:
    """Exponentially decayed sums keyed by player."""
    __slots__ = ("s", "last")

    def __init__(self):
        self.s = defaultdict(lambda: np.zeros(5))   # [minutes, gmsc, pm, games, gsax]
        self.last = {}

    def decay_to(self, pid, day: int, hl: float):
        if pid in self.last and day > self.last[pid]:
            self.s[pid] *= 0.5 ** ((day - self.last[pid]) / hl)
        self.last[pid] = day


def _day(d: str) -> int:
    return pd.Timestamp(d).toordinal()


def load_pg(sport: str) -> pd.DataFrame:
    from .players import load
    pg = load(sport)
    return pg


def walk_forward(sport: str, games: pd.DataFrame, pg: pd.DataFrame | None = None, lineup: str = "played") -> pd.DataFrame:
    """Per completed game: home/away lineup strength (gmsc and plus-minus based, per full game) from earlier games only.
    lineup='played' uses who actually dressed (known at tip from active lists / confirmed goalies);
    lineup='recent' uses everyone who played in the team's last 10 days (no injury info at all)."""
    if pg is None:
        pg = load_pg(sport)
    hl, pmin = HALF_LIFE[sport], PRIOR_MIN[sport]
    g = games[games.completed].sort_values("start_utc")[["game_id", "date", "home_id", "away_id", "home_xg", "away_xg"]
                                                        if "home_xg" in games else ["game_id", "date", "home_id", "away_id"]]
    pg = pg[pg.game_id.isin(set(g.game_id))].copy()
    pg["minutes"] = pg.minutes.fillna(0.0)
    pg = pg[(pg.dnp.fillna(0) == 0) & (pg.minutes > 0)]
    by_game = {k: v for k, v in pg.groupby("game_id")}
    ew = _EW()
    team_recent = defaultdict(dict)   # team -> {pid: last day}
    lg = np.array([0.0, 0.0])         # league per-minute means (gmsc, pm) running
    lg_n = 1e-9
    rows = []
    for date, day_games in g.groupby("date", sort=True):
        day = _day(date)
        feats = []
        for _, gm in day_games.iterrows():
            box = by_game.get(gm.game_id)
            rec = {"game_id": gm.game_id}
            for side in ("home", "away"):
                tid = str(gm[f"{side}_id"])
                if lineup == "played" and box is not None:
                    roster = box[box.team_id.astype(str) == tid]
                    pids = list(roster.player_id.astype(str))
                    goalie = None
                    if sport == "nhl":
                        gl = roster[roster.goalie.fillna(0) == 1]
                        if len(gl):
                            goalie = str(gl.sort_values("minutes").player_id.iloc[-1])
                            pids = [p for p in pids if p not in set(gl.player_id.astype(str))]
                else:
                    pids = [p for p, d in team_recent[tid].items() if day - d <= 10]
                    goalie = None
                rec.update(_strength(sport, ew, pids, goalie, day, hl, pmin, lg / max(lg_n, 1e-9), side))
            feats.append(rec)
        rows.extend(feats)
        # update with this date's games (after features: no lookahead)
        for _, gm in day_games.iterrows():
            box = by_game.get(gm.game_id)
            if box is None:
                continue
            for r in box.itertuples(index=False):
                pid, tid = str(r.player_id), str(r.team_id)
                ew.decay_to(pid, day, hl)
                if sport == "nhl" and (r.goalie or 0) == 1:
                    opp_xg = gm.away_xg if tid == str(gm.home_id) else gm.home_xg
                    if pd.notna(opp_xg) and r.minutes > 0:
                        ga = float((r.sa or 0) - (r.saves or 0))
                        gsax = float(opp_xg) * min(r.minutes, 60.0) / 60.0 - ga
                        ew.s[pid] += np.array([r.minutes, 0.0, 0.0, 1.0, gsax])
                    continue
                ew.s[pid] += np.array([r.minutes, r.gmsc or 0.0, r.pm or 0.0, 1.0, 0.0])
                team_recent[tid][pid] = day
                lg = lg * 0.999 + np.array([r.gmsc or 0.0, r.pm or 0.0])
                lg_n = lg_n * 0.999 + r.minutes
    return pd.DataFrame(rows)


def _rate(s, lgm, pmin):
    """Shrunk per-minute (gmsc, pm) above league average."""
    m = s[0]
    g = (s[1] + lgm[0] * pmin) / (m + pmin) - lgm[0]
    p = (s[2] + lgm[1] * pmin) / (m + pmin) - lgm[1]
    return g, p


def _strength(sport, ew, pids, goalie, day, hl, pmin, lgm, side):
    full = GAME_MIN[sport]
    vals = []
    for pid in pids:
        s = ew.s.get(pid)
        if s is None or s[3] <= 0:
            vals.append((0.0, 0.0, full / 10.0))        # unknown player: league average, bench minutes
            continue
        dec = 0.5 ** ((day - ew.last.get(pid, day)) / hl)
        s = s * dec
        g, p = _rate(s, lgm, pmin)
        vals.append((g, p, s[0] / max(s[3], 1e-9)))
    tot_min = sum(v[2] for v in vals) or 1.0
    k = full / tot_min
    out = {f"{side}_pr_gmsc": sum(v[0] * v[2] * k for v in vals), f"{side}_pr_pm": sum(v[1] * v[2] * k for v in vals),
           f"{side}_pr_n": len(vals)}
    if sport == "nhl":
        gs = 0.0
        if goalie is not None and goalie in ew.s:
            s = ew.s[goalie] * 0.5 ** ((day - ew.last.get(goalie, day)) / hl)
            gs = s[4] / (s[0] + GOALIE_PRIOR_MIN) * 60.0          # GSAx per 60, shrunk to 0
        out[f"{side}_gsax60"] = gs
    return out


def current_values(sport: str, games: pd.DataFrame, pg: pd.DataFrame | None = None, asof: str | None = None,
                   coef: dict | None = None) -> dict:
    """{player_id: {name, team_id, minutes, value_pts}} as of the latest box score; value_pts = estimated margin
    points (NHL: goals) the team loses if the player sits and an average replacement plays his minutes."""
    if pg is None:
        pg = load_pg(sport)
    hl, pmin = HALF_LIFE[sport], PRIOR_MIN[sport]
    dmap = dict(zip(games.game_id, games.date))
    pg = pg[pg.game_id.isin(dmap)].copy()
    pg["date"] = pg.game_id.map(dmap)
    if asof:
        pg = pg[pg.date < asof]
    pg = pg[(pg.dnp.fillna(0) == 0) & (pg.minutes.fillna(0) > 0)]
    if pg.empty:
        return {}
    last = _day(pg.date.max())
    w = 0.5 ** ((last - pg.date.map(_day)) / hl)
    pg = pg.assign(w=w, wm=w * pg.minutes, wg=w * pg.gmsc.fillna(0), wp=w * pg.pm.fillna(0), wn=w)
    lgm = (pg.gmsc.fillna(0).sum() / pg.minutes.sum(), pg.pm.fillna(0).sum() / pg.minutes.sum())
    agg = pg.groupby("player_id").agg(m=("wm", "sum"), g=("wg", "sum"), p=("wp", "sum"), n=("wn", "sum"),
                                     name=("name", "last"), team_id=("team_id", "last"), goalie=("goalie", "max"),
                                     last=("date", "max"))
    c = coef or {"gmsc": 1.0, "pm": 0.0}
    out = {}
    for pid, r in agg.iterrows():
        mins = r.m / max(r.n, 1e-9)
        g = (r.g + lgm[0] * pmin) / (r.m + pmin) - lgm[0]
        p = (r.p + lgm[1] * pmin) / (r.m + pmin) - lgm[1]
        val = (c.get("gmsc", 0) * g + c.get("pm", 0) * p) * mins
        out[str(pid)] = {"name": r["name"], "team_id": str(r.team_id), "minutes": round(float(mins), 1),
                         "value_pts": round(float(val), 2), "last_game": r["last"], "goalie": int(r.goalie or 0)}
    return out


def write_value_table(tables: dict, meta: dict):
    VALUE_FILE.parent.mkdir(exist_ok=True)
    VALUE_FILE.write_text(json.dumps({"meta": meta, "sports": tables}, indent=0) + "\n")


def read_value_table() -> dict:
    try:
        return json.loads(VALUE_FILE.read_text())
    except Exception:
        return {}


def goalie_gsax(games: pd.DataFrame, pg: pd.DataFrame | None = None, asof: str | None = None) -> dict:
    """NHL goalies: recency-weighted GSAx/60 shrunk toward 0 (GOALIE_PRIOR_MIN minutes of average play).
    GSAx per game = opponent xG x (minutes / 60) - goals allowed. Keyed by lower-case name."""
    if pg is None:
        pg = load_pg("nhl")
    need = ["game_id", "date", "home_id", "away_id", "home_xg", "away_xg"]
    if not set(need) <= set(games.columns):
        return {}
    g = games[games.completed][need].dropna(subset=["home_xg", "away_xg"])
    if asof:
        g = g[g.date < asof]
    x = pg[(pg.goalie.fillna(0) == 1) & (pg.minutes.fillna(0) > 0)].merge(g, on="game_id")
    if x.empty:
        return {}
    opp_xg = np.where(x.team_id.astype(str) == x.home_id.astype(str), x.away_xg, x.home_xg)
    x = x.assign(gsax=opp_xg * np.minimum(x.minutes, 60) / 60 - (x.sa.fillna(0) - x.saves.fillna(0)))
    last = _day(x.date.max())
    w = 0.5 ** ((last - x.date.map(_day)) / HALF_LIFE["nhl"])
    x = x.assign(wm=w * x.minutes, wg=w * x.gsax)
    out = {}
    for pid, r in x.sort_values("date").groupby("player_id"):
        out[str(r.name.iloc[-1]).lower()] = {"gsax60": float(r.wg.sum() / (r.wm.sum() + GOALIE_PRIOR_MIN) * 60),
                                             "team_id": str(r.team_id.iloc[-1]), "last_game": r.date.iloc[-1],
                                             "starts": int(len(r)), "player_id": str(pid)}
    return out
