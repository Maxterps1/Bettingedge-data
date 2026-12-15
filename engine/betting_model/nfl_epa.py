"""NFL team ratings from EPA/play (added 2026-12-15, model upgrade #1).

Source: nflverse public play-by-play (github.com/nflverse/nflverse-data releases, CC-BY 4.0, free, no login),
cached in data_cache/nflverse/pbp_<season>.csv.gz (re-downloaded at most every 12 h for the current season).
Per team-game: offensive EPA/play and defensive EPA/play allowed (pass + run plays, win prob 5-95% to drop garbage
time). walk_forward() gives each game the recency-weighted ratings from earlier games only (prior season carried over
at CARRY), so the feature is point-in-time.
"""
from __future__ import annotations

import datetime as dt
import logging
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CACHE

log = logging.getLogger("nfl_epa")
DIR = CACHE / "nflverse"
URL = "https://github.com/nflverse/nflverse-data/releases/download/pbp/play_by_play_{y}.csv.gz"
TO_ESPN = {"LA": "LAR", "WAS": "WSH", "LV": "LV", "JAX": "JAX"}
HALF_LIFE_GAMES = 8.0
CARRY = 0.5
PRIOR_GAMES = 3.0
COLS = ["game_id", "season", "week", "game_date", "home_team", "away_team", "posteam", "defteam", "epa", "play_type", "wp"]


def _download(year: int, max_age_h: float) -> Path | None:
    p = DIR / f"pbp_{year}.csv.gz"
    if p.exists() and (time.time() - p.stat().st_mtime) < max_age_h * 3600:
        return p
    try:
        import requests
        r = requests.get(URL.format(y=year), timeout=120)
        if r.status_code == 200 and len(r.content) > 1000:
            DIR.mkdir(parents=True, exist_ok=True)
            p.write_bytes(r.content)
    except Exception as e:
        log.warning("nflverse pbp %s download failed: %r", year, e)
    return p if p.exists() else None


def team_games(years=(2024, 2025, 2026), current: int = 2026) -> pd.DataFrame:
    out = []
    for y in years:
        p = _download(y, 12 if y == current else 24 * 365)
        if p is None:
            continue
        c = DIR / f"team_game_epa_{y}.csv"
        if c.exists() and c.stat().st_mtime >= p.stat().st_mtime:
            out.append(pd.read_csv(c, dtype={"game_id": str}))
            continue
        d = pd.read_csv(p, usecols=COLS, low_memory=False)
        d = d[d.play_type.isin(["pass", "run"]) & d.epa.notna() & d.wp.between(0.05, 0.95)]
        off = d.groupby(["game_id", "game_date", "home_team", "away_team", "posteam"]).agg(off_epa=("epa", "mean"),
                                                                                         plays=("epa", "size")).reset_index()
        off["season"] = y
        off.to_csv(c, index=False)
        out.append(off)
    if not out:
        return pd.DataFrame()
    t = pd.concat(out, ignore_index=True)
    for c in ("home_team", "away_team", "posteam"):
        t[c] = t[c].map(lambda x: TO_ESPN.get(x, x))
    return t


def walk_forward(tg: pd.DataFrame) -> pd.DataFrame:
    """Per nflverse game: pre-game home/away net EPA/play rating (offense minus defense allowed)."""
    tg = tg.sort_values("game_date")
    state = {}   # team -> [w_sum, off_sum, def_sum, season]
    rows = []
    for gid, grp in tg.groupby("game_id", sort=False):
        r0 = grp.iloc[0]
        season = r0.season
        rec = {"nfl_game_id": gid, "game_date": r0.game_date, "home_team": r0.home_team, "away_team": r0.away_team}
        for side, team in (("home", r0.home_team), ("away", r0.away_team)):
            s = state.get(team)
            if s is not None and s[3] != season:     # new season: regress toward 0
                s = [s[0] * 0 + PRIOR_GAMES * CARRY, s[1] / max(s[0], 1e-9) * PRIOR_GAMES * CARRY,
                     s[2] / max(s[0], 1e-9) * PRIOR_GAMES * CARRY, season]
                state[team] = s
            if s is None:
                rec[f"{side}_off"], rec[f"{side}_def"], rec[f"{side}_n"] = 0.0, 0.0, 0.0
            else:
                w = s[0] + PRIOR_GAMES
                rec[f"{side}_off"], rec[f"{side}_def"], rec[f"{side}_n"] = s[1] / w, s[2] / w, s[0]
        rows.append(rec)
        dec = 0.5 ** (1 / HALF_LIFE_GAMES)
        teams = {r.posteam: r.off_epa for r in grp.itertuples()}
        if len(teams) != 2:
            continue
        for team, opp in ((r0.home_team, r0.away_team), (r0.away_team, r0.home_team)):
            s = state.get(team) or [0.0, 0.0, 0.0, season]
            s = [s[0] * dec + 1, s[1] * dec + teams.get(team, 0.0), s[2] * dec + teams.get(opp, 0.0), season]
            state[team] = s
    f = pd.DataFrame(rows)
    if not f.empty:
        f["epa_net_home"] = (f.home_off - f.home_def) - (f.away_off - f.away_def)
    return f


def attach(games: pd.DataFrame, wf: pd.DataFrame) -> pd.DataFrame:
    """Join on ESPN abbreviations and date (nflverse dates are Eastern; allow +-1 day)."""
    if wf.empty:
        return games.assign(epa_net_home=np.nan)
    key = {}
    for r in wf.itertuples():
        d = dt.date.fromisoformat(str(r.game_date)[:10])
        for k in (-1, 0, 1):
            key[(str(r.home_team), str(r.away_team), (d + dt.timedelta(days=k)).isoformat())] = r.epa_net_home
    g = games.copy()
    g["epa_net_home"] = [key.get((str(h), str(a), str(d))) for h, a, d in zip(g.home_abbr, g.away_abbr, g.date)]
    g["epa_net_home"] = pd.to_numeric(g["epa_net_home"], errors="coerce")
    return g
