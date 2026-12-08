"""stats.nba.com (the league's own stats site, the data behind nba.com/stats and the nba_api library).

Used: `leaguegamelog` (team box score lines for every game of a season, one request per season). From it we build
point-in-time (earlier games only) pace and offensive/defensive efficiency per team:
  possessions = FGA - OREB + TOV + 0.44 * FTA   (averaged over both teams in the game)
  ORtg = points per 100 possessions, DRtg = points allowed per 100, pace = possessions per game
All requests need the full parameter list (stats.nba.com silently hangs on partial queries) and the nba.com
Referer/Origin headers that its own pages send; no key or login. Personal, non-commercial use only (NBA.com terms).
"""
from __future__ import annotations

import time
from collections import defaultdict

import numpy as np
import pandas as pd

from .fetch import get_json

BASE = "https://stats.nba.com/stats/"
HEADERS = {"User-Agent": "Mozilla/5.0 (personal research model; contact: none)", "Referer": "https://www.nba.com/",
           "Origin": "https://www.nba.com", "Accept": "application/json"}
SRC = "stats.nba.com"
# ESPN abbreviations that differ from NBA.com's
ESPN_TO_NBA = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHX": "PHX"}


def _get(endpoint: str, params: dict, max_age_s: float | None, ns: str):
    import requests
    from .fetch import FAILURES, SUCCESSES, _cache_path
    import gzip
    import json
    url = BASE + endpoint + "?" + "&".join(f"{k}={v}" for k, v in params.items())
    p = _cache_path(url, ns)
    if p.exists() and (max_age_s is None or time.time() - p.stat().st_mtime < max_age_s):
        with gzip.open(p, "rt") as f:
            return json.load(f)
    err = None
    from .fetch import _HOST_NOTED, host_down, note_host
    for attempt in range(3):
        if host_down(url):     # stats.nba.com timed out repeatedly in this run: use the cached copy straight away
            err = "skipped: stats.nba.com did not answer earlier in this run"
            break
        try:
            r = requests.get(url, headers=HEADERS, timeout=25)
            note_host(url, False)
            if r.status_code == 200 and r.text.lstrip().startswith("{"):
                data = r.json()
                with gzip.open(p, "wt") as f:
                    json.dump(data, f)
                SUCCESSES[SRC] = SUCCESSES.get(SRC, 0) + 1
                return data
            err = f"HTTP {r.status_code}"
        except Exception as e:
            err = repr(e)[:80]
            note_host(url, True)
        time.sleep(2 * (attempt + 1))
    if not err.startswith("skipped:") or "nba_stats" not in _HOST_NOTED:
        _HOST_NOTED.add("nba_stats")
        FAILURES.append({"source": SRC, "url": url, "error": err})
    if p.exists():
        with gzip.open(p, "rt") as f:
            return json.load(f)
    return None


def team_game_log(season: str, current: bool = False) -> pd.DataFrame:
    """One row per team per game. season like '2026-27'."""
    params = {"Counter": 0, "Direction": "ASC", "LeagueID": "00", "PlayerOrTeam": "T", "Season": season,
              "SeasonType": "Regular%20Season", "Sorter": "DATE", "DateFrom": "", "DateTo": ""}
    j = _get("leaguegamelog", params, 3 * 3600 if current else None, "nba_stats")
    if not j:
        return pd.DataFrame()
    rs = j["resultSets"][0]
    df = pd.DataFrame(rs["rowSet"], columns=rs["headers"])
    df["date"] = df.GAME_DATE.str[:10]
    df["home"] = ~df.MATCHUP.str.contains("@")
    return df


def possessions_table(log: pd.DataFrame) -> pd.DataFrame:
    """Per game: home/away abbr, date, possessions (two-team average), points."""
    if log.empty:
        return log
    log = log.copy()
    log["poss_raw"] = log.FGA - log.OREB + log.TOV + 0.44 * log.FTA
    g = log.groupby("GAME_ID")
    rows = []
    for gid, d in g:
        if len(d) != 2:
            continue
        h, a = d[d.home], d[~d.home]
        if len(h) != 1 or len(a) != 1:
            h, a = d.iloc[[0]], d.iloc[[1]]   # neutral site: orientation fixed later by abbr matching
        poss = float(d.poss_raw.mean())
        mins = float(d.MIN.max())
        rows.append({"nba_game_id": gid, "date": h.date.iloc[0], "home_abbr": h.TEAM_ABBREVIATION.iloc[0],
                     "away_abbr": a.TEAM_ABBREVIATION.iloc[0], "home_pts": int(h.PTS.iloc[0]),
                     "away_pts": int(a.PTS.iloc[0]), "poss": poss, "poss48": poss * 240 / max(mins, 240)})
    return pd.DataFrame(rows).sort_values("date")


def point_in_time(pt: pd.DataFrame, half_life_games: float = 20.0, prior_games: float = 8.0,
                  future: list | None = None) -> pd.DataFrame:
    """For each game, each team's recency-weighted pace / ORtg / DRtg from EARLIER dates only, shrunk to league."""
    f = 0.5 ** (1 / half_life_games)
    st = defaultdict(lambda: {"w": 0.0, "poss": 0.0, "pf": 0.0, "pa": 0.0, "pace": 0.0})
    lg = {"poss": 0.0, "pts": 0.0, "pace": 0.0, "n": 0.0}
    out = []

    def rate(gid, d, home, away):
        l_pace = lg["pace"] / lg["n"] if lg["n"] else 99.0
        l_eff = 100 * lg["pts"] / lg["poss"] if lg["poss"] else 114.0
        rec = {"nba_game_id": gid, "date": d, "home_abbr": home, "away_abbr": away}
        for side, ab in (("home", home), ("away", away)):
            s = st[ab]
            k = prior_games
            rec[f"{side}_n"] = s["w"]
            rec[f"{side}_pace"] = (s["pace"] + k * l_pace) / (s["w"] + k)
            rec[f"{side}_ortg"] = 100 * (s["pf"] + k * l_eff / 100 * l_pace) / (s["poss"] + k * l_pace)
            rec[f"{side}_drtg"] = 100 * (s["pa"] + k * l_eff / 100 * l_pace) / (s["poss"] + k * l_pace)
        rec["lg_pace"], rec["lg_eff"] = l_pace, l_eff
        return rec

    for d, day in pt.groupby("date", sort=True):
        for r in day.itertuples(index=False):
            out.append(rate(r.nba_game_id, d, r.home_abbr, r.away_abbr))
        for r in day.itertuples(index=False):
            for ab, pf, pa in ((r.home_abbr, r.home_pts, r.away_pts), (r.away_abbr, r.away_pts, r.home_pts)):
                s = st[ab]
                for kk in s:
                    s[kk] *= f
                s["w"] += 1
                s["poss"] += r.poss
                s["pace"] += r.poss48
                s["pf"] += pf
                s["pa"] += pa
            lg["poss"] += 2 * r.poss
            lg["pts"] += r.home_pts + r.away_pts
            lg["pace"] += r.poss48
            lg["n"] += 1
    last = pt.date.max() if len(pt) else ""
    for d, home, away in (future or []):   # games not played yet: ratings after every completed game
        if d > last:
            out.append(rate("", d, home, away))
    o = pd.DataFrame(out)
    if o.empty:
        return o
    pace = o.home_pace + o.away_pace - o.lg_pace            # additive pace model
    eff_h = o.home_ortg + o.away_drtg - o.lg_eff
    eff_a = o.away_ortg + o.home_drtg - o.lg_eff
    o["stats_total"] = pace * (eff_h + eff_a) / 100
    o["stats_margin"] = pace * (eff_h - eff_a) / 100       # no home edge; the backtest fits one
    o["stats_pace"] = pace
    return o


def features_for(games: pd.DataFrame, seasons=("2024-25", "2025-26", "2026-27"), current: str = "2026-27") -> pd.DataFrame:
    """ESPN game_id -> stats_total, stats_margin, stats_pace (point-in-time). Seasons are reset each year."""
    parts = []
    g0 = games[~games.completed] if "completed" in games else games.iloc[0:0]
    fut = [(r.date, ESPN_TO_NBA.get(r.home_abbr, r.home_abbr), ESPN_TO_NBA.get(r.away_abbr, r.away_abbr))
           for r in g0.itertuples(index=False)]
    for s in seasons:
        log = team_game_log(s, current=(s == current))
        if log.empty:
            continue
        parts.append(point_in_time(possessions_table(log), future=fut if s == current else None))
        time.sleep(1.0)
    if not parts:
        return pd.DataFrame(columns=["game_id"])
    f = pd.concat(parts, ignore_index=True)
    g = games[["game_id", "date", "home_abbr", "away_abbr"]].copy()
    g["h"] = g.home_abbr.map(lambda x: ESPN_TO_NBA.get(x, x))
    g["a"] = g.away_abbr.map(lambda x: ESPN_TO_NBA.get(x, x))
    m = g.merge(f, left_on=["date", "h", "a"], right_on=["date", "home_abbr", "away_abbr"], how="inner",
                suffixes=("", "_s"))
    # stats.nba.com dates are US Eastern; ESPN `date` is Pacific: late games can differ by a day, try +-1
    left = g[~g.game_id.isin(m.game_id)]
    if len(left):
        f2 = f.copy()
        f2["date"] = (pd.to_datetime(f2.date) + pd.Timedelta(days=-1)).dt.strftime("%Y-%m-%d")
        m2 = left.merge(f2, left_on=["date", "h", "a"], right_on=["date", "home_abbr", "away_abbr"], how="inner",
                        suffixes=("", "_s"))
        m = pd.concat([m, m2], ignore_index=True)
    m = m[["game_id", "stats_total", "stats_margin", "stats_pace", "home_n", "away_n"]].drop_duplicates("game_id")
    few = (m.home_n < 5) | (m.away_n < 5)          # too early in the season: leave blank, the model ignores it
    m.loc[few, ["stats_total", "stats_margin", "stats_pace"]] = np.nan
    return m
