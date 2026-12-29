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

import datetime as dt
import json
import sqlite3

import requests

from .config import CACHE, ROOT

BASE = "https://stats.nba.com/stats/"
HEADERS = {"User-Agent": "Mozilla/5.0 (personal research model; contact: none)", "Referer": "https://www.nba.com/",
           "Origin": "https://www.nba.com", "Accept": "application/json"}
SRC = "stats.nba.com"
# ESPN abbreviations that differ from NBA.com's
ESPN_TO_NBA = {"GS": "GSW", "NY": "NYK", "NO": "NOP", "SA": "SAS", "UTAH": "UTA", "WSH": "WAS", "PHX": "PHX"}


LAST_FETCH: dict = {}   # season -> {"fresh": bool, "cached_at": epoch|None, "error": str|None}
FALLBACK_INFO: dict = {}  # written to data_cache/nba_stats_fallback.json for health.json


def _get(endpoint: str, params: dict, max_age_s: float | None, ns: str, season: str = ""):
    import requests
    from .fetch import FAILURES, SUCCESSES, _cache_path
    import gzip
    url = BASE + endpoint + "?" + "&".join(f"{k}={v}" for k, v in params.items())
    p = _cache_path(url, ns)
    if p.exists() and (max_age_s is None or time.time() - p.stat().st_mtime < max_age_s):
        LAST_FETCH[season] = {"fresh": True, "cached_at": p.stat().st_mtime, "error": None}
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
                LAST_FETCH[season] = {"fresh": True, "cached_at": time.time(), "error": None}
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
        LAST_FETCH[season] = {"fresh": False, "cached_at": p.stat().st_mtime, "error": err}
        with gzip.open(p, "rt") as f:
            return json.load(f)
    LAST_FETCH[season] = {"fresh": False, "cached_at": None, "error": err}
    return None


def team_game_log(season: str, current: bool = False) -> pd.DataFrame:
    """One row per team per game. season like '2026-27'."""
    params = {"Counter": 0, "Direction": "ASC", "LeagueID": "00", "PlayerOrTeam": "T", "Season": season,
              "SeasonType": "Regular%20Season", "Sorter": "DATE", "DateFrom": "", "DateTo": ""}
    j = _get("leaguegamelog", params, 3 * 3600 if current else None, "nba_stats", season)
    info = LAST_FETCH.get(season, {})
    if current and not info.get("fresh", False):
        # stats.nba.com did not answer: rebuild the current season from ESPN box scores (fresh every run)
        try:
            espn = espn_team_game_log(season)
        except Exception:
            espn = pd.DataFrame()
        cached_latest = None
        if j:
            try:
                cached_latest = max(r[j["resultSets"][0]["headers"].index("GAME_DATE")][:10] for r in j["resultSets"][0]["rowSet"])
            except Exception:
                cached_latest = None
        if not espn.empty and (cached_latest is None or str(espn.date.max()) >= str(cached_latest)):
            FALLBACK_INFO.clear()
            FALLBACK_INFO.update({"active": True, "season": season, "games": int(espn.GAME_ID.nunique()),
                                  "latest_game": str(espn.date.max()), "teams": int(espn.TEAM_ABBREVIATION.nunique()),
                                  "built_at": time.time(), "stats_nba_error": info.get("error"),
                                  "stats_nba_cached_latest": cached_latest})
            _write_fallback_state(dict(FALLBACK_INFO))
            return espn
        FALLBACK_INFO.clear()
        FALLBACK_INFO.update({"active": False, "season": season, "built_at": time.time(),
                              "stats_nba_error": info.get("error"), "espn_failed": True})
        _write_fallback_state(dict(FALLBACK_INFO))
    elif current:
        FALLBACK_INFO.clear()
        FALLBACK_INFO.update({"active": False, "season": season, "built_at": time.time()})
        _write_fallback_state(dict(FALLBACK_INFO))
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


# ---------------------------------------------------------------------------------------------------------------
# ESPN box-score fallback (added 2026-12-21). stats.nba.com has timed out from cloud servers since Dec 15, 2026, so the
# current-season log was frozen at the last saved copy. When stats.nba.com does not answer with fresh data, the same
# team-game rows (FGA, OREB, TOV, FTA, PTS, MIN, date, home/away) are rebuilt from ESPN's public scoreboard (completed
# regular-season games, one request per date) and game summaries (team box score, one request per game, stored in
# data_cache/espn_nba_team_box.sqlite so each finished game is downloaded only once). Same possession formula after.
# ---------------------------------------------------------------------------------------------------------------
ESPN_SB = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/scoreboard?dates={d}"
ESPN_SUMMARY = "https://site.api.espn.com/apis/site/v2/sports/basketball/nba/summary?event={gid}"
ESPN_UA = {"User-Agent": "Mozilla/5.0 (personal research model; contact: none)", "Accept": "application/json"}
ESPN_SRC = "ESPN NBA box scores (stats.nba.com fallback)"
ESPN_DB = CACHE / "espn_nba_team_box.sqlite"
FALLBACK_STATE = CACHE / "nba_stats_fallback.json"
ESPN_PAUSE_S = 0.15


def _espn_db() -> sqlite3.Connection:
    CACHE.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(ESPN_DB)
    con.execute("""CREATE TABLE IF NOT EXISTS team_box (game_id TEXT, season TEXT, date TEXT, team TEXT, opp TEXT,
        home INTEGER, mins REAL, fga REAL, oreb REAL, tov REAL, fta REAL, pts REAL, PRIMARY KEY (game_id, team))""")
    con.execute("CREATE TABLE IF NOT EXISTS sb_days (date TEXT PRIMARY KEY, fetched_at REAL, final INTEGER, games TEXT)")
    return con


def _espn_get(url: str, timeout: int = 20):
    from .fetch import FAILURES, SUCCESSES, host_down, note_host
    if host_down(url):
        return None
    for attempt in range(2):
        try:
            r = requests.get(url, headers=ESPN_UA, timeout=timeout)
            note_host(url, False)
            if r.status_code == 200:
                SUCCESSES[ESPN_SRC] = SUCCESSES.get(ESPN_SRC, 0) + 1
                return r.json()
            if r.status_code in (401, 403, 404):
                break
        except Exception as e:
            note_host(url, True)
            err = repr(e)[:80]
        time.sleep(1.0 + attempt)
    FAILURES.append({"source": ESPN_SRC, "url": url, "error": locals().get("err", "HTTP error")})
    return None


def _pair_att(s) -> float:
    try:
        return float(str(s).split("-")[1])
    except Exception:
        return float("nan")


def parse_espn_team_box(summary: dict, game_id: str, season: str, date_et: str, period: int) -> list[tuple]:
    """Two team_box rows from an ESPN game summary (regular season). Empty if the box score is incomplete."""
    teams = (summary.get("boxscore") or {}).get("teams") or []
    if len(teams) != 2:
        return []
    mins_team = 240.0 + 25.0 * max(int(period or 4) - 4, 0)
    rows = []
    for t in teams:
        st = {x.get("name"): x.get("displayValue") for x in t.get("statistics") or []}
        try:
            fga = _pair_att(st["fieldGoalsMade-fieldGoalsAttempted"])
            fta = _pair_att(st["freeThrowsMade-freeThrowsAttempted"])
            oreb = float(st["offensiveRebounds"])
            tov = float(st.get("totalTurnovers", st.get("turnovers")))   # ESPN totalTurnovers == NBA.com TOV
        except (KeyError, TypeError, ValueError):
            return []
        ab = (t.get("team") or {}).get("abbreviation") or ""
        rows.append([game_id, season, date_et, ESPN_TO_NBA.get(ab, ab), None, 1 if t.get("homeAway") == "home" else 0,
                     mins_team, fga, oreb, tov, fta, None])
    if len({r[5] for r in rows}) != 2:
        return []
    for r in rows:
        r[4] = next(o[3] for o in rows if o is not r)
    return [tuple(r) for r in rows]


def _season_start(season: str) -> dt.date:
    return dt.date(int(season[:4]), 10, 1)


def espn_team_game_log(season: str, today: dt.date | None = None, max_summary_fetches: int = 1500) -> pd.DataFrame:
    """Team-game log for a season in the stats.nba.com leaguegamelog shape, built from ESPN. Regular season only."""
    from zoneinfo import ZoneInfo
    today = today or dt.datetime.now(ZoneInfo("America/Los_Angeles")).date()
    con = _espn_db()
    days = {r[0]: (r[1], r[2], json.loads(r[3] or "[]")) for r in con.execute("SELECT date, fetched_at, final, games FROM sb_days")}
    wanted = []   # (game_id, date_et, period, scores{abbr: pts})
    d = _season_start(season)
    end = today + dt.timedelta(days=1)    # late Pacific games are on the next Eastern date
    while d <= end:
        ds = d.isoformat()
        cached = days.get(ds)
        # a past date whose games were all final never changes: reuse the stored list
        if cached and cached[1] and d < today - dt.timedelta(days=1):
            games = cached[2]
        else:
            j = _espn_get(ESPN_SB.format(d=d.strftime("%Y%m%d")))
            if j is None:
                games = cached[2] if cached else []
            else:
                games, all_final = [], True
                for e in j.get("events", []) or []:
                    if (e.get("season") or {}).get("type") != 2:
                        continue
                    c = (e.get("competitions") or [{}])[0]
                    done = bool(((e.get("status") or {}).get("type") or {}).get("completed"))
                    all_final = all_final and done
                    if not done:
                        continue
                    det = dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00")).astimezone(
                        ZoneInfo("America/New_York")).date().isoformat()
                    scores = {}
                    for t in c.get("competitors", []):
                        ab = (t.get("team") or {}).get("abbreviation") or ""
                        try:
                            scores[ESPN_TO_NBA.get(ab, ab)] = float(t.get("score"))
                        except (TypeError, ValueError):
                            pass
                    games.append({"id": str(e["id"]), "date": det, "period": (e.get("status") or {}).get("period") or 4,
                                  "scores": scores})
                con.execute("INSERT OR REPLACE INTO sb_days VALUES (?,?,?,?)",
                            (ds, time.time(), 1 if (all_final and d < today - dt.timedelta(days=1)) else 0,
                             json.dumps(games)))
                time.sleep(ESPN_PAUSE_S)
        wanted.extend(games)
        d += dt.timedelta(days=1)
    con.commit()
    have = {r[0] for r in con.execute("SELECT DISTINCT game_id FROM team_box WHERE season=?", (season,))}
    todo = {g["id"]: g for g in wanted if g["id"] not in have}
    fetched = 0
    for gid, g in sorted(todo.items(), key=lambda kv: kv[1]["date"]):
        if fetched >= max_summary_fetches:
            break
        s = _espn_get(ESPN_SUMMARY.format(gid=gid))
        fetched += 1
        time.sleep(ESPN_PAUSE_S)
        if not s:
            continue
        rows = parse_espn_team_box(s, gid, season, g["date"], g.get("period") or 4)
        for r in rows:
            pts = (g.get("scores") or {}).get(r[3])
            con.execute("INSERT OR REPLACE INTO team_box VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", r[:11] + (pts,))
    con.commit()
    df = pd.read_sql("SELECT * FROM team_box WHERE season=?", con, params=[season])
    con.close()
    ids = {g["id"] for g in wanted}
    df = df[df.game_id.isin(ids) & df.pts.notna() & df.fga.notna()]
    if df.empty:
        return pd.DataFrame()
    out = pd.DataFrame({"GAME_ID": "espn" + df.game_id.astype(str), "TEAM_ABBREVIATION": df.team, "GAME_DATE": df.date,
                        "MATCHUP": np.where(df.home == 1, df.team + " vs. " + df.opp, df.team + " @ " + df.opp),
                        "MIN": df.mins, "FGA": df.fga, "OREB": df.oreb, "TOV": df.tov, "FTA": df.fta, "PTS": df.pts})
    out["date"] = out.GAME_DATE
    out["home"] = out.MATCHUP.str.contains(" vs. ")
    return out.sort_values(["date", "GAME_ID"]).reset_index(drop=True)


def _write_fallback_state(info: dict) -> None:
    try:
        CACHE.mkdir(parents=True, exist_ok=True)
        FALLBACK_STATE.write_text(json.dumps(info, indent=1))
    except Exception:
        pass


def fallback_state() -> dict:
    try:
        return json.loads(FALLBACK_STATE.read_text())
    except Exception:
        return {}


def current_team_ratings(log: pd.DataFrame) -> pd.DataFrame:
    """Season-to-date per team (unweighted): games, pace, ORtg, DRtg, net rating. For checks and reports."""
    pt = possessions_table(log)
    if pt.empty:
        return pt
    rows = []
    for r in pt.itertuples(index=False):
        rows.append({"team": r.home_abbr, "poss": r.poss, "pace": r.poss48, "pf": r.home_pts, "pa": r.away_pts})
        rows.append({"team": r.away_abbr, "poss": r.poss, "pace": r.poss48, "pf": r.away_pts, "pa": r.home_pts})
    t = pd.DataFrame(rows).groupby("team").agg(games=("poss", "size"), poss=("poss", "sum"), pace=("pace", "mean"),
                                              pf=("pf", "sum"), pa=("pa", "sum"))
    t["ortg"] = 100 * t.pf / t.poss
    t["drtg"] = 100 * t.pa / t.poss
    t["net"] = t.ortg - t.drtg
    return t.drop(columns=["poss", "pf", "pa"]).round(2).sort_values("net", ascending=False)


# One load per daily run, shared by the daily run and its child processes.
from .run_cache import shared as _shared_run
features_for = _shared_run(features_for)
