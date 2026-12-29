"""Player box scores from ESPN's public game summary JSON (no login), stored compactly in sqlite.

One row per player per completed game: minutes (or NHL time on ice), a box-score "game score", plus-minus and, for
NHL goalies, shots against / saves. Used by injuries.py to value players and to infer who was missing from a game.

Cache: data_cache/boxscores.sqlite (table pg = player-games, table fetched = which games were downloaded).
"""
from __future__ import annotations

import logging
import sqlite3
from concurrent.futures import ThreadPoolExecutor

import pandas as pd
import requests

from .config import CACHE, SPORTS

log = logging.getLogger("players")
ESPN = "https://site.api.espn.com/apis/site/v2/sports"
DB = CACHE / "boxscores.sqlite"
COLS = ["sport", "game_id", "team_id", "player_id", "name", "pos", "starter", "dnp", "minutes", "gmsc", "pm",
        "sa", "saves", "goalie", "pts", "reb", "ast", "fg3", "goals", "assists", "sog"]
STAT_COLS = ["pts", "reb", "ast", "fg3", "goals", "assists", "sog"]


def connect() -> sqlite3.Connection:
    CACHE.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(DB, check_same_thread=False)
    con.execute("""CREATE TABLE IF NOT EXISTS pg (sport TEXT, game_id TEXT, team_id TEXT, player_id TEXT, name TEXT,
        pos TEXT, starter INTEGER, dnp INTEGER, minutes REAL, gmsc REAL, pm REAL, sa REAL, saves REAL, goalie INTEGER,
        PRIMARY KEY (sport, game_id, player_id))""")
    have = {r[1] for r in con.execute("PRAGMA table_info(pg)")}
    for c in STAT_COLS:
        if c not in have:
            con.execute(f"ALTER TABLE pg ADD COLUMN {c} REAL")
    fh = {r[1] for r in con.execute("PRAGMA table_info(fetched)")}
    if fh and "v" not in fh:
        con.execute("ALTER TABLE fetched ADD COLUMN v INTEGER DEFAULT 1")
    con.execute("CREATE TABLE IF NOT EXISTS fetched (sport TEXT, game_id TEXT, ok INTEGER, v INTEGER DEFAULT 2, "
                "PRIMARY KEY (sport, game_id))")
    return con


def _f(x) -> float:
    try:
        return float(x)
    except (TypeError, ValueError):
        return 0.0


def _mmss(s) -> float:
    try:
        m, sec = str(s).split(":")
        return int(m) + int(sec) / 60
    except Exception:
        return 0.0


def _pair(s) -> tuple[float, float]:
    try:
        a, b = str(s).split("-")
        return float(a), float(b)
    except Exception:
        return 0.0, 0.0


def basketball_gmsc(st: dict) -> float:
    """Hollinger game score from one box-score line."""
    fgm, fga = _pair(st.get("fieldGoalsMade-fieldGoalsAttempted"))
    ftm, fta = _pair(st.get("freeThrowsMade-freeThrowsAttempted"))
    return (_f(st.get("points")) + 0.4 * fgm - 0.7 * fga - 0.4 * (fta - ftm) + 0.7 * _f(st.get("offensiveRebounds"))
            + 0.3 * _f(st.get("defensiveRebounds")) + _f(st.get("steals")) + 0.7 * _f(st.get("assists"))
            + 0.7 * _f(st.get("blocks")) - 0.4 * _f(st.get("fouls")) - _f(st.get("turnovers")))


def hockey_gmsc(st: dict) -> float:
    """Simplified skater game score (after Luszczyszyn): goals, assists, shots, blocks, takeaways, +/-, penalties."""
    return (0.75 * _f(st.get("goals")) + 0.6 * _f(st.get("assists")) + 0.075 * _f(st.get("shotsTotal"))
            + 0.05 * _f(st.get("blockedShots")) + 0.05 * _f(st.get("takeaways")) - 0.05 * _f(st.get("giveaways"))
            + 0.15 * _f(st.get("plusMinus")) - 0.15 * _f(st.get("penalties")))


def parse_box(sport: str, game_id: str, j: dict) -> list[tuple]:
    rows = []
    for team in (j.get("boxscore") or {}).get("players", []) or []:
        tid = str(team.get("team", {}).get("id"))
        for grp in team.get("statistics", []):
            keys = grp.get("keys") or []
            gname = grp.get("name") or ""
            for a in grp.get("athletes", []):
                ath = a.get("athlete", {})
                pid, name = str(ath.get("id")), ath.get("displayName") or ""
                pos = (ath.get("position") or {}).get("abbreviation") or gname[:1].upper()
                stats = a.get("stats") or []
                dnp = 1 if (a.get("didNotPlay") or not stats) else 0
                st = dict(zip(keys, stats)) if stats else {}
                if sport == "nhl":
                    goalie = 1 if gname == "goalies" else 0
                    mins = _mmss(st.get("timeOnIce"))
                    if goalie:
                        rows.append((sport, game_id, tid, pid, name, "G", 0, dnp, mins, 0.0, 0.0,
                                     _f(st.get("shotsAgainst")), _f(st.get("saves")), 1, 0, 0, 0, 0, 0, 0, 0))
                    else:
                        rows.append((sport, game_id, tid, pid, name, pos, 0, dnp, mins, hockey_gmsc(st),
                                     _f(st.get("plusMinus")), 0.0, 0.0, 0, 0, 0, 0, 0, _f(st.get("goals")),
                                     _f(st.get("assists")), _f(st.get("shotsTotal"))))
                else:
                    mins = _f(st.get("minutes"))
                    rows.append((sport, game_id, tid, pid, name, pos, 1 if a.get("starter") else 0, dnp, mins,
                                 basketball_gmsc(st) if st else 0.0, _f(st.get("plusMinus")), 0.0, 0.0, 0,
                                 _f(st.get("points")), _f(st.get("rebounds")), _f(st.get("assists")),
                                 _pair(st.get("threePointFieldGoalsMade-threePointFieldGoalsAttempted"))[0], 0, 0, 0))
    return rows


def backfill(sport: str, game_ids: list[str], workers: int = 8) -> int:
    """Download box scores for completed games not yet stored. Returns the number newly fetched."""
    con = connect()
    have = {r[0] for r in con.execute("SELECT game_id FROM fetched WHERE sport=? AND ok=1 AND v=2", (sport,))}
    todo = [str(g) for g in game_ids if str(g) not in have]
    path = SPORTS[sport].espn_path

    def one(gid):
        try:
            r = requests.get(f"{ESPN}/{path}/summary?event={gid}", timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                return gid, None
            return gid, parse_box(sport, gid, r.json())
        except Exception:
            return gid, None

    n = 0
    with ThreadPoolExecutor(workers) as ex:
        for gid, rows in ex.map(one, todo):
            if rows is None:
                continue
            con.executemany(f"INSERT OR REPLACE INTO pg ({','.join(COLS)}) VALUES ({','.join('?' * len(COLS))})", rows)
            con.execute("INSERT OR REPLACE INTO fetched (sport, game_id, ok, v) VALUES (?,?,?,2)", (sport, gid, 1 if rows else 0))
            n += 1
            if n % 200 == 0:
                con.commit()
                log.info("%s: %d/%d box scores", sport, n, len(todo))
    con.commit()
    con.close()
    return n


def load(sport: str) -> pd.DataFrame:
    con = connect()
    df = pd.read_sql("SELECT * FROM pg WHERE sport=?", con, params=[sport])
    con.close()
    return df


def _players_version():
    # Reuse player history within one daily run while the underlying box-score database is unchanged.
    out = []
    for suffix in ("", "-wal"):
        path = str(DB) + suffix
        try:
            import os
            st = os.stat(path)
            out.append((path, st.st_mtime_ns, st.st_size))
        except OSError:
            out.append((path, None, None))
    return out


from .run_cache import shared as _shared_run
load = _shared_run(load, extra=_players_version)
