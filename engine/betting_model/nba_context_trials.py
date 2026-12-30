"""Tracking-only (shadow) trials for NBA context factors (added 2026-12-29):
  1. nba_rest_shadow      - NBA rest differential (days of rest: home minus away, capped at [-3, +3])
  2. nba_altitude_shadow  - NBA home altitude (Denver Nuggets 5,280 ft = 1.0, Utah Jazz 4,226 ft = 0.5)
  3. nba_referee_shadow   - Official NBA daily referee assignments (official.nba.com/referee-assignments/)

All three are TRACKING ONLY: they never alter live projections, lines, or picks.
Referee assignments are fetched at most once per run (with 6-hour cache) and degrade gracefully on network errors.
Logged pre-game in history/nba_context_shadow.sqlite and graded against completed NBA games.
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
import time
import urllib.request
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CACHE, ROOT

REF_URL = "https://official.nba.com/referee-assignments/"
REF_CACHE = CACHE / "nba_referees_latest.json"
REF_TTL_S = 6 * 3600
DB = ROOT / "history" / "nba_context_shadow.sqlite"
SINCE = "2026-12-29"

# Altitude home-court teams (feet above sea level)
ALTITUDE_TEAMS = {
    "denver": 1.0,
    "nuggets": 1.0,
    "utah": 0.5,
    "jazz": 0.5,
}

# Small shadow-trial adjustment weights (points on home margin; tracking only, never applied to live picks)
REST_PTS_PER_DAY = 0.45
ALT_PTS_HOME = 0.80


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s or "").lower()).split())


def parse_referee_html(html: str) -> list[dict]:
    """Parse table 0 (NBA games; table 1 is G League) from official.nba.com/referee-assignments/."""
    from bs4 import BeautifulSoup
    soup = BeautifulSoup(html or "", "lxml")
    tables = soup.find_all("table")
    if not tables:
        return []
    out = []
    rows = tables[0].find_all("tr")
    for r in rows[1:]:
        cols = [td.get_text(" ", strip=True) for td in r.find_all(["th", "td"])]
        if len(cols) < 4 or "@" not in cols[0]:
            continue
        away, _, home = cols[0].partition("@")
        out.append({
            "game": cols[0].strip(),
            "away": away.strip(),
            "home": home.strip(),
            "crew_chief": cols[1].strip(),
            "referee": cols[2].strip(),
            "umpire": cols[3].strip(),
            "alternate": cols[4].strip() if len(cols) > 4 else "",
        })
    return out


def fetch_referees(allow_fetch: bool = True) -> dict:
    """Return {'updated_at', 'games': [...], 'status': 'ok'|'cached'|'error'} with 6h cache and graceful degradation."""
    now = time.time()
    cached = {}
    try:
        if REF_CACHE.exists():
            cached = json.loads(REF_CACHE.read_text())
            if cached.get("fetched_epoch") and (now - float(cached["fetched_epoch"])) < REF_TTL_S:
                return {**cached, "status": "cached"}
    except Exception:
        cached = {}
    if not allow_fetch:
        return cached or {"updated_at": None, "games": [], "status": "cached"}
    try:
        req = urllib.request.Request(
            REF_URL,
            headers={"User-Agent": "Mozilla/5.0 (X11; Linux x86_64) AppleWebKit/537.36 Chrome/120.0 Safari/537.36"},
        )
        with urllib.request.urlopen(req, timeout=12) as resp:
            html = resp.read().decode("utf-8", "replace")
        games = parse_referee_html(html)
        doc = {
            "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
            "fetched_epoch": now,
            "games": games,
            "status": "ok" if games else "empty",
        }
        try:
            REF_CACHE.parent.mkdir(parents=True, exist_ok=True)
            REF_CACHE.write_text(json.dumps(doc, indent=1) + "\n")
        except OSError:
            pass
        return doc
    except Exception as e:
        if cached.get("games"):
            return {**cached, "status": "cached_after_error", "error": type(e).__name__}
        return {"updated_at": None, "games": [], "status": "error", "error": type(e).__name__}


def _connect(db: Path = DB) -> sqlite3.Connection:
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE IF NOT EXISTS nba_ctx (
        game_id TEXT PRIMARY KEY, date TEXT, home TEXT, away TEXT,
        base_margin REAL, spread_home REAL, total_line REAL,
        rest_diff REAL, alt_flag REAL,
        crew_chief TEXT, referee TEXT, umpire TEXT,
        margin_rest REAL, margin_alt REAL,
        home_score REAL, away_score REAL, logged_at TEXT, graded_at TEXT
    )""")
    return con


def _altitude_flag(home_name: str) -> float:
    hl = str(home_name or "").lower()
    for k, v in ALTITUDE_TEAMS.items():
        if k in hl:
            return v
    return 0.0


def _match_ref(home: str, away: str, ref_games: list[dict]) -> dict | None:
    hn, an = _norm(home), _norm(away)
    for rg in ref_games:
        rh, ra = _norm(rg.get("home", "")), _norm(rg.get("away", ""))
        if (rh and (rh in hn or hn in rh)) and (ra and (ra in an or an in ra)):
            return rg
    return None


def log_nba_slate(proj: pd.DataFrame, history_df: pd.DataFrame | None = None,
                  allow_ref_fetch: bool = True, db: Path = DB) -> int:
    """Log pre-game NBA rest, altitude, and referee shadow fields (tracking only; 0 live pick impact)."""
    if proj is None or proj.empty:
        return 0
    sub = proj[proj["sport"].astype(str).str.lower() == "nba"] if "sport" in proj.columns else proj
    if sub.empty:
        return 0

    # Compute last played date per team once from history_df if provided
    last_played: dict[str, pd.Timestamp] = {}
    if history_df is not None and not history_df.empty and "completed" in history_df.columns:
        fin = history_df[history_df["completed"]].sort_values("date")
        for r in fin.itertuples():
            d = pd.Timestamp(r.date)
            last_played[str(getattr(r, "home_name", ""))] = d
            last_played[str(getattr(r, "away_name", ""))] = d

    ref_doc = fetch_referees(allow_fetch=allow_ref_fetch)
    ref_games = ref_doc.get("games") or []

    con = _connect(db)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    n = 0
    for r in sub.itertuples():
        try:
            if str(getattr(r, "start_utc", "")) and pd.Timestamp(r.start_utc) <= pd.Timestamp.now(tz="UTC"):
                continue
        except Exception:
            pass
        home, away = str(getattr(r, "home_name", "")), str(getattr(r, "away_name", ""))
        day = pd.Timestamp(str(r.date))
        hr = min((day - last_played[home]).days - 1, 5) if home in last_played else 2
        ar = min((day - last_played[away]).days - 1, 5) if away in last_played else 2
        rd = float(max(-3, min(3, hr - ar)))
        alt = _altitude_flag(home)
        base_m = float(getattr(r, "proj_margin")) if pd.notna(getattr(r, "proj_margin", None)) else None
        sp = float(getattr(r, "spread_home")) if hasattr(r, "spread_home") and pd.notna(getattr(r, "spread_home")) else None
        tot = float(getattr(r, "total")) if hasattr(r, "total") and pd.notna(getattr(r, "total")) else None
        rg = _match_ref(home, away, ref_games) or {}
        m_rest = round(base_m + REST_PTS_PER_DAY * rd, 2) if base_m is not None else None
        m_alt = round(base_m + ALT_PTS_HOME * alt, 2) if base_m is not None else None
        con.execute("""INSERT OR REPLACE INTO nba_ctx
            (game_id, date, home, away, base_margin, spread_home, total_line, rest_diff, alt_flag,
             crew_chief, referee, umpire, margin_rest, margin_alt, logged_at)
            VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
            (str(r.game_id), str(r.date), home, away, base_m, sp, tot, rd, alt,
             rg.get("crew_chief", ""), rg.get("referee", ""), rg.get("umpire", ""),
             m_rest, m_alt, now))
        n += 1
    con.commit()
    con.close()
    return n


def grade(db: Path = DB) -> dict:
    """Grade logged NBA context shadow games against completed ESPN results."""
    if not db.exists():
        return {"rest": {"games": 0}, "altitude": {"games": 0}, "referees": {"games": 0}}
    con = _connect(db)
    d = pd.read_sql("SELECT * FROM nba_ctx", con)
    ungraded = d[d.home_score.isna()]
    if not ungraded.empty:
        try:
            from .data import fetch_games
            dates = sorted(ungraded.date.dropna().unique())
            if dates:
                fg = fetch_games("nba", min(dates), max(dates))
                if not fg.empty:
                    fin = fg[fg.completed].set_index("game_id")
                    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                    for gid in ungraded.game_id:
                        if str(gid) in fin.index:
                            row = fin.loc[str(gid)]
                            hs = float(row["home_score"]) if not isinstance(row, pd.DataFrame) else float(row.iloc[0]["home_score"])
                            as_ = float(row["away_score"]) if not isinstance(row, pd.DataFrame) else float(row.iloc[0]["away_score"])
                            con.execute("UPDATE nba_ctx SET home_score=?, away_score=?, graded_at=? WHERE game_id=?",
                                        (hs, as_, now, str(gid)))
                    con.commit()
                    d = pd.read_sql("SELECT * FROM nba_ctx", con)
        except Exception:
            pass
    con.close()
    graded = d[d.home_score.notna() & d.away_score.notna()].copy()
    out = {"rest": {"games": 0}, "altitude": {"games": 0}, "referees": {"games": 0, "logged": int((d.crew_chief.fillna("") != "").sum())}}
    if graded.empty:
        return out
    act = (graded.home_score - graded.away_score).to_numpy(float)
    r_sub = graded[graded.base_margin.notna() & graded.margin_rest.notna()]
    if not r_sub.empty:
        a = (r_sub.home_score - r_sub.away_score).to_numpy(float)
        out["rest"] = {
            "games": int(len(r_sub)),
            "margin_mae_control": round(float(np.mean(np.abs(a - r_sub.base_margin))), 2),
            "margin_mae_trial": round(float(np.mean(np.abs(a - r_sub.margin_rest))), 2),
        }
    a_sub = graded[(graded.alt_flag > 0) & graded.base_margin.notna() & graded.margin_alt.notna()]
    if not a_sub.empty:
        a = (a_sub.home_score - a_sub.away_score).to_numpy(float)
        out["altitude"] = {
            "games": int(len(a_sub)),
            "margin_mae_control": round(float(np.mean(np.abs(a - a_sub.base_margin))), 2),
            "margin_mae_trial": round(float(np.mean(np.abs(a - a_sub.margin_alt))), 2),
        }
    ref_sub = graded[graded.crew_chief.fillna("") != ""]
    if not ref_sub.empty:
        out["referees"] = {
            "games": int(len(ref_sub)),
            "logged": int((d.crew_chief.fillna("") != "").sum()),
            "unique_crews": int(ref_sub.crew_chief.nunique()),
            "avg_total_points": round(float((ref_sub.home_score + ref_sub.away_score).mean()), 1),
        }
    return out


def items(db: Path = DB) -> list[dict]:
    """Return the three NBA context shadow items for trials.py."""
    g = grade(db)
    return [
        {
            "key": "nba_rest_shadow",
            "label": "NBA rest differential (days of rest; tracking only)",
            "status": "tracking only",
            "started": SINCE,
            "control": "current NBA model without explicit rest-day margin term",
            "rule": "tracking only: compare MAE/ATS after 150+ graded NBA games; never changes live picks",
            "evidence": "2026-27/multi-season backtest (1,777 games): rest diff at least +2 went 55-43 ATS (56.1%) overall, 16-16 (50.0%) in 2026-27",
            **({"live_test": g["rest"]} if g["rest"].get("games") else {}),
        },
        {
            "key": "nba_altitude_shadow",
            "label": "NBA home altitude (Denver/Utah; tracking only)",
            "status": "tracking only",
            "started": SINCE,
            "control": "current NBA model without explicit altitude bonus",
            "rule": "tracking only: compare MAE/ATS after 60+ altitude home games; never changes live picks",
            "evidence": "Backtest (57 Denver home games): 26-31 ATS (45.6%, -2.21 ATS margin); market already prices altitude, so tracking only",
            **({"live_test": g["altitude"]} if g["altitude"].get("games") else {}),
        },
        {
            "key": "nba_referee_shadow",
            "label": "NBA official referee assignments (official.nba.com; tracking only)",
            "status": "tracking only",
            "started": SINCE,
            "control": "current NBA model without referee crew adjustments",
            "rule": "tracking only: log crew chief/referee/umpire pre-game and build 150+ game sample on totals/fouls; degrades gracefully if page fails",
            "evidence": "Live public table at official.nba.com/referee-assignments/ verified; logging started Dec 29, 2026",
            **({"live_test": g["referees"]} if g["referees"].get("games") else {}),
        },
    ]
