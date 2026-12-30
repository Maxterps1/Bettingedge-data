"""Data ingestion: ESPN public scoreboard/summary JSON, ESPN injuries, BartTorvik T-Rank JSON."""
from __future__ import annotations

import datetime as dt
import json
import logging
import re
import sqlite3
from concurrent.futures import ThreadPoolExecutor
from zoneinfo import ZoneInfo

import pandas as pd

from .config import CACHE, LOCAL_TZ, SPORTS
from .fetch import FAILURES, get_json
from .odds import parse_american
from .teamnames import clean_team_name

log = logging.getLogger("data")
ESPN = "https://site.api.espn.com/apis/site/v2/sports"
TZ = ZoneInfo(LOCAL_TZ)
_PARSED_DAYS: dict = {}


def _daterange(start: str, end: str):
    d, e = dt.date.fromisoformat(start), dt.date.fromisoformat(end)
    while d <= e:
        yield d
        d += dt.timedelta(days=1)


def _f(x):
    try:
        return float(x)
    except (TypeError, ValueError):
        return None


def parse_scoreboard_odds(c: dict) -> dict:
    """Extract the (DraftKings via ESPN) line from a scoreboard competition."""
    out = {}
    odds = c.get("odds") or []
    if not odds:
        return out
    o = odds[0]
    out["book"] = o.get("provider", {}).get("name")
    ps, ml, tot = o.get("pointSpread", {}), o.get("moneyline", {}), o.get("total", {})
    for when in ("close", "open"):
        sfx = "" if when == "close" else "_open"
        out["spread_home" + sfx] = _f(ps.get("home", {}).get(when, {}).get("line"))
        out["spread_odds_home" + sfx] = parse_american(ps.get("home", {}).get(when, {}).get("odds"))
        out["spread_odds_away" + sfx] = parse_american(ps.get("away", {}).get(when, {}).get("odds"))
        out["ml_home" + sfx] = parse_american(ml.get("home", {}).get(when, {}).get("odds"))
        out["ml_away" + sfx] = parse_american(ml.get("away", {}).get(when, {}).get("odds"))
        ol = tot.get("over", {}).get(when, {}).get("line")
        out["total" + sfx] = _f(str(ol).lstrip("ou")) if ol else None
        out["over_odds" + sfx] = parse_american(tot.get("over", {}).get(when, {}).get("odds"))
        out["under_odds" + sfx] = parse_american(tot.get("under", {}).get(when, {}).get("odds"))
    if out.get("spread_home") is None:
        out["spread_home"] = _f(o.get("spread"))
    if out.get("total") is None:
        out["total"] = _f(o.get("overUnder"))
    return out


def parse_event(sport: str, e: dict) -> dict | None:
    c = e["competitions"][0]
    stype = (e.get("season") or {}).get("type")
    if stype not in (2, 3):
        return None
    comp = {t["homeAway"]: t for t in c["competitors"]}
    if "home" not in comp or "away" not in comp:
        return None
    start = dt.datetime.fromisoformat(e["date"].replace("Z", "+00:00"))
    st = c["status"]["type"]
    h, a = comp["home"], comp["away"]
    rec = {
        "sport": sport, "game_id": e["id"], "start_utc": start.isoformat(),
        "date": start.astimezone(TZ).date().isoformat(),
        "home": h["team"].get("location") or h["team"].get("displayName"),
        "away": a["team"].get("location") or a["team"].get("displayName"),
        "home_name": clean_team_name(h["team"]), "away_name": clean_team_name(a["team"]),
        "home_abbr": h["team"].get("abbreviation"), "away_abbr": a["team"].get("abbreviation"),
        "home_id": h["team"]["id"], "away_id": a["team"]["id"],
        "neutral": bool(c.get("neutralSite")), "completed": bool(st.get("completed")),
        "status": st.get("detail"), "season_type": stype,
        "home_score": _f(h.get("score")) if st.get("completed") else None,
        "away_score": _f(a.get("score")) if st.get("completed") else None,
        "ot": bool(re.search(r"OT|SO", st.get("detail") or "")),
        "shootout": "SO" in (st.get("detail") or ""),
        # venue (used by the football travel / weather factors; harmless elsewhere)
        "venue": (c.get("venue") or {}).get("fullName"),
        "venue_city": ((c.get("venue") or {}).get("address") or {}).get("city"),
        "venue_state": ((c.get("venue") or {}).get("address") or {}).get("state"),
        "indoor": (c.get("venue") or {}).get("indoor"),
    }
    rec.update(parse_scoreboard_odds(c))
    return rec


def fetch_games(sport: str, start: str, end: str, today: dt.date | None = None, ahead: int = 1) -> pd.DataFrame:
    cfg = SPORTS[sport]
    today = today or dt.datetime.now(TZ).date()
    dates = list(_daterange(start, min(end, (today + dt.timedelta(days=ahead)).isoformat())))

    def one(d):
        url = f"{ESPN}/{cfg.espn_path}/scoreboard?dates={d:%Y%m%d}{cfg.scoreboard_extra}"
        # completed dates (2+ days ago) are cached forever; recent ones refresh after 10 min.
        # If a past date's cached scoreboard still has unfinished games (pre-game cache from a quiet day), refresh once.
        age = None if d < today - dt.timedelta(days=1) else 600
        payload = get_json(url, f"espn_{sport}_sb", max_age_s=age, source=f"ESPN {sport} scoreboard")
        if age is None and isinstance(payload, dict) and d >= today - dt.timedelta(days=30):
            evs = payload.get("events") or []
            stale_past = any(
                not ((e.get("competitions") or [{}])[0].get("status", {}).get("type", {}).get("completed"))
                and str((e.get("competitions") or [{}])[0].get("status", {}).get("type", {}).get("name", "")).upper()
                not in ("STATUS_POSTPONED", "STATUS_CANCELED", "STATUS_CANCELLED", "STATUS_SUSPENDED", "STATUS_FORFEIT", "STATUS_ABANDONED")
                for e in evs
            )
            if stale_past:
                payload = get_json(url, f"espn_{sport}_sb", max_age_s=600, source=f"ESPN {sport} scoreboard")
        return payload

    from . import run_cache
    rc = run_cache.active()
    rows = []
    if rc is None:
        with ThreadPoolExecutor(8) as ex:
            payloads = list(ex.map(one, dates))
        for p in payloads:
            if not p:
                continue
            for e in p.get("events", []):
                r = parse_event(sport, e)
                if r:
                    rows.append(r)
    else:
        # Parse each sport/day scoreboard once per run; other horizons reuse those parsed rows.
        import pickle
        import os as _os
        import threading
        store = rc / f"parsed-espn-{sport}.data"
        local_key = (str(rc), sport)
        saved = {"days": {}, "failures": []}
        try:
            if store.exists():
                st = store.stat()
                stamp = (st.st_mtime_ns, st.st_size)
                local = _PARSED_DAYS.get(local_key)
                if local is not None and local[0] == stamp:
                    saved = local[1]
                else:
                    with open(store, "rb") as f:
                        saved = pickle.load(f)
                    _PARSED_DAYS[local_key] = (stamp, saved)
        except Exception as e:
            log.warning("parsed scoreboard cache read failed: %r", e)
            saved = {"days": {}, "failures": []}
        day_store = saved["days"]
        missing = [d for d in dates if (today.isoformat(), d.isoformat()) not in day_store]
        for failure in saved["failures"]:
            if failure not in FAILURES:
                FAILURES.append(failure)
        if missing:
            n0 = len(FAILURES)
            with ThreadPoolExecutor(8) as ex:
                payloads = list(ex.map(one, missing))
            for d, p in zip(missing, payloads):
                parsed = []
                if p:
                    for e in p.get("events", []):
                        r = parse_event(sport, e)
                        if r:
                            parsed.append(r)
                day_store[(today.isoformat(), d.isoformat())] = parsed
            for failure in FAILURES[n0:]:
                if failure not in saved["failures"]:
                    saved["failures"].append(failure)
            try:
                tmp = store.with_name(f"{store.name}.{_os.getpid()}.{threading.get_ident()}.tmp")
                with open(tmp, "wb") as f:
                    pickle.dump(saved, f, protocol=pickle.HIGHEST_PROTOCOL)
                _os.replace(tmp, store)
                st = store.stat()
                # Keep only the current run in memory.
                for old_key in list(_PARSED_DAYS):
                    if old_key[0] != str(rc):
                        _PARSED_DAYS.pop(old_key, None)
                _PARSED_DAYS[local_key] = ((st.st_mtime_ns, st.st_size), saved)
            except Exception as e:
                log.warning("parsed scoreboard cache write failed: %r", e)
        for d in dates:
            rows.extend(dict(r) for r in day_store[(today.isoformat(), d.isoformat())])
    df = pd.DataFrame(rows)
    if df.empty:
        return df
    return df.drop_duplicates("game_id").sort_values("start_utc").reset_index(drop=True)


# ---------- historical lines from ESPN summary "pickcenter" (stored compactly in sqlite) ----------

def _lines_db():
    CACHE.mkdir(exist_ok=True, parents=True)
    con = sqlite3.connect(CACHE / "hist_lines.sqlite", check_same_thread=False)
    con.execute("""CREATE TABLE IF NOT EXISTS lines (sport TEXT, game_id TEXT PRIMARY KEY, book TEXT,
        spread_home REAL, spread_odds_home REAL, spread_odds_away REAL, total REAL,
        over_odds REAL, under_odds REAL, ml_home REAL, ml_away REAL, ok INTEGER)""")
    return con


def fetch_historical_lines(sport: str, game_ids: list[str], workers: int = 8) -> pd.DataFrame:
    """Lines ESPN shows on a completed game's summary page (DraftKings; treated as the closing line)."""
    cfg = SPORTS[sport]
    con = _lines_db()
    have = {r[0] for r in con.execute("SELECT game_id FROM lines WHERE sport=?", (sport,))}
    todo = [g for g in game_ids if g not in have]
    log.info("%s: %d historical line lookups needed (%d cached)", sport, len(todo), len(have))

    def one(gid):
        import requests
        url = f"{ESPN}/{cfg.espn_path}/summary?event={gid}"
        try:
            r = requests.get(url, timeout=20, headers={"User-Agent": "Mozilla/5.0"})
            if r.status_code != 200:
                return gid, None, f"HTTP {r.status_code}"
            pc = r.json().get("pickcenter") or []
        except Exception as ex:
            return gid, None, repr(ex)
        return gid, (pc[0] if pc else {}), None

    rows, errors = [], 0
    with ThreadPoolExecutor(workers) as ex:
        for gid, p, err in ex.map(one, todo):
            if err:
                errors += 1
                continue
            if not p:
                rows.append((sport, gid, None, None, None, None, None, None, None, None, None, 0))
                continue
            ho, ao = p.get("homeTeamOdds", {}), p.get("awayTeamOdds", {})
            rows.append((sport, gid, p.get("provider", {}).get("name"), _f(p.get("spread")),
                         _f(ho.get("spreadOdds")), _f(ao.get("spreadOdds")), _f(p.get("overUnder")),
                         _f(p.get("overOdds")), _f(p.get("underOdds")),
                         _f(ho.get("moneyLine")), _f(ao.get("moneyLine")), 1))
    if errors:
        FAILURES.append({"source": f"ESPN {sport} summary (historical lines)", "url": "summary?event=*",
                         "error": f"{errors} of {len(todo)} lookups failed"})
    con.executemany("INSERT OR REPLACE INTO lines VALUES (?,?,?,?,?,?,?,?,?,?,?,?)", rows)
    con.commit()
    q = f"SELECT * FROM lines WHERE sport=? AND game_id IN ({','.join('?' * len(game_ids))})"
    out = pd.read_sql(q, con, params=[sport, *game_ids]) if game_ids else pd.DataFrame()
    con.close()
    return out


# ---------- NCAA D1 team list ----------

def d1_team_ids() -> set[str]:
    j = get_json(f"{ESPN}/basketball/mens-college-basketball/teams?groups=50&limit=500",
                 "espn_ncaab_teams", max_age_s=7 * 86400, source="ESPN NCAAB D1 teams")
    if not j:
        return set()
    return {t["team"]["id"] for t in j["sports"][0]["leagues"][0]["teams"]}


# ---------- injuries (informational; not auto-converted to points) ----------

def injuries(sport: str) -> dict[str, list[str]]:
    if sport == "ncaab":
        return {}
    path = SPORTS[sport].espn_path
    j = get_json(f"{ESPN}/{path}/injuries", f"espn_{sport}_inj", max_age_s=1800, source=f"ESPN {sport} injuries")
    out: dict[str, list[str]] = {}
    if not j:
        return out
    for t in j.get("injuries", []):
        lst = []
        for i in t.get("injuries", []):
            stt = i.get("status", "")
            if stt in ("Out", "Doubtful", "Questionable", "Day-To-Day", "Injured Reserve"):
                ath = i.get("athlete", {})
                lst.append(f"{ath.get('displayName') or ath.get('lastName')} ({stt})")
        out[t.get("displayName", "")] = lst
    return out


# ---------- BartTorvik T-Rank game predictions ----------

def _norm(name: str) -> str:
    n = name.lower().replace("&", "and").replace("'", "").replace(".", "")
    n = re.sub(r"\bsaint\b", "st", n)
    n = re.sub(r"\bstate\b", "st", n)
    n = re.sub(r"[^a-z0-9 ]", " ", n)
    return re.sub(r"\s+", " ", n).strip()


ALIASES = {  # normalized ESPN location -> normalized BartTorvik name (checked against all 365 D1 teams)
    "american university": "american", "app st": "appalachian st", "california baptist": "cal baptist",
    "florida international": "fiu", "grambling": "grambling st", "iu indianapolis": "iu indy",
    "kansas city": "umkc", "lsu new orleans": "new orleans", "long island university": "liu",
    "loyola maryland": "loyola md", "mcneese": "mcneese st", "miami": "miami fl", "nicholls": "nicholls st",
    "ole miss": "mississippi", "omaha": "nebraska omaha", "pennsylvania": "penn", "queens university": "queens",
    "se louisiana": "southeastern louisiana", "sam houston": "sam houston st", "san jos st": "san jose st",
    "seattle u": "seattle", "south carolina upstate": "usc upstate",
    "texas aandm corpus christi": "texas aandm corpus chris", "ualbany": "albany", "uconn": "connecticut",
    "uic": "illinois chicago", "ul monroe": "louisiana monroe", "ut martin": "tennessee martin",
}


def trank_predictions(season_year: int = 2027) -> pd.DataFrame:
    """Parse BartTorvik's public super_sked JSON: one row per game with T-Rank's predicted line.

    Column 4 holds the *current* prediction string (e.g. 'UC San Diego -8.8, 76-67 (80%)'); for completed
    games the last nested list appears to hold the prediction made before the game. Only the current string
    is used live; the pre-game snapshot is used (labelled as such) in backtests.
    """
    try:   # Dec 21 2026: browser headers + backoff on intermittent 403s (falls back to the saved copy)
        from .ncaab_backup import fetch_barttorvik
        j = fetch_barttorvik(season_year)
    except Exception:
        j = get_json(f"https://barttorvik.com/{season_year}_super_sked.json", "barttorvik", max_age_s=3 * 3600,
                     source="BartTorvik super_sked")
    if not j:
        return pd.DataFrame()
    rows = []
    for r in j:
        try:
            d = dt.datetime.strptime(r[1], "%m/%d/%y").date().isoformat()
            away, home = r[8], r[14]
            neutral = " vs. " in r[2] or " at " not in r[2]
            pts_away, pts_home = float(r[13]), float(r[19])
            pre = None
            if isinstance(r[-1], list) and len(r[-1]) > 2 and isinstance(r[-1][2], str):
                m = re.match(r"(.+?) (-?[\d.]+),", r[-1][2])
                if m:
                    fav, ln = m.group(1), float(m.group(2))
                    pre = -ln if fav == home else ln  # home margin
            res = None
            if len(r) > 24 and isinstance(r[24], str) and "," in r[24]:
                mm = re.match(r"(.+), (\d+)-(\d+)$", r[24].strip())
                if mm:
                    res = (mm.group(1), int(mm.group(2)), int(mm.group(3)))
            rows.append({"date": d, "away_t": away, "home_t": home, "t_neutral": neutral,
                         "trank_winner": res[0] if res else None, "trank_w_pts": res[1] if res else None,
                         "trank_l_pts": res[2] if res else None,
                         "trank_margin_home": pts_home - pts_away, "trank_total": pts_home + pts_away,
                         "trank_pregame_margin_home": pre,
                         "nk_home": _norm(home), "nk_away": _norm(away)})
        except Exception:
            continue
    return pd.DataFrame(rows)


def espn_key(name: str) -> str:
    n = _norm(name)
    return ALIASES.get(n, n)


def attach_trank(games: pd.DataFrame, trank: pd.DataFrame) -> pd.DataFrame:
    """Join T-Rank predictions onto ESPN NCAAB games by date + normalized team names (either orientation)."""
    if trank.empty or games.empty:
        games = games.copy()
        games["trank_margin_home"] = None
        return games
    g = games.copy()
    g["nk_home"] = g["home"].map(espn_key)
    g["nk_away"] = g["away"].map(espn_key)
    t = trank.drop_duplicates(["date", "nk_home", "nk_away"])
    cols = ["date", "nk_home", "nk_away", "trank_margin_home", "trank_total", "trank_pregame_margin_home",
            "trank_w_pts", "trank_l_pts"]
    m = g.merge(t[cols],
                on=["date", "nk_home", "nk_away"], how="left")
    # swapped orientation (neutral-site listing differences)
    sw = t.rename(columns={"nk_home": "nk_away", "nk_away": "nk_home"})
    sw = sw.assign(trank_margin_home=-sw["trank_margin_home"],
                   trank_pregame_margin_home=-sw["trank_pregame_margin_home"])
    m2 = g.merge(sw[cols],
                 on=["date", "nk_home", "nk_away"], how="left")
    for c in ("trank_margin_home", "trank_total", "trank_pregame_margin_home", "trank_w_pts", "trank_l_pts"):
        m[c] = m[c].fillna(m2[c])
    return m


def espn_bpi_home_win(sport: str, game_id: str) -> float | None:
    """ESPN Matchup Predictor (BPI) home win probability for an upcoming basketball game, if published."""
    if sport == "nhl":
        return None
    j = get_json(f"{ESPN}/{SPORTS[sport].espn_path}/summary?event={game_id}", f"espn_{sport}_summary",
                 max_age_s=3600, source=f"ESPN {sport} BPI predictor")
    try:
        return float(j["predictor"]["homeTeam"]["gameProjection"]) / 100
    except Exception:
        return None


# One load per daily run, shared by the daily run and its child processes.
from .run_cache import shared as _shared_run
def _games_cache_args(a):
    today = a["today"] or dt.datetime.now(TZ).date()
    a["today"] = today
    a["end"] = min(a["end"], (today + dt.timedelta(days=a["ahead"])).isoformat())
    a.pop("ahead", None)
    return a

fetch_games = _shared_run(fetch_games, normalize=_games_cache_args)
fetch_historical_lines = _shared_run(fetch_historical_lines)
