"""Spotlight / public-overs score: games where the betting public is most likely to pile onto the Over.

Factors (each 0/1 unless noted; the score is their sum):
  popular   1 per popular, high-profile team in the game (0-2): big market or national following (lists below)
  national  the game is on a national broadcast (ESPN, ABC, TNT, TBS, NBC, CBS, FOX, Prime Video, NFL Network, Peacock,
            Netflix ...; ESPN+ and other streams-only or regional feeds do not count). From the ESPN scoreboard.
  primetime football kickoff at 4:15 PM PT or later (SNF / MNF / TNF and Saturday-night college), or an NBA / NHL game
            on national TV starting 4 PM PT or later
  weather   outdoor football only: wind >= 15 mph, temperature <= 32 F or precipitation >= 0.5 mm at kickoff. Live it is
            read from football_week.json weather_note (written by the injury/weather work in football.py), history from
            football.weather_table (Open-Meteo archive); this module never fetches weather itself
  public    forward-tracked only (data since Dec 3, 2026): Action Network over tickets or over money >= 60%
  moved_up  optional: the total rose from the open by at least MOVE_UP[sport]
The backtest (spotlight_backtest.py) can only test popular / national / primetime / weather / moved_up on past seasons.
"""
from __future__ import annotations

import datetime as dt
import glob
import gzip
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import CACHE

PT = ZoneInfo("America/Los_Angeles")
POPULAR = {
    "nfl": ["dallas cowboys", "kansas city chiefs", "green bay packers", "pittsburgh steelers", "philadelphia eagles",
            "san francisco 49ers", "new england patriots", "chicago bears", "new york giants", "las vegas raiders",
            "buffalo bills", "detroit lions"],
    "nba": ["los angeles lakers", "golden state warriors", "boston celtics", "new york knicks", "chicago bulls",
            "miami heat", "philadelphia 76ers", "dallas mavericks", "denver nuggets", "milwaukee bucks",
            "phoenix suns", "oklahoma city thunder"],
    "nhl": ["toronto maple leafs", "new york rangers", "boston bruins", "chicago blackhawks", "montreal canadiens",
            "pittsburgh penguins", "edmonton oilers", "detroit red wings", "philadelphia flyers", "vegas golden knights"],
    "ncaab": ["duke", "kentucky", "north carolina", "kansas", "ucla", "michigan state", "indiana", "gonzaga",
              "villanova", "arizona", "uconn", "connecticut", "syracuse", "louisville", "houston", "purdue"],
    "ncaaf": ["alabama", "ohio state", "michigan", "notre dame", "texas", "georgia", "usc", "lsu", "oklahoma",
              "penn state", "florida", "oregon", "tennessee", "clemson", "texas a&m", "miami"],
}
NATIONAL = {"espn", "abc", "tnt", "tbs", "nbc", "cbs", "fox", "prime video", "amazon prime video", "nfl network", "nfl net",
            "peacock", "netflix", "truetv", "trutv", "fs1", "espn2", "abc/espn", "tnt sports", "max", "nbc sports"}
MOVE_UP = {"nba": 2.0, "ncaab": 2.0, "nhl": 0.5, "nfl": 1.0, "ncaaf": 1.5}
PUBLIC_MIN = 60.0
WEATHER = {"wind_mph": 15.0, "temp_f": 32.0, "precip_mm": 0.5}


def _n(s) -> str:
    return " ".join(re.sub(r"[^a-z0-9&]", " ", str(s).lower()).split())


_QUALIFIERS = {"st", "state", "tech", "southern", "a&m", "central", "intl", "international", "atlantic", "gulf", "christian",
               "oh", "ohio", "a", "am", "northern", "eastern", "western", "baptist", "wesleyan", "pacific", "upstate"}


def _college_hit(team: str, lst: list[str]) -> bool:
    t = _n(team)
    for p in sorted(lst, key=len, reverse=True):          # longest school name first ('michigan state' before 'michigan')
        if t == p:
            return True
        if t.startswith(p + " "):
            nxt = t[len(p) + 1:].split(" ")[0]
            return nxt not in _QUALIFIERS
    return False


def popular_count(sport: str, home: str, away: str) -> int:
    lst = POPULAR.get(sport, [])
    if sport in ("ncaab", "ncaaf"):     # college display names carry the mascot: match the school at the start
        return int(_college_hit(home, lst)) + int(_college_hit(away, lst))
    return int(_n(home) in lst) + int(_n(away) in lst)


def national_tv(names) -> bool:
    # streaming add-ons ("ESPN+", "SECN+", "Peacock+") are not national TV; _n() would strip the "+" and match "espn"
    return any("+" not in str(x) and _n(x) in NATIONAL for x in (names or []))


def primetime(sport: str, start_utc, national: bool) -> bool:
    try:
        t = start_utc if isinstance(start_utc, dt.datetime) else dt.datetime.fromisoformat(str(start_utc).replace("Z", "+00:00"))
        if t.tzinfo is None:
            t = t.replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return False
    lt = t.astimezone(PT)
    mins = lt.hour * 60 + lt.minute
    if sport in ("nfl", "ncaaf"):
        return mins >= 16 * 60 + 15
    return national and mins >= 16 * 60


def bad_weather(temp_f=None, wind_mph=None, precip_mm=None) -> bool:
    def ok(v):
        return v is not None and v == v
    return bool((ok(wind_mph) and wind_mph >= WEATHER["wind_mph"]) or (ok(temp_f) and temp_f <= WEATHER["temp_f"])
                or (ok(precip_mm) and precip_mm >= WEATHER["precip_mm"]))


def parse_weather_note(note: str) -> dict:
    """'kickoff forecast 28F, wind 18 mph, precipitation 0.0 mm; total -1.0 pts' -> {temp_f, wind_mph, precip_mm}."""
    t = str(note or "")
    if "indoors" in t:
        return {}
    g = lambda pat: (float(m.group(1)) if (m := re.search(pat, t)) else None)
    return {"temp_f": g(r"(-?\d+(?:\.\d+)?)\s*F\b"), "wind_mph": g(r"wind (\d+(?:\.\d+)?) mph"),
            "precip_mm": g(r"precip\w* (\d+(?:\.\d+)?) mm")}


def score(sport: str, home: str, away: str, start_utc=None, broadcasts=None, weather: dict | None = None,
          over_tickets=None, over_money=None, move=None) -> dict:
    """Factor dict + 'score' (sum). Missing inputs count 0."""
    nat = national_tv(broadcasts)
    f = {"popular": popular_count(sport, home, away), "national": int(nat),
         "primetime": int(primetime(sport, start_utc, nat)),
         "weather": int(sport in ("nfl", "ncaaf") and bad_weather(**(weather or {}))),
         "public": int(any(v is not None and v == v and float(v) >= PUBLIC_MIN for v in (over_tickets, over_money))),
         "moved_up": int(move is not None and move == move and float(move) >= MOVE_UP.get(sport, 99))}
    f["score"] = sum(f.values())
    return f


def _load(p: str):
    raw = open(p, "rb").read()
    try:
        raw = gzip.decompress(raw)
    except OSError:
        pass
    try:
        return json.loads(raw)
    except ValueError:
        return None


def broadcasts_from_cache(sport: str) -> dict:
    """ESPN event id -> list of NATIONAL broadcast names, from every cached ESPN scoreboard of the sport."""
    out = {}
    for p in glob.glob(str(Path(CACHE) / f"espn_{sport}_sb*" / "*")):
        j = _load(p)
        for ev in (j or {}).get("events", []) if isinstance(j, dict) else []:
            for c in ev.get("competitions", [])[:1]:
                names = []
                for b in c.get("broadcasts", []) or []:
                    if str(b.get("market", "")).lower() == "national":
                        names += list(b.get("names") or [])
                for gb in c.get("geoBroadcasts", []) or []:
                    if str((gb.get("market") or {}).get("type", "")).lower() == "national":
                        names.append((gb.get("media") or {}).get("shortName", ""))
                out[str(ev.get("id"))] = sorted({x for x in names if x})
    return out


def live_broadcasts(sport: str, day: dt.date) -> dict:
    """'away at home' (lowercase) -> national broadcast names for one day's ESPN scoreboard (cached by fetch.get_json)."""
    from .config import SPORTS
    from .data import ESPN
    from .fetch import get_json
    cfg = SPORTS[sport]
    j = get_json(f"{ESPN}/{cfg.espn_path}/scoreboard?dates={day:%Y%m%d}{cfg.scoreboard_extra}", f"espn_{sport}_sb",
                 max_age_s=3600, source=f"ESPN {sport} scoreboard")
    out = {}
    for ev in (j or {}).get("events", []):
        for c in ev.get("competitions", [])[:1]:
            teams = {t.get("homeAway"): (t.get("team") or {}).get("displayName", "") for t in c.get("competitors", [])}
            names = [n for b in c.get("broadcasts", []) or [] if str(b.get("market", "")).lower() == "national"
                     for n in (b.get("names") or [])]
            out[f"{teams.get('away', '')} at {teams.get('home', '')}".lower()] = names
    return out
