"""FanDuel Sportsbook's own public odds feed (the JSON its website loads; no login, no account).

  league page : sbapi.nj.sportsbook.fanduel.com/api/content-managed-page?page=CUSTOM&customPageId=<nba|nhl|ncaab|nfl>
  event page  : sbapi.nj.sportsbook.fanduel.com/api/event-page?eventId=<id>&tab=<player-points|player-rebounds|...>
The `_ak` value is FanDuel's public web application key that every visitor's browser sends (not a user credential).
Prices are New Jersey's (FanDuel's lines are national; state differences are rare). Pre-game only here.
Used as a DIRECT source next to Action Network's per-book copy: cross-check, fallback, and props lines.
Read-only, cached (10 minutes for lines), low request rate. If FanDuel blocks or changes the feed, callers get
empty results and the failure is logged to health.json.
"""
from __future__ import annotations

import gzip
import json
import time

import requests
import threading

from .config import CACHE
from .fetch import FAILURES, SUCCESSES, _cache_path

SRC = "FanDuel Sportsbook direct"
BASE = "https://sbapi.nj.sportsbook.fanduel.com/api/"
AK = "FhMFpcPWXMeyZxOx"
UA = {"User-Agent": "Mozilla/5.0 (personal research model; contact: none)", "Accept": "application/json"}
PAGE = {"nba": "nba", "nhl": "nhl", "ncaab": "ncaab", "nfl": "nfl", "ncaaf": "ncaaf"}
PROP_TABS = {"nba": {"pts": ("player-points", "TOTAL_POINTS"), "reb": ("player-rebounds", "TOTAL_REBOUNDS"),
                     "ast": ("player-assists", "TOTAL_ASSISTS")},
             "ncaab": {"pts": ("player-points", "TOTAL_POINTS")},
             "nhl": {"sog": ("shots", "PLAYER_TOTAL_SHOTS")}}


REQUEST_PAUSE_S = 0.25      # polite gap after each real request to FanDuel (cache hits need none)
_NETWORK = [False]          # did the last _get call go to the network?
_NETWORK_LOCAL = threading.local()


def _get(path: str, max_age_s: float = 600):
    url = BASE + path + ("&" if "?" in path else "?") + f"_ak={AK}"
    p = _cache_path(url, "fanduel")
    _NETWORK[0] = False
    _NETWORK_LOCAL.network = False
    if p.exists() and time.time() - p.stat().st_mtime < max_age_s:
        with gzip.open(p, "rt") as f:
            return json.load(f)
    from .fetch import host_down, note_host
    if host_down(url):          # FanDuel's feed timed out repeatedly in this run: stop waiting on it
        return None
    _NETWORK[0] = True
    _NETWORK_LOCAL.network = True
    try:
        r = requests.get(url, headers=UA, timeout=20)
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
    FAILURES.append({"source": SRC, "url": url.split("&_ak")[0], "error": err})
    return None


def _odds(run: dict):
    try:
        return int(run["winRunnerOdds"]["americanDisplayOdds"]["americanOddsInt"])
    except Exception:
        return None


def game_lines(sport: str) -> list[dict]:
    """Upcoming full-game lines: [{away, home, start_utc, spread_home, spread_odds_home, spread_odds_away,
    total, over_odds, under_odds, ml_home, ml_away, fd_event_id}] (home perspective, as the rest of locksAI)."""
    j = _get(f"content-managed-page?page=CUSTOM&customPageId={PAGE[sport]}&timezone=America%2FNew_York")
    if not j:
        return []
    a = j.get("attachments", {})
    events = {e["eventId"]: e for e in a.get("events", {}).values() if " @ " in e.get("name", "")}
    out = {}
    for m in a.get("markets", {}).values():
        e = events.get(m.get("eventId"))
        if not e or m.get("marketStatus") != "OPEN" or m.get("inPlay"):
            continue
        away, home = [x.strip() for x in e["name"].split(" @ ", 1)]
        g = out.setdefault(e["eventId"], {"away": away, "home": home, "start_utc": e.get("openDate", ""),
                                          "fd_event_id": e["eventId"]})
        side = {r.get("result", {}).get("type"): r for r in m.get("runners", [])}
        t = m.get("marketType")
        if t == "MATCH_HANDICAP_(2-WAY)" and "HOME" in side and "AWAY" in side:
            g["spread_home"] = side["HOME"].get("handicap")
            g["spread_odds_home"], g["spread_odds_away"] = _odds(side["HOME"]), _odds(side["AWAY"])
        elif t == "TOTAL_POINTS_(OVER/UNDER)" and "OVER" in side and "UNDER" in side:
            g["total"] = side["OVER"].get("handicap")
            g["over_odds"], g["under_odds"] = _odds(side["OVER"]), _odds(side["UNDER"])
        elif t == "MONEY_LINE" and "HOME" in side and "AWAY" in side:
            g["ml_home"], g["ml_away"] = _odds(side["HOME"]), _odds(side["AWAY"])
    return list(out.values())


def player_props(sport: str, event_id: int, stats=None) -> dict:
    """{player name: {stat: {"line", "over_odds", "under_odds"}}} for one FanDuel event (over/under markets only)."""
    out: dict = {}
    for st, (tab, suffix) in PROP_TABS.get(sport, {}).items():
        if stats and st not in stats:
            continue
        j = _get(f"event-page?eventId={event_id}&tab={tab}", max_age_s=900)
        if not j:
            continue
        for m in j.get("attachments", {}).get("markets", {}).values():
            if not (m.get("marketType", "").startswith("PLAYER_") and m["marketType"].endswith(suffix)):
                continue
            for r in m.get("runners", []):        # one market per player, or one market with many players
                nm = r.get("runnerName", "")
                for word, key in ((" Over", "over_odds"), (" Under", "under_odds")):
                    if nm.endswith(word):
                        d = out.setdefault(nm[: -len(word)].strip().rstrip(" -").strip(), {}).setdefault(st, {})
                        d["line"] = r.get("handicap")
                        d[key] = _odds(r)
        if getattr(_NETWORK_LOCAL, "network", _NETWORK[0]):
            time.sleep(REQUEST_PAUSE_S)
    return out


LAST_QUOTES: dict = {}  # (sport, stat) -> {player: {"line", "over_odds", "under_odds"}} from the latest prop_lines_for_date call


def prop_lines_for_date(sport: str, stat: str, date: str) -> dict:
    """{player name: line} from FanDuel direct for games starting on `date` (Pacific).
    The over/under prices are kept in LAST_QUOTES[(sport, stat)] for props.py."""
    import datetime as dt
    from zoneinfo import ZoneInfo
    if stat not in PROP_TABS.get(sport, {}):
        return {}
    out = {}
    LAST_QUOTES[(sport, stat)] = {}
    selected = []
    for g in game_lines(sport):
        try:
            d = dt.datetime.fromisoformat(g["start_utc"].replace("Z", "+00:00")).astimezone(ZoneInfo("America/Los_Angeles"))
        except Exception:
            continue
        if d.date().isoformat() == date:
            selected.append(g)
    from .run_cache import active as _active
    prefetched = {}
    if _active() is not None and len(selected) > 1:
        # Fetch the same FanDuel events with limited concurrency; merge in the original game order.
        from concurrent.futures import ThreadPoolExecutor

        def load(g):
            result = player_props(sport, g["fd_event_id"], stats=[stat])
            return result

        with ThreadPoolExecutor(max_workers=3) as pool:
            values = list(pool.map(load, selected))
        prefetched = {i: v for i, v in enumerate(values)}
    for i, g in enumerate(selected):
        values = prefetched[i] if i in prefetched else player_props(sport, g["fd_event_id"], stats=[stat])
        for name, v in values.items():
            if v.get(stat, {}).get("line") is not None:
                clean = clean_prop_name(name)
                out[clean] = float(v[stat]["line"])
                LAST_QUOTES[(sport, stat)][clean] = dict(v[stat])
    return out


def clean_prop_name(name: str) -> str:
    """FanDuel college props label players with the team, e.g. 'Malik Mack (PROV)'; drop that suffix so the name
    matches the ESPN box-score roster (Dec 21 2026: NCAAB FanDuel lines never matched before)."""
    import re
    return re.sub(r"\s*\([A-Z0-9&.\- ]{2,12}\)\s*$", "", str(name)).strip()


PROPS_STATE = CACHE / "props_fallback.json"


def props_fallback_state() -> dict:
    try:
        return json.loads(PROPS_STATE.read_text())
    except Exception:
        return {}


def _note_props(sport: str, stat: str, fd_n: int, an_n: int, an_note: str) -> None:
    st = props_fallback_state()
    if time.time() - float(st.get("built_at") or 0) > 1800:   # new run: start fresh
        st = {"fanduel_lines": 0, "an_lines": 0, "an_problem": ""}
    st["fanduel_lines"] = int(st.get("fanduel_lines", 0)) + int(fd_n)
    st["an_lines"] = int(st.get("an_lines", 0)) + int(an_n)
    if an_note in ("prop page unavailable", "prop page error"):
        st["an_problem"] = "did not respond"     # a real failure takes priority over a date that has not posted yet
    elif an_note and not st.get("an_problem"):
        st["an_problem"] = {"prop page unavailable": "did not respond", "prop page error": "did not respond"}.get(
            an_note, "had not posted lines for this date yet" if "not posted" in an_note else "")
    st["built_at"] = time.time()
    try:
        PROPS_STATE.write_text(json.dumps(st))
    except Exception:
        pass


def merged_prop_lines(sport: str, stat: str, date, an_lines_fn) -> tuple[dict, str]:
    """FanDuel direct line first (a real book's own number), Action Network consensus as fallback/cross-check.
    Returns ({player: line}, status note) in the same shape as props.an_lines."""
    ds = str(date)
    an_l, an_note = an_lines_fn(sport, stat, date)
    try:
        fd_l = prop_lines_for_date(sport, stat, ds)
    except Exception as e:
        FAILURES.append({"source": SRC, "url": "props", "error": repr(e)[:80]})
        fd_l = {}
    merged = {**an_l, **fd_l}
    try:
        _note_props(sport, stat, len(fd_l), len(an_l), an_note if not an_l else "")
    except Exception:
        pass
    both = [n for n in fd_l if n in an_l]
    far = [n for n in both if abs(fd_l[n] - an_l[n]) >= 1.5]
    parts = []
    if fd_l:
        parts.append(f"{len(fd_l)} FanDuel lines, {len(merged) - len(fd_l)} Action Network consensus only")
    elif an_note:
        parts.append(an_note)
    if far:
        parts.append(f"{len(far)} players where FanDuel and the consensus differ by 1.5+")
    return merged, ("; ".join(parts) if (not fd_l or far) else "")
