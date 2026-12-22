"""The Odds API (the-odds-api.com v4) sharp + US soft-book odds, budget-guarded for the free tier (added 2026-12-22).

Free tier: 500 requests/month. One odds call costs (number of markets) x (number of regions); with the
"bookmakers" parameter every group of up to 10 bookmakers counts as one region. Verified live on Dec 22, 2026:
bookmakers=pinnacle,draftkings,fanduel,betmgm,betrivers,williamhill_us with markets=h2h,spreads,totals cost
x-requests-last = 3 per sport. /v4/sports is free (cost 0).

Budget guards (data_cache/odds_api_budget.json):
  * DAILY_CREDIT_CAP = 12 credits per Pacific day (4 sports x 3 credits = one full sweep a day)
  * RESERVE_FLOOR = 40: never spend when x-requests-remaining would drop to 40 or below
  * TTL_MIN = 60: a sport cached less than 60 minutes ago is reused, no request
  * HARD_MONTHLY_STOP: remaining <= 5 refuses everything
Key: ODDS_API_KEY from the environment or the private /workspace/betting-model/.env (never committed or printed).
Without a key (GitHub Actions) every call is a no-op and the cached copy, if any, is returned.

Storage: Pinnacle rows go into history/sharp_lines.sqlite table ref (book 'Pinnacle', same format as
ci/reference_lines.py) so book_intel / pinnacle_anchor / shadow_trials see them; every bookmaker's quotes go into
table odds_api (one row per snapshot, sport, event, bookmaker) for enrichment by pick_signals / best_bets.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
import time
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import CACHE, ROOT

API = "https://api.the-odds-api.com/v4"
SPORTS = {"nba": "basketball_nba", "ncaab": "basketball_ncaab", "nhl": "icehockey_nhl", "nfl": "americanfootball_nfl"}
BOOKMAKERS = ["pinnacle", "draftkings", "fanduel", "betmgm", "betrivers", "williamhill_us"]
MARKETS = ["h2h", "spreads", "totals"]
COST_PER_CALL = 3
DAILY_CREDIT_CAP = 12
RESERVE_FLOOR = 40
HARD_MONTHLY_STOP = 5
TTL_MIN = 60.0
BUDGET = CACHE / "odds_api_budget.json"
LATEST = CACHE / "odds_api_latest.json"
SHARP_DB = ROOT / "history" / "sharp_lines.sqlite"
PT = ZoneInfo("America/Los_Angeles")
BOOK_NAMES = {"pinnacle": "Pinnacle", "draftkings": "DraftKings", "fanduel": "FanDuel", "betmgm": "BetMGM",
              "betrivers": "BetRivers", "williamhill_us": "Caesars"}


def _env_file() -> dict:
    out = {}
    try:
        for line in (ROOT / ".env").read_text().splitlines():
            line = line.strip()
            if line and not line.startswith("#") and "=" in line:
                k, v = line.split("=", 1)
                out[k.strip()] = v.strip().strip('"').strip("'")
    except Exception:
        pass
    return out


def api_key() -> str | None:
    return os.environ.get("ODDS_API_KEY") or _env_file().get("ODDS_API_KEY") or None


def configured() -> bool:
    return bool(api_key())


def _read(p: Path) -> dict:
    try:
        return json.loads(Path(p).read_text())
    except Exception:
        return {}


def _write(p: Path, obj) -> None:
    try:
        Path(p).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(p).with_suffix(".tmp")
        tmp.write_text(json.dumps(obj, indent=1))
        tmp.replace(p)
    except Exception:
        pass


def _today_pt() -> str:
    return dt.datetime.now(PT).date().isoformat()


def _now() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def budget(path: Path | None = None) -> dict:
    b = _read(path or BUDGET)
    if b.get("date") != _today_pt():
        b["date"], b["daily_used"], b["daily_requests"] = _today_pt(), 0, 0
    b.setdefault("sports", {})
    return b


def can_spend(b: dict, cost: int = COST_PER_CALL) -> tuple:
    """(ok, reason) under the daily cap and reserve floor."""
    if int(b.get("daily_used", 0)) + cost > DAILY_CREDIT_CAP:
        return False, f"daily cap reached ({b.get('daily_used', 0)}/{DAILY_CREDIT_CAP} credits today)"
    rem = b.get("remaining")
    if rem is not None:
        rem = int(rem)
        if rem <= HARD_MONTHLY_STOP:
            return False, f"monthly quota nearly used ({rem} left)"
        if rem - cost < RESERVE_FLOOR:
            return False, f"reserve floor ({rem} left, floor {RESERVE_FLOOR})"
    return True, ""


def _fresh(b: dict, sport: str, ttl_min: float) -> bool:
    t = (b.get("sports", {}).get(sport) or {}).get("fetched_epoch")
    try:
        return (time.time() - float(t)) / 60 < ttl_min
    except (TypeError, ValueError):
        return False


# ------------------------------------------------------------------------------------------- parsing
def _price(v):
    try:
        return int(round(float(v)))
    except (TypeError, ValueError):
        return None


def _fmt(v):
    p = _price(v)
    return None if p is None else (f"+{p}" if p > 0 else str(p))


def parse_event(ev: dict) -> dict:
    """One Odds API event -> {id, home, away, start, books: {book_key: {spread_home, spread_odds, spread_other_odds,
    total, over_odds, under_odds, ml_home, ml_away}}}."""
    home, away = ev.get("home_team", ""), ev.get("away_team", "")
    books = {}
    for bk in ev.get("bookmakers") or []:
        q = {}
        for m in bk.get("markets") or []:
            outs = {o.get("name"): o for o in m.get("outcomes") or []}
            if m.get("key") == "h2h" and home in outs and away in outs:
                q["ml_home"], q["ml_away"] = _fmt(outs[home].get("price")), _fmt(outs[away].get("price"))
            elif m.get("key") == "spreads" and home in outs and away in outs:
                try:
                    q["spread_home"] = float(outs[home].get("point"))
                except (TypeError, ValueError):
                    continue
                q["spread_odds"], q["spread_other_odds"] = _fmt(outs[home].get("price")), _fmt(outs[away].get("price"))
            elif m.get("key") == "totals" and "Over" in outs:
                try:
                    q["total"] = float(outs["Over"].get("point"))
                except (TypeError, ValueError):
                    continue
                q["over_odds"] = _fmt(outs["Over"].get("price"))
                q["under_odds"] = _fmt(outs["Under"].get("price")) if "Under" in outs else None
        if q:
            books[bk.get("key")] = q
    return {"id": ev.get("id"), "home": home, "away": away, "start": ev.get("commence_time", ""), "books": books}


def parse_response(data) -> list:
    return [parse_event(e) for e in (data or []) if isinstance(e, dict)]


# ------------------------------------------------------------------------------------------- fetching
def fetch_sport(sport: str, ttl_min: float = TTL_MIN, force: bool = False, budget_path: Path | None = None,
                latest_path: Path | None = None, getter=None) -> dict:
    """{'sport', 'events': [...], 'source': 'cache'|'live'|'none', 'note'}. Never raises."""
    bp, lp = Path(budget_path or BUDGET), Path(latest_path or LATEST)
    b = budget(bp)
    latest = _read(lp)
    cached = latest.get(sport) or {}
    if cached.get("events") is not None and _fresh(b, sport, ttl_min) and not force:
        return {"sport": sport, "events": cached["events"], "source": "cache", "note": "cached"}
    key = api_key()
    if not key:
        return {"sport": sport, "events": cached.get("events") or [], "source": "cache" if cached else "none",
                "note": "not_configured"}
    ok, why = can_spend(b)
    if not ok:
        b["last_skip"] = {"at": _now(), "sport": sport, "reason": why}
        _write(bp, b)
        return {"sport": sport, "events": cached.get("events") or [], "source": "cache" if cached else "none",
                "note": why}
    try:
        if getter is None:
            import requests
            getter = requests.get
        r = getter(f"{API}/sports/{SPORTS[sport]}/odds/",
                   params={"apiKey": key, "markets": ",".join(MARKETS), "oddsFormat": "american",
                           "bookmakers": ",".join(BOOKMAKERS), "dateFormat": "iso"}, timeout=30)
        h = {k.lower(): v for k, v in dict(getattr(r, "headers", {}) or {}).items()}
        for src, dst in (("x-requests-remaining", "remaining"), ("x-requests-used", "used"),
                         ("x-requests-last", "last_cost")):
            if h.get(src) is not None:
                try:
                    b[dst] = int(float(h[src]))
                except ValueError:
                    pass
        cost = int(b.get("last_cost", COST_PER_CALL) or 0)
        b["daily_used"] = int(b.get("daily_used", 0)) + cost
        b["daily_requests"] = int(b.get("daily_requests", 0)) + 1
        b["last_fetch"] = _now()
        if r.status_code != 200:
            b["last_error"] = f"HTTP {r.status_code}"
            _write(bp, b)
            return {"sport": sport, "events": cached.get("events") or [], "source": "cache" if cached else "none",
                    "note": f"HTTP {r.status_code}"}
        events = parse_response(r.json())
    except Exception as e:
        b["last_error"] = f"request failed ({type(e).__name__})"
        _write(bp, b)
        return {"sport": sport, "events": cached.get("events") or [], "source": "cache" if cached else "none",
                "note": b["last_error"]}
    b.pop("last_error", None)
    b.setdefault("sports", {})[sport] = {"fetched_epoch": time.time(), "fetched_at": _now(), "events": len(events),
                                         "with_pinnacle": sum(1 for e in events if "pinnacle" in e["books"]),
                                         "cost": cost}
    _write(bp, b)
    latest[sport] = {"fetched_at": _now(), "events": events}
    _write(lp, latest)
    return {"sport": sport, "events": events, "source": "live", "note": f"{len(events)} events, cost {cost}"}


# ------------------------------------------------------------------------------------------- storage
def store(results: dict, db: Path | None = None, ts: str | None = None) -> dict:
    """Write Pinnacle rows into ref and all books into odds_api. results: {sport: events}. Returns counts."""
    db = Path(db or SHARP_DB)
    ts = ts or _now()
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE IF NOT EXISTS ref (ts TEXT, sport TEXT, home TEXT, away TEXT, start TEXT, book TEXT, "
                "spread_home REAL, spread_odds TEXT, spread_other_odds TEXT, total REAL, over_odds TEXT, under_odds TEXT, "
                "ml_home TEXT, ml_away TEXT, PRIMARY KEY (ts, sport, home, away, book))")
    con.execute("CREATE TABLE IF NOT EXISTS odds_api (ts TEXT, sport TEXT, event_id TEXT, start TEXT, home TEXT, "
                "away TEXT, book TEXT, spread_home REAL, spread_odds TEXT, spread_other_odds TEXT, total REAL, "
                "over_odds TEXT, under_odds TEXT, ml_home TEXT, ml_away TEXT, "
                "PRIMARY KEY (ts, sport, event_id, book))")
    n_pin, n_all = 0, 0
    for sport, events in results.items():
        for e in events:
            for bk, q in e["books"].items():
                row = (q.get("spread_home"), q.get("spread_odds"), q.get("spread_other_odds"), q.get("total"),
                       q.get("over_odds"), q.get("under_odds"), q.get("ml_home"), q.get("ml_away"))
                con.execute("INSERT OR REPLACE INTO odds_api VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                            (ts, sport, e["id"], e["start"], e["home"], e["away"], BOOK_NAMES.get(bk, bk)) + row)
                n_all += 1
                if bk == "pinnacle":
                    con.execute("INSERT OR REPLACE INTO ref VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                                (ts, sport, e["home"], e["away"], e["start"], "Pinnacle") + row)
                    n_pin += 1
    con.commit()
    con.close()
    return {"pinnacle_rows": n_pin, "book_rows": n_all}


def refresh(sports: list | None = None, ttl_min: float = TTL_MIN, store_rows: bool = True) -> dict:
    """Fetch (or reuse) the active sports and store fresh live pulls. Fail-soft; returns a summary."""
    sports = sports or list(SPORTS)
    out = {"configured": configured(), "sports": {}, "live": 0}
    to_store = {}
    for sp in sports:
        try:
            res = fetch_sport(sp, ttl_min=ttl_min)
        except Exception as e:
            res = {"sport": sp, "events": [], "source": "none", "note": f"error ({type(e).__name__})"}
        evs = res.get("events") or []
        out["sports"][sp] = {"source": res.get("source"), "note": res.get("note"), "events": len(evs),
                             "with_pinnacle": sum(1 for e in evs if "pinnacle" in e.get("books", {})),
                             "with_us_book": sum(1 for e in evs if any(k != "pinnacle" for k in e.get("books", {})))}
        if res.get("source") == "live":
            out["live"] += 1
            to_store[sp] = evs
    if store_rows and to_store:
        try:
            out["stored"] = store(to_store)
        except Exception as e:
            out["stored"] = {"error": type(e).__name__}
    b = budget()
    out.update({"remaining": b.get("remaining"), "used": b.get("used"), "daily_used": b.get("daily_used"),
                "last_fetch": b.get("last_fetch")})
    st = _read(CACHE / "odds_api_status.json")
    st.update(out)
    st["updated_at"] = _now()
    st["updated_epoch"] = time.time()
    _write(CACHE / "odds_api_status.json", st)
    return out


def status() -> dict:
    return _read(CACHE / "odds_api_status.json")


def latest_quotes(sport: str) -> list:
    """Most recent cached events for a sport (for pick_signals / best_bets enrichment)."""
    return (_read(LATEST).get(sport) or {}).get("events") or []
