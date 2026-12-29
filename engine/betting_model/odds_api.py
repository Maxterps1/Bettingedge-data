"""The Odds API (the-odds-api.com v4) sharp + US soft-book odds, budget-guarded for the free tier (added 2026-12-22).

Free tier: 500 requests/month. One odds call costs (number of markets) x (number of regions); with the
"bookmakers" parameter every group of up to 10 bookmakers counts as one region. Verified live on Dec 22, 2026:
bookmakers=pinnacle,draftkings,fanduel,betmgm,betrivers,williamhill_us with markets=h2h,spreads,totals cost
x-requests-last = 3 per sport. /v4/sports is free (cost 0).

Budget guards (data_cache/odds_api_budget.json):
  * DAILY_CREDIT_CAP = 15 credits per Pacific day at most (lowered by the monthly pace guard)
  * monthly pace guard: daily cap = min(15, ceil((remaining - RESERVE_FLOOR) / Pacific days left in the calendar month,
    today included)), so the month is spread evenly and never runs dry
  * RESERVE_FLOOR = 40: never spend when x-requests-remaining would drop below 40
  * TTL_MIN = 60: a sport cached less than 60 minutes ago is reused, no request
  * HARD_MONTHLY_STOP: remaining <= 5 refuses everything

Sweep timing (refresh(), added 2026-12-22):
  * live sweeps only inside two Pacific windows: morning 8:00-11:30 AM PT and pre-tip 3:00-5:30 PM PT.
    Outside them (midnight run, nightly rebuilds, evening checks) the saved rows are reused, 0 credits.
  * the morning window may only spend credits above the pre-tip reserve (3 credits per sport that still has a game
    left to start today), so the 3:30 PM PT pre-tip Pinnacle sweep is never starved by the morning sweep.
  * a sport with no game left to start on today's Pacific date (e.g. NFL on Tue/Wed/Fri/Sat) is skipped
    ("skipped: no games today") and its saved rows are still served. Schedule = free ESPN scoreboard; if the
    schedule can't be read and the saved Odds API rows are from today, those decide; otherwise assume games.
  * sports are swept in priority order ncaab, nba, nhl, nfl when credits are limited.
  * ODDS_API_FORCE=1 (or refresh(force=True)) ignores the windows and the morning reserve, never the caps/floor.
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
DAILY_CREDIT_CAP = 15          # ceiling; the pace guard can lower it
DAILY_CREDIT_CAP_LEGACY = 12   # value before 2026-12-22 (kept for reference)
MONTHLY_QUOTA = 500
RESERVE_FLOOR = 40
HARD_MONTHLY_STOP = 5
RECOVERY_PROBE_HOURS = 24.0    # when stuck at/below floor, probe quota at most once per 24h (or immediately on a new month)
TTL_MIN = 60.0
BUDGET = CACHE / "odds_api_budget.json"
LATEST = CACHE / "odds_api_latest.json"
SHARP_DB = ROOT / "history" / "sharp_lines.sqlite"
PT = ZoneInfo("America/Los_Angeles")
# live sweep windows, Pacific minutes of day, [start, end)
WINDOWS = {"morning": (8 * 60, 11 * 60 + 30), "pre_tip": (15 * 60, 17 * 60 + 30)}
PRIORITY = ["ncaab", "nba", "nhl", "nfl"]
HORIZON_H = 24.0          # late evening (after 9 PM PT) only: also count games starting within 24 h
ESPN = "https://site.api.espn.com/apis/site/v2/sports"
ESPN_PATHS = {"nba": ("basketball/nba", ""), "ncaab": ("basketball/mens-college-basketball", "&groups=50&limit=500"),
              "nhl": ("hockey/nhl", ""), "nfl": ("football/nfl", "")}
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


# ------------------------------------------------------------------------------------------- sweep timing
def _pt_now(now: dt.datetime | None = None) -> dt.datetime:
    if now is None:
        return dt.datetime.now(PT)
    if now.tzinfo is None:
        now = now.replace(tzinfo=PT)
    return now.astimezone(PT)


def window_of(now: dt.datetime | None = None) -> str | None:
    """'morning' (8:00-11:30 AM PT), 'pre_tip' (3:00-5:30 PM PT) or None (outside both, reuse saved rows)."""
    t = _pt_now(now)
    m = t.hour * 60 + t.minute
    for name, (a, b) in WINDOWS.items():
        if a <= m < b:
            return name
    return None


def force_enabled(force: bool = False) -> bool:
    return bool(force) or os.environ.get("ODDS_API_FORCE", "").strip().lower() in {"1", "true", "yes"}


def days_left_in_month(now: dt.datetime | None = None) -> int:
    """Pacific calendar days left in the month, today included."""
    import calendar
    d = _pt_now(now).date()
    return calendar.monthrange(d.year, d.month)[1] - d.day + 1


def daily_cap(b: dict, now: dt.datetime | None = None) -> int:
    """min(DAILY_CREDIT_CAP, (remaining - RESERVE_FLOOR) // days left in the Pacific month); never negative."""
    rem = b.get("remaining")
    if rem is None:
        return DAILY_CREDIT_CAP
    spare = int(rem) - RESERVE_FLOOR
    if spare <= 0:
        return 0
    days = max(1, days_left_in_month(now))
    pace = -(-spare // days)          # ceil: even share of the spendable credits per remaining day
    return max(0, min(DAILY_CREDIT_CAP, pace))


def can_spend(b: dict, cost: int = COST_PER_CALL, cap: int | None = None) -> tuple:
    """(ok, reason) under the daily cap (pace-guarded when given) and reserve floor."""
    cap = DAILY_CREDIT_CAP if cap is None else int(cap)
    if int(b.get("daily_used", 0)) + cost > cap:
        return False, f"daily cap reached ({b.get('daily_used', 0)}/{cap} credits today)"
    rem = b.get("remaining")
    if rem is not None:
        rem = int(rem)
        if rem <= HARD_MONTHLY_STOP:
            return False, f"monthly quota nearly used ({rem} left)"
        if rem - cost < RESERVE_FLOOR:
            return False, f"reserve floor ({rem} left, floor {RESERVE_FLOOR})"
    return True, ""


def _now_at(now: dt.datetime | None = None) -> str:
    t = dt.datetime.now(dt.timezone.utc) if now is None else _pt_now(now).astimezone(dt.timezone.utc)
    return t.strftime("%Y-%m-%dT%H:%M:%SZ")


def needs_recovery_probe(b: dict, now: dt.datetime | None = None) -> bool:
    """True when local remaining is stuck below the spendable floor and a free quota check is due.

    Triggers immediately on a new Pacific calendar month (monthly reset to 500 credits) or after
    RECOVERY_PROBE_HOURS (24 h) since the last fetch/probe (mid-month top-up / plan upgrade), so
    live sweeps turn back on automatically with zero manual toggle."""
    rem = b.get("remaining")
    if rem is None:
        return False
    try:
        if int(rem) >= RESERVE_FLOOR + COST_PER_CALL:
            return False
    except (TypeError, ValueError):
        return False
    now_pt = _pt_now(now)
    ref = _parse_iso(b.get("last_probe")) or _parse_iso(b.get("last_fetch"))
    if ref is not None:
        ref_pt = ref.astimezone(PT)
        if (now_pt.year, now_pt.month) > (ref_pt.year, ref_pt.month):
            return True
        return (now_pt - ref_pt).total_seconds() >= RECOVERY_PROBE_HOURS * 3600
    # No timestamp recorded: only probe if the saved budget date is from an earlier calendar month.
    d_str = b.get("date")
    if isinstance(d_str, str) and len(d_str) >= 7:
        try:
            y, m = int(d_str[:4]), int(d_str[5:7])
            if (now_pt.year, now_pt.month) > (y, m):
                return True
        except ValueError:
            pass
    return False


def _extract_quota_headers(r) -> dict:
    h = {k.lower(): v for k, v in dict(getattr(r, "headers", {}) or {}).items()}
    out = {}
    for src_k, dst_k in (("x-requests-remaining", "remaining"), ("x-requests-used", "used"),
                         ("x-requests-last", "last_cost")):
        if h.get(src_k) is not None:
            try:
                out[dst_k] = int(float(h[src_k]))
            except ValueError:
                pass
    return out


def probe_quota(b: dict, budget_path: Path | None = None, getter=None, now: dt.datetime | None = None) -> dict:
    """Lightweight automatic quota recovery probe. Uses 0-credit /v4/sports/ first; if headers omit
    x-requests-remaining on HTTP 200, falls back to one minimal h2h/pinnacle check. Never raises."""
    key = api_key()
    if not key:
        return {"probed": False, "recovered": False, "note": "not_configured"}
    bp = Path(budget_path or BUDGET)
    b["last_probe"] = _now_at(now)
    try:
        if getter is None:
            import requests
            getter = requests.get
        r = getter(f"{API}/sports/", params={"apiKey": key}, timeout=15)
        qh = _extract_quota_headers(r)
        if "remaining" not in qh and getattr(r, "status_code", 0) == 200:
            # /v4/sports/ succeeded without quota headers: one minimal 1-market/1-book probe (0 cost if still empty)
            r2 = getter(f"{API}/sports/{SPORTS['nba']}/odds/",
                        params={"apiKey": key, "markets": "h2h", "oddsFormat": "american",
                                "bookmakers": "pinnacle", "dateFormat": "iso"}, timeout=15)
            qh = _extract_quota_headers(r2)
            cost = int(qh.get("last_cost", 0) or 0)
            if cost > 0:
                b["daily_used"] = int(b.get("daily_used", 0)) + cost
                b["daily_requests"] = int(b.get("daily_requests", 0)) + 1
            r = r2
        for k in ("remaining", "used"):
            if k in qh:
                b[k] = qh[k]
        rem = b.get("remaining")
        recovered = rem is not None and int(rem) >= RESERVE_FLOOR + COST_PER_CALL
        if recovered:
            b.pop("last_error", None)
            b["last_recovery"] = _now_at(now)
            note = f"quota recovered ({rem} left)"
        else:
            status_code = getattr(r, "status_code", None)
            note = f"still below floor ({rem} left)" if rem is not None else f"probe HTTP {status_code}"
        _write(bp, b)
        return {"probed": True, "recovered": recovered, "remaining": rem, "note": note}
    except Exception as e:
        _write(bp, b)
        return {"probed": True, "recovered": False, "remaining": b.get("remaining"),
                "note": f"probe failed ({type(e).__name__})"}


def _parse_iso(s) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def _counts_today(start: dt.datetime, now_pt: dt.datetime) -> bool:
    """Not started yet and on today's Pacific date (or starting within HORIZON_H hours, e.g. just after midnight)."""
    if start < now_pt - dt.timedelta(minutes=10):
        return False
    # today's Pacific slate; after 9 PM PT also games starting within HORIZON_H (just after midnight PT)
    if start.astimezone(PT).date() == now_pt.date():
        return True
    return now_pt.hour >= 21 and start <= now_pt + dt.timedelta(hours=HORIZON_H)


def _espn_starts(sport: str, day: dt.date, getter=None) -> list | None:
    """Start times (aware) of ESPN scoreboard events for a date; None on failure. Free, cached 30 min."""
    path, extra = ESPN_PATHS[sport]
    url = f"{ESPN}/{path}/scoreboard?dates={day:%Y%m%d}{extra}"
    try:
        if getter is None:
            from .fetch import get_json
            data = get_json(url, f"espn_{sport}_sb", max_age_s=1800, source=f"ESPN {sport} scoreboard")
        else:
            data = getter(url)
    except Exception:
        return None
    if not isinstance(data, dict) or not isinstance(data.get("events"), list):
        return None
    out = []
    for e in data["events"]:
        t = _parse_iso((e or {}).get("date"))
        if t is not None:
            out.append(t)
    return out


def games_left_today(sport: str, now: dt.datetime | None = None, latest_path: Path | None = None,
                     espn_getter=None) -> tuple:
    """(count or None, source). Games of `sport` still to start today (PT). None = unknown -> caller assumes games."""
    now_pt = _pt_now(now)
    starts, ok = [], False
    for day in (now_pt.date(), now_pt.date() + dt.timedelta(days=1)):
        got = _espn_starts(sport, day, espn_getter)
        if got is not None:
            ok = True
            starts += got
    if ok:
        return sum(1 for t in starts if _counts_today(t, now_pt)), "espn"
    # fallback: saved Odds API rows, only if they were pulled today (PT)
    latest = (_read(latest_path or LATEST).get(sport) or {})
    ft = _parse_iso(latest.get("fetched_at"))
    if ft is not None and ft.astimezone(PT).date() == now_pt.date() and isinstance(latest.get("events"), list):
        n = 0
        for e in latest["events"]:
            t = _parse_iso(e.get("start"))
            if t is not None and _counts_today(t, now_pt):
                n += 1
        return n, "saved_odds_api_rows"
    return None, "unknown"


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
                latest_path: Path | None = None, getter=None, cap: int | None = None,
                now: dt.datetime | None = None, allow_probe: bool = True) -> dict:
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
    eff_cap = daily_cap(b) if cap is None else cap
    ok, why = can_spend(b, cap=eff_cap)
    if not ok and allow_probe and needs_recovery_probe(b, now):
        pr = probe_quota(b, budget_path=bp, getter=getter, now=now)
        if pr.get("recovered"):
            eff_cap = daily_cap(b)
            ok, why = can_spend(b, cap=eff_cap)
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


def _saved(sport: str, latest_path: Path | None, note: str) -> dict:
    cached = _read(latest_path or LATEST).get(sport) or {}
    return {"sport": sport, "events": cached.get("events") or [], "source": "cache" if cached else "none",
            "note": note}


def refresh(sports: list | None = None, ttl_min: float = TTL_MIN, store_rows: bool = True, force: bool = False,
            now: dt.datetime | None = None, budget_path: Path | None = None, latest_path: Path | None = None,
            status_path: Path | None = None, getter=None, schedule=None, db: Path | None = None) -> dict:
    """Fetch (or reuse) the active sports and store fresh live pulls. Fail-soft; returns a summary.

    Live Odds API calls only happen inside the Pacific sweep windows (morning 8:00-11:30 AM, pre-tip 3:00-5:30 PM)
    unless forced, only for sports with games still to start today, and only within the pace-guarded daily cap,
    keeping a pre-tip reserve during the morning window. Everything else reuses the saved rows (0 credits)."""
    sports = sports or list(SPORTS)
    bp, lp = Path(budget_path or BUDGET), Path(latest_path or LATEST)
    sp_path = Path(status_path or (CACHE / "odds_api_status.json"))
    now_pt = _pt_now(now)
    forced = force_enabled(force)
    win = window_of(now_pt)
    b = budget(bp)
    live_ok = configured()
    probe_res = None
    if live_ok and (win or forced) and needs_recovery_probe(b, now_pt):
        probe_res = probe_quota(b, budget_path=bp, getter=getter, now=now_pt)
    cap = daily_cap(b, now_pt)
    order = [s for s in PRIORITY if s in sports] + [s for s in sports if s not in PRIORITY]
    out = {"configured": live_ok, "sports": {}, "live": 0}
    plan = {"window": win or "outside", "forced": forced, "daily_cap": cap,
            "days_left_in_month": days_left_in_month(now_pt), "at_pt": now_pt.strftime("%Y-%m-%d %H:%M PT"),
            "games_left_today": {}, "schedule_source": {}}
    if probe_res is not None:
        plan["recovery_probe"] = probe_res
    to_store = {}
    results = {}

    # schedule check (free) only when a live call could happen at all
    left = {}
    if live_ok and (win or forced):
        for sp in order:
            try:
                n, src = (schedule(sp) if schedule is not None else
                          games_left_today(sp, now_pt, latest_path=lp))
            except Exception:
                n, src = None, "unknown"
            left[sp] = n
            plan["games_left_today"][sp] = n
            plan["schedule_source"][sp] = src
    active = [sp for sp in order if left.get(sp) is None or left.get(sp, 1) > 0]
    reserve = COST_PER_CALL * len(active) if (win == "morning" and not forced) else 0
    plan["pre_tip_reserve"] = reserve
    morning_limit = max(0, cap - reserve)

    for sp in order:
        res = None
        if live_ok and not (win or forced):
            res = _saved(sp, lp, "skipped: outside sweep windows (8:00-11:30 AM, 3:00-5:30 PM PT); saved rows reused")
        elif live_ok and sp in left and left[sp] == 0:
            res = _saved(sp, lp, "skipped: no games today")
        elif live_ok and win == "morning" and not forced:
            bb = budget(bp)
            cached = _read(lp).get(sp) or {}
            fresh = cached.get("events") is not None and _fresh(bb, sp, ttl_min)
            if not fresh and int(bb.get("daily_used", 0)) + COST_PER_CALL > morning_limit:
                res = _saved(sp, lp, f"skipped: morning reserve for the 3:30 PM PT pre-tip sweep "
                                    f"({bb.get('daily_used', 0)} used, morning limit {morning_limit} of {cap})")
        if res is None:
            try:
                res = fetch_sport(sp, ttl_min=ttl_min, budget_path=bp, latest_path=lp, getter=getter, cap=cap,
                                  now=now_pt, allow_probe=probe_res is None)
            except Exception as e:
                res = {"sport": sp, "events": [], "source": "none", "note": f"error ({type(e).__name__})"}
        results[sp] = res
    for sp in sports:
        res = results[sp]
        evs = res.get("events") or []
        out["sports"][sp] = {"source": res.get("source"), "note": res.get("note"), "events": len(evs),
                             "with_pinnacle": sum(1 for e in evs if "pinnacle" in e.get("books", {})),
                             "with_us_book": sum(1 for e in evs if any(k != "pinnacle" for k in e.get("books", {})))}
        if res.get("source") == "live":
            out["live"] += 1
            to_store[sp] = evs
    if store_rows and to_store:
        try:
            out["stored"] = store(to_store, db=db)
        except Exception as e:
            out["stored"] = {"error": type(e).__name__}
    b = budget(bp)
    out.update({"remaining": b.get("remaining"), "used": b.get("used"), "daily_used": b.get("daily_used"),
                "last_fetch": b.get("last_fetch"), "sweep_plan": plan})
    st = _read(sp_path)
    st.update(out)
    st["updated_at"] = _now()
    st["updated_epoch"] = time.time()
    _write(sp_path, st)
    return out


def status() -> dict:
    return _read(CACHE / "odds_api_status.json")


def latest_quotes(sport: str) -> list:
    """Most recent cached events for a sport (for pick_signals / best_bets enrichment)."""
    return (_read(LATEST).get(sport) or {}).get("events") or []
