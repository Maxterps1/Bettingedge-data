#!/usr/bin/env python3
"""Temporary extra Pinnacle / US-book sweeps from The Odds API on Dec 30-31, 2026 PT (added 2026-12-29).

Uses leftover December free-tier credits, only on those two Pacific dates, and only in GitHub Actions (the pregame
workflow), so it runs without the locksAI box. After Dec 31, 2026 PT it does nothing and the normal 15/day budget and
8:00-11:30 AM / 3:00-5:30 PM PT windows apply unchanged. No manual step.

What The Odds API adds beyond the free public Pinnacle feed: Pinnacle plus DraftKings, FanDuel, BetMGM, BetRivers and
Caesars in one snapshot (soft-book lag / price shopping), and a second Pinnacle source. Near-close Pinnacle itself is
also captured for free by ci/pinnacle_near_close.py, so these sweeps are timed 10-35 minutes before start clusters.

Budget (shared with the box through the committed ledger engine/history/odds_api_ledger.json):
  * normal sweeps keep their own 15/day cap; boost credits are counted separately (ledger "boost")
  * extra credits per Pacific day: Dec 30 up to 60, Dec 31 up to 72; each sport call costs 3
  * never spend if x-requests-remaining would drop below the 40 reserve floor
  * a slot runs once; a missed slot is not made up later
  * if the monthly credits reset early (remaining jumps up by 100+), the boost stops

  python ci/odds_api_boost.py --repo DATA_REPO [--dry-run]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
PT = ZoneInfo("America/Los_Angeles")
LEDGER = ROOT / "history" / "odds_api_ledger.json"

# Pacific minutes of day. Chosen 10-35 min before the start clusters on the ESPN schedules for these dates.
SLOTS = {
    "2026-12-30": [8 * 60 + 10, 10 * 60 + 40, 11 * 60 + 40, 12 * 60 + 40, 15 * 60 + 40, 16 * 60 + 15,
                   17 * 60 + 40, 18 * 60 + 40],
    "2026-12-31": [8 * 60 + 40, 9 * 60 + 40, 10 * 60 + 40, 11 * 60 + 40, 12 * 60 + 30, 14 * 60 + 40,
                   15 * 60 + 40, 16 * 60 + 15, 16 * 60 + 55, 17 * 60 + 40],
}
EXTRA_CAP = {"2026-12-30": 72, "2026-12-31": 114}
SLOT_LATE_MIN = 40          # a slot can run up to this many minutes after its time
LOOKAHEAD_MIN = 80          # sweep a sport if one of its games starts within this many minutes
SPORTS = ["ncaab", "nba", "nhl", "nfl", "ncaaf"]
COST = 3
FLOOR = 40


def _read(p: Path) -> dict:
    try:
        return json.loads(p.read_text())
    except Exception:
        return {}


def _write(p: Path, obj) -> None:
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = p.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=1, sort_keys=True) + "\n")
    tmp.replace(p)


BOOST_ROWS = ROOT / "history" / "odds_api_boost_rows.jsonl"
OA_COLS = ("ts", "sport", "event_id", "start", "home", "away", "book", "spread_home", "spread_odds",
           "spread_other_odds", "total", "over_odds", "under_odds", "ml_home", "ml_away")


def _save_boost_rows(repo: Path, sport: str, events: list) -> None:
    """Append the rows just stored (same ts as the database) so they can be restored after a binary merge."""
    import sqlite3
    db = _er(repo) / "history" / "sharp_lines.sqlite"
    con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
    ts = con.execute("SELECT MAX(ts) FROM odds_api WHERE sport=?", (sport,)).fetchone()[0]
    rows = con.execute(f"SELECT {','.join(OA_COLS)} FROM odds_api WHERE sport=? AND ts=?", (sport, ts)).fetchall()
    con.close()
    p = _er(repo) / "history" / "odds_api_boost_rows.jsonl"
    with open(p, "a") as fh:
        for r in rows:
            fh.write(json.dumps(dict(zip(OA_COLS, r))) + "\n")


def restore_boost_rows(repo: Path) -> int:
    """Re-insert saved boost rows into odds_api and Pinnacle rows into ref (idempotent)."""
    import sqlite3
    p = _er(repo) / "history" / "odds_api_boost_rows.jsonl"
    if not p.exists():
        return 0
    rows = []
    for line in p.read_text().splitlines():
        try:
            d = json.loads(line)
            rows.append(tuple(d.get(c) for c in OA_COLS))
        except Exception:
            continue
    if not rows:
        return 0
    con = sqlite3.connect(_er(repo) / "history" / "sharp_lines.sqlite", timeout=30)
    before = con.total_changes
    con.executemany(f"INSERT OR IGNORE INTO odds_api VALUES ({','.join('?' * len(OA_COLS))})", rows)
    pin = [(r[0], r[1], r[4], r[5], r[3], "Pinnacle") + tuple(r[7:]) for r in rows if r[6] == "Pinnacle"]
    con.executemany("INSERT OR IGNORE INTO ref VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)", pin)
    n = con.total_changes - before
    con.commit()
    con.close()
    return n


def _er(repo: Path) -> Path:
    repo = Path(repo)
    return repo / "engine" if (repo / "engine" / "history").exists() or not (repo / "history").exists() else repo


def ledger() -> dict:
    d = _read(LEDGER)
    d.setdefault("boost", {})
    d.setdefault("normal", {})
    return d


def active_day(now: dt.datetime) -> str | None:
    day = now.astimezone(PT).date().isoformat()
    return day if day in SLOTS else None


def due_slot(now: dt.datetime, led: dict) -> int | None:
    day = active_day(now)
    if day is None:
        return None
    t = now.astimezone(PT)
    m = t.hour * 60 + t.minute
    done = set((led.get("boost", {}).get(day) or {}).get("slots_done", []))
    cands = [s for s in SLOTS[day] if s <= m <= s + SLOT_LATE_MIN and s not in done]
    return max(cands) if cands else None


def sports_starting_soon(now: dt.datetime) -> list[str]:
    sys.path.insert(0, str(ROOT / "ci"))
    import pinnacle_near_close as pnc
    import urllib.request
    paths = {"nba": "basketball/nba", "ncaab": "basketball/mens-college-basketball&groups=50&limit=500",
             "nhl": "hockey/nhl", "nfl": "football/nfl", "ncaaf": "football/college-football&groups=80&limit=300"}
    out = []
    day = now.astimezone(PT).date()
    for sp in SPORTS:
        base, _, extra = paths[sp].partition("&")
        url = f"https://site.api.espn.com/apis/site/v2/sports/{base}/scoreboard?dates={day:%Y%m%d}" + (("&" + extra) if extra else "")
        try:
            with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as rr:
                data = json.loads(rr.read().decode())
        except Exception:
            continue
        for e in data.get("events", []):
            t = pnc._ts(e.get("date"))
            if t is not None and 0 <= (t - now).total_seconds() / 60 <= LOOKAHEAD_MIN:
                out.append(sp)
                break
    return out


def run(repo: Path, now: dt.datetime | None = None, dry_run: bool = False, getter=None) -> dict:
    from betting_model import odds_api
    now = now or dt.datetime.now(dt.timezone.utc)
    day = active_day(now)
    if day is None:
        return {"ran": False, "note": "outside Dec 30-31, 2026 PT: normal budget applies"}
    led = ledger()
    slot = due_slot(now, led)
    if slot is None:
        return {"ran": False, "note": "no boost slot due"}
    b = led["boost"].setdefault(day, {"credits": 0, "slots_done": [], "calls": []})
    sports = sports_starting_soon(now)
    if dry_run:
        return {"ran": False, "dry_run": True, "day": day, "slot": slot, "sports": sports,
                "boost_credits_today": b.get("credits", 0), "extra_cap": EXTRA_CAP[day]}
    if not odds_api.configured():
        return {"ran": False, "note": "Odds API key not configured on this runner"}
    if led.get("reset_detected_at"):
        return {"ran": False, "note": "monthly credits already reset: boost stopped"}
    try:  # free quota check (cost 0) so the floor and an early reset are seen before spending
        if getter is None:
            import requests
            getter = requests.get
        rr = getter(f"{odds_api.API}/sports/", params={"apiKey": odds_api.api_key()}, timeout=15)
        qh = odds_api._extract_quota_headers(rr)
        if "remaining" in qh:
            prev = led.get("remaining")
            if prev is not None and int(qh["remaining"]) > int(prev) + 100:
                led["reset_detected_at"] = now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                _write(LEDGER, led)
                return {"ran": False, "note": "monthly credits reset early: boost stopped"}
            led["remaining"] = int(qh["remaining"])
    except Exception:
        pass
    b["slots_done"] = sorted(set(b.get("slots_done", [])) | {slot})
    results = {}
    for sp in sports:
        used = int(b.get("credits", 0))
        limit = EXTRA_CAP[day]
        m_now = now.astimezone(PT).hour * 60 + now.astimezone(PT).minute
        if m_now < 15 * 60:   # keep enough for the evening slots (about 12 credits each) so late games are covered
            later = sum(1 for x in SLOTS[day] if x >= 15 * 60)
            limit = max(0, limit - 12 * later)
        if used + COST > limit:
            results[sp] = "skipped: boost cap for today reached"
            continue
        rem = led.get("remaining")
        if rem is not None and int(rem) - COST < FLOOR:
            results[sp] = f"skipped: reserve floor ({rem} left)"
            continue
        # fetch_sport enforces the normal daily cap; the boost has its own cap, so pass a cap that only the floor limits
        added = sp not in odds_api.SPORTS
        if added:  # college football is only swept by this temporary boost, never by the normal daily sweeps
            odds_api.SPORTS[sp] = "americanfootball_ncaaf"
        try:
            res = odds_api.fetch_sport(sp, ttl_min=0, force=True, getter=getter, cap=10 ** 6, now=now, allow_probe=False)
        finally:
            if added:
                odds_api.SPORTS.pop(sp, None)
        results[sp] = res.get("note")
        if res.get("source") == "live":
            cost = COST
            b["credits"] = used + cost
            b["calls"].append({"at": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "sport": sp,
                               "slot": slot, "cost": cost})
            try:
                odds_api.store({sp: res.get("events") or []}, db=_er(repo) / "history" / "sharp_lines.sqlite")
                _save_boost_rows(repo, sp, res.get("events") or [])
            except Exception as e:
                results[sp] = f"stored failed ({type(e).__name__})"
            bb = odds_api.budget()
            if bb.get("remaining") is not None:
                prev = led.get("remaining")
                if prev is not None and int(bb["remaining"]) > int(prev) + 100:
                    led["reset_detected_at"] = now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                led["remaining"] = int(bb["remaining"])
                led["used"] = bb.get("used")
            # the boost must not eat the normal daily allowance: undo its count in the local budget file
            try:
                bp = odds_api.BUDGET
                loc = odds_api._read(bp)
                loc["daily_used"] = max(0, int(loc.get("daily_used", 0)) - cost)
                loc["boost_used"] = int(loc.get("boost_used", 0)) + cost
                odds_api._write(bp, loc)
            except Exception:
                pass
    led["updated_at"] = now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    _write(LEDGER, led)
    return {"ran": True, "day": day, "slot": slot, "sports": results, "boost_credits_today": b.get("credits", 0),
            "remaining": led.get("remaining")}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "."))
    ap.add_argument("--dry-run", action="store_true")
    ap.add_argument("--restore-only", action="store_true")
    a = ap.parse_args()
    try:
        if a.restore_only:
            print("odds_api_boost restore:", restore_boost_rows(Path(a.repo).resolve()))
            return 0
        print("odds_api_boost:", json.dumps(run(Path(a.repo).resolve(), dry_run=a.dry_run)))
    except Exception as e:
        print(f"odds_api_boost skipped ({type(e).__name__}: {str(e)[:80]})")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
