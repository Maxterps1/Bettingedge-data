"""NCAAB first-half total leans: TRACKING ONLY (added 2026-12-15, weak-markets check, weak_markets_backtest.py).

Rule being tracked: the first-half total looks out of line with the full-game total. Expected 1H total = ratio x full-game total
(ratio fit on 2025-26 NCAAB, history/weak_markets.json); when the posted 1H total is at least 1 point away, lean Over (1H total
too low) or Under (too high). Backtest: 2025-26 +0.1% ROI (662 bets), 2026-27 +8.1% ROI (386 bets, 95% interval -1.1% to +17%): not
proven. Lines are free: Action Network's public scoreboard with periods=firsthalf (consensus). Graded from the same feed's linescore.
Imported into history/tracking.sqlite as source "first_half_lean" (market "first_half_total"), shown only in results.json
scorecard.categories.first_half_leans with status "tracking only". Never a pick, never in the main record.
"""
from __future__ import annotations

import datetime as dt
import json
from zoneinfo import ZoneInfo

import pandas as pd

from .config import ROOT
from .fetch import get_json

PT = ZoneInfo("America/Los_Angeles")
SOURCE = "first_half_lean"
URL = "https://api.actionnetwork.com/web/v2/scoreboard/ncaab?bookIds=15&date={d}&periods=firsthalf,event&division=D1"
MIN_INCONSISTENCY = 1.0
DEFAULT_RATIO = 0.472
WEAK = ROOT / "history" / "weak_markets.json"


def ratio() -> float:
    try:
        return float(json.loads(WEAK.read_text())["first_half"]["ncaab"]["line_inconsistency"]["ratio_total"])
    except Exception:
        return DEFAULT_RATIO


def _games(d: dt.date, today: dt.date) -> list[dict]:
    age = None if d < today - dt.timedelta(days=1) else 600
    j = get_json(URL.format(d=f"{d:%Y%m%d}"), "an_ncaab_1h", max_age_s=age, source="Action Network ncaab first half") or {}
    return j.get("games", [])


def _odds(g: dict) -> tuple[dict, dict]:
    lo = (g.get("boxscore") or {}).get("latest_odds") or {}
    return lo.get("game") or {}, lo.get("firsthalf") or {}


def log_today(now: dt.datetime | None = None) -> int:
    """Log every qualifying pregame NCAAB game (today and tomorrow, Pacific) once. Returns the number of new rows."""
    from . import tracking
    now = now or dt.datetime.now(dt.timezone.utc)
    today = now.astimezone(PT).date()
    r = ratio()
    n = 0
    for d in (today, today + dt.timedelta(days=1)):
        for g in _games(d, today):
            if str(g.get("status")) != "scheduled":
                continue
            try:
                st = dt.datetime.fromisoformat(str(g["start_time"]).replace("Z", "+00:00"))
            except (KeyError, ValueError):
                continue
            if st <= now:
                continue
            full, fh = _odds(g)
            if not full.get("total") or not fh.get("total"):
                continue
            inc = r * float(full["total"]) - float(fh["total"])
            if abs(inc) < MIN_INCONSISTENCY:
                continue
            over = inc > 0
            teams = {t["id"]: t for t in g.get("teams", [])}
            h, a = teams.get(g.get("home_team_id")), teams.get(g.get("away_team_id"))
            if not h or not a:
                continue
            price = fh.get("over") if over else fh.get("under")
            n += tracking.add({
                "key": f"fh|{g['id']}", "source": SOURCE, "date": st.astimezone(PT).date().isoformat(), "sport": "ncaab",
                "an_id": g["id"], "game": f"{a['full_name']} at {h['full_name']}", "market": "first_half_total",
                "toward": "over" if over else "under", "side_text": f"1H {'Over' if over else 'Under'} {fh['total']:g}",
                "line": float(fh["total"]), "price": float(price) if price and abs(float(price)) >= 100 else -110.0,
                "detected_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
                "tags": json.dumps({"full_total": full["total"], "ratio": r, "inconsistency": round(inc, 2)}),
                "note": "first-half total lean (unproven, tracking only)"})
    return n


def settle(today: dt.date) -> int:
    from . import tracking
    con = tracking.connect()
    df = pd.read_sql("SELECT * FROM tracked WHERE source=? AND result IS NULL", con, params=[SOURCE])
    cache, n = {}, 0
    for r in df.itertuples(index=False):
        try:
            day = dt.date.fromisoformat(str(r.date)[:10])
            if day >= today:
                continue
            for dd in (day, day + dt.timedelta(days=1)):
                if dd not in cache:
                    cache[dd] = {g["id"]: g for g in _games(dd, today)}
            g = cache[day].get(int(r.an_id)) or cache[day + dt.timedelta(days=1)].get(int(r.an_id))
            if not g or str(g.get("status")) != "complete":
                continue
            ls = (g.get("boxscore") or {}).get("linescore") or []
            if not ls:
                continue
            pts = (ls[0].get("home_points") or 0) + (ls[0].get("away_points") or 0)
            v = (pts - r.line) * (1 if r.toward == "over" else -1)
            res = "P" if abs(v) < 1e-9 else ("W" if v > 0 else "L")
            _, fh = _odds(g)
            con.execute("UPDATE tracked SET result=?, units=?, settled_at=?, close_line=?, note=? WHERE key=?",
                        (res, tracking._units(res, r.price), dt.datetime.now(PT).isoformat(timespec="seconds"),
                         fh.get("total"), f"first half total {pts:g}", r.key))
            n += 1
        except Exception as e:   # one bad row never blocks the rest
            print(f"first half settle skipped {r.key}: {e!r}")
    con.commit()
    con.close()
    return n
