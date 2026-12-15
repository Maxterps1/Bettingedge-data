"""closing.json (added 2026-12-15): the last consensus line and price we saw before each game started, so a user-logged bet on
the site can be compared with the closing number (beat the close). Built from the near-close snapshots
(engine/history/near_close/*.json.gz, taken about every 15 minutes inside the last 3 hours before a game) and, on the box,
history/lines.sqlite. Games from the last 3 days. Field list: PICKS_FORMAT.md. Free sources only (Action Network's public JSON).
"""
from __future__ import annotations

import datetime as dt
import glob
import gzip
import json
import sqlite3
import statistics
from pathlib import Path

from .feed import CLOSING_KEYS, now_utc_iso, plain, tip_time

DAYS = 3
NOTE = ("Last consensus line and price before the game started. snapshot_at is when we saw it and minutes_before_start how close "
        "that was to the start; a close taken more than 30 minutes early is only approximate. Missing numbers are null.")


def _iso(s):
    return dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))


def _num(v):
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


def _price(v):
    f = _num(v)
    return f if f is not None and abs(f) >= 100 else None


def load_file_rows(files: list[str]) -> tuple[list[dict], dict]:
    """cons rows as dicts and book rows keyed (ts, sport, an_id) from near-close files."""
    cons, books = [], {}
    for f in files:
        try:
            with gzip.open(f, "rt") as g:
                doc = json.load(g)
        except Exception:
            continue
        cc, bc = doc.get("cons_cols", []), doc.get("book_cols", [])
        cons += [dict(zip(cc, r)) for r in doc.get("cons", [])]
        for r in doc.get("snaps", []):
            d = dict(zip(bc, r))
            books.setdefault((d["ts"], d["sport"], d["an_id"]), []).append(d)
    return cons, books


def build(repo: Path, lines_db: Path | None = None, now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    since = now - dt.timedelta(days=DAYS)
    files = sorted(glob.glob(str(Path(repo) / "engine" / "history" / "near_close" / "*.json.gz")))[-(DAYS + 2):]
    cons, books = load_file_rows(files)
    if lines_db and Path(lines_db).exists():
        con = sqlite3.connect(lines_db)
        con.row_factory = sqlite3.Row
        lo = (since - dt.timedelta(hours=6)).strftime("%Y-%m-%dT%H:%M:%SZ")
        rows = [dict(r) for r in con.execute("SELECT * FROM cons WHERE start_utc >= ? AND ts >= ?", (since.strftime("%Y-%m-%dT%H:%M:%SZ"), lo))]
        cons += rows
        for r in con.execute("SELECT ts, sport, an_id, book, over_odds, under_odds FROM snaps WHERE ts >= ?", (lo,)):
            d = dict(r)
            books.setdefault((d["ts"], d["sport"], d["an_id"]), []).append(d)
        con.close()
    best: dict = {}
    for r in cons:
        try:
            start = _iso(r["start_utc"])
            ts = _iso(r["ts"])
        except Exception:
            continue
        if not (since <= start <= now) or ts > start:
            continue
        if r.get("spread_home") is None and r.get("total") is None and r.get("ml_home") is None:
            continue
        k = (r["sport"], r["an_id"])
        if k not in best or ts > best[k][0]:
            best[k] = (ts, start, r)
    games = []
    for (sport, an_id), (ts, start, r) in sorted(best.items(), key=lambda kv: kv[1][1]):
        bk = books.get((r["ts"], sport, an_id), [])
        ov = [b["over_odds"] for b in bk if _price(b.get("over_odds"))]
        un = [b["under_odds"] for b in bk if _price(b.get("under_odds"))]
        g = {"sport": str(sport).upper(), "game": plain(f"{r['away']} at {r['home']}"), "start_time": tip_time(r["start_utc"]) or "",
             "snapshot_at": ts.strftime("%Y-%m-%dT%H:%M:%SZ"), "minutes_before_start": round((start - ts).total_seconds() / 60),
             "books_quoted": int(r.get("n_books") or 0),
             "close_spread_home": _num(r.get("spread_home")), "close_spread_odds_home": _price(r.get("spread_odds_home")),
             "close_spread_odds_away": _price(r.get("spread_odds_away")), "close_total": _num(r.get("total")),
             "close_over_odds": statistics.median(ov) if ov else None, "close_under_odds": statistics.median(un) if un else None,
             "close_ml_home": _price(r.get("ml_home")), "close_ml_away": _price(r.get("ml_away")),
             "close_win_prob_home": None if _num(r.get("p_home")) is None else round(float(r["p_home"]), 4)}
        games.append({k: g[k] for k in CLOSING_KEYS})
    return {"updated_at": now_utc_iso(), "note": NOTE, "games": games}
