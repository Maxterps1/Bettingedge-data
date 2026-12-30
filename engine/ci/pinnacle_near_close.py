#!/usr/bin/env python3
"""Near-close Pinnacle snapshots from the free public Pinnacle feed (added 2026-12-29).

Run by the 15-minute pregame workflow (GitHub Actions, free, no Odds API credits, runs without the locksAI box).
Only when a game of that sport starts within WINDOW_MIN minutes (or started < GRACE_MIN ago): fetch Pinnacle's public
guest odds (2 small requests per sport, same endpoints ci/reference_lines.py uses hourly), keep pre-match main lines,
and append them to engine/history/sharp_lines.sqlite table ref (book 'Pinnacle'), the same format the hourly job writes.
Those rows are the free-feed backup for Pinnacle closing-line value (betting_model/odds_api_tracking.py).

Polite: at most one snapshot per sport per MIN_GAP_MIN minutes, a normal browser User-Agent, no retries on 403/429.
Fail-soft: any error leaves the database as it was. Every row is also appended to
engine/history/pinnacle_near_close/<PT date>.jsonl so a binary merge that keeps another copy of the database can be
repaired by re-inserting (INSERT OR IGNORE).

  python ci/pinnacle_near_close.py --repo DATA_REPO [--sports nba,nhl] [--merge-only]
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
PT = ZoneInfo("America/Los_Angeles")
SPORTS = ["nba", "nhl", "ncaab", "nfl", "ncaaf"]
WINDOW_MIN = 75
GRACE_MIN = 0
MIN_GAP_MIN = 12
KEEP_DAYS = 45
SIDE_DIR = "history/pinnacle_near_close"
COLS = ("ts", "sport", "home", "away", "start", "book", "spread_home", "spread_odds", "spread_other_odds", "total",
        "over_odds", "under_odds", "ml_home", "ml_away")


def _ts(s):
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)
    except (TypeError, ValueError):
        return None


def _spread_num(text):
    import re
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*$", str(text or ""))
    return float(m.group(1)) if m else None


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None


def due_sports(now: dt.datetime, sports=None, fetch=None) -> list[str]:
    import urllib.request
    paths = {"nba": "basketball/nba", "ncaab": "basketball/mens-college-basketball&groups=50&limit=500",
             "nhl": "hockey/nhl", "nfl": "football/nfl", "ncaaf": "football/college-football&groups=80&limit=300"}
    out = []
    for sp in sports or SPORTS:
        if sp not in paths:
            continue
        starts = []
        for day in (now.astimezone(PT).date(), now.astimezone(PT).date() + dt.timedelta(days=1)):
            path = paths[sp]
            base, _, extra = path.partition("&")
            url = f"https://site.api.espn.com/apis/site/v2/sports/{base}/scoreboard?dates={day:%Y%m%d}" + (("&" + extra) if extra else "")
            try:
                if fetch is not None:
                    data = fetch(url)
                else:
                    with urllib.request.urlopen(urllib.request.Request(url, headers={"User-Agent": "Mozilla/5.0"}), timeout=15) as rr:
                        data = json.loads(rr.read().decode())
                for e in (data or {}).get("events", []):
                    t = _ts(e.get("date"))
                    if t is not None:
                        starts.append(t)
            except Exception:
                continue
        if any(-GRACE_MIN <= (s - now).total_seconds() / 60 <= WINDOW_MIN for s in starts):
            out.append(sp)
    return out


def _recent(db: Path, sport: str, now: dt.datetime) -> bool:
    try:
        con = sqlite3.connect(f"file:{db}?mode=ro", uri=True)
        row = con.execute("SELECT MAX(ts) FROM ref WHERE sport=? AND book='Pinnacle'", (sport,)).fetchone()
        con.close()
        t = _ts(row[0]) if row else None
        return t is not None and (now - t).total_seconds() / 60 < MIN_GAP_MIN
    except sqlite3.Error:
        return False


def fetch_rows(sport: str, now: dt.datetime, getter=None) -> list[tuple]:
    """Pre-match Pinnacle rows for games starting within the window. Raises on HTTP errors."""
    sys.path.insert(0, str(ROOT / "ci"))
    import reference_lines as rl
    if getter is None:
        import requests
        getter = requests.get

    def get(url, headers=None, timeout=20):
        r = getter(url, headers=headers, timeout=timeout)
        if getattr(r, "status_code", 200) != 200:
            raise RuntimeError(f"HTTP {r.status_code}")
        return r

    rows = rl.pinnacle(sport.upper(), get=get)
    ts = now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    out = []
    for r in rows:
        st = _ts(r.get("start"))
        if st is None:
            continue
        mins = (st - now).total_seconds() / 60
        if mins < 0 or mins > WINDOW_MIN:
            continue
        out.append((ts, sport, r["home"], r["away"], r.get("start", ""), "Pinnacle", _spread_num(r.get("spread")),
                    r.get("spread_odds") or None, r.get("spread_other_odds") or None, _f(r.get("total")),
                    r.get("over_odds") or None, r.get("under_odds") or None, r.get("moneyline_home") or None,
                    r.get("moneyline_away") or None))
    return out


def insert_rows(db: Path, rows: list[tuple]) -> int:
    if not rows:
        return 0
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db, timeout=30)
    con.execute("CREATE TABLE IF NOT EXISTS ref (ts TEXT, sport TEXT, home TEXT, away TEXT, start TEXT, book TEXT, "
                "spread_home REAL, spread_odds TEXT, spread_other_odds TEXT, total REAL, over_odds TEXT, under_odds TEXT, "
                "ml_home TEXT, ml_away TEXT, PRIMARY KEY (ts, sport, home, away, book))")
    before = con.total_changes
    con.executemany(f"INSERT OR IGNORE INTO ref VALUES ({','.join('?' * len(COLS))})", rows)
    n = con.total_changes - before
    con.commit()
    con.close()
    return n


def _side_path(repo: Path, now: dt.datetime) -> Path:
    return repo / "engine" / SIDE_DIR / f"{now.astimezone(PT).date().isoformat()}.jsonl"


def _engine_root(repo: Path) -> Path:
    """The data repo root holds engine/; the box engine root (/workspace/betting-model) holds history/ directly."""
    repo = Path(repo)
    return repo / "engine" if (repo / "engine" / "history").exists() or not (repo / "history").exists() else repo


def merge_side_files(repo: Path, now: dt.datetime | None = None) -> int:
    """Re-insert every saved near-close row (idempotent) and prune old side files."""
    now = now or dt.datetime.now(dt.timezone.utc)
    folder = _engine_root(repo) / SIDE_DIR
    rows = []
    for f in sorted(folder.glob("*.jsonl")) if folder.exists() else []:
        try:
            day = dt.date.fromisoformat(f.name[:10])
        except ValueError:
            continue
        if day < now.astimezone(PT).date() - dt.timedelta(days=KEEP_DAYS):
            try:
                f.unlink()
            except OSError:
                pass
            continue
        for line in f.read_text().splitlines():
            try:
                d = json.loads(line)
                rows.append(tuple(d.get(c) for c in COLS))
            except Exception:
                continue
    return insert_rows(_engine_root(repo) / "history" / "sharp_lines.sqlite", rows) if rows else 0


def run(repo: Path, sports: list[str] | None = None, now: dt.datetime | None = None, getter=None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    db = _engine_root(repo) / "history" / "sharp_lines.sqlite"
    summary = {"merged_back": merge_side_files(repo, now), "sports": {}}
    todo = sports if sports is not None else due_sports(now)
    for sp in todo:
        if sp not in SPORTS:
            continue
        if _recent(db, sp, now):
            summary["sports"][sp] = "skipped: Pinnacle snapshot under 12 min old"
            continue
        try:
            rows = fetch_rows(sp, now, getter)
        except Exception as e:
            summary["sports"][sp] = f"failed ({type(e).__name__}: {str(e)[:60]})"
            continue
        n = insert_rows(db, rows)
        if rows:
            p = _engine_root(repo) / SIDE_DIR / f"{now.astimezone(PT).date().isoformat()}.jsonl"
            p.parent.mkdir(parents=True, exist_ok=True)
            with open(p, "a") as fh:
                for r in rows:
                    fh.write(json.dumps(dict(zip(COLS, r))) + "\n")
        summary["sports"][sp] = {"games": len(rows), "inserted": n}
    return summary


STATUS_FILE = "history/pinnacle_snapshot_status.json"


def write_status(repo: Path, key: str, result) -> None:
    """Record the latest result of the near-close Pinnacle step / Odds API boost for health tracking. Never raises."""
    try:
        p = _engine_root(repo) / STATUS_FILE
        try:
            doc = json.loads(p.read_text())
        except Exception:
            doc = {}
        now = dt.datetime.now(dt.timezone.utc)
        entry = {"at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "result": result}
        failed = False
        if isinstance(result, dict):
            sports = result.get("sports")
            if isinstance(sports, dict):
                failed = any(str(v).startswith("failed") or "failed" in str(v) for v in sports.values())
            elif isinstance(sports, list):
                failed = False
            if result.get("error"):
                failed = True
        elif isinstance(result, str) and ("skipped (" in result or "failed" in result):
            failed = True
        entry["failed"] = failed
        if not failed:
            entry_ok = doc.get(key, {}).get("last_ok")
            entry["last_ok"] = entry["at"]
        else:
            entry["last_ok"] = doc.get(key, {}).get("last_ok")
        doc[key] = entry
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(doc, indent=1, sort_keys=True) + chr(10))
    except Exception:
        pass


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "."))
    ap.add_argument("--sports", default="")
    ap.add_argument("--merge-only", action="store_true")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    try:
        if a.merge_only:
            print("pinnacle_near_close merge:", merge_side_files(repo))
            return 0
        sports = [s for s in a.sports.split(",") if s] or None
        if sports is None:
            sports = due_sports(dt.datetime.now(dt.timezone.utc))
        if not sports:
            res = {"note": "no game near start", "merged_back": merge_side_files(repo)}
            print("pinnacle_near_close:", res)
            write_status(repo, "near_close_free_pinnacle", res)
            return 0
        res = run(repo, sports)
        print("pinnacle_near_close:", res)
        write_status(repo, "near_close_free_pinnacle", res)
    except Exception as e:
        print(f"pinnacle_near_close skipped ({type(e).__name__})")
        write_status(repo, "near_close_free_pinnacle", {"error": f"{type(e).__name__}: {str(e)[:80]}"})
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
