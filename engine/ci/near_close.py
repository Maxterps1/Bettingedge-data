#!/usr/bin/env python3
"""Near-close odds snapshots (added 2026-12-15), run by the pregame workflow every 15 minutes (GitHub Actions, free).

  python ci/near_close.py --due [--window 190]   stdlib only: is any NBA/NHL/NCAAB/NFL/NCAAF game starting within the window?
                                                 prints snap=true|false and snap_sports=<csv> (also to $GITHUB_OUTPUT)
  python ci/near_close.py --repo DATA_REPO       snapshot those games (Action Network public scoreboard, no login), save the
                                                 rows to engine/history/near_close/<PT date>.json.gz, rewrite closing.json

Within about 3 hours of a game's start every run stores the consensus line and every book's line (the same rows
history/lines.sqlite keeps), so beat-the-close, the bet-now-or-wait predictor and the timing guide see the late movement.
Files are small (gzip, one per Pacific date) and the box merges them into lines.sqlite (ci/lines_backup.py import-near-close).
Files older than KEEP_DAYS are pruned. Free sources only.
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import json
import os
import sys
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo


def _atomic_write(path, text):
    """Write via a temp file and rename, so a crash or a concurrent reader never sees a half-written feed."""
    import os as _os
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    _os.replace(tmp, path)

ROOT = Path(__file__).resolve().parent.parent
PT = ZoneInfo("America/Los_Angeles")
SPORTS = ["nba", "nhl", "ncaab", "nfl", "ncaaf"]
WINDOW_MIN = 190          # snapshot games starting within this many minutes (about 3 hours)
GRACE_MIN = 5             # ... and up to this many minutes after the start (the last pre-tip snapshot is the close)
KEEP_DAYS = 30
UA = {"User-Agent": "Mozilla/5.0 (personal research model; contact: none)"}
DIVISION = {"ncaab": "&division=D1", "ncaaf": "&division=FBS"}


def _url(sport: str, d: dt.date) -> str:
    return (f"https://api.actionnetwork.com/web/v2/scoreboard/{sport}?bookIds=15&date={d:%Y%m%d}&periods=event"
            + DIVISION.get(sport, ""))


def _get(url: str, timeout: int = 20):
    req = urllib.request.Request(url, headers=UA)
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return json.loads(r.read().decode())


def due_sports(now: dt.datetime, window: int = WINDOW_MIN, fetch=_get) -> list[str]:
    """Sports with a scheduled game starting in [now - GRACE, now + window] (stdlib, one small request per sport and day)."""
    out = []
    today = now.astimezone(PT).date()
    for sp in SPORTS:
        hit = False
        for d in (today, today + dt.timedelta(days=1)):
            try:
                j = fetch(_url(sp, d))
            except Exception:
                continue
            for g in (j or {}).get("games", []):
                try:
                    st = dt.datetime.fromisoformat(str(g.get("start_time")).replace("Z", "+00:00"))
                except ValueError:
                    continue
                if str(g.get("status")).lower() in ("scheduled", "") and -GRACE_MIN <= (st - now).total_seconds() / 60 <= window:
                    hit = True
                    break
            if hit:
                break
        if hit:
            out.append(sp)
    return out


def _merge(path: Path, cons: list, snaps: list, cons_cols: list, book_cols: list) -> tuple[int, int]:
    old = {"cons": [], "snaps": []}
    if path.exists():
        try:
            with gzip.open(path, "rt") as g:
                old = json.load(g)
        except Exception:
            pass
    ck = {(r[0], r[1], r[2]): r for r in old.get("cons", [])}
    bk = {(r[0], r[1], r[2], r[3]): r for r in old.get("snaps", [])}
    for r in cons:
        ck[(r[0], r[1], r[2])] = r
    for r in snaps:
        bk[(r[0], r[1], r[2], r[3])] = r
    doc = {"cons_cols": cons_cols, "book_cols": book_cols, "cons": sorted(ck.values(), key=lambda r: (r[0], r[1], r[2])),
           "snaps": sorted(bk.values(), key=lambda r: (r[0], r[1], r[2], r[3]))}
    path.parent.mkdir(parents=True, exist_ok=True)
    with open(path, "wb") as fh, gzip.GzipFile(filename="", fileobj=fh, mode="wb", mtime=0) as g:
        g.write(json.dumps(doc, separators=(",", ":")).encode())
    return len(doc["cons"]), len(doc["snaps"])


def snapshot(repo: Path, now: dt.datetime, sports: list[str], window: int = WINDOW_MIN) -> dict:
    sys.path.insert(0, str(ROOT))
    from betting_model import closing, linehistory
    from betting_model.markets import day_snapshots
    ts = now.strftime("%Y-%m-%dT%H:%M:%SZ")
    today = now.astimezone(PT).date()
    snaps = []
    for sp in sports:
        for d in (today, today + dt.timedelta(days=1)):
            try:
                for s in day_snapshots(sp, d, today):
                    try:
                        st = dt.datetime.fromisoformat(str(s.get("start_utc")).replace("Z", "+00:00"))
                    except ValueError:
                        continue
                    if s.get("status") in ("scheduled", None) and -GRACE_MIN <= (st - now).total_seconds() / 60 <= window:
                        snaps.append(s)
            except Exception as e:
                print(f"near_close: {sp} {d} skipped: {e!r}")
    seen, uniq = set(), []
    for s in snaps:
        if (s["sport"], s["an_id"]) not in seen:
            seen.add((s["sport"], s["an_id"]))
            uniq.append(s)
    cons, snaprows = linehistory.rows_for(ts, uniq)
    folder = Path(repo) / "engine" / "history" / "near_close"
    n = _merge(folder / f"{today.isoformat()}.json.gz", cons, snaprows, linehistory.CONS_COLS, linehistory.BOOK_COLS) if uniq else (0, 0)
    for f in sorted(folder.glob("*.json.gz")):          # prune
        try:
            if dt.date.fromisoformat(f.name[:10]) < today - dt.timedelta(days=KEEP_DAYS):
                f.unlink()
        except ValueError:
            pass
    doc = closing.build(Path(repo), None, now)
    doc = carry_published_closes(Path(repo) / "closing.json", doc, now)
    _atomic_write(Path(repo) / "closing.json", json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    return {"games": len(uniq), "file_rows": n, "closing_games": len(doc["games"])}


def _start_utc(g: dict):
    try:
        t = dt.datetime.fromisoformat(str(g.get("start_time")))
    except ValueError:
        return None
    return (t if t.tzinfo else t.replace(tzinfo=PT)).astimezone(dt.timezone.utc)


def carry_published_closes(path: Path, doc: dict, now: dt.datetime, days: int = 3) -> dict:
    """Dec 15 2026 audit: the Actions runner has no lines.sqlite, so closing.build() only knows the near-close files and a
    snapshot run replaced the box's closing.json (about 200 games from the last 3 days) with a handful of rows. Keep every
    game already published that started within the last <days> days and is not rebuilt in this run."""
    try:
        old = json.loads(Path(path).read_text()).get("games") or []
    except Exception:
        return doc
    have = {(g.get("sport"), g.get("game")) for g in doc.get("games", [])}
    cut = now - dt.timedelta(days=days)
    keep = [g for g in old if (g.get("sport"), g.get("game")) not in have and _start_utc(g) and cut <= _start_utc(g) <= now]
    if not keep:
        return doc
    merged = sorted(keep + list(doc.get("games", [])), key=lambda g: _start_utc(g) or now)
    return {**doc, "games": merged}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--due", action="store_true")
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "."))
    ap.add_argument("--window", type=int, default=WINDOW_MIN)
    ap.add_argument("--sports", default="")
    a = ap.parse_args()
    now = dt.datetime.now(dt.timezone.utc)
    if a.due:
        sp = due_sports(now, a.window)
        print(f"near-close snapshots due for: {sp}" if sp else "no game within the near-close window")
        out = os.environ.get("GITHUB_OUTPUT")
        if out:
            with open(out, "a") as f:
                f.write(f"snap={'true' if sp else 'false'}\nsnap_sports={','.join(sp)}\n")
        return 0
    sports = [s for s in a.sports.split(",") if s] or SPORTS
    print("near_close:", snapshot(Path(a.repo), now, sports, a.window))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
