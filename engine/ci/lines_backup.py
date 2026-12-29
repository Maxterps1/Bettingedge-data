#!/usr/bin/env python3
"""Carry the GitHub Actions backup's line snapshots (history/lines.sqlite: per-book snaps + consensus cons) back to the
box, so line-move history, move samples and backtests have no gap for the time locksAI was offline.

  python ci/lines_backup.py export --repo DATA_REPO   (Actions, end of every job) rows newer than the last box commit
                                                      minus 2 h -> engine/history/backup_lines.json.gz (overwritten)
  python ci/lines_backup.py import [--file F]          (box, catch-up) INSERT OR IGNORE into history/lines.sqlite

lines.sqlite itself lives only in the Actions cache (not committed); this file is small (offline window only).
"""
from __future__ import annotations

import argparse
import datetime as dt
import gzip
import io
import json
import sqlite3
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

from betting_model.linehistory import BOOK_COLS, CONS_COLS  # noqa: E402

FILE = ROOT / "history" / "backup_lines.json.gz"
MAX_DAYS = 7


def export(repo: Path, db: Path | None = None, out: Path = FILE, now: dt.datetime | None = None) -> dict:
    import gate
    from betting_model import linehistory
    db = db or linehistory.DB
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        box = gate.last_box_commit(repo)
    except Exception:
        box = None
    since = max((box or now) - dt.timedelta(hours=2), now - dt.timedelta(days=MAX_DAYS))
    since_s = since.strftime("%Y-%m-%dT%H:%M:%SZ")
    doc = {"since": since_s, "exported_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"), "cons_cols": CONS_COLS,
           "book_cols": BOOK_COLS, "cons": [], "snaps": []}
    if db.exists():
        con = sqlite3.connect(db)
        doc["cons"] = [list(r) for r in con.execute(f"SELECT {','.join(CONS_COLS)} FROM cons WHERE ts >= ? ORDER BY ts", (since_s,))]
        doc["snaps"] = [list(r) for r in con.execute(f"SELECT {','.join(BOOK_COLS)} FROM snaps WHERE ts >= ? ORDER BY ts", (since_s,))]
        con.close()
    buf = io.BytesIO()
    with gzip.GzipFile(fileobj=buf, mode="wb", mtime=0) as g:      # mtime 0: same rows -> same bytes -> no commit
        g.write(json.dumps(doc, separators=(",", ":")).encode())
    out.parent.mkdir(parents=True, exist_ok=True)
    # This gzip snapshot is rewritten on most backup commits and is most of the data repo's growth.
    # Keep the previous export for up to 6 hours: it still holds the same rolling window, and the next
    # export includes every row added meanwhile, so catch-up loses nothing.
    if out.exists():
        try:
            prev = load(out)
            prev_at = dt.datetime.fromisoformat(str(prev.get("exported_at", "")).replace("Z", "+00:00"))
            if (now - prev_at).total_seconds() < 6 * 3600 and prev.get("since") == since_s:
                return {"since": since_s, "cons": len(prev.get("cons") or []), "snaps": len(prev.get("snaps") or []),
                        "skipped": "exported less than 6 hours ago"}
        except Exception:
            pass
    if not out.exists() or out.read_bytes() != buf.getvalue():
        out.write_bytes(buf.getvalue())
    return {"since": since_s, "cons": len(doc["cons"]), "snaps": len(doc["snaps"])}


def load(path: Path = FILE) -> dict:
    with gzip.open(path, "rb") as g:
        return json.loads(g.read())


def import_rows(path: Path = FILE, db: Path | None = None) -> dict:
    from betting_model import linehistory
    if not path.exists():
        return {"cons": 0, "snaps": 0, "note": "no backup line file"}
    doc = load(path)
    if db is not None:
        linehistory.DB = db
    con = linehistory.connect()
    n = {}
    for tbl, cols in (("cons", doc["cons_cols"]), ("snaps", doc["book_cols"])):
        before = con.execute(f"SELECT count(*) FROM {tbl}").fetchone()[0]
        con.executemany(f"INSERT OR IGNORE INTO {tbl} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", doc[tbl])
        n[tbl] = con.execute(f"SELECT count(*) FROM {tbl}").fetchone()[0] - before
    con.commit()
    con.close()
    ts = [r[0] for r in doc["cons"]]
    n.update(since=doc.get("since"), first=min(ts) if ts else None, last=max(ts) if ts else None,
             snapshot_times=sorted(set(ts)))
    return n


def import_near_close(repo: Path, db: Path | None = None) -> dict:
    """Merge the Actions near-close snapshot files (engine/history/near_close/*.json.gz) into history/lines.sqlite (INSERT OR IGNORE)."""
    import glob
    from betting_model import linehistory
    if db is not None:
        linehistory.DB = db
    con = linehistory.connect()
    n = {"files": 0, "cons": 0, "snaps": 0}
    for f in sorted(glob.glob(str(Path(repo) / "engine" / "history" / "near_close" / "*.json.gz"))):
        try:
            doc = load(Path(f))
        except Exception:
            continue
        n["files"] += 1
        for tbl, cols in (("cons", doc["cons_cols"]), ("snaps", doc["book_cols"])):
            before = con.execute(f"SELECT count(*) FROM {tbl}").fetchone()[0]
            con.executemany(f"INSERT OR IGNORE INTO {tbl} ({','.join(cols)}) VALUES ({','.join('?' * len(cols))})", doc[tbl])
            n[tbl] += con.execute(f"SELECT count(*) FROM {tbl}").fetchone()[0] - before
    con.commit()
    con.close()
    return n


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "import", "import-near-close"])
    ap.add_argument("--repo", default=".")
    ap.add_argument("--file", default=str(FILE))
    a = ap.parse_args()
    if a.cmd == "import-near-close":
        print("near-close import:", import_near_close(Path(a.repo)))
        return 0
    if a.cmd == "export":
        print("backup lines export:", export(Path(a.repo), out=Path(a.file)))
    else:
        r = import_rows(Path(a.file))
        r.pop("snapshot_times", None)
        print("backup lines import:", r)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
