#!/usr/bin/env python3
"""Write manifest.json into the data repo: one small file the site can poll instead of every feed.

  python manifest.py [--repo /workspace/bettingedge-data-repo]

For each feed: file name, updated_at (UTC, from the feed), a short content version (sha1 prefix: unchanged version = no
need to refetch), size in bytes, row count, how often it should refresh (expected_refresh_minutes) and whether it is
overdue (status fresh / stale, judged at generation time; the site can recompute from updated_at). The file is only
rewritten when something changed, so it does not add commits on its own. Never runs git.
"""
import argparse
import datetime as dt
import hashlib
import json
import os
from pathlib import Path

# minutes between expected refreshes (see proposed routine design); a feed is "stale" after 2x this
CADENCE = {"games.json": 180, "football_week.json": 180, "lookahead.json": 360, "odds_check.json": 180, "injuries.json": 180,
           "player_props.json": 180, "model.json": 180, "ufc.json": 180, "results.json": 180,
           "moves.json": 60, "public.json": 60, "health.json": 60, "picks.json": 1440, "status.json": 1440, "pregame.json": 15, "closing.json": 1440}
ROWS = ("games", "props", "moves", "picks", "events", "sources")


def build(repo: Path, now: dt.datetime | None = None) -> dict:
    now = now or dt.datetime.now(dt.timezone.utc)
    feeds = []
    for p in sorted(repo.glob("*.json")):
        if p.name == "manifest.json":
            continue
        raw = p.read_bytes()
        try:
            d = json.loads(raw)
        except Exception:
            feeds.append({"file": p.name, "status": "invalid json", "bytes": len(raw)})
            continue
        ua = d.get("updated_at") if isinstance(d, dict) else None
        rows = next((len(d[k]) for k in ROWS if isinstance(d, dict) and isinstance(d.get(k), list)), None)
        cad = CADENCE.get(p.name)
        status, age = "unknown", None
        if ua:
            try:
                age = round((now - dt.datetime.fromisoformat(ua.replace("Z", "+00:00"))).total_seconds() / 60)
                status = "fresh" if cad is None or age <= 2 * cad else "stale"
            except ValueError:
                status = "bad updated_at"
        feeds.append({"file": p.name, "updated_at": ua or "", "version": hashlib.sha1(raw).hexdigest()[:12],
                      "bytes": len(raw), "rows": rows, "expected_refresh_minutes": cad,
                      "age_minutes_at_generation": age, "status": status})
    return {"feeds": feeds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    a = ap.parse_args()
    repo = Path(a.repo)
    doc = build(repo)
    out = repo / "manifest.json"
    key = lambda d: [(f["file"], f.get("version"), f.get("status")) for f in d.get("feeds", [])]
    if out.exists():
        try:
            _old = json.loads(out.read_text())
            if key(_old) == key(doc) and _old.get("updated_at"):
                print("manifest unchanged")
                return
        except Exception:
            pass
    _now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    doc = {"generated_at": _now, "updated_at": _now,       # updated_at: every feed has one (the site shows "Last updated")
           "note": "Poll this file; refetch a feed only when its version changes. Ages are as of generated_at.", **doc}
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, out)
    print(f"wrote {out} ({len(doc['feeds'])} feeds, stale: {[f['file'] for f in doc['feeds'] if f['status'] != 'fresh']})")


if __name__ == "__main__":
    main()
