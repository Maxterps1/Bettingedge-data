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

# minutes between expected refreshes. GitHub delays and the backup safety net mean a feed gets grace time before it is stale.
CADENCE = {"games.json": 180, "football_week.json": 180, "lookahead.json": 360, "odds_check.json": 180, "injuries.json": 180,
           "player_props.json": 180, "model.json": 180, "ufc.json": 180, "results.json": 180,
           "moves.json": 60, "public.json": 60, "health.json": 60, "picks.json": 1440, "status.json": 1440, "pregame.json": 1440, "closing.json": 1440}
STALE_MULTIPLIER = 2


def stale_limit(cad):
    # Hourly backups are often delayed by GitHub; observed gaps reached about 145 minutes.
    if cad is None:
        return None
    return 150 if cad == 60 else cad * STALE_MULTIPLIER
ROWS = ("games", "props", "moves", "picks", "events", "sources")


def pregame_issues(repo: Path, now: dt.datetime) -> list[str]:
    """Pregame resets daily and checks NBA/NHL picks within 45 minutes of tip. An empty feed is valid before then."""
    from zoneinfo import ZoneInfo
    sys_path = str(Path(__file__).resolve().parent)
    import sys
    if sys_path not in sys.path:
        sys.path.insert(0, sys_path)
    import pregame_recheck as pr

    pt = ZoneInfo("America/Los_Angeles")
    local = now.astimezone(pt)
    today = local.date().isoformat()
    issues = []
    try:
        d = json.loads((repo / "pregame.json").read_text())
        updated = dt.datetime.fromisoformat(str(d["updated_at"]).replace("Z", "+00:00"))
        if updated.tzinfo is None:
            raise ValueError("timestamp has no timezone")
        checks = d["checks"]
        if not isinstance(checks, list) or any(not isinstance(c, dict) for c in checks):
            raise ValueError("invalid checks")
    except Exception as e:
        return [f"missing or unreadable ({type(e).__name__})"]

    day = updated.astimezone(pt).date().isoformat()
    # GitHub often delays scheduled runs; allow three hours after midnight for the daily reset.
    previous = (local.date() - dt.timedelta(days=1)).isoformat()
    if day != today and not (day == previous and local.hour < 3):
        issues.append(f"daily reset is overdue (last updated {day})")
    if updated > now + dt.timedelta(minutes=5):
        issues.append("updated_at is in the future")
    if any(c.get("date") != today for c in checks) and not (day == previous and local.hour < 3):
        issues.append("contains checks from another day")
    elif any(c.get("date") not in (today, day) for c in checks):
        issues.append("contains checks from another day")

    try:
        picks = json.loads((repo / "picks.json").read_text())
        if not isinstance(picks, dict):
            raise ValueError("invalid picks")
    except Exception as e:
        issues.append(f"cannot determine required checks: picks.json unreadable ({type(e).__name__})")
        return issues
    if str(picks.get("date")) == today:
        for p in picks.get("picks") or []:
            if not isinstance(p, dict) or str(p.get("sport", "")).upper() not in pr.SPORTS:
                continue
            tip = pr._ts(p.get("tip_time"))
            if tip is None:
                issues.append(f"{p.get('game')}: pick has no usable tip time")
                continue
            # The recheck window opens 45 minutes before tip; allow 15 minutes for a check.
            if now < tip - dt.timedelta(minutes=30):
                continue
            ok, why = pr.valid_check(p, checks, today, now)
            if not ok:
                issues.append(f"{p.get('sport')} {p.get('game')} ({p.get('pick')}): required pregame check {why}"
                              if why in ("missing", "invalid check time", "check is outside the pregame window")
                              else f"{p.get('sport')} {p.get('game')} ({p.get('pick')}): {why}")
    return issues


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
                status = "fresh" if cad is None or age <= stale_limit(cad) else "stale"
            except ValueError:
                status = "bad updated_at"
        issues = []
        if p.name == "pregame.json":
            issues = pregame_issues(repo, now)
            if status not in ("unknown", "bad updated_at"):
                status = "stale" if issues else "fresh"
        row = next((len(d[k]) for k in ("checks",) if p.name == "pregame.json" and isinstance(d, dict)
                    and isinstance(d.get(k), list)), rows)
        entry = {"file": p.name, "updated_at": ua or "", "version": hashlib.sha1(raw).hexdigest()[:12],
                      "bytes": len(raw), "rows": row, "expected_refresh_minutes": cad,
                      "age_minutes_at_generation": age, "status": status,
                      "stale_after_minutes": stale_limit(cad),
                      "grace_minutes": stale_limit(cad) - cad if cad is not None else None}
        if p.name == "pregame.json":
            entry["stale_after_minutes"] = None
            entry["grace_minutes"] = None
            entry["freshness_note"] = "Checked against the daily reset and upcoming pregame checks"
        elif age is not None and cad is not None:
            limit = stale_limit(cad)
            if status == "stale":
                entry["freshness_note"] = f"Stale: older than {limit} minutes (expected every {cad} minutes, plus {limit-cad} minutes of grace)"
            elif age > cad:
                entry["freshness_note"] = f"Refresh delayed but still within the allowed {limit} minutes (expected every {cad} minutes)"
            else:
                entry["freshness_note"] = f"On time: expected every {cad} minutes; stale after {limit} minutes"
        else:
            entry["freshness_note"] = ""
        if issues:
            entry["note"] = "; ".join(issues)
        feeds.append(entry)
    return {"feeds": feeds}


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    a = ap.parse_args()
    repo = Path(a.repo)
    doc = build(repo)
    out = repo / "manifest.json"
    key = lambda d: [(f["file"], f.get("version"), f.get("status"), f.get("expected_refresh_minutes"),
                      f.get("note"), f.get("freshness_note"), f.get("stale_after_minutes"),
                      f.get("rows") if f["file"] == "pregame.json" else None) for f in d.get("feeds", [])]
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
           "note": "Poll this file; refetch a feed only when its version changes. Ages are as of generated_at. A feed becomes stale after stale_after_minutes, which allows for delayed updates.", **doc}
    tmp = out.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, out)
    print(f"wrote {out} ({len(doc['feeds'])} feeds, stale: {[f['file'] for f in doc['feeds'] if f['status'] != 'fresh']})")


if __name__ == "__main__":
    main()
