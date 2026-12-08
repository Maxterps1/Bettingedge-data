#!/usr/bin/env python3
"""Guard for the GitHub Actions backup: never publish a feed that is older than, or lost a whole sport from, the one
already on origin/main. Runs inside engine/ci/actions_commit.sh right before staging (GitHub Actions only).

  python ci/guard_feeds.py [--ref origin/main] [--repo .]

Rules, per feed:
  1. If the working copy's updated_at is older than the copy on <ref> (e.g. the box pushed a newer one while this job
     ran), restore the <ref> copy.
  2. games.json, football_week.json, public.json: if <ref> lists upcoming games of a sport and the working copy has none
     of that sport (a source failed on the runner), put that sport's upcoming games from <ref> back.
  3. model.json flags and moves.json moves / opening_value: same per-sport restore (by the row's sport).
  4. games.json, football_week.json: per sport AND Pacific tip date. If <ref> has upcoming games of a sport on a date and
     the working copy has fewer of them (e.g. run_daily.py wrote a today-only games.json, Dec 8 2026 10:26 AM PT: 55
     games vs 96 on origin), put the missing (sport, date) games from <ref> back.
  5. model.json: if the working copy lost the totals_leans section that <ref> has, copy it back from <ref>.
Used by the GitHub Actions backup (actions_commit.sh) and by the box (box_push.sh, before validation and commit).
Prints what it restored. Never runs git writes other than reading <ref>.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
import re
from pathlib import Path
from zoneinfo import ZoneInfo

PT = ZoneInfo("America/Los_Angeles")
DAY_LISTS = {"games": ["games"], "football_week": ["games"]}

FEEDS = ["games", "football_week", "odds_check", "injuries", "player_props", "model", "ufc", "moves", "public",
         "results", "health", "picks"]
SPORT_LISTS = {"games": ["games"], "football_week": ["games"], "public": ["games"], "model": ["flags"],
               "moves": ["moves", "opening_value"]}


def ts(doc) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(str(doc.get("updated_at")).replace("Z", "+00:00"))
    except Exception:
        return None


def upcoming(row: dict, now: dt.datetime) -> bool:
    t = row.get("tip_time")
    if not t:
        return True
    try:
        return dt.datetime.fromisoformat(str(t).replace("Z", "+00:00")) > now
    except Exception:
        return True


def ref_doc(repo: Path, ref: str, name: str):
    r = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{name}"], capture_output=True, text=True)
    if r.returncode != 0:
        return None, None
    try:
        return json.loads(r.stdout), r.stdout
    except Exception:
        return None, None


def pt_day(row: dict) -> str:
    """Pacific calendar date of a row's ISO tip_time, or '' when missing / not ISO."""
    t = str(row.get("tip_time") or "")
    try:
        d = dt.datetime.fromisoformat(t.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if d.tzinfo is None:
        d = d.replace(tzinfo=PT)
    return d.astimezone(PT).date().isoformat()


def row_key(row: dict) -> tuple:
    game = re.sub(r"\s+", " ", str(row.get("game", "")).replace(" @ ", " at ")).strip().lower()
    return str(row.get("sport", "")).upper(), game, pt_day(row)


def restore_missing_days(name: str, key: str, new: dict, old: dict, ref: str, now: dt.datetime) -> bool:
    """Rule 4: put back upcoming <ref> games of any (sport, Pacific date) the working copy has fewer of."""
    rows_new = [r for r in (new.get(key) or []) if isinstance(r, dict)]
    rows_old = [r for r in (old.get(key) or []) if isinstance(r, dict)]
    have = {row_key(r) for r in rows_new}
    count_new: dict = {}
    for r in rows_new:
        if upcoming(r, now):
            sd = (str(r.get("sport", "")).upper(), pt_day(r))
            count_new[sd] = count_new.get(sd, 0) + 1
    groups_old: dict = {}
    for r in rows_old:
        if upcoming(r, now) and pt_day(r):
            groups_old.setdefault((str(r.get("sport", "")).upper(), pt_day(r)), []).append(r)
    add, lost = [], []
    for sd, rows in sorted(groups_old.items()):
        if len(rows) > count_new.get(sd, 0):
            missing = [r for r in rows if row_key(r) not in have]
            if missing:
                add += missing
                lost.append(f"{sd[0]} {sd[1]}: {count_new.get(sd, 0)} -> {count_new.get(sd, 0) + len(missing)}")
    if not add:
        return False
    merged = rows_new + add
    merged.sort(key=lambda r: _tip_sort(r))
    new[key] = merged
    print(f"guard: {name}.json {key} lost upcoming games by sport and date ({'; '.join(lost)}); "
          f"restored {len(add)} from {ref}")
    return True


def _tip_sort(row: dict):
    try:
        d = dt.datetime.fromisoformat(str(row.get("tip_time") or "").replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=PT)
        return (0, d.timestamp())
    except ValueError:
        return (1, 0.0)


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="origin/main")
    ap.add_argument("--repo", default=".")
    a = ap.parse_args()
    repo = Path(a.repo)
    now = dt.datetime.now(dt.timezone.utc)
    for name in FEEDS:
        p = repo / f"{name}.json"
        old, old_raw = ref_doc(repo, a.ref, f"{name}.json")
        if old is None or not p.exists():
            continue
        try:
            new = json.loads(p.read_text())
        except Exception:
            p.write_text(old_raw)
            print(f"guard: {name}.json unreadable, restored {a.ref} copy")
            continue
        to, tn = ts(old), ts(new)
        if to and tn and tn < to:
            p.write_text(old_raw)
            print(f"guard: {name}.json is older ({new.get('updated_at')}) than {a.ref} ({old.get('updated_at')}); restored")
            continue
        changed = False
        for key in SPORT_LISTS.get(name, []):
            rows_new = new.get(key) or []
            rows_old = old.get(key) or []
            sports_new = {str(r.get("sport", "")).upper() for r in rows_new if isinstance(r, dict)}
            add = [r for r in rows_old if isinstance(r, dict) and str(r.get("sport", "")).upper() not in sports_new
                   and upcoming(r, now)]
            if add:
                lost = sorted({str(r.get("sport", "")).upper() for r in add})
                new[key] = rows_new + add
                changed = True
                print(f"guard: {name}.json {key} lost {lost} ({len(add)} upcoming rows); restored them from {a.ref}")
        for key in DAY_LISTS.get(name, []):
            if restore_missing_days(name, key, new, old, a.ref, now):
                changed = True
        if name == "model" and "totals_leans" in old and "totals_leans" not in new:
            new["totals_leans"] = old["totals_leans"]
            if "totals_leans_note" in old:
                new["totals_leans_note"] = old["totals_leans_note"]
            changed = True
            print(f"guard: model.json lost its totals_leans section; restored it from {a.ref}")
        if changed:
            p.write_text(json.dumps(new, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
