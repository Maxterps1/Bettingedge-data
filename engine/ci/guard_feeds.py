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
Prints what it restored. Never runs git writes other than reading <ref>.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import subprocess
from pathlib import Path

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
        if changed:
            p.write_text(json.dumps(new, indent=2, ensure_ascii=False) + "\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
