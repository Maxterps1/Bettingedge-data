#!/usr/bin/env python3
"""Fallback gate for the GitHub Actions jobs: should this run do anything?

  python ci/gate.py --job hourly|midnight|nightly|picks [--repo DATA_REPO] [--force] [--now ISO]

The locksAI box is the primary writer. control.json "actions_mode" decides when Actions writes:
  off   never (scheduled or manual)
  on    always, even while the box is pushing (use before the box runs out of usage)
  auto  (default, also when control.json is missing or unreadable) only when the box has gone quiet:
        no box commit on main in the last BOX_FRESH_H (1.5) hours
Per job, in every mode except off:
  midnight runs only between 00:00 and 00:59 PT and only if picks.json is not already for today (PT)
  nightly  runs only between 03:00 and 03:59 PT
  picks    (daily 9 AM card) runs only between 9:25 AM and 12:59 PM PT, and only if picks.json has no card for today
           from the locksAI box and no backup "9am"/"10am" card yet (a backup midnight card is replaced)
  weekly-retune (Sunday ~4:30 AM PT backup, after the box's ~2:51 AM PT Sunday retune) runs only on Sunday PT between
           04:00 and 07:59 PT (two DST crons; GitHub may delay a slot) and only if the box has not completed this
           Sunday's retune: engine/history/weekly_retune_status.json (written by ci/weekly_retune_job.sh) has
           asof = this Sunday (PT), mode "apply" and ok true -> skip. A dry-run or failed status does not count.
A box commit is any commit on main whose author is not ACTIONS_AUTHOR. status.json "source" is shown for information.
--stale-only (the hourly workflow's extra :40 cron, a safety net for GitHub's delayed or dropped :10 runs): run only
  when the newest feed (status.json / games.json updated_at) is at least STALE_ONLY_MIN (100) minutes old.
--force (manual dispatch) skips the box and time-window checks but not mode off.
Prints the decision and writes run=true|false to $GITHUB_OUTPUT when set. Always exits 0.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
from pathlib import Path
from zoneinfo import ZoneInfo

PT = ZoneInfo("America/Los_Angeles")
ACTIONS_AUTHOR = "locksAI bot"
BOX_FRESH_H = {"hourly": 1.5, "midnight": 1.5, "nightly": 1.5, "picks": 1.5, "weekly-retune": 1.5}
BACKUP_SOURCES = ("github-backup", "auto (github-actions)")
MODES = ("auto", "on", "off")
WINDOW_HOUR = {"midnight": 0, "nightly": 3}
WEEKLY_HOURS = range(4, 8)          # 04:00-07:59 PT Sunday
STALE_ONLY_MIN = 100


def newest_feed_age_min(repo: Path, now: dt.datetime) -> float | None:
    ages = []
    for f in ("status.json", "games.json"):
        try:
            ts = json.loads((repo / f).read_text()).get("updated_at")
            t = dt.datetime.fromisoformat(str(ts).replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=dt.timezone.utc)
            ages.append((now - t).total_seconds() / 60)
        except Exception:
            continue
    return min(ages) if ages else None


def last_box_commit(repo: Path) -> dt.datetime | None:
    out = subprocess.run(["git", "-C", str(repo), "log", "-n", "300", "--format=%ct%x09%an"],
                         capture_output=True, text=True, check=True).stdout
    for line in out.splitlines():
        ts, _, author = line.partition("\t")
        if author.strip() != ACTIONS_AUTHOR:
            return dt.datetime.fromtimestamp(int(ts), dt.timezone.utc)
    return None


def read_mode(repo: Path) -> tuple[str, str]:
    try:
        c = json.loads((repo / "control.json").read_text())
        m = str(c.get("actions_mode", "auto")).strip().lower()
        return (m if m in MODES else "auto"), str(c.get("reason", ""))
    except Exception:
        return "auto", "control.json missing or unreadable"


def retune_sunday(day: dt.date) -> dt.date:
    """The Sunday of this retune week (today if Sunday, else the most recent Sunday)."""
    return day - dt.timedelta(days=(day.weekday() + 1) % 7)


def weekly_retune_done(repo: Path, day: dt.date) -> tuple[bool, str]:
    """True if engine/history/weekly_retune_status.json records a completed APPLY run for this week's Sunday."""
    p = repo / "engine" / "history" / "weekly_retune_status.json"
    try:
        st = json.loads(p.read_text())
    except FileNotFoundError:
        return False, "no engine/history/weekly_retune_status.json"
    except Exception as e:
        return False, f"weekly_retune_status.json unreadable ({type(e).__name__})"
    sunday = retune_sunday(day).isoformat()
    asof, mode, ok = str(st.get("asof", "")), str(st.get("mode", "")), st.get("ok")
    who = st.get("runner", "unset")
    if asof != sunday:
        return False, f"last retune status is for {asof or 'unset'}, not this Sunday {sunday}"
    if mode != "apply":
        return False, f"this Sunday's retune status is mode={mode or 'unset'} (not an apply run)"
    if ok is not True:
        return False, f"this Sunday's retune run failed (ok={ok}, runner={who})"
    return True, f"this Sunday's retune ({sunday}) completed (runner={who})"


def decide(job: str, repo: Path, now: dt.datetime, force: bool = False, stale_only: bool = False) -> tuple[bool, str]:
    mode, reason = read_mode(repo)
    if mode == "off":
        return False, f"skip: control.json actions_mode=off ({reason})"
    if stale_only and not force:
        age = newest_feed_age_min(repo, now)
        if age is not None and age < STALE_ONLY_MIN:
            return False, f"skip: safety-net run, feeds are fresh ({age:.0f} min old, runs at {STALE_ONLY_MIN} min)"
    box = last_box_commit(repo)
    age_h = (now - box).total_seconds() / 3600 if box else None
    box_txt = f"last box commit {box.astimezone(PT):%b %d %I:%M %p PT} ({age_h:.1f} h ago)" if box else "no box commit found"
    try:
        st = json.loads((repo / "status.json").read_text())
        box_txt += f"; status.json source={st.get('source', 'unset')}"
    except Exception:
        pass
    box_txt += f"; mode={mode}"
    if force:
        if job == "weekly-retune":
            return True, "forced (manual dispatch); " + weekly_retune_done(repo, now.astimezone(PT).date())[1] + "; " + box_txt
        return True, "forced (manual dispatch); " + box_txt
    if mode == "auto" and age_h is not None and age_h < BOX_FRESH_H[job]:
        return False, f"skip: box is active ({box_txt}; limit {BOX_FRESH_H[job]:g} h)"
    local = now.astimezone(PT)
    if job == "weekly-retune":
        done, dtxt = weekly_retune_done(repo, local.date())
        if done:
            return False, f"skip: {dtxt}; {box_txt}"
        if local.weekday() != 6 or local.hour not in WEEKLY_HOURS:
            return False, (f"skip: {local:%a %I:%M %p} PT is outside the Sunday 4-8 AM PT weekly-retune window "
                           f"(this is the other DST cron or a late run); {dtxt}; {box_txt}")
        return True, ("run: actions_mode=on" if mode == "on" else "run: box quiet") + f"; {dtxt}; {box_txt}"
    if job in WINDOW_HOUR and local.hour != WINDOW_HOUR[job]:
        return False, f"skip: {local:%I:%M %p} PT is outside the {job} window (this is the other DST cron); {box_txt}"
    if job == "midnight":
        try:
            pk = json.loads((repo / "picks.json").read_text())
            if str(pk.get("date")) == local.date().isoformat():
                return False, f"skip: picks.json already has today's card (source={pk.get('source', 'locksai-box')}); {box_txt}"
        except Exception:
            pass
    if job == "picks":
        mins = local.hour * 60 + local.minute
        if not force and not (9 * 60 + 25 <= mins < 13 * 60):
            return False, f"skip: {local:%I:%M %p} PT is outside the 9:25 AM to 1 PM PT picks window; {box_txt}"
        try:
            pk = json.loads((repo / "picks.json").read_text())
            if str(pk.get("date")) == local.date().isoformat():
                src = str(pk.get("source", "locksai-box"))
                if src not in BACKUP_SOURCES:
                    return False, f"skip: the locksAI box already posted today's card (source={src}); {box_txt}"
                if pk.get("card") in ("9am", "10am"):
                    return False, f"skip: today's backup 9 AM card is already posted; {box_txt}"
        except Exception:
            pass
    return True, ("run: actions_mode=on" if mode == "on" else "run: box quiet") + f" ({box_txt})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=sorted(BOX_FRESH_H))
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "."))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--stale-only", action="store_true", help="safety-net cron: run only when the feeds are stale")
    ap.add_argument("--now", help="ISO time for tests")
    a = ap.parse_args()
    now = dt.datetime.fromisoformat(a.now) if a.now else dt.datetime.now(dt.timezone.utc)
    run, why = decide(a.job, Path(a.repo), now, a.force, a.stale_only)
    print(why)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"run={'true' if run else 'false'}\nmode={read_mode(Path(a.repo))[0]}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
