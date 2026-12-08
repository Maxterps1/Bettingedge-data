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
  picks    (daily 10 AM card) runs only between 10:25 AM and 12:59 PM PT, and only if picks.json has no card for today
           from the locksAI box and no backup "10am" card yet (a backup midnight card is replaced)
A box commit is any commit on main whose author is not ACTIONS_AUTHOR. status.json "source" is shown for information.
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
BOX_FRESH_H = {"hourly": 1.5, "midnight": 1.5, "nightly": 1.5, "picks": 1.5}
BACKUP_SOURCES = ("github-backup", "auto (github-actions)")
MODES = ("auto", "on", "off")
WINDOW_HOUR = {"midnight": 0, "nightly": 3}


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


def decide(job: str, repo: Path, now: dt.datetime, force: bool = False) -> tuple[bool, str]:
    mode, reason = read_mode(repo)
    if mode == "off":
        return False, f"skip: control.json actions_mode=off ({reason})"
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
        return True, "forced (manual dispatch); " + box_txt
    if mode == "auto" and age_h is not None and age_h < BOX_FRESH_H[job]:
        return False, f"skip: box is active ({box_txt}; limit {BOX_FRESH_H[job]:g} h)"
    local = now.astimezone(PT)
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
        if not force and not (10 * 60 + 25 <= mins < 13 * 60):
            return False, f"skip: {local:%I:%M %p} PT is outside the 10:25 AM to 1 PM PT picks window; {box_txt}"
        try:
            pk = json.loads((repo / "picks.json").read_text())
            if str(pk.get("date")) == local.date().isoformat():
                src = str(pk.get("source", "locksai-box"))
                if src not in BACKUP_SOURCES:
                    return False, f"skip: the locksAI box already posted today's card (source={src}); {box_txt}"
                if pk.get("card") == "10am":
                    return False, f"skip: today's backup 10 AM card is already posted; {box_txt}"
        except Exception:
            pass
    return True, ("run: actions_mode=on" if mode == "on" else "run: box quiet") + f" ({box_txt})"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--job", required=True, choices=sorted(BOX_FRESH_H))
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "."))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--now", help="ISO time for tests")
    a = ap.parse_args()
    now = dt.datetime.fromisoformat(a.now) if a.now else dt.datetime.now(dt.timezone.utc)
    run, why = decide(a.job, Path(a.repo), now, a.force)
    print(why)
    if os.environ.get("GITHUB_OUTPUT"):
        with open(os.environ["GITHUB_OUTPUT"], "a") as f:
            f.write(f"run={'true' if run else 'false'}\nmode={read_mode(Path(a.repo))[0]}\n")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
