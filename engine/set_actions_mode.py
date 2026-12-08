#!/usr/bin/env python3
"""Turn the GitHub Actions backup on, off, or back to automatic.

  python set_actions_mode.py on   "locksAI usage about to run out"   # backup runs every schedule, even while the box pushes
  python set_actions_mode.py auto "locksAI back online"              # backup runs only after 90 min with no box push
  python set_actions_mode.py off  "paused by owner"                  # backup never runs
  python set_actions_mode.py --auto-revert                           # box push helper: on -> auto once the box is back
  python set_actions_mode.py --show

Writes control.json in the data repo, runs manifest.py, commits control.json + manifest.json as the box and pushes
(pull --rebase first, one retry, never force). --auto-revert switches "on" back to "auto" only when the backup has
actually committed since the mode was set and the mode is at least REVERT_AFTER_H old, so setting "on" ahead of a
usage run-out is not undone by the box's very next hourly push.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import sys
from pathlib import Path

REPO = Path(os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
HERE = Path(__file__).resolve().parent
MODES = ("auto", "on", "off")
ACTIONS_AUTHOR = "locksAI bot"
REVERT_AFTER_H = float(os.environ.get("BE_REVERT_AFTER_H", "2.0"))   # override only for tests


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def git(*a, check=True) -> subprocess.CompletedProcess:
    return subprocess.run(["git", "-C", str(REPO), *a], capture_output=True, text=True, check=check)


def read(repo: Path = REPO) -> dict:
    try:
        return json.loads((repo / "control.json").read_text())
    except Exception:
        return {"actions_mode": "auto", "reason": "default", "set_at": ""}


def write_control(mode: str, reason: str, repo: Path = REPO) -> dict:
    t = now_iso()
    doc = {"updated_at": t, "actions_mode": mode, "reason": reason.strip() or "no reason given", "set_at": t,
           "set_by": "locksai-box",
           "modes": "auto = backup runs only after 90 minutes with no locksAI push; on = backup always runs; off = never"}
    tmp = repo / "control.json.tmp"
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, repo / "control.json")
    return doc


def commit_push(mode: str) -> str:
    subprocess.run([sys.executable, str(HERE / "manifest.py"), "--repo", str(REPO)], check=True, capture_output=True)
    git("add", "--", "control.json", "manifest.json")
    if git("diff", "--cached", "--quiet", check=False).returncode == 0:
        return "nothing to commit"
    git("commit", "-q", "-m", f"Backup mode: {mode}")
    for _ in range(2):
        if git("pull", "--rebase", "--autostash", "-q", check=False).returncode != 0:
            git("rebase", "--abort", check=False)
        if git("push", "-q", check=False).returncode == 0:
            return "pushed " + git("rev-parse", "--short", "HEAD").stdout.strip()
    return "PUSH FAILED (commit kept locally; the next box push will carry it)"


def should_revert(c: dict, now: dt.datetime | None = None) -> tuple[bool, str]:
    if c.get("actions_mode") != "on":
        return False, f"mode is {c.get('actions_mode', 'auto')}"
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        set_at = dt.datetime.fromisoformat(str(c.get("set_at")).replace("Z", "+00:00"))
    except ValueError:
        set_at = now - dt.timedelta(days=365)
    if (now - set_at).total_seconds() / 3600 < REVERT_AFTER_H:
        return False, f"mode on was set under {REVERT_AFTER_H:g} h ago"
    since = git("log", f"--since={int(set_at.timestamp())}", "--format=%an", "HEAD", check=False).stdout.splitlines()
    if ACTIONS_AUTHOR not in [a.strip() for a in since]:
        return False, "the backup has not committed since mode on was set"
    return True, "backup ran while the box was out and the box is pushing again"


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("mode", nargs="?", choices=MODES)
    ap.add_argument("reason", nargs="?", default="")
    ap.add_argument("--auto-revert", action="store_true")
    ap.add_argument("--show", action="store_true")
    ap.add_argument("--no-push", action="store_true", help="write control.json only (tests)")
    a = ap.parse_args()
    if a.show or (not a.mode and not a.auto_revert):
        print(json.dumps(read(), indent=1))
        return 0
    if a.auto_revert:
        ok, why = should_revert(read())
        if not ok:
            print(f"auto-revert: no change ({why})")
            return 0
        a.mode, a.reason = "auto", "locksAI back online"
    doc = write_control(a.mode, a.reason)
    print("control.json:", json.dumps(doc))
    if not a.no_push:
        print(commit_push(a.mode))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
