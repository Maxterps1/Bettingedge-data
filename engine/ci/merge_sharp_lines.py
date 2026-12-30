#!/usr/bin/env python3
"""Union sharp_lines.sqlite after a push conflict (added 2026-12-29).

The pregame workflow checks out its own sharp_lines.sqlite on top of origin/main. This puts back every row that
origin/main has and this run's copy lacks, for tables ref and odds_api, so neither writer's snapshots are lost.
  python ci/merge_sharp_lines.py --base SHA --ours SHA --repo .
"""
from __future__ import annotations

import argparse
import sqlite3
import subprocess
import tempfile
from pathlib import Path


def _dump(repo: Path, ref: str, dest: Path) -> bool:
    try:
        data = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:engine/history/sharp_lines.sqlite"],
                              capture_output=True, timeout=60).stdout
    except Exception:
        return False
    if not data:
        return False
    dest.write_bytes(data)
    return True


def merge(repo: Path, theirs_ref: str = "origin/main") -> dict:
    db = repo / "engine" / "history" / "sharp_lines.sqlite"
    out = {}
    with tempfile.TemporaryDirectory() as td:
        other = Path(td) / "other.sqlite"
        if not db.exists() or not _dump(repo, theirs_ref, other):
            return {"merged": False}
        con = sqlite3.connect(db, timeout=30)
        con.execute("ATTACH DATABASE ? AS o", (str(other),))
        for table in ("ref", "odds_api"):
            try:
                before = con.total_changes
                con.execute(f"INSERT OR IGNORE INTO main.{table} SELECT * FROM o.{table}")
                out[table] = con.total_changes - before
            except sqlite3.Error as e:
                out[table] = f"skipped ({e})"
        con.commit()
        con.close()
    out["merged"] = True
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--base", default="")
    ap.add_argument("--ours", default="")
    ap.add_argument("--repo", default=".")
    a = ap.parse_args()
    print("merge_sharp_lines:", merge(Path(a.repo).resolve()))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
