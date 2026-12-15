#!/usr/bin/env python3
"""Write status.json with a visible writer marker.

  python ci/write_status.py --source github-actions|locksai-box [--message TEXT] [--repo DATA_REPO]

Keys: updated_at (UTC Z), message, source. Without --message the current message is kept.
"""
import argparse
import datetime as dt
import json
import os
from pathlib import Path

LABEL = {"github-actions": "automatic backup (GitHub Actions)", "locksai-box": "locksAI"}


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", required=True, choices=sorted(LABEL))
    ap.add_argument("--message")
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    a = ap.parse_args()
    p = Path(a.repo) / "status.json"
    try:
        old = json.loads(p.read_text())
    except Exception:
        old = {}
    msg = a.message if a.message is not None else str(old.get("message", ""))
    if a.message is None and a.source == "locksai-box":
        # Dec 15 2026: the box kept the backup's old text ("Automatic backup refresh 8:45 PM PT") on a 12:15 AM box update
        from zoneinfo import ZoneInfo
        msg = f"locksAI update {dt.datetime.now(ZoneInfo('America/Los_Angeles')).strftime('%-I:%M %p')} PT"
    doc = {"updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "message": msg,
           "source": a.source}
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2) + "\n")
    os.replace(tmp, p)
    print("status.json:", doc)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
