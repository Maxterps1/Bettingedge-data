#!/usr/bin/env python3
"""Write locksAI's model.json and games.json (and, only with --with-picks, picks.json) for the data repo.

  python export_feed.py --date 2026-12-03 [--out /workspace/bettingedge-data-repo] [--with-picks]

picks.json is owned by the 10 AM picks routine, so it is NOT written unless --with-picks is given.
games.json is always rewritten into the site's plain-text layout with stringify_games.py afterwards.
Reads the CSVs that run_daily.py wrote under reports/<date>/ and the paper-bet record in bets/bets.sqlite.
Never runs git. (injuries/moves/results/public/health.json are written by run_daily.py, monitor.py and results.py.)
"""
import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

from betting_model import betlog
from betting_model.config import REPORTS
from betting_model.feed import DEFAULT_DIR, export

ap = argparse.ArgumentParser()
ap.add_argument("--date", default=dt.datetime.now(ZoneInfo("America/Los_Angeles")).date().isoformat())
ap.add_argument("--out", default=str(DEFAULT_DIR))
ap.add_argument("--with-picks", action="store_true", help="also write picks.json (normally owned by the 10 AM routine)")
args = ap.parse_args()
paths = export(args.date, REPORTS, betlog.record("paper", args.date), Path(args.out), include_picks=args.with_picks)
subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "stringify_games.py"), str(paths["games"])], check=True)
for name, p in paths.items():
    print(f"wrote {p}")
