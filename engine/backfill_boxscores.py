#!/usr/bin/env python3
"""Download ESPN box scores for every completed 2025-26 and 2026-27 game (cached; safe to re-run).

  python backfill_boxscores.py [--sports nba,nhl,ncaab]
"""
import argparse
import datetime as dt
import logging
import time
from zoneinfo import ZoneInfo

from betting_model import players
from betting_model.pipeline import load_sport

ap = argparse.ArgumentParser()
ap.add_argument("--sports", default="nba,nhl,ncaab")
ap.add_argument("--seasons", default="2025-26,2026-27")
args = ap.parse_args()
logging.basicConfig(level=logging.INFO, format="%(asctime)s %(name)s: %(message)s")
today = dt.datetime.now(ZoneInfo("America/Los_Angeles")).date()
for sport in args.sports.split(","):
    t0 = time.time()
    g = load_sport(sport, today, with_lines=False, with_extras=False)
    ids = list(g[g.completed & g.season.isin(args.seasons.split(","))].game_id)
    n = players.backfill(sport, ids)
    print(f"{sport}: {len(ids)} completed games, {n} newly fetched in {time.time() - t0:.0f}s", flush=True)
