#!/usr/bin/env python3
"""Walk-forward check of the player stat projections on 2026-27 games (projection vs naive season average).

  python props_backtest.py --asof 2026-12-03
"""
import argparse
import datetime as dt
import json

from betting_model import players
from betting_model.config import REPORTS, SPORTS
from betting_model.pipeline import load_sport
from betting_model.props import backtest

ap = argparse.ArgumentParser()
ap.add_argument("--asof", default=dt.date.today().isoformat())
a = ap.parse_args()
asof = dt.date.fromisoformat(a.asof)
res = {}
for s in ("nba", "nhl", "ncaab"):
    g = load_sport(s, asof, with_lines=False, with_extras=False)
    pg = players.load(s)
    pg = pg.dropna(subset=["sog" if s == "nhl" else "pts"])
    res[s] = backtest(s, pg, g, SPORTS[s].seasons["2026-27"][0])
    print(s, res[s], flush=True)
(REPORTS / f"props_backtest_{asof}.json").write_text(json.dumps(res, indent=1))
