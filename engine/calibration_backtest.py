#!/usr/bin/env python3
"""Stage 1 of the probability calibration check (added 2026-12-15): walk-forward probabilities for every backtest game,
per sport and market (spread/puck line, total, moneyline), saved to history/calibration_rows.csv.
One row per game-market: p_model (raw locksAI), p_blend (what picks use: model/market blend), p_mkt (no-vig market),
y (1 = home covers / over / home wins), season. Pushes are dropped.  Stage 2 is betting_model/prob_calibration.py.

  python calibration_backtest.py --asof 2026-12-15 [--sports nba,nhl,ncaab,nfl,ncaaf]
"""
import argparse
import datetime as dt
import logging

import numpy as np
import pandas as pd

from betting_model.backtest import market_table, walk_forward
from betting_model.config import ROOT, SPORTS
from betting_model.model import finalize, load_params
from betting_model.pipeline import load_sport
from betting_model.ratings import add_rest

ap = argparse.ArgumentParser()
ap.add_argument("--sports", default="nba,nhl,ncaab,nfl,ncaaf")
ap.add_argument("--asof", default=dt.date.today().isoformat())
args = ap.parse_args()
logging.basicConfig(level=logging.WARNING)
asof = dt.date.fromisoformat(args.asof)
end = (asof - dt.timedelta(days=1)).isoformat()
out_path = ROOT / "history" / "calibration_rows.csv"
parts = []
for sport in args.sports.split(","):
    cfg = SPORTS[sport]
    prm = load_params(sport)
    games = add_rest(load_sport(sport, asof))
    for season in ("2025-26", "2026-27"):
        s, e = cfg.seasons[season]
        comp = walk_forward(sport, games, s, min(e, end), prm)
        if comp.empty:
            continue
        f = finalize(sport, comp, prm)
        mt = market_table(sport, f, prm)
        if mt.empty:
            continue
        # one side per market: home cover / over / home win
        home_names = f.set_index("game_id")["home_name"]
        mt["home_name"] = mt.game_id.map(home_names)
        keep = ((mt.market.isin(["spread", "puck line", "moneyline"])) & (mt.side == mt.home_name)) | ((mt.market == "total") & (mt.side == "Over"))
        d = mt[keep & (mt.profit_best != 0)].copy()
        sc = np.clip(1 - d.p_push.astype(float), 1e-6, None)
        d["p_model"] = d.p_model_raw.astype(float) / sc
        d["p_mkt"] = d.p_market_fair.astype(float) / sc
        d["p_blend"] = d.p_blended.astype(float) / sc
        d["y"] = (d.profit_best > 0).astype(int)
        d["market"] = d.market.replace({"puck line": "spread"})
        d["sport"], d["season"] = sport, season
        parts.append(d[["sport", "season", "date", "game_id", "market", "p_model", "p_blend", "p_mkt", "model_weight", "y"]])
        print(sport, season, len(d), flush=True)
df = pd.concat(parts, ignore_index=True)
df.to_csv(out_path, index=False)
print("wrote", out_path, len(df))
