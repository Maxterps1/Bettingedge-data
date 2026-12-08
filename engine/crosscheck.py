#!/usr/bin/env python3
"""Cross-source data validation report.

  python crosscheck.py --asof 2026-12-03

Compares: ESPN vs NHL official API vs MoneyPuck (NHL results), ESPN vs BartTorvik (NCAAB results),
ESPN DraftKings vs Action Network DraftKings vs multi-book consensus (lines), and model vs T-Rank vs market.
"""
import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from betting_model.config import REPORTS
from betting_model.crosscheck import lines_report, ncaab_results_report, nhl_results_report
from betting_model.fetch import FAILURES
from betting_model.pipeline import LINE_SEASONS, load_sport

ap = argparse.ArgumentParser()
ap.add_argument("--asof", default=dt.date.today().isoformat())
ap.add_argument("--sports", default="nba,nhl,ncaab")
args = ap.parse_args()
logging.basicConfig(level=logging.WARNING)
asof = dt.date.fromisoformat(args.asof)
out = {}
for sport in args.sports.split(","):
    g = load_sport(sport, asof)
    rep = {}
    for season in LINE_SEASONS:
        rep[f"lines_{season}"] = lines_report(g[g.season == season])
    if sport == "nhl":
        rep["results_vs_official"], _ = nhl_results_report(g[g.season.isin(LINE_SEASONS)], asof)
    if sport == "ncaab":
        for season in LINE_SEASONS:
            rep[f"results_vs_barttorvik_{season}"] = ncaab_results_report(g[g.season == season])
        c = g[g.completed & g.spread_home.notna() & g.trank_margin_home.notna()]
        for season in LINE_SEASONS:
            cs = c[c.season == season]
            a = cs.home_score - cs.away_score
            rep[f"trank_pregame_vs_market_{season}"] = {
                "games": int(len(cs)),
                "margin_mae_trank": round(float((a - cs.trank_margin_home).abs().mean()), 3),
                "margin_mae_market": round(float((a + cs.spread_home).abs().mean()), 3),
                "corr_trank_market": round(float(np.corrcoef(cs.trank_margin_home, -cs.spread_home)[0, 1]), 3)}
    out[sport] = rep
REPORTS.mkdir(exist_ok=True)
(REPORTS / f"crosscheck_{asof}.json").write_text(json.dumps({"results": out, "fetch_failures": FAILURES}, indent=2, default=str))
L = [f"# Cross-source data checks (as of {asof})", ""]
for sport, rep in out.items():
    L.append(f"## {sport.upper()}")
    for k, v in rep.items():
        L.append(f"- **{k}**: " + ", ".join(f"{kk}={vv}" for kk, vv in (v.items() if isinstance(v, dict) else [])))
    L.append("")
(REPORTS / f"crosscheck_{asof}.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
