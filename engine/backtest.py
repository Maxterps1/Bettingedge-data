#!/usr/bin/env python3
"""Tune on 2025-26, freeze, and test on 2026-27 to date. Writes a report and a CANDIDATE calibration (sandbox copy);
the live calibration.json changes only with --apply (or through weekly_retune.py, which has the adoption gate).

  python backtest.py --asof 2026-12-03 [--sports nba,nhl,ncaab,nfl,ncaaf] [--quick]
"""
import argparse
import datetime as dt
import json
import logging
import time

from betting_model.backtest import (calibrate, clear_params, evaluate, fit_blend_weights, save_params, tune,
                                    walk_forward)
from betting_model.config import REPORTS, SPORTS
from betting_model.fetch import FAILURES
from betting_model.model import finalize, load_params


def load_params_defaults(sport):
    clear_params(sport)
    return load_params(sport)
from betting_model.pipeline import load_sport
from betting_model.ratings import add_rest
from betting_model.report_backtest import write_markdown

ap = argparse.ArgumentParser()
ap.add_argument("--sports", default="nba,nhl,ncaab")
ap.add_argument("--asof", default=dt.date.today().isoformat(), help="test window ends the day before this date")
ap.add_argument("--reuse-hyper", action="store_true",
                help="keep the rating hyper-parameters already in calibration.json; redo calibration, blend weights and evaluation")
ap.add_argument("--apply", action="store_true",
                help="write the result into the live calibration.json. Without it the run uses a sandbox copy "
                     "(history/sandbox/<asof>/) and the live file is untouched; adopt via weekly_retune.py's gate")
args = ap.parse_args()
logging.basicConfig(level=logging.WARNING, format="%(levelname)s %(name)s: %(message)s")
asof = dt.date.fromisoformat(args.asof)
if not args.apply:
    from pathlib import Path
    from betting_model.config import ROOT
    from betting_model.sandbox import use_sandbox
    print("sandbox candidate:", use_sandbox(ROOT / "history" / "sandbox" / str(asof)), "(live calibration.json untouched)")
end = (asof - dt.timedelta(days=1)).isoformat()
REPORTS.mkdir(exist_ok=True)
out_json = REPORTS / f"backtest_{asof}.json"
results = json.loads(out_json.read_text())["results"] if out_json.exists() else {}

for sport in args.sports.split(","):
    t0 = time.time()
    cfg = SPORTS[sport]
    print(f"== {sport}: loading data", flush=True)
    games = add_rest(load_sport(sport, asof))
    tune_s, tune_e = cfg.seasons["2025-26"]
    test_s = cfg.seasons["2026-27"][0]
    if args.reuse_hyper:
        old = load_params(sport)
        keep = ("half_life", "ridge", "carryover", "goal_weight", "trank_weight", "margin_cap")
        prm = {**load_params_defaults(sport), **{k: old[k] for k in keep if k in old}}
        trials = results.get(sport, {}).get("tuning_trials", [])
        comp_tune = walk_forward(sport, games, tune_s, tune_e, prm)
    else:
        clear_params(sport)
        print("   tuning rating hyper-parameters on 2025-26 ...", flush=True)
        prm, trials, comp_tune = tune(sport, games, tune_s, tune_e, load_params(sport))
    prm.update(calibrate(sport, comp_tune, prm))
    prm.update(fit_blend_weights(sport, finalize(sport, comp_tune, prm), prm))
    prm["tuned_on"] = f"2025-26 walk-forward ({len(comp_tune)} games)"
    save_params(sport, prm)
    print("   params:", {k: v for k, v in prm.items() if not isinstance(v, dict)}, flush=True)
    f_tune = finalize(sport, comp_tune, prm)
    comp_test = walk_forward(sport, games, test_s, end, prm)
    f_test = finalize(sport, comp_test, prm)
    results[sport] = {
        "params": prm, "tuning_trials": trials,
        "tuning_season": evaluate(sport, f_tune, prm, "2025-26 tuning season (in-sample for settings)"),
        "test_season": evaluate(sport, f_test, prm, f"2026-27 out-of-sample, {test_s} to {end}"),
    }
    out_json.write_text(json.dumps({"asof": str(asof), "results": results, "fetch_failures": FAILURES}, indent=2, default=str))
    print(f"   done in {time.time() - t0:.0f}s", flush=True)

md = write_markdown(results, asof)
print("wrote", out_json, "and", md)
