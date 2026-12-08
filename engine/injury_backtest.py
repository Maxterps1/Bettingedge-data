#!/usr/bin/env python3
"""Walk-forward backtest of the injury / availability adjustment (and NHL goalie adjustment).

  python injury_backtest.py --asof 2026-12-03 [--sports nba,nhl,ncaab] [--no-write]

Protocol: the base model's frozen 2025-26 settings (calibration.json) are used unchanged. The availability
features for each game use only earlier games' box scores. The scale k (points or goals per unit of the
availability delta), the NHL goalie scale and the replacement level are fitted on 2025-26 ONLY; 2026-27 to date is
the out-of-sample test. The adjustment is adopted for a sport only if the test season's win log loss AND margin MAE
both improve. Results go to reports/injury_backtest_<asof>.md/.json, the decision to calibration.json[sport].injury
and a line to CHANGELOG.md.
"""
import argparse
import datetime as dt
import json
import logging
import time

import numpy as np
import pandas as pd

from betting_model import players
from betting_model.backtest import _brier, _logloss, walk_forward
from betting_model.config import REPORTS, ROOT, SPORTS
from betting_model.injuries import history_features, return_probs
from betting_model.model import PARAMS_FILE, finalize, load_params
from betting_model.pipeline import load_sport
from betting_model.ratings import add_rest

REPL_GRID = [0.5, 0.7, 0.85, 1.0]


def outcome(f):
    hs, as_ = f.home_score.to_numpy(float), f.away_score.to_numpy(float)
    return (hs > as_).astype(float)


def metrics(sport, f):
    y = outcome(f)
    m = (f.home_score - f.away_score).to_numpy(float)
    out = {"n": int(len(f)), "logloss": round(_logloss(f.p_home_win, y), 5), "brier": round(_brier(f.p_home_win, y), 5),
           "margin_mae": round(float(np.mean(np.abs(m - f.proj_margin))), 4)}
    mk = f.dropna(subset=["p_ml_home_mkt"])
    if len(mk):
        out["market_logloss_same_games"] = round(_logloss(mk.p_ml_home_mkt, outcome(mk)), 5)
        out["model_logloss_same_games"] = round(_logloss(mk.p_home_win, outcome(mk)), 5)
    return out


def apply(sport, comp, feats, k, kg):
    c = comp.merge(feats, on="game_id", how="left").fillna({"home_inj": 0, "away_inj": 0, "home_goalie": 0, "away_goalie": 0})
    c["adj_home"] = c["adj_home"] + k * (c.home_inj - c.away_inj) + kg * (c.home_goalie - c.away_goalie)
    return c


def fit_k(sport, f, feats):
    d = f.merge(feats, on="game_id")
    r = ((d.home_score - d.away_score) - d.proj_margin).to_numpy(float)
    x = np.column_stack([(d.home_inj - d.away_inj).to_numpy(float)] +
                        ([(d.home_goalie - d.away_goalie).to_numpy(float)] if sport == "nhl" else []))
    beta, *_ = np.linalg.lstsq(x, r, rcond=None)
    sse = float(np.sum((r - x @ beta) ** 2))
    se = np.sqrt(np.diag(sse / max(len(r) - x.shape[1], 1) * np.linalg.inv(x.T @ x)))
    return [float(b) for b in beta], [float(s) for s in se], sse, len(r)


def beyond_market(f, feats):
    """Does the availability delta explain (result - closing line)? slope and t-stat; a market that already
    prices injuries gives a slope near 0."""
    d = f.merge(feats, on="game_id").dropna(subset=["spread_home"])
    if len(d) < 30:
        return {}
    r = ((d.home_score - d.away_score) + d.spread_home).to_numpy(float)
    x = (d.home_inj - d.away_inj).to_numpy(float)
    b = float(np.sum(x * r) / np.sum(x * x))
    se = float(np.sqrt(np.sum((r - b * x) ** 2) / (len(r) - 1) / np.sum(x * x)))
    return {"n": len(d), "slope": round(b, 3), "t": round(b / se, 2) if se else None}


def run(sport, asof, write=True):
    t0 = time.time()
    cfg = SPORTS[sport]
    prm = load_params(sport)
    games = add_rest(load_sport(sport, asof))
    pg = players.load(sport)
    tr_s, tr_e = cfg.seasons["2025-26"]
    te_s, end = cfg.seasons["2026-27"][0], (asof - dt.timedelta(days=1)).isoformat()
    comp_tr = walk_forward(sport, games, tr_s, tr_e, prm)
    comp_te = walk_forward(sport, games, te_s, end, prm)
    f_tr0, f_te0 = finalize(sport, comp_tr, prm), finalize(sport, comp_te, prm)
    hist = games[games.completed & (games.date <= end)]
    trials, best = [], None
    for rm in REPL_GRID:
        feats, eng = history_features(sport, hist, pg, prm["half_life"], rm)
        tr_feats = feats[feats.game_id.isin(f_tr0.game_id)]
        beta, se, sse, n = fit_k(sport, f_tr0, tr_feats)
        trials.append({"repl_mult": rm, "k": round(beta[0], 4), "k_se": round(se[0], 4),
                       "k_goalie": round(beta[1], 4) if len(beta) > 1 else None, "train_sse_per_game": round(sse / n, 4)})
        if best is None or sse < best[0]:
            best = (sse, rm, beta, se, feats, eng)
    _, rm, beta, se, feats, eng = best
    k = max(beta[0], 0.0)
    kg = max(beta[1], 0.0) if len(beta) > 1 else 0.0
    f_tr1 = finalize(sport, apply(sport, comp_tr, feats, k, kg), prm)
    f_te1 = finalize(sport, apply(sport, comp_te, feats, k, kg), prm)
    res = {"sport": sport, "repl_mult": rm, "k": round(k, 4), "k_se": round(se[0], 4),
           "k_goalie": round(kg, 4) if sport == "nhl" else None, "trials": trials,
           "train_without": metrics(sport, f_tr0), "train_with": metrics(sport, f_tr1),
           "test_without": metrics(sport, f_te0), "test_with": metrics(sport, f_te1),
           "test_beyond_closing_line": beyond_market(f_te0, feats),
           "return_probs_after_missing_n_games": return_probs(eng)}
    if sport == "nhl":  # goalie part alone
        f_te_g = finalize(sport, apply(sport, comp_te, feats, 0.0, kg), prm)
        f_te_s = finalize(sport, apply(sport, comp_te, feats, k, 0.0), prm)
        res["test_goalie_only"], res["test_skaters_only"] = metrics(sport, f_te_g), metrics(sport, f_te_s)
    w, wo = res["test_with"], res["test_without"]
    res["adopted"] = bool(w["logloss"] < wo["logloss"] and w["margin_mae"] < wo["margin_mae"] and k > 0)
    res["decision"] = ("adopted: out-of-sample log loss and margin MAE both improved" if res["adopted"]
                       else "not adopted: out-of-sample log loss and/or margin MAE did not improve")
    res["seconds"] = round(time.time() - t0)
    if write:
        allp = json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}
        prev = allp.get(sport, {}).get("injury")
        allp.setdefault(sport, {})["injury"] = {
            "adopted": res["adopted"], "k": res["k"], "k_goalie": res["k_goalie"] or 0.0, "repl_mult": rm,
            "fitted_on": f"2025-26 walk-forward ({w['n'] and res['train_with']['n']} games)",
            "test": {"without": wo, "with": w}, "asof": str(asof), "previous": prev}
        PARAMS_FILE.write_text(json.dumps(allp, indent=2))
    return res


def markdown(results, asof):
    L = [f"# Injury / availability adjustment: walk-forward backtest ({asof})", "",
         "Fitted on 2025-26 (k, goalie k, replacement level); tested on 2026-27 to date. Availability in the backtest "
         "is who actually played (what inactive lists show before tip-off). Live use relies on report probabilities, "
         "so expect smaller gains live.", "",
         "| Sport | k (se) | repl | Test games | Log loss without -> with | Brier without -> with | Margin MAE without -> with | "
         "Market log loss (same games) | Beyond closing line (slope, t) | Decision |",
         "|---|---|---|---|---|---|---|---|---|---|"]
    for s, r in results.items():
        wo, w = r["test_without"], r["test_with"]
        bm = r.get("test_beyond_closing_line") or {}
        L.append(f"| {s.upper()} | {r['k']} ({r['k_se']}){'; goalie ' + str(r['k_goalie']) if r.get('k_goalie') is not None else ''} | "
                 f"{r['repl_mult']} | {w['n']} | {wo['logloss']} -> {w['logloss']} | {wo['brier']} -> {w['brier']} | "
                 f"{wo['margin_mae']} -> {w['margin_mae']} | {w.get('market_logloss_same_games', '')} | "
                 f"{bm.get('slope', '')}, {bm.get('t', '')} | {r['decision']} |")
    L += ["", "Return probabilities for rotation players not on a report (P(plays next game | missed last n)), "
          "fitted from box scores:", ""]
    for s, r in results.items():
        L.append(f"- {s.upper()}: " + ", ".join(f"n={k}: {v}" for k, v in r["return_probs_after_missing_n_games"].items()))
    if "nhl" in results and "test_goalie_only" in results["nhl"]:
        r = results["nhl"]
        L += ["", f"NHL split (test log loss): goalie only {r['test_goalie_only']['logloss']}, skaters only "
              f"{r['test_skaters_only']['logloss']}, none {r['test_without']['logloss']}."]
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sports", default="nba,nhl,ncaab")
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    asof = dt.date.fromisoformat(a.asof)
    out = REPORTS / f"injury_backtest_{asof}.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    for s in a.sports.split(","):
        print(f"== {s}", flush=True)
        results[s] = run(s, asof, write=not a.no_write)
        print(json.dumps({k: v for k, v in results[s].items() if k != "trials"}, indent=1, default=str), flush=True)
        out.write_text(json.dumps(results, indent=2, default=str))
    (REPORTS / f"injury_backtest_{asof}.md").write_text(markdown(results, asof))
    print("wrote", out)
