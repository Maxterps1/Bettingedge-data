#!/usr/bin/env python3
"""Walk-forward test of the NFL starting-QB value adjustment (betting_model/qb_value.py).

  python nfl_qb_backtest.py --asof 2026-12-09 [--no-write]

Base = the live NFL model (ratings + the adopted rest/bye/time-zone factors). The coefficient (points per ANY/A of
starter change) is fitted on 2025-26 residuals and scored on 2026-27 to date. Live coefficient = the a-priori 2.5 pts per ANY/A;
adopted only if, with it, out-of-sample win log loss AND Brier improve over all test games (and margin MAE does not worsen). Also reports the QB-change games
alone, the gap to the closing market on those games, and a fixed a-priori coefficient (no fitting at all).
Writes calibration.json["nfl"]["qb_value"] and reports/nfl_qb_backtest_<asof>.md/.json.
"""
import argparse
import datetime as dt
import json

import numpy as np

from betting_model.backtest import _logloss, walk_forward
from betting_model.config import REPORTS, SPORTS
from betting_model.football import football_factors
from betting_model.model import PARAMS_FILE, finalize, load_params
from betting_model.odds import norm_cdf
from betting_model.pipeline import load_sport
from betting_model.qb_value import MAX_ADJ, backtest_table, summaries
from betting_model.ratings import add_rest

PRIOR_COEF = 2.5
import os
VARIANT = os.environ.get("QB_VARIANT", "qb_value")   # a-priori points per ANY/A (about 35 dropbacks x ~0.07 pts per yard)


def metrics(f, add, sigma, mask=None):
    m = f.proj_margin.to_numpy(float) + add
    y = (f.home_score > f.away_score).to_numpy(float)
    keep = (f.home_score != f.away_score).to_numpy()
    if mask is not None:
        keep = keep & mask
    p = np.array([norm_cdf(v / sigma) for v in m])
    act = (f.home_score - f.away_score).to_numpy(float)
    out = {"n": int(keep.sum()), "logloss": round(_logloss(p[keep], y[keep]), 5),
           "brier": round(float(np.mean((p[keep] - y[keep]) ** 2)), 5),
           "mae": round(float(np.mean(np.abs(act - m)[keep])), 4)}
    sp = f.spread_home.to_numpy(float)
    ok = keep & np.isfinite(sp)
    if ok.any():  # disagreement with the closing spread (home view: market margin = -spread)
        gap = np.abs(m[ok] + sp[ok])
        out["mean_abs_gap_to_close"] = round(float(gap.mean()), 3)
        out["games_gap_over_4"] = int((gap > 4).sum())
        out["games_with_close"] = int(ok.sum())
    return out


def run(asof, write=True):
    sport = "nfl"
    cfg, prm = SPORTS[sport], load_params(sport)
    games = add_rest(load_sport(sport, asof))
    lines = summaries(games)
    qb = backtest_table(games, lines)
    ff = football_factors(sport, games, asof, qb=False)
    fac = {k: v for k, v in (prm.get("factors") or {}).items() if v.get("adopted") and v.get("target") == "margin"}
    sets = {}
    for name, (s, e) in (("train", cfg.seasons["2025-26"]),
                         ("test", (cfg.seasons["2026-27"][0], (asof - dt.timedelta(days=1)).isoformat()))):
        f = finalize(sport, walk_forward(sport, games, s, e, prm), prm).merge(ff, on="game_id", how="left").merge(
            qb[["game_id", "qb_value", "qb_value_change_only"]], on="game_id", how="left")
        base_add = sum(float(v["coef"]) * f[k].fillna(0).to_numpy(float) for k, v in fac.items()) if fac else 0.0
        f["proj_margin"] = f.proj_margin + base_add
        f["qb_value"] = f.qb_value.fillna(0.0)
        f["qb_value_change_only"] = f.qb_value_change_only.fillna(0.0)
        sets[name] = f
    sig = prm["margin_sigma"]
    tr, te = sets["train"], sets["test"]
    x_tr, x_te = tr.qb_value.to_numpy(float), te.qb_value.to_numpy(float)
    r = (tr.home_score - tr.away_score - tr.proj_margin).to_numpy(float)
    c_tr, c_te = tr.qb_value_change_only.to_numpy(float), te.qb_value_change_only.to_numpy(float)
    nz = x_tr != 0
    coef = float(np.sum(x_tr[nz] * r[nz]) / np.sum(x_tr[nz] ** 2)) if nz.any() else 0.0

    def adj(x, c):
        h = np.clip(c * x, -2 * MAX_ADJ, 2 * MAX_ADJ)
        return h
    res = {"asof": asof.isoformat(), "games_train": int(len(tr)), "games_test": int(len(te)),
           "qb_change_games_train": int((c_tr != 0).sum()), "qb_change_games_test": int((c_te != 0).sum()),
           "coef_fitted": round(coef, 4), "coef_prior": PRIOR_COEF}
    for nm, f, x, cx in (("train", tr, x_tr, c_tr), ("test", te, x_te, c_te)):
        mask = cx != 0
        res[nm] = {"base_all": metrics(f, 0, sig), "fitted_all": metrics(f, adj(x, coef), sig),
                   "prior_all": metrics(f, adj(x, PRIOR_COEF), sig),
                   "change_only_prior_all": metrics(f, adj(cx, PRIOR_COEF), sig),
                   "base_big_change": metrics(f, 0, sig, np.abs(cx) >= 1.0),
                   "prior_big_change": metrics(f, adj(x, PRIOR_COEF), sig, np.abs(cx) >= 1.0),
                   "base_qb_games": metrics(f, 0, sig, mask), "fitted_qb_games": metrics(f, adj(x, coef), sig, mask),
                   "prior_qb_games": metrics(f, adj(x, PRIOR_COEF), sig, mask)}
    t = res["test"]
    # The live coefficient is the a-priori one (set before looking at either season). The fitted one is reported only:
    # it came out larger (about 4) on 2025-26 and made 2026-27 log loss worse, i.e. it overfits ~110 QB-change games.
    ok = (t["prior_all"]["logloss"] < t["base_all"]["logloss"] and t["prior_all"]["brier"] < t["base_all"]["brier"]
          and t["prior_all"]["mae"] <= t["base_all"]["mae"])
    res["adopted"] = bool(ok)
    coef_live = PRIOR_COEF
    if write:
        allp = json.loads(PARAMS_FILE.read_text())
        allp.setdefault(sport, {})["qb_value"] = {
            "adopted": res["adopted"], "coef": coef_live, "coef_fitted_2025_26": round(coef, 4), "max_adj": MAX_ADJ,
            "tested": f"2025-26 fit ({res['qb_change_games_train']} QB-change games), 2026-27 to {asof} test "
                      f"({res['qb_change_games_test']} QB-change games)",
            "variant": "starter value minus recent-starter baseline, every game",
            "test_all": {"base": t["base_all"], "with": t["prior_all"]},
            "test_qb_games": {"base": t["base_qb_games"], "with": t["prior_qb_games"]}}
        PARAMS_FILE.write_text(json.dumps(allp, indent=2, default=str))
    return res


def markdown(r):
    L = [f"# NFL starting-QB adjustment backtest ({r['asof']})", "",
         f"Fit on 2025-26 ({r['games_train']} games, {r['qb_change_games_train']} with a QB change), scored on 2026-27 to date "
         f"({r['games_test']} games, {r['qb_change_games_test']} with a QB change). Fitted coefficient {r['coef_fitted']} pts per ANY/A; "
         f"a-priori {r['coef_prior']} (the live one; adoption is judged on it). Adopted: {'YES' if r['adopted'] else 'no'}.", "",
         "| Set | Version | n | Log loss | Brier | Margin MAE | Mean gap to closing spread | Games >4 pts from close |", "|---|---|---|---|---|---|---|---|"]
    for s in ("train", "test"):
        for k, v in r[s].items():
            L.append(f"| {s} | {k} | {v['n']} | {v['logloss']} | {v['brier']} | {v['mae']} | {v.get('mean_abs_gap_to_close', '')} | "
                     f"{v.get('games_gap_over_4', '')} of {v.get('games_with_close', '')} |")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    asof = dt.date.fromisoformat(a.asof)
    r = run(asof, write=not a.no_write)
    (REPORTS / f"nfl_qb_backtest_{asof}.json").write_text(json.dumps(r, indent=2, default=str))
    (REPORTS / f"nfl_qb_backtest_{asof}.md").write_text(markdown(r))
    print(markdown(r))
