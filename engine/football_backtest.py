#!/usr/bin/env python3
"""Walk-forward test of the football factors (rest / bye / short week, travel, time zones, QB change, weather).

  python football_backtest.py --asof 2026-12-03 [--sports nfl,ncaaf] [--no-write]

Coefficients are fitted on 2025-26 (least squares on locksAI's residual) and scored on 2026-27 to date.
Rule (same as the other sports): a margin factor is adopted only if out-of-sample win log loss AND margin MAE both
improve; a total factor only if out-of-sample over/under log loss (vs the closing total) AND total MAE both improve.
Adopted factors are refit jointly and kept only if the joint set still improves both. Results go to
calibration.json[sport].factors (used by run_daily.py / export_slate_games.py) and reports/football_backtest_<asof>.md/.json.
"""
import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from betting_model.backtest import _logloss, walk_forward, wilson
from betting_model.config import REPORTS, SPORTS
from betting_model.football import MARGIN_FACTORS, TOTAL_FACTORS, football_factors
from betting_model.model import PARAMS_FILE, finalize, load_params
from betting_model.odds import norm_cdf
from betting_model.pipeline import load_sport
from betting_model.ratings import add_rest


def m_metrics(f, add):
    y = (f.home_score > f.away_score).to_numpy(float)
    keep = f.home_score != f.away_score
    mm = f.proj_margin.to_numpy(float) + add
    p = np.array([norm_cdf(v / f.attrs["sigma"]) for v in mm])
    act = (f.home_score - f.away_score).to_numpy(float)
    return {"logloss": round(_logloss(p[keep], y[keep]), 5), "mae": round(float(np.mean(np.abs(act - mm))), 4)}


def t_metrics(f, add):
    tt = f.total.notna().to_numpy()
    pt = f.proj_total.to_numpy(float) + add
    act = (f.home_score + f.away_score).to_numpy(float)
    line = f.total.to_numpy(float)
    ok = tt & (act != line)
    p = np.array([1 - norm_cdf((l - m) / f.attrs["tsigma"]) for m, l in zip(pt, line)])
    y = (act > line).astype(float)
    return {"logloss": round(_logloss(p[ok], y[ok]), 5), "mae": round(float(np.mean(np.abs(act - pt))), 4)}


def fit(X, r):
    X = np.atleast_2d(X.T).T if X.ndim == 1 else X
    c, *_ = np.linalg.lstsq(X, r, rcond=None)
    return c


def ats(f, x, coef):
    sel = (x * coef != 0) & f.spread_home.notna()
    side_home = (x * coef > 0)[sel]
    a = (f.home_score - f.away_score + f.spread_home)[sel].to_numpy(float)
    s = np.where(side_home, a, -a)
    w, l = int((s > 0).sum()), int((s < 0).sum())
    return {"n": w + l, "win_pct": round(100 * w / (w + l), 1) if w + l else None,
            "ci95": [round(100 * v, 1) for v in wilson(w, w + l)] if w + l else None}


def run(sport, asof, write=True):
    cfg = SPORTS[sport]
    prm = load_params(sport)
    games = add_rest(load_sport(sport, asof))
    ff = football_factors(sport, games, asof)
    tr = finalize(sport, walk_forward(sport, games, *cfg.seasons["2025-26"], prm), prm)
    te = finalize(sport, walk_forward(sport, games, cfg.seasons["2026-27"][0], (asof - dt.timedelta(days=1)).isoformat(), prm), prm)
    tr, te = tr.merge(ff, on="game_id", how="left"), te.merge(ff, on="game_id", how="left")
    for f in (tr, te):
        f.attrs["sigma"], f.attrs["tsigma"] = prm["margin_sigma"], prm["total_sigma"]
        for c in MARGIN_FACTORS + TOTAL_FACTORS:
            f[c] = f[c].fillna(0.0)
    res = {"games_train": int(len(tr)), "games_test": int(len(te)), "factors": {},
           "coverage": {"weather_known_test": int(te.wind_mph.notna().sum()) if "wind_mph" in te else 0,
                        "outdoor_test": int((te.get("indoor").fillna(False) == False).sum()) if "indoor" in te else None}}  # noqa: E712
    base_m_tr, base_m_te = m_metrics(tr, 0), m_metrics(te, 0)
    base_t_tr, base_t_te = t_metrics(tr, 0), t_metrics(te, 0)
    res["base"] = {"margin_train": base_m_tr, "margin_test": base_m_te, "total_train": base_t_tr, "total_test": base_t_te}
    r_m = (tr.home_score - tr.away_score - tr.proj_margin).to_numpy(float)
    r_t = (tr.home_score + tr.away_score - tr.proj_total).to_numpy(float)
    adopted = {"margin": [], "total": []}
    for target, names, resid, met, base in (("margin", MARGIN_FACTORS, r_m, m_metrics, base_m_te),
                                            ("total", TOTAL_FACTORS, r_t, t_metrics, base_t_te)):
        for k in names:
            x_tr, x_te = tr[k].to_numpy(float), te[k].to_numpy(float)
            if np.allclose(x_tr, 0) or np.allclose(x_te, 0):
                res["factors"][k] = {"target": target, "adopted": False, "note": ("always zero in the train or test season (for short_week: both teams are on the same short week, so the home-minus-away difference is zero; for NCAAF qb_change: no QB data collected)")}
                continue
            c = float(fit(x_tr, resid)[0])
            t_tr, t_te = met(tr, c * x_tr), met(te, c * x_te)
            base_tr = base_m_tr if target == "margin" else base_t_tr
            ok = t_te["logloss"] < base["logloss"] and t_te["mae"] < base["mae"]
            rec = {"target": target, "coef": round(c, 4), "train": t_tr, "test": t_te,
                   "train_change": {"logloss": round(t_tr["logloss"] - base_tr["logloss"], 5), "mae": round(t_tr["mae"] - base_tr["mae"], 4)},
                   "test_change": {"logloss": round(t_te["logloss"] - base["logloss"], 5), "mae": round(t_te["mae"] - base["mae"], 4)},
                   "adopted": bool(ok)}
            if target == "margin":
                rec["ats_closing_test"] = ats(te, x_te, c)
            res["factors"][k] = rec
            if ok:
                adopted[target].append(k)
    # joint refit
    for target, resid, met, base in (("margin", r_m, m_metrics, base_m_te), ("total", r_t, t_metrics, base_t_te)):
        ks = adopted[target]
        if len(ks) < 2:
            continue
        C = fit(tr[ks].to_numpy(float), resid)
        tt = met(te, te[ks].to_numpy(float) @ C)
        ok = tt["logloss"] < base["logloss"] and tt["mae"] < base["mae"]
        res[f"joint_{target}"] = {"factors": ks, "coefs": [round(float(c), 4) for c in C], "test": tt, "joint_ok": bool(ok)}
        if ok:
            for k, c in zip(ks, C):
                res["factors"][k]["coef"] = round(float(c), 4)
        else:   # keep only the single best one
            best = min(ks, key=lambda k: res["factors"][k]["test_change"]["logloss"])
            for k in ks:
                res["factors"][k]["adopted"] = k == best
    if write:
        allp = json.loads(PARAMS_FILE.read_text())
        sp = allp.setdefault(sport, {})
        sp["factors"] = {k: {"adopted": v["adopted"], "coef": v.get("coef", 0.0), "target": v["target"],
                             "test_change": v.get("test_change"), "tested": f"2025-26 fit, 2026-27 to {asof} test"}
                         for k, v in res["factors"].items()}
        PARAMS_FILE.write_text(json.dumps(allp, indent=2, default=str))
    return res


def markdown(results, asof):
    L = [f"# Football factor backtest ({asof})", "",
         "Fit on 2025-26, scored on 2026-27 to date. Adopt only if out-of-sample log loss AND MAE both improve.", ""]
    for s, r in results.items():
        b = r["base"]
        L += [f"## {s.upper()} ({r['games_train']} train / {r['games_test']} test games)", "",
              f"Base test: win log loss {b['margin_test']['logloss']}, margin MAE {b['margin_test']['mae']}; "
              f"over/under log loss {b['total_test']['logloss']}, total MAE {b['total_test']['mae']}.", "",
              "| Factor | Target | Coef | Test log loss change | Test MAE change | Adopted | ATS at close (test) |", "|---|---|---|---|---|---|---|"]
        for k, v in r["factors"].items():
            if "coef" not in v:
                L.append(f"| {k} | {v['target']} | | | | no ({v['note']}) | |")
                continue
            a = v.get("ats_closing_test") or {}
            L.append(f"| {k} | {v['target']} | {v['coef']:+.3f} | {v['test_change']['logloss']:+.5f} | {v['test_change']['mae']:+.4f} | "
                     f"{'YES' if v['adopted'] else 'no'} | {a.get('win_pct', '')}% of {a.get('n', '')} |" if a else
                     f"| {k} | {v['target']} | {v['coef']:+.3f} | {v['test_change']['logloss']:+.5f} | {v['test_change']['mae']:+.4f} | "
                     f"{'YES' if v['adopted'] else 'no'} | |")
        for t in ("margin", "total"):
            if f"joint_{t}" in r:
                L.append(f"\nJoint {t}: {json.dumps(r[f'joint_{t}'])}")
        L.append(f"\nWeather coverage (test): {r['coverage']}\n")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sports", default="nfl,ncaaf")
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    asof = dt.date.fromisoformat(a.asof)
    out = REPORTS / f"football_backtest_{asof}.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    for s in a.sports.split(","):
        print("==", s, flush=True)
        results[s] = run(s, asof, write=not a.no_write)
        out.write_text(json.dumps(results, indent=2, default=str))
        (REPORTS / f"football_backtest_{asof}.md").write_text(markdown(results, asof))
    print((REPORTS / f"football_backtest_{asof}.md").read_text())
