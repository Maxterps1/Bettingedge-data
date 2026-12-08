#!/usr/bin/env python3
"""Walk-forward test: does stats.nba.com pace/efficiency improve locksAI's NBA total and margin projections?

  python nba_stats_backtest.py --asof 2026-12-03
Fit blend weight w (proj = (1-w)*locksAI + w*stats [+ home edge for margin]) on 2025-26, score on 2026-27 to date.
Projection layer: MAE vs final score. Betting layer: when the blended projection disagrees with the CLOSING line by
>= 2 points (fixed in advance), does that side win more than 52.4%? Adopt only if test MAE improves
(in >= 95% of paired bootstrap resamples) AND the betting layer is not worse than the base model's. Writes reports/nba_stats_backtest_<asof>.json/.md
"""
import argparse
import datetime as dt
import json

import numpy as np

from betting_model import nba_stats
from betting_model.backtest import walk_forward, wilson
from betting_model.config import REPORTS, SPORTS
from betting_model.model import finalize, load_params
from betting_model.pipeline import load_sport
from betting_model.ratings import add_rest

GAP = 2.0


def side_record(proj, line, actual):
    d = proj - line
    pick = np.sign(d)
    res = np.sign(actual - line)
    m = (np.abs(d) >= GAP) & (res != 0) & np.isfinite(line)
    w = int((pick[m] == res[m]).sum()); n = int(m.sum())
    return {"n": n, "win_pct": round(100 * w / n, 1) if n else None, "ci95": [round(100 * x, 1) for x in wilson(w, n)] if n else None}


def main():
    ap = argparse.ArgumentParser(); ap.add_argument("--asof", default=str(dt.date.today())); a = ap.parse_args()
    asof = dt.date.fromisoformat(a.asof)
    prm = load_params("nba")
    prm.pop("stats_blend", None)   # test against locksAI WITHOUT the blend
    games = add_rest(load_sport("nba", asof))
    feats = nba_stats.features_for(games)
    cfg = SPORTS["nba"]
    tr = finalize("nba", walk_forward("nba", games, *cfg.seasons["2025-26"], prm), prm)
    te = finalize("nba", walk_forward("nba", games, cfg.seasons["2026-27"][0], str(asof - dt.timedelta(days=1)), prm), prm)
    out = {"asof": a.asof, "source": "stats.nba.com leaguegamelog", "gap_points": GAP}
    for f in (tr, te):
        f.drop(columns=[c for c in feats.columns if c != "game_id" and c in f], inplace=True)
    tr, te = tr.merge(feats, on="game_id"), te.merge(feats, on="game_id")
    tr = tr[(tr.home_n >= 10) & (tr.away_n >= 10)]; te = te[(te.home_n >= 5) & (te.away_n >= 5)]
    decision = {}
    for kind in ("total", "margin"):
        def actual(f): return (f.home_score + f.away_score if kind == "total" else f.home_score - f.away_score).to_numpy(float)
        base_col = "proj_total" if kind == "total" else "proj_margin"
        def blend(f, w, c):
            return (1 - w) * f[base_col].to_numpy(float) + w * (f[f"stats_{kind}"].to_numpy(float) + c)
        best = None
        for w in np.arange(0, 1.01, 0.05):
            c = float(np.mean(actual(tr) - tr[f"stats_{kind}"]))   # bias / home edge of the stats projection
            mae = float(np.mean(np.abs(actual(tr) - blend(tr, w, c))))
            if best is None or mae < best[0]:
                best = (mae, round(float(w), 2), c)
        _, w, c = best
        line = (lambda f: f.total.to_numpy(float)) if kind == "total" else (lambda f: -f.spread_home.to_numpy(float))
        r = {"fitted_weight": w, "offset": round(c, 2),
             "train": {"n": len(tr), "mae_base": round(float(np.mean(np.abs(actual(tr) - tr[base_col]))), 3),
                       "mae_blend": round(best[0], 3)},
             "test": {"n": len(te), "mae_base": round(float(np.mean(np.abs(actual(te) - te[base_col]))), 3),
                      "mae_blend": round(float(np.mean(np.abs(actual(te) - blend(te, w, c)))), 3),
                      "mae_closing_line": round(float(np.nanmean(np.abs(actual(te) - line(te)))), 3),
                      "bets_base_vs_close": side_record(te[base_col].to_numpy(float), line(te), actual(te)),
                      "bets_blend_vs_close": side_record(blend(te, w, c), line(te), actual(te))}}
        t = r["test"]
        e_base = np.abs(actual(te) - te[base_col].to_numpy(float)); e_bl = np.abs(actual(te) - blend(te, w, c))
        rng = np.random.default_rng(7); idx = rng.integers(0, len(te), size=(4000, len(te)))
        share = float(((e_base[idx] - e_bl[idx]).mean(axis=1) > 0).mean())
        t["bootstrap_share_blend_better"] = round(share, 3)
        bb, bl = t["bets_base_vs_close"]["win_pct"] or 0, t["bets_blend_vs_close"]["win_pct"] or 0
        r["adopt"] = bool(w > 0 and t["mae_blend"] < t["mae_base"] and bl >= bb and share >= 0.95)
        out[kind] = r
        decision[kind] = {"weight": w if r["adopt"] else 0.0, "offset": round(c, 2), "adopted": r["adopt"]}
    out["decision"] = decision
    from betting_model.model import PARAMS_FILE
    (PARAMS_FILE.parent / "calibration_nba_stats.json").write_text(json.dumps({**decision, "asof": a.asof,
        "source": "nba_stats_backtest.py"}, indent=1))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"nba_stats_backtest_{a.asof}.json").write_text(json.dumps(out, indent=1))
    md = [f"# stats.nba.com pace/efficiency walk-forward test ({a.asof})", "",
          "Tuned on 2025-26, tested on 2026-27 to date. Betting layer: side the projection favours vs the closing line when it disagrees by 2+ points (break-even 52.4%).", ""]
    for k in ("total", "margin"):
        r = out[k]; t = r["test"]
        md += [f"## {k}", f"- fitted stats weight {r['fitted_weight']} (offset {r['offset']}), adopted: {r['adopt']}",
               f"- test MAE: locksAI {t['mae_base']}, blend {t['mae_blend']}, closing line {t['mae_closing_line']} (n={t['n']}); bootstrap share blend better: {t.get('bootstrap_share_blend_better')} (adoption needs 0.95)",
               f"- vs close: locksAI {t['bets_base_vs_close']}, blend {t['bets_blend_vs_close']}", ""]
    (REPORTS / f"nba_stats_backtest_{a.asof}.md").write_text("\n".join(md))
    print(json.dumps(out, indent=1))


if __name__ == "__main__":
    main()
