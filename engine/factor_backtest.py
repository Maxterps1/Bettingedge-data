#!/usr/bin/env python3
"""Walk-forward backtest of situational and market factors, plus the fade-the-public test.

  python factor_backtest.py --asof 2026-12-03 [--sports nba,nhl,ncaab] [--no-write]

Two layers, both fitted on 2025-26 and scored on 2026-27 to date:
  1. Projection layer: does adding the factor to locksAI's margin improve out-of-sample win log loss AND margin MAE?
     (base = locksAI incl. any adopted injury adjustment). Adopted factors are written to calibration.json[sport].factors
     and used by run_daily.py.
  2. Betting layer: against the CLOSING spread, does the factor's direction (sign fitted on 2025-26) cover more than
     52.4% (the -110 break-even) on 2026-27? Only then may it be used as a pick signal.
Fade the public: spread/total/moneyline results of the side holding >= T% of tickets (T chosen on 2025-26).
Writes reports/factor_backtest_<asof>.md/.json.
"""
import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from betting_model import players
from betting_model.backtest import _brier, _logloss, walk_forward, wilson
from betting_model.config import REPORTS, SPORTS
from betting_model.factors import MARKET_FACTORS, TEAM_FACTORS, market_factors, team_factors
from betting_model.injuries import history_features, load_injury_params
from betting_model.markets import completed_table
from betting_model.model import PARAMS_FILE, finalize, load_params
from betting_model.pipeline import load_sport
from betting_model.ratings import add_rest

BREAK_EVEN = 0.5238


def metrics(f):
    y = (f.home_score > f.away_score).to_numpy(float)
    m = (f.home_score - f.away_score).to_numpy(float)
    return {"n": int(len(f)), "logloss": round(_logloss(f.p_home_win, y), 5),
            "margin_mae": round(float(np.mean(np.abs(m - f.proj_margin))), 4)}


def ats(sub, side_home):
    """Cover record at the closing spread for the chosen side (bool array: True = home)."""
    a = (sub.home_score - sub.away_score + sub.spread_home).to_numpy(float)
    s = np.where(side_home, a, -a)
    w, l = int((s > 0).sum()), int((s < 0).sum())
    n = w + l
    return {"n": n, "win_pct": round(100 * w / n, 1) if n else None,
            "ci95": [round(100 * x, 1) for x in wilson(w, n)] if n else None}


def ml_roi(sub, side_home):
    """Moneyline profit per unit at the closing median prices for the chosen side, with a bootstrap 95% CI."""
    from betting_model.backtest import bootstrap_roi
    price = np.where(side_home, sub.ml_home, sub.ml_away).astype(float)
    won = np.where(side_home, sub.home_score > sub.away_score, sub.away_score > sub.home_score)
    dec = np.where(price > 0, 1 + price / 100, 1 + 100 / np.abs(price))
    prof = np.where(won, dec - 1, -1.0)
    lo, hi = bootstrap_roi(prof)
    return {"n": int(len(prof)), "win_pct": round(100 * float(won.mean()), 1), "roi_pct": round(100 * float(prof.mean()), 1),
            "ci95": [round(100 * lo, 1), round(100 * hi, 1)]}


def run(sport, asof, write=True):
    cfg = SPORTS[sport]
    prm = load_params(sport)
    games = add_rest(load_sport(sport, asof))
    tr_s, tr_e = cfg.seasons["2025-26"]
    te_s, end = cfg.seasons["2026-27"][0], (asof - dt.timedelta(days=1)).isoformat()
    comp_tr = walk_forward(sport, games, tr_s, tr_e, prm)
    comp_te = walk_forward(sport, games, te_s, end, prm)
    ip = load_injury_params(sport)
    if ip.get("adopted"):
        feats, _ = history_features(sport, games[games.completed & (games.date <= end)], players.load(sport),
                                    prm["half_life"], ip.get("repl_mult"))
        for c in (comp_tr, comp_te):
            mm = c[["game_id"]].merge(feats, on="game_id", how="left").fillna(0)
            c["adj_home"] = c["adj_home"].to_numpy() + ip["k"] * (mm.home_inj - mm.away_inj).to_numpy() + \
                ip.get("k_goalie", 0) * (mm.home_goalie - mm.away_goalie).to_numpy()
    tf = team_factors(games)
    mk = completed_table(sport, asof, games)
    mf = market_factors(mk) if len(mk) else pd.DataFrame(columns=["game_id"] + MARKET_FACTORS)
    X = tf.merge(mf, on="game_id", how="left")
    res = {"sport": sport, "factors": {}}
    base_tr, base_te = finalize(sport, comp_tr, prm), finalize(sport, comp_te, prm)
    mtr, mte = metrics(base_tr), metrics(base_te)
    res["base_test"] = mte
    dtr = base_tr.merge(X, on="game_id", how="left")
    dte = base_te.merge(X, on="game_id", how="left")
    r_tr = ((dtr.home_score - dtr.away_score) - dtr.proj_margin).to_numpy(float)

    def model_layer(cols):
        xtr = dtr[cols].fillna(0).to_numpy(float)
        beta, *_ = np.linalg.lstsq(xtr, r_tr, rcond=None)
        out = {}
        for lab, comp, d in (("train", comp_tr, dtr), ("test", comp_te, dte)):
            c = comp.copy()
            c["adj_home"] = c["adj_home"].to_numpy() + d[cols].fillna(0).to_numpy(float) @ beta
            out[lab] = metrics(finalize(sport, c, prm))
        return [round(float(b), 4) for b in beta], out

    if sport == "nhl" and len(mk):   # puck lines are priced far from -110, so NHL is graded on the moneyline
        px = mk[["game_id", "ml_home", "ml_away"]]
        for d in (dtr, dte):
            for c in ("ml_home", "ml_away"):
                d[c] = d.game_id.map(px.set_index("game_id")[c])

    def bet_layer(col):
        if sport == "nhl":
            return ml_layer(col)
        tr = dtr.dropna(subset=[col, "spread_home"])
        te = dte.dropna(subset=[col, "spread_home"])
        tr, te = tr[tr[col] != 0], te[te[col] != 0]
        if len(tr) < 50 or len(te) < 20:
            return {"note": "not enough games with this factor"}
        a = (tr.home_score - tr.away_score + tr.spread_home).to_numpy(float)
        b = float(np.sum(a * tr[col]) / np.sum(tr[col] ** 2))
        cut = float(np.median(np.abs(tr[col])))
        trs, tes = tr[np.abs(tr[col]) >= cut], te[np.abs(te[col]) >= cut]
        rtr, rte = ats(trs, (b * trs[col] > 0).to_numpy()), ats(tes, (b * tes[col] > 0).to_numpy())
        ok = (rtr["win_pct"] or 0) >= 100 * BREAK_EVEN and (rte["win_pct"] or 0) >= 100 * BREAK_EVEN
        return {"direction": "with factor" if b > 0 else "against factor", "min_abs": round(cut, 2), "train": rtr,
                "test": rte, "usable_as_pick_signal": bool(ok)}

    def ml_layer(col):
        okp = lambda d: d[(d.ml_home.abs() >= 100) & (d.ml_away.abs() >= 100)]
        tr = okp(dtr.dropna(subset=[col, "ml_home", "ml_away"]))
        te = okp(dte.dropna(subset=[col, "ml_home", "ml_away"]))
        tr, te = tr[tr[col] != 0], te[te[col] != 0]
        if len(tr) < 50 or len(te) < 20:
            return {"note": "not enough games with this factor"}
        a = (tr.home_score - tr.away_score).to_numpy(float)
        b = float(np.sum(np.sign(a) * tr[col]) / np.sum(tr[col] ** 2))
        cut = float(np.median(np.abs(tr[col])))
        trs, tes = tr[np.abs(tr[col]) >= cut], te[np.abs(te[col]) >= cut]
        rtr, rte = ml_roi(trs, (b * trs[col] > 0).to_numpy()), ml_roi(tes, (b * tes[col] > 0).to_numpy())
        ok = rtr["roi_pct"] > 0 and rte["roi_pct"] > 0
        return {"direction": "with factor" if b > 0 else "against factor", "min_abs": round(cut, 2), "graded": "moneyline ROI at closing price",
                "train": rtr, "test": rte, "usable_as_pick_signal": bool(ok)}

    for col in TEAM_FACTORS + MARKET_FACTORS:
        beta, ml = model_layer([col])
        adopted = col in TEAM_FACTORS and ml["test"]["logloss"] < mte["logloss"] and ml["test"]["margin_mae"] < mte["margin_mae"]
        res["factors"][col] = {"coef": beta[0], "train": ml["train"], "test": ml["test"],
                               "test_logloss_change": round(ml["test"]["logloss"] - mte["logloss"], 5),
                               "test_mae_change": round(ml["test"]["margin_mae"] - mte["margin_mae"], 4),
                               "coverage_test": int(dte[col].notna().sum()), "adopted_in_projection": bool(adopted),
                               "vs_closing_line": bet_layer(col)}
    beta, ml = model_layer(TEAM_FACTORS)
    res["joint_team_factors"] = {"coefs": dict(zip(TEAM_FACTORS, beta)), "test": ml["test"],
                                 "test_logloss_change": round(ml["test"]["logloss"] - mte["logloss"], 5),
                                 "test_mae_change": round(ml["test"]["margin_mae"] - mte["margin_mae"], 4)}
    # several singles passed: refit them jointly on 2025-26 and keep the set only if the joint fit still beats the
    # base on both test metrics; otherwise keep just the best single factor (avoids double counting correlated factors)
    chosen = [k for k, v in res["factors"].items() if v["adopted_in_projection"]]
    if len(chosen) > 1:
        jb, jm = model_layer(chosen)
        ok = jm["test"]["logloss"] < mte["logloss"] and jm["test"]["margin_mae"] < mte["margin_mae"]
        res["adopted_set"] = {"factors": chosen, "coefs": dict(zip(chosen, jb)), "joint_ok": bool(ok),
                              "test_logloss_change": round(jm["test"]["logloss"] - mte["logloss"], 5),
                              "test_mae_change": round(jm["test"]["margin_mae"] - mte["margin_mae"], 4)}
        if ok:
            for k, b in zip(chosen, jb):
                res["factors"][k]["coef_in_use"] = b
        else:
            best = min(chosen, key=lambda k: res["factors"][k]["test_logloss_change"])
            for k in chosen:
                if k != best:
                    res["factors"][k]["adopted_in_projection"] = False
            res["adopted_set"]["kept"] = best
    mk.attrs["sport"] = sport
    res["fade_public"] = fade_public(mk)
    if write:
        allp = json.loads(PARAMS_FILE.read_text())
        allp.setdefault(sport, {})["factors"] = {
            k: {"coef": v.get("coef_in_use", v["coef"]), "adopted": v["adopted_in_projection"],
                "pick_signal": bool(v["vs_closing_line"].get("usable_as_pick_signal", False))}
            for k, v in res["factors"].items()}
        allp[sport]["factors_asof"] = str(asof)
        PARAMS_FILE.write_text(json.dumps(allp, indent=2))
    return res


def sport_of(mk):
    return mk.attrs.get("sport", "")


def fade_public(mk):
    """Public side = side with >= T% of tickets. Spread and total graded at the closing number; moneyline ROI at the
    closing median price. T picked on 2025-26 (best fade result), then reported on 2026-27."""
    if mk is None or mk.empty:
        return {"note": "no public split data"}
    mk = mk.copy()
    mk["season"] = np.where(mk.start_utc < "2026-08-01", "2025-26", "2026-27")
    out = {}
    for market in ("spread", "total", "moneyline"):
        if market == "spread" and sport_of(mk) == "nhl":
            out[market] = {"verdict": "not tested: NHL puck lines are priced far from -110, see moneyline"}
            continue
        per = {}
        for T in (55, 60, 65, 70, 75):
            for season, d in mk.groupby("season"):
                if market == "spread":
                    t = d.spread_tickets_home
                    d = d[t.notna() & (t > 0) & d.spread_home.notna()]
                    t = d.spread_tickets_home
                    pub = d[(t >= T) | (t <= 100 - T)]
                    a = (pub.home_score - pub.away_score + pub.spread_home)
                    s = np.where(pub.spread_tickets_home >= T, a, -a)
                    w, l = int((s < 0).sum()), int((s > 0).sum())       # fade wins when the public side fails
                    units = None
                elif market == "total":
                    t = d.total_over_tickets
                    d = d[t.notna() & (t > 0) & d.total.notna()]
                    t = d.total_over_tickets
                    pub = d[(t >= T) | (t <= 100 - T)]
                    a = (pub.home_score + pub.away_score - pub.total)
                    s = np.where(pub.total_over_tickets >= T, a, -a)
                    w, l = int((s < 0).sum()), int((s > 0).sum())
                    units = None
                else:
                    t = d.ml_tickets_home
                    d = d[t.notna() & (t > 0) & (d.ml_home.abs() >= 100) & (d.ml_away.abs() >= 100)]
                    t = d.ml_tickets_home
                    pub = d[(t >= T) | (t <= 100 - T)]
                    home_pub = (pub.ml_tickets_home >= T).to_numpy()
                    home_won = (pub.home_score > pub.away_score).to_numpy()
                    fade_price = np.where(home_pub, pub.ml_away, pub.ml_home).astype(float)
                    fade_won = np.where(home_pub, ~home_won, home_won)
                    dec = np.where(fade_price > 0, 1 + fade_price / 100, 1 + 100 / np.abs(fade_price))
                    prof = np.where(fade_won, dec - 1, -1.0)
                    w, l = int(fade_won.sum()), int((~fade_won).sum())
                    units = round(float(prof.sum()), 2)
                    from betting_model.backtest import bootstrap_roi
                    roi_ci = [round(100 * x, 1) for x in bootstrap_roi(prof)]
                n = w + l
                per[(T, season)] = {"n": n, "fade_win_pct": round(100 * w / n, 1) if n else None,
                                    "ci95": [round(100 * x, 1) for x in wilson(w, n)] if n else None,
                                    **({"fade_units_at_close": units, "fade_roi_pct": round(100 * units / n, 1) if n else None,
                                        "fade_roi_ci95": roi_ci}
                                       if units is not None else {})}
        key = "fade_roi_pct" if market == "moneyline" else "fade_win_pct"
        cand = [T for T in (55, 60, 65, 70, 75) if per.get((T, "2025-26"), {}).get("n", 0) >= 50]
        bestT = max(cand, key=lambda T: per[(T, "2025-26")][key] or -99) if cand else 60
        tr, te = per.get((bestT, "2025-26"), {}), per.get((bestT, "2026-27"), {})
        if market == "moneyline":
            good = (tr.get("fade_roi_pct") or -1) > 0 and (te.get("fade_roi_pct") or -1) > 0
        else:
            good = (tr.get("fade_win_pct") or 0) >= 52.4 and (te.get("fade_win_pct") or 0) >= 52.4
        weak = market == "moneyline" and good and (te.get("fade_roi_ci95") or [0])[0] <= 0
        out[market] = {"threshold_tickets_pct": bestT, "train_2025_26": tr, "test_2026_27": te, "usable": bool(good),
                       "weak": bool(weak),
                       "all_thresholds": {f"{T}% {s}": v for (T, s), v in per.items()},
                       "verdict": (("fading the public made money in both seasons, but the 95% interval includes zero: weak "
                                    "evidence, tie-breaker only") if weak else
                                   "fading the public beat break-even in both seasons (usable, small sample caveats apply)"
                                   if good else "no reliable edge: fading the public did not beat break-even out of sample")}
    return out


def markdown(results, asof):
    L = [f"# Factor backtest ({asof})", "",
         "Fitted on 2025-26, scored on 2026-27 to date. Projection layer: change in out-of-sample win log loss and "
         "margin MAE when the factor is added to locksAI (negative = better). Betting layer: the factor's direction "
         "against the CLOSING spread (break-even 52.4%). Weather: no outdoor games in these sports.", ""]
    for s, r in results.items():
        L += [f"## {s.upper()} (test games {r['base_test']['n']}, base log loss {r['base_test']['logloss']}, MAE {r['base_test']['margin_mae']})", "",
              "| Factor | Coef | Test log loss change | Test MAE change | In projection | ATS vs close: train | ATS vs close: test | Pick signal |",
              "|---|---|---|---|---|---|---|---|"]
        for f, v in r["factors"].items():
            b = v["vs_closing_line"]
            if b.get("graded"):
                tr = f"ML ROI {b['train']['roi_pct']}% (n={b['train']['n']})"
                te = f"ML ROI {b['test']['roi_pct']}% (n={b['test']['n']}, CI {b['test']['ci95']})"
            else:
                tr = f"{b['train']['win_pct']}% (n={b['train']['n']})" if "train" in b else b.get("note", "")
                te = f"{b['test']['win_pct']}% (n={b['test']['n']}, CI {b['test']['ci95']})" if "test" in b else ""
            L.append(f"| {f} | {v['coef']} | {v['test_logloss_change']:+.5f} | {v['test_mae_change']:+.4f} | "
                     f"{'yes' if v['adopted_in_projection'] else 'no'} | {tr} | {te} | {'yes' if b.get('usable_as_pick_signal') else 'no'} |")
        j = r["joint_team_factors"]
        L += ["", f"All team factors together: test log loss change {j['test_logloss_change']:+.5f}, MAE change {j['test_mae_change']:+.4f}."]
        if r.get("adopted_set"):
            a = r["adopted_set"]
            L.append(f"Factors that passed alone, refit together ({', '.join(a['factors'])}): test log loss change "
                     f"{a['test_logloss_change']:+.5f}, MAE change {a['test_mae_change']:+.4f}; "
                     + ("kept together with joint coefficients." if a["joint_ok"] else f"joint fit failed, kept only {a.get('kept')}."))
        L += ["",
              "Fade the public (side with at least T% of tickets; T chosen on 2025-26):", ""]
        for m, v in r["fade_public"].items():
            if isinstance(v, dict) and "train_2025_26" not in v:
                L.append(f"- {m}: {v.get('verdict', v.get('note', ''))}")
            elif isinstance(v, dict):
                L.append(f"- {m}: T={v['threshold_tickets_pct']}%; 2025-26 {v['train_2025_26']}; 2026-27 {v['test_2026_27']}. Verdict: {v['verdict']}.")
        L.append("")
    return "\n".join(L) + "\n"


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--sports", default="nba,nhl,ncaab")
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    ap.add_argument("--no-write", action="store_true")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    asof = dt.date.fromisoformat(a.asof)
    out = REPORTS / f"factor_backtest_{asof}.json"
    results = json.loads(out.read_text()) if out.exists() else {}
    for s in a.sports.split(","):
        print("==", s, flush=True)
        results[s] = run(s, asof, write=not a.no_write)
        out.write_text(json.dumps(results, indent=2, default=str))
        (REPORTS / f"factor_backtest_{asof}.md").write_text(markdown(results, asof))
    print(open(REPORTS / f"factor_backtest_{asof}.md").read())
