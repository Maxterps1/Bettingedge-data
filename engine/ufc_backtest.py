#!/usr/bin/env python3
"""Walk-forward UFC backtest: tune the Elo ratings on 2023-2025 results, test on 2026 to date, compare with the
closing market (Action Network), calibration, CLV, rounds model. Writes calibration_ufc.json and
reports/ufc_backtest_<asof>.md/.json.

  python ufc_backtest.py --asof 2026-12-03
"""
import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from betting_model import ufc
from betting_model.config import REPORTS
from betting_model.odds import american_to_decimal, no_vig

ap = argparse.ArgumentParser()
ap.add_argument("--asof", default=dt.date.today().isoformat())
a = ap.parse_args()
logging.basicConfig(level=logging.WARNING)
asof = dt.date.fromisoformat(a.asof)
TUNE = ("2023-01-01", "2026-01-01")
TEST_START = "2026-01-01"
HALF = "2026-07-01"     # blend weight fitted on 2026 H1, scored on H2

fights = ufc.load_fights(asof)
fights = fights[fights.t < pd.Timestamp(asof, tz="UTC")]
print("fights loaded", len(fights), "completed with winner", int(fights.winner.notna().sum()))
prm, trials = ufc.tune_elo(fights, *TUNE)
f, _ = ufc.fit_elo(fights, prm)
f = ufc.finish_features(f)

# finish-round hazard and finish beta from the tuning window
tw = f[(f.t >= pd.Timestamp(TUNE[0], tz="UTC")) & (f.t < pd.Timestamp(TUNE[1], tz="UTC")) & f.decision.notna() & f.winner.notna()]
hz = {}
for R in (3, 5):
    sub = tw[(tw.sched_rounds == R) & (tw.decision == False)]
    cnt = np.array([(sub.end_round == r).sum() for r in range(1, R + 1)], float)
    hz[str(R)] = list(np.round(cnt / max(cnt.sum(), 1), 4))
yd = (tw.decision == False).astype(float).to_numpy()
best_beta = min([0.0, 0.25, 0.5, 0.75, 1.0, 1.25, 1.5],
                key=lambda b: ufc.logloss([ufc.p_finish(r, b) for _, r in tw.iterrows()], yd))
prm["finish_beta"], prm["hazard"] = best_beta, hz

is_ufc = f.event.str.startswith("UFC")
te = f[(f.t >= pd.Timestamp(TEST_START, tz="UTC")) & f.winner.notna() & is_ufc].copy()
te["y"] = (te.winner == "a").astype(float)

# market (closing) from Action Network, by US-Eastern date of each fight
dates = sorted(set(te.t.dt.tz_convert(ufc.ET).dt.date))
an_rows = ufc.an_odds(dates, asof)
mk = []
for _, r in te.iterrows():
    row, sw = ufc._orient(r, an_rows)
    m = ufc.market_summary(row, sw)
    o = m.get("open")
    mk.append({"fight_id": r.fight_id, "p_mkt": m.get("p_mkt_a"), "n_books": m.get("n_books", 0),
               "best_a": m["best_a"][1][0] if m.get("best_a") else None, "best_b": m["best_b"][1][1] if m.get("best_b") else None,
               "open_a": o[0] if o else None, "open_b": o[1] if o else None,
               "rounds_line": m.get("rounds_line"), "p_over_mkt": m.get("p_over_mkt")})
te = te.merge(pd.DataFrame(mk), on="fight_id", how="left")
wm = te[te.p_mkt.notna()].copy()


def cal_table(p, y, bins=np.linspace(0, 1, 11)):
    d = pd.DataFrame({"p": p, "y": y})
    g = d.groupby(pd.cut(d.p, bins), observed=True).agg(n=("y", "size"), pred=("p", "mean"), actual=("y", "mean"))
    return [{"bin": str(i), "n": int(r.n), "pred": round(r.pred, 3), "actual": round(r.actual, 3)} for i, r in g.iterrows() if r.n]


def boot(x, n=2000, seed=7):
    if len(x) < 5:
        return [None, None]
    s = np.random.default_rng(seed).choice(x, size=(n, len(x))).mean(axis=1)
    return [round(float(np.percentile(s, 2.5)), 3), round(float(np.percentile(s, 97.5)), 3)]


# favourite orientation for calibration so bins are not just "who is listed first"
fav = np.where(wm.p_mkt >= 0.5, 1, 0)
p_model_fav = np.where(fav, wm.p_a, 1 - wm.p_a)
p_mkt_fav = np.where(fav, wm.p_mkt, 1 - wm.p_mkt)
y_fav = np.where(fav, wm.y, 1 - wm.y)
res = {"asof": str(asof), "params": prm, "tuning_trials_top10": trials,
       "tuned_on": f"fights {TUNE[0]} to {TUNE[1]} (results only, ratings warmed up from 2008)",
       "test": {"window": f"{TEST_START} to {asof - dt.timedelta(days=1)}", "fights": int(len(te)),
                "logloss_model_all": round(ufc.logloss(te.p_a, te.y), 4),
                "accuracy_model_all": round(float(((te.p_a > 0.5) == (te.y == 1)).mean()), 4),
                "fights_with_market": int(len(wm)),
                "logloss_model": round(ufc.logloss(wm.p_a, wm.y), 4), "logloss_market": round(ufc.logloss(wm.p_mkt, wm.y), 4),
                "brier_model": round(float(np.mean((wm.p_a - wm.y) ** 2)), 4),
                "brier_market": round(float(np.mean((wm.p_mkt - wm.y) ** 2)), 4),
                "accuracy_model": round(float(((wm.p_a > 0.5) == (wm.y == 1)).mean()), 4),
                "accuracy_market": round(float(((wm.p_mkt > 0.5) == (wm.y == 1)).mean()), 4),
                "calibration_model_favourite": cal_table(p_model_fav, y_fav, np.linspace(0.3, 1, 8)),
                "calibration_market_favourite": cal_table(p_mkt_fav, y_fav, np.linspace(0.3, 1, 8))}}

# blend weight: fit on H1, score on H2
h1, h2 = wm[wm.t < pd.Timestamp(HALF, tz="UTC")], wm[wm.t >= pd.Timestamp(HALF, tz="UTC")]
grid = np.round(np.arange(0, 0.61, 0.05), 2)
ll1 = {float(w): ufc.logloss(w * h1.p_a + (1 - w) * h1.p_mkt, h1.y) for w in grid}
w_fit = min(ll1, key=ll1.get) if len(h1) >= 100 else 0.0
ll2 = {float(w): round(ufc.logloss(w * h2.p_a + (1 - w) * h2.p_mkt, h2.y), 4) for w in grid}
res["blend"] = {"fit_on": f"2026 H1 ({len(h1)} fights)", "w_fit": w_fit, "h1_logloss_by_w": {str(k): round(v, 4) for k, v in ll1.items()},
                "scored_on": f"2026 H2 ({len(h2)} fights)", "h2_logloss_by_w": {str(k): v for k, v in ll2.items()},
                "h2_market_only": ll2[0.0], "h2_at_w_fit": ll2[float(w_fit)]}
w_use = max(w_fit, 0.1)     # floor shared with the other sports: surfaces disagreements, not evidence of skill
prm["model_weight"] = w_use
prm["model_weight_fit"] = w_fit


def picks(sub, price_a_col, price_b_col, w):
    """Flag rules on sub (model blended with market p); returns rows with side, price, won."""
    out = []
    for _, r in sub.iterrows():
        for side, p_m, p_k, price, won in (("a", r.p_a, r.p_mkt, r[price_a_col], r.y == 1),
                                           ("b", 1 - r.p_a, 1 - r.p_mkt, r[price_b_col], r.y == 0)):
            if price is None or pd.isna(price):
                continue
            p = w * p_m + (1 - w) * p_k
            e = ufc.ev(p, price)
            lo, hi = prm["price_range"]
            if e >= prm["min_ev"] and (p_m - p_k) >= prm["min_prob_gap"] and lo <= price <= hi and e <= prm["max_ev"]:
                out.append({"fight_id": r.fight_id, "side": side, "price": float(price), "won": bool(won), "ev": e,
                            "p_close": p_k})
    return pd.DataFrame(out)


bet = {}
for lab, sub in (("2026 H2 (out of sample for w)", h2), ("2026 all", wm)):
    pk = picks(sub, "best_a", "best_b", w_use)
    if pk.empty:
        bet[lab] = {"bets": 0}
        continue
    prof = np.where(pk.won, pk.price.map(american_to_decimal) - 1, -1.0)
    bet[lab] = {"bets": int(len(pk)), "W": int(pk.won.sum()), "L": int((~pk.won).sum()),
                "roi_closing_best_price": round(float(prof.mean()), 3), "roi_95ci": boot(prof),
                "avg_claimed_ev": round(float(pk.ev.mean()), 3)}
res["flagged_at_closing_price"] = bet

# CLV: flag at the OPENING price (book 30) with the model, compare with the closing no-vig probability
op = wm[wm.open_a.notna() & wm.open_b.notna()].copy()
if len(op):
    op["p_open"] = [no_vig(x, y)[0] for x, y in zip(op.open_a, op.open_b)]
    rows = []
    for _, r in op.iterrows():
        for side, p_m, p_o, price, p_c, won in (("a", r.p_a, r.p_open, r.open_a, r.p_mkt, r.y == 1),
                                                ("b", 1 - r.p_a, 1 - r.p_open, r.open_b, 1 - r.p_mkt, r.y == 0)):
            p = w_use * p_m + (1 - w_use) * p_o
            if ufc.ev(p, price) >= prm["min_ev"] and (p_m - p_o) >= prm["min_prob_gap"] and prm["price_range"][0] <= price <= prm["price_range"][1]:
                rows.append({"clv": p_c * american_to_decimal(price) - 1, "moved_toward": p_c > p_o, "won": won,
                             "profit": american_to_decimal(price) - 1 if won else -1.0})
    c = pd.DataFrame(rows)
    res["clv_from_open"] = ({"bets": int(len(c)), "avg_clv_pct": round(100 * float(c.clv.mean()), 2),
                             "clv_95ci_pct": [None if x is None else round(100 * x, 2) for x in boot(c.clv.to_numpy())],
                             "line_moved_toward_model_pct": round(100 * float(c.moved_toward.mean()), 1),
                             "roi_at_open_price": round(float(c.profit.mean()), 3)} if len(c) else {"bets": 0})
    # all fights: does the line move toward the model at all?
    e_open = op.p_a - op.p_open
    move = op.p_mkt - op.p_open
    sel = e_open.abs() >= 0.05
    mv = move[sel] * np.sign(e_open[sel])
    res["open_to_close"] = {"fights_model_gap_5pts": int(sel.sum()),
                            "moved_toward_model_pct": round(100 * float((mv > 0.005).mean()), 1) if sel.sum() else None,
                            "moved_away_pct": round(100 * float((mv < -0.005).mean()), 1) if sel.sum() else None}

# rounds / goes-the-distance model
td = te[te.decision.notna()].copy()
td["p_fin"] = [ufc.p_finish(r, best_beta) for _, r in td.iterrows()]
yd2 = (td.decision == False).astype(float)
base_rate = float(yd.mean())
res["finish_model"] = {"beta": best_beta, "hazard_by_scheduled_rounds": hz, "fights": int(len(td)),
                       "logloss_model": round(ufc.logloss(td.p_fin, yd2), 4),
                       "logloss_base_rate": round(ufc.logloss(np.full(len(td), base_rate), yd2), 4),
                       "actual_finish_rate": round(float(yd2.mean()), 3), "base_rate_tuning": round(base_rate, 3)}
rl = td[td.rounds_line.notna() & td.p_over_mkt.notna() & td.fight_secs.notna()].copy()
if len(rl):
    rl["p_over_model"] = [ufc.p_over_rounds(r.p_fin, r.rounds_line, int(r.sched_rounds), np.array(hz[str(int(r.sched_rounds))]) if str(int(r.sched_rounds)) in hz else None)
                          for _, r in rl.iterrows()]
    yo = (rl.fight_secs > rl.rounds_line * 300).astype(float)
    res["rounds_totals_vs_market"] = {"fights": int(len(rl)), "logloss_model": round(ufc.logloss(rl.p_over_model, yo), 4),
                                      "logloss_market": round(ufc.logloss(rl.p_over_mkt, yo), 4)}
prm["rounds_adopted"] = bool(res.get("rounds_totals_vs_market") and
                             res["rounds_totals_vs_market"]["logloss_model"] < res["rounds_totals_vs_market"]["logloss_market"])
t = res["test"]
res["verdict"] = ("Market beats locksAI on 2026 fights: log loss {:.4f} vs {:.4f}, Brier {:.4f} vs {:.4f}. "
                  "No proven edge.".format(t["logloss_model"], t["logloss_market"], t["brier_model"], t["brier_market"])
                  if t["logloss_model"] >= t["logloss_market"] else
                  "locksAI log loss {:.4f} vs market {:.4f} on 2026 fights; small sample, not a proven edge.".format(
                      t["logloss_model"], t["logloss_market"]))
ufc.PARAMS_FILE.write_text(json.dumps({"params": prm, "tuned_on": res["tuned_on"], "asof": str(asof),
                                       "verdict": res["verdict"]}, indent=2, default=str))
REPORTS.mkdir(exist_ok=True)
(REPORTS / f"ufc_backtest_{asof}.json").write_text(json.dumps(res, indent=2, default=str))
L = [f"# UFC backtest ({asof})", "", res["verdict"], "",
     f"Ratings: Elo, tuned on {res['tuned_on']}: " + ", ".join(f"{k} {prm[k]}" for k in ("k", "init", "new_boost", "finish_mult", "decay")),
     "", "| Test 2026 | locksAI | Market (closing, no-vig median) |", "|---|---|---|",
     f"| Log loss ({t['fights_with_market']} fights with odds) | {t['logloss_model']} | {t['logloss_market']} |",
     f"| Brier | {t['brier_model']} | {t['brier_market']} |",
     f"| Picked the winner | {t['accuracy_model']} | {t['accuracy_market']} |", "",
     f"All {t['fights']} 2026 UFC fights: model log loss {t['logloss_model_all']}, accuracy {t['accuracy_model_all']}.", "",
     f"Blend weight fitted on 2026 H1: {w_fit} (used: {w_use}, floor 0.1). H2 log loss market only {res['blend']['h2_market_only']}, "
     f"at fitted weight {res['blend']['h2_at_w_fit']}.", "",
     f"Flagged plays at closing best price: {json.dumps(bet)}", "",
     f"CLV when flagging at the opening line: {json.dumps(res.get('clv_from_open'))}", "",
     f"Open to close: {json.dumps(res.get('open_to_close'))}", "",
     f"Finish model: {json.dumps(res['finish_model'])}", "",
     f"Rounds totals vs market: {json.dumps(res.get('rounds_totals_vs_market'))} (adopted for display: {prm['rounds_adopted']})", "",
     "Calibration (favourite side, model): " + json.dumps(t["calibration_model_favourite"]), "",
     "Calibration (favourite side, market): " + json.dumps(t["calibration_market_favourite"]), ""]
(REPORTS / f"ufc_backtest_{asof}.md").write_text("\n".join(L) + "\n")
print("\n".join(L))
