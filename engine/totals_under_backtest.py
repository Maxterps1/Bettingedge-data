#!/usr/bin/env python3
"""Per-sport UNDER backtest for the totals leans (the "books shade totals high because the public likes overs" idea).

  python totals_under_backtest.py --asof 2026-12-15 [--csv reports/totals_backtest_<asof>.csv]

Inputs: the walk-forward model totals from totals_backtest.py (no lookahead), the closing and opening consensus totals and
closing Under prices from load_sport, and the Action Network public over-ticket % snapshots in history/lines.sqlite.
Rules are fitted on 2025-26 (TRAIN) and scored on 2026-27 to date (TEST, never used to choose them). Units use the
closing Under price when it looks like a full-game price (-135..+120), else -110. A rule is ADOPTED for a sport only if
on TEST: units > 0 (beats the vig), better than betting every under, positive in both halves of the test dates, a
date-block bootstrap P(units > 0) >= 0.80 and at least MIN_N bets. Many rules x sports are tried, so the bar is strict.
Writes reports/totals_under_backtest_<asof>.json/.md and history/totals_lean_rules.json (adopted + best tracking rules).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging
import math
import sqlite3

import numpy as np
import pandas as pd

from betting_model.config import REPORTS, ROOT
from betting_model.pipeline import load_sport

SPORTS = ("nba", "nhl", "ncaab", "nfl", "ncaaf")
MIN_N = {"nba": 100, "nhl": 100, "ncaab": 150, "nfl": 50, "ncaaf": 100}
GAP_GRID = {"nba": (0, 2, 4, 6), "ncaab": (0, 2, 4, 6), "nhl": (0, 0.25, 0.5), "nfl": (0, 1.5, 3, 5), "ncaaf": (0, 1.5, 3, 5)}
MOVE_GRID = {"nba": (1, 2, 3), "ncaab": (1, 2, 3), "nhl": (0.5,), "nfl": (0.5, 1, 2), "ncaaf": (0.5, 1.5, 3)}
Z_GRID = (0.0, 0.5, 1.0)
RULES_OUT = ROOT / "history" / "totals_lean_rules.json"


def wilson(w, n, z=1.96):
    if n == 0:
        return (0.0, 1.0)
    p = w / n; d = 1 + z * z / n; c = p + z * z / (2 * n); h = z * math.sqrt(p * (1 - p) / n + z * z / (4 * n * n))
    return ((c - h) / d, (c + h) / d)


def price_ok(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return -110.0
    return p if (-135 <= p <= -100 or 100 <= p <= 120) else -110.0


def win_units(p):
    return 100 / -p if p < 0 else p / 100


def load(asof: dt.date, csv: str | None) -> pd.DataFrame:
    proj = pd.read_csv(csv) if csv else pd.DataFrame()
    frames = []
    for s in SPORTS:
        g = load_sport(s, asof)
        g = g.dropna(subset=["total", "home_score", "away_score"]).copy()
        g = g[g.season.isin(["2025-26", "2026-27"])]
        g["sport"] = s
        frames.append(g[["sport", "season", "date", "game_id", "home_name", "away_name", "total", "an_open_total",
                         "under_odds", "home_score", "away_score"]])
    d = pd.concat(frames, ignore_index=True)
    d["game_id"] = d.game_id.astype(str)
    if len(proj):
        p = proj[["sport", "game_id", "proj_total"]].copy()
        p["game_id"] = p.game_id.astype(str)
        d = d.merge(p.drop_duplicates(["sport", "game_id"]), on=["sport", "game_id"], how="left")
    else:
        d["proj_total"] = np.nan
    d["actual"] = d.home_score + d.away_score
    d["gap_under"] = d.total - d.proj_total                 # + = model total below the market
    d["move"] = d.total - d.an_open_total                    # + = total moved up from the open
    d["price"] = d.under_odds.map(price_ok)
    d["res"] = np.where(d.actual < d.total, "W", np.where(d.actual > d.total, "L", "P"))
    d["units"] = np.where(d.res == "W", d.price.map(win_units), np.where(d.res == "L", -1.0, 0.0))
    d["units110"] = np.where(d.res == "W", 100 / 110, np.where(d.res == "L", -1.0, 0.0))
    return d.sort_values(["sport", "date"]).reset_index(drop=True)


def zscore(train: pd.DataFrame, x: pd.DataFrame) -> pd.Series:
    m, sd = train.total.mean(), train.total.std() or 1.0
    return (x.total - m) / sd


# rule(train, test) -> (params, mask on test)
def rule_all(tr, te):
    return {}, pd.Series(True, index=te.index)


def _best(tr, cands):
    best, bu = None, -1e9
    for p, mask in cands:
        sub = tr[mask]
        if len(sub) < 30:
            continue
        u = sub.units.sum() / len(sub)
        if u > bu:
            best, bu = p, u
    return best


def rule_gap(tr, te, sport):
    if tr.gap_under.notna().sum() < 50:
        return None, None
    p = _best(tr, [(g, tr.gap_under >= g) for g in GAP_GRID[sport]])
    return ({"min_model_gap": p}, te.gap_under >= p) if p is not None else (None, None)


def rule_move(tr, te, sport):
    if tr.move.notna().sum() < 50:
        return None, None
    p = _best(tr, [(m, tr.move >= m) for m in MOVE_GRID[sport]])
    return ({"min_move_up": p}, te.move >= p) if p is not None else (None, None)


def rule_size(tr, te, sport):
    ztr = zscore(tr, tr)
    p = _best(tr, [(z, ztr >= z) for z in Z_GRID])
    return ({"min_total_z": p, "train_mean": round(tr.total.mean(), 2), "train_sd": round(tr.total.std(), 2)},
            zscore(tr, te) >= p) if p is not None else (None, None)


def rule_gap_move(tr, te, sport):
    if tr.gap_under.notna().sum() < 50 or tr.move.notna().sum() < 50:
        return None, None
    cands = [((g, m), (tr.gap_under >= g) & (tr.move >= m)) for g in GAP_GRID[sport] for m in (0.0,) + MOVE_GRID[sport]]
    p = _best(tr, cands)
    return ({"min_model_gap": p[0], "min_move_up": p[1]}, (te.gap_under >= p[0]) & (te.move >= p[1])) if p else (None, None)


RULES = {"all_unders": lambda tr, te, s: rule_all(tr, te), "model_gap": rule_gap, "moved_up": rule_move,
         "big_total": rule_size, "model_gap_and_move": rule_gap_move}


def summarize(x: pd.DataFrame, col="units") -> dict:
    w, l, p = int((x.res == "W").sum()), int((x.res == "L").sum()), int((x.res == "P").sum())
    lo, hi = wilson(w, w + l)
    u = float(x[col].sum())
    return {"n": int(len(x)), "w": w, "l": l, "p": p, "win_pct": round(100 * w / (w + l), 1) if w + l else None,
            "ci95": f"{100 * lo:.1f}-{100 * hi:.1f}%", "units": round(u, 2), "roi": round(100 * u / max(1, w + l), 1),
            "units_at_110": round(float(x.units110.sum()), 2)}


def boot(x: pd.DataFrame, n=2000, seed=11) -> float:
    by = x.groupby("date").units.sum().to_numpy()
    if len(by) < 5:
        return 0.0
    rng = np.random.default_rng(seed)
    return float((rng.choice(by, size=(n, len(by))).sum(1) > 0).mean())


def evaluate(d: pd.DataFrame, sport: str) -> dict:
    x = d[d.sport == sport]
    tr, te = x[x.season == "2025-26"], x[x.season == "2026-27"]
    out = {"sport": sport, "train": summarize(tr), "test_all_unders": summarize(te),
           "train_over_rate": round(100 * float((tr.res == "L").sum() / max(1, (tr.res != "P").sum())), 1),
           "test_over_rate": round(100 * float((te.res == "L").sum() / max(1, (te.res != "P").sum())), 1),
           "rules": []}
    if tr.empty or te.empty:
        out["note"] = "no train or test season with closing totals"
        return out
    base_u = te.units.sum()
    dates = sorted(te.date.unique())
    cut = dates[len(dates) // 2] if dates else None
    for name, fn in RULES.items():
        params, mask = fn(tr, te, sport)
        if params is None:
            out["rules"].append({"rule": name, "adopt": False, "why": ["not enough data for this rule"]})
            continue
        sel = te[mask.fillna(False)] if hasattr(mask, "fillna") else te
        s = summarize(sel)
        h1, h2 = sel[sel.date <= cut].units.sum(), sel[sel.date > cut].units.sum()
        bp = boot(sel)
        why = []
        if s["n"] < MIN_N[sport]:
            why.append(f"only {s['n']} test bets (need {MIN_N[sport]})")
        if s["units"] <= 0:
            why.append(f"test units {s['units']:+.2f} (does not beat the vig)")
        if name != "all_unders" and sel.units.sum() / max(1, len(sel)) <= base_u / max(1, len(te)):
            why.append("not better per bet than every under")
        if not (h1 > 0 and h2 > 0):
            why.append(f"not positive in both halves ({h1:+.1f}u, {h2:+.1f}u)")
        if bp < 0.80:
            why.append(f"bootstrap P(units>0) {bp:.2f} under 0.80")
        out["rules"].append({"rule": name, "params": params, "test": s, "halves": [round(h1, 2), round(h2, 2)],
                             "boot_p": round(bp, 3), "adopt": not why, "why": why})
    return out


def public_check(d: pd.DataFrame) -> dict:
    """Public over-ticket % (Action Network, Dec 3+ only) vs the under result, matched on date + home team."""
    try:
        con = sqlite3.connect(ROOT / "history" / "lines.sqlite")
        c = pd.read_sql("SELECT ts, sport, an_id, start_utc, home, total, total_over_tickets, total_over_money FROM cons "
                        "WHERE total_over_tickets IS NOT NULL AND total_over_tickets != ''", con)
        con.close()
    except Exception as e:
        return {"error": repr(e)}
    c = c[c.ts < c.start_utc].sort_values("ts").groupby(["sport", "an_id"]).tail(1)
    c["date"] = pd.to_datetime(c.start_utc, utc=True).dt.tz_convert("America/Los_Angeles").dt.date.astype(str)
    c["hk"] = c.home.str.lower().str.strip()
    dd = d.copy()
    dd["hk"] = dd.home_name.str.lower().str.strip()
    m = c.merge(dd, on=["sport", "date", "hk"], how="inner", suffixes=("_an", ""))
    m["tix"] = pd.to_numeric(m.total_over_tickets, errors="coerce")
    out = {"matched_games": int(len(m))}
    for s, x in m.groupby("sport"):
        hi, lo = x[x.tix >= 60], x[x.tix < 60]
        out[s] = {"public_over_60plus": summarize(hi) if len(hi) else None, "public_under_60": summarize(lo) if len(lo) else None}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    ap.add_argument("--csv", default=None)
    ap.add_argument("--write-rules", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    asof = dt.date.fromisoformat(a.asof)
    d = load(asof, a.csv)
    res = {"asof": a.asof, "sports": {s: evaluate(d, s) for s in SPORTS}, "public": public_check(d)}
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"totals_under_backtest_{a.asof}.json").write_text(json.dumps(res, indent=1, default=str))
    for s, r in res["sports"].items():
        print(f"== {s.upper()} train all-unders {r['train']}  | test all-unders {r['test_all_unders']} | overs hit "
              f"{r['train_over_rate']}% train, {r['test_over_rate']}% test")
        for x in r["rules"]:
            print("   ", "ADOPT " if x["adopt"] else "reject", x["rule"], x.get("params"), x.get("test"), x.get("halves"),
                  x.get("boot_p"), "; ".join(x["why"]))
    print("public:", json.dumps(res["public"], default=str)[:2500])
    if a.write_rules:
        rules = {"asof": a.asof, "sports": {}}
        for s, r in res["sports"].items():
            ad = [x for x in r["rules"] if x["adopt"] and x["rule"] != "all_unders"]
            rules["sports"][s] = {"adopted": ad[0] if ad else None,
                                  "all_unders_test": r["test_all_unders"], "all_unders_adopted": any(x["adopt"] for x in r["rules"] if x["rule"] == "all_unders")}
        RULES_OUT.write_text(json.dumps(rules, indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
