#!/usr/bin/env python3
"""Spotlight / public-overs UNDER backtest per sport (popular teams, national TV, primetime, football weather, moved up).

  python spotlight_backtest.py --asof 2026-12-15 [--write-rules]

Same split and strict bar as totals_under_backtest.py: rules chosen on 2025-26 (TRAIN), scored on 2026-27 to date (TEST).
ADOPT only if on TEST: units > 0 at the closing Under price, better per bet than every Under, positive in both halves,
date-block bootstrap P(units > 0) >= 0.80 and at least MIN_N bets. The public-% factor has data only since Dec 3, 2026,
so it is forward-tracked (not in this backtest). Writes reports/spotlight_backtest_<asof>.json and, with --write-rules,
history/spotlight_rules.json (per sport: adopted rule or null, plus the train-chosen min score used for tracking).
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from betting_model import spotlight
from betting_model.config import REPORTS, ROOT
from betting_model.pipeline import load_sport
from totals_under_backtest import MIN_N, boot, price_ok, summarize, win_units

SPORTS = ("nba", "nhl", "ncaab", "nfl", "ncaaf")
RULES_OUT = ROOT / "history" / "spotlight_rules.json"


def weather(sport: str, g: pd.DataFrame, asof: dt.date) -> pd.DataFrame:
    if sport not in ("nfl", "ncaaf"):
        return pd.DataFrame(columns=["game_id", "temp_f", "wind_mph", "precip_mm"])
    try:
        from betting_model import football
        geos, _ = football.locations(g)
        w = football.weather_table(g, geos, asof)
        w["game_id"] = w.game_id.astype(str)
        return w
    except Exception as e:
        print(f"{sport}: weather unavailable ({e!r})")
        return pd.DataFrame(columns=["game_id", "temp_f", "wind_mph", "precip_mm"])


def load(asof: dt.date) -> pd.DataFrame:
    frames = []
    for s in SPORTS:
        g = load_sport(s, asof)
        g = g[g.season.isin(["2025-26", "2026-27"])].dropna(subset=["total", "home_score", "away_score"]).copy()
        g["game_id"] = g.game_id.astype(str)
        bc = spotlight.broadcasts_from_cache(s)
        w = weather(s, g, asof)
        g = g.merge(w, on="game_id", how="left") if len(w) else g.assign(temp_f=np.nan, wind_mph=np.nan, precip_mm=np.nan)
        rows = []
        for r in g.itertuples(index=False):
            indoor = bool(getattr(r, "indoor", False)) if getattr(r, "indoor", None) == getattr(r, "indoor", None) else False
            wx = {} if indoor else {"temp_f": r.temp_f, "wind_mph": r.wind_mph, "precip_mm": r.precip_mm}
            mv = r.total - r.an_open_total if pd.notna(r.an_open_total) else None
            f = spotlight.score(s, r.home_name, r.away_name, r.start_utc, bc.get(str(r.game_id)), wx, None, None, mv)
            rows.append({"sport": s, "season": r.season, "date": str(r.date)[:10], "game_id": r.game_id, "total": r.total,
                         "actual": r.home_score + r.away_score, "price": price_ok(r.under_odds),
                         "has_bc": str(r.game_id) in bc, **f})
        frames.append(pd.DataFrame(rows))
    d = pd.concat(frames, ignore_index=True)
    d["res"] = np.where(d.actual < d.total, "W", np.where(d.actual > d.total, "L", "P"))
    d["units"] = np.where(d.res == "W", d.price.map(win_units), np.where(d.res == "L", -1.0, 0.0))
    d["units110"] = np.where(d.res == "W", 100 / 110, np.where(d.res == "L", -1.0, 0.0))
    d["score_core"] = d.popular + d.national + d.primetime + d.weather       # no moved_up, no public
    return d


def _pick(tr, cands):
    best, bu = None, -1e9
    for p, m in cands:
        sub = tr[m]
        if len(sub) >= 30 and sub.units.sum() / len(sub) > bu:
            best, bu = p, sub.units.sum() / len(sub)
    return best


def rules_for(sport):
    R = {
        "spotlight_score": lambda tr, te: (lambda k: ({"min_score": k}, te.score_core >= k) if k is not None else (None, None))(
            _pick(tr, [(k, tr.score_core >= k) for k in (1, 2, 3)])),
        "popular_teams": lambda tr, te: (lambda k: ({"min_popular": k}, te.popular >= k) if k is not None else (None, None))(
            _pick(tr, [(k, tr.popular >= k) for k in (1, 2)])),
        "national_tv": lambda tr, te: ({}, te.national == 1),
        "primetime": lambda tr, te: ({}, te.primetime == 1),
        "spotlight_and_moved_up": lambda tr, te: (lambda k: ({"min_score": k}, (te.score_core >= k) & (te.moved_up == 1))
                                                  if k is not None else (None, None))(
            _pick(tr, [(k, (tr.score_core >= k) & (tr.moved_up == 1)) for k in (1, 2)])),
    }
    if sport in ("nfl", "ncaaf"):
        R["weather"] = lambda tr, te: ({}, te.weather == 1)
    return R


def evaluate(d, sport):
    x = d[d.sport == sport]
    tr, te = x[x.season == "2025-26"], x[x.season == "2026-27"]
    out = {"sport": sport, "train_games": int(len(tr)), "test_games": int(len(te)),
           "broadcast_coverage_test": round(float(te.has_bc.mean()), 2) if len(te) else 0.0,
           "test_all_unders": summarize(te) if len(te) else None, "rules": []}
    if tr.empty or te.empty:
        return out
    base = te.units.sum() / len(te)
    dates = sorted(te.date.unique())
    cut = dates[len(dates) // 2]
    for name, fn in rules_for(sport).items():
        params, mask = fn(tr, te)
        if params is None:
            out["rules"].append({"rule": name, "adopt": False, "why": ["too few training games for this rule"]})
            continue
        sel = te[mask]
        trm = fn(tr, tr)[1]
        s = summarize(sel) if len(sel) else {"n": 0, "units": 0.0}
        h1, h2 = sel[sel.date <= cut].units.sum(), sel[sel.date > cut].units.sum()
        bp = boot(sel) if len(sel) else 0.0
        why = []
        if s["n"] < MIN_N[sport]:
            why.append(f"only {s['n']} test bets (need {MIN_N[sport]})")
        if s["units"] <= 0:
            why.append(f"test units {s['units']:+.2f} (does not beat the vig)")
        if len(sel) and sel.units.sum() / len(sel) <= base:
            why.append("not better per bet than every under")
        if not (h1 > 0 and h2 > 0):
            why.append(f"not positive in both halves ({h1:+.1f}u, {h2:+.1f}u)")
        if bp < 0.80:
            why.append(f"bootstrap {bp:.2f} under 0.80")
        out["rules"].append({"rule": name, "params": params, "train": summarize(tr[trm]) if trm.any() else None,
                             "test": s, "halves": [round(float(h1), 2), round(float(h2), 2)], "boot_p": round(bp, 3),
                             "adopt": not why, "why": why})
    return out


TRIAL_MIN_TEST = 30        # a sport needs this many held-out spotlight games before its trial can go live
TRIAL_MAX_LOSS = -5.0      # ...and not clearly losing money on its own (held-out ROI must beat -5%)
TRIAL_MIN_SCORE_NOTE = "a rule that needs only 1 spotlight factor is not selective, so it is never shown live"
TRIAL_WORSE_ROI = 3.0      # "clearly worse": held-out ROI more than this many points below every Under in that sport


def _roi(t: dict | None):
    t = t or {}
    n, u = t.get("n") or 0, t.get("units")
    return (100.0 * float(u) / n) if n and u is not None else None


def rules_from(res: dict) -> dict:
    """Per sport: strict adoption (if any), the tracking score threshold, and trial_live = the spotlight-score rule is
    NOT clearly worse than betting every Under on held-out games (owner direction 2026-12-15: promising changes go live
    as labeled low-confidence trials; the nightly control check in spotlight_leans rolls a trial back if it trails)."""
    out = {"asof": res.get("asof"), "trial_rule": f"live if held-out spotlight games >= {TRIAL_MIN_TEST} and ROI not more "
           f"than {TRIAL_WORSE_ROI:g} points below every Under, held-out ROI above {TRIAL_MAX_LOSS:g}%, and at least 2 "
           f"spotlight factors required", "sports": {}}
    for s, r in res["sports"].items():
        ad = [x for x in r["rules"] if x["adopt"]]
        sc = next((x for x in r["rules"] if x["rule"] == "spotlight_score" and x.get("params")), None)
        t, base = (sc or {}).get("test") or {}, _roi(r.get("test_all_unders"))
        roi = _roi(t)
        ms = (sc or {}).get("params", {}).get("min_score", 0)
        live = bool(sc and ms >= 2 and (t.get("n") or 0) >= TRIAL_MIN_TEST and roi is not None and base is not None
                    and roi >= base - TRIAL_WORSE_ROI and roi > TRIAL_MAX_LOSS)
        out["sports"][s] = {"adopted": ad[0] if ad else None,
                            "tracking_min_score": (sc or {}).get("params", {}).get("min_score", 2),
                            "trial_live": live, "test_n": t.get("n"), "test_roi": None if roi is None else round(roi, 1),
                            "all_unders_test_roi": None if base is None else round(base, 1)}
    return out


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    ap.add_argument("--write-rules", action="store_true")
    ap.add_argument("--from-report", action="store_true")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    rep = REPORTS / f"spotlight_backtest_{a.asof}.json"
    if a.from_report and rep.exists():          # re-derive rules from a finished run (the full backtest takes ~15 min)
        res = json.loads(rep.read_text())
    else:
        d = load(dt.date.fromisoformat(a.asof))
        res = {"asof": a.asof, "sports": {s: evaluate(d, s) for s in SPORTS}}
        REPORTS.mkdir(exist_ok=True)
        rep.write_text(json.dumps(res, indent=1, default=str))
    for s, r in res["sports"].items():
        print(f"== {s.upper()} train {r['train_games']} test {r['test_games']} broadcast coverage {r['broadcast_coverage_test']} "
              f"all unders {r['test_all_unders']}")
        for x in r["rules"]:
            t = x.get("test") or {}
            tr = x.get("train") or {}
            print(f"   {'ADOPT ' if x['adopt'] else 'reject'} {x['rule']:24} {x.get('params')}  train n={tr.get('n')} "
                  f"{tr.get('win_pct')}% {tr.get('units')}u | test n={t.get('n')} {t.get('win_pct')}% {t.get('units')}u "
                  f"halves {x.get('halves')} boot {x.get('boot_p')} | {'; '.join(x['why'])}")
    if a.write_rules:
        RULES_OUT.write_text(json.dumps(rules_from(res), indent=1, default=str))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
