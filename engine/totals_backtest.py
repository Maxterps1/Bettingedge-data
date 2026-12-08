#!/usr/bin/env python3
"""Walk-forward backtest of the locksAI TOTAL projection vs the closing market total (NBA, NCAAB).

  python totals_backtest.py --asof 2026-12-08 [--sports nba,ncaab]

No lookahead: ratings are refit before every game date (backtest.walk_forward). Live calibration.json settings are
used as they stand (total_bias was fitted on the 2025-26 season, so 2025-26 is in-sample for that one number only;
2026-27 is out of sample). Closing total = consensus close (Action Network, else ESPN DraftKings), the same lines the
base backtest uses. NCAAB has closing lines for 2026-27 only. The side is the over when the model total is above the
market total, else the under. Pushes are excluded from win rates and count 0 units. Units are at -110.
Writes reports/totals_backtest_<asof>.json and .csv, and prints the tables.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from betting_model.backtest import walk_forward, wilson
from betting_model.config import REPORTS, SPORTS
from betting_model.model import finalize, load_params
from betting_model.pipeline import load_sport
from betting_model.ratings import add_rest

BUCKETS = [("0-2", 0.0, 2.0), ("2-4", 2.0, 4.0), ("4-6", 4.0, 6.0), ("6+", 6.0, 1e9)]
BREAKEVEN = 110 / 210          # 52.38% at -110
WIN_UNITS = 100 / 110


def grade(df: pd.DataFrame) -> pd.DataFrame:
    """Adds gap, side, outcome (W/L/P) and units (-110) to rows that have a model total, a closing total and a final."""
    d = df.dropna(subset=["proj_total", "total", "home_score", "away_score"]).copy()
    d["actual"] = d.home_score + d.away_score
    d["gap"] = d.proj_total - d.total
    d["side"] = np.where(d.gap > 0, "over", "under")
    d["abs_gap"] = d.gap.abs()
    over_won = d.actual > d.total
    push = d.actual == d.total
    won = np.where(d.side == "over", over_won, d.actual < d.total)
    d["outcome"] = np.where(push, "P", np.where(won, "W", "L"))
    d["units"] = np.where(d.outcome == "W", WIN_UNITS, np.where(d.outcome == "L", -1.0, 0.0))
    return d


def summarize(d: pd.DataFrame) -> dict:
    w, l = int((d.outcome == "W").sum()), int((d.outcome == "L").sum())
    n = w + l
    lo, hi = wilson(w, n)
    return {"n": n, "wins": w, "losses": l, "pushes": int((d.outcome == "P").sum()),
            "win_pct": round(w / n, 4) if n else None, "wilson95": [lo, hi],
            "units": round(float(d.units.sum()), 2), "roi_pct": round(100 * float(d.units.sum()) / n, 2) if n else None,
            "breakeven": round(BREAKEVEN, 4)}


def bucket_table(d: pd.DataFrame, by_side: bool = False) -> list[dict]:
    rows = []
    for lab, lo, hi in BUCKETS:
        sub = d[(d.abs_gap >= lo) & (d.abs_gap < hi)]
        if by_side:
            for s in ("over", "under"):
                rows.append({"bucket": lab, "side": s, **summarize(sub[sub.side == s])})
        else:
            rows.append({"bucket": lab, **summarize(sub)})
    return rows


def cumulative_table(d: pd.DataFrame, thresholds=(0, 2, 3, 4, 5, 6, 8), by_side=False) -> list[dict]:
    rows = []
    for t in thresholds:
        sub = d[d.abs_gap >= t]
        if by_side:
            for s in ("over", "under"):
                rows.append({"gap>=": t, "side": s, **summarize(sub[sub.side == s])})
        else:
            rows.append({"gap>=": t, **summarize(sub)})
    return rows


def run(asof: dt.date, sports: list[str]) -> dict:
    out, frames = {}, []
    end = (asof - dt.timedelta(days=1)).isoformat()
    for sport in sports:
        cfg = SPORTS[sport]
        prm = load_params(sport)
        games = add_rest(load_sport(sport, asof))
        res = {}
        for season, (s, e) in cfg.seasons.items():
            if s > end:
                continue
            comp = walk_forward(sport, games, s, min(e, end), prm)
            if comp.empty:
                continue
            f = finalize(sport, comp, prm)
            g = grade(f)
            g["sport"], g["season"] = sport, season
            frames.append(g[["sport", "season", "date", "game_id", "home_name", "away_name", "proj_total", "total",
                             "actual", "gap", "side", "abs_gap", "outcome", "units"]])
            tt = f.dropna(subset=["total"])
            actual = tt.home_score + tt.away_score
            res[season] = {
                "games_with_closing_total": int(len(g)),
                "model_total_mae": round(float((actual - tt.proj_total).abs().mean()), 3),
                "market_total_mae": round(float((actual - tt.total).abs().mean()), 3),
                "avg_actual_minus_market_total": round(float((actual - tt.total).mean()), 3),
                "market_over_rate_excl_push": round(float((actual > tt.total).sum() / max(1, ((actual != tt.total).sum()))), 4),
                "avg_model_minus_market": round(float(g.gap.mean()), 3),
                "all_games": summarize(g),
                "buckets": bucket_table(g),
                "buckets_by_side": bucket_table(g, True),
                "cumulative": cumulative_table(g),
                "cumulative_by_side": cumulative_table(g, by_side=True),
            }
        out[sport] = res
    allg = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    return out, allg


def render(out: dict) -> str:
    L = []
    for sport, seasons in out.items():
        for season, r in seasons.items():
            L.append(f"\n=== {sport.upper()} {season}: {r['games_with_closing_total']} games with a closing total; "
                     f"model MAE {r['model_total_mae']} vs market MAE {r['market_total_mae']}; "
                     f"overs hit {100 * r['market_over_rate_excl_push']:.1f}% of games (actual - market total = "
                     f"{r['avg_actual_minus_market_total']:+.2f} pts)")
            for title, key in (("gap bucket", "buckets"), ("gap bucket x side", "buckets_by_side"),
                               ("cumulative gap >=", "cumulative"), ("cumulative gap >= x side", "cumulative_by_side")):
                L.append(f"-- {title}")
                for x in r[key]:
                    lab = x.get("bucket", x.get("gap>="))
                    L.append(f"  {str(lab):>5} {x.get('side', ''):>5}  n={x['n']:>4}  {x['wins']}-{x['losses']}-{x['pushes']}  "
                             f"win {100 * x['win_pct']:.1f}%  [{100 * x['wilson95'][0]:.1f},{100 * x['wilson95'][1]:.1f}]  "
                             f"units {x['units']:+.1f}  roi {x['roi_pct']:+.1f}%" if x["n"] else f"  {lab} {x.get('side','')} n=0")
    return "\n".join(L)


def main(argv=None) -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    ap.add_argument("--sports", default="nba,ncaab")
    a = ap.parse_args(argv)
    logging.basicConfig(level=logging.WARNING)
    out, allg = run(dt.date.fromisoformat(a.asof), a.sports.split(","))
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / f"totals_backtest_{a.asof}.json").write_text(json.dumps({"asof": a.asof, "results": out}, indent=2))
    allg.to_csv(REPORTS / f"totals_backtest_{a.asof}.csv", index=False)
    print(render(out))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
