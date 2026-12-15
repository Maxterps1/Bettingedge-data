#!/usr/bin/env python3
"""Weak-market check (added 2026-12-15): first-half lines (NCAAB 2025-26 + 2026-27, NBA 2026-27) and player props.

FIRST HALF. Free source: Action Network's public scoreboard JSON with periods=firsthalf (no login, no paywall). Its
boxscore.latest_odds.firsthalf is the final (closing) consensus 1H spread, total and moneyline; boxscore.linescore has the points
per period. Coverage found by probing: NCAAB from Nov 22 2025, NBA from Oct 24 2026, NHL none (no first-period lines), NFL/NCAAF
not tested here. Tests (fit on 2025-26, test on 2026-27 where a fit season exists):
  1. line efficiency: closing 1H spread / total vs the final first-half score (MAE, sigma, favourite and over rates).
  2. model gap carried to the first half: full-game model gap (projection minus full-game market) vs first-half cover margin.
  3. line inconsistency rule: a first-half total or spread far from what the full-game line implies.
Results to history/weak_markets.json (key "first_half"); the props part is added by weak_props() from the existing props
Under backtest (data repo git history since Dec 3).

  python weak_markets_backtest.py [--asof 2026-12-15]
"""
import argparse
import datetime as dt
import json
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import numpy as np
import pandas as pd

from betting_model.actionnetwork import _n
from betting_model.config import ROOT, SPORTS
from betting_model.fetch import get_json
from betting_model.model import finalize, load_params
from betting_model.odds import american_to_decimal
from betting_model.pipeline import load_sport
from betting_model.ratings import add_rest
from betting_model.backtest import walk_forward

OUT = ROOT / "history" / "weak_markets.json"
URL = "https://api.actionnetwork.com/web/v2/scoreboard/{lg}?bookIds=15&date={d}&periods=firsthalf,event{extra}"
RANGES = {"ncaab": [("2025-11-22", "2026-03-31"), ("2026-11-02", None)], "nba": [("2026-10-24", None)]}


def days(a, b):
    d, e = dt.date.fromisoformat(a), dt.date.fromisoformat(b)
    while d <= e:
        yield d
        d += dt.timedelta(days=1)


def fetch_day(args):
    lg, d, today = args
    extra = "&division=D1" if lg == "ncaab" else ""
    age = None if d < today - dt.timedelta(days=1) else 900
    return lg, d, get_json(URL.format(lg=lg, d=f"{d:%Y%m%d}", extra=extra), f"an_{lg}_1h", max_age_s=age, source=f"Action Network {lg} first half")


def parse(lg, d, j) -> list[dict]:
    out = []
    for g in (j or {}).get("games", []):
        if str(g.get("status")) != "complete":
            continue
        bx = g.get("boxscore") or {}
        lo = bx.get("latest_odds") or {}
        fh, full = lo.get("firsthalf") or {}, lo.get("game") or {}
        ls = bx.get("linescore") or []
        teams = {t["id"]: t for t in g.get("teams", [])}
        h, a = teams.get(g.get("home_team_id")), teams.get(g.get("away_team_id"))
        if not (h and a and fh.get("total") and fh.get("spread_home") is not None and len(ls) >= 2):
            continue
        half = 2 if lg == "nba" else 1          # NBA: quarters 1-2; NCAAB: the first of two halves
        hh = sum(p.get("home_points") or 0 for p in ls[:half])
        ah = sum(p.get("away_points") or 0 for p in ls[:half])
        out.append({"sport": lg, "an_start": g.get("start_time"), "home": h.get("full_name"), "away": a.get("full_name"),
                    "h1_home": hh, "h1_away": ah, "final_home": bx.get("total_home_points"), "final_away": bx.get("total_away_points"),
                    "h1_spread_home": fh.get("spread_home"), "h1_spread_home_odds": fh.get("spread_home_line"),
                    "h1_spread_away_odds": fh.get("spread_away_line"), "h1_total": fh.get("total"), "h1_over": fh.get("over"),
                    "h1_under": fh.get("under"), "g_spread_home": full.get("spread_home"), "g_total": full.get("total")})
    return out


def collect(asof: dt.date) -> pd.DataFrame:
    jobs = []
    for lg, rngs in RANGES.items():
        for a, b in rngs:
            for d in days(a, b or (asof - dt.timedelta(days=1)).isoformat()):
                jobs.append((lg, d, asof))
    rows = []
    with ThreadPoolExecutor(4) as ex:
        for lg, d, j in ex.map(fetch_day, jobs):
            rows += parse(lg, d, j)
    df = pd.DataFrame(rows).drop_duplicates(["sport", "an_start", "home", "away"])
    df["date"] = pd.to_datetime(df.an_start, utc=True).dt.tz_convert("America/Los_Angeles").dt.strftime("%Y-%m-%d")
    return df


def model_frame(sport: str, asof: dt.date) -> pd.DataFrame:
    cfg, prm = SPORTS[sport], load_params(sport)
    games = add_rest(load_sport(sport, asof))
    parts = []
    for season in ("2025-26", "2026-27"):
        s, e = cfg.seasons[season]
        comp = walk_forward(sport, games, s, min(e, (asof - dt.timedelta(days=1)).isoformat()), prm)
        if not comp.empty:
            parts.append(finalize(sport, comp, prm).assign(season=season))
    f = pd.concat(parts, ignore_index=True)
    return f[["date", "season", "home_name", "away_name", "proj_margin", "proj_total", "spread_home", "total", "home_score", "away_score"]]


def _profit(win: np.ndarray, push: np.ndarray, price: np.ndarray) -> np.ndarray:
    price = np.where(np.abs(price) < 100, -110.0, price)
    dec = np.array([american_to_decimal(p) for p in price])
    return np.where(push, 0.0, np.where(win, dec - 1, -1.0))


def rec(profit: np.ndarray, win: np.ndarray, push: np.ndarray) -> dict:
    n = int(len(profit))
    if n == 0:
        return {"bets": 0}
    return {"bets": n, "wins": int(win.sum()), "losses": int((~win & ~push).sum()), "pushes": int(push.sum()),
            "win_pct": round(float(win.sum() / max(1, n - push.sum())), 3), "roi_pct": round(100 * float(profit.mean()), 1),
            "roi_95ci_pct": [round(100 * x, 1) for x in _ci(profit)]}


def _ci(p, n=2000, seed=7):
    if len(p) < 20:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    s = rng.choice(p, size=(n, len(p)), replace=True).mean(axis=1)
    return float(np.percentile(s, 2.5)), float(np.percentile(s, 97.5))


def analyse(df: pd.DataFrame, sport: str) -> dict:
    d = df[df.sport == sport].copy()
    out: dict = {"games_with_1h_lines": int(len(d))}
    d["h1_margin"] = d.h1_home - d.h1_away
    d["h1_pts"] = d.h1_home + d.h1_away
    d["cover_margin"] = d.h1_margin + d.h1_spread_home          # >0 home covers the 1H spread
    d["over_margin"] = d.h1_pts - d.h1_total
    out["line_efficiency"] = {
        "h1_spread_mae": round(float((d.h1_margin + d.h1_spread_home).abs().mean()), 2),
        "h1_total_mae": round(float(d.over_margin.abs().mean()), 2),
        "home_covers_pct": round(float((d.cover_margin > 0).sum() / max(1, (d.cover_margin != 0).sum())), 3),
        "over_pct": round(float((d.over_margin > 0).sum() / max(1, (d.over_margin != 0).sum())), 3),
        "avg_h1_over_margin": round(float(d.over_margin.mean()), 2)}
    # favourites / underdogs on the 1H spread
    fav_home = d.h1_spread_home < 0
    fav_cover = np.where(fav_home, d.cover_margin > 0, d.cover_margin < 0)
    fav_push = d.cover_margin == 0
    out["line_efficiency"]["favorite_covers_pct"] = round(float((fav_cover & ~fav_push).sum() / max(1, (~fav_push).sum())), 3)
    m = d[d.home.notna()].copy()
    return out


def join_model(df: pd.DataFrame, f: pd.DataFrame, sport: str) -> pd.DataFrame:
    d = df[df.sport == sport].copy()
    d["kh"], d["ka"] = d.home.map(_n), d.away.map(_n)
    g = f.copy()
    g["kh"], g["ka"] = g.home_name.map(_n), g.away_name.map(_n)
    m = d.merge(g, on=["date", "kh", "ka"], how="inner")
    return m


def model_tests(m: pd.DataFrame, sport: str) -> dict:
    out: dict = {"joined_games": int(len(m))}
    if m.empty:
        return out
    m = m.copy()
    m["h1_margin"] = m.h1_home - m.h1_away
    m["h1_pts"] = m.h1_home + m.h1_away
    m["cover_margin"] = m.h1_margin + m.h1_spread_home
    m["over_margin"] = m.h1_pts - m.h1_total
    m["gap_m"] = m.proj_margin + m.g_spread_home.fillna(m.spread_home)        # >0: model likes home vs the full-game line
    m["gap_t"] = m.proj_total - m.g_total.fillna(m.total)                       # >0: model likes the over vs the full-game total
    for season in ("2025-26", "2026-27"):
        s = m[m.season == season]
        if len(s) < 40:
            continue
        a = {"games": int(len(s))}
        for name, y, x in (("spread", s.cover_margin, s.gap_m), ("total", s.over_margin, s.gap_t)):
            ok = x.notna() & y.notna()
            b = np.polyfit(x[ok], y[ok], 1) if ok.sum() > 30 else (np.nan, np.nan)
            a[f"{name}_slope_1h_vs_model_gap"] = round(float(b[0]), 3)
            a[f"{name}_corr"] = round(float(np.corrcoef(x[ok], y[ok])[0, 1]), 3) if ok.sum() > 30 else None
            for thr in ((2, 3, 4) if name == "spread" else (2, 4, 6)):
                sel = ok & (x.abs() >= thr) & (y != 0)
                side_win = (np.sign(x) * y > 0)[sel]
                if name == "spread":
                    price = np.where(x[sel] > 0, s.h1_spread_home_odds[sel], s.h1_spread_away_odds[sel]).astype(float)
                else:
                    price = np.where(x[sel] > 0, s.h1_over[sel], s.h1_under[sel]).astype(float)
                prof = _profit(side_win.to_numpy(), np.zeros(int(sel.sum()), bool), price)
                a[f"{name}_model_side_gap>={thr}"] = rec(prof, side_win.to_numpy(), np.zeros(int(sel.sum()), bool))
        out[season] = a
    return out


def inconsistency_tests(df: pd.DataFrame, sport: str) -> dict:
    """1H total vs ratio x full-game total (ratio fit on the fit season); 1H spread vs ratio x full-game spread."""
    d = df[(df.sport == sport) & df.g_total.notna() & df.g_spread_home.notna()].copy()
    d["season"] = np.where(d.date < "2026-07-01", "2025-26", "2026-27")
    d["h1_pts"] = d.h1_home + d.h1_away
    d["h1_margin"] = d.h1_home - d.h1_away
    fit = d[d.season == "2025-26"] if (d.season == "2025-26").sum() > 100 else d
    r_t = float((fit.h1_total / fit.g_total).median())
    r_s = float((fit.h1_spread_home / fit.g_spread_home.where(fit.g_spread_home.abs() >= 1)).median())
    out = {"fit_on": "2025-26" if fit is not d else "all games (no separate fit season)", "ratio_total": round(r_t, 3), "ratio_spread": round(r_s, 3)}
    d["inc_t"] = r_t * d.g_total - d.h1_total          # >0: 1H total looks low for this game -> Over
    d["over_margin"] = d.h1_pts - d.h1_total
    d["inc_s"] = r_s * d.g_spread_home - d.h1_spread_home    # >0: 1H home spread is too negative?  home line (negative) lower than implied -> see sign below
    d["cover_margin"] = d.h1_margin + d.h1_spread_home
    for season in sorted(d.season.unique()):
        s = d[d.season == season]
        if len(s) < 60:
            continue
        a = {"games": int(len(s))}
        for thr in (1.0, 2.0):
            sel = (s.inc_t.abs() >= thr) & (s.over_margin != 0)
            win = (np.sign(s.inc_t) * s.over_margin > 0)[sel].to_numpy()
            price = np.where(s.inc_t[sel] > 0, s.h1_over[sel], s.h1_under[sel]).astype(float)
            a[f"total_inconsistency>={thr}"] = rec(_profit(win, np.zeros(len(win), bool), price), win, np.zeros(len(win), bool))
        for thr in (0.5, 1.0):
            sel = (s.inc_s.abs() >= thr) & (s.cover_margin != 0)
            # inc_s > 0: implied 1H home spread is higher (home gets more) than posted -> home is shaded: bet the home side
            win = (np.sign(s.inc_s) * s.cover_margin > 0)[sel].to_numpy()
            price = np.where(s.inc_s[sel] > 0, s.h1_spread_home_odds[sel], s.h1_spread_away_odds[sel]).astype(float)
            a[f"spread_inconsistency>={thr}"] = rec(_profit(win, np.zeros(len(win), bool), price), win, np.zeros(len(win), bool))
        out[season] = a
    return out


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    a = ap.parse_args()
    asof = dt.date.fromisoformat(a.asof)
    df = collect(asof)
    res = {"asof": str(asof), "source": "Action Network public scoreboard JSON, periods=firsthalf (free, no login)",
           "coverage": {"ncaab": "from 2025-11-22", "nba": "from 2026-10-24 (2025-26 NBA has no first-half lines)", "nhl": "none found",
                        "nfl_ncaaf": "not tested"}}
    out = {}
    for sp in ("ncaab", "nba"):
        o = analyse(df, sp)
        try:
            f = model_frame(sp, asof)
            m = join_model(df, f, sp)
            o["model_gap"] = model_tests(m, sp)
        except Exception as e:
            o["model_gap"] = {"error": repr(e)[:160]}
        o["line_inconsistency"] = inconsistency_tests(df, sp)
        out[sp] = o
        print(sp, json.dumps(o)[:1500], flush=True)
    res["first_half"] = out
    try:   # props: the existing Under backtest over the data repo's git history of player_props.json (only since Dec 3, 2026)
        from betting_model import props_under
        repo = Path("/workspace/bettingedge-data-repo")
        if repo.exists():
            pb = props_under.props_under_backtest(repo, asof)
            res["props"] = {"source": "player_props.json git history since 2026-12-03 (no older free prop-line history exists)",
                            "days_of_history": len(pb.get("by_day", {})), **{k: pb[k] for k in ("props_seen", "graded", "all", "by_sport_stat", "by_day", "model_gap", "model_over_side") if k in pb}}
    except Exception as e:
        res["props"] = {"error": repr(e)[:160]}
    prev = json.loads(OUT.read_text()) if OUT.exists() else {}
    prev.update(res)
    OUT.write_text(json.dumps(prev, indent=1) + "\n")
    print("wrote", OUT)


if __name__ == "__main__":
    main()
