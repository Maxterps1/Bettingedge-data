#!/usr/bin/env python3
"""Rebuild games.json for the Pacific today+tomorrow slate (no Sunday or later).

  python export_slate_games.py [--date 2026-12-03] [--out /workspace/bettingedge-data-repo]

Includes a locksAI projection only when both teams have a rating (ridge_home / ridge_away are finite).
NFL and NCAAF use the football model (adopted rest/travel/weather factors from football_backtest.py).
Also writes football_week.json: same layout as games.json but NFL/NCAAF only, every game with a Pacific
kickoff from --date through the next 6 days (the site can show the whole football week). Never runs git. After writing, runs stringify_games.py for the site layout.
Today's already-published projections (reports/<date>/projections_<date>.csv) are kept when present so injury
and factor adjustments already applied are not thrown away; missing today/tomorrow games are filled from the model.
"""
from __future__ import annotations

import argparse
import datetime as dt
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

import numpy as np
import pandas as pd

from betting_model.config import REPORTS, SPORTS
from betting_model.feed import DEFAULT_DIR, build_games, write_feed
from betting_model.model import apply_inputs, components, finalize, load_params
from betting_model.pipeline import load_sport
from betting_model.ratings import add_rest
from betting_model.source_merge import in_slate_window, tip_date

TZ = ZoneInfo("America/Los_Angeles")
SPORTS_ORDER = ("nba", "nhl", "ncaab", "nfl", "ncaaf")
FOOTBALL = ("nfl", "ncaaf")
WEEK_DAYS = 7


def _project(sport: str, date: str, today: dt.date, games: pd.DataFrame | None = None) -> pd.DataFrame:
    if games is None:
        games = add_rest(load_sport(sport, today))
    prm = load_params(sport)
    comp = components(sport, games, date, prm, rested=True)
    if comp.empty:
        return comp
    if "adj_home" not in comp:
        comp = apply_inputs(sport, comp, date)
    if sport in FOOTBALL:
        try:
            from betting_model.football import apply_live
            comp, _, _ = apply_live(sport, games, comp, date, prm)
        except Exception as e:
            print(f"football factors skipped {sport} {date}: {e!r}", file=sys.stderr)
    # optional injury / factor tilts: reuse run_daily pieces if they are importable, otherwise skip
    try:
        if sport in FOOTBALL:
            raise LookupError("football factors handled above")
        from betting_model.factors import team_factors
        fac = {k: v for k, v in (prm.get("factors") or {}).items() if v.get("adopted")}
        if fac:
            tf = comp[["game_id"]].merge(team_factors(games), on="game_id", how="left").fillna(0)
            for i, r in tf.iterrows():
                a = sum(float(fac[k]["coef"]) * float(r.get(k, 0)) for k in fac)
                idx = comp.index[comp.game_id == r.game_id]
                if len(idx):
                    comp.at[idx[0], "adj_home"] = float(comp.at[idx[0], "adj_home"]) + a
    except Exception:
        pass
    try:
        if sport in FOOTBALL:
            raise LookupError("no football injury model")
        from betting_model.injuries import live_adjustments, load_injury_params
        from betting_model import players
        inj = load_injury_params(sport)
        if inj.get("adopted") or sport == "nhl":
            live_adjustments(sport, games, comp, date, inj)
    except Exception:
        pass
    out = finalize(sport, comp, prm)
    out["sport"] = sport
    rated = np.isfinite(out["ridge_home"].astype(float)) & np.isfinite(out["ridge_away"].astype(float))
    return out[rated].copy()


def existing_today(date: str) -> pd.DataFrame:
    p = REPORTS / date / f"projections_{date}.csv"
    if not p.exists() or p.stat().st_size < 2:
        return pd.DataFrame()
    d = pd.read_csv(p)
    return d[d.sport.isin(SPORTS_ORDER)].copy() if not d.empty else d


def slate(date: str) -> pd.DataFrame:
    today = dt.date.fromisoformat(date)
    dates = [date, (today + dt.timedelta(days=1)).isoformat()]
    have = existing_today(date)
    have_ids = set(have.game_id.astype(str)) if not have.empty else set()
    parts = [have] if not have.empty else []
    for sport in SPORTS_ORDER:
        try:  # load each sport once for both days
            games = add_rest(load_sport(sport, today))
        except Exception as e:
            print(f"load failed {sport}: {e!r}", file=sys.stderr)
            continue
        for d in dates:
            try:
                p = _project(sport, d, today, games)
            except Exception as e:
                print(f"projection failed {sport} {d}: {e!r}", file=sys.stderr)
                continue
            if p.empty:
                continue
            if d == date and have_ids:
                p = p[~p.game_id.astype(str).isin(have_ids)]
            parts.append(p)
    if not parts:
        return pd.DataFrame()
    # union columns
    cols = set().union(*[set(x.columns) for x in parts])
    aligned = [x.reindex(columns=sorted(cols, key=lambda c: (c not in x.columns, c))) for x in parts]
    out = pd.concat(aligned, ignore_index=True)
    # Pacific today+tomorrow only; drop completed leftovers with a past tip
    keep = []
    for r in out.itertuples(index=True):
        tip = None
        try:
            tip = pd.Timestamp(r.start_utc).tz_convert(TZ).isoformat(timespec="minutes")
        except Exception:
            tip = str(getattr(r, "start_utc", "") or "")
        keep.append(in_slate_window(tip, today, 2))
    return out[keep].drop_duplicates(subset=["sport", "game_id"]).copy()


def football_week(date: str) -> pd.DataFrame:
    """NFL + NCAAF projections for every Pacific kickoff date from `date` through date+6."""
    today = dt.date.fromisoformat(date)
    parts = []
    for sport in FOOTBALL:
        try:
            games = add_rest(load_sport(sport, today, ahead=WEEK_DAYS))
        except Exception as e:
            print(f"football week load failed {sport}: {e!r}", file=sys.stderr)
            continue
        for i in range(WEEK_DAYS):
            d = (today + dt.timedelta(days=i)).isoformat()
            try:
                p = _project(sport, d, today, games)
            except Exception as e:
                print(f"projection failed {sport} {d}: {e!r}", file=sys.stderr)
                continue
            if not p.empty:
                parts.append(p)
    if not parts:
        return pd.DataFrame()
    cols = set().union(*[set(x.columns) for x in parts])
    out = pd.concat([x.reindex(columns=sorted(cols)) for x in parts], ignore_index=True)
    keep = []
    for r in out.itertuples(index=True):
        try:
            tip = pd.Timestamp(r.start_utc).tz_convert(TZ).isoformat(timespec="minutes")
        except Exception:
            tip = ""
        keep.append(in_slate_window(tip, today, WEEK_DAYS))
    return out[keep].drop_duplicates(subset=["sport", "game_id"]).copy()


def write_football_week(date: str, out_dir: Path) -> Path:
    """football_week.json = {updated_at, window, games:[same keys as games.json]}; validated with the games schema."""
    import json
    import os
    from betting_model.feed import validate
    doc = build_games(football_week(date), drop_started=True)
    problems = validate("games", doc)
    if problems:
        raise ValueError("football_week failed validation: " + "; ".join(problems))
    end = (dt.date.fromisoformat(date) + dt.timedelta(days=WEEK_DAYS - 1)).isoformat()
    from betting_model.feed import football_empty_state
    games = doc["games"]
    doc = {"updated_at": doc["updated_at"], "window": f"{date} to {end} (Pacific kickoff dates)", "games": games,
           "empty_state": football_empty_state(games)}
    p = Path(out_dir) / "football_week.json"
    tmp = p.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
    os.replace(tmp, p)
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "stringify_games.py"), str(p)], check=True)
    return p


def _finalize(out_dir):
    try:
        from betting_model.feed import finalize_feeds
        print("finalized feeds:", finalize_feeds(Path(out_dir)))
    except Exception as e:
        print(f"finalize skipped: {e!r}", file=sys.stderr)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--date", default=dt.datetime.now(TZ).date().isoformat())
    ap.add_argument("--out", default=str(DEFAULT_DIR))
    ap.add_argument("--no-football-week", action="store_true", help="skip football_week.json")
    a = ap.parse_args()
    proj = slate(a.date)
    docs = {"games": build_games(proj, drop_started=True)}
    paths = write_feed(Path(a.out), docs)
    subprocess.run([sys.executable, str(Path(__file__).resolve().parent / "stringify_games.py"),
                    str(paths["games"])], check=True)
    # counts
    import json
    g = json.loads(Path(a.out, "games.json").read_text())["games"]
    from collections import Counter
    dates = Counter((x.get("tip_time") or "")[:10] for x in g)
    sports = Counter(x["sport"] for x in g)
    print(f"wrote {paths['games']}  n={len(g)} sports={dict(sports)} tip_dates={dict(dates)}")
    if not a.no_football_week:
        try:
            fw = write_football_week(a.date, Path(a.out))
            w = json.loads(fw.read_text())["games"]
            print(f"wrote {fw}  n={len(w)} sports={dict(Counter(x['sport'] for x in w))}")
        except Exception as e:  # never lose games.json over the week feed
            print(f"football_week.json skipped: {e!r}", file=sys.stderr)
    _finalize(a.out)


if __name__ == "__main__":
    main()
