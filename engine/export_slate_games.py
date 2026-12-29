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

from betting_model.display_copy import injury_status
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


# --------------------------------------------------------------------------------------------------------------
# Per-run memoisation (2026-12-22 run_daily timeout fix). export_slate_games.py runs as its own process (run_daily.py
# starts it as a subprocess), and within that one process it rebuilt the same sport-wide inputs again and again:
# team_factors(games) and the injury history engine once per projected date, the NFL starting-QB / passing summaries
# once per football date, and the Action Network season line tables once per load_sport call of a sport. Each memo
# below is keyed on the exact inputs (a content hash of the input frames, in row order, plus the scalar arguments)
# and hands out a deep copy, so every caller receives exactly what recomputing would have returned, and a caller
# that mutates its result cannot affect a later call. Nothing is shared with other processes or written to disk.
import copy as _copy
import functools as _functools
import hashlib as _hashlib


def _frame_digest(df) -> bytes:
    h = _hashlib.sha1()
    h.update(repr([(str(c), str(t)) for c, t in zip(df.columns, df.dtypes)]).encode())
    h.update(pd.util.hash_pandas_object(df, index=True).to_numpy().tobytes())
    h.update(repr(list(df.index.names)).encode())
    return h.digest()


def _memo_by_frames(fn, frame_args=(0,), frame_kwargs=()):
    """Memoise fn on the content of selected DataFrame arguments (+ all other arguments). Deep-copies results."""
    from betting_model.run_cache import active as _shared_active
    if _shared_active() is not None and getattr(fn, "__wrapped__", None) is not None and getattr(fn, "_run_shared", False):
        return fn
    cache: dict = {}

    @_functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            key = []
            for i, a in enumerate(args):
                key.append(_frame_digest(a) if i in frame_args and isinstance(a, pd.DataFrame) else _scalar_key(a))
            for k in sorted(kwargs):
                v = kwargs[k]
                key.append((k, _frame_digest(v) if k in frame_kwargs and isinstance(v, pd.DataFrame) else _scalar_key(v)))
            key = tuple(key)
            hash(key)
        except Exception:
            return fn(*args, **kwargs)
        if key in cache:
            return _copy.deepcopy(cache[key])
        out = fn(*args, **kwargs)
        cache[key] = _copy.deepcopy(out)
        return out
    return wrapper


def _scalar_key(v):
    if isinstance(v, pd.DataFrame):
        return ("df", _frame_digest(v))
    if isinstance(v, dict):
        return ("dict", tuple(sorted(((repr(k), _scalar_key(x)) for k, x in v.items()), key=repr)))
    if isinstance(v, (list, tuple)):
        return (type(v).__name__, tuple(_scalar_key(x) for x in v))
    if isinstance(v, set):
        return ("set", tuple(sorted(map(repr, v))))
    return (type(v).__name__, repr(v))


def _memo_call(fn):
    """Memoise fn on its (hashable) arguments; deep-copies results."""
    from betting_model.run_cache import active as _shared_active
    if _shared_active() is not None and getattr(fn, "__wrapped__", None) is not None and getattr(fn, "_run_shared", False):
        return fn
    cache: dict = {}

    @_functools.wraps(fn)
    def wrapper(*args, **kwargs):
        try:
            key = _scalar_key((args, kwargs))
            hash(key)
        except Exception:
            return fn(*args, **kwargs)
        if key in cache:
            return _copy.deepcopy(cache[key])
        out = fn(*args, **kwargs)
        cache[key] = _copy.deepcopy(out)
        return out
    return wrapper


def install_run_cache() -> None:
    """Patch the sport-wide helpers this process calls repeatedly (see note above)."""
    from betting_model import actionnetwork, factors, football, injuries, pipeline, players, qb_value
    factors.team_factors = _memo_by_frames(factors.team_factors, frame_args=(0,))
    injuries.history_features = _memo_by_frames(injuries.history_features, frame_args=(1, 2))
    injuries.calibrated_status_probs = _memo_by_frames(injuries.calibrated_status_probs, frame_args=(1, 2))
    football.qb_starters = _memo_by_frames(football.qb_starters, frame_args=(0,))
    football.football_factors = _memo_by_frames(football.football_factors, frame_args=(1,))
    qb_value.summaries = _memo_by_frames(qb_value.summaries, frame_args=(0,))
    players.load = _memo_call(players.load)
    actionnetwork.fetch_lines = _memo_call(actionnetwork.fetch_lines)
    pipeline.load_sport = _memo_call(pipeline.load_sport)
    global load_sport
    load_sport = pipeline.load_sport


def _project(sport: str, date: str, today: dt.date, games: pd.DataFrame | None = None, injuries: bool = True) -> pd.DataFrame:
    if games is None:
        games = add_rest(load_sport(sport, today))
    prm = load_params(sport)
    comp = components(sport, games, date, prm, rested=True)
    if comp.empty:
        return comp
    if "adj_home" not in comp:
        comp = apply_inputs(sport, comp, date)
    try:   # live trial features, old model kept as control (betting_model/trial_model.py, 2026-12-15)
        from betting_model.trial_model import attach as _trial_attach
        comp = _trial_attach(sport, games, comp, date)
    except Exception as e:
        print(f"trial features skipped for {sport}: {e!r}", file=sys.stderr)
    if sport in FOOTBALL:
        try:
            from betting_model.football import apply_live
            comp, _, _ = apply_live(sport, games, comp, date, prm, weather_date=today.isoformat())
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
        if sport in FOOTBALL or not injuries:
            raise LookupError("no injury adjustment (football has no injury model; week-ahead games are too early for one)")
        from betting_model.injuries import live_adjustments, load_injury_params
        from betting_model import players
        inj = load_injury_params(sport)
        if inj.get("adopted") or (sport == "nhl" and not inj.get("rolled_back")):
            # Dec 14 2026 fix: the returned adjustment was discarded, so tomorrow's NHL games (and the site's games.json
            # rows for them) missed the adopted goalie/skater adjustment that run_daily.py applies to today's games.
            idf, inotes = live_adjustments(sport, games, comp, date, inj)
            by_gid = {str(n["game_id"]): n["notes"] for n in inotes}
            comp["injury_adj"], comp["injury_notes"] = 0.0, ""
            comp["shadow_margin_adj"] = 0.0
            nba_replaced = sport == "nba" and _nba_lineup_live()
            for _, r in idf.iterrows():
                idx = comp.index[comp.game_id == r.game_id]
                if not len(idx):
                    continue
                if inj.get("trial") and not nba_replaced:
                    comp.at[idx[0], "shadow_margin_adj"] = -float(r.inj_adj_home)
                comp.at[idx[0], "injury_adj"] = float(r.inj_adj_home)
                nts = by_gid.get(str(r.game_id), [])
                txt = "; ".join(f"{n['team']}: {n['player']} ({injury_status(n)}, {n['impact']})" for n in nts[:4])
                if nba_replaced:
                    txt = (f"injury adj {float(r.inj_adj_home):+.2f} not applied (replaced by the NBA lineup-ratings trial): " + txt) if txt else ""
                elif inj.get("trial"):
                    txt = (f"{'injury/goalie' if sport == 'nhl' else 'injury'} adj {float(r.inj_adj_home):+.2f} (trial): " + txt) if txt else ""
                comp.at[idx[0], "injury_notes"] = txt
        elif sport in ("nba", "ncaab"):
            idf, inotes = live_adjustments(sport, games, comp, date, inj)
            by_gid = {str(n["game_id"]): n["notes"] for n in inotes}
            comp["injury_adj"], comp["injury_notes"] = 0.0, ""
            for _, r in idf.iterrows():
                idx = comp.index[comp.game_id == r.game_id]
                if not len(idx):
                    continue
                nts = by_gid.get(str(r.game_id), [])
                txt = "; ".join(f"{n['team']}: {n['player']} ({injury_status(n)}, {n['impact']})" for n in nts[:4])
                comp.at[idx[0], "injury_adj"] = float(r.inj_adj_home_unadopted)
                comp.at[idx[0], "injury_notes"] = ("injury tilt not applied (not adopted): " + txt) if txt else ""
    except Exception:
        pass
    if sport == "ncaab" and "btv_margin_shift" in getattr(locals().get("idf"), "columns", []):   # BartTorvik player injuries trial
        _bm = idf.assign(game_id=idf.game_id.astype(str)).drop_duplicates("game_id").set_index("game_id")
        _gk = comp.game_id.astype(str)
        for _c in ("btv_margin_shift", "btv_total_adj", "btv_total_trial", "btv_matched"):
            comp[_c] = _gk.map(_bm[_c]).fillna(0.0).astype(float).to_numpy()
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


def _pt_iso_date(v) -> str:
    try:
        return pd.Timestamp(v).tz_convert(TZ).date().isoformat()
    except Exception:
        return ""


def _concat(parts):
    if not parts:
        return pd.DataFrame()
    cols = set().union(*[set(x.columns) for x in parts])
    return pd.concat([x.reindex(columns=sorted(cols)) for x in parts], ignore_index=True)


def _in_window(out: pd.DataFrame, today: dt.date, days: int, first_day: int = 0) -> pd.DataFrame:
    """Rows whose Pacific tip date is in [today+first_day, today+days-1]."""
    keep = []
    for r in out.itertuples(index=True):
        try:
            tip = pd.Timestamp(r.start_utc).tz_convert(TZ).isoformat(timespec="minutes")
        except Exception:
            tip = ""
        ok = in_slate_window(tip, today, days)
        if ok and first_day:
            ok = not in_slate_window(tip, today, first_day)
        keep.append(ok)
    return out[keep]


def football_all(date: str) -> pd.DataFrame:
    """NFL + NCAAF projections for every Pacific kickoff date through each sport's lookahead horizon
    (config.LOOKAHEAD_DAYS: NFL 7 days, NCAAF 21). football_week() and lookahead_games() both filter this one frame."""
    from betting_model.config import LOOKAHEAD_DAYS
    today = dt.date.fromisoformat(date)
    parts = []
    for sport in FOOTBALL:
        n = max(WEEK_DAYS, LOOKAHEAD_DAYS.get(sport, WEEK_DAYS))
        try:
            games = add_rest(load_sport(sport, today, ahead=n))
        except Exception as e:
            print(f"football week load failed {sport}: {e!r}", file=sys.stderr)
            continue
        for i in range(n):
            d = (today + dt.timedelta(days=i)).isoformat()
            if not (games["date"] == d).any():
                continue
            try:
                p = _project(sport, d, today, games)
            except Exception as e:
                print(f"projection failed {sport} {d}: {e!r}", file=sys.stderr)
                continue
            if not p.empty:
                parts.append(p)
    out = _concat(parts)
    if out.empty:
        return out
    return out.drop_duplicates(subset=["sport", "game_id"]).copy()


def football_week(date: str, frame: pd.DataFrame | None = None) -> pd.DataFrame:
    """NFL + NCAAF projections for every Pacific kickoff date from `date` through date+6 (the site's football week)."""
    today = dt.date.fromisoformat(date)
    out = football_all(date) if frame is None else frame
    if out.empty:
        return out
    return _in_window(out, today, WEEK_DAYS).drop_duplicates(subset=["sport", "game_id"]).copy()


def lookahead_games(date: str, football: pd.DataFrame | None = None) -> pd.DataFrame:
    """locksAI projections for games beyond the site's today+tomorrow window, one frame for monitor.py / lookahead.json:
    NFL and NCAAF through their football horizon, NBA/NHL/NCAAB for the days after tomorrow up to their horizon
    (config.LOOKAHEAD_DAYS). Never feeds games.json or picks. Saved to reports/<date>/lookahead_projections_<date>.csv."""
    from betting_model.config import LOOKAHEAD_DAYS
    today = dt.date.fromisoformat(date)
    parts = []
    fb = football_all(date) if football is None else football
    if not fb.empty:
        parts.append(_in_window(fb, today, 99, first_day=2))
    for sport in ("nba", "nhl", "ncaab"):
        n = LOOKAHEAD_DAYS.get(sport, 2)
        if n <= 2:
            continue
        try:
            games = add_rest(load_sport(sport, today, ahead=n - 1))
        except Exception as e:
            print(f"lookahead load failed {sport}: {e!r}", file=sys.stderr)
            continue
        for i in range(2, n):
            d = (today + dt.timedelta(days=i)).isoformat()
            if not (games["date"] == d).any():
                continue
            try:
                p = _project(sport, d, today, games, injuries=True)   # trial injury adj also on week-ahead games (Dec 14 2026)
            except Exception as e:
                print(f"lookahead projection failed {sport} {d}: {e!r}", file=sys.stderr)
                continue
            if not p.empty:
                parts.append(p)
    out = _concat(parts)
    if out.empty:
        return out
    return out.drop_duplicates(subset=["sport", "game_id"]).copy()


def _nba_lineup_live() -> bool:
    """The NBA lineup-ratings trial (trial_model.py) replaces the NBA injury adjustment, so it is not counted twice."""
    try:
        from betting_model.trial_model import live_features
        return "nba_player_lineup" in live_features("nba")
    except Exception:
        return False


def save_lookahead_projections(date: str, frame: pd.DataFrame) -> Path | None:
    """reports/<date>/lookahead_projections_<date>.csv: what monitor.py reads for its model view on week-ahead games."""
    if frame is None or frame.empty:
        return None
    d = REPORTS / date
    d.mkdir(parents=True, exist_ok=True)
    p = d / f"lookahead_projections_{date}.csv"
    frame.to_csv(p, index=False)
    try:  # trial shadow control log (trial_guard.py)
        import trial_guard
        trial_guard.log_shadow([frame])
    except Exception as e:
        print(f"trial shadow log skipped: {e!r}", file=sys.stderr)
    return p


def write_football_week(date: str, out_dir: Path, frame: pd.DataFrame | None = None) -> Path:
    """football_week.json = {updated_at, window, games:[same keys as games.json]}; validated with the games schema."""
    import json
    import os
    from betting_model.feed import validate
    doc = build_games(football_week(date, frame), drop_started=True, note_cols=True)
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
    _finalize_feeds(out_dir)
    try:
        from betting_model.results_feed import refresh_coverage
        cov = refresh_coverage(Path(out_dir))
        if cov is not None:
            print("health coverage for final board:", cov["games_total"])
    except Exception as e:
        print(f"health coverage refresh skipped: {e!r}", file=sys.stderr)


def _finalize_feeds(out_dir):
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
    install_run_cache()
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
    ff = None
    try:  # one football projection pass serves football_week.json and the week-ahead projections
        ff = football_all(a.date)
    except Exception as e:
        print(f"football projections skipped: {e!r}", file=sys.stderr)
    try:  # week-ahead projections for monitor.py / lookahead.json (never touches games.json); fails soft
        la = lookahead_games(a.date, ff)
        # tomorrow's projections too: reports/<date>/projections_<date>.csv only holds today's games, so monitor.py had no
        # locksAI number for tomorrow's games ("No locksAI projection for this game yet" on Vikings at Patriots, Dec 9)
        tm = (dt.date.fromisoformat(a.date) + dt.timedelta(days=1)).isoformat()
        tmr = proj[[_pt_iso_date(x) == tm for x in proj.start_utc]] if len(proj) and "start_utc" in proj else proj.iloc[0:0]
        la = _concat([x for x in (tmr, la) if len(x)])
        lp = save_lookahead_projections(a.date, la)
        print(f"lookahead projections: n={len(la)} -> {lp}")
    except Exception as e:
        print(f"lookahead projections skipped: {e!r}", file=sys.stderr)
    try:  # upcoming UFC fights (model win chances) for monitor.py's week-ahead UFC tracking; fails soft
        from betting_model import lookahead as lam
        uf = lam.ufc_fight_list(dt.date.fromisoformat(a.date))
        print(f"lookahead UFC fights: n={len(uf)} -> {lam.save_ufc_fights(a.date, uf)}")
    except Exception as e:
        print(f"lookahead UFC fights skipped: {e!r}", file=sys.stderr)
    if not a.no_football_week:
        try:
            fw = write_football_week(a.date, Path(a.out), ff)
            w = json.loads(fw.read_text())["games"]
            print(f"wrote {fw}  n={len(w)} sports={dict(Counter(x['sport'] for x in w))}")
        except Exception as e:  # never lose games.json over the week feed
            print(f"football_week.json skipped: {e!r}", file=sys.stderr)
    try:  # Dec 22 2026: tomorrow's injury notes and player props (injuries.json / player_props.json held today only)
        import time as _time
        from betting_model.side_feeds import add_tomorrow
        _t0 = _time.time()
        print(f"tomorrow injuries/props: {add_tomorrow(a.date, Path(a.out), load_sport)} ({_time.time() - _t0:.1f} s)")
    except Exception as e:
        print(f"tomorrow injuries/props skipped: {e!r}", file=sys.stderr)
    _finalize(a.out)


if __name__ == "__main__":
    main()
