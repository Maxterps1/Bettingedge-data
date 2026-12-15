#!/usr/bin/env python3
"""Trial guard for the injury / weather adjustments put live on trial on 2026-12-14.

  python trial_guard.py --asof 2026-12-21            # report only
  python trial_guard.py --asof 2026-12-21 --apply    # roll back any trial that underperforms

For every game finished since the trial started, the live (trial) projection is compared with the shadow control
(the same projection without the trial adjustment). Shadow rows are logged by run_daily.py / export_slate_games.py to
history/trial_shadow.csv (one row per sport + game, last pregame snapshot).

Rollback rule (per sport and adjustment group "injury"): at least MIN_GAMES graded games since the trial start, AND the
trial's win log loss is worse than the control's by more than MARGIN. Then calibration marks the trial rolled_back, the
adjustment stops being applied, and the decision is appended to history/trial_log.jsonl. Never runs git.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
from pathlib import Path

import numpy as np
import pandas as pd

ROOT = Path(__file__).resolve().parent
SHADOW = ROOT / "history" / "trial_shadow.csv"
LOG = ROOT / "history" / "trial_log.jsonl"
CAL = ROOT / "calibration.json"
MIN_GAMES = 40
MARGIN = 0.002


def log_shadow(frames: list[pd.DataFrame]) -> int:
    """Append/replace shadow rows for games that have not started. Called from the projection writers; fails soft."""
    rows = []
    now = pd.Timestamp.now(tz="UTC")
    for f in frames:
        if f is None or len(f) == 0 or "shadow_margin_adj" not in f:
            continue
        for r in f.itertuples(index=False):
            try:
                if pd.Timestamp(r.start_utc) <= now:
                    continue
            except Exception:
                pass
            adj = float(getattr(r, "shadow_margin_adj", 0.0) or 0.0)
            if pd.isna(adj):
                adj = 0.0
            if str(r.sport).lower() == "nba":
                adj = 0.0   # NBA injuries are handled by the lineup-ratings trial (its own control log)
            rows.append({"sport": str(r.sport).lower(), "game_id": str(r.game_id), "start_utc": str(r.start_utc),
                         "home_name": r.home_name, "away_name": r.away_name, "proj_margin": float(r.proj_margin),
                         "shadow_margin_adj": adj, "logged_at": now.isoformat(timespec="seconds")})
    if not rows:
        return 0
    new = pd.DataFrame(rows)
    if SHADOW.exists():
        old = pd.read_csv(SHADOW, dtype={"game_id": str})
        old = old[~old.set_index(["sport", "game_id"]).index.isin(new.set_index(["sport", "game_id"]).index)]
        new = pd.concat([old, new], ignore_index=True)
    SHADOW.parent.mkdir(parents=True, exist_ok=True)
    new.to_csv(SHADOW, index=False)
    return len(rows)


def _ll(p, y):
    p = np.clip(np.asarray(p, float), 1e-9, 1 - 1e-9)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def evaluate(asof: dt.date) -> dict:
    from betting_model.config import SPORTS
    from betting_model.model import load_params
    from betting_model.odds import norm_cdf
    from betting_model.pipeline import load_sport
    if not SHADOW.exists():
        return {"note": "no shadow rows logged yet", "sports": {}}
    sh = pd.read_csv(SHADOW, dtype={"game_id": str})
    out = {}
    for sport, sub in sh.groupby("sport"):
        if sport not in SPORTS:
            continue
        try:
            g = load_sport(sport, asof)
        except Exception as e:
            out[sport] = {"error": repr(e)}
            continue
        g = g[g.completed][["game_id", "home_score", "away_score"]].copy()
        g["game_id"] = g.game_id.astype(str)
        m = sub.merge(g, on="game_id")
        m = m[m.home_score != m.away_score]
        if m.empty:
            out[sport] = {"n": 0}
            continue
        sig = float(load_params(sport)["margin_sigma"])
        y = (m.home_score > m.away_score).to_numpy(float)
        live = m.proj_margin.to_numpy(float)
        ctrl = live + m.shadow_margin_adj.fillna(0).to_numpy(float)
        pl = [norm_cdf(v / sig) for v in live]
        pc = [norm_cdf(v / sig) for v in ctrl]
        act = (m.home_score - m.away_score).to_numpy(float)
        res = {"n": int(len(m)), "trial_logloss": round(_ll(pl, y), 5), "control_logloss": round(_ll(pc, y), 5),
               "trial_brier": round(float(np.mean((np.array(pl) - y) ** 2)), 5),
               "control_brier": round(float(np.mean((np.array(pc) - y) ** 2)), 5),
               "trial_mae": round(float(np.mean(np.abs(act - live))), 4), "control_mae": round(float(np.mean(np.abs(act - ctrl))), 4),
               "games_changed": int((m.shadow_margin_adj.fillna(0).abs() > 1e-9).sum())}
        worse = res["trial_logloss"] - res["control_logloss"] > MARGIN
        res["rollback"] = bool(res["n"] >= MIN_GAMES and worse)
        res["decision"] = ("roll back: trial log loss worse than control" if res["rollback"] else
                           f"keep trial ({'not enough games yet' if res['n'] < MIN_GAMES else 'not worse than control'})")
        out[sport] = res
    return {"asof": asof.isoformat(), "min_games": MIN_GAMES, "margin": MARGIN, "sports": out}


def apply_rollbacks(ev: dict) -> list[str]:
    cal = json.loads(CAL.read_text())
    done = []
    for sport, r in ev.get("sports", {}).items():
        if not r.get("rollback"):
            continue
        keys = {"nfl": ["qb_value", "pos_injury"], "ncaaf": ["weather_margin"]}.get(sport, ["injury"])
        for k in keys:
            if k in cal.get(sport, {}) and not cal[sport][k].get("rolled_back"):
                cal[sport][k]["rolled_back"] = True
                cal[sport][k]["rolled_back_on"] = ev["asof"]
                done.append(f"{sport}.{k}")
    if done:
        CAL.write_text(json.dumps(cal, indent=2, default=str))
    with LOG.open("a") as f:
        f.write(json.dumps({"at": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"), "eval": ev, "rolled_back": done}) + "\n")
    return done


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    ap.add_argument("--apply", action="store_true")
    a = ap.parse_args()
    ev = evaluate(dt.date.fromisoformat(a.asof))
    print(json.dumps(ev, indent=1))
    if a.apply:
        print("rolled back:", apply_rollbacks(ev))
