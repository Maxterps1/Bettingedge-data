#!/usr/bin/env python3
"""Backfill the move playbook from public opening vs closing lines (Action Network, 2025-26 and 2026-27).

  python playbook_backfill.py [--asof 2026-12-03] [--sports nba,nhl,ncaab]

Writes history/move_samples_backfill.jsonl (one graded big move per line) and history/playbook.json.
Limits: only open -> close is known (no timestamps), so steam cannot be identified in the backfill; public splits are
Action Network's final consensus percentages; 'injury_news' means a key absence per the box-score availability model.
"""
import argparse
import datetime as dt
import json
import logging
import os
from pathlib import Path

import pandas as pd

from betting_model import actionnetwork as an
from betting_model import players
from betting_model.config import MOVE_THRESHOLDS, ROOT, SPORTS
from betting_model.injuries import history_features, load_injury_params
from betting_model.markets import day_snapshots
from betting_model.model import load_params
from betting_model.movebook import build_playbook, causes, detect, grade
from betting_model.pipeline import load_sport

HIST = ROOT / "history"
INJ_UNIT = {"nba": 1.5, "ncaab": 1.5, "nhl": 0.15}


def injury_tilts(sport, asof):
    """AN game id -> availability tilt (home view, points/goals) for completed games."""
    games = load_sport(sport, asof, with_lines=False, with_extras=False)
    pg = players.load(sport)
    if pg.empty:
        return {}, games
    ip, prm = load_injury_params(sport), load_params(sport)
    feats, _ = history_features(sport, games[games.completed], pg, prm["half_life"], ip.get("repl_mult"))
    k = float(ip.get("k", 0) or 0) or (0.5 if sport != "nhl" else 0.05)
    kg = float(ip.get("k_goalie", 0) or 0)
    feats["tilt"] = k * (feats.home_inj - feats.away_inj) + kg * (feats.home_goalie - feats.away_goalie)
    return dict(zip(feats.game_id, feats.tilt)), games


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default=dt.date.today().isoformat())
    ap.add_argument("--sports", default="nba,nhl,ncaab")
    a = ap.parse_args()
    logging.basicConfig(level=logging.WARNING)
    asof = dt.date.fromisoformat(a.asof)
    HIST.mkdir(exist_ok=True)
    samples = []
    for sport in a.sports.split(","):
        tilts, espn = injury_tilts(sport, asof)
        snaps = []
        for season in ("2025-26", "2026-27"):
            s, e = SPORTS[sport].seasons[season]
            d, end = dt.date.fromisoformat(s), min(dt.date.fromisoformat(e), asof - dt.timedelta(days=1))
            while d <= end:
                snaps += [x for x in day_snapshots(sport, d, asof) if x.get("home_score") is not None]
                d += dt.timedelta(days=1)
        df = pd.DataFrame([{"an_id": x["an_id"], "an_start": x["start_utc"], "an_home": x["home"], "an_away": x["away"]}
                           for x in snaps])
        m = an.match_games(espn[espn.completed], df) if len(df) else pd.DataFrame()
        an2espn = dict(zip(m.an_id, m.game_id)) if len(m) else {}
        n0 = len(samples)
        for x in snaps:
            s0 = {"spread_home": x.get("open_spread_home"), "total": x.get("open_total"), "p_home": x.get("open_p_home")}
            for mv in detect(sport, s0, x):
                g = grade(mv, x)
                if not g:
                    continue
                th = MOVE_THRESHOLDS[sport]
                ratio = abs(mv["change"]) / (th["ml_rel"] if mv["market"] == "moneyline" else th[mv["market"]])
                tilt = tilts.get(an2espn.get(x["an_id"]))
                tags = causes(mv, x, tilt, INJ_UNIT[sport])
                samples.append({"source": "backfill open->close", "sport": sport, "an_id": x["an_id"],
                                "date": x["start_utc"][:10], "game": f"{x['away']} at {x['home']}",
                                "market": mv["market"], "from": mv["from"], "to": mv["to"], "change": mv["change"],
                                "toward": mv["toward"], "size_ratio": round(ratio, 2), "tags": tags, **g})
        print(f"{sport}: {len(snaps)} completed games with lines, {len(samples) - n0} big moves", flush=True)
    # LOCKSAI_PLAYBOOK_OUT=<dir>: dry run of the weekly job writes the rebuilt playbook there, live files untouched
    out_dir = Path(os.environ["LOCKSAI_PLAYBOOK_OUT"]) if os.environ.get("LOCKSAI_PLAYBOOK_OUT") else HIST
    out_dir.mkdir(parents=True, exist_ok=True)
    with open(out_dir / "move_samples_backfill.jsonl", "w") as f:
        for s in samples:
            f.write(json.dumps(s) + "\n")
    pb = build_playbook(samples)
    (out_dir / "playbook.json").write_text(json.dumps({"built": dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds"),
                                                     "samples": len(samples), "rows": pb}, indent=1))
    for r in pb:
        if "all" in r["type"] or r["samples"] >= 30:
            print(r)


if __name__ == "__main__":
    main()
