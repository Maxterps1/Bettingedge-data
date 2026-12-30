"""Head-to-head pre-game margin accuracy tracking: locksAI vs BartTorvik, ESPN BPI, Haslametrics, and KenPom.

Kept PRIVATE in history/ratings_h2h_private.sqlite and history/ratings_h2h_private.json (never synced to the
public Bettingedge-data repository) so subscribed KenPom ratings are never redistributed.
"""
from __future__ import annotations

import datetime as dt
import json
import sqlite3
from pathlib import Path

import numpy as np
import pandas as pd

from .config import ROOT

PRIVATE_DB = ROOT / "history" / "ratings_h2h_private.sqlite"
PRIVATE_JSON = ROOT / "history" / "ratings_h2h_private.json"
SOURCES = ("locksai", "barttorvik", "espn_bpi", "haslametrics", "kenpom")


def _connect(db: Path = PRIVATE_DB) -> sqlite3.Connection:
    db.parent.mkdir(parents=True, exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("""CREATE TABLE IF NOT EXISTS h2h (
        game_id TEXT PRIMARY KEY, date TEXT, home TEXT, away TEXT,
        locksai REAL, barttorvik REAL, espn_bpi REAL, haslametrics REAL, kenpom REAL,
        home_score REAL, away_score REAL, logged_at TEXT, graded_at TEXT
    )""")
    return con


def log_ncaab_slate(proj: pd.DataFrame, db: Path = PRIVATE_DB) -> int:
    """Log pre-game home-margin projections for each available NCAAB rating source (0 extra network calls)."""
    if proj is None or proj.empty:
        return 0
    try:
        from . import kenpom, ncaab_backup
        kp_teams = kenpom.load_ratings(allow_fetch=False) or {}
        kp_lg = kenpom.league_baseline(kp_teams) if kp_teams else None
    except Exception:
        kp_teams, kp_lg = {}, None
    try:
        from . import ncaab_backup as nb
        bpi = nb.load_espn_bpi(allow_fetch=False) if hasattr(nb, "load_espn_bpi") else {}
        hasla = nb.load_haslametrics(allow_fetch=False) if hasattr(nb, "load_haslametrics") else {}
    except Exception:
        bpi, hasla = {}, {}

    con = _connect(db)
    now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    n = 0
    for r in proj.itertuples():
        if str(getattr(r, "sport", "")).lower() != "ncaab":
            continue
        try:
            if str(getattr(r, "start_utc", "")) and pd.Timestamp(r.start_utc) <= pd.Timestamp.now(tz="UTC"):
                continue
        except Exception:
            pass
        home, away = str(getattr(r, "home_name", "")), str(getattr(r, "away_name", ""))
        neutral = bool(getattr(r, "neutral", False))
        locksai_m = float(getattr(r, "proj_margin")) if getattr(r, "proj_margin", None) is not None else None
        btv_m = float(getattr(r, "trank_margin")) if hasattr(r, "trank_margin") and pd.notna(getattr(r, "trank_margin")) else (
            float(getattr(r, "proj_margin_control")) if hasattr(r, "proj_margin_control") and pd.notna(getattr(r, "proj_margin_control")) else None
        )
        kp_m = None
        if kp_teams and kp_lg:
            try:
                from . import kenpom
                kh, ka = kenpom.lookup(kp_teams, home), kenpom.lookup(kp_teams, away)
                if kh and ka:
                    kp_m = round(float(kenpom.project_margin(kh, ka, kp_lg, neutral=neutral)), 2)
            except Exception:
                kp_m = None
        bpi_m = float(getattr(r, "bpi_margin_home")) if hasattr(r, "bpi_margin_home") and pd.notna(getattr(r, "bpi_margin_home")) else None
        hasla_m = float(getattr(r, "hasla_margin_home")) if hasattr(r, "hasla_margin_home") and pd.notna(getattr(r, "hasla_margin_home")) else None
        con.execute("""INSERT OR REPLACE INTO h2h (game_id, date, home, away, locksai, barttorvik, espn_bpi, haslametrics, kenpom, logged_at)
                       VALUES (?,?,?,?,?,?,?,?,?,?)""",
                    (str(r.game_id), str(r.date), home, away, locksai_m, btv_m, bpi_m, hasla_m, kp_m, now))
        n += 1
    con.commit()
    con.close()
    return n


def grade_and_report(db: Path = PRIVATE_DB, out: Path = PRIVATE_JSON) -> dict:
    """Grade logged NCAAB games against ESPN final scores and write private H2H accuracy summary."""
    if not db.exists():
        return {"updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"), "private": True, "sources": {}}
    con = _connect(db)
    d = pd.read_sql("SELECT * FROM h2h", con)
    ungraded = d[d.home_score.isna()]
    if not ungraded.empty:
        from .data import fetch_games
        dates = sorted(ungraded.date.dropna().unique())
        if dates:
            fg = fetch_games("ncaab", min(dates), max(dates))
            if not fg.empty:
                fin = fg[fg.completed].set_index("game_id")
                now = dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
                for gid in ungraded.game_id:
                    if str(gid) in fin.index:
                        row = fin.loc[str(gid)]
                        hs = float(row["home_score"]) if not isinstance(row, pd.DataFrame) else float(row.iloc[0]["home_score"])
                        as_ = float(row["away_score"]) if not isinstance(row, pd.DataFrame) else float(row.iloc[0]["away_score"])
                        con.execute("UPDATE h2h SET home_score=?, away_score=?, graded_at=? WHERE game_id=?",
                                    (hs, as_, now, str(gid)))
                con.commit()
                d = pd.read_sql("SELECT * FROM h2h", con)
    con.close()
    graded = d[d.home_score.notna() & d.away_score.notna()].copy()
    sources = {}
    if not graded.empty:
        act = (graded.home_score - graded.away_score).to_numpy(float)
        for src in SOURCES:
            sub = graded[graded[src].notna()]
            if sub.empty:
                sources[src] = {"games": 0, "mae": None, "rmse": None, "winner_acc_pct": None}
                continue
            pred = sub[src].to_numpy(float)
            a = (sub.home_score - sub.away_score).to_numpy(float)
            err = pred - a
            nonzero = a != 0
            acc = float(((pred[nonzero] > 0) == (a[nonzero] > 0)).mean() * 100.0) if nonzero.any() else None
            sources[src] = {
                "games": int(len(sub)),
                "mae": round(float(np.mean(np.abs(err))), 2),
                "rmse": round(float(np.sqrt(np.mean(err ** 2))), 2),
                "winner_acc_pct": round(acc, 1) if acc is not None else None,
            }
    doc = {
        "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "private": True,
        "note": "Private NCAAB head-to-head accuracy tracking (KenPom kept local/private per licensing; not published).",
        "total_logged": int(len(d)),
        "total_graded": int(len(graded)),
        "sources": sources,
    }
    try:
        out.parent.mkdir(parents=True, exist_ok=True)
        out.write_text(json.dumps(doc, indent=2) + "\n")
    except OSError:
        pass
    return doc
