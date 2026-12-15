"""NFL non-QB injury adjustment, all positions weighted by role (added Dec 14 2026, TRIAL).

Each player listed Out / Doubtful / Injured Reserve on ESPN's NFL injury report (Questionable at quarter weight) costs
his team points in proportion to his position value and his recent snap share:
    cost = POS_VALUE[position] * min(snap_share / 0.70, 1) * status_weight
Position values (points for a full-time starter), priors: T 1.0; DE/edge, WR, CB 0.8; G, C, DT 0.5; S 0.45; TE 0.45;
LB 0.4; RB 0.35; K 0.3. QB is excluded: the starting-QB adjustment (qb_value.py) handles quarterbacks.
Snap share = the player's average share of offensive or defensive snaps (whichever is larger) over his last games,
from nflverse snap counts (updated after each game day); depth-chart / unknown players default to 0.5.
Game adjustment (home view) = SCALE * (away burden - home burden), SCALE = 1.0 fitted on 2025 and checked on 2026.
Backtest (nflverse weekly injury reports + snap counts): see reports/nfl_pos_inj_backtest_<date>.md.
"""
from __future__ import annotations

import io
import time
from pathlib import Path

import numpy as np
import pandas as pd

from .config import CACHE

POS_VALUE = {"QB": 0.0, "T": 1.0, "OT": 1.0, "DE": 0.9, "OLB": 0.8, "WR": 0.8, "CB": 0.8, "G": 0.5, "C": 0.5, "OL": 0.5,
             "DT": 0.5, "DL": 0.5, "NT": 0.5, "TE": 0.45, "LB": 0.4, "ILB": 0.4, "MLB": 0.4, "S": 0.45, "FS": 0.45,
             "SS": 0.45, "DB": 0.5, "RB": 0.35, "HB": 0.35, "FB": 0.15, "K": 0.3, "PK": 0.3, "P": 0.1, "LS": 0.05}
STATUS_W = {"Out": 1.0, "Doubtful": 0.75, "Injured Reserve": 1.0, "Suspension": 1.0, "Questionable": 0.25}
SCALE = 1.0
TEAM_FIX = {"LAR": "LA", "WSH": "WAS"}
SNAP_URL = "https://github.com/nflverse/nflverse-data/releases/download/snap_counts/snap_counts_{y}.csv"
PLAYERS_URL = "https://github.com/nflverse/nflverse-data/releases/download/players/players.csv"
DIR = CACHE / "nflverse"


def _download(url: str, name: str, max_age_s: float) -> Path | None:
    import requests
    DIR.mkdir(parents=True, exist_ok=True)
    p = DIR / name
    if p.exists() and time.time() - p.stat().st_mtime < max_age_s:
        return p
    try:
        r = requests.get(url, timeout=60)
        if r.status_code == 200 and len(r.content) > 1000:
            p.write_bytes(r.content)
            return p
    except Exception:
        pass
    return p if p.exists() else None


def _norm(s) -> str:
    s = str(s).lower()
    for ch in (".", "'", "-"):
        s = s.replace(ch, " " if ch == "-" else "")
    for suf in (" jr", " sr", " iii", " ii", " iv"):
        if s.endswith(suf):
            s = s[: -len(suf)]
    return " ".join(s.split())


def snap_usage(season_year: int = 2026) -> dict:
    """espn athlete id -> list of (season, week, team, snap share), plus name -> espn id. {} on failure."""
    try:
        cur = _download(SNAP_URL.format(y=season_year), f"snap_counts_{season_year}.csv", 12 * 3600)
        prev = _download(SNAP_URL.format(y=season_year - 1), f"snap_counts_{season_year - 1}.csv", 30 * 86400)
        pl = _download(PLAYERS_URL, "players.csv", 7 * 86400)
        if cur is None or pl is None:
            return {}
        players = pd.read_csv(pl, low_memory=False).dropna(subset=["espn_id"])
        players["espn"] = players.espn_id.astype("Int64").astype(str)
        pfr = dict(zip(players.dropna(subset=["pfr_id"]).pfr_id, players.dropna(subset=["pfr_id"]).espn))
        names: dict = {}
        for r in players.itertuples():
            names.setdefault(_norm(r.display_name), set()).add(r.espn)
        frames = [pd.read_csv(cur).assign(season_y=season_year)]
        if prev is not None:
            frames.append(pd.read_csv(prev).assign(season_y=season_year - 1))
        sn = pd.concat(frames, ignore_index=True)
        sn["espn"] = sn.pfr_player_id.map(pfr)
        m = sn.espn.isna()
        sn.loc[m, "espn"] = sn.loc[m, "player"].map(lambda n: (lambda s: next(iter(s)) if len(s) == 1 else None)(names.get(_norm(n), set())))
        sn["share"] = np.where(sn.offense_snaps >= sn.defense_snaps, sn.offense_pct, sn.defense_pct)
        sn["share"] = sn.share.fillna(0.0)
        by_id: dict = {}
        for r in sn.dropna(subset=["espn"]).sort_values(["season_y", "week"]).itertuples():
            by_id.setdefault(str(r.espn), []).append((int(r.season_y), int(r.week), str(r.team), float(r.share)))
        name_id = {n: next(iter(s)) for n, s in names.items() if len(s) == 1}
        return {"by_id": by_id, "name_id": name_id, "season_year": season_year}
    except Exception:
        return {}


def player_share(usage: dict, espn_id: str | None, team_abbr: str) -> float:
    rows = (usage.get("by_id") or {}).get(str(espn_id or ""), [])
    if not rows:
        return 0.5
    sy = usage.get("season_year", 2026)
    team = TEAM_FIX.get(team_abbr, team_abbr)
    cur = [x for x in rows if x[0] == sy]
    vals = [x[3] for x in cur[-4:]]
    if len(vals) < 2:
        vals = [x[3] for x in rows if x[0] == sy - 1][-6:] + vals
    return float(np.mean(vals)) if vals else 0.5


def team_burden(inj: dict, team_name: str, team_abbr: str, usage: dict) -> tuple[float, list[tuple[float, str]]]:
    from .qb_value import _athlete_id
    total, parts = 0.0, []
    for t in (inj or {}).get("injuries", []):
        if t.get("displayName") != team_name:
            continue
        for i in t.get("injuries", []):
            st = i.get("status", "")
            if st not in STATUS_W:
                continue
            a = i.get("athlete") or {}
            pos = ((a.get("position") or {}).get("abbreviation") or "").upper()
            if pos == "QB":
                continue
            aid = _athlete_id(a) or (usage.get("name_id") or {}).get(_norm(a.get("displayName")))
            share = player_share(usage, aid, team_abbr)
            v = POS_VALUE.get(pos, 0.4) * min(share / 0.7, 1.0) * STATUS_W[st]
            if v <= 0.05:
                continue
            total += v
            parts.append((v, f"{a.get('displayName')} {pos} {st} (snap share {share:.0%}, {v:.2f})"))
    parts.sort(key=lambda x: -x[0])
    return total, parts


def live_adjustments(comp: pd.DataFrame, inj: dict, prm: dict) -> dict:
    """{game_id: {"raw_home": points, "adj_home": applied points, "notes": str}}."""
    cfg = prm or {}
    scale = float(cfg.get("scale", SCALE))
    applied = bool(cfg.get("trial", False)) and not bool(cfg.get("rolled_back", False))
    usage = snap_usage()
    out = {}
    for r in comp.itertuples(index=False):
        hb, hp = team_burden(inj, r.home_name, str(getattr(r, "home_abbr", "")), usage)
        ab, ap = team_burden(inj, r.away_name, str(getattr(r, "away_abbr", "")), usage)
        raw = scale * (ab - hb)
        notes = []
        for nm, burden, parts in ((r.away_name, ab, ap), (r.home_name, hb, hp)):
            if parts:
                notes.append(f"{nm} non-QB injuries {burden:.2f}: " + ", ".join(p[1] for p in parts[:3]))
        out[r.game_id] = {"raw_home": raw, "adj_home": raw if applied else 0.0, "notes": " ; ".join(notes)}
    return out
