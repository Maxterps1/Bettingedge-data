"""Situational and market factors, computed per game from EARLIER games only (no lookahead).

Team-performance factors (home view = home team value minus away team value, unless stated):
  home_away_split : each team's (home margin avg - away margin avg)/2 this season, shrunk (n/(n+10)), minus league
                    average; home team's split + away team's split (a team that is much worse on the road helps home)
  form5           : last-5-game average margin minus season average margin (form beyond the rating)
  streak          : signed win/loss streak, capped at +-8
  rest            : days since the previous game, capped at 4 (missing = 3)
  three_in_four   : 3rd game in 4 nights flag
  road_trip       : away team's consecutive road games (incl. this one), capped at 6; minus home team's home-stand length
Market factors (only exist where Action Network had data; available before tip-off):
  line_move       : opening home spread minus closing home spread (positive = market moved toward home)
  public_tickets  : home spread tickets % minus 50
  sharp_gap       : home spread money % minus home spread tickets %
Weather: none of the three sports is played outdoors (NHL outdoor games are a handful a year), so no weather factor.
Travel distance / time zones: not available in the schedule feed; road_trip is the proxy.
"""
from __future__ import annotations

from collections import defaultdict, deque

import numpy as np
import pandas as pd

TEAM_FACTORS = ["home_away_split", "form5", "streak", "rest", "three_in_four", "road_trip"]
MARKET_FACTORS = ["line_move", "public_tickets", "sharp_gap"]


from .injuries import _game_rows


def team_factors(games: pd.DataFrame) -> pd.DataFrame:
    """One row per game (completed or scheduled) with the team factors, using only games on earlier dates."""
    g = games.sort_values("start_utc")
    st = defaultdict(lambda: {"hm": [], "am": [], "all": [], "last5": deque(maxlen=5), "streak": 0, "dates": [],
                              "road": 0, "homestand": 0, "season": None})
    split_hist = []
    rows = []
    for d, day in g.groupby("date", sort=True):
        dd = pd.Timestamp(d)
        for r in _game_rows(day):
            rec = {"game_id": r.game_id}
            vals = {}
            for side in ("home", "away"):
                t = st[(r.season, getattr(r, f"{side}_id"))]
                nh, na = len(t["hm"]), len(t["am"])
                if nh and na:
                    raw = (np.mean(t["hm"]) - np.mean(t["am"])) / 2
                    n_eff = nh * na / (nh + na)
                    split = raw * n_eff / (n_eff + 10)
                else:
                    split = 0.0
                form = (np.mean(t["last5"]) - np.mean(t["all"])) if len(t["last5"]) >= 3 else 0.0
                prev = t["dates"][-1] if t["dates"] else None
                rest = min((dd - prev).days, 4) if prev is not None else 3
                tif = 1.0 if len(t["dates"]) >= 2 and (dd - t["dates"][-2]).days <= 3 else 0.0
                vals[side] = {"split": split, "form": form, "streak": max(-8, min(8, t["streak"])), "rest": rest,
                              "tif": tif, "road": t["road"], "homestand": t["homestand"]}
            lg = np.mean(split_hist[-500:]) if split_hist else 0.0
            h, a = vals["home"], vals["away"]
            rec.update(home_away_split=(h["split"] - lg) + (a["split"] - lg), form5=h["form"] - a["form"],
                       streak=h["streak"] - a["streak"], rest=h["rest"] - a["rest"], three_in_four=h["tif"] - a["tif"],
                       road_trip=min(a["road"] + 1, 6) - min(h["homestand"] + 1, 6))
            rows.append(rec)
        for r in _game_rows(day):
            if not r.completed or pd.isna(r.home_score):
                continue
            m = float(r.home_score) - float(r.away_score)
            for side, sgn in (("home", 1), ("away", -1)):
                t = st[(r.season, getattr(r, f"{side}_id"))]
                mm = sgn * m
                (t["hm"] if side == "home" else t["am"]).append(mm)
                t["all"].append(mm)
                t["last5"].append(mm)
                t["streak"] = (t["streak"] + 1 if t["streak"] >= 0 else 1) if mm > 0 else (t["streak"] - 1 if t["streak"] <= 0 else -1)
                t["dates"].append(dd)
                if side == "home":
                    t["homestand"], t["road"] = t["homestand"] + 1, 0
                else:
                    t["road"], t["homestand"] = t["road"] + 1, 0
            hs = st[(r.season, r.home_id)]
            if len(hs["hm"]) >= 3 and len(hs["am"]) >= 3:
                split_hist.append((np.mean(hs["hm"]) - np.mean(hs["am"])) / 2)
    return pd.DataFrame(rows)


def market_factors(snaps_df: pd.DataFrame) -> pd.DataFrame:
    """snaps_df: game_id plus open_spread_home, spread_home (close), spread_tickets_home, spread_money_home."""
    d = snaps_df.copy()
    out = pd.DataFrame({"game_id": d.game_id})
    out["line_move"] = d.open_spread_home - d.spread_home
    t, m = d.get("spread_tickets_home"), d.get("spread_money_home")
    ok = t.notna() & m.notna() & ((t > 0) | (m > 0))
    out["public_tickets"] = np.where(ok, t - 50, np.nan)
    out["sharp_gap"] = np.where(ok, m - t, np.nan)
    return out


# One load per daily run, shared by the daily run and its child processes.
from .run_cache import shared as _shared_run
team_factors = _shared_run(team_factors)
