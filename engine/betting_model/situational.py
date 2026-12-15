"""Situational features (added 2026-12-15, model upgrade #5): travel/time zones, altitude, schedule density
(3-in-4 / 4-in-6) and letdown / lookahead spots, computed from the public ESPN schedule already loaded (no new source).

features(games) -> per game_id columns (home minus away where it is a difference):
  tz_shift_away   hours between the away team's home time zone and the game's (east->west positive)
  alt_home        1 when the home team plays at altitude (Denver, Utah/Salt Lake City; NHL Colorado, Utah)
  dense_diff      (home 3-in-4 or 4-in-6) - (away 3-in-4 or 4-in-6)
  road_trip_away  consecutive road games for the away team before this one
  letdown_diff    won the previous game by 15+ (NBA/NCAAB) or 3+ goals (NHL) : home - away
  lookahead_diff  next game within 2 days is against a top-quarter team by season win% : home - away
Referees: no free, reliable pre-game NBA/NHL referee assignment feed was found that we may use, so they are not modelled.
"""
from __future__ import annotations

import numpy as np
import pandas as pd

# team home time zone (UTC offset in standard time) by ESPN abbreviation
TZ = {
    "nba": {"ATL": -5, "BOS": -5, "BKN": -5, "CHA": -5, "CHI": -6, "CLE": -5, "DAL": -6, "DEN": -7, "DET": -5, "GS": -8,
            "HOU": -6, "IND": -5, "LAC": -8, "LAL": -8, "MEM": -6, "MIA": -5, "MIL": -6, "MIN": -6, "NO": -6, "NY": -5,
            "OKC": -6, "ORL": -5, "PHI": -5, "PHX": -7, "POR": -8, "SAC": -8, "SA": -6, "TOR": -5, "UTAH": -7, "UTA": -7,
            "WSH": -5},
    "nhl": {"ANA": -8, "BOS": -5, "BUF": -5, "CGY": -7, "CAR": -5, "CHI": -6, "COL": -7, "CBJ": -5, "DAL": -6, "DET": -5,
            "EDM": -7, "FLA": -5, "LA": -8, "MIN": -6, "MTL": -5, "NSH": -6, "NJ": -5, "NYI": -5, "NYR": -5, "OTT": -5,
            "PHI": -5, "PIT": -5, "SJ": -8, "SEA": -8, "STL": -6, "TB": -5, "TOR": -5, "UTA": -7, "UTAH": -7, "VAN": -8,
            "VGK": -8, "WPG": -6, "WSH": -5},
}
ALTITUDE = {"nba": {"DEN", "UTAH", "UTA"}, "nhl": {"COL", "UTA", "UTAH"}}
BLOWOUT = {"nba": 15, "ncaab": 15, "nhl": 3, "nfl": 17, "ncaaf": 21}


def features(sport: str, games: pd.DataFrame) -> pd.DataFrame:
    g = games.sort_values("start_utc").reset_index(drop=True)
    tz = TZ.get(sport, {})
    alt = ALTITUDE.get(sport, set())
    # long format: one row per team-game
    rows = []
    for r in g.itertuples():
        for side, team, opp, ab in (("home", r.home_id, r.away_id, r.home_abbr), ("away", r.away_id, r.home_id, r.away_abbr)):
            hs, as_ = r.home_score, r.away_score
            m = (hs - as_) if side == "home" else (as_ - hs)
            rows.append((r.game_id, r.date, r.season, side, str(team), str(opp), ab, r.home_abbr, m if r.completed else np.nan,
                         bool(r.completed)))
    L = pd.DataFrame(rows, columns=["game_id", "date", "season", "side", "team", "opp", "abbr", "host", "margin", "done"])
    L["d"] = pd.to_datetime(L.date)
    L = L.sort_values(["team", "d"])
    grp = L.groupby("team")
    for k in (1, 2, 3):
        L[f"prev{k}"] = grp.d.shift(k)
    L["dense"] = (((L.d - L.prev2).dt.days <= 3) | ((L.d - L.prev3).dt.days <= 5)).astype(float)
    L["prev_margin"] = grp.margin.shift(1)
    L["letdown"] = (L.prev_margin >= BLOWOUT.get(sport, 15)).astype(float)
    # road trip length
    L["is_road"] = (L.side == "away").astype(int)
    rt = []
    cnt = {}
    for t, s in zip(L.team, L.is_road):
        c = cnt.get(t, 0)
        rt.append(c)
        cnt[t] = c + 1 if s else 0
    L["road_trip"] = rt
    # lookahead: next game within 2 days vs a top-quarter team (win% to date in the season)
    L["win"] = (L.margin > 0).astype(float).where(L.margin.notna())
    L["wins_cum"] = grp.win.transform(lambda s: s.shift(1).expanding().mean())
    wp = L.set_index(["game_id", "team"]).wins_cum
    L["next_d"] = grp.d.shift(-1)
    L["next_opp"] = grp.opp.shift(-1)
    L["next_gid"] = grp.game_id.shift(-1)
    q = L.groupby("season").wins_cum.transform(lambda s: s.quantile(0.75))
    nx = [wp.get((gid, o), np.nan) if isinstance(gid, str) else np.nan for gid, o in zip(L.next_gid, L.next_opp)]
    L["lookahead"] = (((L.next_d - L.d).dt.days <= 2) & (pd.Series(nx, index=L.index) >= q)).astype(float)
    H = L[L.side == "home"].set_index("game_id")
    A = L[L.side == "away"].set_index("game_id")
    out = pd.DataFrame(index=H.index)
    if tz:
        out["tz_shift_away"] = [(tz.get(h, np.nan) - tz.get(a, np.nan)) for h, a in zip(H.host, A.reindex(H.index).abbr)]
        out["tz_shift_away"] = -out["tz_shift_away"]      # positive: away team travelled west->east? keep raw hour gap sign
    out["alt_home"] = [1.0 if h in alt else 0.0 for h in H.host]
    A = A.reindex(H.index)
    out["dense_diff"] = H.dense - A.dense
    out["road_trip_away"] = A.road_trip.astype(float)
    out["letdown_diff"] = H.letdown - A.letdown
    out["lookahead_diff"] = H.lookahead - A.lookahead
    return out.reset_index()
