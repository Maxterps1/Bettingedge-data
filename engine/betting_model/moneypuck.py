"""NHL expected goals (xG) per game from MoneyPuck's free public team game-by-game CSVs.

MoneyPuck asks for attribution and non-commercial use; this tool is personal research.
xG measures shot quality and is a better predictor of future goals than goals themselves over short samples.
"""
from __future__ import annotations

import io
import logging
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .fetch import get_text

log = logging.getLogger("moneypuck")
TEAMS = ["ANA", "BOS", "BUF", "CAR", "CBJ", "CGY", "CHI", "COL", "DAL", "DET", "EDM", "FLA", "LAK", "MIN", "MTL",
         "NJD", "NSH", "NYI", "NYR", "OTT", "PHI", "PIT", "SEA", "SJS", "STL", "TBL", "TOR", "UTA", "VAN", "VGK",
         "WPG", "WSH"]
TO_ESPN = {"L.A": "LA", "LAK": "LA", "N.J": "NJ", "NJD": "NJ", "S.J": "SJ", "SJS": "SJ", "T.B": "TB", "TBL": "TB"}
ESPN_ALIASES = {"UTAH": "UTA"}  # ESPN used UTAH for Utah in 2024-25
URL = "https://moneypuck.com/moneypuck/playerData/careers/gameByGame/{kind}/teams/{team}.csv"
KEEP = ["gameId", "gameDate", "playerTeam", "opposingTeam", "home_or_away", "xGoalsFor", "xGoalsAgainst",
        "scoreVenueAdjustedxGoalsFor", "scoreVenueAdjustedxGoalsAgainst", "goalsFor", "goalsAgainst",
        "shotsOnGoalFor", "shotsOnGoalAgainst"]


def team_games(min_season: int = 2024) -> pd.DataFrame:
    """One row per game (home perspective) with xG for/against both teams."""
    def one(arg):
        team, kind = arg
        # teams that missed the playoffs have no playoff file (404 is expected there)
        txt = get_text(URL.format(kind=kind, team=team), "moneypuck", max_age_s=12 * 3600, source="MoneyPuck xG",
                       missing_ok=(kind == "playoffs"))
        if not txt:
            return None
        d = pd.read_csv(io.StringIO(txt), usecols=lambda c: c in KEEP + ["season", "situation"])
        d = d[(d.situation == "all") & (d.season >= min_season)]
        return d[KEEP]
    jobs = [(t, k) for t in TEAMS for k in ("regular", "playoffs")]
    with ThreadPoolExecutor(4) as ex:
        parts = [p for p in ex.map(one, jobs) if p is not None]
    if not parts:
        return pd.DataFrame()
    d = pd.concat(parts, ignore_index=True)
    d = d[d.home_or_away == "HOME"].drop_duplicates("gameId")
    d["home_abbr"] = d.playerTeam.map(lambda x: TO_ESPN.get(x, x))
    d["away_abbr"] = d.opposingTeam.map(lambda x: TO_ESPN.get(x, x))
    d["mp_date"] = pd.to_datetime(d.gameDate.astype(str), format="%Y%m%d").dt.date.astype(str)
    return d.rename(columns={"xGoalsFor": "home_xg", "xGoalsAgainst": "away_xg",
                             "scoreVenueAdjustedxGoalsFor": "home_xg_adj", "scoreVenueAdjustedxGoalsAgainst": "away_xg_adj",
                             "goalsFor": "mp_home_goals", "goalsAgainst": "mp_away_goals",
                             "shotsOnGoalFor": "home_sog", "shotsOnGoalAgainst": "away_sog", "gameId": "nhl_game_id"})


def attach(games: pd.DataFrame, mp: pd.DataFrame) -> pd.DataFrame:
    """Join on home/away abbreviation and date (MoneyPuck dates are Eastern; allow the PT date or the day after)."""
    if mp.empty:
        return games
    cols = ["nhl_game_id", "home_xg", "away_xg", "home_xg_adj", "away_xg_adj", "mp_home_goals", "mp_away_goals",
            "home_sog", "away_sog"]
    g = games.copy()
    g["_h"], g["_a"] = g.home_abbr.replace(ESPN_ALIASES), g.away_abbr.replace(ESPN_ALIASES)
    mp = mp.rename(columns={"home_abbr": "_h", "away_abbr": "_a"})
    m1 = g.merge(mp[["mp_date", "_h", "_a"] + cols], left_on=["date", "_h", "_a"],
                 right_on=["mp_date", "_h", "_a"], how="left")
    nxt = (pd.to_datetime(g.date) + pd.Timedelta(days=1)).dt.date.astype(str)
    m2 = g.assign(_d=nxt.values).merge(mp[["mp_date", "_h", "_a"] + cols], left_on=["_d", "_h", "_a"],
                                       right_on=["mp_date", "_h", "_a"], how="left")
    for c in cols:
        m1[c] = m1[c].fillna(m2[c])
    return m1.drop(columns=["mp_date", "_h", "_a"])
