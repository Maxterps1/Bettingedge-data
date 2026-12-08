"""Official NHL API (api-web.nhle.com): final scores, shots on goal and how the game ended (REG/OT/SO).
Used to cross-check ESPN results; on conflict the official league record wins."""
from __future__ import annotations

import datetime as dt
from concurrent.futures import ThreadPoolExecutor

import pandas as pd

from .fetch import get_json
from .moneypuck import TO_ESPN


def scores(dates: list[str], today: dt.date) -> pd.DataFrame:
    def one(d):
        age = None if dt.date.fromisoformat(d) < today - dt.timedelta(days=1) else 600
        return get_json(f"https://api-web.nhle.com/v1/score/{d}", "nhl_api", max_age_s=age, source="NHL official API")
    with ThreadPoolExecutor(4) as ex:
        payloads = list(ex.map(one, dates))
    rows = []
    for p in payloads:
        for g in (p or {}).get("games", []):
            if g.get("gameState") not in ("OFF", "FINAL"):
                continue
            h, a = g["homeTeam"], g["awayTeam"]
            rows.append({"nhl_game_id": g["id"], "nhl_date": g.get("gameDate"),
                         "home_abbr": TO_ESPN.get(h["abbrev"], h["abbrev"]),
                         "away_abbr": TO_ESPN.get(a["abbrev"], a["abbrev"]),
                         "nhl_home_score": h.get("score"), "nhl_away_score": a.get("score"),
                         "nhl_home_sog": h.get("sog"), "nhl_away_sog": a.get("sog"),
                         "nhl_last_period": (g.get("gameOutcome") or {}).get("lastPeriodType")})
    return pd.DataFrame(rows)
