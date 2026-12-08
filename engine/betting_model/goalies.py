"""NHL projected starting goalies (Daily Faceoff public page) + season goalie stats (ESPN game summary).

Adjustment (live only, not backtestable because historical projected starters are not available):
  team ratings already reflect the goaltending a team has used so far, so we adjust only for how the
  projected starter differs from the team's games-weighted average goalie:
      delta_goals_against = (team_avg_sv_reg - starter_sv_reg) * shots_against_per_game
  where save percentages are regressed toward the league average with a prior of `prior_shots` shots.
  Applied only when Daily Faceoff marks the starter Confirmed or Likely. inputs/goalies.csv overrides it.
"""
from __future__ import annotations

import json
import logging
import re

import pandas as pd
import requests

from .fetch import FAILURES, SUCCESSES, UA, get_json

log = logging.getLogger("goalies")
LEAGUE_SV, SHOTS_PER_GAME, PRIOR_SHOTS = 0.900, 28.0, 1500.0


def daily_faceoff(date: str) -> pd.DataFrame:
    url = f"https://www.dailyfaceoff.com/starting-goalies/{date}"
    try:
        r = requests.get(url, headers=UA, timeout=20)
        m = re.search(r'<script id="__NEXT_DATA__" type="application/json">(.*?)</script>', r.text, re.S)
        if r.status_code != 200 or not m:
            raise ValueError(f"HTTP {r.status_code}, data block {'found' if m else 'missing'}")
        data = json.loads(m.group(1))["props"]["pageProps"]["data"]
        SUCCESSES["Daily Faceoff starting goalies"] = 1
    except Exception as e:
        FAILURES.append({"source": "Daily Faceoff starting goalies", "url": url, "error": repr(e)})
        return pd.DataFrame()
    rows = []
    for g in data:
        for side in ("home", "away"):
            rows.append({"team_abbr": g.get(f"{side}TeamAbbreviation"), "team": g.get(f"{side}TeamName"),
                         "goalie": g.get(f"{side}GoalieName"), "status": g.get(f"{side}NewsStrengthName") or "Unconfirmed",
                         "dfo_sv": pd.to_numeric(g.get(f"{side}GoalieSavePercentage"), errors="coerce"),
                         "note": (g.get(f"{side}NewsDetails") or "").strip()})
    return pd.DataFrame(rows)


def espn_goalie_stats(game_id: str) -> dict[str, list[dict]]:
    j = get_json(f"https://site.api.espn.com/apis/site/v2/sports/hockey/nhl/summary?event={game_id}",
                 "espn_nhl_summary", max_age_s=3600, source="ESPN NHL game summary (goalies)")
    out = {}
    for side in ("homeTeam", "awayTeam"):
        lst = []
        for a in ((j or {}).get("goalies") or {}).get(side, {}).get("athletes", []):
            st = {s["name"]: s.get("displayValue") for s in a.get("statistics", [])}
            lst.append({"name": a.get("displayName"), "gp": pd.to_numeric(st.get("games"), errors="coerce"),
                        "sv": pd.to_numeric(st.get("savePct"), errors="coerce")})
        out[side.replace("Team", "")] = lst
    return out


def _reg(sv, gp):
    shots = (gp or 0) * SHOTS_PER_GAME
    if pd.isna(sv):
        return LEAGUE_SV
    return (sv * shots + LEAGUE_SV * PRIOR_SHOTS) / (shots + PRIOR_SHOTS)


def _same(a: str, b: str) -> bool:
    a, b = (a or "").lower(), (b or "").lower()
    return bool(a) and bool(b) and (a == b or a.split()[-1] == b.split()[-1])


def goalie_adjustments(games: pd.DataFrame, date: str) -> pd.DataFrame:
    """Per game: projected goalies, status, and goals-against deltas (positive = more goals allowed)."""
    dfo = daily_faceoff(date)
    rows = []
    for g in games.itertuples(index=False):
        st = espn_goalie_stats(g.game_id)
        rec = {"game_id": g.game_id}
        for side in ("home", "away"):
            abbr = getattr(g, f"{side}_abbr")
            name = getattr(g, f"{side}_name")
            d = dfo[(dfo.team == name) | (dfo.team_abbr == abbr)] if not dfo.empty else dfo
            roster = [x for x in st.get(side, []) if pd.notna(x["gp"]) and x["gp"] > 0]
            tot_gp = sum(x["gp"] for x in roster)
            team_avg = (sum(_reg(x["sv"], x["gp"]) * x["gp"] for x in roster) / tot_gp) if tot_gp else LEAGUE_SV
            if d is None or d.empty:
                rec[f"{side}_goalie"], rec[f"{side}_goalie_status"], rec[f"{side}_ga_delta"] = None, "unknown", 0.0
                continue
            r = d.iloc[0]
            match = next((x for x in roster if _same(x["name"], r.goalie)), None)
            starter = _reg(match["sv"], match["gp"]) if match else _reg(r.dfo_sv, 5)
            delta = (team_avg - starter) * SHOTS_PER_GAME
            use = str(r.status) in ("Confirmed", "Likely")
            rec[f"{side}_goalie"] = r.goalie
            rec[f"{side}_goalie_status"] = r.status
            rec[f"{side}_ga_delta"] = round(delta, 3) if use else 0.0
            rec[f"{side}_ga_delta_if_starts"] = round(delta, 3)
        rows.append(rec)
    return pd.DataFrame(rows)
