"""NCAAB conference tiers (added 2026-12-15, weak-market focus #4).

Conference for every D1 team from BartTorvik's public super_sked JSON (the same free file data.py already caches; the
third column reads like "ACC vs. BE" / "D2 at SWAC"). Tiers: major = ACC, Big Ten, Big 12, SEC, Big East;
mid = American, A-10, Mountain West, WCC, MVC; low = every other conference.
A game's tier: "major" if either team is in a major conference, else "mid" if either is mid, else "low".
Books post sharper numbers on major games (more money, more attention); low/mid-major lines are softer.
"""
from __future__ import annotations

import re
from functools import lru_cache

from .data import _norm, espn_key

MAJOR = {"ACC", "B10", "B12", "SEC", "BE"}
MID = {"Amer", "A10", "MWC", "WCC", "MVC"}


@lru_cache(maxsize=4)
def conference_map(season_year: int = 2027) -> dict:
    from .fetch import get_json
    j = get_json(f"https://barttorvik.com/{season_year}_super_sked.json", "barttorvik", max_age_s=24 * 3600,
                 source="BartTorvik super_sked") or []
    out = {}
    for r in j:
        try:
            m = re.match(r"(\S+) (?:at|vs\.) (\S+)", str(r[2]))
            if not m:
                continue
            a, h = m.group(1), m.group(2)
            if a != "D2":
                out[_norm(r[8])] = a
            if h != "D2":
                out[_norm(r[14])] = h
        except (IndexError, TypeError):
            continue
    return out


_SHARED_CONFERENCES: dict = {}


def use_shared_conferences(data: dict) -> None:
    _SHARED_CONFERENCES.clear()
    _SHARED_CONFERENCES.update(data or {})


def tier_of_conf(conf: str | None) -> str | None:
    if not conf:
        return None
    return "major" if conf in MAJOR else "mid" if conf in MID else "low"


def team_conf(name: str, season_year: int = 2027) -> str | None:
    cm = conference_map(season_year) or _SHARED_CONFERENCES
    k = espn_key(str(name))
    if k in cm:
        return cm[k]
    k2 = _norm(str(name))
    if k2 in cm:
        return cm[k2]
    # "Duke Blue Devils" style display names: try dropping trailing words
    parts = k2.split()
    for n in range(len(parts) - 1, 0, -1):
        kk = espn_key(" ".join(parts[:n]))
        if kk in cm:
            return cm[kk]
    return None


def game_tier(home: str, away: str, season_year: int = 2027) -> str | None:
    tiers = {tier_of_conf(team_conf(home, season_year)), tier_of_conf(team_conf(away, season_year))} - {None}
    if not tiers:
        return None
    return "major" if "major" in tiers else "mid" if "mid" in tiers else "low"
