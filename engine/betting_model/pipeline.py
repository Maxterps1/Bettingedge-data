"""Glue: load every game for a sport across the configured seasons and attach all data sources.

Sources joined here (see README "Data sources"):
  ESPN scoreboard (schedule/results, live DraftKings line), ESPN game summary (DraftKings closing line),
  Action Network (multi-book lines, consensus, open, best price), BartTorvik T-Rank (NCAAB predictions),
  MoneyPuck (NHL expected goals), NHL official API (NHL result cross-check).
"""
from __future__ import annotations

import datetime as dt
import logging

import numpy as np
import pandas as pd

from . import actionnetwork as an
from .config import SPORTS
from .data import attach_trank, d1_team_ids, fetch_games, fetch_historical_lines, trank_predictions
from .odds import no_vig

log = logging.getLogger("pipeline")
LINE_SEASONS = ("2025-26", "2026-27")  # seasons we pull lines for (backtest + live)
DK_COLS = ["spread_home", "spread_odds_home", "spread_odds_away", "total", "over_odds", "under_odds",
           "ml_home", "ml_away"]


def _nv(a, b):
    try:
        if pd.isna(a) or pd.isna(b) or abs(a) < 100 or abs(b) < 100:
            return np.nan
        return no_vig(a, b)[0]
    except Exception:
        return np.nan


def resolve_market(g: pd.DataFrame, min_books: int = 3) -> pd.DataFrame:
    """Pick the market numbers each game is evaluated against.

    Rule: use the Action Network multi-book consensus when at least `min_books` real books are quoted;
    otherwise fall back to ESPN's DraftKings line. Fair probabilities are medians of per-book no-vig
    probabilities; EV is priced at the best available price (and also at the median price)."""
    g = g.copy()
    for c in ["an_books", "an_spread_home", "an_spread_odds_home", "an_spread_odds_away", "an_ml_home", "an_ml_away",
              "an_total", "an_over_odds", "an_under_odds", "an_spread_p_home", "an_ml_p_home", "an_over_p"] + \
             [f"dk_{c}" for c in DK_COLS]:
        if c not in g:
            g[c] = np.nan
    use_an = g["an_books"].fillna(0) >= min_books
    g["market_source"] = np.where(use_an, "consensus of " + g["an_books"].fillna(0).astype(int).astype(str)
                                  + " books (Action Network)", "ESPN DraftKings")
    g.loc[~use_an & g["dk_spread_home"].isna() & g["dk_ml_home"].isna(), "market_source"] = "none"
    pairs = {"spread_home": "an_spread_home", "spread_odds_home": "an_spread_odds_home",
             "spread_odds_away": "an_spread_odds_away", "ml_home": "an_ml_home", "ml_away": "an_ml_away",
             "total": "an_total", "over_odds": "an_over_odds", "under_odds": "an_under_odds"}
    for col, anc in pairs.items():
        dkv = g[f"dk_{col}"]
        anv = g[anc]
        g[col] = np.where(use_an & anv.notna(), anv, dkv)
    # fair probabilities
    dk_sp = [_nv(a, b) for a, b in zip(g.dk_spread_odds_home, g.dk_spread_odds_away)]
    dk_ml = [_nv(a, b) for a, b in zip(g.dk_ml_home, g.dk_ml_away)]
    dk_ov = [_nv(a, b) for a, b in zip(g.dk_over_odds, g.dk_under_odds)]
    same_sp = use_an & (g["an_spread_home"] == g["spread_home"])
    same_tot = use_an & (g["an_total"] == g["total"])
    g["p_spread_home_mkt"] = np.where(same_sp & g["an_spread_p_home"].notna(), g["an_spread_p_home"], dk_sp)
    g["p_ml_home_mkt"] = np.where(use_an & g["an_ml_p_home"].notna(), g["an_ml_p_home"], dk_ml)
    g["p_over_mkt"] = np.where(same_tot & g["an_over_p"].notna(), g["an_over_p"], dk_ov)
    for side in ("spread_home", "spread_away", "ml_home", "ml_away", "over", "under"):
        bo, bb = f"best_{side}_odds", f"best_{side}_book"
        fallback = {"spread_home": "spread_odds_home", "spread_away": "spread_odds_away", "ml_home": "ml_home",
                    "ml_away": "ml_away", "over": "over_odds", "under": "under_odds"}[side]
        if bo not in g:
            g[bo], g[bb] = np.nan, None
        g[bo] = np.where(use_an & g[bo].notna(), g[bo], g[fallback])
        g[bb] = np.where(use_an & g[bb].notna(), g[bb], "DraftKings (ESPN)")
    return g


def load_sport(sport: str, today: dt.date, with_lines: bool = True, with_extras: bool = True,
               ahead: int = 1) -> pd.DataFrame:
    """ahead = how many days past `today` to load the schedule (football week feed uses 7)."""
    cfg = SPORTS[sport]
    frames = []
    for season, (s, e) in cfg.seasons.items():
        g = fetch_games(sport, s, e, today=today, ahead=ahead)
        if not g.empty:
            frames.append(g.assign(season=season))
    games = pd.concat(frames, ignore_index=True) if frames else pd.DataFrame()
    if games.empty:
        return games
    if sport in ("nba", "nhl", "nfl"):
        # drop exhibition / all-star / international events (NFL: Pro Bowl): keep teams with a real season of games
        cnt = pd.concat([games[["season", "home_id"]].rename(columns={"home_id": "t"}),
                         games[["season", "away_id"]].rename(columns={"away_id": "t"})]).value_counts()
        ok = {(s_, t) for (s_, t), n in cnt.items() if n >= cfg.extra.get("min_team_games", 20)}
        keep = [((s_, h) in ok) and ((s_, a) in ok) for s_, h, a in zip(games.season, games.home_id, games.away_id)]
        keep = [k or (s_ == max(cfg.seasons)) for k, s_ in zip(keep, games.season)]  # current season: keep all
        games = games[keep].reset_index(drop=True)
    if sport == "ncaab":
        d1 = d1_team_ids()
        if d1:
            games = games[games.home_id.isin(d1) & games.away_id.isin(d1)].reset_index(drop=True)
    # ESPN line columns -> dk_* (scoreboard: live DK line; summary: DK line after the game = closing)
    for c in DK_COLS:
        games[f"dk_{c}"] = games[c] if c in games else np.nan
    if with_lines:
        hist_seasons = LINE_SEASONS if sport != "ncaab" else ("2026-27",)
        need = games[games.completed & games.season.isin(hist_seasons)]
        L = fetch_historical_lines(sport, list(need.game_id))
        if not L.empty:
            L = L[L.ok == 1].set_index("game_id")
            for c in DK_COLS:
                v = games.game_id.map(L[c]) if c in L else np.nan
                games[f"dk_{c}"] = np.where(games.completed & pd.notna(v), v, games[f"dk_{c}"])
        parts = []
        for season in LINE_SEASONS:
            s, e = cfg.seasons[season]
            lines = an.fetch_lines(sport, s, e, today)
            sub = games[games.season == season]
            m = an.match_games(sub, lines)
            parts.append(an.summarise(lines, m))
        summ = pd.concat([p for p in parts if not p.empty], ignore_index=True) if any(not p.empty for p in parts) else pd.DataFrame()
        if not summ.empty:
            games = games.merge(summ, on="game_id", how="left")
    else:
        games["an_books"] = 0
    games = resolve_market(games)
    if with_extras and sport == "ncaab":
        tr = pd.concat([trank_predictions(y) for y in (2025, 2026, 2027)], ignore_index=True)
        games = attach_trank(games, tr)
        # one column usable without lookahead: the pre-game snapshot for finished games, the current
        # prediction for games not yet played
        games["trank_margin_home"] = np.where(games.completed, games["trank_pregame_margin_home"],
                                              games["trank_margin_home"])
        try:  # ESPN BPI + Haslametrics (+ NCAA NET) backup when BartTorvik is down and its saved copy is stale
            from .ncaab_backup import apply_backup
            games = apply_backup(games, today.isoformat())
        except Exception as e:
            log.warning("NCAAB backup ratings skipped: %r", e)
    if with_extras and sport == "nba":
        try:  # stats.nba.com point-in-time pace / efficiency (blank when the source is down)
            from .nba_stats import features_for
            games = games.merge(features_for(games), on="game_id", how="left")
        except Exception as e:  # never break the daily run on this optional source
            log.warning("stats.nba.com features skipped: %r", e)
    if with_extras and sport == "nhl":
        from .moneypuck import attach, team_games
        games = attach(games, team_games(2024))
    return games


# One load per daily run, shared by the daily run and its child processes.
from .run_cache import shared as _shared_run
load_sport = _shared_run(load_sport)
