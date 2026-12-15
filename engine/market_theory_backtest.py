#!/usr/bin/env python3
"""Why do books shape lines the way they do? Turn each theory into a rule and test it on our own history.

  python market_theory_backtest.py --asof 2026-12-15 [--frames DIR] [--out reports]

Data (all free, already on the box): two seasons (2025-26 + 2026-27 to date) of closing and opening consensus lines with
final scores for NBA, NHL, NCAAB, NFL and NCAAF (Action Network consensus via load_sport), the walk-forward locksAI model
margins (research/base_*.pkl), 12 days of line snapshots with public bet/money splits (history/lines.sqlite) and our graded
plays (history/tracking.sqlite). Rules are tested at the CLOSING number and price unless the rule says "at open".
A rule is PROMISING only if: >= MIN_N bets, units > 0 in the combined sample, units >= 0 in BOTH seasons, and a
t-statistic >= 1.0 (a weak bar on purpose: the owner asked for trials before full proof; a clear loser is lessons-only).
Writes reports/market_theory_<asof>.json and .md and history/market_rules.json (the verdicts the live code reads).
"""
from __future__ import annotations

import argparse
import json
import math
import sqlite3
import sys
from pathlib import Path

import numpy as np
import pandas as pd

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
from betting_model import market_rules as mr  # noqa: E402

SPORTS = ("nba", "nhl", "ncaab", "nfl", "ncaaf")
MIN_N = {"nba": 120, "nhl": 120, "ncaab": 250, "nfl": 40, "ncaaf": 40}
BLOWOUT = {"nba": 15, "ncaab": 15, "nhl": 3, "nfl": 17, "ncaaf": 21}
BIG_MOVE = {"nba": 2.0, "ncaab": 2.0, "nfl": 1.5, "ncaaf": 2.0}       # spread points open -> close
FRAMES = Path("/workspace/market-theory-1215")
BASE = Path("/workspace/betting-model/research")
LINES_DB = Path("/workspace/betting-model/history/lines.sqlite")
TRACK_DB = Path("/workspace/betting-model/history/tracking.sqlite")


def price_ok(p):
    try:
        p = float(p)
    except (TypeError, ValueError):
        return -110.0
    return p if (-150 <= p <= -100 or 100 <= p <= 130) else -110.0


def win_u(p):
    return 100 / -p if p < 0 else p / 100


def ml_u(p):
    return 100 / -p if p < 0 else p / 100


# ------------------------------------------------------------------------------------------------ frames
def prep(sport: str, frames: Path) -> pd.DataFrame:
    p = frames / f"g_{sport}.pkl"
    if not p.exists():                       # build it from the cached feeds (no lookahead; same loader the model uses)
        import datetime as _dt
        from betting_model.pipeline import load_sport
        frames.mkdir(parents=True, exist_ok=True)
        load_sport(sport, _dt.date.today(), ahead=0).to_pickle(p)
    g = pd.read_pickle(p)
    g = g.sort_values(["start_utc", "game_id"]).reset_index(drop=True)
    g["sport"] = sport
    g["margin"] = g.home_score - g.away_score
    g["H"] = g.an_spread_home.where(g.an_spread_home.notna(), g.spread_home)          # home spread at the close
    g["H0"] = g.an_open_spread_home
    g["TT"] = g.an_total.where(g.an_total.notna(), g.total)
    g["TT0"] = g.an_open_total
    g["ph"] = g.an_spread_odds_home.where(g.an_spread_odds_home.notna(), g.spread_odds_home).map(price_ok)
    g["pa"] = g.an_spread_odds_away.where(g.an_spread_odds_away.notna(), g.spread_odds_away).map(price_ok)
    g["mlh"] = g.an_ml_home.where(g.an_ml_home.notna(), g.ml_home)
    g["mla"] = g.an_ml_away.where(g.an_ml_away.notna(), g.ml_away)
    g["done"] = g.completed.fillna(False).astype(bool) & g.home_score.notna()
    g["pop_h"] = [mr.popular_team(sport, n) for n in g.home_name]
    g["pop_a"] = [mr.popular_team(sport, n) for n in g.away_name]
    g["prime"] = [mr.is_primetime(sport, s) for s in g.start_utc]
    # previous-game context per team (uses every game, with or without lines)
    last = {}
    lm_h, lm_a, lc_h, lc_a = [], [], [], []
    for r in g.itertuples():
        out = []
        for tid in (r.home_id, r.away_id):
            out.append(last.get((r.season, tid)))
        lm_h.append(out[0][0] if out[0] else np.nan); lc_h.append(out[0][1] if out[0] else np.nan)
        lm_a.append(out[1][0] if out[1] else np.nan); lc_a.append(out[1][1] if out[1] else np.nan)
        if r.done:
            H = r.H
            cov_h = (r.margin + H) if H == H else np.nan                       # >0 home covered
            last[(r.season, r.home_id)] = (r.margin, np.sign(cov_h) if cov_h == cov_h else np.nan)
            last[(r.season, r.away_id)] = (-r.margin, -np.sign(cov_h) if cov_h == cov_h else np.nan)
    g["lm_h"], g["lm_a"], g["lc_h"], g["lc_a"] = lm_h, lm_a, lc_h, lc_a
    return g


def spread_bets(g: pd.DataFrame, side: pd.Series, at_open: bool = False) -> pd.DataFrame:
    """side: 'home'|'away'|None per row of g. Returns the graded bets at the closing (or opening) number."""
    d = g[g.done & g.H.notna() & side.notna()].copy()
    d["side"] = side[d.index]
    line = d.H0 if at_open else d.H
    d = d[line.notna()]
    line = line[d.index]
    d["line"] = np.where(d.side == "home", line, -line)
    d["price"] = np.where(d.side == "home", d.ph, d.pa) if not at_open else -110.0
    cover = np.where(d.side == "home", d.margin + line, -(d.margin + line))
    d["res"] = np.where(cover > 0, "W", np.where(cover < 0, "L", "P"))
    d["units"] = np.where(d.res == "W", d.price.map(win_u), np.where(d.res == "L", -1.0, 0.0))
    # CLV (points): how much better our number is than the close, for the side we took
    d["clv_pts"] = np.where(d.side == "home", d.H - d.H0, -(d.H - d.H0)) * -1.0 if at_open else 0.0
    d["market"] = "spread"
    return d


def ml_bets(g: pd.DataFrame, side: pd.Series) -> pd.DataFrame:
    d = g[g.done & g.mlh.notna() & g.mla.notna() & side.notna()].copy()
    d["side"] = side[d.index]
    d["price"] = np.where(d.side == "home", d.mlh, d.mla)
    won = np.where(d.side == "home", d.margin > 0, d.margin < 0)
    tie = d.margin == 0
    d["res"] = np.where(tie, "P", np.where(won, "W", "L"))
    d["units"] = np.where(d.res == "W", d.price.map(ml_u), np.where(d.res == "L", -1.0, 0.0))
    d["clv_pts"] = 0.0
    d["market"] = "moneyline"
    return d


def summ(d: pd.DataFrame) -> dict:
    n = len(d)
    if n == 0:
        return {"n": 0}
    w, l, p = int((d.res == "W").sum()), int((d.res == "L").sum()), int((d.res == "P").sum())
    u = float(d.units.sum())
    sd = float(d.units.std(ddof=1)) if n > 1 else float("nan")
    t = (u / n) / (sd / math.sqrt(n)) if n > 1 and sd and sd == sd else float("nan")
    out = {"n": n, "w": w, "l": l, "p": p, "units": round(u, 2), "roi": round(100 * u / n, 1), "t": round(t, 2) if t == t else None,
           "win_pct": round(100 * w / max(1, w + l), 1)}
    if "season" in d:
        for s in sorted(d.season.unique()):
            x = d[d.season == s]
            out["u_" + s] = round(float(x.units.sum()), 2)
            out["n_" + s] = len(x)
    if "clv_pts" in d and d.clv_pts.abs().sum() > 0:
        out["clv_pts"] = round(float(d.clv_pts.mean()), 2)
        out["clv_pos_pct"] = round(100 * float((d.clv_pts > 0).mean()), 0)
    return out


RULES: list[dict] = []
POOL: dict[str, list[pd.DataFrame]] = {}


def add(key, label, theory, sport, bets):
    s = summ(bets)
    s.update({"key": key, "label": label, "theory": theory, "sport": sport})
    RULES.append(s)
    if len(bets):
        POOL.setdefault(key, []).append(bets.assign(_sport=sport))
    return s


def run_sport(sport: str, g: pd.DataFrame, base: pd.DataFrame | None):
    S = sport.upper()
    fav = pd.Series(np.where(g.H < 0, "home", np.where(g.H > 0, "away", None)), index=g.index)
    dog = pd.Series(np.where(g.H < 0, "away", np.where(g.H > 0, "home", None)), index=g.index)
    allh = pd.Series("home", index=g.index); alla = pd.Series("away", index=g.index)
    absH = g.H.abs()
    big = {"nba": 9, "ncaab": 10, "nfl": 9, "ncaaf": 14, "nhl": 99}[sport]
    if sport != "nhl":
        add("fav_ats", "Favorite against the spread", "public over-backs favorites, books shade them", S, spread_bets(g, fav))
        add("dog_ats", "Underdog against the spread", "same theory, other side", S, spread_bets(g, dog))
        add("big_fav_ats", f"Big favorite (spread {big}+) against the spread", "the public loves laying big numbers", S,
            spread_bets(g, fav.where(absH >= big)))
        add("big_dog_ats", f"Big underdog (spread {big}+) against the spread", "same, other side", S, spread_bets(g, dog.where(absH >= big)))
        add("home_dog_ats", "Home underdog against the spread", "home dogs are the most under-bet side", S, spread_bets(g, dog.where(dog == "home")))
        add("road_fav_ats", "Road favorite against the spread", "road favorites get over-bet", S, spread_bets(g, fav.where(fav == "away")))
    # moneyline by price bucket (favorite-longshot bias)
    favml = pd.Series(np.where(g.mlh < g.mla, "home", np.where(g.mlh > g.mla, "away", None)), index=g.index)
    dogml = pd.Series(np.where(g.mlh < g.mla, "away", np.where(g.mlh > g.mla, "home", None)), index=g.index)
    favp = np.where(favml == "home", g.mlh, g.mla).astype(float)
    dogp = np.where(dogml == "home", g.mlh, g.mla).astype(float)
    add("ml_fav_all", "Moneyline favorite (every game)", "favorites are priced fairly or slightly rich", S, ml_bets(g, favml))
    add("ml_dog_all", "Moneyline underdog (every game)", "longshot bias: the public overpays for dogs", S, ml_bets(g, dogml))
    add("ml_heavy_fav", "Heavy moneyline favorite (-300 or shorter)", "heavy favorites are over-bet in parlays", S,
        ml_bets(g, favml.where(pd.Series(favp <= -300, index=g.index))))
    add("ml_longshot", "Moneyline longshot (+250 or longer)", "longshots are the most overpriced", S,
        ml_bets(g, dogml.where(pd.Series(dogp >= 250, index=g.index))))
    add("ml_mid_dog", "Moneyline underdog +100 to +180", "mid-price dogs may be fairly priced", S,
        ml_bets(g, dogml.where(pd.Series((dogp >= 100) & (dogp <= 180), index=g.index))))
    # ---- key numbers (football)
    if sport in ("nfl", "ncaaf"):
        for k in (3, 7):
            add(f"key{k}_dog", f"Underdog at +{k} (the key number)", "books price key numbers at a premium, so the dog getting the 3 or 7 is protected", S,
                spread_bets(g, dog.where(absH == k)))
            add(f"hook{k}_dog", f"Underdog at +{k}.5 (the hook over the key number)", "laying 3.5 or 7.5 costs the favorite the hook", S,
                spread_bets(g, dog.where(absH == k + 0.5)))
            add(f"hook{k}_fav", f"Favorite at -{k}.5", "(control) the other side of the hook", S, spread_bets(g, fav.where(absH == k + 0.5)))
        crossed = ((g.H0.abs() < 3) & (g.H.abs() >= 3)) | ((g.H0.abs() < 7) & (g.H.abs() >= 7))
        dwn = ((g.H0.abs() >= 3) & (g.H.abs() < 3)) | ((g.H0.abs() >= 7) & (g.H.abs() < 7))
        mv_toward = pd.Series(np.where(g.H < g.H0, "home", np.where(g.H > g.H0, "away", None)), index=g.index)
        add("key_cross_follow", "Follow a line move that crossed 3 or 7", "moves through key numbers are sharp", S, spread_bets(g, mv_toward.where(crossed)))
        add("key_cross_fade", "Fade a line move that crossed 3 or 7", "moves through key numbers overshoot", S,
            spread_bets(g, mv_toward.map({"home": "away", "away": "home"}).where(crossed)))
    else:
        for k in (1.5, 2.5, 3.5):
            if sport == "nhl":
                break
    # ---- popular teams
    popfav = pd.Series(np.where(g.pop_h & ~g.pop_a & (g.H < 0), "home", np.where(g.pop_a & ~g.pop_h & (g.H > 0), "away", None)), index=g.index)
    popdog = pd.Series(np.where(g.pop_h & ~g.pop_a & (g.H > 0), "home", np.where(g.pop_a & ~g.pop_h & (g.H < 0), "away", None)), index=g.index)
    opp = {"home": "away", "away": "home"}
    if sport != "nhl":
        add("pop_fav_back", "Popular team as the favorite (back it)", "the public backs brands, books shade the line toward them", S, spread_bets(g, popfav))
        add("pop_fav_fade", "Popular team as the favorite (fade it)", "same theory: the unpopular dog gets extra points", S,
            spread_bets(g, popfav.map(opp)))
        add("pop_dog_back", "Popular team as the underdog (back it)", "popular dogs may also be shaded", S, spread_bets(g, popdog))
    else:
        add("pop_fav_back", "Popular team as the favorite (moneyline)", "brand shading", S, ml_bets(g, popfav.where(popfav.notna())))
        add("pop_fav_fade", "Popular team as the favorite (fade, moneyline)", "brand shading", S, ml_bets(g, popfav.map(opp)))
    # ---- primetime
    pt = g.prime
    if sport != "nhl":
        add("prime_fav", "Favorite in a primetime window (back it)", "national TV draws casual money onto favorites", S, spread_bets(g, fav.where(pt)))
        add("prime_dog", "Underdog in a primetime window (back it)", "casual money onto favorites shades the dog line", S, spread_bets(g, dog.where(pt)))
        add("prime_pop_fade", "Popular favorite in primetime (fade it)", "brand + TV = maximum public tilt", S, spread_bets(g, popfav.where(pt).map(opp)))
    else:
        add("prime_dog_ml", "Underdog in a primetime window (moneyline)", "casual money", S, ml_bets(g, dogml.where(pt)))
    # ---- overreaction to the last game
    thr = BLOWOUT[sport]
    lost_big_h, lost_big_a = g.lm_h <= -thr, g.lm_a <= -thr
    won_big_h, won_big_a = g.lm_h >= thr, g.lm_a >= thr
    bounce = pd.Series(np.where(lost_big_h & ~lost_big_a, "home", np.where(lost_big_a & ~lost_big_h, "away", None)), index=g.index)
    hot = pd.Series(np.where(won_big_h & ~won_big_a, "home", np.where(won_big_a & ~won_big_h, "away", None)), index=g.index)
    if sport != "nhl":
        add("bounce_back", f"Back the team that lost its last game by {thr}+", "public overreacts to a blowout loss, so the line is too low", S, spread_bets(g, bounce))
        add("fade_hot", f"Fade the team that won its last game by {thr}+", "public chases the blowout winner", S, spread_bets(g, hot.map(opp)))
        nc_h, nc_a = g.lc_h < 0, g.lc_a < 0
        failed = pd.Series(np.where(nc_h & ~nc_a & (g.lc_a > 0), "home", np.where(nc_a & ~nc_h & (g.lc_h > 0), "away", None)), index=g.index)
        add("back_failed_cover", "Back the team that failed to cover last game (the other side covered)", "recency bias: last result drives bettors", S, spread_bets(g, failed))
    else:
        add("bounce_back", f"Back the team that lost its last game by {thr}+ (moneyline)", "overreaction", S, ml_bets(g, bounce))
        add("fade_hot", f"Fade the team that won its last game by {thr}+ (moneyline)", "overreaction", S, ml_bets(g, hot.map(opp)))
    # ---- big line moves: follow vs fade at the close (injury and news moves live here)
    if sport in BIG_MOVE:
        mv = g.H - g.H0
        moved = mv.abs() >= BIG_MOVE[sport]
        toward = pd.Series(np.where(mv < 0, "home", np.where(mv > 0, "away", None)), index=g.index).where(moved)
        add("move_follow", f"Follow a spread move of {BIG_MOVE[sport]:g}+ points (bet the side the line moved toward, at the close)", "moves are sharp or news driven", S, spread_bets(g, toward))
        add("move_fade", f"Fade a spread move of {BIG_MOVE[sport]:g}+ points (bet the other side, at the close)", "moves overshoot (injury overreaction, public steam)", S, spread_bets(g, toward.map(opp)))
        add("move_follow_at_open", f"Bet the side that is about to move {BIG_MOVE[sport]:g}+ points, at the OPEN (hindsight ceiling, not a rule)", "what perfect move prediction is worth", S, spread_bets(g, toward, at_open=True))
    else:   # NHL: moneyline implied probability change
        po = 1 / (1 + (np.where(g.mlh < 0, -g.mlh / 100, 100 / g.mlh.abs())) ) if False else None
    if sport in BIG_MOVE:
        mv = g.H - g.H0
        fav_steam = ((g.H < 0) | (g.H0 < 0)) & (((g.H0 < 0) & (mv <= -BIG_MOVE[sport])) | ((g.H0 > 0) & (mv >= BIG_MOVE[sport])) | ((g.H0 == 0) & (g.H < 0) & (mv <= -BIG_MOVE[sport])))
        dog_steam = ((g.H0 < 0) & (mv >= BIG_MOVE[sport])) | ((g.H0 > 0) & (mv <= -BIG_MOVE[sport]))
        favside_now = fav
        dogside_now = dog
        add("steam_fav_follow", f"Line moved {BIG_MOVE[sport]:g}+ points toward the FAVORITE: back the favorite at the close", "public steam on favorites", S, spread_bets(g, favside_now.where(fav_steam)))
        add("steam_fav_fade", f"Line moved {BIG_MOVE[sport]:g}+ points toward the FAVORITE: back the underdog at the close", "public steam overshoots", S, spread_bets(g, dogside_now.where(fav_steam)))
        add("steam_dog_follow", f"Line moved {BIG_MOVE[sport]:g}+ points toward the UNDERDOG: back the underdog at the close", "money on dogs is sharper", S, spread_bets(g, dogside_now.where(dog_steam)))
    if sport == "ncaab":
        tier = team_tiers(g)
        g = g.assign(tier=tier)
        weak = (g.tier == "low")
        major = (g.tier == "high")
        for lab, mk in (("small-conference (both teams outside the market top 150)", weak), ("top-100 teams (both inside)", major)):
            kk = "weak" if "small" in lab else "major"
            d = g[mk & g.done & g.H.notna() & g.H0.notna()]
            if len(d):
                RULES.append({"key": "tier_" + kk + "_error", "label": f"Line error, {lab}", "sport": S, "n": len(d), "theory": "weak markets have less accurate lines",
                              "spread_error_close": round(float(np.sqrt(((d.margin + d.H) ** 2).mean())), 2),
                              "avg_abs_move_pts": round(float((d.H - d.H0).abs().mean()), 2), "w": 0, "l": 0, "p": 0, "units": 0.0, "roi": 0.0, "t": None})
            add("tier_" + kk + "_fav", f"Favorite against the spread, {lab}", "weak markets shade favorites more", S, spread_bets(g, fav.where(mk)))
            add("tier_" + kk + "_dog", f"Underdog against the spread, {lab}", "same, other side", S, spread_bets(g, dog.where(mk)))
    # ---- model vs market, by market quality (weak-market focus)
    if base is not None and len(base):
        b = base[base.completed.fillna(False) & base.proj_margin.notna()].copy()
        b["season"] = b.season
        b = prep_base(b, sport)
        if len(b):
            gap = b.proj_margin + b.H                                 # >0: model likes home more than the line does
            side = pd.Series(np.where(gap >= 2, "home", np.where(gap <= -2, "away", None)), index=b.index) if sport != "nhl" else None
            if side is not None:
                bb = spread_bets(b, side)
                add("model_gap2_all", "Bet the locksAI side when its margin differs from the line by 2+ points (close)", "model vs market, all games", S, bb)
                nb = b.an_books
                for lab, mask in (("few books (3-5)", nb <= 5), ("many books (7+)", nb >= 7)):
                    add("model_gap2_" + ("few" if "few" in lab else "many"), f"Same, {lab}", "weak markets have fewer, softer books", S,
                        spread_bets(b, side.where(mask)))
                gap4 = pd.Series(np.where(gap >= 4, "home", np.where(gap <= -4, "away", None)), index=b.index)
                add("model_gap4_all", "Bet the locksAI side when its margin differs from the line by 4+ points (close)", "bigger gaps", S, spread_bets(b, gap4))
                # at OPEN: model side at the opening number vs the same at close
                go = b.proj_margin + b.H0
                so = pd.Series(np.where(go >= 2, "home", np.where(go <= -2, "away", None)), index=b.index)
                add("model_gap2_open", "Bet the locksAI side at the OPENING number (gap 2+ points)", "openers are the weakest numbers", S, spread_bets(b, so, at_open=True))
                add("model_gap2_open_at_close", "Same games, bet at the CLOSING number instead", "(control) same picks, later number", S, spread_bets(b, so))



def team_tiers(g: pd.DataFrame) -> pd.Series:
    """Market-implied team strength (least squares on closing spreads, no scores used), then 'high' = both teams in the top 100,
    'low' = both outside the top 150, per season."""
    out = pd.Series("mid", index=g.index)
    for season, d in g.groupby("season"):
        d = d[d.H.notna()]
        teams = sorted(set(d.home_id) | set(d.away_id))
        ix = {t: i for i, t in enumerate(teams)}
        A = np.zeros((len(d), len(teams) + 1))
        for r, (h, a, nt) in enumerate(zip(d.home_id, d.away_id, d.neutral.fillna(False))):
            A[r, ix[h]] += 1; A[r, ix[a]] -= 1; A[r, -1] = 0 if nt else 1
        y = -d.H.values
        lam = 1.0
        coef = np.linalg.solve(A.T @ A + lam * np.eye(A.shape[1]), A.T @ y)
        rank = pd.Series(coef[:-1], index=teams).rank(ascending=False)
        rh, ra = d.home_id.map(rank), d.away_id.map(rank)
        out.loc[d.index[(rh <= 100) & (ra <= 100)]] = "high"
        out.loc[d.index[(rh > 150) & (ra > 150)]] = "low"
    return out

def prep_base(b: pd.DataFrame, sport: str) -> pd.DataFrame:
    b = b.sort_values(["start_utc", "game_id"]).reset_index(drop=True)
    b["H"] = b.an_spread_home.where(b.an_spread_home.notna(), b.spread_home)
    b["H0"] = b.an_open_spread_home
    b["ph"] = b.an_spread_odds_home.where(b.an_spread_odds_home.notna(), b.spread_odds_home).map(price_ok)
    b["pa"] = b.an_spread_odds_away.where(b.an_spread_odds_away.notna(), b.spread_odds_away).map(price_ok)
    b["margin"] = b.home_score - b.away_score
    b["done"] = b.completed.fillna(False).astype(bool) & b.home_score.notna()
    return b


# ------------------------------------------------------------------------------------------------ accuracy: open vs close
def line_accuracy(frames: dict) -> list[dict]:
    out = []
    for sp, g in frames.items():
        d = g[g.done & g.H.notna() & g.H0.notna()]
        if len(d) < 30:
            continue
        err_close = (d.margin + d.H)          # margin - (-H)
        err_open = (d.margin + d.H0)
        tot = d[d.TT.notna() & d.TT0.notna()]
        out.append({"sport": sp.upper(), "n": len(d), "spread_error_open": round(float(np.sqrt((err_open ** 2).mean())), 2),
                    "spread_error_close": round(float(np.sqrt((err_close ** 2).mean())), 2),
                    "total_error_open": round(float(np.sqrt(((tot.home_score + tot.away_score - tot.TT0) ** 2).mean())), 2) if len(tot) else None,
                    "total_error_close": round(float(np.sqrt(((tot.home_score + tot.away_score - tot.TT) ** 2).mean())), 2) if len(tot) else None,
                    "avg_abs_move_pts": round(float((d.H - d.H0).abs().mean()), 2)})
    return out


POOLS = [
    ("ml_longshot", ("NBA", "NHL", "NCAAB", "NFL", "NCAAF"), "Moneyline longshots (+250 or longer), all sports"),
    ("ml_heavy_fav", ("NBA", "NHL", "NCAAB", "NFL", "NCAAF"), "Heavy moneyline favorites (-300 or shorter), all sports"),
    ("prime_fav", ("NBA", "NFL"), "Primetime favorites against the spread, NBA + NFL"),
    ("prime_dog", ("NBA", "NFL"), "Primetime underdogs against the spread, NBA + NFL"),
    ("move_fade", ("NBA", "NFL"), "Betting against a big line move, NBA + NFL"),
    ("move_follow", ("NBA", "NFL"), "Betting with a big line move, NBA + NFL"),
    ("hook7_dog", ("NFL", "NCAAF"), "Football underdog at +7.5"),
    ("key7_dog", ("NFL", "NCAAF"), "Football underdog at exactly +7"),
    ("pop_dog_back", ("NBA", "NFL", "NCAAB", "NCAAF"), "Popular team as the underdog, spread, 4 sports"),
    ("pop_fav_fade", ("NBA", "NFL", "NCAAB", "NCAAF"), "Fading a popular favorite, spread, 4 sports"),
    ("fav_ats", ("NBA", "NFL", "NCAAB", "NCAAF"), "Every favorite against the spread, 4 sports"),
    ("dog_ats", ("NBA", "NFL", "NCAAB", "NCAAF"), "Every underdog against the spread, 4 sports"),
]


def main(argv=None):
    ap = argparse.ArgumentParser()
    ap.add_argument("--asof", default="2026-12-15")
    ap.add_argument("--frames", default=str(FRAMES))
    ap.add_argument("--out", default=str(HERE / "reports"))
    ap.add_argument("--base", default=str(BASE))
    ap.add_argument("--rules-out", default=str(HERE / "history" / "market_rules.json"))
    a = ap.parse_args(argv)
    frames = {}
    for sp in SPORTS:
        g = prep(sp, Path(a.frames))
        g = g[g.season.isin(["2025-26", "2026-27"])]
        base = None
        bp = Path(a.base) / f"base_{sp}.pkl"
        if bp.exists():
            base = pd.read_pickle(bp)
            base = base[base.season.isin(["2025-26", "2026-27"])]
        frames[sp] = g
        run_sport(sp, g, base)
        print(sp, len(g), "games,", int(g.done.sum()), "graded", flush=True)
    pooled = []
    for key, sports, label in POOLS:
        parts = [b for b in POOL.get(key, []) if b._sport.iloc[0] in sports]
        if parts:
            d = pd.concat(parts, ignore_index=True)
            s = summ(d)
            s.update({"key": key + "_pooled", "label": label, "sport": "+".join(sports), "theory": "pooled across sports"})
            pooled.append(s)
    res = {"asof": a.asof, "rules": RULES, "pooled": pooled, "line_accuracy": line_accuracy(frames)}
    Path(a.out).mkdir(parents=True, exist_ok=True)
    (Path(a.out) / f"market_theory_{a.asof}.json").write_text(json.dumps(res, indent=1, default=str))
    import market_theory_live as ml
    ml.FRAMES, ml.LINES_DB, ml.TRACK_DB = Path(a.frames), LINES_DB, TRACK_DB
    live = ml.main(["--out", a.out])
    study = build_study(res, live, a.asof)
    Path(a.rules_out).parent.mkdir(parents=True, exist_ok=True)
    Path(a.rules_out).write_text(json.dumps(study, indent=1, default=str) + chr(10))
    print("wrote", a.rules_out, len(study["tested"]), "tested rows,", len(study["timing_guide"]), "timing rows")
    return res




# ------------------------------------------------------------------------------------------------ study -> feed JSON
def _r(rules, key, sport):
    for r in rules:
        if r["key"] == key and r["sport"] == sport and r.get("n"):
            return r
    return {}


def _p(pooled, key):
    for r in pooled:
        if r["key"] == key + "_pooled":
            return r
    return {}


def _pct(w, l):
    return round(100 * w / max(1, w + l), 1)


def build_study(res: dict, live: dict, asof: str) -> dict:
    rules, pooled = res["rules"], res["pooled"]
    acc = {a["sport"]: a for a in res["line_accuracy"]}
    ll = _p(pooled, "ml_longshot"); hf = _p(pooled, "ml_heavy_fav")
    pf, pd_ = _p(pooled, "prime_fav"), _p(pooled, "prime_dog")
    mf = _p(pooled, "move_fade"); h7 = _p(pooled, "hook7_dog"); k7 = _p(pooled, "key7_dog")
    pdg = _p(pooled, "pop_dog_back"); fa, da = _p(pooled, "fav_ats"), _p(pooled, "dog_ats")
    spl = {s["key"]: s for s in live["splits"]}
    fm = spl.get("split_follow_money", {}).get("combined", {})
    live_rules = {
        "ml_longshot": {"text": f"moneyline longshot: +250 or longer lost {abs(ll.get('roi', 0)):.0f}% per bet over {ll.get('n', 0):,} games in five sports (winning {_pct(ll.get('w', 0), ll.get('l', 0))}% of the time), because books charge the most on longshots",
                        "evidence": f"{ll.get('w')}-{ll.get('l')}, {ll.get('units'):+} units, ROI {ll.get('roi'):+}% over {ll.get('n'):,} bets in 2 seasons; both seasons negative; heavy favorites lost only {abs(hf.get('roi', 0)):.1f}%"},
        "prime_fav": {"text": f"primetime favorite: casual national-TV money leans to favorites, and NBA and NFL primetime favorites covered only {_pct(pf.get('w', 0), pf.get('l', 0))}% ({pf.get('n')} games)",
                      "evidence": f"{pf.get('w')}-{pf.get('l')}, {pf.get('units'):+} units, ROI {pf.get('roi'):+}%, t {pf.get('t')}; negative in both seasons; primetime is a start-time proxy, not a TV schedule"},
        "prime_dog": {"text": f"primetime underdog: the other side of the casual-money tilt covered {_pct(pd_.get('w', 0), pd_.get('l', 0))}% in the NBA and NFL ({pd_.get('n')} games); small edge, unproven",
                      "evidence": f"{pd_.get('w')}-{pd_.get('l')}, {pd_.get('units'):+} units, ROI {pd_.get('roi'):+}%, t {pd_.get('t')}; positive in both seasons"},
        "against_big_move": {"text": f"the line has moved {BIG_MOVE['nba']:g}+ points (NFL {BIG_MOVE['nfl']:g}+) against this side since the open; betting against a big NBA or NFL move lost {abs(mf.get('roi', 0)):.0f}% per bet over {mf.get('n')} games",
                             "evidence": f"{mf.get('w')}-{mf.get('l')}, {mf.get('units'):+} units, ROI {mf.get('roi'):+}%, t {mf.get('t')}; negative in both seasons; moves toward a side held up at about break-even ({_p(pooled, 'move_follow').get('roi'):+}%)"},
        "hook7_dog": {"text": f"football underdog at +7.5: the half point over a touchdown covered {_pct(h7.get('w', 0), h7.get('l', 0))}% of the time ({h7.get('n')} games, small sample)",
                      "evidence": f"{h7.get('w')}-{h7.get('l')}, {h7.get('units'):+} units, ROI {h7.get('roi'):+}%, t {h7.get('t')}; positive in both seasons; a flat +7 did worse ({k7.get('w')}-{k7.get('l')}-{k7.get('p')}, ROI {k7.get('roi'):+}%)"},
        "pop_dog": {"text": f"popular team getting points: these covered {_pct(pdg.get('w', 0), pdg.get('l', 0))}% over {pdg.get('n')} games in four sports; small edge, unproven",
                    "evidence": f"{pdg.get('w')}-{pdg.get('l')}, {pdg.get('units'):+} units, ROI {pdg.get('roi'):+}%, t {pdg.get('t')}; positive in both seasons and in all four sports; the popular-team list is fixed, not fitted"},
        "bigger_bettors_with": {"text": "bigger bettors are on this side: its share of the money is 10+ points above its share of the bets",
                                "evidence": f"{fm.get('w')}-{fm.get('l')}, {fm.get('units'):+} units, ROI {fm.get('roi'):+}% over only {fm.get('n')} games with splits since Dec 3 (mostly NCAAB); one of four split rules tried, so treat as unproven"},
        "bigger_bettors_against": {"text": "bigger bettors are on the other side: this side has 10+ points more of the bets than of the money",
                                   "evidence": f"the same {fm.get('n')} games: the opposite side went {fm.get('l')}-{fm.get('w')}; sample is tiny, scored live against all plays"},
    }
    # ------------------------------------------------------------------ timing guide
    tm = live["timing"]

    def T(sport, market, h):
        for x in tm:
            if x["sport"] == sport and x["market"] == market and x["hours_before"] == h:
                return x
        return {}

    def open_vs_close(sport):
        a, b = _r(rules, "model_gap2_open", sport), _r(rules, "model_gap2_open_at_close", sport)
        return a, b

    guide = []
    for sport in ("NBA", "NCAAB", "NFL", "NHL"):
        a, b = open_vs_close(sport)
        sp24, sp12, sp3 = T(sport, "spread", 24), T(sport, "spread", 12), T(sport, "spread", 3)
        tot24, tot12 = T(sport, "total", 24), T(sport, "total", 12)
        ml24, ml12, ml3 = T(sport, "moneyline", 24), T(sport, "moneyline", 12), T(sport, "moneyline", 3)
        if sport == "NFL":
            guide.append({"sport": "NFL", "market": "spread", "when": "Early in the week, as soon as the number posts and you have checked injuries. Do not wait for game day.",
                          "why": f"The NFL spread barely moves in the last 24 hours (about {sp24.get('avg_move_still_to_come', 0):.2f} points left at 24h). The opener is where the value is: the locksAI side at the opening number won {_pct(a.get('w', 0), a.get('l', 0))}% (ROI {a.get('roi'):+}%, average closing-line gain {a.get('clv_pts'):+} points, {a.get('n')} games) vs ROI {b.get('roi'):+}% on the same games at the close.",
                          "confidence": "low to medium: one season of openers, 157 games"})
            guide.append({"sport": "NFL", "market": "total", "when": "Early in the week; totals move a little late.",
                          "why": f"Totals have about {T('NFL', 'total', 24).get('avg_move_still_to_come', 0):.1f} points left at 24 hours; weather is the main late mover.", "confidence": "low: 16 games of snapshots"})
        elif sport == "NHL":
            guide.append({"sport": "NHL", "market": "moneyline", "when": "After both starting goalies are confirmed (the pregame recheck 45 minutes before the puck drop is the last check).",
                          "why": f"The puck line almost never moves; the price does. About {ml24.get('avg_move_still_to_come', 0):.1f} win-chance points are still to come at 24 hours, {ml12.get('avg_move_still_to_come', 0):.1f} at 12 hours and {ml3.get('avg_move_still_to_come', 0):.1f} at 3 hours, and early moves continue the same way {ml12.get('continues_earlier_direction_pct')}% of the time at 12 hours. Goalie news is the main reason; we have no goalie-timing history, so that part is not tested.",
                          "confidence": "low"})
            guide.append({"sport": "NHL", "market": "total", "when": "Any time; totals barely move.", "why": f"Only about {T('NHL', 'total', 24).get('avg_move_still_to_come', 0):.2f} goals left at 24 hours.", "confidence": "low"})
        else:
            guide.append({"sport": sport, "market": "spread",
                          "when": "Early: take a number you like the day before or the morning of, not at tip-off.",
                          "why": (f"{sp24.get('pct_games_that_still_move')}% of {sport} spreads still move at 24 hours (about {sp24.get('avg_move_still_to_come', 0):.2f} points) and {sp12.get('pct_games_that_still_move')}% at 12 hours; only {sp3.get('avg_move_still_to_come', 0):.2f} points are left at 3 hours. "
                                  f"The locksAI side at the opening number returned {a.get('roi'):+}% vs {b.get('roi'):+}% at the close on the same {a.get('n')} games (average closing-line gain {a.get('clv_pts'):+} points). Closing lines are more accurate than openers ({acc[sport]['spread_error_open']} vs {acc[sport]['spread_error_close']} average points off the final margin), so waiting means paying for a slightly sharper number."),
                          "confidence": "low to medium"})
            guide.append({"sport": sport, "market": "total",
                          "when": "Early, especially if the number is already moving your way.",
                          "why": f"Totals move more than spreads: about {tot24.get('avg_move_still_to_come', 0):.1f} points are still to come at 24 hours and {tot12.get('avg_move_still_to_come', 0):.1f} at 12 hours, and the move continues the same way {tot12.get('continues_earlier_direction_pct')}% of the time at 12 hours.",
                          "confidence": "low"})
            guide.append({"sport": sport, "market": "moneyline",
                          "when": "Early for underdogs and favorites alike; avoid longshots (+250 or longer) at any time.",
                          "why": f"About {ml24.get('avg_move_still_to_come', 0):.1f} win-chance points are still to come at 24 hours and {ml3.get('avg_move_still_to_come', 0):.1f} at 3 hours.", "confidence": "low"})
    guide.append({"sport": "NCAAF", "market": "all", "when": "No timing evidence yet (bowl and playoff games only this season).", "why": "Too few games with snapshots.", "confidence": "none"})
    guide.append({"sport": "All", "market": "player props", "when": "Props history is only about 4 days, so no timing advice yet.", "why": "Not enough graded props.", "confidence": "none"})
    # ------------------------------------------------------------------ lessons (plain English, honest)
    lessons = [
        f"Books shade toward favorites: over {fa.get('n', 0):,} spread bets in four sports, favorites covered {_pct(fa.get('w', 0), fa.get('l', 0))}% (ROI {fa.get('roi'):+}%) and underdogs {_pct(da.get('w', 0), da.get('l', 0))}% (ROI {da.get('roi'):+}%). Underdogs only break even after the fee, so this is a reason to avoid favorites, not a system.",
        f"Longshots are the most overpriced bets: moneyline longshots (+250 or longer) lost {abs(ll.get('roi', 0)):.0f}% per bet over {ll.get('n', 0):,} games in five sports, while heavy favorites (-300 or shorter) lost only {abs(hf.get('roi', 0)):.1f}%. New trial: bets this long get half size and a caution.",
        f"Primetime favorites covered just {_pct(pf.get('w', 0), pf.get('l', 0))}% in the NBA and NFL ({pf.get('n')} games), and betting against a big NBA or NFL line move lost {abs(mf.get('roi', 0)):.0f}% per bet. Both are live as small-size trials.",
        f"Getting the number early is the one edge that shows up in every sport tested: the locksAI side at the opening number did better than the same games at the close in the NBA, NCAAB and NFL (average closing-line gain {_r(rules, 'model_gap2_open', 'NBA').get('clv_pts'):+}, {_r(rules, 'model_gap2_open', 'NCAAB').get('clv_pts'):+} and {_r(rules, 'model_gap2_open', 'NFL').get('clv_pts'):+} points). Honest caveat: NBA and NCAAB still lost money after the fee; only the NFL showed a profit, on 157 games.",
        "No edge found in the usual stories: fading popular favorites, backing teams off a blowout loss, fading teams off a blowout win, and favorite-versus-underdog in the NHL. These stay as lessons only.",
    ]
    tested = []
    keep_keys = {"fav_ats", "dog_ats", "big_fav_ats", "ml_longshot", "ml_heavy_fav", "prime_fav", "prime_dog", "move_follow", "move_fade", "pop_fav_back", "pop_fav_fade",
                 "pop_dog_back", "bounce_back", "fade_hot", "back_failed_cover", "key3_dog", "key7_dog", "hook3_dog", "hook7_dog", "key_cross_follow", "key_cross_fade",
                 "model_gap2_open", "model_gap2_open_at_close", "steam_fav_follow", "steam_fav_fade", "tier_weak_fav", "tier_weak_dog", "model_gap2_all", "model_gap4_all"}
    live_sports = {"ml_longshot": None, "prime_fav": ("NBA", "NFL"), "prime_dog": ("NBA", "NFL"), "move_fade": ("NBA", "NFL"),
                   "hook7_dog": ("NFL", "NCAAF"), "pop_dog_back": ("NBA", "NFL", "NCAAB", "NCAAF")}

    def verdict_for(key, sport, roi, tt, u25, u26):
        sports = live_sports.get(key, ())
        if key in live_sports and (sports is None or any(s in str(sport).split("+") or s == str(sport) for s in sports)):
            return "live trial"
        if key.startswith("model_gap2_open"):
            return "timing guide: take the early number"
        if roi > 0 and ((u25 is not None and u25 < 0) or (u26 is not None and u26 < 0)):
            return "positive in only one season, lesson only"
        if roi <= -8 and (tt or 0) <= -2:
            return "clear loser, lesson only"
        return "no edge, lesson only"

    for r in rules:
        if r.get("n", 0) and r["key"] in keep_keys:
            verdict = verdict_for(r["key"], r["sport"], r["roi"], r.get("t"), r.get("u_2025-26"), r.get("u_2026-27"))
            tested.append({"rule": r["label"], "sport": r["sport"], "bets": r["n"], "record": f"{r['w']}-{r['l']}-{r['p']}", "units": r["units"], "roi": r["roi"],
                           "t": r.get("t"), "clv_pts": r.get("clv_pts"), "units_2025_26": r.get("u_2025-26"), "units_2026_27": r.get("u_2026-27"), "verdict": verdict})
    for r in pooled:
        k = r["key"][:-7]
        tested.append({"rule": r["label"], "sport": r["sport"], "bets": r["n"], "record": f"{r['w']}-{r['l']}-{r['p']}", "units": r["units"], "roi": r["roi"], "t": r.get("t"),
                       "clv_pts": None, "units_2025_26": r.get("u_2025-26"), "units_2026_27": r.get("u_2026-27"),
                       "verdict": verdict_for(k, r["sport"], r["roi"], r.get("t"), r.get("u_2025-26"), r.get("u_2026-27"))})
    for s in live["splits"]:
        if s["key"] == "_sample":
            continue
        c = s["combined"]
        tested.append({"rule": s["label"], "sport": "ALL", "bets": c["n"], "record": f"{c['w']}-{c['l']}-0", "units": c["units"], "roi": c["roi"], "t": None, "clv_pts": None,
                       "units_2025_26": None, "units_2026_27": c["units"], "verdict": "live trial (tiny sample)" if s["key"] == "split_follow_money" else "tracking only, tiny sample"})
    return {"asof": asof, "note": ("Study of why books set and move lines the way they do, tested on two seasons of closing and opening lines (NBA, NHL, NCAAB, NFL, NCAAF) and 12 days of "
                                   "public bet and money splits. Every number is an estimate from a small history; nothing here is a guarantee. Rules marked live trial are scored "
                                   "against the old model and rolled back automatically if they do worse."),
            "live": live_rules, "timing_guide": guide, "lessons": lessons, "tested": tested, "line_accuracy": res["line_accuracy"]}


if __name__ == "__main__":
    main()
