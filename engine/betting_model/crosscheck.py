"""Cross-source validation: do independent sources agree on results, lines and ratings?

Conflict resolution (also in README):
  * Results: ESPN is primary. For NHL, the official league API is authoritative; mismatches are counted and
    the official score is used. For NCAAB, BartTorvik's recorded final is a second opinion (report only).
  * Lines: multi-book consensus (Action Network, >= 3 books) beats any single feed; ESPN DraftKings is the
    fallback. ESPN-DK vs Action-Network-DK disagreements flag a stale feed.
  * Ratings: our ratings, BartTorvik T-Rank and ESPN BPI are compared game by game; when the external
    systems side with the market against our model, the play is down-graded.
"""
from __future__ import annotations

import datetime as dt

import numpy as np
import pandas as pd

from .nhl_official import scores as nhl_scores


def lines_report(g: pd.DataFrame) -> dict:
    out = {}
    c = g[g.completed] if "completed" in g else g
    both = c.dropna(subset=["dk_spread_home", "an_dk_spread_home"]) if "an_dk_spread_home" in c else c.iloc[0:0]
    if len(both):
        d = (both.dk_spread_home - both.an_dk_spread_home).abs()
        out["espn_dk_vs_an_dk_spread"] = {"games": int(len(both)), "identical": round(float((d == 0).mean()), 3),
                                          "within_0.5": round(float((d <= 0.5).mean()), 3), "mean_abs_diff": round(float(d.mean()), 3)}
    both = c.dropna(subset=["dk_spread_home", "an_spread_home"]) if "an_spread_home" in c else c.iloc[0:0]
    if len(both):
        d = (both.dk_spread_home - both.an_spread_home).abs()
        out["espn_dk_vs_consensus_spread"] = {"games": int(len(both)), "identical": round(float((d == 0).mean()), 3),
                                              "within_1": round(float((d <= 1).mean()), 3), "mean_abs_diff": round(float(d.mean()), 3)}
    both = c.dropna(subset=["dk_total", "an_total"]) if "an_total" in c else c.iloc[0:0]
    if len(both):
        d = (both.dk_total - both.an_total).abs()
        out["espn_dk_vs_consensus_total"] = {"games": int(len(both)), "identical": round(float((d == 0).mean()), 3),
                                             "within_1": round(float((d <= 1).mean()), 3), "mean_abs_diff": round(float(d.mean()), 3)}
    if "an_spread_range" in c:
        out["books_disagree_on_spread_share"] = round(float((c.an_spread_range.dropna() > 0).mean()), 3)
        out["avg_books_quoted"] = round(float(c.an_books.dropna().mean()), 2)
    return out


def nhl_results_report(g: pd.DataFrame, today: dt.date) -> tuple[dict, pd.DataFrame]:
    c = g[g.completed].copy()
    dates = sorted(set(c.date) | {(dt.date.fromisoformat(d) + dt.timedelta(days=1)).isoformat() for d in c.date})
    off = nhl_scores(dates, today)
    if off.empty:
        return {"error": "NHL API unavailable"}, g
    off["home_abbr"] = off.home_abbr.replace({"UTAH": "UTA"})
    c["_h"], c["_a"] = c.home_abbr.replace({"UTAH": "UTA"}), c.away_abbr.replace({"UTAH": "UTA"})
    m = c.merge(off, left_on=["_h", "_a"], right_on=["home_abbr", "away_abbr"], suffixes=("", "_off"))
    m = m[(pd.to_datetime(m.nhl_date) - pd.to_datetime(m.date)).dt.days.between(0, 1)]
    m = m.drop_duplicates("game_id")
    mism = m[(m.home_score != m.nhl_home_score) | (m.away_score != m.nhl_away_score)]
    so_mis = m[(m.shootout.astype(bool)) != (m.nhl_last_period == "SO")]
    rep = {"games_compared": int(len(m)), "unmatched": int(len(c) - len(m)), "score_mismatches": int(len(mism)),
           "shootout_flag_mismatches": int(len(so_mis))}
    # resolution: official score wins
    fix = mism.set_index("game_id")[["nhl_home_score", "nhl_away_score"]]
    g = g.copy()
    sel = g.game_id.isin(fix.index)
    g.loc[sel, "home_score"] = g.loc[sel, "game_id"].map(fix.nhl_home_score)
    g.loc[sel, "away_score"] = g.loc[sel, "game_id"].map(fix.nhl_away_score)
    if "mp_home_goals" in g:
        mp = g[g.completed & g.mp_home_goals.notna()]
        mis = (mp.mp_home_goals != mp.home_score) | (mp.mp_away_goals != mp.away_score)
        so_explained = mis & mp.shootout.astype(bool) & ((mp.home_score + mp.away_score - mp.mp_home_goals - mp.mp_away_goals) == 1)
        rep["moneypuck_goal_mismatches"] = int(mis.sum())
        rep["moneypuck_mismatches_explained_by_shootout_convention"] = int(so_explained.sum())
        rep["moneypuck_games_compared"] = int(len(mp))
    return rep, g


def ncaab_results_report(g: pd.DataFrame) -> dict:
    c = g[g.completed & g.get("trank_w_pts", pd.Series(np.nan, index=g.index)).notna()]
    if c.empty:
        return {"games_compared": 0}
    hi = c[["home_score", "away_score"]].max(axis=1)
    lo = c[["home_score", "away_score"]].min(axis=1)
    ok = (hi == c.trank_w_pts) & (lo == c.trank_l_pts)
    return {"games_compared": int(len(c)), "score_agreement": round(float(ok.mean()), 4), "mismatches": int((~ok).sum())}


def ratings_report(today_games: pd.DataFrame) -> dict:
    """Agreement between our margin, T-Rank, ESPN BPI and the market on today's games."""
    t = today_games
    out = {"games": int(len(t))}
    cols = {"model": "proj_margin", "market": "mkt_margin", "trank": "trank_margin_home", "bpi_winprob": "bpi_home_win"}
    have = {k: v for k, v in cols.items() if v in t and t[v].notna().sum() >= 3}
    if len(have) >= 2:
        df = t[[v for v in have.values()]].apply(pd.to_numeric, errors="coerce")
        df.columns = list(have)
        out["correlations"] = df.corr().round(3).to_dict()
        if "trank" in have and "market" in have:
            out["mean_abs_diff_trank_vs_market"] = round(float((df.trank - df.market).abs().mean()), 2)
        if "model" in have and "market" in have:
            out["mean_abs_diff_model_vs_market"] = round(float((df.model - df.market).abs().mean()), 2)
    return out
