"""Projection layer: ratings -> projected score -> probabilities.

Per sport:
  NBA   : points ridge ratings (prior = last season regressed).
  NCAAB : points ridge ratings, blended with BartTorvik T-Rank's game prediction (weight tuned in backtest).
  NHL   : goals ridge ratings blended with MoneyPuck expected-goals (xG) ratings (weight tuned), then a
          Poisson model with OT/shootout and an empty-net adjustment for puck lines.
"""
from __future__ import annotations

import datetime as dt
import json
import logging

import numpy as np
import pandas as pd

from .config import INPUTS, ROOT, SPORTS
from .probability import HockeyGame, normal_win_prob
from .ratings import RidgeRatings, add_rest, season_prior

log = logging.getLogger("model")
PARAMS_FILE = ROOT / "calibration.json"


def load_params(sport: str) -> dict:
    """Tuned hyper-parameters and calibrated probability scales written by backtest.py,
    falling back to config defaults."""
    cfg = SPORTS[sport]
    p = {"margin_sigma": cfg.margin_sigma, "total_sigma": cfg.total_sigma, "en_shift": 0.12, "total_bias": 0.0,
         "half_life": cfg.half_life_days, "ridge": cfg.ridge, "carryover": cfg.extra.get("carryover", 0.6),
         "trank_weight": cfg.extra.get("trank_weight", 0.5), "goal_weight": cfg.extra.get("goal_weight", 0.5)}
    if PARAMS_FILE.exists():
        p.update(json.loads(PARAMS_FILE.read_text()).get(sport, {}))
    sb = PARAMS_FILE.parent / "calibration_nba_stats.json"   # written by nba_stats_backtest.py (NBA only)
    if sport == "nba" and sb.exists():
        d = json.loads(sb.read_text()).get("margin", {})
        if d.get("adopted"):
            p["stats_blend"] = {"weight": float(d["weight"]), "offset": float(d["offset"])}
    return p


def season_of(sport: str, date: str) -> str | None:
    for label, (s, e) in SPORTS[sport].seasons.items():
        if s <= date <= e:
            return label
    return None


def previous_season(sport: str, season: str) -> str | None:
    labels = list(SPORTS[sport].seasons)
    i = labels.index(season)
    return labels[i - 1] if i > 0 else None


def _match_team(row, team: str, side: str) -> bool:
    t = str(team).strip().lower()
    return t in {str(row[f"{side}_abbr"]).lower(), str(row[f"{side}_name"]).lower(), str(row[side]).lower()}


def load_adjustments(sport: str, date: str) -> pd.DataFrame:
    """inputs/adjustments.csv: date,sport,team,points_adj,note  (points_adj > 0 helps that team;
    for NHL use goals). Typical: star NBA player out = -2 to -6 pts; NHL backup goalie = -0.2 goals."""
    f = INPUTS / "adjustments.csv"
    if not f.exists():
        return pd.DataFrame(columns=["date", "sport", "team", "points_adj", "note"])
    a = pd.read_csv(f, comment="#", skipinitialspace=True)
    return a[(a["sport"].str.lower() == sport) & (a["date"].astype(str) == date)]


def load_goalies(date: str) -> pd.DataFrame:
    """inputs/goalies.csv: date,team,status,ga_adj  status = starter|backup; ga_adj overrides the default
    extra goals-against for a backup (config: 0.20)."""
    f = INPUTS / "goalies.csv"
    if not f.exists():
        return pd.DataFrame(columns=["date", "team", "status", "ga_adj"])
    g = pd.read_csv(f, comment="#", skipinitialspace=True)
    return g[g["date"].astype(str) == date]


def _ratings(sport, games, season, asof, prm, home_col="home_score", away_col="away_score"):
    cfg = SPORTS[sport]
    prev = previous_season(sport, season)
    cap = prm.get("margin_cap") if home_col == "home_score" else None   # football blowout cap (tuned)
    prior = season_prior(cfg, games, prev, prm["carryover"], home_col, away_col, prm["ridge"], cap) if prev else {}
    return RidgeRatings(cfg, cfg.seasons[season][0], prior, home_col, away_col,
                        half_life=prm["half_life"], ridge=prm["ridge"], margin_cap=cap).fit(games, asof)


def project(sport: str, games: pd.DataFrame, target_date: str, use_inputs: bool = True,
            prm: dict | None = None, rested: bool = False) -> pd.DataFrame:
    """Fit ratings on games before target_date and project that date's games (no lookahead).
    `games` must hold every game of the relevant seasons (completed and scheduled)."""
    prm = prm or load_params(sport)
    comp = components(sport, games, target_date, prm, rested)
    if comp.empty:
        return comp
    if use_inputs:
        comp = apply_inputs(sport, comp, target_date)
    return finalize(sport, comp, prm)


def components(sport: str, games: pd.DataFrame, target_date: str, prm: dict, rested: bool = False) -> pd.DataFrame:
    """Raw model components for one date: score-based ratings (ridge_home/away) and, for NHL, xG ratings."""
    if not rested:
        games = add_rest(games)
    asof = dt.date.fromisoformat(target_date)
    season = season_of(sport, target_date)
    tgt = games[games["date"] == target_date].copy()
    if tgt.empty or season is None:
        return tgt.iloc[0:0]
    pr = _ratings(sport, games, season, asof, prm).predict(tgt)
    tgt = tgt.merge(pr.rename(columns={"proj_home": "ridge_home", "proj_away": "ridge_away"})
                    [["game_id", "ridge_home", "ridge_away", "gp_home", "gp_away"]], on="game_id")
    if sport == "nhl" and "home_xg" in games and games["home_xg"].notna().any():
        xp = _ratings(sport, games, season, asof, prm, "home_xg", "away_xg").predict(tgt)
        tgt = tgt.merge(xp.rename(columns={"proj_home": "xg_home", "proj_away": "xg_away"})
                        [["game_id", "xg_home", "xg_away"]], on="game_id")
    tgt["adj_home"], tgt["adj_notes"] = 0.0, ""
    return tgt


def apply_inputs(sport: str, tgt: pd.DataFrame, target_date: str) -> pd.DataFrame:
    """Manual injury / goalie adjustments from inputs/*.csv (positive = helps that team)."""
    cfg = SPORTS[sport]
    tgt = tgt.copy()
    for _, a in load_adjustments(sport, target_date).iterrows():
        for i, row in tgt.iterrows():
            for side, sign in (("home", 1), ("away", -1)):
                if _match_team(row, a["team"], side):
                    tgt.at[i, "adj_home"] += sign * float(a["points_adj"])
                    tgt.at[i, "adj_notes"] += f"{a['team']} {float(a['points_adj']):+g} ({a.get('note', '')}); "
    if sport == "nhl":
        for _, a in load_goalies(target_date).iterrows():
            if str(a["status"]).strip().lower() != "backup":
                continue
            ga = a["ga_adj"] if "ga_adj" in a and pd.notna(a["ga_adj"]) else cfg.extra["backup_goalie_ga"]
            for i, row in tgt.iterrows():
                for side, sign in (("home", 1), ("away", -1)):
                    if _match_team(row, a["team"], side):
                        tgt.at[i, "adj_home"] -= sign * float(ga)
                        tgt.at[i, "adj_notes"] += f"{a['team']} backup goalie (-{float(ga):g} goals); "
    return tgt


def finalize(sport: str, tgt: pd.DataFrame, prm: dict) -> pd.DataFrame:
    """Combine components into projected scores and win probabilities (vectorised; reused by tuning)."""
    cfg = SPORTS[sport]
    t = tgt.copy()
    ph, pa = t["ridge_home"].astype(float), t["ridge_away"].astype(float)
    if sport == "nhl" and "xg_home" in t:
        a = prm["goal_weight"]
        ph = a * ph + (1 - a) * t["xg_home"].fillna(ph)
        pa = a * pa + (1 - a) * t["xg_away"].fillna(pa)
    margin, total = ph - pa, ph + pa
    if sport == "ncaab" and "trank_margin_home" in t:
        w = prm["trank_weight"]
        tr = pd.to_numeric(t["trank_margin_home"], errors="coerce")
        margin = np.where(tr.notna(), (1 - w) * margin + w * tr, margin)
    t["proj_margin"] = np.asarray(margin, float) + t["adj_home"].astype(float)
    sb = prm.get("stats_blend")
    if sport == "nba" and sb and "stats_margin" in t:   # stats.nba.com pace/efficiency margin (walk-forward adopted)
        sm = pd.to_numeric(t["stats_margin"], errors="coerce")
        t["proj_margin"] = np.where(sm.notna(), (1 - sb["weight"]) * t["proj_margin"] + sb["weight"] * (sm + sb["offset"]),
                                    t["proj_margin"])
    if any(c.startswith("trial_") for c in t.columns):   # live trial features (trial_model.py); absent in backtests
        try:
            from .trial_model import apply_margin_trials
            t = apply_margin_trials(sport, t, prm)
        except Exception as e:  # never break a projection on a trial
            log.warning("trial margin skipped for %s: %r", sport, e)
    t["proj_total"] = np.asarray(total, float) + prm.get("total_bias", 0.0)
    if "adj_total" in t:   # adopted total factors (football weather); absent for the other sports
        t["proj_total"] = t["proj_total"] + pd.to_numeric(t["adj_total"], errors="coerce").fillna(0.0).to_numpy(float)
    if "trial_ncaab_total_blend" in t:   # 2026-12-22 NCAAB totals blend trial; old total kept as proj_total_control
        try:
            from .trial_model import apply_total_trials
            t = apply_total_trials(sport, t)
        except Exception as e:
            log.warning("trial total skipped for %s: %r", sport, e)
    if "wx_trial_adj" in t:   # 2026-12-22 NFL/NCAAF outdoor weather totals trial; old total kept as control
        try:
            from .trial_model import apply_weather_total_trial
            t = apply_weather_total_trial(sport, t)
        except Exception as e:
            log.warning("weather totals trial skipped for %s: %r", sport, e)
    if sport == "ncaab" and "btv_margin_shift" in t:   # 2026-12-22 BartTorvik player injuries trial; previous injury adj = control
        try:
            from .trial_model import apply_btv_injury_trial
            t = apply_btv_injury_trial(sport, t)
        except Exception as e:
            log.warning("BartTorvik injury trial skipped: %r", e)
    t["proj_home"] = (t["proj_total"] + t["proj_margin"]) / 2
    t["proj_away"] = (t["proj_total"] - t["proj_margin"]) / 2
    if sport == "nhl":
        t["lam_home"], t["lam_away"] = t["proj_home"], t["proj_away"]
        t["p_home_win"] = [HockeyGame(h, a_, cfg.extra["ot_home_win"], prm["en_shift"]).p_home_ml()
                           for h, a_ in zip(t["lam_home"], t["lam_away"])]
    else:
        t["p_home_win"] = [normal_win_prob(m, prm["margin_sigma"]) for m in t["proj_margin"]]
    if "proj_margin_control" in t or "proj_total_weather_control" in t or "btv_margin_control" in t:     # old model kept as a shadow control (trial_model.py)
        try:
            from .trial_model import control_probs, log_rows
            t = control_probs(sport, t, prm)
            log_rows(sport, t)
        except Exception as e:
            log.warning("trial control log skipped for %s: %r", sport, e)
    return t
