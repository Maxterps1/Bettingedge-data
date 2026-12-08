"""Walk-forward backtest, hyper-parameter tuning and probability calibration.

Protocol (no lookahead anywhere):
  1. Ratings are refit before every game date using only games completed before that date, starting from the
     previous season's regressed ratings.
  2. Hyper-parameters (recency half-life, ridge strength, season carry-over, NHL goals-vs-xG weight, NCAAB
     T-Rank weight), probability scales and the model-vs-market blend weights are all chosen on the 2025-26
     season ("tuning season").
  3. Those frozen settings are then scored on 2026-27 to date ("test season"), which played no part in step 2.
Lines: closing consensus of up to 7 books (Action Network), else ESPN's DraftKings closing line.
"""
from __future__ import annotations

import itertools
import json
import logging

import numpy as np
import pandas as pd

from .config import SPORTS
from .edges import MARKET_KEYS, flag, market_rows
from .model import PARAMS_FILE, components, finalize
from .odds import american_to_decimal
from .probability import HockeyGame, normal_cover

log = logging.getLogger("backtest")

GRIDS = {
    "nba": {"half_life": [15, 25, 40, 80], "ridge": [1, 2, 4, 8], "carryover": [0.3, 0.5, 0.7]},
    "nhl": {"half_life": [30, 60, 120, 240], "ridge": [5, 15, 40, 100], "carryover": [0.5, 0.7, 0.85]},
    "ncaab": {"half_life": [20, 40, 80, 160], "ridge": [0.3, 1, 3, 8], "carryover": [0.6, 0.8, 0.9]},
    "nfl": {"half_life": [30, 60, 120, 240], "ridge": [1, 3, 8, 20], "carryover": [0.3, 0.5, 0.7],
            "margin_cap": [None, 17, 24]},
    "ncaaf": {"half_life": [30, 60, 120], "ridge": [0.1, 0.3, 1, 3], "carryover": [0.7, 0.85, 0.95],
              "margin_cap": [None, 21, 28]},
}
BLEND_GRIDS = {"nhl": ("goal_weight", [0.0, 0.2, 0.4, 0.6, 0.8, 1.0]),
               "ncaab": ("trank_weight", [0.0, 0.25, 0.5, 0.75, 1.0])}


# ----------------------------------------------------------------------------------------- helpers
def _logloss(p, y) -> float:
    p = np.clip(np.asarray(p, float), 1e-6, 1 - 1e-6)
    y = np.asarray(y, float)
    return float(-np.mean(y * np.log(p) + (1 - y) * np.log(1 - p)))


def _brier(p, y) -> float:
    return float(np.mean((np.asarray(p, float) - np.asarray(y, float)) ** 2))


def wilson(w: int, n: int, z: float = 1.96) -> tuple[float, float]:
    if n == 0:
        return (float("nan"), float("nan"))
    p = w / n
    d = 1 + z * z / n
    c = (p + z * z / (2 * n)) / d
    h = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / d
    return (round(float(c - h), 3), round(float(c + h), 3))


def bootstrap_roi(profits: np.ndarray, n: int = 2000, seed: int = 7) -> tuple[float, float]:
    if len(profits) < 5:
        return (float("nan"), float("nan"))
    rng = np.random.default_rng(seed)
    sims = rng.choice(profits, size=(n, len(profits)), replace=True).mean(axis=1)
    return (round(float(np.percentile(sims, 2.5)), 3), round(float(np.percentile(sims, 97.5)), 3))


def walk_forward(sport: str, games: pd.DataFrame, start: str, end: str, prm: dict) -> pd.DataFrame:
    """Raw components for every completed game in [start, end]; `games` must already have rest columns."""
    dates = sorted(d for d in games.loc[games.completed, "date"].unique() if start <= d <= end)
    out = []
    for d in dates:
        c = components(sport, games, d, prm, rested=True)
        if not c.empty:
            out.append(c[c.completed])
    return pd.concat(out, ignore_index=True) if out else pd.DataFrame()


def _goals(df):
    hs, as_ = df.home_score.to_numpy(float), df.away_score.to_numpy(float)
    so = df.get("shootout", pd.Series(False, index=df.index)).fillna(False).to_numpy(bool)
    return hs - (so & (hs > as_)), as_ - (so & (as_ > hs))


def objective(sport: str, f: pd.DataFrame) -> float:
    """What tuning minimises: margin MSE (basketball) or Poisson deviance of team goals (hockey)."""
    if sport == "nhl":
        hs, as_ = _goals(f)
        lam = np.clip(np.concatenate([f.lam_home, f.lam_away]), 0.5, None)
        y = np.concatenate([hs, as_])
        return float(np.mean(2 * (np.where(y > 0, y * np.log(np.maximum(y, 1e-9) / lam), 0) - (y - lam))))
    return float(np.mean(((f.home_score - f.away_score) - f.proj_margin) ** 2))


# ----------------------------------------------------------------------------------------- tuning
def tune(sport: str, games: pd.DataFrame, start: str, end: str, base: dict) -> tuple[dict, list[dict], pd.DataFrame]:
    """Grid-search rating hyper-parameters, then the source-blend weight, on the tuning season."""
    grid = GRIDS[sport]
    trials, best, best_comp = [], None, None
    for hl, rg, co, cap in itertools.product(grid["half_life"], grid["ridge"], grid["carryover"],
                                             grid.get("margin_cap", [None])):
        prm = {**base, "half_life": hl, "ridge": rg, "carryover": co}
        if "margin_cap" in grid:
            prm["margin_cap"] = cap
        comp = walk_forward(sport, games, start, end, prm)
        score = objective(sport, finalize(sport, comp, prm))
        trials.append({"half_life": hl, "ridge": rg, "carryover": co, "objective": round(score, 4),
                       **({"margin_cap": cap} if "margin_cap" in grid else {})})
        if best is None or score < best[0]:
            best, best_comp = (score, prm), comp
        log.info("%s tune hl=%s ridge=%s carry=%s -> %.4f", sport, hl, rg, co, score)
    prm = dict(best[1])
    if sport in BLEND_GRIDS:
        key, vals = BLEND_GRIDS[sport]
        scores = {v: objective(sport, finalize(sport, best_comp, {**prm, key: v})) for v in vals}
        prm[key] = min(scores, key=scores.get)
        trials.append({key: {str(k): round(v, 4) for k, v in scores.items()}})
    return prm, trials, best_comp


def calibrate(sport: str, comp: pd.DataFrame, prm: dict) -> dict:
    """Probability scales: margin sigma (max-likelihood on closing spreads), total sigma, total bias,
    and the NHL empty-net shift that matches the observed share of 2+ goal regulation wins."""
    from .odds import norm_cdf
    out = {}
    f = finalize(sport, comp, {**prm, "total_bias": 0.0})
    out["total_bias"] = round(float(((f.home_score + f.away_score) - f.proj_total).mean()), 3)
    if sport != "nhl":
        sp = f.dropna(subset=["spread_home"])
        y = (sp.home_score > sp.away_score).to_numpy(float)
        mm = (-sp.spread_home).to_numpy(float)
        grid = np.arange(8, 20.01, 0.1)
        out["margin_sigma"] = round(float(min(grid, key=lambda s: _logloss([norm_cdf(v / s) for v in mm], y))), 2)
        tt = f.dropna(subset=["total"])
        out["total_sigma"] = round(float(((tt.home_score + tt.away_score) - tt.total).std()), 3)
        out["model_margin_resid_sd"] = round(float(((f.home_score - f.away_score) - f.proj_margin).std()), 3)
    else:
        out["total_bias"] = 0.0  # Poisson means are fit on final scores already
        reg = f[~f.ot.astype(bool)]
        obs2 = float(((reg.home_score - reg.away_score).abs() >= 2).mean())
        best, gap = 0.0, 9.0
        for en in np.arange(0, 0.5, 0.02):
            exp2 = np.mean([sum(v for d, v in hg.reg.items() if abs(d) >= 2) / (1 - hg.p_tie)
                            for hg in (HockeyGame(h, a, 0.52, en) for h, a in zip(reg.lam_home, reg.lam_away))])
            if abs(exp2 - obs2) < gap:
                best, gap = float(en), abs(exp2 - obs2)
        out["en_shift"] = round(best, 2)
        out["observed_reg_2plus_goal_share"] = round(obs2, 3)
        ot = f.ot.astype(bool)
        out["observed_ot_share"] = round(float(ot.mean()), 3)
    return out


def settle(r: dict, g: pd.Series) -> float:
    """Profit per unit at the row's best price (pushes return 0)."""
    hs, as_ = g["home_score"], g["away_score"]
    m = hs - as_ if r["side"] == g["home_name"] else as_ - hs
    if r["market"] in ("spread", "puck line"):
        v = m + r["line_value"]
    elif r["market"] == "moneyline":
        v = m
    else:
        v = (hs + as_ - r["line_value"]) * (1 if r["side"] == "Over" else -1)
    if abs(v) < 1e-9:
        return 0.0
    return american_to_decimal(r["price"]) - 1 if v > 0 else -1.0


def market_table(sport: str, f: pd.DataFrame, prm: dict, weight: float | None = None) -> pd.DataFrame:
    rows = []
    for _, g in f.iterrows():
        for r in market_rows(sport, g, prm, weight):
            r["profit_best"] = settle(r, g)
            r["profit_median"] = settle({**r, "price": r["price_median"]}, g)
            r["won"] = r["profit_best"] > 0
            rows.append(r)
    return pd.DataFrame(rows)


def fit_blend_weights(sport: str, f: pd.DataFrame, prm: dict, cap: float = 0.5) -> dict:
    """Per market, how much weight w the model earns against the market's fair probability:
    p = w*p_model + (1-w)*p_market (log loss, pushes excluded).

    Guard against season-specific luck: the season is split in two halves by date, w is optimised in each half
    separately, and the smaller of the two optima is used (0 unless the model helps in *both* halves), capped."""
    mt = market_table(sport, f, prm, weight=0.0)
    out = {}
    grid = np.round(np.arange(0, 0.81, 0.05), 2)
    for mk, grp in mt.groupby("market"):
        grp = grp[grp.profit_best != 0]
        if len(grp) < 150:
            continue
        cut = sorted(grp.date)[len(grp) // 2]
        halves = [grp[grp.date <= cut], grp[grp.date > cut]]
        best, tables = [], []
        for h in [grp] + halves:
            y = h.won.to_numpy(float)
            scale = np.clip(1 - h.p_push.to_numpy(float), 1e-6, None)
            pk, pm = h.p_model_raw.to_numpy(float) / scale, h.p_market_fair.to_numpy(float) / scale
            ll = {float(w): _logloss(w * pk + (1 - w) * pm, y) for w in grid}
            tables.append(ll)
            best.append(min(ll, key=ll.get))
        key = MARKET_KEYS[mk]
        out[f"{key}_weight"] = float(min(min(best[1], best[2]), cap))
        out[f"{key}_weight_by_half"] = [best[1], best[2]]
        out[f"{key}_weight_logloss"] = {str(w): round(tables[0][w], 4) for w in (0.0, 0.1, 0.2, 0.4)}
    return out


# ----------------------------------------------------------------------------------------- evaluation
def evaluate(sport: str, f: pd.DataFrame, prm: dict, label: str) -> dict:
    res = {"label": label, "games": int(len(f))}
    if f.empty:
        return res
    y = (f.home_score > f.away_score).astype(float)
    res["model_su_accuracy"] = round(float(((f.p_home_win > 0.5) == (y == 1)).mean()), 4)
    ml = f[f.p_ml_home_mkt.notna()]
    if len(ml):
        ym = (ml.home_score > ml.away_score).astype(float)
        res["moneyline_games"] = int(len(ml))
        res["brier_model"], res["brier_market"] = round(_brier(ml.p_home_win, ym), 4), round(_brier(ml.p_ml_home_mkt, ym), 4)
        res["logloss_model"], res["logloss_market"] = round(_logloss(ml.p_home_win, ym), 4), round(_logloss(ml.p_ml_home_mkt, ym), 4)
        res["market_su_accuracy"] = round(float(((ml.p_ml_home_mkt > 0.5) == (ym == 1)).mean()), 4)
    actual = f.home_score - f.away_score
    if sport != "nhl":
        sp = f[f.spread_home.notna()]
        a = sp.home_score - sp.away_score
        res["spread_games"] = int(len(sp))
        res["margin_mae_model"] = round(float((a - sp.proj_margin).abs().mean()), 3)
        res["margin_mae_market"] = round(float((a + sp.spread_home).abs().mean()), 3)
        tt = f[f.total.notna()]
        res["total_mae_model"] = round(float(((tt.home_score + tt.away_score) - tt.proj_total).abs().mean()), 3)
        res["total_mae_market"] = round(float(((tt.home_score + tt.away_score) - tt.total).abs().mean()), 3)
        edge = sp.proj_margin + sp.spread_home
        cover = a + sp.spread_home
        ats = {}
        for thr in (0, 2, 4, 6):
            sel = (edge.abs() >= thr) & (cover != 0)
            won = int(((np.sign(edge) * cover)[sel] > 0).sum())
            n = int(sel.sum())
            ats[f"|model-market|>={thr}"] = {"W": won, "L": n - won, "win_pct": round(won / max(n, 1), 3),
                                            "win_pct_95ci": wilson(won, n), "breakeven_at_-110": 0.524}
        res["ats_model_side_vs_closing_spread"] = ats
        # open -> close: did the market move toward the side the model liked at the opening line?
        oc = f[f.an_open_spread_home.notna() & f.spread_home.notna()] if "an_open_spread_home" in f else f.iloc[0:0]
        if len(oc):
            e_open = oc.proj_margin + oc.an_open_spread_home   # >0: model likes home at the open
            move = -(oc.spread_home - oc.an_open_spread_home)   # >0: line moved toward home
            mv = {}
            for thr in (1, 2, 4):
                sel = e_open.abs() >= thr
                toward = (np.sign(e_open) * move)[sel]
                moved = toward[toward != 0]
                mv[f"|model-open|>={thr}"] = {"games": int(sel.sum()), "line_moved": int(len(moved)),
                                             "moved_toward_model_pct": round(float((moved > 0).mean()), 3) if len(moved) else None,
                                             "avg_points_toward_model": round(float(toward.mean()), 3)}
            res["open_to_close_spread_movement"] = mv
            # betting the model's side at the OPENING spread (needs an early bet; opening limits are low)
            a_oc = oc.home_score - oc.away_score
            cov_open = a_oc + oc.an_open_spread_home
            ao = {}
            for thr in (2, 4):
                sel = (e_open.abs() >= thr) & (cov_open != 0)
                won = int(((np.sign(e_open) * cov_open)[sel] > 0).sum())
                n = int(sel.sum())
                ao[f"|model-open|>={thr}"] = {"W": won, "L": n - won, "win_pct": round(won / max(n, 1), 3),
                                             "win_pct_95ci": wilson(won, n)}
            res["ats_model_side_at_opening_spread"] = ao
    else:
        hs, as_ = _goals(f)
        res["goals_mae_model"] = round(float(np.mean(np.abs(np.concatenate([hs - f.lam_home, as_ - f.lam_away])))), 3)
        res["poisson_deviance"] = round(objective("nhl", f), 4)
    bins = np.linspace(0, 1, 11)
    cal = f.assign(y=y).groupby(pd.cut(f.p_home_win, bins), observed=True).agg(
        n=("y", "size"), pred=("p_home_win", "mean"), actual=("y", "mean"))
    res["calibration_home_win"] = [{"bin": str(i), "n": int(r.n), "pred": round(r.pred, 3), "actual": round(r.actual, 3)}
                                   for i, r in cal.iterrows() if r.n > 0]
    mt = market_table(sport, f, prm)
    if not mt.empty:
        fl = flag(mt, sport)
        fl = fl[fl.flagged]
        by = {}
        for mk, grp in list(fl.groupby("market")) + [("ALL", fl)]:
            if grp.empty:
                continue
            pb, pm = grp.profit_best.to_numpy(float), grp.profit_median.to_numpy(float)
            by[mk] = {"bets": int(len(grp)), "W": int((pb > 0).sum()), "L": int((pb < 0).sum()), "P": int((pb == 0).sum()),
                      "roi_best_price": round(float(pb.mean()), 3), "roi_best_95ci": bootstrap_roi(pb),
                      "roi_median_price": round(float(pm.mean()), 3), "avg_claimed_ev": round(float(grp.ev_best.mean()), 3)}
        res["edge_finder_flat_1u"] = by
    return res


# Sections written by other backtests (factor_backtest.py, football_backtest.py, injury_backtest.py). The base
# backtest neither reads nor produces them, so clear_params/save_params must carry them over unchanged.
PRESERVED_KEYS = ("injury", "factors", "factors_asof")


def _preserved(entry: dict | None) -> dict:
    return {k: v for k, v in (entry or {}).items() if k in PRESERVED_KEYS or k.startswith("bak_")}


def clear_params(sport: str):
    """Drop the base-model parameters for `sport` (so tuning starts from defaults) but keep PRESERVED_KEYS."""
    if PARAMS_FILE.exists():
        allp = json.loads(PARAMS_FILE.read_text())
        keep = _preserved(allp.get(sport))
        if keep:
            allp[sport] = keep
        else:
            allp.pop(sport, None)
        PARAMS_FILE.write_text(json.dumps(allp, indent=2))


def save_params(sport: str, params: dict):
    """Write base-model parameters. Adopted factor/injury sections already in the file always win over any copy in
    `params` (that copy may be stale if another backtest updated the file while this one ran)."""
    allp = json.loads(PARAMS_FILE.read_text()) if PARAMS_FILE.exists() else {}
    allp[sport] = {**params, **_preserved(allp.get(sport))}
    PARAMS_FILE.write_text(json.dumps(allp, indent=2, default=str))
