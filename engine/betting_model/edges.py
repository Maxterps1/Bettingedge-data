"""Edge finder: compare model probabilities with the market's fair (no-vig) probabilities, shrink the model
toward the market, and price expected value and a fractional-Kelly stake at the best available price."""
from __future__ import annotations

import math

import pandas as pd

from .config import SPORTS
from .model import load_params
from .odds import expected_value, suggested_stake
from .probability import HockeyGame, hockey_over, normal_cover, normal_over, normal_win_prob

MARKET_KEYS = {"spread": "spread", "puck line": "spread", "moneyline": "ml", "total": "total"}


def _ok(*xs) -> bool:
    return all(x is not None and not (isinstance(x, float) and math.isnan(x)) for x in xs)


def model_weight(sport: str, market: str, prm: dict | None = None) -> float:
    """Share of the model in the final probability (the rest is the market's fair probability).
    Fitted per market by backtest.py (calibration.json) and floored at `min_model_weight` so that
    disagreements are still surfaced; the floor is a deliberate, documented choice, not evidence of skill."""
    cfg = SPORTS[sport]
    prm = prm or load_params(sport)
    w = prm.get(f"{MARKET_KEYS[market]}_weight", cfg.blend_model_weight)
    return max(float(w), cfg.extra.get("min_model_weight", 0.1))


def market_rows(sport: str, g: pd.Series, prm: dict | None = None, weight: float | None = None) -> list[dict]:
    """Every priced side for one game with raw model, market-fair and blended probabilities, EV and stake."""
    cfg = SPORTS[sport]
    prm = prm or load_params(sport)
    out: list[dict] = []
    mm, mt = float(g["proj_margin"]), float(g["proj_total"])
    base = {"sport": sport, "game_id": g["game_id"], "date": g["date"], "start_utc": g["start_utc"],
            "matchup": f"{g['away_name']} @ {g['home_name']}", "market_source": g.get("market_source"),
            "model_margin_home": round(mm, 2), "model_total": round(mt, 2)}
    if g.get("trial_features"):     # live trial (trial_model.py): label the row, keep the old model's margin next to it
        base.update({"model_version": g.get("model_version", ""), "trial_features": g.get("trial_features"),
                     "model_margin_home_control": round(float(g.get("proj_margin_control", mm)), 2)})

    def add(market, side, line, line_value, p_model, p_fair, push, best_price, best_book, med_price, diff):
        if not _ok(p_model, p_fair, best_price):
            return
        w = model_weight(sport, market, prm) if weight is None else weight
        p = w * p_model + (1 - w) * p_fair
        med = med_price if _ok(med_price) else best_price
        out.append({**base, "market": market, "side": side, "line": line, "line_value": line_value,
                    "price": best_price, "book": best_book, "price_median": med,
                    "model_minus_market": None if diff is None else round(diff, 2),
                    "p_model_raw": round(p_model, 4), "p_market_fair": round(p_fair, 4), "model_weight": w,
                    "p_blended": round(p, 4), "p_push": round(push, 4),
                    "ev_best": round(expected_value(p, best_price, push), 4),
                    "ev_median": round(expected_value(p, med, push), 4),
                    "stake_pct_bankroll": round(100 * suggested_stake(p, best_price, push), 2)})

    sh, tot = g.get("spread_home"), g.get("total")
    p_sp, p_ml, p_ov = g.get("p_spread_home_mkt"), g.get("p_ml_home_mkt"), g.get("p_over_mkt")
    bsh, bsa = g.get("best_spread_home_odds"), g.get("best_spread_away_odds")
    bmh, bma = g.get("best_ml_home_odds"), g.get("best_ml_away_odds")
    bo, bu = g.get("best_over_odds"), g.get("best_under_odds")
    H, A = g["home_name"], g["away_name"]

    if sport == "nhl":
        hg = HockeyGame(g["lam_home"], g["lam_away"], cfg.extra["ot_home_win"], prm["en_shift"])
        if _ok(sh, p_sp):
            ph, _ = hg.p_home_cover(sh)
            add("puck line", H, f"{sh:+g}", sh, ph, p_sp, 0.0, bsh, g.get("best_spread_home_book"), g.get("spread_odds_home"), None)
            add("puck line", A, f"{-sh:+g}", -sh, 1 - ph, 1 - p_sp, 0.0, bsa, g.get("best_spread_away_book"), g.get("spread_odds_away"), None)
        if _ok(p_ml):
            p = hg.p_home_ml()
            add("moneyline", H, "ML", None, p, p_ml, 0.0, bmh, g.get("best_ml_home_book"), g.get("ml_home"), None)
            add("moneyline", A, "ML", None, 1 - p, 1 - p_ml, 0.0, bma, g.get("best_ml_away_book"), g.get("ml_away"), None)
        if _ok(tot, p_ov):
            po, pp = hockey_over(g["lam_home"], g["lam_away"], tot)
            add("total", "Over", f"o{tot:g}", tot, po, p_ov * (1 - pp), pp, bo, g.get("best_over_book"), g.get("over_odds"), None)
            add("total", "Under", f"u{tot:g}", tot, 1 - po - pp, (1 - p_ov) * (1 - pp), pp, bu, g.get("best_under_book"), g.get("under_odds"), None)
        return out

    sig, tsig = prm["margin_sigma"], prm["total_sigma"]
    if _ok(sh, p_sp):
        _, push = normal_cover(-sh, sh, sig)  # chance of landing exactly on a whole-number spread
        ph, _ = normal_cover(mm, sh, sig)
        pa, _ = normal_cover(-mm, -sh, sig)
        add("spread", H, f"{sh:+g}", sh, ph, p_sp * (1 - push), push, bsh, g.get("best_spread_home_book"),
            g.get("spread_odds_home"), mm + sh)
        add("spread", A, f"{-sh:+g}", -sh, pa, (1 - p_sp) * (1 - push), push, bsa, g.get("best_spread_away_book"),
            g.get("spread_odds_away"), -(mm + sh))
    if _ok(p_ml):
        p = normal_win_prob(mm, sig)
        diff = (mm + sh) if _ok(sh) else None
        add("moneyline", H, "ML", None, p, p_ml, 0.0, bmh, g.get("best_ml_home_book"), g.get("ml_home"), diff)
        add("moneyline", A, "ML", None, 1 - p, 1 - p_ml, 0.0, bma, g.get("best_ml_away_book"), g.get("ml_away"),
            None if diff is None else -diff)
    if _ok(tot, p_ov):
        _, push = normal_over(tot, tot, tsig)
        po, _ = normal_over(mt, tot, tsig)
        add("total", "Over", f"o{tot:g}", tot, po, p_ov * (1 - push), push, bo, g.get("best_over_book"), g.get("over_odds"), mt - tot)
        add("total", "Under", f"u{tot:g}", tot, 1 - po - push, (1 - p_ov) * (1 - push), push, bu, g.get("best_under_book"),
            g.get("under_odds"), tot - mt)
    return out


MARKET_ROW_COLUMNS = ["sport", "game_id", "date", "start_utc", "matchup", "market_source", "model_margin_home",
                      "model_total", "market", "side", "line", "line_value", "price", "book", "price_median",
                      "model_minus_market", "p_model_raw", "p_market_fair", "model_weight", "p_blended", "p_push",
                      "ev_best", "ev_median", "stake_pct_bankroll", "warnings"]


def flag(df: pd.DataFrame, sport: str) -> pd.DataFrame:
    """Minimum-edge rules and a confidence label. All thresholds live in config.py."""
    cfg = SPORTS[sport]
    if df.empty:
        # a sport with no priced market rows gives pd.DataFrame([]) with no columns; keep the market-row
        # columns so callers can sort/filter on ev_best without a KeyError
        out = df.copy()
        for c in MARKET_ROW_COLUMNS:
            if c not in out.columns:
                out[c] = pd.Series(dtype=object)
        return out.assign(flagged=pd.Series(dtype=bool), confidence=pd.Series(dtype=object))
    df = df.copy()
    if "warnings" not in df:
        df["warnings"] = ""
    diff = pd.to_numeric(df["model_minus_market"], errors="coerce")
    pts_ok = diff.isna() | (diff >= cfg.min_edge_points)
    gap_ok = (df["p_model_raw"] - df["p_market_fair"]) >= cfg.extra.get("min_prob_gap", 0.03)
    lo, hi = cfg.extra.get("ml_price_range", (-400, 300))
    price_ok = (df["market"] != "moneyline") | ((df["price"] >= lo) & (df["price"] <= hi))
    # a claimed EV this large with a model shrunk toward the market is almost always bad data (stale or
    # mis-keyed quote, missed injury); never flag it, list it for a manual check instead
    sane = df["ev_best"] <= cfg.extra.get("max_ev", 0.15)
    df["flagged"] = (df["ev_best"] >= cfg.min_edge_ev) & pts_ok & gap_ok & price_ok & sane

    def conf(r):
        if not r["flagged"]:
            return ""
        if r["ev_best"] > 0.12:
            return "CHECK NEWS (edge implausibly large; the market probably knows something)"
        c = "medium" if r["ev_best"] >= 0.05 else "lean"
        if r.get("warnings"):
            c = {"medium": "lean", "lean": "low"}[c]
        return c

    df["confidence"] = df.apply(conf, axis=1)
    return df
