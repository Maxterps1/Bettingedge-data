"""Unified closing-line value (CLV) as percent expected value vs the no-vig closing line.

Every bet type — spreads, totals, and moneylines — is scored on the same scale:
  clv_ev_pct = 100 * EV(offered price, no-vig closing win/push probabilities)

Important reference point:
  At -110 against a 50/50 no-vig closing line (unchanged line and price), EV is
  100 * (0.50 * (1 + 100/110) - 1) = -4.55%, NOT 0%. The sportsbook's cut (vig)
  is built into this scale. Reaching 0% means beating the close by enough to clear
  the vig; +1.5% to +3.0% is the pro-tier positive-EV target.
"""
from __future__ import annotations

from statistics import NormalDist

from .config import SPORTS
from .odds import american_to_decimal, implied_prob
from .probability import normal_cover, normal_over

_ND = NormalDist()

# Default sport sigmas from config.SPORTS (avoiding per-row file I/O)
_MARGIN_SIGMA = {sp: float(cfg.margin_sigma) for sp, cfg in SPORTS.items()}
_TOTAL_SIGMA = {sp: float(cfg.total_sigma) for sp, cfg in SPORTS.items()}

KNOWN_MARKETS = frozenset({"spread", "puck line", "puckline", "run line", "total", "moneyline"})


def normalize_market(market) -> str:
    m = str(market or "").strip().lower()
    if m in ("spread", "puck line", "puckline", "run line"):
        return "spread"
    if m in ("total", "totals", "over/under", "o/u"):
        return "total"
    if m in ("moneyline", "ml"):
        return "moneyline"
    return m


def is_known_market(market) -> bool:
    m = str(market or "").strip().lower()
    return m in KNOWN_MARKETS or normalize_market(m) in ("spread", "total", "moneyline")


def _am(v) -> float | None:
    if v is None:
        return None
    try:
        f = float(str(v).replace("+", "").strip())
        return f if f == f and abs(f) >= 100 else None
    except (TypeError, ValueError):
        return None


def _flt(v) -> float | None:
    if v is None:
        return None
    try:
        f = float(v)
        return f if f == f else None
    except (TypeError, ValueError):
        return None


STANDARD_TWO_WAY_OVERROUND = 2.0 * implied_prob(-110.0)   # 220/210 ~= 1.047619


def no_vig_prob(price_side, price_opp) -> float | None:
    a, b = _am(price_side), _am(price_opp)
    if a is None or b is None:
        return None
    pa, pb = implied_prob(a), implied_prob(b)
    if pa + pb <= 0:
        return None
    return pa / (pa + pb)


def single_side_no_vig_prob(price_side) -> float | None:
    """Estimate no-vig win probability from one side's closing American price assuming standard ~4.76% two-way vig."""
    a = _am(price_side)
    if a is None:
        return None
    p = implied_prob(a) / STANDARD_TWO_WAY_OVERROUND
    return min(max(p, 0.01), 0.99)


def _is_skewed_spread(market_raw: str | None, sport: str, price: float) -> bool:
    """Fixed-line skewed-price spreads (NHL puck line, MLB run line, or heavily juiced spreads) cannot assume p_close=0.5."""
    mk_raw = str(market_raw or "").strip().lower()
    if sport in ("nhl", "mlb") or mk_raw in ("puck line", "puckline", "run line"):
        return True
    return price >= 115.0 or price <= -135.0


def clv_ev_pct(
    market: str | None,
    sport: str | None = None,
    toward: str | None = None,
    line=None,
    price=None,
    close_line=None,
    close_p=None,
    close_price=None,
    close_opp_price=None,
    clv_raw=None,
) -> float | None:
    """Unified percent CLV: expected value (%) of the bet at its offered price vs the no-vig closing line.

    Returns a rounded float percentage (e.g. -4.55 for an unchanged -110 spread/total, +1.80 for a +1.80% EV
    moneyline vs close), or None when insufficient closing data is available.
    """
    mk = normalize_market(market)
    sp = str(sport or "").strip().lower()
    pr = _am(price)
    if pr is None:
        pr = -110.0
    dec = american_to_decimal(pr)

    if mk == "moneyline":
        p = _flt(close_p)
        if p is None:
            p = no_vig_prob(close_price, close_opp_price)
        if p is not None and 0.0 < p < 1.0:
            return round(100.0 * (p * dec - 1.0), 2)
        raw = _flt(clv_raw)
        return round(raw, 2) if raw is not None else None

    if mk == "spread":
        lv = _flt(line)
        cl = _flt(close_line)
        raw = _flt(clv_raw)
        if cl is None and raw is not None:
            if lv is not None:
                cl = lv - raw
            else:
                # Half-point baseline when only point CLV is known (no integer push distortion)
                lv, cl = raw + 0.5, 0.5
        if lv is None or cl is None:
            return None
        p_close = _flt(close_p)
        if p_close is None:
            p_close = no_vig_prob(close_price, close_opp_price)
        if p_close is None:
            p_close = single_side_no_vig_prob(close_price)
        if p_close is None or not (0.0 < p_close < 1.0):
            if _is_skewed_spread(market, sp, pr):
                return None
            p_close = 0.5
        if abs(lv - cl) < 1e-9:
            return round(100.0 * (p_close * dec - 1.0), 2)
        sigma = _MARGIN_SIGMA.get(sp, 11.5)
        p_clamped = min(max(p_close, 1e-4), 1.0 - 1e-4)
        mean = -cl + sigma * _ND.inv_cdf(p_clamped)
        w, push = normal_cover(mean, lv, sigma)
        ev = w * (dec - 1.0) - (1.0 - w - push)
        return round(100.0 * ev, 2)

    if mk == "total":
        lv = _flt(line)
        cl = _flt(close_line)
        raw = _flt(clv_raw)
        over = str(toward or "").strip().lower().startswith("o")
        if cl is None and raw is not None:
            if lv is not None:
                cl = (lv + raw) if over else (lv - raw)
            else:
                lv, cl = (0.5, 0.5 + raw) if over else (0.5 + raw, 0.5)
        if lv is None or cl is None:
            return None
        p_close_side = _flt(close_p)
        if p_close_side is None:
            p_close_side = no_vig_prob(close_price, close_opp_price)
        if p_close_side is None:
            p_close_side = single_side_no_vig_prob(close_price)
        if p_close_side is None or not (0.0 < p_close_side < 1.0):
            if pr >= 115.0 or pr <= -135.0:
                return None
            p_close_side = 0.5
        if abs(lv - cl) < 1e-9:
            return round(100.0 * (p_close_side * dec - 1.0), 2)
        sigma = _TOTAL_SIGMA.get(sp, 16.0)
        p_close_over = p_close_side if over else (1.0 - p_close_side)
        p_clamped = min(max(p_close_over, 1e-4), 1.0 - 1e-4)
        mean = cl + sigma * _ND.inv_cdf(p_clamped)
        w_over, push = normal_over(mean, lv, sigma)
        w = w_over if over else (1.0 - w_over - push)
        ev = w * (dec - 1.0) - (1.0 - w - push)
        return round(100.0 * ev, 2)

    return None


def row_clv_ev_pct(row: dict) -> float | None:
    """Compute unified percent CLV for a tracked play dict (from tracking.sqlite or scorecard.load_rows)."""
    return clv_ev_pct(
        market=row.get("market"),
        sport=row.get("sport"),
        toward=row.get("toward") or row.get("side"),
        line=row.get("line") if row.get("line") is not None else row.get("line_value"),
        price=row.get("price"),
        close_line=row.get("close_line"),
        close_p=row.get("close_p"),
        close_price=row.get("close_price"),
        close_opp_price=row.get("close_opp_price"),
        clv_raw=row.get("clv"),
    )
