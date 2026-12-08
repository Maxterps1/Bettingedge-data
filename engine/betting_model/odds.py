"""Core betting math: odds conversion, no-vig probabilities, EV and Kelly sizing."""
from __future__ import annotations

import math


def american_to_decimal(american: float) -> float:
    a = float(american)
    if a == 0 or -100 < a < 100:
        raise ValueError(f"invalid American odds: {american}")
    return 1 + (a / 100 if a > 0 else 100 / -a)


def decimal_to_american(dec: float) -> float:
    if dec <= 1:
        raise ValueError("decimal odds must be > 1")
    return (dec - 1) * 100 if dec >= 2 else -100 / (dec - 1)


def implied_prob(american: float) -> float:
    """Raw implied probability including the bookmaker's margin."""
    return 1 / american_to_decimal(american)


def prob_to_american(p: float) -> float:
    if not 0 < p < 1:
        raise ValueError("probability must be in (0,1)")
    return decimal_to_american(1 / p)


def no_vig(odds_a: float, odds_b: float) -> tuple[float, float]:
    """Remove the vig from a two-way market (multiplicative / proportional method)."""
    pa, pb = implied_prob(odds_a), implied_prob(odds_b)
    s = pa + pb
    return pa / s, pb / s


def overround(odds_a: float, odds_b: float) -> float:
    return implied_prob(odds_a) + implied_prob(odds_b) - 1


def expected_value(p_win: float, american: float, p_push: float = 0.0) -> float:
    """EV per 1 unit staked. Pushes return the stake."""
    dec = american_to_decimal(american)
    p_lose = 1 - p_win - p_push
    return p_win * (dec - 1) - p_lose


def kelly_fraction(p_win: float, american: float, p_push: float = 0.0) -> float:
    """Full-Kelly fraction of bankroll (0 if no edge). Push-aware."""
    b = american_to_decimal(american) - 1
    p_lose = 1 - p_win - p_push
    if b <= 0:
        return 0.0
    f = (b * p_win - p_lose) / b
    # with pushes, the optimal fraction is computed over the non-push outcomes
    if p_push > 0 and (p_win + p_lose) > 0:
        f = (b * p_win - p_lose) / (b * (p_win + p_lose))
    return max(0.0, f)


def suggested_stake(p_win: float, american: float, p_push: float = 0.0,
                    kelly_mult: float = 0.25, cap: float = 0.02) -> float:
    """Fractional Kelly (default quarter Kelly), capped (default 2% of bankroll)."""
    return min(cap, kelly_mult * kelly_fraction(p_win, american, p_push))


def norm_cdf(x: float) -> float:
    return 0.5 * (1 + math.erf(x / math.sqrt(2)))


def parse_american(s) -> float | None:
    if s is None:
        return None
    if isinstance(s, (int, float)):
        return float(s) if not math.isnan(float(s)) else None
    s = str(s).strip().upper()
    if s in ("", "EVEN", "EV", "PK"):
        return 100.0 if s.startswith("EV") else None
    try:
        return float(s.replace("+", ""))
    except ValueError:
        return None
