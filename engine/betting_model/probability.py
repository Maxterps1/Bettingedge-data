"""Convert projections to probabilities: Normal margins for basketball, Poisson goals for hockey."""
from __future__ import annotations

import math

import numpy as np

from .odds import norm_cdf


def _is_int(x: float) -> bool:
    return abs(x - round(x)) < 1e-9


def normal_cover(mean_margin: float, spread: float, sigma: float) -> tuple[float, float]:
    """P(team covers, push) for a team with expected margin `mean_margin` getting `spread`
    (spread is from that team's perspective, e.g. -5.5 = laying 5.5). Continuity-corrected."""
    thr = -spread  # need margin > thr
    if _is_int(thr):
        win = 1 - norm_cdf((thr + 0.5 - mean_margin) / sigma)
        push = norm_cdf((thr + 0.5 - mean_margin) / sigma) - norm_cdf((thr - 0.5 - mean_margin) / sigma)
        return win, push
    return 1 - norm_cdf((thr - mean_margin) / sigma), 0.0


def normal_win_prob(mean_margin: float, sigma: float) -> float:
    return 1 - norm_cdf((0 - mean_margin) / sigma)


def normal_over(mean_total: float, line: float, sigma: float) -> tuple[float, float]:
    if _is_int(line):
        over = 1 - norm_cdf((line + 0.5 - mean_total) / sigma)
        push = norm_cdf((line + 0.5 - mean_total) / sigma) - norm_cdf((line - 0.5 - mean_total) / sigma)
        return over, push
    return 1 - norm_cdf((line - mean_total) / sigma), 0.0


def _pois(lam: float, n: int = 15) -> np.ndarray:
    k = np.arange(n)
    return np.exp(-lam + k * math.log(max(lam, 1e-9)) - np.array([math.lgamma(i + 1) for i in k]))


class HockeyGame:
    """Independent-Poisson regulation scores, OT/SO for ties, and an empty-net adjustment that
    moves a share of 1-goal regulation results to 2-goal results (teams pull the goalie when trailing)."""

    def __init__(self, lam_home: float, lam_away: float, ot_home_win: float = 0.52, en_shift: float = 0.0):
        lam_home, lam_away = max(lam_home, 0.8), max(lam_away, 0.8)
        ph, pa = _pois(lam_home), _pois(lam_away)
        M = np.outer(ph, pa)  # M[i,j] = P(home i, away j)
        n = M.shape[0]
        diff = np.subtract.outer(np.arange(n), np.arange(n))
        self.reg = {d: M[diff == d].sum() for d in range(-n + 1, n)}
        # Empty-net: shift a fraction of +/-1 margins to +/-2
        for s in (1, -1):
            mv = self.reg[s] * en_shift
            self.reg[s] -= mv
            self.reg[2 * s] += mv
        self.p_tie = self.reg[0]
        self.ot = ot_home_win
        self.lam_home, self.lam_away = lam_home, lam_away
        self.en_shift = en_shift

    def p_home_ml(self) -> float:
        return sum(v for d, v in self.reg.items() if d > 0) + self.p_tie * self.ot

    def p_home_cover(self, spread_home: float) -> tuple[float, float]:
        """Home covers spread_home (e.g. -1.5 / +1.5). OT/SO winners win by exactly 1."""
        dist = {d: v for d, v in self.reg.items() if d != 0}
        dist[1] = dist.get(1, 0) + self.p_tie * self.ot
        dist[-1] = dist.get(-1, 0) + self.p_tie * (1 - self.ot)
        win = sum(v for d, v in dist.items() if d + spread_home > 0)
        push = sum(v for d, v in dist.items() if abs(d + spread_home) < 1e-9)
        return win, push

    def p_over(self, line: float) -> tuple[float, float]:
        return hockey_over(self.lam_home, self.lam_away, line)


def hockey_total_dist(lam_home: float, lam_away: float, n: int = 15) -> dict[int, float]:
    ph, pa = _pois(max(lam_home, 0.8), n), _pois(max(lam_away, 0.8), n)
    M = np.outer(ph, pa)
    out: dict[int, float] = {}
    for i in range(n):
        for j in range(n):
            t = i + j + (1 if i == j else 0)  # tied games get one OT/SO goal
            out[t] = out.get(t, 0) + M[i, j]
    return out


def hockey_over(lam_home: float, lam_away: float, line: float) -> tuple[float, float]:
    dist = hockey_total_dist(lam_home, lam_away)
    over = sum(v for t, v in dist.items() if t > line)
    push = sum(v for t, v in dist.items() if abs(t - line) < 1e-9)
    return over, push
