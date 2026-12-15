"""Bet sizing by edge (added 2026-12-15): quarter Kelly on a 100-unit bankroll, rounded to 0.25u, floor 0.5u, cap 2u.

  units_for(ev, price) -> float | None
    ev    = expected value per 1 unit staked at 'price' (0.03 = +3%), the same EV best_bets.py ranks by
    price = American odds of the bet
  Kelly fraction f = ev / (decimal - 1). One unit = 1% of bankroll, so quarter Kelly = 25 * f units.
  At -110: 2% edge -> 0.5u, 3% -> 0.75u, 4% -> 1.0u, 5% -> 1.5u, 6%+ -> 1.75u, capped at 2u.
  Returns None for no or negative edge (not a bet).

Backtest (2026-12-15, every graded locksAI flagged play with a logged model EV, 88 plays Dec 3-14, nothing fitted, so the
whole sample is out of sample): flat 1u -10.76u (-12.2% ROI); edge-sized -7.26u on 70.75u staked (-10.3% ROI).
Sizing lost less on 5 of 7 days. Small sample: it only changes stake size, never which plays are posted. LIVE AS A TRIAL (trials.py): scored
against flat 1u and rolled back automatically if it does worse.
"""
from __future__ import annotations

KELLY_MULT = 0.25            # quarter Kelly
BANKROLL_UNITS = 100.0       # 1 unit = 1% of bankroll
MIN_UNITS, MAX_UNITS, STEP = 0.5, 2.0, 0.25


def decimal_odds(price) -> float | None:
    try:
        p = float(str(price).replace("+", "").split()[0])
    except (TypeError, ValueError, IndexError):
        return None
    if p == 0 or -100 < p < 100:
        return None
    return 1 + p / 100 if p > 0 else 1 + 100 / abs(p)


def units_for(ev, price, force: bool = False) -> float | None:
    """force=True ignores a trial rollback (used to score the trial against its control)."""
    if not force:
        try:
            from . import trials
            if not trials.is_live("edge_sizing"):
                return 1.0 if _pos(ev) else None      # rolled back: flat 1 unit
        except Exception:
            pass
    try:
        ev = float(ev)
    except (TypeError, ValueError):
        return None
    d = decimal_odds(price)
    if d is None or ev != ev or ev <= 0:
        return None
    kelly = ev / (d - 1)
    u = round(KELLY_MULT * kelly * BANKROLL_UNITS / STEP) * STEP
    return max(MIN_UNITS, min(MAX_UNITS, u))


def _pos(ev) -> bool:
    try:
        return float(ev) > 0
    except (TypeError, ValueError):
        return False


def units_text(u) -> str:
    """'1.25' style text for feeds (plain string, no 'u')."""
    return "" if u is None else f"{u:.2f}"
