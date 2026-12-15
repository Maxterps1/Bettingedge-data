"""Sharp vs public signal from Action Network public splits in public.json (added 2026-12-15). Information only.

sharp_signal(public_row, market, side_is_home_or_over) -> plain text or "":
  money % on the bet's side minus ticket % on that side >= SHARP_GAP (10 points): "Sharp lean with this side: ..."
  <= -SHARP_GAP: "Sharp lean against this side: ..."; otherwise "Public split: ..." (no signal) or "" when not posted.

Validation (2026-12-15, 300 graded big-move signals Dec 3-14): following moves tagged sharp_money won 39.2% (74 plays,
-16.9u) and reverse_line_move 39.4% (104 plays, -7.0u), worse than untagged moves (53-56%). So the signal does NOT
feed confidence or pick selection; it is shown as information only and re-checked by the weekly learning.
"""
from __future__ import annotations

import re

SHARP_GAP = 10
VALIDATED = False            # flip only after a walk-forward test shows it helps (see docstring)


def _pct(v):
    m = re.fullmatch(r"\s*(\d{1,3})%\s*", str(v or ""))
    return int(m.group(1)) if m else None


def split_for(public_row: dict | None, market: str, home_or_over: bool):
    """(tickets %, money %) on the bet's side, or (None, None)."""
    if not public_row:
        return None, None
    key = {"spread": ("spread_tickets_home", "spread_money_home"), "moneyline": ("ml_tickets_home", "ml_money_home"),
           "total": ("total_over_tickets", "total_over_money")}.get(market)
    if not key:
        return None, None
    t, m = _pct(public_row.get(key[0])), _pct(public_row.get(key[1]))
    if t is None or m is None:
        return None, None
    return (t, m) if home_or_over else (100 - t, 100 - m)


def sharp_signal(public_row: dict | None, market: str, home_or_over: bool) -> str:
    t, m = split_for(public_row, market, home_or_over)
    if t is None:
        return ""
    gap = m - t
    if gap >= SHARP_GAP:
        return f"Sharp lean with this side: {m}% of money on {t}% of bets (info only, not used in the pick)"
    if gap <= -SHARP_GAP:
        return f"Sharp lean against this side: {m}% of money on {t}% of bets (info only, not used in the pick)"
    return f"No sharp signal: {m}% of money on {t}% of bets"
