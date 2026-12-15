"""Big-move detection rules and the move playbook (how big line moves have played out).

A move is open (Action Network 'Open' feed) -> close (consensus of up to 7 books) in backfill, and open/first
snapshot -> now in the live monitor. Thresholds live in config.MOVE_THRESHOLDS.

Playbook grading: 'follow' = bet the side the line moved TOWARD, graded at the CLOSING number (what you can still
get after a move is spotted); 'fade' = the other side at the closing number; 'open side' = the followed side at the
OPENING number (only possible if you bet before the move). Pushes are excluded from win %. Moneyline rows are graded
straight up and also show the average closing no-vig probability so the win % can be compared with the price.
"""
from __future__ import annotations

import datetime as dt
import math
import statistics
from collections import defaultdict

from .actionnetwork import is_side_flip
from .config import MOVE_THRESHOLDS, NFL_SPREAD_KEY_NUMBERS, PLAYBOOK_MIN_SAMPLES, RLM_TICKETS, SHARP_GAP

# Human-readable labels for playbook type strings (never raw keys like reverse_line_move).
TAG_LABEL = {
    "sharp_money": "sharp money",
    "reverse_line_move": "reverse line movement",
    "public_side": "public side",
    "injury_news": "injury news",
    "no_clear_cause": "no clear cause",
}


def key_numbers_crossed(a, b, keys=NFL_SPREAD_KEY_NUMBERS) -> list[float]:
    """Key numbers (by absolute spread value) that a move from a to b crosses.

    A key k is crossed when |a| and |b| are on different sides of k, or one of them lands exactly on k and the other
    is on the other side (e.g. -2.5 -> -3.5 crosses 3; -3 -> -3.5 crosses 3; -6.5 -> -7 crosses 7). No move = none."""
    try:
        x, y = abs(float(a)), abs(float(b))
    except (TypeError, ValueError):
        return []
    if x != x or y != y or abs(x - y) < 1e-9:
        return []
    lo, hi = min(x, y), max(x, y)
    return [k for k in keys if lo - 1e-9 <= k <= hi + 1e-9]


def key_number_tag(keys: list[float]) -> str:
    """'crossed key number 3' / 'crossed key number 7' / 'crossed key numbers 3 and 7' ('' if none)."""
    if not keys:
        return ""
    names = [f"{k:g}" for k in keys]
    if len(names) == 1:
        return f"crossed key number {names[0]}"
    return "crossed key numbers " + " and ".join(names)


def detect(sport: str, s0: dict, s1: dict) -> list[dict]:
    """Big moves between two snapshots of one game (s0 = earlier/opening values, s1 = later).
    Keys used: spread_home, total, p_home. Returns [{market, from, to, change, toward}]; NFL spread moves that cross
    3 or 7 also carry "key_numbers": [3.0 ...] (present even when the move is under the spread threshold)."""
    th = MOVE_THRESHOLDS[sport]
    out = []
    a, b = s0.get("spread_home"), s1.get("spread_home")
    if a is not None and b is not None and not is_side_flip(a, b) and abs(b - a) > 0:
        crossed = key_numbers_crossed(a, b) if sport == "nfl" else []
        if abs(b - a) >= th["spread"] or crossed:
            mv = {"market": "spread", "from": a, "to": b, "change": round(b - a, 1),
                  "toward": "home" if b < a else "away"}
            if crossed:
                mv["key_numbers"] = crossed
            out.append(mv)
    a, b = s0.get("total"), s1.get("total")
    if a is not None and b is not None and abs(b - a) >= th["total"] and abs(b - a) > 0:
        out.append({"market": "total", "from": a, "to": b, "change": round(b - a, 1),
                    "toward": "over" if b > a else "under"})
    a, b = s0.get("p_home"), s1.get("p_home")
    if a and b and 0 < a < 1 and 0 < b < 1:
        side, p0, p1 = ("home", a, b) if b > a else ("away", 1 - a, 1 - b)
        rel = (p1 - p0) / p0
        if rel >= th["ml_rel"]:
            out.append({"market": "moneyline", "from": round(p0, 3), "to": round(p1, 3), "change": round(rel, 3),
                        "toward": side})
    return out


def causes(move: dict, snap: dict, injury_tilt: float | None = None, injury_unit: float = 1.5,
           steam: bool = False) -> list[str]:
    """Evidence-based reasons. snap holds public splits (home/over view). injury_tilt = availability delta in
    points/goals, home view (positive helps home). Returns tags; empty list = unknown."""
    tags = []
    m, tw = move["market"], move["toward"]
    key = {"spread": "spread", "moneyline": "ml"}.get(m)
    if key:
        t, mo = snap.get(f"{key}_tickets_home"), snap.get(f"{key}_money_home")
        if tw == "away" and t is not None:
            t, mo = 100 - t, (100 - mo if mo is not None else None)
    else:
        t, mo = snap.get("total_over_tickets"), snap.get("total_over_money")
        if tw == "under" and t is not None:
            t, mo = 100 - t, (100 - mo if mo is not None else None)
    if t is not None and mo is not None and (t > 0 or mo > 0):
        if mo - t >= SHARP_GAP:
            tags.append("sharp_money")
        if 100 - t >= RLM_TICKETS:
            tags.append("reverse_line_move")
        elif t >= RLM_TICKETS:
            tags.append("public_side")
    if injury_tilt is not None and m in ("spread", "moneyline") and abs(injury_tilt) >= injury_unit:
        if (injury_tilt > 0) == (tw == "home"):
            tags.append("injury_news")
    if steam:
        tags.append("steam")
    return tags


def grade(move: dict, g: dict) -> dict | None:
    """Result of following the move (closing line) and of the followed side at the opener."""
    if g.get("home_score") is None:
        return None
    hs, as_ = float(g["home_score"]), float(g["away_score"])
    m, tw = move["market"], move["toward"]
    if m == "spread":
        sgn = 1 if tw == "home" else -1
        close = sgn * ((hs - as_) + move["to"])
        open_ = sgn * ((hs - as_) + move["from"])
    elif m == "total":
        sgn = 1 if tw == "over" else -1
        close = sgn * ((hs + as_) - move["to"])
        open_ = sgn * ((hs + as_) - move["from"])
    else:
        won = (hs > as_) == (tw == "home")
        return {"follow": "W" if won else "L", "open_side": "W" if won else "L", "p_close": move["to"]}
    f = lambda v: "P" if v == 0 else ("W" if v > 0 else "L")
    return {"follow": f(close), "open_side": f(open_)}


def build_playbook(samples: list[dict]) -> list[dict]:
    """samples: {sport, market, size_ratio, tags[], follow, open_side, p_close?}. Rows per sport/market/tag."""
    groups = defaultdict(list)
    for s in samples:
        tagset = ["all"] + (s["tags"] or ["no_clear_cause"]) + (["big (1.5x threshold+)"] if s["size_ratio"] >= 1.5 else [])
        for t in tagset:
            groups[(s["sport"], s["market"], TAG_LABEL.get(t, t))].append(s)
    rows = []
    for (sport, market, tag), ss in sorted(groups.items()):
        w = sum(1 for s in ss if s["follow"] == "W")
        l = sum(1 for s in ss if s["follow"] == "L")
        ow = sum(1 for s in ss if s["open_side"] == "W")
        ol = sum(1 for s in ss if s["open_side"] == "L")
        n = w + l
        fw = round(100 * w / n, 1) if n else None
        note = []
        if n < PLAYBOOK_MIN_SAMPLES:
            note.append(f"insufficient data (n={n}, need {PLAYBOOK_MIN_SAMPLES})")
        if market == "moneyline" and ss:
            # a missing or NaN closing price must not print "nan%" on the Results page: average only usable values
            pcs = [v for v in (s.get("p_close", 0.5) for s in ss) if isinstance(v, (int, float)) and math.isfinite(v)]
            if pcs:
                note.append(f"followed side's average closing no-vig chance {100 * statistics.mean(pcs):.1f}%")
        else:
            if ow + ol:
                note.append(f"same side at the opening number won {100 * ow / (ow + ol):.1f}%")
            note.append("break-even at -110 is 52.4%")
        rows.append({"type": f"{market} move, {tag}", "sport": sport.upper(), "samples": n,
                     "follow_win_pct": f"{fw}%" if fw is not None else "",
                     "fade_win_pct": f"{round(100 - fw, 1)}%" if fw is not None else "",
                     "note": "; ".join(note)})
    return rows
