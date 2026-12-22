"""Part 3 (2026-12-22): pro-grade proof (Pinnacle CLV scorecard) and conservative quarter-Kelly unit sizing.

Reads saved data only. Never calls The Odds API (0 credits).

kelly_units(prob, american_odds, confidence=None, risk_flag=False, sample_verified=True) -> dict
  b   = profit per 1 unit staked = odds / 100 when odds > 0, else 100 / |odds|   (decimal odds - 1)
  f*  = (b * p - (1 - p)) / b          full Kelly fraction of bankroll; f* <= 0 -> 0 units (no bet)
  units = round(0.25 * f* * 100, 2)    quarter Kelly, 1 unit = 1% of bankroll
  qualifying play: clamped to [0.5u, 2.0u]; extra cap 1.0u when confidence is low/lean, an injury or goalie risk
  is flagged, or the sport's Pinnacle CLV sample is unverified (< 30 graded plays with a Pinnacle close).

clv_scorecard() -> dict
  Graded locksAI plays (daily picks, bet alerts, flagged plays) with CLV vs the Pinnacle close (saved Odds API rows,
  odds_api_tracking.play_clv), falling back to the play's consensus closing line when no Pinnacle close was saved.
  Spread / total CLV in points; moneyline CLV in % expected value at the Pinnacle no-vig close. Overall, by sport and
  by market, with plain-English verdicts. Verdicts need >= 30 graded plays with a Pinnacle close.
"""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path

from .config import ROOT

KELLY_MULT = 0.25
BANKROLL_UNITS = 100.0
MIN_UNITS, MAX_UNITS = 0.5, 2.0
RISK_CAP_UNITS = 1.0
MIN_SAMPLE = 30
SPORTS = ("ncaab", "nba", "nhl", "nfl", "ncaaf", "ufc")
MARKETS = ("spread", "total", "moneyline")
TRACK_SOURCES = ("daily_pick", "bet_alert", "locksai_flag")
OA_TRACKING = ROOT / "history" / "odds_api_tracking.json"


# ----------------------------------------------------------------------------- quarter Kelly
def _am(v):
    try:
        f = float(str(v).replace("+", "").split()[0])
    except (TypeError, ValueError, IndexError):
        return None
    return f if abs(f) >= 100 else None


def profit_per_unit(american_odds) -> float | None:
    a = _am(american_odds)
    if a is None:
        return None
    return a / 100 if a > 0 else 100 / abs(a)


def full_kelly(prob: float, american_odds) -> float | None:
    b = profit_per_unit(american_odds)
    if b is None:
        return None
    return (b * prob - (1 - prob)) / b


def tier_for(units: float) -> str:
    if units <= 0:
        return "no bet"
    if units < 1.0:
        return "0.5u lean"
    if units < 1.5:
        return "1.0u standard"
    if units < 2.0:
        return "1.5u strong"
    return "2.0u max"


def kelly_units(prob, american_odds, confidence=None, risk_flag: bool = False, sample_verified: bool = True,
                qualifying: bool = True) -> dict:
    """Conservative quarter-Kelly units for one play. Never raises."""
    try:
        p = float(prob)
    except (TypeError, ValueError):
        p = float("nan")
    a = _am(american_odds)
    base = {"units": 0.0, "tier": "no bet", "quarter_kelly_units": 0.0, "ev_pct": None, "caps": []}
    if a is None or not (0 < p < 1):
        base["note"] = "Quarter-Kelly: 0.00u (missing probability or price)"
        return base
    b = profit_per_unit(a)
    ev = b * p - (1 - p)
    f = ev / b
    base["ev_pct"] = round(100 * ev, 2)
    price_txt = f"{a:+.0f}"
    if ev <= 1e-9 or not qualifying:
        why = "no positive edge" if f <= 0 else "did not clear every gate"
        base["note"] = f"Quarter-Kelly: 0.00u ({100 * ev:+.1f}% EV at {price_txt}; {why})"
        return base
    q = round(KELLY_MULT * f * BANKROLL_UNITS, 2)
    u = q
    caps = []
    if u < MIN_UNITS:
        u = MIN_UNITS
        caps.append(f"floor {MIN_UNITS:.1f}u")
    if u > MAX_UNITS:
        u = MAX_UNITS
        caps.append(f"capped at {MAX_UNITS:.1f}u")
    conf = str(confidence or "").strip().lower()
    reasons = []
    if conf in ("low", "low-medium"):
        reasons.append(f"confidence {conf}")
    if risk_flag:
        reasons.append("injury/goalie risk")
    if not sample_verified:
        reasons.append("Pinnacle CLV sample unverified")
    if reasons and u > RISK_CAP_UNITS:
        u = RISK_CAP_UNITS
    if reasons:
        caps.append(f"capped at {RISK_CAP_UNITS:.1f}u: " + ", ".join(reasons))
    u = round(u, 2)
    note = f"Quarter-Kelly: {u:.2f}u ({100 * ev:+.1f}% EV at {price_txt}; raw quarter-Kelly {q:.2f}u; max {MAX_UNITS:.1f}u"
    if caps:
        note += "; " + "; ".join(caps)
    note += ")"
    return {"units": u, "tier": tier_for(u), "quarter_kelly_units": q, "ev_pct": round(100 * ev, 2),
            "caps": caps, "note": note}


RISK_RE = re.compile(r"injuries: |goalie: check|gate injury: (?!college injury reports are limited)|gate goalie:|"
                     r"warn (injury|goalie)", re.I)


def risk_flagged(row: dict) -> bool:
    """True when a candidate row lists a named injury, an unconfirmed goalie, or a failed/warned injury or goalie gate."""
    txt = str(row.get("risks") or "")
    try:
        from . import pick_gates
        g = row.get("gates") or {}
        for name in ("injury", "goalie"):
            st = str((g.get(name) or {}).get("status", "")).lower()
            why = str((g.get(name) or {}).get("why", ""))
            if st in ("fail", "failed") or (st == "warn" and "college injury reports are limited" not in why):
                return True
        del pick_gates
    except Exception:
        pass
    return bool(RISK_RE.search(txt))


# ----------------------------------------------------------------------------- CLV scorecard
def _sport(s) -> str:
    s = str(s or "").lower()
    return {"ncaaf": "ncaaf", "cfb": "ncaaf", "ncaab": "ncaab", "cbb": "ncaab", "mma": "ufc"}.get(s, s)


def _market(m) -> str:
    m = str(m or "").lower()
    return "spread" if m in ("spread", "puck line", "puckline", "run line") else m


def _graded_rows() -> list[dict]:
    try:
        from . import shadow_trials
        return [r for r in shadow_trials.graded_rows() if r.get("source") in TRACK_SOURCES]
    except Exception:
        return []


def _pinnacle_games() -> list[dict]:
    try:
        from . import odds_api_tracking
        return odds_api_tracking.games()
    except Exception:
        return []


def _pin_clv(row, gs):
    try:
        from . import odds_api_tracking
        return odds_api_tracking.play_clv(row, gs)
    except Exception:
        return None


def _verdict(n_pin: int, avg: float | None, scope: str) -> tuple[str, str]:
    if n_pin < MIN_SAMPLE:
        return "building sample", f"building sample (n={n_pin} of {MIN_SAMPLE} with a Pinnacle close)"
    if avg is None:
        return "building sample", f"building sample (n={n_pin})"
    if avg >= 0.25:
        return "positive edge", "keep: positive CLV" if scope != "overall" else "positive edge"
    if avg <= -0.25:
        return "negative", ("watch/prune" if scope != "overall" else "negative: review for pruning")
    return "flat", "flat: keep watching" if scope != "overall" else "flat"


def _block(rows: list[dict], scope: str) -> dict:
    w = sum(r["result"] == "W" for r in rows)
    l = sum(r["result"] == "L" for r in rows)
    p = sum(r["result"] == "P" for r in rows)
    pin = [r["pin"] for r in rows if r["pin"] is not None]
    fb = [r["cons"] for r in rows if r["pin"] is None and r["cons"] is not None]
    used = pin + fb
    avg_pin = round(sum(pin) / len(pin), 2) if pin else None
    avg_used = round(sum(used) / len(used), 2) if used else None
    status, verdict = _verdict(len(pin), avg_pin if avg_pin is not None else avg_used, scope)
    return {
        "graded": len(rows), "wins": w, "losses": l, "pushes": p, "record": f"{w}-{l}-{p}",
        "graded_with_pinnacle_close": len(pin),
        "avg_clv_vs_pinnacle_close": avg_pin,
        "consensus_fallback_count": len(fb),
        "avg_consensus_clv_fallback": round(sum(fb) / len(fb), 2) if fb else None,
        "clv_plays": len(used),
        "avg_clv_pts_or_prob": avg_used,
        "beat_pinnacle_close_pct": round(100 * sum(x > 0 for x in pin) / len(pin), 1) if pin else None,
        "beat_close_pct": round(100 * sum(x > 0 for x in used) / len(used), 1) if used else None,
        "status": status, "verdict": verdict,
    }


def clv_rows(plays: list[dict] | None = None, gs: list[dict] | None = None) -> list[dict]:
    plays = _graded_rows() if plays is None else plays
    gs = _pinnacle_games() if gs is None else gs
    out = []
    for r in plays:
        mk = _market(r.get("market"))
        if mk not in MARKETS:
            continue
        cons = r.get("clv")
        try:
            cons = float(cons) if cons is not None else None
        except (TypeError, ValueError):
            cons = None
        out.append({"date": r.get("date"), "sport": _sport(r.get("sport")), "market": mk, "result": r.get("result"),
                    "pin": _pin_clv(r, gs), "cons": cons})
    return out


def clv_scorecard(plays: list[dict] | None = None, gs: list[dict] | None = None) -> dict:
    rows = clv_rows(plays, gs)
    overall = _block(rows, "overall")
    by_sport = {s: _block([r for r in rows if r["sport"] == s], "sport") for s in SPORTS}
    for s in sorted({r["sport"] for r in rows} - set(SPORTS) - {""}):
        by_sport[s] = _block([r for r in rows if r["sport"] == s], "sport")
    by_market = {m: _block([r for r in rows if r["market"] == m], "market") for m in MARKETS}
    by_sm = {}
    for s in by_sport:
        for m in MARKETS:
            sub = [r for r in rows if r["sport"] == s and r["market"] == m]
            if sub:
                by_sm[f"{s} {m}"] = _block(sub, "sport_market")
    oa = {}
    try:
        d = json.loads(OA_TRACKING.read_text())
        oa = {k: d.get(k) for k in ("games", "games_with_pinnacle_close", "graded_plays_with_pinnacle_close")}
    except Exception:
        oa = {}
    return {
        "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": ("Closing line value of graded locksAI plays (daily picks, bet alerts, flagged plays) vs the Pinnacle close "
                 "saved before the start; when no Pinnacle close was saved, the play's consensus closing line is used "
                 "(consensus_fallback_count). Spread and total CLV in points, moneyline CLV in % at the close. "
                 f"Verdicts need at least {MIN_SAMPLE} graded plays with a Pinnacle close; before that: building sample. "
                 "Judge a model by CLV over 150-300+ plays, not one week's win rate. Saved data only, no Odds API calls."),
        "min_sample": MIN_SAMPLE,
        "overall": overall,
        "by_sport": by_sport,
        "by_market": by_market,
        "by_sport_market": by_sm,
        "odds_api_tracking": oa,
        "staking": staking_rules(),
    }


def staking_rules() -> dict:
    return {
        "method": "quarter Kelly (0.25 x full Kelly), 1 unit = 1% of bankroll",
        "formula": "b = odds/100 for plus odds, else 100/|odds|; f* = (b*p - (1-p)) / b; units = round(25 * f*, 2) when EV is positive, else 0",
        "floor_units": MIN_UNITS, "max_units": MAX_UNITS, "risk_cap_units": RISK_CAP_UNITS,
        "risk_cap_when": "confidence low/lean, injury or goalie risk flagged, or sport Pinnacle CLV sample under 30",
    }


def sport_sample_verified(sport, scorecard: dict | None = None) -> bool:
    try:
        sc = scorecard or clv_scorecard()
        return int(sc["by_sport"].get(_sport(sport), {}).get("graded_with_pinnacle_close", 0)) >= MIN_SAMPLE
    except Exception:
        return False


def summary_text(sc: dict) -> str:
    o = sc["overall"]
    L = [f"Pinnacle CLV scorecard: {o['graded']} graded plays, {o['graded_with_pinnacle_close']} with a Pinnacle close, "
         f"avg CLV vs Pinnacle {o['avg_clv_vs_pinnacle_close'] if o['avg_clv_vs_pinnacle_close'] is not None else 'n/a'}, "
         f"consensus fallback {o['consensus_fallback_count']} (avg incl. fallback {o['avg_clv_pts_or_prob']}), "
         f"beat close {o['beat_close_pct']}%, status: {o['verdict']}"]
    for s, b in sc["by_sport"].items():
        if b["graded"]:
            L.append(f"  {s}: {b['record']}, n={b['graded']}, Pinnacle n={b['graded_with_pinnacle_close']}, "
                     f"avg CLV {b['avg_clv_pts_or_prob']}, beat {b['beat_close_pct']}%: {b['verdict']}")
    for m, b in sc["by_market"].items():
        if b["graded"]:
            L.append(f"  {m}: {b['record']}, n={b['graded']}, Pinnacle n={b['graded_with_pinnacle_close']}, "
                     f"avg CLV {b['avg_clv_pts_or_prob']}, beat {b['beat_close_pct']}%: {b['verdict']}")
    return "\n".join(L)

