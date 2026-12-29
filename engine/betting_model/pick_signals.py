"""Trial pick signals for every pick output (added 2026-12-15). Hooked into best_bets.build_candidates, which the 10 AM
card (ci/early_picks.py), the midnight card/parlay (parlay.py) and bet alerts (bet_alerts.py) all use.

Each candidate gets labeled signals and a trial ranking score; the old ranking (EV, then confidence) is kept as the
control. The control and trial rank of every candidate are logged (history/pick_signals.sqlite) and graded nightly by
model_trials.py; a signal whose boosted plays trail the rest is rolled back automatically (history/trials_state.json).

Signals (multipliers on EV for ranking only; gates and the EV bar are unchanged):
  sharp_pinnacle   EV of the pick priced against Pinnacle's no-vig line (free public reference lines in odds_check.json).
                   EV >= 0 vs Pinnacle: x1.15; worse than -3% vs Pinnacle: x0.85. No graded history yet (logging from Dec 15).
  soft_book_lag    our book hangs a number at least 0.5 better than Pinnacle's (spread/total): x1.10. History (Dec 3-14,
                   7 US books): stale numbers after a move beat the closing consensus 63-73% of the time (+0.8 to +1.0
                   points) in NBA/NCAAB; win-loss on those games was mixed (sample small).
  move_timing      predicted open-to-close spread move (NBA/NCAAB linear model, trained 2025-26, tested 2026-27): toward
                   the pick by 0.5+ = "bet now" x1.05; against by 0.5+ = "wait, the line may improve" (no boost).
                   Test: |pred| >= 1 called the direction 76% (NBA, 45 games) / 88% (NCAAB, 19 games), +1.6 / +3.0 pts.
  ncaab_tier       NCAAB mid-major x1.15 (backtest: mid-majors best at the opener). Low-major x1.0 (no boost: -0.6% at the
                   open, -6.1% vs close in the 2026-27 test), tagged ncaab_low_major_tracking so the weekly retune re-checks it.
  prob_calibration (2026-12-15, prob_calibration.py) p_calibrated = p_market + k*(p_blended - p_market), k fit per sport and market
                   group on 2025-26 and tested on 2026-27. Ranks by calibrated EV; plays still +EV after calibration are tagged
                   cal_keep, the rest cal_drop (only where k < 1). Which plays are posted is not changed.
Steam / reverse line moves / sharp-vs-public splits: tested as move predictors (191 games) and showed no signal for
spreads, and graded sharp-money moves won 39%, so they are not boosts (information only).
"""
from __future__ import annotations

import datetime as dt
import json
import re
import sqlite3
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
LOG_DB = ROOT / "history" / "pick_signals.sqlite"
STATE = ROOT / "history" / "trials_state.json"
SIGNALS = {
    "sharp_pinnacle": {"label": "Priced against Pinnacle's sharp line", "up": 1.15, "down": 0.85},
    "soft_book_lag": {"label": "Soft book lagging the sharp line", "up": 1.10},
    "move_timing": {"label": "Line-move prediction (bet now vs wait)", "up": 1.05},
    "ncaab_tier": {"label": "Small-college focus (mid-major NCAAB weighted up; low-major tracked only)", "mid": 1.15, "low": 1.0},
    "prob_calibration": {"label": "Calibrated win chance (model gap shrunk toward the market)"},
}
MOVE_COEF = {"nba": (-0.142, 0.104), "ncaab": (-0.094, 0.161)}     # move = a*gap + c (b2b/size terms ~0, dropped)
POINT_PROB = {"nba": 0.030, "ncaab": 0.030, "nfl": 0.030, "ncaaf": 0.025, "nhl": 0.0}   # prob per half-point x2
SHARP_BOOKS = {"pinnacle", "circa", "bookmaker", "cris"}
SOFT_LAG_MIN_EV = 0.02   # +2.0% EV vs Pinnacle no-vig fair price counts as soft-book price lag


def _fair_american(p: float) -> int:
    """No-vig fair probability -> rounded American odds (e.g. 0.339 -> +195, 0.60 -> -150)."""
    p = min(max(float(p), 0.01), 0.99)
    if p < 0.5:
        return int(round((1.0 - p) / p * 100))
    return -int(round(p / (1.0 - p) * 100))


def _is_soft_book(book: str | None) -> bool:
    b = str(book or "").strip().lower()
    return bool(b) and not any(s in b for s in SHARP_BOOKS)


def _state() -> dict:
    try:
        return json.loads(STATE.read_text())
    except Exception:
        return {}


def live(key: str, state: dict | None = None) -> bool:
    return (state if state is not None else _state()).get(key, {}).get("status", "trial") != "rolled back"


def _am(s):
    try:
        return float(str(s).replace("+", ""))
    except (TypeError, ValueError):
        return None


def _dec(a):
    return 1 + a / 100 if a > 0 else 1 + 100 / abs(a)


def _nv(a, b):
    if a is None or b is None or abs(a) < 100 or abs(b) < 100:
        return None
    pa, pb = 1 / _dec(a), 1 / _dec(b)
    return pa / (pa + pb)


def _num_tail(text):
    m = re.search(r"([+-]?\d+(?:\.\d+)?)\s*$", str(text or ""))
    return float(m.group(1)) if m else None


def _norm(s):
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


def pinnacle_prob(r: dict, odds: dict | None) -> tuple[float | None, float | None]:
    """(no-vig probability of the candidate's side from Pinnacle, Pinnacle's own number for that side)."""
    pin = next((x for x in (odds or {}).get("reference_lines") or [] if x.get("book") == "Pinnacle"), None)
    if not pin:
        return None, None
    away, _, home = str(r.get("matchup", "")).partition(" at ")
    side, mk, sp = str(r.get("side", "")), r.get("market"), str(r.get("sport", "")).lower()
    is_home = _norm(side) == _norm(home) or _norm(home).startswith(_norm(side)) or _norm(side).startswith(_norm(home))
    if mk == "moneyline":
        p = _nv(_am(pin.get("moneyline_home")), _am(pin.get("moneyline_away")))
        return (None, None) if p is None else ((p if is_home else 1 - p), None)
    if mk in ("spread", "puck line"):
        h = _num_tail(pin.get("spread"))
        ph = _nv(_am(pin.get("spread_odds")), _am(pin.get("spread_other_odds")))
        if h is None or ph is None:
            return None, None
        pin_line, p = (h, ph) if is_home else (-h, 1 - ph)
    elif mk == "total":
        t = _num_tail(pin.get("total"))
        po = _nv(_am(pin.get("over_odds")), _am(pin.get("under_odds")))
        if t is None or po is None:
            return None, None
        over = side.lower().startswith("over")
        pin_line, p = (t, po) if over else (t, 1 - po)
    else:
        return None, None
    lv = r.get("line_value")
    try:
        lv = float(lv)
    except (TypeError, ValueError):
        return None, pin_line
    # our number vs Pinnacle's: each point in our favour adds about POINT_PROB (spreads: +x for the side; totals: lower
    # over / higher under)
    gain = (lv - pin_line) if mk != "total" else ((pin_line - lv) if side.lower().startswith("over") else (lv - pin_line))
    k = POINT_PROB.get(sp, 0.03)
    return min(max(p + k * gain, 0.01), 0.99), pin_line


def score(r: dict, odds: dict | None, state: dict) -> dict:
    """Signals for one candidate; returns {"mult", "signals": [..], "notes": [..], "ev_vs_pinnacle"}."""
    from .odds import expected_value
    sp, mk, side = str(r.get("sport", "")).lower(), r.get("market"), str(r.get("side", ""))
    mult, sig, notes, ev_pin = 1.0, [], [], None
    # 1. sharp anchor (Pinnacle no-vig) and soft-book lag
    p_pin, pin_line = pinnacle_prob(r, odds)
    if p_pin is not None and r.get("price") is not None:
        ev_pin = round(expected_value(p_pin, float(r["price"]), float(r.get("p_push") or 0.0)), 4)
        notes.append(f"vs Pinnacle no-vig: {100 * p_pin:.0f}% fair, EV {100 * ev_pin:+.1f}% at {int(float(r['price'])):+d}")
        if live("sharp_pinnacle", state):
            if ev_pin >= 0:
                mult *= SIGNALS["sharp_pinnacle"]["up"]
                sig.append("sharp_pinnacle+")
            elif ev_pin < -0.03:
                mult *= SIGNALS["sharp_pinnacle"]["down"]
                sig.append("sharp_pinnacle-")
    line_lagged = False
    if pin_line is not None and mk in ("spread", "total") and r.get("line_value") is not None:
        lv = float(r["line_value"])
        better = (lv - pin_line) if mk == "spread" else ((pin_line - lv) if side.lower().startswith("over") else (lv - pin_line))
        if better >= 0.5:
            line_lagged = True
            notes.append(f"Soft-book lag: {r.get('book')} hangs {lv:+g} vs Pinnacle {pin_line:+g} ({better:g} pts better)"
                         if mk == "spread" else f"Soft-book lag: {r.get('book')} {lv:g} vs Pinnacle {pin_line:g} ({better:g} pts better)")
            if live("soft_book_lag", state):
                mult *= SIGNALS["soft_book_lag"]["up"]
                sig.append("soft_book_lag")
    if (not line_lagged and p_pin is not None and ev_pin is not None and ev_pin >= SOFT_LAG_MIN_EV
            and r.get("price") is not None and _is_soft_book(r.get("book"))):
        fair_am = _fair_american(p_pin)
        notes.append(f"Soft-book lag: {r.get('book')} {int(round(float(r['price']))):+d} vs Pinnacle fair {fair_am:+d} ({100 * ev_pin:+.1f}% vs sharp)")
        if live("soft_book_lag", state) and "soft_book_lag" not in sig:
            mult *= SIGNALS["soft_book_lag"]["up"]
            sig.append("soft_book_lag")
    # 2. line-move timing (spreads, NBA/NCAAB)
    if mk == "spread" and sp in MOVE_COEF and r.get("model_margin_home") is not None and r.get("line_value") is not None:
        away, _, home = str(r.get("matchup", "")).partition(" at ")
        is_home = _norm(side) == _norm(home)
        sh = float(r["line_value"]) if is_home else -float(r["line_value"])
        a, c = MOVE_COEF[sp]
        gap = max(-8.0, min(8.0, float(r["model_margin_home"]) + sh))   # clamp: huge gaps are usually bad data
        pred = a * gap + c                                               # predicted change of the home spread
        toward = -pred if is_home else pred
        if toward >= 0.5:
            notes.append(f"line-move model: expects about {toward:.1f} pts of movement toward this side, bet early")
            if live("move_timing", state):
                mult *= SIGNALS["move_timing"]["up"]
                sig.append("move_timing_now")
        elif toward <= -0.5:
            notes.append(f"line-move model: may move {abs(toward):.1f} pts away from this side's backers (a better number may come)")
            sig.append("move_timing_wait")
        r["move_pred_toward"] = round(toward, 2)
    # 3. NCAAB small-college focus
    if sp == "ncaab":
        try:
            from .ncaab_tiers import game_tier
            away, _, home = str(r.get("matchup", "")).partition(" at ")
            t = game_tier(home, away)
        except Exception:
            t = None
        if t:
            r["ncaab_tier"] = t
            if t == "mid" and live("ncaab_tier", state):
                mult *= SIGNALS["ncaab_tier"]["mid"]
                sig.append("ncaab_mid_major")
            elif t == "low":
                sig.append("ncaab_low_major_tracking")       # tracked as its own row, no ranking boost
    return {"mult": round(mult, 4), "signals": sig, "notes": notes, "ev_vs_pinnacle": ev_pin}


def calibrate_candidate(r: dict, state: dict) -> dict:
    """Calibration trial for one candidate: sets p_calibrated / ev_calibrated / cal_k on the row (always, so the control and the
    trial can be compared) and returns {"ev": calibrated EV if the trial is live and k < 1 else None, "signals", "note"}."""
    out = {"ev": None, "signals": [], "note": ""}
    try:
        from . import prob_calibration as pc
        from .odds import expected_value
        sp, mk = str(r.get("sport", "")).lower(), str(r.get("market", ""))
        pb, pm, price = r.get("p_blended"), r.get("p_market_fair"), r.get("price")
        if pb is None or pm is None or price is None:
            return out
        k = pc.k_for(sp, mk)
        p_push = float(r.get("p_push") or 0.0)
        scale = max(1e-6, 1 - p_push)           # the model and market numbers include the push share; calibrate on the no-push scale
        p_cal = float(pc.shrink(float(pb) / scale, float(pm) / scale, k)) * scale
        ev_cal = expected_value(p_cal, float(price), p_push)
        r["cal_k"], r["p_calibrated"], r["ev_calibrated"] = k, round(p_cal, 4), round(ev_cal, 4)
        if k < 1.0 and live("prob_calibration", state):
            out["ev"] = ev_cal
            out["signals"] = ["cal_keep" if ev_cal >= 0 else "cal_drop"]
            out["note"] = (f"calibrated win chance {100 * p_cal:.1f}% (blend {100 * float(pb):.1f}%), calibrated EV {100 * ev_cal:+.1f}%: "
                           + ("still positive after calibration" if ev_cal >= 0 else "the model-vs-market gap shrinks to little or nothing once calibrated"))
    except Exception:
        pass
    return out


def apply(cands: list[dict], odds_by: dict, norm, now: dt.datetime, record: bool = True) -> list[dict]:
    """Annotate, log, and re-rank candidates (trial). Control order = EV, then confidence (the old ranking)."""
    if not cands:
        return cands
    state = _state()
    for i, r in enumerate(cands):
        r["rank_control"] = i + 1
        try:
            s = score(r, odds_by.get(norm(r.get("matchup", ""))), state)
        except Exception as e:     # never break picks on a trial signal
            s = {"mult": 1.0, "signals": [], "notes": [f"trial signals skipped ({type(e).__name__})"], "ev_vs_pinnacle": None}
        _cal = calibrate_candidate(r, state)
        if _cal["signals"]:
            s["signals"] = list(s["signals"]) + _cal["signals"]
        if _cal["note"]:
            s["notes"] = list(s["notes"]) + [_cal["note"]]
        r["bet_timing"] = "now" if "move_timing_now" in s["signals"] else ("wait" if "move_timing_wait" in s["signals"] else "")
        r["trial_mult"] = s["mult"]
        r["trial_signals"] = ",".join(s["signals"])
        r["signal_notes"] = " | ".join(s["notes"])
        r["ev_vs_pinnacle"] = s["ev_vs_pinnacle"]
        base_ev = _cal["ev"] if _cal["ev"] is not None else float(r.get("ev_best") or 0)
        r["trial_score"] = round(base_ev * s["mult"], 5)
    order = sorted(cands, key=lambda r: (-r["trial_score"], -r["rank_control"] * 0))
    for i, r in enumerate(order):
        r["rank_trial"] = i + 1
    if record:
        try:
            log(order, now)
        except Exception:
            pass
    return order


def log(cands: list[dict], now: dt.datetime, db: Path | None = None) -> int:
    db = db or LOG_DB
    db.parent.mkdir(exist_ok=True)
    con = sqlite3.connect(db)
    con.execute("CREATE TABLE IF NOT EXISTS c (key TEXT PRIMARY KEY, date TEXT, sport TEXT, matchup TEXT, market TEXT, side TEXT, "
                "line_value REAL, price REAL, book TEXT, ev REAL, ev_vs_pinnacle REAL, signals TEXT, mult REAL, rank_control INT, "
                "rank_trial INT, first_seen TEXT, last_seen TEXT, tip TEXT, ncaab_tier TEXT, move_pred REAL)")
    ts = now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    n = 0
    for r in cands:
        tip = r.get("tip")
        tip_s = tip.isoformat() if hasattr(tip, "isoformat") else str(tip or "")
        date = str(r.get("date") or tip_s[:10])
        key = f"{date}|{r.get('matchup')}|{r.get('market')}|{r.get('side')}"
        old = con.execute("SELECT first_seen FROM c WHERE key=?", (key,)).fetchone()
        con.execute("INSERT OR REPLACE INTO c VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?,?)",
                    (key, date, str(r.get("sport", "")).lower(), r.get("matchup"), r.get("market"), r.get("side"),
                     _f(r.get("line_value")), _f(r.get("price")), r.get("book"), _f(r.get("ev_best")), _f(r.get("ev_vs_pinnacle")),
                     r.get("trial_signals", ""), _f(r.get("trial_mult")), r.get("rank_control"), r.get("rank_trial"),
                     old[0] if old else ts, ts, tip_s, r.get("ncaab_tier"), _f(r.get("move_pred_toward"))))
        n += 1
    con.commit()
    con.close()
    return n


def _f(v):
    try:
        return float(v)
    except (TypeError, ValueError):
        return None
