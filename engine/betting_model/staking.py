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
import statistics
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
        caps.append(f"minimum {MIN_UNITS:.1f}u floor")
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
    note = f"Quarter-Kelly (reference only; tracked record uses flat 1u): {u:.2f}u ({100 * ev:+.1f}% EV at {price_txt}; raw quarter-Kelly {q:.2f}u; min {MIN_UNITS:.1f}u, max {MAX_UNITS:.1f}u"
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


def _pin_clv_pct(row, gs):
    try:
        from . import odds_api_tracking
        return odds_api_tracking.play_clv_pct(row, gs)
    except Exception:
        return None


def _pin_clv(row, gs):
    try:
        from . import odds_api_tracking
        return odds_api_tracking.play_clv(row, gs)
    except Exception:
        return None


CLV_POS_PTS = 0.25
CLV_NEG_PTS = -0.25
CLV_POS_PCT = 0.5
CLV_NEG_PCT = -0.5
UNIFIED_MIN_SAMPLE = 150     # unified CLV scorecard requires 150+ Pinnacle closes (matches 150-300+ play guidance)
CLV_UNIFIED_POS_PCT = 1.5    # pro-tier positive EV target (+1.5% to +3.0% vs no-vig close; learn.py protects at >0.0%)
CLV_UNIFIED_NEG_PCT = -4.5   # unchanged -110 line is -4.55% EV vs no-vig close


def _verdict(n_pin: int, avg: float | None, scope: str, unit: str = "points") -> tuple[str, str]:
    req = UNIFIED_MIN_SAMPLE if unit == "%_unified" else MIN_SAMPLE
    if n_pin < req:
        return "building sample", f"building sample (n={n_pin} of {req} with a Pinnacle close)"
    if avg is None:
        return "building sample", f"building sample (n={n_pin})"
    if unit == "%_unified":
        pos, neg = CLV_UNIFIED_POS_PCT, CLV_UNIFIED_NEG_PCT
    elif unit == "%":
        pos, neg = CLV_POS_PCT, CLV_NEG_PCT
    else:
        pos, neg = CLV_POS_PTS, CLV_NEG_PTS
    if avg >= pos:
        return "positive edge", "keep: positive CLV" if scope != "overall" else "positive edge"
    if avg <= neg:
        return "negative", ("watch/prune" if scope != "overall" else "negative: review for pruning")
    return "flat", "flat: keep watching" if scope != "overall" else "flat"


MARKET_LABELS = {"spread": "spreads", "total": "totals", "moneyline": "moneylines"}


def _unit(market: str) -> str:
    return "%" if market == "moneyline" else "points"


def _stats(values: list[float], unit: str | None) -> dict:
    beat = sum(x > 0 for x in values)
    worse = sum(x < 0 for x in values)
    ties = sum(x == 0 for x in values)
    mean = round(sum(values) / len(values), 2) if values and unit not in (None, "mixed") else None
    med = round(float(statistics.median(values)), 2) if values and unit not in (None, "mixed") else None
    return {"plays": len(values), "unit": unit, "average": mean, "median": med,
            "beat": beat, "worse": worse, "unchanged": ties,
            "beat_close_pct_excluding_ties": round(100 * beat / (beat + worse), 1) if beat + worse else None}


def _series(r: dict):
    pin = [x for x in r if x["pin"] is not None]
    fb = [x for x in r if x["pin"] is None and x["cons"] is not None]
    return ([x["pin"] for x in pin], [x["cons"] for x in fb])


def _headline_rows(rows: list[dict]) -> list[dict]:
    """Unified headline uses the overall record: daily picks + flagged plays. Bet alerts stay separate."""
    if not any(r.get("source") for r in rows):
        return rows
    return [r for r in rows if r.get("source") in HEADLINE_SOURCES]


def _series_pct(r: list[dict]):
    """Pinnacle-only, consensus when Pinnacle is missing, and consensus for every scored headline play.

    including_fallback is the consensus no-vig close for every play, the same method and play set as
    results.clv_ev_pct. It does not swap in the Pinnacle percent when a Pinnacle close exists.
    """
    h = _headline_rows(r)
    pin = [x["pin_pct"] for x in h if x.get("pin_pct") is not None]
    fb = [x["cons_pct"] for x in h if x.get("pin_pct") is None and x.get("cons_pct") is not None]
    allc = [x["cons_pct"] for x in h if x.get("cons_pct") is not None]
    return pin, fb, allc


def _units(rows) -> str:
    units = {_unit(r["market"]) for r in rows}
    markets = {r["market"] for r in rows}
    if len(units) > 1:
        return "mixed"
    if len(markets) > 1 and units:
        return "points"
    if units:
        return next(iter(units))
    return ""


def _fmt(v, unit) -> str:
    if v is None:
        return "n/a"
    return f"{v:+.2f}%" if unit == "%" else f"{v:+.2f} pts"


def _market_detail(rows: list[dict], market: str, scope: str) -> dict:
    pin, fb = _series(rows)
    unit = _unit(market)
    p, f, c = _stats(pin, unit), _stats(fb, unit), _stats(pin + fb, unit)
    status, verdict = _verdict(len(pin), p["average"] if p["average"] is not None else c["average"], scope, unit)
    return {"unit": unit, "graded": len(rows), "pinnacle": p, "consensus_fallback": f, "including_fallback": c,
            "status": status, "verdict": verdict}


def _mixed_verdict(details: dict, n_pin: int) -> tuple[str, str]:
    present = {m: d for m, d in details.items() if d["graded"]}
    eligible = {m: d for m, d in present.items() if d["pinnacle"]["plays"] >= MIN_SAMPLE}
    states = {d["status"] for d in eligible.values()}
    if not eligible:
        status = "building sample"
    elif len(states) > 1:
        status = "mixed"
    elif len(eligible) < len(present):
        status = "building sample"
    else:
        status = next(iter(states))
    parts = []
    for m, d in present.items():
        p = d["pinnacle"]
        if p["plays"]:
            parts.append(f"{MARKET_LABELS.get(m, m)} {_fmt(p['average'], d['unit'])} "
                         f"(median {_fmt(p['median'], d['unit'])}, {p['plays']} with a Pinnacle close: {d['status']})")
        else:
            parts.append(f"{MARKET_LABELS.get(m, m)}: no Pinnacle close yet")
    head = {"mixed": "mixed results by bet type",
            "building sample": "building sample by bet type",
            "positive edge": "positive edge in each bet type",
            "negative": "negative in each bet type: review",
            "flat": "flat in each bet type: keep watching"}.get(status, status)
    return status, head + ("; " + "; ".join(parts) if parts else f" (n={n_pin} of {MIN_SAMPLE} with a Pinnacle close)")


def _block(rows: list[dict], scope: str) -> dict:
    w = sum(r["result"] == "W" for r in rows)
    l = sum(r["result"] == "L" for r in rows)
    p = sum(r["result"] == "P" for r in rows)
    pin, fb = _series(rows)
    used = pin + fb
    markets = [m for m in MARKETS if any(r["market"] == m for r in rows)]
    mixed_scope = scope in ("overall", "sport") and len(markets) > 1
    unit = (_unit(markets[0]) if len(markets) == 1 else ("mixed" if markets else ""))
    # Different bet types are reported separately, even when both happen to be measured in points.
    ps, fs, us = _stats(pin, unit), _stats(fb, unit), _stats(used, unit)
    pin_p, fb_p, all_p = _series_pct(rows)
    ps_pct, fs_pct, us_pct = _stats(pin_p, "%"), _stats(fb_p, "%"), _stats(all_p, "%")
    u_status, u_verdict = _verdict(len(pin_p), ps_pct["average"] if ps_pct["average"] is not None else us_pct["average"], scope, "%_unified")
    avg_pin, avg_used = ps["average"], us["average"]
    details = {}
    if mixed_scope:
        details = {m: _market_detail([r for r in rows if r["market"] == m], m,
                                     "market" if scope == "overall" else "sport_market") for m in markets}
        status, verdict = _mixed_verdict(details, len(pin))
    elif scope == "overall" and len(markets) == 0:
        status, verdict = _verdict(0, None, scope)
    else:
        status, verdict = _verdict(len(pin), avg_pin if avg_pin is not None else avg_used, scope, unit)
    out = {
        "graded": len(rows), "wins": w, "losses": l, "pushes": p, "record": f"{w}-{l}-{p}",
        "graded_with_pinnacle_close": len(pin),
        "avg_clv_vs_pinnacle_close": avg_pin,
        "consensus_fallback_count": len(fb),
        "avg_consensus_clv_fallback": fs["average"],
        "clv_plays": len(used),
        "avg_clv_pts_or_prob": avg_used,
        "beat_pinnacle_close_pct": round(100 * sum(x > 0 for x in pin) / len(pin), 1) if pin else None,
        "beat_close_pct": round(100 * sum(x > 0 for x in used) / len(used), 1) if used else None,
        "status": status, "verdict": verdict,
        "clv_unit": unit,
        "median_clv_vs_pinnacle_close": ps["median"],
        "median_consensus_clv_fallback": fs["median"],
        "median_clv": us["median"],
        "beat_pinnacle_close_pct_excluding_ties": ps["beat_close_pct_excluding_ties"],
        "beat_close_pct_excluding_ties": us["beat_close_pct_excluding_ties"],
        "pinnacle_clv": ps,
        "consensus_fallback_clv": fs,
        "including_fallback_clv": us,
        "unified_clv_pct": {
            "unit": "%",
            "scale_note": "EV % vs no-vig close (unchanged -110 line is -4.55%, break-even 0.0%, pro target +1.5% to +3.0%)",
            "unchanged_minus110_baseline_pct": -4.55,
            "pinnacle": ps_pct,
            "consensus_fallback": fs_pct,
            "including_fallback": us_pct,
            "headline": "including_fallback",
            "headline_method": "consensus no-vig close for every daily pick and flagged play",
            "including_fallback_label": "Consensus close, all plays",
            "pinnacle_label": "Pinnacle close only",
            "consensus_fallback_label": "Consensus close, plays with no Pinnacle close",
            "play_set": "daily picks and flagged plays",
            "status": u_status,
            "verdict": u_verdict,
        },
    }
    if mixed_scope:
        out["by_market"] = details
    return out


HEADLINE_SOURCES = ("daily_pick", "locksai_flag")
_CLOSE_FIELDS = ("close_line", "close_price", "close_p")


def _attach_close_fields(plays: list[dict]) -> list[dict]:
    """Copy the saved consensus close (close_line, close_price, close_p) onto graded rows.

    scorecard.load_rows() does not select those columns, so without this the consensus percent
    CLV is rebuilt from point CLV and assumes a 50% close, which disagrees with the Results headline.
    """
    need = [r for r in plays if r.get("game") and r.get("source") and all(r.get(k) is None for k in _CLOSE_FIELDS)]
    if not need:
        return plays
    try:
        from . import tracking
        from .clv import normalize_market
        df = tracking.load()
    except Exception:
        return plays

    def num(x):
        try:
            if x is None or x != x:
                return None
            return round(float(x), 2)
        except (TypeError, ValueError):
            return None

    def key(r):
        return (str(r.get("source")), str(r.get("date"))[:10], str(r.get("game")).lower(),
                normalize_market(r.get("market")), str(r.get("toward")).lower(), num(r.get("line")), num(r.get("price")))

    idx: dict = {}
    for t in df.to_dict("records"):
        idx.setdefault(key(t), []).append(t)
    used: dict = {}
    out = []
    for r in plays:
        if r in need or (r.get("game") and r.get("source") and all(r.get(k) is None for k in _CLOSE_FIELDS)):
            k = key(r)
            matches = idx.get(k) or []
            if matches:
                t = matches[min(used.get(k, 0), len(matches) - 1)]
                used[k] = used.get(k, 0) + 1
                r = dict(r)
                for f in _CLOSE_FIELDS:
                    v = t.get(f)
                    r[f] = None if v is None or v != v else v
        out.append(r)
    return out


def clv_rows(plays: list[dict] | None = None, gs: list[dict] | None = None) -> list[dict]:
    plays = _graded_rows() if plays is None else plays
    plays = _attach_close_fields(list(plays))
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
        from .clv import row_clv_ev_pct
        out.append({"date": r.get("date"), "sport": _sport(r.get("sport")), "market": mk, "result": r.get("result"),
                    "source": r.get("source"),
                    "pin": _pin_clv(r, gs), "cons": cons,
                    "pin_pct": _pin_clv_pct(r, gs), "cons_pct": row_clv_ev_pct(r)})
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
    pin_u = ((overall.get("unified_clv_pct") or {}).get("pinnacle") or {})
    if isinstance(oa, dict):
        oa = dict(oa)
        oa["avg_clv_ev_pct_vs_pinnacle_close"] = pin_u.get("average")
        oa["pinnacle_clv_plays"] = pin_u.get("plays")
        oa["avg_clv_ev_pct_note"] = ("Same Pinnacle-only unified percent as overall.unified_clv_pct.pinnacle, "
                                    "on daily picks and flagged plays. graded_plays_with_pinnacle_close also counts bet alerts.")
    return {
        "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "note": ("Point closing-line value of graded locksAI plays (daily picks, bet alerts, flagged plays) vs the Pinnacle close "
                 "saved before the start; when no Pinnacle close was saved, the play is compared with the consensus closing "
                 "line. The unified percent headline (unified_clv_pct.including_fallback) is the consensus no-vig close "
                 "for every daily pick and flagged play, the same figure as results.clv_ev_pct. "
                 "unified_clv_pct.pinnacle is the Pinnacle-only subset, and unified_clv_pct.consensus_fallback is the "
                 "consensus subset with no Pinnacle close. Spread and total CLV in points, moneyline CLV in % at the close. "
                 "Different bet types are not averaged together; overall and by-sport verdicts use each bet type separately. "
                 "The beat-close rate excluding ties leaves out unchanged lines. "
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
        "reference_only": True,
        "tracked_record_stake": "flat 1 unit (suggested Kelly sizes are for reference only)",
        "method": "quarter Kelly (0.25 x full Kelly), 1 unit = 1% of bankroll; reference only (minimum 0.5u on qualifying plays)",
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


def _pct_text(st: dict) -> str:
    v = st.get("beat_close_pct_excluding_ties")
    rate = "n/a" if v is None else f"{v}%"
    return f"beat close excluding unchanged {rate} ({st.get('beat', 0)} better, {st.get('worse', 0)} worse, {st.get('unchanged', 0)} unchanged)"


def _summary_line(label: str, b: dict, indent: str = "  ") -> str:
    unit = b.get("clv_unit", "")
    base = f"{indent}{label}: {b['record']}, n={b['graded']}, Pinnacle n={b['graded_with_pinnacle_close']}"
    if unit == "mixed":
        return base + f", {_pct_text(b['pinnacle_clv'])} vs Pinnacle: {b['verdict']}"
    p = b.get("pinnacle_clv")
    if p is None:  # saved scorecard from before per-market reporting
        return base + f", avg CLV {b['avg_clv_pts_or_prob']}, beat {b['beat_close_pct']}%: {b['verdict']}"
    chosen = p if p["plays"] else b["consensus_fallback_clv"]
    source = "Pinnacle" if p["plays"] else "consensus fallback"
    return (base + f", {source} avg {_fmt(chosen['average'], unit)}, median {_fmt(chosen['median'], unit)}, "
            f"{_pct_text(chosen)}: {b['verdict']}")


def summary_text(sc: dict) -> str:
    o = sc["overall"]
    if "pinnacle_clv" not in o:
        L = [f"Pinnacle CLV scorecard: {o['graded']} graded plays, {o['graded_with_pinnacle_close']} with a Pinnacle close, "
             f"avg CLV vs Pinnacle {o['avg_clv_vs_pinnacle_close'] if o['avg_clv_vs_pinnacle_close'] is not None else 'n/a'}, "
             f"status: {o['verdict']}"]
    else:
        L = [f"Pinnacle CLV scorecard: {o['graded']} graded plays, {o['graded_with_pinnacle_close']} with a Pinnacle close, "
             f"consensus fallback {o['consensus_fallback_count']}, {_pct_text(o['pinnacle_clv'])} vs Pinnacle, "
             f"status: {o['verdict']}"]
    for spt, b in sc["by_sport"].items():
        if b["graded"]:
            L.append(_summary_line(spt, b))
            for m, d in (b.get("by_market") or {}).items():
                p = d["pinnacle"] if d["pinnacle"]["plays"] else d["consensus_fallback"]
                source = "Pinnacle" if d["pinnacle"]["plays"] else "consensus fallback"
                L.append(f"    {spt} {MARKET_LABELS.get(m, m)}: {source} avg {_fmt(p['average'], d['unit'])}, "
                         f"median {_fmt(p['median'], d['unit'])}, n={p['plays']}, {_pct_text(p)}: {d['verdict']}")
    for m, b in sc["by_market"].items():
        if b["graded"]:
            L.append(_summary_line(m, b))
    return "\n".join(L)


if __name__ == "__main__":
    print(summary_text(clv_scorecard()))
