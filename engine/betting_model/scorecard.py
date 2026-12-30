"""results.json 'scorecard' (added 2026-12-15): per-category records split by sport plus combined, CLV % (share of graded
plays that beat the closing number), edge-sized unit results next to flat 1u, and a status per category
("picks" = what locksAI recommends, "tracking only" = logged to learn from, not picks). Read straight from
history/tracking.sqlite, so it never changes the existing 'records' block.

Field layout (documented in PICKS_FORMAT.md):
  scorecard = {"note": str, "categories": {<key>: {"label", "status", "status_note", "combined": REC, "by_sport": {SPORT: REC}}}}
  REC = {"plays": int, "wins": int, "losses": int, "pushes": int, "units": "+1.23", "roi": "+4.5%",
         "clv_pct": "45%" | "", "clv_plays": int, "units_sized": "+0.80" | "", "staked_sized": "12.50" | ""}
"""
from __future__ import annotations

import json
import re
import sqlite3
from pathlib import Path

from . import sizing

ROOT = Path(__file__).resolve().parent.parent
DB = ROOT / "history" / "tracking.sqlite"
BETS_DB = ROOT / "bets" / "bets.sqlite"
PICKS_LOG = Path(__import__("os").environ.get("BE_PICKS_LOG", "/workspace/betting-picks-log"))

# tracking.sqlite source -> (scorecard key, label, status)
CATEGORIES = {
    "daily_pick": ("daily_picks", "Daily picks (9 AM and midnight cards)", "picks"),
    "bet_alert": ("bet_alerts", "Bet alerts", "picks"),
    "totals_lean": ("totals_leans", "Totals leans (Unders)", "tracking only"),
    "props_under_lean": ("props_unders", "Player props Unders", "tracking only"),
    "totals_spotlight_lean": ("spotlight_unders", "Spotlight Unders (trial: public-overs games)", "trial"),
    "props_spotlight_lean": ("props_spotlight_unders", "Star-player prop Unders in spotlight games", "tracking only"),
    "first_half_lean": ("first_half_leans", "College basketball first-half total leans (weak-market check)", "tracking only"),
    "locksai_flag": ("flagged_plays", "locksAI flagged plays (paper)", "tracking only"),
    "opening_value": ("opening_value_signals", "Opening-line value signals", "tracking only"),
    "big_move": ("move_signals", "Big line-move signals", "tracking only"),
}
STATUS_NOTE = {"picks": "Posted as picks.",
               "tracking only": "Tracking only, not picks: logged so locksAI can learn what works.",
               "trial": ("Trial lean, low confidence, not proven: shown live and compared against the broad totals "
                         "leans as the control; rolled back automatically if it does clearly worse.")}


def _sign(x: float, pct: bool = False) -> str:
    return f"{x:+.1f}%" if pct else f"{x:+.2f}"


def _rec(rows: list[dict]) -> dict:
    w = sum(r["result"] == "W" for r in rows)
    l = sum(r["result"] == "L" for r in rows)
    p = sum(r["result"] == "P" for r in rows)
    u = sum(float(r["units"] or 0) for r in rows)
    n = w + l + p
    clv_rows = [r for r in rows if r.get("clv") is not None]
    beat = sum(float(r["clv"]) > 0 for r in clv_rows)
    worse = sum(float(r["clv"]) < 0 for r in clv_rows)
    ties = sum(float(r["clv"]) == 0 for r in clv_rows)
    from .clv import row_clv_ev_pct
    ev_pcts = [v for v in (row_clv_ev_pct(r) for r in rows) if v is not None]
    sized = [r for r in rows if r.get("stake") is not None]
    out = {"plays": n, "wins": w, "losses": l, "pushes": p, "units": _sign(u), "roi": _sign(100 * u / n, True) if n else "",
           "clv_pct": f"{round(100 * beat / len(clv_rows))}%" if clv_rows else "", "clv_plays": len(clv_rows),
           "clv_pct_excl_ties": f"{round(100 * beat / (beat + worse))}%" if (beat + worse) else "",
           "clv_unchanged": ties,
           "avg_clv_ev_pct": round(sum(ev_pcts) / len(ev_pcts), 2) if ev_pcts else None,
           "units_sized": "", "staked_sized": ""}
    if sized:
        out["units_sized"] = _sign(sum(float(r["units"] or 0) * r["stake"] for r in sized))
        out["staked_sized"] = f"{sum(r['stake'] for r in sized):.2f}"
    return out


def _flag_ev() -> dict[int, tuple[float, float]]:
    try:
        c = sqlite3.connect(BETS_DB)
        return {int(i): (ev, pr) for i, ev, pr in c.execute("select id, model_ev, price from bets") if ev is not None}
    except Exception:
        return {}


def _pick_ev() -> dict[tuple[str, str], float]:
    """(date, lower game) -> units for logged daily picks: the pick's own 'units' field, else EV parsed from 'edge'."""
    out: dict[tuple[str, str], float] = {}
    if not PICKS_LOG.exists():
        return out
    for p in sorted(PICKS_LOG.glob("*.json")):
        try:
            d = json.loads(p.read_text())
        except Exception:
            continue
        if not isinstance(d, dict) or not isinstance(d.get("picks"), list):
            continue
        for k in d["picks"]:
            if not isinstance(k, dict):
                continue
            g = " ".join(str(k.get("game", "")).lower().split())
            u = None
            try:
                u = float(k["units"]) if k.get("units") else None
            except (TypeError, ValueError):
                u = None
            if u is None:
                m = re.search(r"EV about ([+-]?\d+(?:\.\d+)?)%", str(k.get("edge", "")))
                if m:
                    u = sizing.units_for(float(m.group(1)) / 100, k.get("price"))
            if u is not None:
                out[(str(d.get("date", "")), g)] = u
    return out


def load_rows(db: Path = DB) -> list[dict]:
    c = sqlite3.connect(db)
    c.row_factory = sqlite3.Row
    cols = {r[1] for r in c.execute("PRAGMA table_info(tracked)")}
    has_frozen = {"ev_value", "trial_keep", "smg_keep", "trial_stake", "trial_frozen_at"}.issubset(cols)
    extra = ", ev_value, trial_keep, smg_keep, trial_stake, trial_frozen_at" if has_frozen else ""
    rows = [dict(r) for r in c.execute(
        f"select source, date, sport, game, market, toward, line, price, clv, result, units, note{extra} from tracked "
        "where result in ('W','L','P')"
    )]
    c.close()
    flags, picks = _flag_ev(), _pick_ev()
    for r in rows:
        frozen = bool(has_frozen and r.get("trial_frozen_at"))
        if frozen:
            r["stake"] = r.get("trial_stake")
            r["ev_value"] = r.get("ev_value")
            continue
        r["stake"] = None
        r["ev_value"] = None
        if r["source"] == "locksai_flag":
            m = re.search(r"id (\d+)", str(r.get("note") or ""))
            if m and int(m.group(1)) in flags:
                ev, pr = flags[int(m.group(1))]
                r["stake"] = sizing.units_for(ev, pr, force=True)
                r["ev_value"] = ev
        elif r["source"] == "daily_pick":
            r["stake"] = picks.get((str(r["date"]), " ".join(str(r["game"]).lower().split())))
    return rows


def build(db: Path = DB) -> dict:
    rows = load_rows(db)
    cats = {}
    for src, (key, label, status) in CATEGORIES.items():
        rs = [r for r in rows if r["source"] == src]
        if not rs and src not in ("daily_pick", "bet_alert", "totals_lean", "props_under_lean", "totals_spotlight_lean", "props_spotlight_lean", "first_half_lean"):
            continue
        by = {}
        for sp in sorted({str(r["sport"] or "").upper() for r in rs} - {""}):
            by[sp] = _rec([r for r in rs if str(r["sport"] or "").upper() == sp])
        cats[key] = {"label": label, "status": status, "status_note": STATUS_NOTE[status], "combined": _rec(rs), "by_sport": by}
    note = ("CLV % = share of graded plays whose number or price beat the closing line (a faster sign of real edge than "
            "win-loss). units = flat 1 unit per play; Units if sized by edge = the same plays sized by edge (0.5u to 2u), blank when "
            "no edge was logged. Small samples: treat every record as early.")
    return {"note": note, "categories": cats}
