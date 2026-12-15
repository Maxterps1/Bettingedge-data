"""Spotlight Under leans (trial since 2026-12-15): the Under only in SELECT games where the public is most likely to pile
onto the Over (popular teams, national TV / primetime, outdoor football weather, heavy public over tickets or money, a
total that rose from the open). Score from spotlight.py; Under at the market total; skipped when locksAI's total is above
the market (the model disagrees). Low confidence, clearly labelled "trial".

LIVE vs TRACKING: a sport's spotlight leans are SHOWN (model.json totals_leans, status "trial ...") only when
history/spotlight_rules.json marks the sport trial_live (backtest not clearly worse than every Under) AND the weekly
control check in learn.py has not rolled the trial back (spotlight record clearly worse than the broad totals leans, the
control). Every spotlight candidate is logged either way (alerts/totals_spotlight_log.json, tracked as source
"totals_spotlight_lean", graded like any total) so the comparison keeps running.
"""
from __future__ import annotations

import datetime as dt
import json
import os
import sqlite3
from pathlib import Path
from zoneinfo import ZoneInfo

from . import spotlight
from .config import ROOT

PT = ZoneInfo("America/Los_Angeles")
LOG_FILE = ROOT / "alerts" / "totals_spotlight_log.json"
RULES_FILE = ROOT / "history" / "spotlight_rules.json"
STATE_FILE = ROOT / "history" / "spotlight_trial_state.json"
CONTROL = "totals_lean"          # the broad Under leans are the control the trial is measured against
TRIAL_SINCE = "2026-12-15"
ROLLBACK_MIN = 30                # graded trial plays in a sport before it can be rolled back
ROLLBACK_ROI_GAP = 5.0           # rolled back when trial ROI trails the control by this many points AND is below 0
SOURCE = "totals_spotlight_lean"
DEFAULT_MIN_SCORE = 2
STATUS = "trial: spotlight Under (public-overs game), low confidence, not proven"


def _f(x):
    try:
        return float(str(x).replace("%", "").strip())
    except (TypeError, ValueError):
        return None


def _norm(g) -> str:
    return " ".join(str(g).replace(" @ ", " at ").lower().split())


def _tip(s):
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=PT)


def load_rules(path: Path = RULES_FILE) -> dict:
    try:
        return json.loads(Path(path).read_text())
    except Exception:
        return {}


def sport_live(sport: str, rules: dict | None = None) -> bool:
    """Shown only if the backtest marked it trial_live and the weekly control check did not roll it back."""
    rules = load_rules() if rules is None else rules
    if not ((rules.get("sports") or {}).get(sport.lower()) or {}).get("trial_live"):
        return False
    st = load_state().get(sport.lower(), {})
    return st.get("status") != "rolled back"


def market_info(lines_db: Path | None = None) -> dict:
    """(sport, home lower) -> {open_total, total, over_tickets, over_money} from the newest Action Network snapshot."""
    p = lines_db or ROOT / "history" / "lines.sqlite"
    if not Path(p).exists():
        return {}
    try:
        con = sqlite3.connect(p)
        rows = con.execute("SELECT c.sport, c.home, c.open_total, c.total, c.total_over_tickets, c.total_over_money FROM cons c "
                           "JOIN (SELECT sport, an_id, max(ts) ts FROM cons GROUP BY sport, an_id) m "
                           "ON c.sport=m.sport AND c.an_id=m.an_id AND c.ts=m.ts").fetchall()
        con.close()
    except Exception:
        return {}
    return {(str(s).lower(), str(h).lower()): {"open_total": _f(o), "total": _f(t), "over_tickets": _f(tk), "over_money": _f(mn)}
            for s, h, o, t, tk, mn in rows}


def build(games_doc: dict, football_doc: dict | None, now: dt.datetime, minfo: dict | None = None,
          broadcasts: dict | None = None, rules: dict | None = None) -> list[dict]:
    """Every spotlight Under candidate (shown or not), as model.json totals_leans rows plus a private '_meta' dict."""
    rules = load_rules() if rules is None else rules
    minfo = market_info() if minfo is None else minfo
    out, seen = [], set()
    for g in list((games_doc or {}).get("games", [])) + list((football_doc or {}).get("games", [])):
        sp = str(g.get("sport", "")).lower()
        if sp not in spotlight.POPULAR or (sp, _norm(g.get("game"))) in seen:
            continue
        seen.add((sp, _norm(g.get("game"))))
        tip = _tip(g.get("tip_time"))
        mt, ml = _f(g.get("market_total")), _f(g.get("locksai_total"))
        if tip is None or tip <= now or mt is None:
            continue
        if ml is not None and ml > mt:            # the model's total is above the market: it disagrees with the Under
            continue
        away, _, home = str(g.get("game", "")).replace(" @ ", " at ").partition(" at ")
        mi = minfo.get((sp, home.strip().lower()), {})
        move = (mi["total"] - mi["open_total"]) if mi.get("total") is not None and mi.get("open_total") is not None else None
        bc = None
        if broadcasts is not None:
            bc = broadcasts.get((sp, _norm(g.get("game"))))
        else:
            try:
                bc = spotlight.live_broadcasts(sp, tip.astimezone(PT).date()).get(_norm(g.get("game")))
            except Exception:
                bc = None
        wx = spotlight.parse_weather_note(g.get("weather_note", "")) if sp in ("nfl", "ncaaf") else {}
        f = spotlight.score(sp, home.strip(), away.strip(), tip.astimezone(dt.timezone.utc), bc, wx,
                            mi.get("over_tickets"), mi.get("over_money"), move)
        need = ((rules.get("sports") or {}).get(sp) or {}).get("tracking_min_score", DEFAULT_MIN_SCORE)
        if f["score"] < max(int(need or DEFAULT_MIN_SCORE), DEFAULT_MIN_SCORE):
            continue
        why = [k for k in ("popular", "national", "primetime", "weather", "public", "moved_up") if f[k]]
        out.append({"sport": sp.upper(), "game": g["game"], "tip_time": g["tip_time"], "side": "Under", "line": f"{mt:g}",
                    "price": "-110", "book": "assumed -110 (under price not in feed)",
                    "model_total": f"{ml:.1f}" if ml is not None else "", "market_total": f"{mt:g}",
                    "gap": f"{mt - ml:.1f}" if ml is not None else "", "confidence": "low",
                    "status": f"{STATUS}; why: {', '.join(why)}",
                    "_meta": {**f, "live": sport_live(sp, rules)}})
    return out


def log(rows: list[dict], path: Path | None = LOG_FILE, now: dt.datetime | None = None) -> int:
    if path is None or not rows:
        return 0
    now = now or dt.datetime.now(dt.timezone.utc)
    try:
        doc = json.loads(Path(path).read_text())
    except Exception:
        doc = {}
    n = 0
    for r in rows:
        tip = _tip(r["tip_time"])
        day = tip.astimezone(PT).date().isoformat() if tip else str(r["tip_time"])[:10]
        k = f"{day}|{_norm(r['game'])}|under"
        if k in doc:
            continue
        doc[k] = {"date": day, "sport": r["sport"].lower(), "game": r["game"], "market": "total", "toward": "under",
                  "line": float(r["line"]), "price": -110.0, "bet": f"Under {r['line']}", "spotlight": r["_meta"],
                  "gap": _f(r["gap"]), "shown": bool(r["_meta"].get("live")),
                  "logged_at": now.astimezone(PT).isoformat(timespec="seconds")}
        n += 1
    if n:
        Path(path).parent.mkdir(parents=True, exist_ok=True)
        tmp = Path(str(path) + ".tmp")
        tmp.write_text(json.dumps(doc, indent=1))
        os.replace(tmp, path)
    return n


def import_rows(path: Path | None = None) -> int:
    from . import tracking
    try:
        doc = json.loads((path or LOG_FILE).read_text())
    except Exception:
        return 0
    n = 0
    for k, a in doc.items():
        if not isinstance(a, dict) or a.get("line") is None:
            continue
        n += tracking.add({"key": f"spot|{k}", "source": SOURCE, "date": str(a.get("date", ""))[:10],
                           "sport": a.get("sport", ""), "game": a.get("game", ""), "market": "total", "toward": "under",
                           "side_text": a.get("bet", ""), "line": float(a["line"]), "price": float(a.get("price") or -110),
                           "detected_at": a.get("logged_at", ""),
                           "tags": json.dumps({"gap": a.get("gap"), "spotlight": a.get("spotlight"), "shown": a.get("shown")}),
                           "note": "spotlight Under lean (trial)" if a.get("shown") else "spotlight Under lean (tracking only)"})
    return n


def load_state(path: Path | None = None) -> dict:
    try:
        return json.loads(Path(path or STATE_FILE).read_text())
    except Exception:
        return {}


def _rec(rows) -> dict:
    g = [r for r in rows if r["result"] in ("W", "L", "P")]
    w, l = sum(r["result"] == "W" for r in g), sum(r["result"] == "L" for r in g)
    units = 0.0
    for r in g:
        if r["result"] == "W":
            p = float(r["price"] or -110)
            units += (100 / -p) if p < 0 else p / 100
        elif r["result"] == "L":
            units -= 1
    n = w + l
    return {"plays": len(g), "wins": w, "losses": l, "units": round(units, 2),
            "roi": round(100 * units / len(g), 1) if g else None, "win_pct": round(100 * w / n, 1) if n else None}


def check_rollback(db: Path | None = None, path: Path | None = None, today: dt.date | None = None) -> dict:
    """Nightly: per sport, compare graded spotlight Unders (trial, since TRIAL_SINCE) with the broad totals leans
    (control) over the same dates. Roll a sport back (stop showing it; logging continues) when it has ROLLBACK_MIN+
    graded plays, trails the control's ROI by ROLLBACK_ROI_GAP+ points, and is losing. A rollback sticks until the
    weekly backtest re-marks the sport (manual reset). Returns the new state."""
    import pandas as pd
    from . import tracking
    db = Path(db or tracking.DB)
    if not db.exists():
        return load_state(path)
    con = sqlite3.connect(db)
    try:
        df = pd.read_sql("SELECT source, sport, date, price, result FROM tracked WHERE source IN (?, ?) AND date >= ?",
                         con, params=(SOURCE, CONTROL, TRIAL_SINCE))
    finally:
        con.close()
    state = load_state(path)
    now = (today or dt.date.today()).isoformat()
    for sp in sorted(set(df["sport"].str.lower()) | set(spotlight.POPULAR)):
        d = df[df["sport"].str.lower() == sp]
        trial = _rec(d[d["source"] == SOURCE].to_dict("records"))
        days = set(d[d["source"] == SOURCE]["date"])
        ctrl = _rec(d[(d["source"] == CONTROL) & d["date"].isin(days)].to_dict("records"))
        cur = state.get(sp, {})
        status = cur.get("status", "trial")
        why = cur.get("why", "")
        if status != "rolled back" and trial["plays"] >= ROLLBACK_MIN and trial["roi"] is not None and trial["roi"] < 0 \
                and (ctrl["roi"] is None or trial["roi"] < ctrl["roi"] - ROLLBACK_ROI_GAP):
            status, why = "rolled back", (f"{now}: trial ROI {trial['roi']}% over {trial['plays']} plays vs control "
                                          f"{ctrl['roi']}%; spotlight Unders no longer shown, still logged")
        state[sp] = {"status": status, "why": why, "trial": trial, "control": ctrl, "checked": now}
    p = Path(path or STATE_FILE)
    p.parent.mkdir(parents=True, exist_ok=True)
    tmp = Path(str(p) + ".tmp")
    tmp.write_text(json.dumps(state, indent=1))
    os.replace(tmp, p)
    return state
