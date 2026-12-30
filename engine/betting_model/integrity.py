"""Record integrity checks (added 2026-12-29).

Detects silent retroactive rewrites of already-graded history and disagreements between record blocks.
Integrity problems raise a loud, durable alert (watchdog CRITICAL, a health.json row, and the phone push that
forwards watchdog criticals). They never fail feed validation, so a false alarm cannot stop site updates.

Tolerances follow display rounding: units are shown to 2 decimals (+/-0.005), ROI to 1 decimal (+/-0.05 points),
and a sized record's stake total to 2 decimals. Pushes count as plays (0 units).
"""
from __future__ import annotations

import datetime as dt
import json
import math
import sqlite3
from pathlib import Path

from .config import ROOT

DB = ROOT / "history" / "tracking.sqlite"
LEDGER_PATH = ROOT / "history" / "results_ledger.json"
ALERTS_PATH = ROOT / "history" / "integrity_alerts.json"
KEEP_CLEARED_DAYS = 3
TRACKED_SOURCES = ("daily_pick", "bet_alert", "locksai_flag")
KNOWN_MARKETS = {"spread", "puck line", "total", "moneyline"}


def _parse_num(v) -> float | None:
    if v is None or v == "":
        return None
    try:
        f = float(str(v).replace("%", "").replace("+", "").strip())
        return f if math.isfinite(f) else None
    except (TypeError, ValueError):
        return None


def _db_settled_rows(db_path: Path) -> dict[str, dict]:
    if not db_path.exists():
        return {}
    con = sqlite3.connect(db_path)
    con.row_factory = sqlite3.Row
    cols = {r[1] for r in con.execute("PRAGMA table_info(tracked)")}
    has_frozen = {"trial_keep", "smg_keep", "trial_stake"}.issubset(cols)
    sel = ("SELECT key, source, date, sport, market, result, units"
           + (", trial_keep, smg_keep, trial_stake, trial_frozen_at" if has_frozen else "")
           + " FROM tracked WHERE result IN ('W','L','P') AND source IN ('daily_pick','bet_alert','locksai_flag')")
    out = {}
    for r in con.execute(sel):
        d = dict(r)
        frozen = has_frozen and d.get("trial_frozen_at")
        out[str(d["key"])] = {
            "source": str(d["source"] or ""),
            "date": str(d["date"] or ""),
            "sport": str(d["sport"] or ""),
            "market": str(d["market"] or ""),
            "result": str(d["result"] or ""),
            "units": round(float(d["units"] or 0.0), 4),
            "trial_keep": (int(d["trial_keep"]) if frozen and d.get("trial_keep") is not None else None),
            "smg_keep": (int(d["smg_keep"]) if frozen and d.get("smg_keep") is not None else None),
            "trial_stake": (round(float(d["trial_stake"]), 4) if frozen and d.get("trial_stake") is not None else None),
        }
    con.close()
    return out


def _read_ledger(ledger_path: Path) -> dict[str, dict] | None:
    if not ledger_path.exists():
        return {}
    try:
        raw = json.loads(ledger_path.read_text())
    except Exception:
        return None
    plays = raw.get("plays") if isinstance(raw, dict) else None
    return plays if isinstance(plays, dict) else None


def _write_ledger(ledger_path: Path, plays: dict[str, dict]) -> None:
    doc = {"version": 1, "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "count": len(plays), "plays": dict(sorted(plays.items()))}
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ledger_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    tmp.replace(ledger_path)


def merge_ledgers(a: dict[str, dict], b: dict[str, dict]) -> dict[str, dict]:
    """Union by key. For a key in both, keep the entry that already has frozen trial fields, else the first."""
    out = dict(a)
    for k, v in b.items():
        if k not in out:
            out[k] = v
        elif out[k].get("trial_keep") is None and isinstance(v, dict) and v.get("trial_keep") is not None:
            out[k] = v
    return out


def snapshot_ledger(db_path: Path | None = None, ledger_path: Path | None = None, reset: bool = False) -> dict:
    """Append newly settled plays. Existing entries are never overwritten (reset is only for tests/manual repair)."""
    db_path = Path(db_path or DB)
    ledger_path = Path(ledger_path or LEDGER_PATH)
    existing = {} if reset else (_read_ledger(ledger_path) or {})
    current = _db_settled_rows(db_path)
    added = 0
    for k, v in current.items():
        if k not in existing:
            existing[k] = v
            added += 1
        elif existing[k].get("trial_keep") is None and v.get("trial_keep") is not None \
                and existing[k].get("result") == v.get("result"):
            # entry copied in from a database without frozen fields: fill the frozen decision once
            existing[k] = dict(existing[k], **{f: v.get(f) for f in ("trial_keep", "smg_keep", "trial_stake")})
    _write_ledger(ledger_path, existing)
    return {"total": len(existing), "added": added}


def check_ledger(db_path: Path | None = None, ledger_path: Path | None = None) -> list[str]:
    db_path = Path(db_path or DB)
    ledger_path = Path(ledger_path or LEDGER_PATH)
    if not ledger_path.exists() or not db_path.exists():
        return []
    saved = _read_ledger(ledger_path)
    if saved is None:
        return ["The saved results ledger is unreadable"]
    current = _db_settled_rows(db_path)
    errs: list[str] = []
    for k, old in saved.items():
        if not isinstance(old, dict):
            continue
        cur = current.get(k)
        label = f"{old.get('date', '')} {old.get('sport', '')} {k}".strip()
        if cur is None:
            errs.append(f"A graded play disappeared from the tracking history: {label}")
            continue
        if cur["result"] != old.get("result"):
            errs.append(f"A graded result changed: {label}: {old.get('result')} -> {cur['result']}")
        try:
            if abs(float(cur["units"]) - float(old.get("units", 0.0))) > 0.0025:
                errs.append(f"Graded units changed: {label}: {old.get('units')} -> {cur['units']}")
        except (TypeError, ValueError):
            pass
        for fk, name in (("trial_keep", "trial decision"), ("smg_keep", "sport/market decision")):
            if old.get(fk) is not None and cur.get(fk) is not None and cur.get(fk) != old.get(fk):
                errs.append(f"frozen {fk} mutated: {label}: {old.get(fk)} -> {cur.get(fk)}")
        if old.get("trial_stake") is not None and cur.get("trial_stake") is not None:
            if abs(float(cur["trial_stake"]) - float(old["trial_stake"])) > 0.0025:
                errs.append(f"A frozen trial stake changed: {label}: {old.get('trial_stake')} -> {cur.get('trial_stake')}")
        if len(errs) >= 25:
            errs.append("...more ledger changes not listed")
            break
    return errs


def _check_rec(label: str, rec: dict, errs: list[str]) -> None:
    if not isinstance(rec, dict) or "plays" not in rec:
        return
    try:
        plays = int(rec.get("plays") or 0)
        w = int(rec.get("wins") or 0)
        l = int(rec.get("losses") or 0)
        p = int(rec.get("pushes") or 0)
    except (TypeError, ValueError):
        errs.append(f"{label}: play counts are not whole numbers")
        return
    if w + l + p != plays:
        errs.append(f"{label}: wins({w})+losses({l})+pushes({p}) != plays({plays})")
    if min(plays, w, l, p) < 0:
        errs.append(f"{label}: negative counts")
    u = _parse_num(rec.get("units"))
    if u is not None and plays > 0 and abs(u) > plays * 30.0 + 1.0:
        errs.append(f"{label}: implausible units {u} for {plays} plays")
    roi = _parse_num(rec.get("roi"))
    if plays > 0 and u is not None and roi is not None:
        sized = str(rec.get("units_sized", "") or "") == str(rec.get("units", "") or "") and str(rec.get("units_sized", "") or "") != ""
        staked = _parse_num(rec.get("staked_sized")) if sized else None
        if staked and staked > 0:
            denom = staked
            # stake total shown to 2 decimals
            tol = 0.05 + 100.0 * 0.005 / denom + 100.0 * abs(u) * 0.005 / (denom * denom) + 0.011
        else:
            denom = float(plays)
            tol = 0.05 + 100.0 * 0.005 / denom + 0.011
        exp_roi = 100.0 * u / denom
        if abs(exp_roi - roi) > tol:
            errs.append(f"{label}: ROI {roi}% does not match units {u} over {denom:g} staked ({exp_roi:.1f}%)")
    cp = rec.get("clv_plays")
    if cp not in (None, ""):
        try:
            if int(cp) > plays or int(cp) < 0:
                errs.append(f"{label}: closing-line sample {cp} is out of range for {plays} plays")
        except (TypeError, ValueError):
            errs.append(f"{label}: bad closing-line sample {cp}")


def unknown_markets(db_path: Path | None = None) -> list[str]:
    """Return sorted list of unfamiliar bet types in tracking.sqlite (not spread, total, or moneyline)."""
    from .clv import is_known_market
    db = Path(db_path) if db_path is not None else DB
    return sorted(m for m in _markets_in_db(db) if m and not is_known_market(m))


def check_warnings(db_path: Path | None = None) -> list[str]:
    """Non-blocking integrity warnings (e.g. unfamiliar bet types quietly grouped with spreads & totals)."""
    warns: list[str] = []
    unk = unknown_markets(db_path)
    if unk:
        warns.append(f"Unfamiliar bet type(s) in tracked results: {', '.join(unk)} (grouped with spreads & totals until explicitly supported)")
    return warns


def _markets_in_db(db_path: Path) -> set[str]:
    if not db_path.exists():
        return set()
    try:
        con = sqlite3.connect(db_path)
        out = {str(r[0] or "").lower() for r in con.execute(
            "SELECT DISTINCT market FROM tracked WHERE source IN ('daily_pick','locksai_flag') AND result IN ('W','L','P')")}
        con.close()
        return out
    except sqlite3.Error:
        return set()


def check_results_doc(doc: dict, db_path: Path | None = None) -> list[str]:
    if not isinstance(doc, dict):
        return ["results feed is not an object"]
    errs: list[str] = []
    sc = (doc.get("scorecard") or {}).get("categories") or {}
    if isinstance(sc, dict):
        for k, cat in sc.items():
            if isinstance(cat, dict):
                _check_rec(f"scorecard {k}", cat.get("combined") or {}, errs)
                for sp, r in (cat.get("by_sport") or {}).items():
                    _check_rec(f"scorecard {k} {sp}", r, errs)

    # A new market type is grouped with spreads & totals by design; only flag if grouping itself breaks.
    mg = doc.get("market_groups") or {}
    if isinstance(mg, dict):
        for grp_key, sc_key in (("daily_picks", "daily_picks"), ("flagged_plays", "locksai_flags")):
            grp = mg.get(grp_key)
            if not isinstance(grp, dict):
                continue
            st = grp.get("spreads_totals") or {}
            ml = grp.get("moneylines") or {}
            _check_rec(f"{grp_key} spreads & totals", st, errs)
            _check_rec(f"{grp_key} moneylines", ml, errs)
            sc_comb = (sc.get(sc_key) or {}).get("combined") if isinstance(sc, dict) else None
            if isinstance(sc_comb, dict) and "plays" in sc_comb:
                try:
                    sum_plays = int(st.get("plays") or 0) + int(ml.get("plays") or 0)
                    if sum_plays != int(sc_comb.get("plays") or 0):
                        errs.append(f"market_groups.{grp_key} plays ({sum_plays}) != scorecard.{sc_key} ({sc_comb.get('plays')})")
                    sum_u = (_parse_num(st.get("units")) or 0.0) + (_parse_num(ml.get("units")) or 0.0)
                    sc_u = _parse_num(sc_comb.get("units")) or 0.0
                    if abs(sum_u - sc_u) > 0.0151:
                        errs.append(f"{grp_key}: group units ({sum_u:+.2f}) != scorecard ({sc_u:+.2f})")
                except (TypeError, ValueError):
                    errs.append(f"{grp_key}: play counts are not whole numbers")

    mc = doc.get("model_compare") or {}
    if isinstance(mc, dict):
        for side in ("control", "trial"):
            blk = mc.get(side)
            if isinstance(blk, dict):
                comb = blk.get("combined") or {}
                _check_rec(f"model comparison {side}", comb, errs)
                by_sp = blk.get("by_sport") or {}
                if isinstance(by_sp, dict):
                    try:
                        sp_sum = sum(int((r or {}).get("plays") or 0) for r in by_sp.values())
                        if by_sp and sp_sum != int(comb.get("plays") or 0):
                            errs.append(f"model comparison {side}: sports add to {sp_sum}, combined says {comb.get('plays')}")
                    except (TypeError, ValueError):
                        pass
                    for sp, r in by_sp.items():
                        _check_rec(f"model comparison {side} {sp}", r, errs)
        try:
            tp = int(((mc.get("trial") or {}).get("combined") or {}).get("plays") or 0)
            cp = int(((mc.get("control") or {}).get("combined") or {}).get("plays") or 0)
            if tp > cp:
                errs.append(f"model_compare.trial plays ({tp}) > control plays ({cp})")
        except (TypeError, ValueError):
            pass
        live = mc.get("live_now")
        if isinstance(live, dict):
            for side in ("control", "live"):
                if isinstance(live.get(side), dict):
                    _check_rec(f"current model comparison {side}", (live[side].get("combined") or {}), errs)

    items = (doc.get("trials") or {}).get("items") if isinstance(doc.get("trials"), dict) else None
    for item in items or []:
        if isinstance(item, dict):
            key = item.get("key", "?")
            for rk in ("trial_rec", "control_rec"):
                if isinstance(item.get(rk), dict) and item[rk].get("plays"):
                    _check_rec(f"trial {key} {rk}", item[rk], errs)
    return errs


def check_all(repo_dir: Path | str | None = None, db_path: Path | None = None, ledger_path: Path | None = None) -> list[str]:
    errs: list[str] = []
    db_path = Path(db_path or DB)
    if repo_dir is not None:
        rp = Path(repo_dir) / "results.json"
        if rp.exists():
            try:
                errs.extend(check_results_doc(json.loads(rp.read_text()), db_path))
            except Exception as e:
                errs.append(f"results feed unreadable: {e}")
    errs.extend(check_ledger(db_path=db_path, ledger_path=ledger_path))
    return errs


def record_alerts(errs: list[str], alerts_path: Path | None = None, today: dt.date | None = None) -> list[dict]:
    """Durable alert list: a problem stays listed while present, and for KEEP_CLEARED_DAYS after it clears."""
    alerts_path = Path(alerts_path or ALERTS_PATH)
    today = today or dt.date.today()
    saved: list[dict] = []
    try:
        raw = json.loads(alerts_path.read_text())
        if isinstance(raw, list):
            saved = [a for a in raw if isinstance(a, dict)]
    except Exception:
        saved = []
    by_msg = {str(a.get("message")): a for a in saved}
    current = set(errs)
    for msg in current:
        a = by_msg.get(msg)
        if a is None:
            by_msg[msg] = {"message": msg, "first_seen": today.isoformat(), "last_seen": today.isoformat(), "active": True}
        else:
            a.update({"last_seen": today.isoformat(), "active": True})
    out = []
    for msg, a in by_msg.items():
        if msg not in current:
            a["active"] = False
            try:
                age = (today - dt.date.fromisoformat(str(a.get("last_seen"))[:10])).days
            except ValueError:
                age = 0
            if age > KEEP_CLEARED_DAYS:
                continue
        out.append(a)
    out.sort(key=lambda a: (not a.get("active"), str(a.get("first_seen"))), reverse=False)
    try:
        alerts_path.parent.mkdir(parents=True, exist_ok=True)
        tmp = alerts_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps(out, indent=1) + "\n")
        tmp.replace(alerts_path)
    except OSError:
        pass
    return out


def health_row(repo_dir: Path | str | None = None, db_path: Path | None = None, ledger_path: Path | None = None,
               alerts_path: Path | None = None, write: bool = True) -> dict:
    if repo_dir is None:
        import os
        cand = Path(os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
        repo_dir = cand if (cand / "results.json").exists() else None
    try:
        errs = check_all(repo_dir, db_path, ledger_path)
    except Exception as e:
        errs = [f"record integrity check could not run: {type(e).__name__}: {e}"]
    alerts = record_alerts(errs, alerts_path) if write else []
    recent = [a for a in alerts if not a.get("active")]
    if errs:
        note = f"{len(errs)} record integrity problem(s): " + "; ".join(errs[:3])
        status = "degraded"
    elif recent:
        note = f"No current problems; {len(recent)} cleared in the last {KEEP_CLEARED_DAYS} days"
        status = "ok"
    else:
        note = "Graded history and record blocks agree; no already-graded play changed"
        status = "ok"
    return {"name": "Record integrity check", "status": status, "last_ok": "", "note": note}
