"""Immutable historical results ledger & cross-feed integrity checks (added 2026-12-29).

Prevents silent retroactive rewrites of already-graded records (e.g. when learned rules or sizing change)
and verifies that every record block in results.json is internally consistent and plausible.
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
TRACKED_SOURCES = ("daily_pick", "bet_alert", "locksai_flag")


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
        out[str(d["key"])] = {
            "source": str(d["source"] or ""),
            "date": str(d["date"] or ""),
            "sport": str(d["sport"] or ""),
            "market": str(d["market"] or ""),
            "result": str(d["result"] or ""),
            "units": round(float(d["units"] or 0.0), 4),
            "trial_keep": (None if not has_frozen or d.get("trial_keep") is None else int(d["trial_keep"])),
            "smg_keep": (None if not has_frozen or d.get("smg_keep") is None else int(d["smg_keep"])),
            "trial_stake": (None if not has_frozen or d.get("trial_stake") is None else round(float(d["trial_stake"]), 4)),
        }
    con.close()
    return out


def snapshot_ledger(db_path: Path | None = None, ledger_path: Path | None = None, reset: bool = False) -> dict:
    """Append newly-settled plays to the immutable ledger; never overwrites already-snapshotted keys unless reset=True."""
    db_path = Path(db_path or DB)
    ledger_path = Path(ledger_path or LEDGER_PATH)
    existing: dict[str, dict] = {}
    if not reset and ledger_path.exists():
        try:
            raw = json.loads(ledger_path.read_text())
            if isinstance(raw, dict) and isinstance(raw.get("plays"), dict):
                existing = raw["plays"]
        except Exception:
            existing = {}
    current = _db_settled_rows(db_path)
    added = 0
    for k, v in current.items():
        if k not in existing:
            existing[k] = v
            added += 1
    doc = {
        "version": 1,
        "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "count": len(existing),
        "plays": dict(sorted(existing.items())),
    }
    ledger_path.parent.mkdir(parents=True, exist_ok=True)
    tmp = ledger_path.with_suffix(".json.tmp")
    tmp.write_text(json.dumps(doc, indent=1, sort_keys=False) + "\n")
    tmp.replace(ledger_path)
    return {"total": len(existing), "added": added}


def check_ledger(db_path: Path | None = None, ledger_path: Path | None = None) -> list[str]:
    """Verify no already-settled play in the ledger disappeared or changed its result, units, or frozen trial fields."""
    db_path = Path(db_path or DB)
    ledger_path = Path(ledger_path or LEDGER_PATH)
    if not ledger_path.exists() or not db_path.exists():
        return []
    try:
        raw = json.loads(ledger_path.read_text())
        saved = raw.get("plays") if isinstance(raw, dict) else None
        if not isinstance(saved, dict):
            return ["results_ledger.json: malformed plays map"]
    except Exception as e:
        return [f"results_ledger.json unreadable: {e}"]
    current = _db_settled_rows(db_path)
    errs: list[str] = []
    for k, old in saved.items():
        cur = current.get(k)
        if cur is None:
            errs.append(f"settled play missing from tracking.sqlite: {k}")
            continue
        if cur["result"] != old.get("result"):
            errs.append(f"settled result mutated for {k}: {old.get('result')} -> {cur['result']}")
        if abs(float(cur["units"]) - float(old.get("units", 0.0))) > 0.0025:
            errs.append(f"settled units mutated for {k}: {old.get('units')} -> {cur['units']}")
        for fk in ("trial_keep", "smg_keep"):
            if old.get(fk) is not None and cur.get(fk) != old.get(fk):
                errs.append(f"frozen {fk} mutated for {k}: {old.get(fk)} -> {cur.get(fk)}")
        if old.get("trial_stake") is not None and cur.get("trial_stake") is not None:
            if abs(float(cur["trial_stake"]) - float(old["trial_stake"])) > 0.0025:
                errs.append(f"frozen trial_stake mutated for {k}: {old.get('trial_stake')} -> {cur.get('trial_stake')}")
        if len(errs) >= 25:
            errs.append("...more ledger violations truncated")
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
        errs.append(f"{label}: non-integer play counts")
        return
    if w + l + p != plays:
        errs.append(f"{label}: wins({w})+losses({l})+pushes({p}) != plays({plays})")
    if plays < 0 or w < 0 or l < 0 or p < 0:
        errs.append(f"{label}: negative counts")
    u = _parse_num(rec.get("units"))
    if u is not None and plays > 0 and abs(u) > max(plays * 10.0, 2.0):
        errs.append(f"{label}: implausible units {u} for {plays} plays")
    roi = _parse_num(rec.get("roi"))
    if plays > 0 and u is not None and roi is not None:
        staked = _parse_num(rec.get("staked_sized"))
        denom = staked if (staked and staked > 0 and str(rec.get("units_sized", "")) == str(rec.get("units", ""))) else float(plays)
        exp_roi = 100.0 * u / denom
        if abs(exp_roi - roi) > 0.35:
            errs.append(f"{label}: roi {roi}% != expected {exp_roi:.1f}% (units={u}, denom={denom})")
    cp = rec.get("clv_plays")
    if cp is not None:
        try:
            if int(cp) > plays or int(cp) < 0:
                errs.append(f"{label}: clv_plays({cp}) out of range for plays({plays})")
        except (TypeError, ValueError):
            errs.append(f"{label}: bad clv_plays {cp}")


def check_results_doc(doc: dict) -> list[str]:
    """Verify internal consistency and plausibility across scorecard, market_groups, model_compare, and trials."""
    if not isinstance(doc, dict):
        return ["results.json: not a dict"]
    errs: list[str] = []
    sc = (doc.get("scorecard") or {}).get("categories") or {}
    for k, cat in sc.items():
        if isinstance(cat, dict):
            _check_rec(f"scorecard.{k}.combined", cat.get("combined") or {}, errs)
            for sp, r in (cat.get("by_sport") or {}).items():
                _check_rec(f"scorecard.{k}.{sp}", r, errs)

    mg = doc.get("market_groups") or {}
    for grp_key, sc_key in (("daily_picks", "daily_picks"), ("flagged_plays", "locksai_flags")):
        grp = mg.get(grp_key)
        if not isinstance(grp, dict):
            continue
        st = grp.get("spreads_totals") or {}
        ml = grp.get("moneylines") or {}
        _check_rec(f"market_groups.{grp_key}.spreads_totals", st, errs)
        _check_rec(f"market_groups.{grp_key}.moneylines", ml, errs)
        sc_comb = (sc.get(sc_key) or {}).get("combined")
        if isinstance(sc_comb, dict):
            sum_plays = int(st.get("plays") or 0) + int(ml.get("plays") or 0)
            if sum_plays != int(sc_comb.get("plays") or 0):
                errs.append(f"market_groups.{grp_key} plays ({sum_plays}) != scorecard.{sc_key} ({sc_comb.get('plays')})")
            sum_u = (_parse_num(st.get("units")) or 0.0) + (_parse_num(ml.get("units")) or 0.0)
            sc_u = _parse_num(sc_comb.get("units")) or 0.0
            if abs(sum_u - sc_u) > 0.03:
                errs.append(f"market_groups.{grp_key} units ({sum_u:+.2f}) != scorecard.{sc_key} ({sc_u:+.2f})")

    mc = doc.get("model_compare") or {}
    for side in ("control", "trial"):
        blk = mc.get(side)
        if isinstance(blk, dict):
            comb = blk.get("combined") or {}
            _check_rec(f"model_compare.{side}.combined", comb, errs)
            by_sp = blk.get("by_sport") or {}
            sp_sum = sum(int((r or {}).get("plays") or 0) for r in by_sp.values())
            if by_sp and sp_sum != int(comb.get("plays") or 0):
                errs.append(f"model_compare.{side} by_sport plays ({sp_sum}) != combined ({comb.get('plays')})")
            for sp, r in by_sp.items():
                _check_rec(f"model_compare.{side}.{sp}", r, errs)
    if isinstance(mc.get("control"), dict) and isinstance(mc.get("trial"), dict):
        cp = int((mc["control"].get("combined") or {}).get("plays") or 0)
        tp = int((mc["trial"].get("combined") or {}).get("plays") or 0)
        if tp > cp:
            errs.append(f"model_compare.trial plays ({tp}) > control plays ({cp})")

    for item in ((doc.get("trials") or {}).get("items") or []):
        if isinstance(item, dict):
            key = item.get("key", "?")
            if isinstance(item.get("trial_rec"), dict) and item["trial_rec"].get("plays"):
                _check_rec(f"trials.{key}.trial_rec", item["trial_rec"], errs)
            if isinstance(item.get("control_rec"), dict) and item["control_rec"].get("plays"):
                _check_rec(f"trials.{key}.control_rec", item["control_rec"], errs)
    return errs


def check_all(repo_dir: Path | str | None = None, db_path: Path | None = None, ledger_path: Path | None = None) -> list[str]:
    errs: list[str] = []
    if repo_dir is not None:
        rp = Path(repo_dir) / "results.json"
        if rp.exists():
            try:
                errs.extend(check_results_doc(json.loads(rp.read_text())))
            except Exception as e:
                errs.append(f"results.json unreadable: {e}")
    errs.extend(check_ledger(db_path=db_path, ledger_path=ledger_path))
    return errs
