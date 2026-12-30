#!/usr/bin/env python3
"""Union the shared Odds API boost ledger after a pregame push conflict (added 2026-12-29 audit).

On a conflict the workflow puts this run's files on top of origin/main. For the ledger that could drop slots or
credits another run recorded, or forget a detected monthly reset. This merges origin/main's ledger with this run's:
slots done are unioned, calls are unioned, credits are the larger count, a reset flag from either side is kept, and
the lowest recorded remaining is kept unless a reset was recorded.
  python ci/merge_odds_ledger.py --repo .
"""
from __future__ import annotations

import argparse
import json
import subprocess
from pathlib import Path

REL = "engine/history/odds_api_ledger.json"


def _load_ref(repo: Path, ref: str) -> dict:
    try:
        out = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{REL}"], capture_output=True, timeout=30)
        return json.loads(out.stdout.decode() or "{}") if out.returncode == 0 else {}
    except Exception:
        return {}


def merge(a: dict, b: dict) -> dict:
    out = dict(a)
    out.update({k: v for k, v in b.items() if k not in ("boost", "normal")})
    for sect in ("boost", "normal"):
        sa, sb = a.get(sect) or {}, b.get(sect) or {}
        m = {}
        for day in set(sa) | set(sb):
            da, db = sa.get(day) or {}, sb.get(day) or {}
            d = dict(da)
            d.update(db)
            if "slots_done" in da or "slots_done" in db:
                d["slots_done"] = sorted(set(da.get("slots_done") or []) | set(db.get("slots_done") or []))
            if "calls" in da or "calls" in db:
                seen, calls = set(), []
                for c in (da.get("calls") or []) + (db.get("calls") or []):
                    k = json.dumps(c, sort_keys=True)
                    if k not in seen:
                        seen.add(k)
                        calls.append(c)
                d["calls"] = calls
            if "credits" in da or "credits" in db:
                d["credits"] = max(int(da.get("credits") or 0), int(db.get("credits") or 0),
                                   sum(int(c.get("cost") or 0) for c in d.get("calls") or []))
            m[day] = d
        if m:
            out[sect] = m
    resets = [x for x in (a.get("reset_detected_at"), b.get("reset_detected_at")) if x]
    if resets:
        out["reset_detected_at"] = min(resets)
    rems = [int(x) for x in (a.get("remaining"), b.get("remaining")) if x is not None]
    if rems:
        out["remaining"] = max(rems) if resets else min(rems)
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=".")
    a = ap.parse_args()
    repo = Path(a.repo).resolve()
    p = repo / REL
    try:
        ours = json.loads(p.read_text()) if p.exists() else {}
    except Exception:
        ours = {}
    theirs = _load_ref(repo, "origin/main")
    if not theirs and not ours:
        print("merge_odds_ledger: no ledger")
        return 0
    merged = merge(theirs, ours)
    p.parent.mkdir(parents=True, exist_ok=True)
    p.write_text(json.dumps(merged, indent=1, sort_keys=True) + "\n")
    print("merge_odds_ledger: merged")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
