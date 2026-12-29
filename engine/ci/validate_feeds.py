#!/usr/bin/env python3
"""Validate every feed in the data repo with betting_model.feed (validate / validate_extra) before a commit.

  python ci/validate_feeds.py [--repo DATA_REPO]     exit 1 if any feed is invalid
"""
import argparse
import json
import os
import sys
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
from betting_model import feed  # noqa: E402

CORE = {"picks", "model", "games"}
EXTRA = {"injuries", "moves", "public", "results", "health", "player_props", "lookahead", "pregame", "closing"}


def check(repo: Path) -> dict:
    out = {}
    for p in sorted(repo.glob("*.json")):
        name = p.stem
        try:
            doc = json.loads(p.read_text())
        except Exception as e:
            out[p.name] = [f"invalid json: {e}"]
            continue
        if name in CORE:
            errs = feed.validate(name, doc)
        elif name in EXTRA:
            errs = feed.validate_extra(name, doc)
        else:   # odds_check, ufc, football_week, status, manifest: generic checks
            blob = json.dumps(doc)
            errs = []
            if isinstance(doc, dict) and not str(doc.get("updated_at", "")).endswith("Z"):   # every feed (manifest.json too) has a top-level updated_at ISO timestamp
                errs.append(f"{name}: updated_at")
            if feed._SECRETISH.search(blob):
                errs.append(f"{name}: secret-looking text")
            if "<" in blob:
                errs.append(f"{name}: HTML")
        out[p.name] = errs
    try:
        from betting_model import integrity
        ierrs = integrity.check_all(repo)
        if ierrs:
            out["results.json"] = list(out.get("results.json") or []) + ierrs
    except Exception as e:
        out["results.json"] = list(out.get("results.json") or []) + [f"integrity check error: {e}"]
    return out


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    a = ap.parse_args()
    res = check(Path(a.repo))
    bad = {k: v for k, v in res.items() if v}
    for k, v in res.items():
        print(f"{'OK ' if not v else 'BAD'} {k}" + ("" if not v else ": " + "; ".join(v[:5])))
    return 1 if bad else 0


if __name__ == "__main__":
    raise SystemExit(main())
