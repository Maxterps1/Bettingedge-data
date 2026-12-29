#!/usr/bin/env python3
"""Make sure a picks.json with zero picks always carries a plain "no_bet_note" (added 2026-12-15, PICKS_FORMAT.md).
Called by box_push.sh only when the picks routine passes picks.json. Never touches a card that has picks.

  python ci/normalize_picks.py --repo DATA_REPO
"""
import argparse
import json
import sys
from pathlib import Path


def _atomic_write(path, text):
    """Write via a temp file and rename, so a crash or a concurrent reader never sees a half-written feed."""
    import os as _os
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    _os.replace(tmp, path)

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
from betting_model.feed import NO_BET_NOTE  # noqa: E402


def normalize(repo: Path) -> bool:
    p = repo / "picks.json"
    doc = json.loads(p.read_text())
    if isinstance(doc, dict) and doc.get("picks") == [] and not (doc.get("moneylines") or []) and not str(doc.get("no_bet_note") or "").strip():
        doc["no_bet_note"] = NO_BET_NOTE
        _atomic_write(p, json.dumps(doc, indent=2, ensure_ascii=False) + "\n")
        return True
    return False


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default="/workspace/bettingedge-data-repo")
    print("no_bet_note added" if normalize(Path(ap.parse_args().repo)) else "no_bet_note ok")
