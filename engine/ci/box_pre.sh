#!/usr/bin/env bash
# Box routines, FIRST step: pull, then take over tracking state if GitHub Actions ran while the box was out.
set -uo pipefail
REPO="${BE_DATA_REPO:-/workspace/bettingedge-data-repo}"
git -C "$REPO" pull --rebase --autostash -q || echo "box_pre: pull failed (continuing with local copy)"
python3 /workspace/betting-model/ci/engine_sync.py adopt --repo "$REPO"
# 2026-12-29: restore near-close free Pinnacle rows and Dec 30-31 Odds API boost rows if a sqlite copy lost them
python3 /workspace/betting-model/ci/pinnacle_near_close.py --repo "$REPO" --merge-only || true
python3 - <<'PY' || true
import sys
sys.path.insert(0, "/workspace/betting-model/ci"); sys.path.insert(0, "/workspace/betting-model")
import pinnacle_near_close as p, odds_api_boost as b
from pathlib import Path
repo = Path("/workspace/bettingedge-data-repo")
box = Path("/workspace/betting-model")
# copy side files into the box tree view by merging repo side files into the box database
import shutil
for sub in ("history/pinnacle_near_close",):
    src = repo / "engine" / sub
    if src.exists():
        (box / sub).mkdir(parents=True, exist_ok=True)
        for f in src.glob("*.jsonl"):
            shutil.copyfile(f, box / sub / f.name)
src = repo / "engine/history/odds_api_boost_rows.jsonl"
if src.exists():
    shutil.copyfile(src, box / "history/odds_api_boost_rows.jsonl")
print("box near-close rows restored:", p.merge_side_files(box))
print("box boost rows restored:", b.restore_boost_rows(box))
PY
python3 /workspace/betting-model/ci/odds_api_boost.py --repo "$REPO" --restore-only || true
# catch up on everything the backup did while the box was out (lines, grading, summary for locksAI to review)
python3 /workspace/betting-model/ci/lines_backup.py import-near-close --repo "$REPO" || echo "box_pre: near-close import failed (continuing)"
timeout 20m python3 /workspace/betting-model/ci/catch_up.py --repo "$REPO" || echo "box_pre: catch_up failed (continuing)"
