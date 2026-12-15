#!/usr/bin/env bash
# Box routines, FIRST step: pull, then take over tracking state if GitHub Actions ran while the box was out.
set -uo pipefail
REPO="${BE_DATA_REPO:-/workspace/bettingedge-data-repo}"
git -C "$REPO" pull --rebase --autostash -q || echo "box_pre: pull failed (continuing with local copy)"
python3 /workspace/betting-model/ci/engine_sync.py adopt --repo "$REPO"
# catch up on everything the backup did while the box was out (lines, grading, summary for locksAI to review)
python3 /workspace/betting-model/ci/lines_backup.py import-near-close --repo "$REPO" || echo "box_pre: near-close import failed (continuing)"
timeout 20m python3 /workspace/betting-model/ci/catch_up.py --repo "$REPO" || echo "box_pre: catch_up failed (continuing)"
