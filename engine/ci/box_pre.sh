#!/usr/bin/env bash
# Box routines, FIRST step: pull, then take over tracking state if GitHub Actions ran while the box was out.
set -uo pipefail
REPO="${BE_DATA_REPO:-/workspace/bettingedge-data-repo}"
git -C "$REPO" pull --rebase --autostash -q || echo "box_pre: pull failed (continuing with local copy)"
python3 /workspace/betting-model/ci/engine_sync.py adopt --repo "$REPO"
