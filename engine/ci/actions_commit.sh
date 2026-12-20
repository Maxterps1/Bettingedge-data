#!/usr/bin/env bash
# 2026-12-19: also commit the trial/sharp logs the backup jobs write (sharp_lines, trial_model_log, pick_signals, trial_shadow);
# they were only synced by the box, so they stopped updating on GitHub when the box went offline.
# GitHub Actions only: commit changed feeds + manifest.json + engine tracking state as "locksAI bot", then push.
#   bash engine/ci/actions_commit.sh <job> "<commit message>"
# Rules: explicit paths only (never `git add -A`), manifest.py always runs, rebase before push, one retry, never
# force-push. Mode auto: stand down if the box pushed while this job ran. Mode on: keep our feeds, but if the box
# wrote engine tracking state meanwhile, keep the box's state (the box is the authority while it is alive).
set -uo pipefail
JOB="$1"; MSG="$2"
cd "${GITHUB_WORKSPACE:-.}"
FEEDS="games.json football_week.json lookahead.json odds_check.json injuries.json player_props.json model.json ufc.json moves.json public.json health.json results.json status.json picks.json pregame.json"
STATE="engine/state_stamp.json engine/history/tracking.sqlite engine/bets/bets.sqlite engine/bets/ufc_paper.json engine/alerts/bet_alerts_log.json engine/alerts/bet_alerts_state.json engine/alerts/sent_state.json engine/alerts/totals_leans_log.json engine/alerts/push_log.json engine/alerts/source_health_state.json engine/history/backup_lines.json.gz engine/history/source_status.json engine/history/last_coverage.json engine/history/playbook.json engine/history/pick_gates_last.json engine/history/trials_state.json engine/picks-log engine/history/sharp_lines.sqlite engine/history/trial_model_log.sqlite engine/history/pick_signals.sqlite engine/history/trial_shadow.csv"
# weekly retune backup only: its outputs (model parameters, changelog, decision log, last-run status)
[ "$JOB" = "weekly-retune" ] && STATE="$STATE engine/calibration.json engine/CHANGELOG.md engine/history/retune_log.jsonl engine/history/weekly_retune_status.json engine/history/move_samples_backfill.jsonl"
MODE=$(python3 -c "import json;print(json.load(open('control.json')).get('actions_mode','auto'))" 2>/dev/null || echo auto)
START=$(git rev-parse HEAD)
out() { [ -n "${GITHUB_OUTPUT:-}" ] && echo "$1" >> "$GITHUB_OUTPUT"; return 0; }   # pushed=true|false|nochange for the phone-alert step

git fetch -q origin main || true
python engine/ci/guard_feeds.py --ref origin/main --repo . || true
python engine/manifest.py --repo . || exit 1
python engine/ci/validate_feeds.py --repo . || { echo "feed validation failed: nothing committed"; exit 1; }
git config user.name "locksAI bot"
git config user.email "locksai-bot@users.noreply.github.com"
for f in $FEEDS manifest.json $STATE; do [ -e "$f" ] && git add -- "$f"; done
if git diff --cached --quiet; then echo "no feed changes: nothing to commit"; out pushed=nochange; exit 0; fi
git commit -q -m "$MSG" || exit 1
OURS=$(git rev-parse HEAD)

for attempt in 1 2; do
  git fetch -q origin main
  if [ "$MODE" != "on" ]; then
    BOXAGE=$(git log -n 50 --format='%ct%x09%an' origin/main | python3 -c "import sys,time
for l in sys.stdin:
    t,_,a=l.rstrip('\\n').partition('\\t')
    if a!='locksAI bot': print(int((time.time()-int(t))/60)); break")
    if [ -n "$BOXAGE" ] && [ "$BOXAGE" -lt 60 ]; then echo "box pushed ${BOXAGE} min ago (mode $MODE): standing down, not pushing"; out pushed=false; exit 0; fi
  fi
  if [ "$(git rev-parse origin/main)" != "$START" ]; then
    if ! git rebase -q -X theirs origin/main; then git rebase --abort 2>/dev/null; echo "rebase failed (attempt $attempt)"; continue; fi
    FILES=$(git diff-tree --no-commit-id --name-only -r "$OURS")
    BOXSTATE=$(git diff --name-only "$START" origin/main -- engine/)
    KEEP=""; for f in $FILES; do case " $BOXSTATE " in *" $f "*) ;; *) KEEP="$KEEP $f";; esac; done
    [ -n "$KEEP" ] && git checkout "$OURS" -- $KEEP
    TAKE=""; for f in $FILES; do case " $BOXSTATE " in *" $f "*) TAKE="$TAKE $f";; esac; done
    [ -n "$TAKE" ] && git checkout origin/main -- $TAKE
    [ -n "$BOXSTATE" ] && echo "box wrote engine state meanwhile; keeping the box's: $BOXSTATE"
    python engine/ci/guard_feeds.py --ref origin/main --repo . || true
    python engine/manifest.py --repo . >/dev/null
    git add -- $KEEP $TAKE manifest.json 2>/dev/null
    git diff --cached --quiet || git commit -q --amend --no-edit
    START=$(git rev-parse origin/main); OURS=$(git rev-parse HEAD)
  fi
  if git push -q origin HEAD:main; then echo "pushed $(git rev-parse --short HEAD): $MSG"; out pushed=true; exit 0; fi
  echo "push attempt $attempt failed"
done
echo "push failed twice"; exit 1
