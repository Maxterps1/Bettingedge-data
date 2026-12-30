#!/usr/bin/env bash
# 2026-12-19: also commit the trial/sharp logs the backup jobs write (sharp_lines, trial_model_log, pick_signals, trial_shadow).
# 2026-12-21: replace git rebase (which failed on unstaged tracked files and binary .sqlite conflicts when workflows overlapped)
# with reset-and-overlay on origin/main + 4 push attempts with jitter, and stage all tracked state files backup jobs write.
# GitHub Actions only: commit changed feeds + manifest.json + engine tracking state as "locksAI bot", then push.
#   bash engine/ci/actions_commit.sh <job> "<commit message>"
# Rules: explicit paths only (never `git add -A`), manifest.py always runs, never force-push.
# Mode auto: stand down if the box pushed while this job ran. Mode on: keep our feeds, but if the box
# wrote engine tracking state meanwhile, keep the box's state (the box is the authority while it is alive).
set -uo pipefail
JOB="$1"; MSG="$2"
cd "${GITHUB_WORKSPACE:-.}"
FEEDS="games.json football_week.json lookahead.json odds_check.json injuries.json player_props.json model.json ufc.json moves.json public.json health.json results.json status.json picks.json pregame.json"
STATE="engine/state_stamp.json engine/history/tracking.sqlite engine/bets/bets.sqlite engine/bets/ufc_paper.json engine/alerts/bet_alerts_log.json engine/alerts/bet_alerts_state.json engine/alerts/sent_state.json engine/alerts/totals_leans_log.json engine/alerts/totals_spotlight_log.json engine/alerts/props_under_log.json engine/alerts/push_log.json engine/alerts/source_health_state.json engine/history/backup_lines.json.gz engine/history/source_status.json engine/history/last_coverage.json engine/history/playbook.json engine/history/pick_gates_last.json engine/history/trials_state.json engine/history/spotlight_trial_state.json engine/history/pinnacle_anchor.json engine/history/book_intel.json engine/history/player_value.json engine/history/weak_markets.json engine/picks-log engine/history/sharp_lines.sqlite engine/history/trial_model_log.sqlite engine/history/nba_context_shadow.sqlite engine/history/pick_signals.sqlite engine/history/trial_shadow.csv"
# weekly retune backup only: its outputs (model parameters, changelog, decision log, last-run status)
[ "$JOB" = "weekly-retune" ] && STATE="$STATE engine/calibration.json engine/CHANGELOG.md engine/history/retune_log.jsonl engine/history/weekly_retune_status.json engine/history/move_samples_backfill.jsonl"
# 2026-12-29: persist the remaining shared state. Dec 20 and Dec 27 backup retunes computed learning results,
# but those results were discarded because these files were not committed.
# 2026-12-29: append-only graded-results ledger and durable record-integrity alerts
STATE="$STATE engine/history/results_ledger.json engine/history/integrity_alerts.json engine/history/weekly_retune_summary.txt"
STATE="$STATE engine/history/learned_rules.json engine/history/learn_log.jsonl engine/history/market_rules.json engine/history/trial_log.jsonl engine/history/calibration_fit.json engine/history/calibration_block.json engine/history/totals_lean_rules.json engine/history/spotlight_rules.json"
# Derived from the committed sharp-lines database; save it on daily runs to limit repository growth.
case "$JOB" in nightly|midnight|weekly-retune) STATE="$STATE engine/history/odds_api_tracking.json";; esac
# 2026-12-29: shared Odds API credit ledger written by the Dec 30-31 boost
STATE="$STATE engine/history/odds_api_ledger.json"
FORCED="${LOCKSAI_FORCE:-false}"
MODE=$(python3 -c "import json;print(json.load(open('control.json')).get('actions_mode','auto'))" 2>/dev/null || echo auto)
STATE="$STATE engine/history/kenpom_shared.json"
(cd engine && timeout 60 python -c "from betting_model import kenpom; import sys; kenpom.export_shared(sys.argv[1])" ..) || echo "KenPom sharing failed (continuing)"
if [ -e results.json ]; then
  (cd engine && timeout 120 python -m betting_model.pinnacle_anchor --repo ..) || echo "Pinnacle test summary refresh failed (continuing)"
fi
START=$(git rev-parse HEAD)
out() { [ -n "${GITHUB_OUTPUT:-}" ] && echo "$1" >> "$GITHUB_OUTPUT"; return 0; }   # pushed=true|false|nochange for the phone-alert step

git fetch -q origin main || true
python engine/ci/guard_feeds.py --ref origin/main --repo . || true
(cd engine && timeout 120 python -m betting_model.top10 --repo ..) || echo "Top 10 refresh failed (continuing)"
STATE="$STATE engine/history/top10_shared.json.gz"
# Fallback for the separately scheduled pregame job: daily refresh or a missing pregame check.
if [ "$MODE" != "off" ] && [ -e pregame.json ]; then
  timeout 120 python engine/pregame_recheck.py --repo . --if-needed || echo "pregame fallback failed (manifest will report feed freshness)"
fi
python engine/manifest.py --repo . || exit 1
python engine/ci/validate_feeds.py --repo . || { echo "feed validation failed: nothing committed"; exit 1; }
git config user.name "locksAI bot"
git config user.email "locksai-bot@users.noreply.github.com"
for f in $FEEDS manifest.json $STATE; do [ -e "$f" ] && git add -- "$f"; done
if git diff --cached --quiet; then echo "no feed changes: nothing to commit"; out pushed=nochange; exit 0; fi
git commit -q -m "$MSG" || exit 1
OURS=$(git rev-parse HEAD)

for attempt in 1 2 3 4; do
  git fetch -q origin main
  if [ "$MODE" = "off" ]; then echo "control.json mode off: standing down, not pushing"; out pushed=false; exit 0; fi
  # 2026-12-22: a manual workflow_dispatch with force=true (LOCKSAI_FORCE=true, set by the workflow) pushes even if the box
  # pushed within the last 60 min, unless control.json is off. Scheduled auto runs keep standing down.
  if [ "$MODE" != "on" ] && [ "$FORCED" = "true" ]; then
    [ "$attempt" = 1 ] && echo "manual force=true (mode $MODE): pushing even if the box pushed recently"
  elif [ "$MODE" != "on" ]; then
    BOXAGE=$(git log -n 50 --format='%ct%x09%an' origin/main | python3 -c "import sys,time
for l in sys.stdin:
    t,_,a=l.rstrip('\n').partition('\t')
    if a!='locksAI bot': print(int((time.time()-int(t))/60)); break")
    if [ -n "$BOXAGE" ] && [ "$BOXAGE" -lt 60 ]; then echo "box pushed ${BOXAGE} min ago (mode $MODE): standing down, not pushing"; out pushed=false; exit 0; fi
  fi
  if [ "$(git rev-parse origin/main)" != "$START" ]; then
    FILES=$(git diff-tree --no-commit-id --name-only -r "$OURS")
    BOXSTATE=$(git log --format='' --name-only --author='^(?!locksAI bot).*$' --perl-regexp "$START..origin/main" -- engine/ 2>/dev/null | sort -u | tr '\n' ' ' || true)
    KEEP=""; for f in $FILES; do case " $BOXSTATE " in *" $f "*) ;; *) KEEP="$KEEP $f";; esac; done
    [ -n "$BOXSTATE" ] && echo "box wrote engine state meanwhile; keeping the box's: $BOXSTATE"
    KP=engine/history/kenpom_shared.json
    KP_REMOTE_NEWER=$(python3 - "$OURS" "$KP" <<'PY'
import json, subprocess, sys
def stamp(ref):
 try:
  return float(json.loads(subprocess.check_output(["git","show",ref+":"+sys.argv[2]],stderr=subprocess.DEVNULL)).get("updated_at_epoch") or 0)
 except Exception:
  return 0
print("1" if stamp("origin/main") > stamp(sys.argv[1]) else "0")
PY
)
    git reset --hard -q origin/main
    for f in $KEEP; do
      if [ "$f" = "$KP" ] && [ "$KP_REMOTE_NEWER" = "1" ]; then continue; fi
      if git cat-file -e "$OURS:$f" 2>/dev/null; then
        git checkout "$OURS" -- "$f"
      fi
    done
    python engine/ci/guard_feeds.py --ref origin/main --repo . || true
    (cd engine && timeout 120 python -m betting_model.top10 --repo ..) || echo "Top 10 refresh failed (continuing)"
    python engine/manifest.py --repo . >/dev/null
    for f in $KEEP $FEEDS manifest.json engine/history/top10_shared.json.gz; do [ -e "$f" ] && git add -- "$f"; done
    if ! git diff --cached --quiet; then
      git commit -q -m "$MSG" || { echo "recommit failed (attempt $attempt)"; sleep $((2 + RANDOM % 5)); continue; }
    fi
    START=$(git rev-parse origin/main); OURS=$(git rev-parse HEAD)
  fi
  if git push -q origin HEAD:main; then echo "pushed $(git rev-parse --short HEAD): $MSG"; out pushed=true; exit 0; fi
  echo "push attempt $attempt failed"
  sleep $((2 + RANDOM % 5))
done
echo "push failed after 4 attempts"; exit 1
