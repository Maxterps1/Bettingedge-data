#!/usr/bin/env bash
# locksAI weekly retune (Sunday). Runs every step, logs each step's exit code and time, and never lets one failed
# step hide the others. Writes history/weekly_retune_status.json (kept in engine/ so it survives a box reset).
#
#   bash ci/weekly_retune_job.sh            # APPLY: adopt candidates that pass the gate (Sunday routine)
#   bash ci/weekly_retune_job.sh --dry-run  # no --apply anywhere, no push; playbook written to history/sandbox/
#
# Steps: box_pre, rollback check, retune, playbook backfill, tests, box_push (results.json health.json).
# Exit code: 0 if every step passed, 1 otherwise (the status file lists which step failed).
set -uo pipefail
BM="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BM" || exit 1
PY=python3
command -v python3 >/dev/null 2>&1 || PY=python
APPLY="--apply"; PUSH=1; MODE="apply"
if [ "${1:-}" = "--dry-run" ]; then APPLY=""; PUSH=0; MODE="dry-run"; fi
D=$(TZ=America/Los_Angeles date +%F)
LOG="$BM/history/weekly_retune_job_${D}.log"
STATUS="$BM/history/weekly_retune_status.json"
mkdir -p "$BM/history"
: > "$LOG"
RESULTS=()
FAILED=0

step() {  # step <name> <timeout> <cmd...>
  local name="$1" tmo="$2"; shift 2
  local t0 rc
  t0=$(date +%s)
  echo "=== [$name] start $(TZ=America/Los_Angeles date '+%a %b %-d %-I:%M %p PT'): $*" | tee -a "$LOG"
  timeout "$tmo" "$@" >> "$LOG" 2>&1
  rc=$?
  local el=$(( $(date +%s) - t0 ))
  if [ $rc -eq 124 ]; then echo "=== [$name] TIMED OUT after ${el}s" | tee -a "$LOG"; fi
  echo "=== [$name] exit=$rc elapsed=${el}s" | tee -a "$LOG"
  RESULTS+=("{\"step\": \"$name\", \"exit\": $rc, \"seconds\": $el}")
  [ $rc -ne 0 ] && FAILED=1
  return 0
}

step box_pre 25m bash "$BM/ci/box_pre.sh"
step rollback_check 30m $PY weekly_retune.py --asof "$D" --rollback-check $APPLY
step retune 45m $PY weekly_retune.py --asof "$D" $APPLY
if [ "$MODE" = "dry-run" ]; then
  SB="$BM/history/sandbox/weekly_retune_dryrun_$D"; mkdir -p "$SB"
  cp -p history/playbook.json history/move_samples_backfill.jsonl "$SB"/ 2>/dev/null
  step playbook_backfill 45m env LOCKSAI_PLAYBOOK_OUT="$SB" $PY playbook_backfill.py --asof "$D"
else
  step playbook_backfill 45m $PY playbook_backfill.py --asof "$D"
fi
step tests 15m $PY -m pytest -q tests
if [ $PUSH -eq 1 ]; then
  step box_push 10m bash "$BM/ci/box_push.sh" "Weekly retune check $D" results.json health.json
fi

{
  echo "{"
  echo "  \"asof\": \"$D\","
  echo "  \"mode\": \"$MODE\","
  echo "  \"finished_at\": \"$(date -u +%Y-%m-%dT%H:%M:%SZ)\","
  echo "  \"ok\": $([ $FAILED -eq 0 ] && echo true || echo false),"
  echo "  \"log\": \"history/$(basename "$LOG")\","
  echo -n "  \"steps\": ["; (IFS=,; echo -n "${RESULTS[*]}"); echo "],"
  if [ -f "reports/retune_${D}.json" ]; then
    echo "  \"retune\": $(tr -d '\n' < "reports/retune_${D}.json")"
  else
    echo "  \"retune\": null"
  fi
  echo "}"
} > "$STATUS"
$PY -c "import json,sys; json.load(open('$STATUS'))" 2>/dev/null || echo "weekly_retune_job: status file is not valid JSON"
echo "weekly_retune_job: status -> $STATUS"
[ -f "reports/retune_${D}.md" ] && cat "reports/retune_${D}.md"
exit $FAILED
