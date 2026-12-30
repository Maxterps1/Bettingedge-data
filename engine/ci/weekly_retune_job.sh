#!/usr/bin/env bash
# locksAI weekly retune (Sunday). Runs every step, logs each step's exit code and time, and never lets one failed
# step hide the others. Writes history/weekly_retune_status.json (kept in engine/ so it survives a box reset).
#
#   bash ci/weekly_retune_job.sh            # APPLY: adopt candidates that pass the gate (Sunday routine)
#   bash ci/weekly_retune_job.sh --dry-run  # no --apply anywhere, no push; playbook written to history/sandbox/
#   bash ci/weekly_retune_job.sh --actions [--dry-run]   GitHub Actions backup (locksai-weekly-retune): the checkout IS
#       the data repo, so the box-only steps box_pre (pull + adopt + catch-up) and box_push are skipped; the workflow
#       commits with engine/ci/actions_commit.sh instead.
#
# Steps: box_pre, rollback check, retune, learn (self-learning from graded plays), playbook backfill, tests,
# box_push (results.json health.json).
# Exit code: 0 if every step passed, 1 otherwise (the status file lists which step failed).
set -uo pipefail
BM="$(cd "$(dirname "$0")/.." && pwd)"
cd "$BM" || exit 1
PY=python3
command -v python3 >/dev/null 2>&1 || PY=python
APPLY="--apply"; PUSH=1; MODE="apply"; RUNNER="locksai-box"
for a in "$@"; do
  case "$a" in
    --dry-run) APPLY=""; PUSH=0; MODE="dry-run";;
    --actions) RUNNER="github-actions"; PUSH=0;;
    *) echo "weekly_retune_job: unknown argument $a"; exit 2;;
  esac
done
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

if [ "$RUNNER" = "locksai-box" ]; then
  step box_pre 25m bash "$BM/ci/box_pre.sh"
fi
step rollback_check 30m $PY weekly_retune.py --asof "$D" --rollback-check $APPLY
step retune 45m $PY weekly_retune.py --asof "$D" $APPLY
# trial guard (Dec 14 2026): injury / weather adjustments on trial vs the shadow control on games since the trial start
step trial_guard 15m $PY trial_guard.py --asof "$D" $APPLY
# 2026-12-15 model upgrade trials: refresh the book lead/lag report, then grade trials vs the old model (auto-rollback)
step book_intel 20m $PY -c "from betting_model import book_intel; book_intel.run()"
step model_trials 20m $PY -c "from betting_model import model_trials; print(model_trials.items())"
# 2026-12-15: probability calibration check (rows -> buckets, Brier / log loss / ECE, out-of-sample shrink fit, rollback), weak-market
# check (first-half lines, props) and the Pinnacle-as-anchor test (runs the real test once 14+ days of Pinnacle closes exist)
step calibration_rows 40m $PY calibration_backtest.py --asof "$D"
if [ "$MODE" = "dry-run" ]; then
  step calibration_fit 10m $PY -c "from betting_model import prob_calibration as pc; b = pc.build(write_fit=False); print(b['summary']['verdict'])"
else
  step calibration_fit 10m $PY -c "from betting_model import prob_calibration as pc; b = pc.build(); print(b['summary']['verdict']); print('rollback:', pc.check_rollback())"
fi
step weak_markets 30m $PY weak_markets_backtest.py --asof "$D"
if [ "$MODE" = "dry-run" ]; then
  step pinnacle_anchor 10m $PY -c "from betting_model import pinnacle_anchor as pa; print(pa.run(write=False))"
else
  step pinnacle_anchor 10m $PY -c "from betting_model import pinnacle_anchor as pa; print(pa.run())"
fi
# per-sport totals Under re-check on history (walk-forward model totals, then the strict out-of-sample rule test)
step totals_backtest 60m $PY totals_backtest.py --asof "$D" --sports nba,nhl,ncaab,nfl,ncaaf
if [ "$MODE" = "dry-run" ]; then
  step totals_under_backtest 15m $PY totals_under_backtest.py --asof "$D" --csv "reports/totals_backtest_$D.csv"
else
  step totals_under_backtest 15m $PY totals_under_backtest.py --asof "$D" --csv "reports/totals_backtest_$D.csv" --write-rules
fi
# spotlight Unders (select public-overs games): re-scores the trial and re-marks which sports may be shown live
if [ -z "$APPLY" ]; then
  step spotlight_backtest 30m $PY spotlight_backtest.py --asof "$D"
else
  step spotlight_backtest 30m $PY spotlight_backtest.py --asof "$D" --write-rules
fi
# self-learning from every graded play (walk-forward, rollback guard inside; writes history/learned_rules.json on apply)
if [ "$MODE" = "dry-run" ]; then
  step learn 10m $PY -m betting_model.learn --asof "$D"
else
  step learn 10m $PY -m betting_model.learn --asof "$D" --apply
fi
if [ "$MODE" = "dry-run" ]; then
  SB="$BM/history/sandbox/weekly_retune_dryrun_$D"; mkdir -p "$SB"
  cp -p history/playbook.json history/move_samples_backfill.jsonl "$SB"/ 2>/dev/null
  step playbook_backfill 45m env LOCKSAI_PLAYBOOK_OUT="$SB" $PY playbook_backfill.py --asof "$D"
else
  step playbook_backfill 45m $PY playbook_backfill.py --asof "$D"
fi
step tests 15m $PY -m pytest -q tests
if [ "$RUNNER" = "github-actions" ] && [ "$MODE" = "apply" ]; then
  # mark engine/ state as written by the backup, so the box's next box_pre adopts the retune result
  $PY - <<'PY'
import datetime as dt, json
json.dump({"source": "github-actions", "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "note": "who last wrote engine/ tracking state"}, open("state_stamp.json", "w"), indent=1)
PY
fi
write_status() {
{
  echo "{"
  echo "  \"asof\": \"$D\","
  echo "  \"mode\": \"$MODE\","
  echo "  \"runner\": \"$RUNNER\","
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
}
write_summary() {
  SUMMARY="$BM/history/weekly_retune_summary.txt"
  $PY - "$STATUS" "$SUMMARY" "$BM" <<'PY'
import json, sys
from pathlib import Path
st_path, out_path, bm = Path(sys.argv[1]), Path(sys.argv[2]), Path(sys.argv[3])
d = json.loads(st_path.read_text()) if st_path.exists() else {}
steps = d.get("steps") or []
passed = sum(1 for s in steps if s.get("exit") == 0)
failed = [s.get("step") for s in steps if s.get("exit") != 0]
status_word = "SUCCEEDED" if d.get("ok") else "FAILED"
parts = [f"locksAI weekly update ({d.get('asof', '?')}, {d.get('runner', '?')}): {status_word} ({passed}/{len(steps)} steps passed)."]
if failed:
    parts.append("Failed steps: " + ", ".join(failed) + ".")
try:
    lr = json.loads((bm / "history" / "learned_rules.json").read_text())
    parts.append(f"Self-learning saved {lr.get('updated')} ({len(lr.get('adopted') or {})} adopted, {len(lr.get('probation') or {})} on probation, {lr.get('n_plays', 0)} plays).")
except Exception:
    pass
try:
    cal = json.loads((bm / "calibration.json").read_text())
    nba_inj = (cal.get("nba") or {}).get("injury") or {}
    if nba_inj:
        parts.append(f"NBA injury model: {'adopted' if nba_inj.get('adopted') else 'info-only'} (k={nba_inj.get('k')}).")
except Exception:
    pass
out_path.write_text(" ".join(parts) + "\n")
print("weekly_retune_job: summary ->", out_path)
print(out_path.read_text().strip())
PY
}
# Publish this run's status and summary, including the test result, in the same commit.
write_status
write_summary
if [ $PUSH -eq 1 ]; then
  step box_push 10m bash "$BM/ci/box_push.sh" "Weekly retune check $D" results.json health.json
  if ! grep -q '=== \[box_push\] exit=0 ' "$LOG"; then
    write_status
    write_summary
  fi
fi
$PY -c "import json,sys; json.load(open('$STATUS'))" 2>/dev/null || echo "weekly_retune_job: status file is not valid JSON"
echo "weekly_retune_job: status -> $STATUS"
[ -f "reports/retune_${D}.md" ] && cat "reports/retune_${D}.md"
exit $FAILED
