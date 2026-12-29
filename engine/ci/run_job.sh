#!/usr/bin/env bash
# The command sequence of each GitHub Actions fallback job (same steps as the box routines, minus chat messages).
#   BE_DATA_REPO=<data repo checkout> BE_PICKS_LOG=<repo>/engine/picks-log bash engine/ci/run_job.sh hourly|midnight|nightly|picks
# Every step fails soft (as on the box): a failed source leaves that feed as it was; validation happens before commit.
set -u
JOB="$1"
REPO="${BE_DATA_REPO:?set BE_DATA_REPO}"
cd "$(dirname "$0")/.." || exit 1          # engine/
export TZ=America/Los_Angeles
D=$(date +%F); Y=$(date -d yesterday +%F); H=$(date +%H)
PY=${PYTHON:-python}
step() { echo "::group::$*"; local t=$SECONDS; "$@"; local rc=$?; echo "-> exit $rc in $((SECONDS - t))s"; echo "::endgroup::"; return 0; }

keep_nonempty() {   # never replace a non-empty committed props/injuries feed with an empty one (cold cache, source outage)
  for f in player_props injuries; do
    $PY - "$REPO" "$f" <<'PY'
import json, subprocess, sys
repo, name = sys.argv[1], sys.argv[2]
key = {"player_props": "props", "injuries": "games"}[name]
try:
    new = json.load(open(f"{repo}/{name}.json")).get(key) or []
    old = json.loads(subprocess.run(["git", "-C", repo, "show", f"HEAD:{name}.json"], capture_output=True, text=True).stdout or "{}").get(key) or []
except Exception as e:
    print(f"keep_nonempty {name}: {e!r}"); sys.exit(0)
if not new and old:
    subprocess.run(["git", "-C", repo, "checkout", "HEAD", "--", f"{name}.json"])
    print(f"keep_nonempty: new {name}.json was empty, kept the committed one ({len(old)} rows)")
PY
  done
}
refresh() {   # the 3-hourly model refresh (box routine 4 / A refresh block)
  if [ ! -s data_cache/boxscores.sqlite ]; then step timeout 45m $PY backfill_boxscores.py; fi   # cold cache: props need box scores
  # run_daily.py rebuilds the Pacific today+tomorrow slate itself (export_slate_games.py at the end of its feed
  # block), so no second slate export here. If run_daily fails, the guard in actions_commit restores missing days.
  step $PY run_daily.py --date "$D" --log-paper --no-site --feed-dir "$REPO"
  step $PY source_audit.py --date "$D" --repo "$REPO"
  keep_nonempty
}
live() {      # the hourly monitor block
  step $PY monitor.py --out "$REPO"
  step timeout 180 $PY ci/reference_lines.py --repo "$REPO"     # Pinnacle/Bovada reference lines (2026-12-15)
  step $PY bet_alerts.py --repo "$REPO" --offline
}

case "$JOB" in
  hourly)
    if [ $((10#$H % 3)) -eq 0 ] || [ ! -f "reports/$D/all_markets_$D.csv" ] || [ "${FULL_REFRESH:-0}" = 1 ]; then refresh; fi
    live
    MSG="Automatic backup refresh $(date '+%-I:%M %p') PT (GitHub Actions backup)"
    ;;
  midnight)
    refresh
    live
    step $PY ci/early_picks.py --repo "$REPO" --picks-log "${BE_PICKS_LOG:-picks-log}" --card midnight
    MSG="Automatic backup refresh $(date '+%-I:%M %p') PT with an automatic early picks card (GitHub Actions backup)"
    ;;
  picks)        # daily ~9:35 AM PT card when the box has not posted one (gate checks picks.json first)
    refresh
    live
    step $PY ci/early_picks.py --repo "$REPO" --picks-log "${BE_PICKS_LOG:-picks-log}" --card 9am
    MSG="Automatic backup refresh $(date '+%-I:%M %p') PT with an automatic 9 AM picks card (GitHub Actions backup)"
    ;;
  nightly)
    step timeout 40m $PY backfill_boxscores.py
    step $PY bets.py update
    step $PY results.py settle --date "$Y" --out "$REPO"
    refresh
    live
    step $PY -m pytest -q tests
    MSG="Automatic nightly results update $(date '+%-I:%M %p') PT (GitHub Actions backup)"
    ;;
  warm)         # box is active: only keep the Actions download cache warm (no feeds, no state, no commit)
    step timeout 40m $PY backfill_boxscores.py
    step env LOCKSAI_WARM_KENPOM=1 $PY run_daily.py --date "$D" --no-feed --no-site
    echo "cache warmed"; exit 0
    ;;
  *) echo "unknown job $JOB"; exit 2;;
esac

step $PY ci/lines_backup.py export --repo "$REPO"      # line snapshots for the box's catch-up (no gap in move history)
$PY - <<PY
import json, datetime as dt
json.dump({"source": "github-actions", "at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "note": "who last wrote engine/ tracking state"}, open("state_stamp.json", "w"), indent=1)
PY
$PY ci/write_status.py --source github-actions --repo "$REPO" --message "$MSG"
echo "$MSG" > ci/.last_message
echo "job $JOB done"
