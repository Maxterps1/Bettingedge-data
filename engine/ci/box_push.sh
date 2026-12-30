#!/usr/bin/env bash
# Box routines, LAST step: sync engine/ (code + tracking state), mark status.json source=locksai-box, manifest, validate,
# commit explicit paths as the box, push. If GitHub Actions pushed in between (backup mode "on"), rebase and keep the
# box's version of every file in the box commit. Then, if the backup was "on" and has run while the box was out,
# switch control.json back to "auto". Never force-pushes, never `git add -A`, never rewrites pushed commits.
#   bash /workspace/betting-model/ci/box_push.sh "<commit message>" [feed files ...]
# Default feed list = every feed except picks.json (only the picks routine passes picks.json).
set -uo pipefail
MSG="${1:?commit message}"; shift || true
REPO="${BE_DATA_REPO:-/workspace/bettingedge-data-repo}"
BM="$(cd "$(dirname "$0")/.." && pwd)"
if [ $# -gt 0 ]; then FEEDS="$*"; else
  FEEDS="games.json football_week.json lookahead.json odds_check.json injuries.json player_props.json model.json ufc.json moves.json public.json health.json results.json pregame.json closing.json"; fi
cd "$REPO" || exit 1
git pull --rebase --autostash -q || { git rebase --abort 2>/dev/null; echo "box_push: pull before commit failed, continuing"; }
case " $FEEDS " in *" picks.json "*) python3 "$BM/ci/normalize_picks.py" --repo "$REPO" || true;; esac   # zero picks: always a no_bet_note
case " $FEEDS " in *" results.json "*)
  (cd "$BM" && timeout 120 python3 -m betting_model.pinnacle_anchor --repo "$REPO") || echo "box_push: Pinnacle test summary refresh failed (continuing)";;
esac
python3 "$BM/ci/engine_sync.py" export --repo "$REPO"
python3 "$BM/ci/write_status.py" --source locksai-box --repo "$REPO" >/dev/null
# Only refresh reference lines when this push will publish odds_check.json.
case " $FEEDS " in *" odds_check.json "*)
  timeout 180 python3 "$BM/ci/reference_lines.py" --repo "$REPO" >/dev/null 2>&1 || echo "box_push: reference_lines failed (continuing)"   # 2026-12-15
;; esac
# Guard (same as the GitHub Actions backup): never publish feeds older than origin/main, missing a whole sport, or
# missing upcoming games of a sport on a Pacific date (e.g. a today-only games.json from run_daily.py).
git fetch -q origin main 2>/dev/null || true
python3 "$BM/ci/guard_feeds.py" --ref origin/main --repo "$REPO" || echo "box_push: guard_feeds failed (continuing)"
case " $FEEDS " in *" games.json "*)
  REPO_ABS="$(cd "$REPO" && pwd)"
  (cd "$BM" && timeout 120 python3 -m betting_model.top10 --repo "$REPO_ABS") || echo "box_push: Top 10 refresh failed (continuing)";;
esac
if [ -e pregame.json ]; then
  timeout 120 python3 "$BM/pregame_recheck.py" --repo "$REPO" --if-needed || echo "box_push: pregame fallback failed (manifest will report feed freshness)"
  case " $FEEDS " in *" pregame.json "*) ;; *) FEEDS="$FEEDS pregame.json";; esac
fi
python3 "$BM/manifest.py" --repo "$REPO"
python3 "$BM/ci/validate_feeds.py" --repo "$REPO" >/dev/null || { echo "box_push: feed validation failed, nothing committed"; exit 1; }
for f in $FEEDS status.json manifest.json; do [ -e "$f" ] && git add -- "$f"; done
# 2026-12-29: restore near-close free Pinnacle rows and Dec 30-31 Odds API boost rows if a sqlite copy lost them
python3 /workspace/betting-model/ci/pinnacle_near_close.py --repo "$REPO" --merge-only || true
python3 /workspace/betting-model/ci/odds_api_boost.py --repo "$REPO" --restore-only || true
git add -- engine
if git diff --cached --quiet; then
  echo "box_push: nothing to commit"
else
  git commit -q -m "$MSG" || exit 1
  BOXSHA=$(git rev-parse HEAD)
  if ! git push -q 2>/dev/null; then
    # someone (the backup) pushed meanwhile: replay the box commit on top, box wins every file it touched
    if ! git pull --rebase -X theirs -q; then git rebase --abort 2>/dev/null; echo "box_push: rebase failed, commit kept locally"; exit 1; fi
    FILES=$(git diff-tree --no-commit-id --name-only -r "$BOXSHA")
    git checkout "$BOXSHA" -- $FILES
    python3 "$BM/ci/guard_feeds.py" --ref origin/main --repo "$REPO" || echo "box_push: guard_feeds failed (continuing)"
    python3 "$BM/manifest.py" --repo "$REPO" >/dev/null
    git add -- $FILES manifest.json
    git diff --cached --quiet || git commit -q --amend --no-edit     # local, not yet pushed
    git push -q || { echo "box_push: PUSH FAILED twice, commit kept locally"; exit 1; }
  fi
  echo "box_push: pushed $(git rev-parse --short HEAD)"
fi
python3 "$BM/set_actions_mode.py" --auto-revert
