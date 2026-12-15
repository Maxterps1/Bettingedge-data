# locksAI GitHub Actions backup (engine/)

The locksAI box is the primary writer of the Betting Edge feeds. This folder is a copy of its model code plus the
small tracking state the scheduled jobs need, so GitHub Actions can keep the feeds fresh when the box is out of usage.

## Modes (control.json at the repo root)
- `auto` (default): a job writes only if no box commit landed on main in the last 90 minutes.
- `on`: jobs always run, even while the box pushes (set it when the box is about to run out). The box switches it back
  to `auto` by itself ("locksAI back online") once the backup has committed and the box pushes again (mode at least 2 h old).
- `off`: jobs never write.
Change it from the box: `python /workspace/betting-model/set_actions_mode.py on|auto|off "reason"`.

## Jobs (.github/workflows)
| Workflow | Schedule (PT) | Steps |
|---|---|---|
| locksai-hourly | :10 every hour | model refresh on PT hours 0,3,6,...,21 (run_daily, export_slate_games, source_audit), then monitor and bet_alerts |
| locksai-midnight | 00:40 | refresh + live, then ci/early_picks.py writes picks.json ("source": "github-backup", "card": "midnight") if no card for today |
| locksai-picks | ~10:35 AM (retry 11:05) | refresh + live, then ci/early_picks.py --card 10am writes the daily card ("source": "github-backup") unless the box posted today's card |
| locksai-nightly | 03:45 | backfill_boxscores, bets.py update, results.py settle (yesterday), refresh, live, tests. When the box is active it only warms the download cache |

Phone pushes (ci/ntfy.py, ntfy.sh): after a successful commit each job pushes BET ALERTS raised by that run (all jobs),
the backup picks card (midnight, picks) and a short results update (nightly), then commits alerts/push_log.json.
Broken-source phone alert (ci/ntfy.py health; hourly, midnight, picks, nightly; also when the feed commit had no
changes): one push per new problem when a data source's last successful fetch (engine/history/source_status.json) is
older than max(watchdog source limit, 6 h), or watchdog finds a CRITICAL item (not git "local commit not pushed").
One "recovered" push once the problem has stayed cleared for 2 h; a problem that comes back within 2 h is not pushed
again. Max 3 health pushes per run, the rest wait for the next run. Remembered in
engine/alerts/source_health_state.json (committed with the push log). No-op without NTFY_TOPIC; skipped while the box
committed in the last 90 min or actions_mode is off.
Pushes need the Actions secret NTFY_TOPIC (missing = skipped quietly) and happen only when the last box commit is at
least 90 minutes old, in every mode, so the owner never gets the same alert in chat and on the phone. Alerts follow
bet_alerts.py (thresholds, market-wide, unstarted, model must agree with a playbook move, or a medium-confidence value
spot). Backup picks follow the house rules in ci/early_picks.py (max 4, no started games, no book splits, no absurd or
off-consensus lines, totals Low at most, no -1.5 puck lines).

Catch-up (box): ci/box_pre.sh runs ci/catch_up.py after adopt: merges the backup's line snapshots
(history/backup_lines.json.gz, written by ci/lines_backup.py at the end of every job), imports and grades backup picks
and alerts (tracking.sqlite column "origin" = github-backup | locksai-box), and writes alerts/catch_up_summary.json
(offline window, pushes sent, open items to re-check, results graded, data gaps and failed sources).

Every job: gate (ci/gate.py), then ci/run_job.sh, then ci/actions_commit.sh (explicit paths, manifest.py, validation,
rebase, one retry, never force). status.json "source" says who wrote last: `github-actions` or `locksai-box`.

## State
Committed here: history/tracking.sqlite, bets/bets.sqlite, bets/ufc_paper.json, alerts/*state*/log json,
history/source_status.json, last_coverage.json, playbook.json, picks-log/, state_stamp.json.
Actions cache only (not committed): data_cache/, reports/, history/lines.sqlite.
The box exports its state here on every push (ci/box_push.sh) and adopts the Actions state when it comes back
(ci/box_pre.sh), so the win-loss record stays continuous.

## Self-learning and safety nets (added 2026-12-14)
- betting_model/learn.py: weekly walk-forward self-learning from every graded play (tracking.sqlite), pooled and per sport
  (NBA, NHL, NCAAB). Runs in ci/weekly_retune_job.sh (step "learn"). Rules go to history/learned_rules.json (state, synced
  both ways); pick_gates gate "learned": adopted rule = fail, probation rule = warn. Rollback when blocked plays beat kept
  plays after adoption. Decisions in history/learn_log.jsonl.
- locksai-hourly has a second cron at :40 that runs only when the feeds are 100+ min old (gate.py --stale-only), a safety
  net for GitHub's delayed or dropped :10 runs. Public repo: standard runners are free.
- All actions are pinned to commit SHAs (checkout v4.4.0, setup-python v5.6.0, cache v4.3.0). Workflow permissions are
  contents: write only (every other scope none). The only secret is NTFY_TOPIC (optional); the push uses GITHUB_TOKEN.
- watchdog.py: CRITICAL for daily picks / flagged plays unsettled 3+ days, WARN for any tracked row 36+ h past game day,
  WARN when self-learning is 9+ days old, WARN/CRITICAL for 2/3 consecutive failed runs of a backup workflow (public API).
