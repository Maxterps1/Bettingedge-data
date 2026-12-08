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
| locksai-midnight | 00:40 | refresh + live, then ci/early_picks.py writes picks.json ("source": "auto (github-actions)") if no card for today |
| locksai-nightly | 03:45 | backfill_boxscores, bets.py update, results.py settle (yesterday), refresh, live, tests. When the box is active it only warms the download cache |

Every job: gate (ci/gate.py), then ci/run_job.sh, then ci/actions_commit.sh (explicit paths, manifest.py, validation,
rebase, one retry, never force). status.json "source" says who wrote last: `github-actions` or `locksai-box`.

## State
Committed here: history/tracking.sqlite, bets/bets.sqlite, bets/ufc_paper.json, alerts/*state*/log json,
history/source_status.json, last_coverage.json, playbook.json, picks-log/, state_stamp.json.
Actions cache only (not committed): data_cache/, reports/, history/lines.sqlite.
The box exports its state here on every push (ci/box_push.sh) and adopts the Actions state when it comes back
(ci/box_pre.sh), so the win-loss record stays continuous.
