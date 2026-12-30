# Bettingedge-data Repository History Reset Plan

**Status:** Planned (no reset executed yet). Current size: ~391 MB (growing ~5–8 MB/day).
**Automated warning:** `watchdog.py` warns at **750 MB** and goes **CRITICAL** at **900 MB** (GitHub guidance is under 1 GB).

## Why the repo grows
Near-close snapshots (`closing.json`, `engine/history/backup_lines.json.gz`, `engine/history/tracking.sqlite`, and JSON feeds) are rewritten on every commit across hourly and pregame runs, accumulating git pack objects.

## When to run the reset
Execute when `watchdog.py` reports `>= 750 MB` (estimated ~2–3 months from Dec 29, 2026) and **before 900 MB**, during a quiet overnight window (e.g., 2:00–4:00 AM PT) when no games are tipping.

## Safe orphan-branch reset procedure (preserves 100% of current files, databases, and graded history)
1. **Backup locally first** (outside the repo, e.g. `/workspace/backups/bettingedge-data-pre-reset-YYYY-MM-DD/`):
   - Copy `/workspace/bettingedge-data-repo` working tree and `.git` bundle:
     `git -C /workspace/bettingedge-data-repo bundle create /workspace/backups/bettingedge-data-YYYY-MM-DD.bundle --all`
2. **Pause GitHub Actions backup workflows** briefly (or disable via GitHub UI / `gh workflow disable`) so no concurrent backup pushes race the force-push.
3. **Sync the box first**: run `bash /workspace/betting-model/ci/box_pre.sh` so the box has the latest tracking state.
4. **Create a single-commit orphan branch** from the current clean `main` working tree:
   ```bash
   cd /workspace/bettingedge-data-repo
   git checkout --orphan clean-main
   git add -A
   git commit -m "Reset git history to single snapshot (preserves all feeds, engine, and graded records)"
   git branch -D main
   git branch -m main
   git gc --aggressive --prune=now
   ```
5. **Verify repo size & integrity** before pushing:
   - `git count-objects -vH` (should drop from ~750+ MB to ~15–25 MB)
   - `python3 /workspace/betting-model/ci/validate_feeds.py --repo /workspace/bettingedge-data-repo`
   - `python3 -c "from betting_model import integrity; print(integrity.check_all())"` (must be `[]`)
6. **Force-push `main`** (requires explicit owner confirmation):
   `git push --force-with-lease origin main`
7. **Re-enable GitHub Actions workflows** and verify the next hourly run and `locksai.app` / `bettingedge.grok.me` load cleanly.
