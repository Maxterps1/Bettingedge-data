#!/usr/bin/env python3
"""Read-only watchdog: one pass over the whole backend, so a single step can replace several separate health checks.

  python watchdog.py [--repo /workspace/bettingedge-data-repo] [--json]

Checks: feed freshness vs cadence, git state of the data repo (uncommitted/unpushed, last commit age), the local-cache
source ages, team-name joins between feeds (the site matches on sport + both team names), the pick-import/settle path
(the bug that stops grading), the tracking backlog, calibration.json sanity + backup age + last retune, and the
monitor snapshot age (4-hour cadence since 2026-12-08). Writes reports/watchdog_latest.md and .json. Never pushes, never edits feeds or calibration.
Exit code 1 when any CRITICAL item exists (so a routine can alert), else 0.
"""
import argparse
import datetime as dt
import json
import re
import sqlite3
import subprocess
import sys
from pathlib import Path

from betting_model.config import REPORTS, ROOT

NOW = dt.datetime.now(dt.timezone.utc)
SOURCE_MAX_HOURS = {"Action Network": 4, "ESPN scoreboards": 4, "FanDuel": 6, "ESPN injury": 6, "BartTorvik": 12,
                    "MoneyPuck": 36, "Daily Faceoff": 12, "NBA official": 12, "stats.nba.com": 36, "ScoresAndOdds": 12,
                    "NHL official": 36, "ESPN UFC": 36, "Open-Meteo": 48, "ESPN box": 36, "ESPN game": 36,
                    "bettingedge": 24}
# Since 2026-12-08 the locksAI refresh runs every 4 hours (usage saving) and the GitHub Actions backup only steps in
# after 90 minutes without a locksAI push, so gaps of about 4 hours between updates are normal.
# Freshness limits in minutes: (warn, critical) = (4.5 h, 6 h) for every feed.
FRESH_WARN_MIN, FRESH_CRIT_MIN = 270, 360
UNSETTLED_H = 36                     # tracked rows this far past game day should be graded
LEARN_MAX_DAYS = 9                   # weekly self-learning (betting_model/learn.py) should have run within this
ACTIONS_REPO = "Maxterps1/Bettingedge-data"
ACTIONS_FAIL_WARN, ACTIONS_FAIL_CRIT = 2, 3   # consecutive failed runs of one backup workflow
FEEDS_CHECKED = ["games.json", "football_week.json", "odds_check.json", "injuries.json", "player_props.json",
                 "model.json", "ufc.json", "results.json", "moves.json", "public.json", "health.json"]


def norm(s: str) -> str:
    return re.sub(r"\s+@\s+", " at ", str(s)).strip().lower()


def add(items, level, area, msg):
    items.append({"level": level, "area": area, "msg": msg})


def check_feeds(repo: Path, items):
    docs = {}
    for f in FEEDS_CHECKED:
        p = repo / f
        if not p.exists():
            add(items, "CRITICAL", "feed", f"{f} missing")
            continue
        try:
            d = json.loads(p.read_text())
        except Exception as e:
            add(items, "CRITICAL", "feed", f"{f} is not valid JSON: {e}")
            continue
        docs[f] = d
        try:
            age = (NOW - dt.datetime.fromisoformat(d["updated_at"].replace("Z", "+00:00"))).total_seconds() / 60
        except Exception:
            add(items, "WARN", "feed", f"{f} has no usable updated_at")
            continue
        if age > FRESH_CRIT_MIN:
            add(items, "CRITICAL", "feed", f"{f} is {age / 60:.1f} h old (4-hour refresh; critical after {FRESH_CRIT_MIN / 60:g} h)")
        elif age > FRESH_WARN_MIN:
            add(items, "WARN", "feed", f"{f} is {age / 60:.1f} h old (4-hour refresh; warn after {FRESH_WARN_MIN / 60:g} h)")
    pk = repo / "picks.json"
    if pk.exists():
        d = json.loads(pk.read_text())
        from zoneinfo import ZoneInfo   # Pacific time with DST (a fixed UTC-8 offset was an hour off in summer)
        now_pt = dt.datetime.now(ZoneInfo("America/Los_Angeles"))
        today = now_pt.date().isoformat()
        if d.get("date") != today and now_pt.hour >= 11:
            add(items, "WARN", "picks", f"picks.json is for {d.get('date')}, not today ({today}) after 11 AM PT")
        elif d.get("date") != today and (now_pt.hour, now_pt.minute) >= (0, 50):
            add(items, "WARN", "picks", f"picks.json is still for {d.get('date')} at {now_pt:%-I:%M %p} PT: the midnight card ({today}) has not been posted (the site's Today tab would show yesterday's card until 10 AM)")
    return docs


REPO_SIZE_WARN_MB, REPO_SIZE_CRIT_MB = 750, 900   # GitHub asks repos to stay well under 1 GB; warn at 750 MB


def check_repo_size(repo: Path, items):
    """Snapshots (near_close gz, closing.json, backup_lines) are rewritten on every commit, so history grows by roughly
    5-8 MB a day while the pregame workflow snapshots (Dec 15 2026 audit). Warn early; the fix is an orphan-branch reset."""
    r = subprocess.run(["git", "-C", str(repo), "count-objects", "-v"], capture_output=True, text=True).stdout
    kb = sum(int(l.split(":")[1]) for l in r.splitlines() if l.split(":")[0] in ("size", "size-pack"))
    mb = kb / 1024
    if mb > REPO_SIZE_CRIT_MB:
        add(items, "CRITICAL", "repo", f"data repo is {mb:.0f} MB (limit guidance 1 GB): reset history to a single commit")
    elif mb > REPO_SIZE_WARN_MB:
        add(items, "WARN", "repo", f"data repo is {mb:.0f} MB and growing about 5-8 MB a day: plan a history reset before 900 MB")
    else:
        add(items, "INFO", "repo", f"data repo size {mb:.0f} MB (warn at {REPO_SIZE_WARN_MB} MB)")


def check_side_feeds_started(repo: Path, items):
    """Started or finished games must not stay in injuries / props / public / moves (pruned by feed.prune_started_feeds)."""
    try:
        from betting_model import feed
    except Exception:
        return
    tips = feed._board_tips(repo)
    for name, keys in (("public.json", ["games"]), ("moves.json", ["moves", "opening_value"])):
        p = repo / name
        if not p.exists():
            continue
        try:
            doc = json.loads(p.read_text())
        except ValueError:
            continue
        n = 0
        for k in keys:
            for r in doc.get(k) or []:
                t = feed._tip_any(r.get("tip_time"), NOW) or tips.get(feed._game_key(r.get("sport"), r.get("game")))
                if t is not None and t <= NOW:
                    n += 1
        if n:
            add(items, "WARN", "started", f"{name}: {n} row(s) for games that already started (pruned at the next refresh)")
    # Dec 22 2026: injuries.json / player_props.json keep today's started games until the end of the Pacific day (game
    # pages of live/final games show them). Only rows whose game tipped before today's Pacific midnight are stale.
    try:
        from betting_model import side_feeds
        tips = side_feeds.tip_map(repo)
        start = side_feeds.pt_day_start(NOW)
        for name, key in side_feeds.SIDE.items():
            doc = docs_side = None
            p = repo / name
            if not p.exists():
                continue
            try:
                doc = json.loads(p.read_text())
            except ValueError:
                continue
            n = 0
            for r in doc.get(key) or []:
                t = side_feeds._row_tip(r, tips, NOW)
                if t is not None and t < start:
                    n += 1
            if n:
                add(items, "WARN", "started", f"{name}: {n} row(s) for games from an earlier Pacific day (dropped at the next refresh)")
    except Exception:
        pass


def check_names(docs, items, repo: Path | None = None):
    g = docs.get("games.json", {}).get("games", [])
    keys = {(x["sport"], norm(x["game"])) for x in g}
    if not keys:
        add(items, "WARN", "join", "games.json has no games to join against")
        return
    for f, sect in (("public.json", "games"), ("moves.json", "moves"), ("moves.json", "opening_value"),
                    ("odds_check.json", "games"), ("injuries.json", "games"), ("player_props.json", "props")):
        rows = docs.get(f, {}).get(sect, [])
        miss = sorted({norm(r["game"]) for r in rows if (r["sport"], norm(r["game"])) not in keys})
        if f == "odds_check.json":  # extra D1 games without a model row are expected
            continue
        if miss and f in ("injuries.json", "player_props.json"):
            # Dec 22 2026: these feeds keep today's started games (which left games.json) until the end of the Pacific
            # day, so the site's live/final game pages can show them. Only names unknown to closing.json too are a problem.
            try:
                from betting_model import side_feeds
                tips = side_feeds.tip_map(repo)
                start = side_feeds.pt_day_start(NOW)
                kept_today = set()
                for r in rows:
                    t = side_feeds._row_tip(r, tips, NOW)
                    if t is not None and start <= t <= NOW:
                        kept_today.add(norm(r["game"]))
                miss = [m for m in miss if m not in kept_today]
            except Exception:
                pass
        if miss:
            label = f if sect in ("games", "moves", "props") else f"{f} {sect}"
            add(items, "WARN", "join", f"{label}: {len(miss)} game name(s) not in games.json (site cannot match): {miss[:4]}")


def check_content(docs, items):
    """Content checks added after the Dec 8 live site check: started games, impossible chances, record mismatches."""
    games = docs.get("games.json", {}).get("games", [])
    started = 0
    for g in games:
        try:
            t = dt.datetime.fromisoformat(g["tip_time"])
            if t <= NOW - dt.timedelta(minutes=75):  # the hourly prune removes them; allow one missed hour
                started += 1
        except Exception:
            pass
        m = re.fullmatch(r"(\d{1,3})%", str(g.get("locksai_win_prob_home", "")))
        if m and not 2 <= int(m.group(1)) <= 98:
            add(items, "WARN", "content", f"games.json: win chance {m.group(0)} outside 2% to 98% for {g['game']}")
    if started:
        add(items, "WARN", "content", f"games.json still lists {started} game(s) that started over 75 min ago")
    keys = {(x["sport"], norm(x["game"])) for x in games}
    fkeys = keys | {(x["sport"], norm(x["game"])) for x in docs.get("football_week.json", {}).get("games", [])}
    flags = docs.get("model.json", {}).get("flags", [])
    stale = [f["game"] for f in flags if f["sport"] != "UFC" and (f["sport"], norm(f["game"])) not in fkeys]
    if keys and stale:
        add(items, "WARN", "content", f"model.json: {len(stale)} flag(s) for games not in games.json (started or gone): {stale[:3]}")
    fw = docs.get("football_week.json", {})
    if fw and "empty_state" not in fw:
        add(items, "WARN", "content", "football_week.json has no empty_state field")
    res, mod = docs.get("results.json", {}), docs.get("model.json", {})
    if res and "records" not in res:
        add(items, "WARN", "content", "results.json has no per-category records (daily_picks / flagged_plays / move_signals)")
    if res and mod:
        r, m = res.get("record", {}), mod.get("record", {})
        if (r.get("wins"), r.get("losses"), r.get("pushes")) != (m.get("wins"), m.get("losses"), m.get("pushes")):
            add(items, "WARN", "content", f"model.json record {m.get('wins')}-{m.get('losses')}-{m.get('pushes')} differs from "
                f"results.json record {r.get('wins')}-{r.get('losses')}-{r.get('pushes')} (the site shows both)")
    if res and "records" in res:
        n = sum(res["records"][k]["plays"] for k in ("daily_picks", "flagged_plays"))
        rr = res.get("record", {})
        if n != rr.get("wins", 0) + rr.get("losses", 0) + rr.get("pushes", 0):
            add(items, "WARN", "content", "results.json record does not equal daily_picks + flagged_plays")


def check_git(repo: Path, items):
    def git(*a):
        return subprocess.run(["git", "-C", str(repo), *a], capture_output=True, text=True).stdout.strip()
    dirty = [l for l in git("status", "--short").splitlines() if l.strip()]
    if dirty:
        # default=: every dirty path may be a deletion (file gone), which made max() of an empty sequence crash (Dec 9)
        newest = max(((repo / l[3:]).stat().st_mtime for l in dirty if (repo / l[3:]).exists()), default=NOW.timestamp())
        age = (NOW.timestamp() - newest) / 60
        add(items, "WARN" if age > 45 else "INFO", "git", f"{len(dirty)} uncommitted feed file(s), newest change {age:.0f} min ago")
    ahead = git("rev-list", "--count", "origin/main..HEAD")
    if ahead.isdigit() and int(ahead) > 0:
        add(items, "CRITICAL", "git", f"{ahead} local commit(s) not pushed to origin/main (last known origin state)")
    last = git("log", "-1", "--format=%ct")
    if last.isdigit():
        age = (NOW.timestamp() - int(last)) / 60
        if age > FRESH_CRIT_MIN:
            add(items, "CRITICAL", "git", f"last commit {age / 60:.1f} h ago (4-hour refresh expected)")
        elif age > FRESH_WARN_MIN:
            add(items, "WARN", "git", f"last commit {age / 60:.1f} h ago (4-hour refresh expected)")


def check_sources(items):
    f = ROOT / "history" / "source_status.json"
    if not f.exists():
        add(items, "WARN", "source", "history/source_status.json missing")
        return
    for name, s in json.loads(f.read_text()).items():
        lim = next((h for k, h in SOURCE_MAX_HOURS.items() if k.lower() in name.lower()), 36)
        ok = s.get("last_ok")
        if not ok:
            add(items, "WARN", "source", f"{name}: no successful fetch recorded")
            continue
        age = (NOW - dt.datetime.fromisoformat(ok)).total_seconds() / 3600
        failed_last = s.get("last_fail") and s["last_fail"] >= ok
        if age > lim or failed_last:
            add(items, "WARN", "source", f"{name}: last ok {age:.1f} h ago (limit {lim} h)" + (f", latest fetch failed: {s.get('last_error')}" if failed_last else ""))


def check_tracking(items):
    try:
        from betting_model import tracking
        files = tracking._pick_files()
        bad = [n for n, d in files if not isinstance(d, dict)]
        if bad:
            add(items, "INFO", "settle", f"non-picks JSON in the picks folder is skipped by import: {bad}")
        # dry smoke test of price parsing on the repo picks
        for n, d in files:
            for p in (list(d.get("picks") or []) + list(d.get("moneylines") or []) if isinstance(d, dict) else []):
                tracking._price(p.get("price"))
        df = tracking.load()
        plays = df[df.source.isin(["daily_pick", "locksai_flag"])]
        old_open = plays[plays.result.isna() & (plays.date < (NOW - dt.timedelta(days=3)).date().isoformat())]
        if len(old_open):
            add(items, "CRITICAL", "settle", f"{len(old_open)} daily pick / flagged play(s) older than 3 days still unsettled")
        # any tracked row (picks, alerts, signals, leans) whose game date is more than UNSETTLED_H hours back
        pt_now = NOW.astimezone(dt.timezone(dt.timedelta(hours=-8)))
        cut = (pt_now - dt.timedelta(hours=UNSETTLED_H)).date().isoformat()
        stuck = df[df.result.isna() & (df.date < cut)]
        if len(stuck):
            by = stuck.groupby("source").size().to_dict()
            add(items, "WARN", "settle", f"{len(stuck)} tracked row(s) more than {UNSETTLED_H} h past game day still unsettled: {by}")
        unparsed = int((df.result == "unparsed").sum())
        if unparsed:
            add(items, "WARN", "settle", f"{unparsed} pick(s) could not be parsed for grading")
        today = dt.datetime.now(dt.timezone(dt.timedelta(hours=-8))).date().isoformat()
        picks_repo = Path(__import__("os").environ.get("BE_DATA_REPO", str(ROOT.parent / "bettingedge-data-repo"))) / "picks.json"
        if picks_repo.exists():
            pj = json.loads(picks_repo.read_text())
            if pj.get("date") == today and (pj.get("picks") or pj.get("moneylines")) and not (df[(df.source == "daily_pick") & (df.date == today)].shape[0]):
                add(items, "INFO", "settle", "today's picks are not in the tracking table yet (imported at the next settle run)")
        try:
            from betting_model import integrity
            repo_dir = Path(__import__("os").environ.get("BE_DATA_REPO", str(ROOT.parent / "bettingedge-data-repo")))
            ierrs = integrity.check_all(repo_dir)
            integrity.record_alerts(ierrs)   # durable list, also shown on the health page
            for ierr in ierrs:
                add(items, "CRITICAL", "integrity", "Record integrity: " + ierr)
        except Exception as ie:
            add(items, "CRITICAL", "integrity", f"Record integrity check failed to run: {ie}")
    except Exception as e:
        add(items, "CRITICAL", "settle", f"tracking path crashed: {e!r}")
    res = sorted(REPORTS.glob("results_*.md"), key=lambda p: p.stat().st_mtime)
    if res:
        age = (NOW.timestamp() - res[-1].stat().st_mtime) / 3600
        if age > 8:
            add(items, "WARN", "settle", f"last results settle report is {age:.1f} h old")


def check_calibration(items):
    p = ROOT / "calibration.json"
    try:
        c = json.loads(p.read_text())
    except Exception as e:
        add(items, "CRITICAL", "calibration", f"calibration.json unreadable: {e}")
        return
    for s in ("nba", "nhl", "ncaab", "nfl", "ncaaf"):
        v = c.get(s, {})
        if "margin_sigma" not in v or "half_life" not in v:
            add(items, "CRITICAL", "calibration", f"{s}: base parameters missing (the earlier wipe bug)")
        if s in ("nba", "nhl", "ncaab") and ("injury" not in v or "factors" not in v):
            add(items, "CRITICAL", "calibration", f"{s}: injury/factors section missing")
    ver = sorted((ROOT / "history" / "versions").glob("calibration_*.json")) if (ROOT / "history" / "versions").exists() else []
    if not ver:
        add(items, "INFO", "calibration", "no dated calibration backup in history/versions yet (created at the first retune/apply)")
    lg = ROOT / "history" / "retune_log.jsonl"
    if lg.exists():
        applied = [json.loads(l) for l in lg.read_text().splitlines() if l.strip()]
        applied = [e for e in applied if e.get("applied")]
        add(items, "INFO", "calibration", f"{len(applied)} retune(s) applied so far")


def check_monitor(items):
    f = ROOT / "history" / "lines.sqlite"
    if not f.exists():
        return
    try:
        con = sqlite3.connect(f)
        cols = [r[1] for r in con.execute("PRAGMA table_info(snaps)")]
        tcol = next((c for c in ("ts", "run_ts", "snapped_at", "time") if c in cols), None)
        if tcol:
            last = con.execute(f"SELECT max({tcol}) FROM snaps").fetchone()[0]
            t = dt.datetime.fromisoformat(str(last).replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=dt.timezone.utc)
            age = (NOW - t).total_seconds() / 60
            if age > FRESH_CRIT_MIN:
                add(items, "CRITICAL", "monitor", f"last line snapshot {age / 60:.1f} h ago (4-hour refresh expected)")
            elif age > FRESH_WARN_MIN:
                add(items, "WARN", "monitor", f"last line snapshot {age / 60:.1f} h ago (4-hour refresh expected)")
    except Exception as e:
        add(items, "WARN", "monitor", f"could not read lines.sqlite: {e!r}")


def check_learning(items):
    p = ROOT / "history" / "learned_rules.json"
    if not p.exists():
        add(items, "INFO", "learning", "no self-learning run yet (history/learned_rules.json is written by the weekly retune)")
        return
    from zoneinfo import ZoneInfo
    today = NOW.astimezone(ZoneInfo("America/Los_Angeles")).date()
    try:
        d = json.loads(p.read_text())
        updated = dt.date.fromisoformat(str(d.get("updated")))
        age = (today - updated).days
    except Exception as e:
        add(items, "WARN", "learning", f"learned_rules.json unreadable: {e!r}")
        return
    detail = ""
    weekly_problem = False
    try:
        weekly = json.loads((ROOT / "history" / "weekly_retune_status.json").read_text())
    except Exception:
        weekly = {}
    if isinstance(weekly, dict) and weekly.get("mode") == "apply":
        step = next((s for s in weekly.get("steps") or [] if isinstance(s, dict) and s.get("step") == "learn"), None)
        asof = str(weekly.get("asof") or "")
        if step and asof:
            who = f"weekly retune on {asof} ({weekly.get('runner', 'unknown runner')})"
            if step.get("exit") != 0:
                detail = f"; the {who} failed its learning step (exit {step.get('exit')})"
                weekly_problem = True
            elif asof > updated.isoformat():
                detail = f"; the {who} reported a successful learning step, but its result is not in the saved learned rules"
                weekly_problem = True
            else:
                detail = f"; the {who} completed its learning step"
    if age > LEARN_MAX_DAYS or weekly_problem:
        add(items, "CRITICAL", "learning", f"saved self-learning rules last updated {updated.isoformat()}, {age} days ago (weekly expected){detail}")
    elif detail:
        add(items, "INFO", "learning", f"saved self-learning rules updated {updated.isoformat()}{detail}")
    fit = ROOT / "history" / "calibration_fit.json"
    if fit.exists():
        try:
            fitted = dt.date.fromisoformat(str(json.loads(fit.read_text()).get("fitted_at"))[:10])
            fit_age = (today - fitted).days
            if fit_age > LEARN_MAX_DAYS:
                add(items, "WARN", "calibration", f"saved probability calibration was last fitted {fitted.isoformat()}, {fit_age} days ago (weekly expected)")
        except Exception as e:
            add(items, "WARN", "calibration", f"history/calibration_fit.json unreadable: {e!r}")
    n_ad, n_pr = len(d.get("adopted") or {}), len(d.get("probation") or {})
    add(items, "INFO", "learning", f"self-learning: {n_ad} adopted rule(s), {n_pr} on probation, {d.get('n_plays')} graded plays")


def check_pregame(repo: Path, items):
    try:
        sys.path.insert(0, str(ROOT))
        import manifest
        issues = manifest.pregame_issues(repo, NOW)
        for issue in issues:
            add(items, "WARN", "feed", f"pregame.json: {issue}")
        if not issues:
            d = json.loads((repo / "pregame.json").read_text())
            add(items, "INFO", "feed", f"pregame.json: current ({len(d.get('checks') or [])} check(s); daily reset plus NBA/NHL checks before tip)")
    except Exception as e:
        add(items, "WARN", "feed", f"pregame.json check failed: {e!r}")


def actions_streaks(runs: list[dict]) -> dict:
    """Consecutive failures (newest first) per workflow name from a GitHub 'workflow_runs' list. Skipped/cancelled runs
    are ignored; a success ends the streak."""
    out, done = {}, set()
    for r in sorted(runs, key=lambda r: str(r.get("created_at", "")), reverse=True):
        name = str(r.get("name", "?"))
        if name in done or r.get("status") != "completed":
            continue
        c = r.get("conclusion")
        if c == "failure" or c == "timed_out":
            out[name] = out.get(name, 0) + 1
        elif c == "success":
            out.setdefault(name, 0)
            done.add(name)
    return out


def check_actions(items):
    """Public GitHub API (no token): consecutive failed backup runs. Network trouble is INFO only."""
    import os
    if os.environ.get("WATCHDOG_NO_NET"):
        return
    try:
        import urllib.request
        req = urllib.request.Request(f"https://api.github.com/repos/{ACTIONS_REPO}/actions/runs?per_page=60",
                                     headers={"Accept": "application/vnd.github+json", "User-Agent": "locksai-watchdog"})
        with urllib.request.urlopen(req, timeout=15) as resp:
            runs = json.loads(resp.read().decode()).get("workflow_runs") or []
    except Exception as e:
        add(items, "INFO", "actions", f"could not read GitHub Actions run history ({type(e).__name__})")
        return
    for name, n in sorted(actions_streaks(runs).items()):
        if n >= ACTIONS_FAIL_CRIT:
            add(items, "CRITICAL", "actions", f"{name}: last {n} runs failed")
        elif n >= ACTIONS_FAIL_WARN:
            add(items, "WARN", "actions", f"{name}: last {n} runs failed")


def check_books(docs, items):
    """Surface retired sportsbooks still appearing in live odds or active US books with unusually low coverage."""
    oc = docs.get("odds_check.json") if isinstance(docs, dict) else None
    games = (oc or {}).get("games") or []
    if not games:
        return
    try:
        from betting_model import actionnetwork as an
        retired = set(getattr(an, "RETIRED_BOOKS", {}).values())
        expected = {an.BOOKS[b] for b in getattr(an, "REAL_BOOKS", []) if b in an.BOOKS}
    except Exception:
        retired, expected = {"Unibet"}, set()
    counts: dict[str, int] = {}
    for g in games:
        seen = set()
        for l in g.get("lines") or []:
            if isinstance(l, dict) and l.get("book"):
                seen.add(str(l["book"]))
        for b in seen:
            counts[b] = counts.get(b, 0) + 1
    for b in sorted(retired):
        if counts.get(b, 0) > 0:
            add(items, "WARN", "books", f"retired sportsbook {b} still appears on {counts[b]} live game(s) in odds_check.json")
    if len(games) >= 20 and expected:
        active_vals = sorted(counts.get(b, 0) for b in expected if counts.get(b, 0) > 0)
        if active_vals:
            med = active_vals[len(active_vals) // 2]
            if med >= 10:
                for b in sorted(expected):
                    c = counts.get(b, 0)
                    if c < max(2, int(med * 0.15)):
                        add(items, "WARN", "books", f"US sportsbook {b} has very low live coverage ({c}/{len(games)} games vs median {med}); check if stale or exited US")


def check_trial_alerts(docs, items):
    res = docs.get("results.json") if isinstance(docs, dict) else None
    alerts = ((res or {}).get("trials") or {}).get("alerts") or []
    try:
        tstate = json.loads((ROOT / "history" / "trials_state.json").read_text())
    except Exception:
        tstate = {}
    today = NOW.date()
    for a in alerts:
        if not (isinstance(a, dict) and a.get("message")):
            continue
        if a.get("kind") == "rollback":
            rec_at = str((tstate.get(str(a.get("key", ""))) or {}).get("at") or "")[:10]
            if rec_at:
                try:
                    if (today - dt.date.fromisoformat(rec_at)).days > 3:
                        continue
                except ValueError:
                    pass
        add(items, "WARN", "trials", str(a["message"]))


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=__import__("os").environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    ap.add_argument("--json", action="store_true")
    a = ap.parse_args()
    items, repo = [], Path(a.repo)
    docs = check_feeds(repo, items)
    try:  # closing.json is only used to recognise today's started games kept in injuries/props (Dec 22 2026)
        docs["closing.json"] = json.loads((repo / "closing.json").read_text())
    except Exception:
        pass
    check_names(docs, items, repo)
    check_content(docs, items)
    check_git(repo, items)
    check_repo_size(repo, items)
    check_side_feeds_started(repo, items)
    check_sources(items)
    check_tracking(items)
    check_calibration(items)
    check_monitor(items)
    check_learning(items)
    check_books(docs, items)
    check_trial_alerts(docs, items)
    check_pregame(repo, items)
    check_actions(items)
    order = {"CRITICAL": 0, "WARN": 1, "INFO": 2}
    items.sort(key=lambda i: order[i["level"]])
    crit = [i for i in items if i["level"] == "CRITICAL"]
    stamp = NOW.strftime("%Y-%m-%dT%H:%M:%SZ")
    lines = [f"# locksAI watchdog {stamp}", f"{len(crit)} critical, {sum(i['level'] == 'WARN' for i in items)} warnings, "
             f"{sum(i['level'] == 'INFO' for i in items)} info", ""] + [f"- **{i['level']}** [{i['area']}] {i['msg']}" for i in items]
    REPORTS.mkdir(exist_ok=True)
    (REPORTS / "watchdog_latest.md").write_text("\n".join(lines) + "\n")
    (REPORTS / "watchdog_latest.json").write_text(json.dumps({"generated_at": stamp, "items": items}, indent=1))
    print(json.dumps({"generated_at": stamp, "items": items}, indent=1) if a.json else "\n".join(lines))
    sys.exit(1 if crit else 0)


if __name__ == "__main__":
    main()
