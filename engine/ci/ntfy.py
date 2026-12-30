#!/usr/bin/env python3
"""Phone push notifications (ntfy.sh) for the GitHub Actions backup. Backup only: nothing is pushed while locksAI is
active, so the owner never gets the same alert twice (once in chat from locksAI, once on the phone).

  python ci/ntfy.py alerts  [--repo DATA_REPO]   BET ALERTS raised by THIS backup run (alerts/new_bet_alerts.json)
  python ci/ntfy.py picks   [--repo DATA_REPO]   today's backup picks card (picks.json "source": "github-backup")
  python ci/ntfy.py results [--repo DATA_REPO]   short daily results after the backup's nightly grading
  python ci/ntfy.py health  [--repo DATA_REPO]   broken data sources / watchdog CRITICAL items (once per problem, plus
                                                 one "recovered" push when it clears; max HEALTH_MAX_PUSHES per run)
  python ci/ntfy.py test                          one test push ("Betting Edge test: backup alerts are set up")
  common: [--force] skips the box-quiet check (not actions_mode off; not used by health); [--dry-run] prints instead of
  sending

Topic: env NTFY_TOPIC (GitHub Actions secret). Missing -> every push is skipped quietly. The topic is never printed.
Health (kind "health"): a data source is failing when its last successful fetch in history/source_status.json is older
than the limit max(watchdog SOURCE_MAX_HOURS, HEALTH_MIN_SOURCE_H) (health.json "last_ok" only if source_status is
missing). Watchdog
(watchdog.py, run in-process) CRITICAL items count too, except git "local commit not pushed" (a runner artifact).
alerts/source_health_state.json (committed engine state) remembers which problems were already pushed and keeps the
ones seen within HEALTH_GRACE_H, so a flapping source or a problem pushed past the per-run cap does not cause repeats.
Without NTFY_TOPIC the health check does nothing at all (no state written).

Push gate (every kind except test): control.json actions_mode is not "off" AND the last locksAI box commit on main is at
least BOX_QUIET_H (1.5 h) old, in every mode (in "on" mode a box that is still committing is still messaging in chat).
Dedupe: alerts/push_log.json (committed engine state, unioned with the box on adopt) records every push by key;
an alert is pushed only if this run raised it (bet_alerts_state.json holds this run's alerted_at for its id, so alerts
the box raised earlier are never pushed), its origin is github-backup and its game has not started.
Pushes retry (3 tries) and never fail the workflow: this script always exits 0.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import sys
import time
import urllib.error
import urllib.request
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

PT = ZoneInfo("America/Los_Angeles")
NTFY = "https://ntfy.sh/"
SITE = "https://locksai.app"
BOX_QUIET_H = 1.5
ALERT_MAX_AGE_H = 3.0
ALERTS = ROOT / "alerts"
PUSH_LOG = ALERTS / "push_log.json"
FOOTER = "Estimate only, no guarantee. Automatic backup while locksAI is offline. 21+, 1-800-GAMBLER."


# ------------------------------------------------------------------------------------------------ http
def _ascii(s: str) -> str:
    return str(s).encode("ascii", "ignore").decode().strip()


def _http_post(url: str, data: bytes, headers: dict, timeout: float = 15.0) -> int:
    req = urllib.request.Request(url, data=data, headers=headers, method="POST")
    with urllib.request.urlopen(req, timeout=timeout) as r:
        return r.status


def push(topic: str | None, title: str, body: str, priority: str = "default", tags: str = "", click: str = SITE,
         http=None, tries: int = 3, sleep=time.sleep) -> bool:
    """POST one message to ntfy.sh/<topic>. True on a 2xx. Never raises; never prints the topic."""
    if not topic:
        print("ntfy: NTFY_TOPIC not set, push skipped")
        return False
    http = http or _http_post
    headers = {"Title": _ascii(title)[:120], "Priority": priority, "Click": click, "Content-Type": "text/plain; charset=utf-8"}
    if tags:
        headers["Tags"] = tags
    for i in range(tries):
        try:
            code = http(NTFY + topic, body.encode("utf-8"), headers)
            if 200 <= int(code) < 300:
                return True
            why = f"HTTP {code}"
        except urllib.error.HTTPError as e:
            why = f"HTTP {e.code}"
            if e.code in (400, 401, 403, 413):
                print(f"ntfy: push rejected ({why}), not retrying")
                return False
        except Exception as e:   # network error, timeout
            why = type(e).__name__
        print(f"ntfy: push attempt {i + 1} failed ({why})".replace(topic, "***"))
        if i + 1 < tries:
            sleep(2 * (i + 1))
    return False


# ------------------------------------------------------------------------------------------------ gate + log
def _load(p: Path, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def push_allowed(repo: Path, now: dt.datetime, force: bool = False) -> tuple[bool, str]:
    import gate
    mode, reason = gate.read_mode(repo)
    if mode == "off":
        return False, f"actions_mode off ({reason})"
    if force:
        return True, "forced"
    try:
        box = gate.last_box_commit(repo)
    except Exception as e:
        return False, f"could not read git history ({type(e).__name__})"
    if box is None:
        return True, "no box commit found"
    age_h = (now - box).total_seconds() / 3600
    if age_h < BOX_QUIET_H:
        return False, f"locksAI box is active (last box commit {age_h:.1f} h ago): it messages in chat, no phone push"
    return True, f"box quiet {age_h:.1f} h (mode {mode})"


def _tip_text(s: str) -> str:
    try:
        t = dt.datetime.fromisoformat(str(s))
        t = t if t.tzinfo else t.replace(tzinfo=PT)
        return t.astimezone(PT).strftime("%a %b %-d, %-I:%M %p PT")
    except ValueError:
        return str(s) or "tip time not listed"


def _started(s: str, now: dt.datetime) -> bool:
    try:
        t = dt.datetime.fromisoformat(str(s))
        return (t if t.tzinfo else t.replace(tzinfo=PT)) <= now
    except ValueError:
        return False


# ------------------------------------------------------------------------------------------------ message text
def format_alert(a: dict) -> tuple[str, str]:
    title = f"BET ALERT: {a.get('sport', '')} {a.get('bet', '')}".strip()
    body = "\n".join([
        f"{a.get('game', '')}",
        f"Tip: {_tip_text(a.get('tip_time_pt') or a.get('tip_time', ''))}",
        f"Bet: {a.get('bet', '')} {a.get('price', '')} at {a.get('book', '')}",
        f"Why: {a.get('reason', '')}",
        f"Confidence: {a.get('confidence', '')}",
        "Check the line and injuries before betting. " + FOOTER])
    return title, body


def format_picks(doc: dict) -> tuple[str, str]:
    d = dt.date.fromisoformat(doc["date"])
    title = f"Betting Edge picks: {d:%a %b} {d.day}"
    picks = doc.get("picks") or []
    mls = doc.get("moneylines") or []
    total = len(picks) + len(mls)
    if not total:
        return title, ("No play passed the rules today, so no picks. That is a normal result.\n" + FOOTER)
    lines = [f"{total} automatic pick{'s' if total != 1 else ''} (no human review):"]
    idx = 1
    if picks:
        lines.append("Spreads & totals:")
        for p in picks:
            lines.append(f"{idx}) {p['sport']} {p['pick']} {p['price']} at {p['book']}, {_tip_text(p['tip_time'])}. "
                         f"Confidence {p['confidence']}.")
            lines.append(f"   {p['game']}. {p['edge']}")
            idx += 1
    if mls:
        lines.append("Moneylines (trial):")
        for p in mls:
            lines.append(f"{idx}) {p['sport']} {p['pick']} {p['price']} at {p['book']}, {_tip_text(p['tip_time'])}. "
                         f"Confidence {p['confidence']}.")
            lines.append(f"   {p['game']}. {p['edge']}")
            idx += 1
    lines.append(FOOTER)
    return title, "\n".join(lines)


def format_results(doc: dict, day: dt.date) -> tuple[str, str]:
    title = f"Betting Edge results: {day:%a %b} {day.day}"
    rows = [r for r in doc.get("recent", []) if str(r.get("date")) == day.isoformat()]
    lines = []
    for r in rows[:10]:
        res = {"Win": "W", "Loss": "L", "Push": "P"}.get(str(r.get("result")), str(r.get("result")))
        lines.append(f"{res} {r.get('sport', '')} {r.get('pick', '')} ({r.get('units', '')}u)")
    if not lines:
        lines.append("No graded plays for that day.")
    recs = doc.get("records") or {}
    for k in ("daily_picks", "bet_alerts"):
        r = recs.get(k)
        if r:
            lines.append(f"{r.get('label', k).split('(')[0].strip()}: {r['wins']}-{r['losses']}-{r['pushes']}, {r['units']} units")
    rec = doc.get("record") or {}
    if rec:
        lines.append(f"All tracked plays: {rec.get('wins')}-{rec.get('losses')}-{rec.get('pushes')}, {rec.get('units')} units")
    lines.append("Automatic backup update while locksAI is offline.")
    return title, "\n".join(lines)


# ------------------------------------------------------------------------------------------------ jobs
def format_retune(st: dict) -> tuple[str, str]:
    """Short weekly-retune result for the phone: ok/failed, adopted / rolled back sports."""
    steps = st.get("steps") or []
    bad = [str(x.get("step")) for x in steps if isinstance(x, dict) and x.get("exit") not in (0, None)]
    adopted = []
    for r in st.get("retune") or []:
        if isinstance(r, dict) and r.get("applied"):
            adopted.append(str(r.get("sport", "")).upper())
    title = "Betting Edge backup: weekly retune " + ("finished" if st.get("ok") else "had a failed step")
    lines = [f"Sunday {st.get('asof')} retune by the GitHub Actions backup."]
    lines.append("Model changes adopted: " + (", ".join(adopted) if adopted else "none (no sport cleared the improvement bar)"))
    if bad:
        lines.append("Failed steps: " + ", ".join(bad))
    else:
        lines.append(f"All {len(steps)} steps passed.")
    lines.append(FOOTER)
    return title, "\n".join(lines)


def pending_alerts(new_doc: dict, state: dict, log: dict, now: dt.datetime) -> list[dict]:
    """Alerts of this run that may be pushed: raised now by the backup, not pushed before, game not started."""
    try:
        gen = dt.datetime.fromisoformat(str(new_doc.get("generated_at", "")).replace("Z", "+00:00"))
    except ValueError:
        return []
    if (now - gen).total_seconds() / 3600 > ALERT_MAX_AGE_H:
        return []
    out = []
    for a in new_doc.get("alerts", []):
        aid = a.get("id")
        if not aid or aid in log:
            continue
        if a.get("origin") != "github-backup":
            continue
        if state.get(aid) != a.get("alerted_at"):
            continue   # raised earlier (possibly by the box, already messaged in chat)
        if _started(a.get("tip_time_pt", ""), now):
            continue
        out.append(a)
    return out


def run(kind: str, repo: Path, now: dt.datetime, topic: str | None, force: bool = False, dry: bool = False,
        http=None, sleep=time.sleep) -> dict:
    res = {"kind": kind, "pushed": 0, "skipped": "", "keys": []}
    if kind != "test":
        ok, why = push_allowed(repo, now, force)
        if not ok:
            res["skipped"] = why
            return res
    if not topic and not dry:
        res["skipped"] = "NTFY_TOPIC not set"
        return res
    log = _load(PUSH_LOG, {})
    msgs: list[tuple[str, str, str, str, str]] = []   # key, title, body, priority, tags
    if kind == "test":
        msgs.append((f"test|{now:%Y%m%dT%H%M}", "Betting Edge test: backup alerts are set up",
                     "If you see this, phone alerts from the Betting Edge backup work. You will only get these when "
                     "locksAI is offline: BET ALERTS, the daily picks card and a short results update.", "default", "white_check_mark"))
    elif kind == "alerts":
        new_doc = _load(ALERTS / "new_bet_alerts.json", {})
        state = _load(ALERTS / "bet_alerts_state.json", {})
        for a in pending_alerts(new_doc, state, log, now):
            t, b = format_alert(a)
            msgs.append((a["id"], t, b, "high", "rotating_light"))
    elif kind == "picks":
        doc = _load(repo / "picks.json", {})
        today = now.astimezone(PT).date().isoformat()
        if doc.get("source") == "github-backup" and doc.get("date") == today:
            key = f"picks|{today}|{doc.get('card', '')}"
            if key not in log:
                t, b = format_picks(doc)
                msgs.append((key, t, b, "default", "dart"))
        else:
            res["skipped"] = "picks.json has no backup card for today"
    elif kind == "results":
        doc = _load(repo / "results.json", {})
        st = _load(repo / "status.json", {})
        day = now.astimezone(PT).date() - dt.timedelta(days=1)
        key = f"results|{day.isoformat()}"
        if st.get("source") != "github-actions":
            res["skipped"] = "the box wrote the latest results (it reports in chat)"
        elif key not in log and doc.get("records"):
            t, b = format_results(doc, day)
            msgs.append((key, t, b, "default", "bar_chart"))
    elif kind == "retune":
        st = _load(ROOT / "history" / "weekly_retune_status.json", {})
        today = now.astimezone(PT).date().isoformat()
        if not st:
            res["skipped"] = "no weekly_retune_status.json"
        elif st.get("mode") == "dry-run":
            res["skipped"] = "dry run: no phone push"
        elif str(st.get("asof")) != today:
            res["skipped"] = f"retune status is for {st.get('asof')}, not today"
        else:
            key = f"retune|{today}|{st.get('finished_at', '')}"
            if key not in log:
                msgs.append((key, *format_retune(st), "default", "wrench"))
    for key, t, b, pr, tags in msgs:
        if dry:
            print(f"--- would push [{pr}] {t}\n{b}")
            continue
        if push(topic, t, b, pr, tags, http=http, sleep=sleep):
            res["pushed"] += 1
            res["keys"].append(key)
            log[key] = {"kind": kind, "title": t, "at": now.astimezone(PT).isoformat(timespec="minutes")}
    if res["pushed"] and kind != "test":
        ALERTS.mkdir(exist_ok=True)
        cutoff = (now.astimezone(PT).date() - dt.timedelta(days=45)).isoformat()
        log = {k: v for k, v in log.items() if str(v.get("at", ""))[:10] >= cutoff}
        PUSH_LOG.write_text(json.dumps(log, indent=2) + "\n")
    return res


# ------------------------------------------------------------------------------------------------ health
HEALTH_STATE = ALERTS / "source_health_state.json"
HEALTH_MAX_PUSHES = 3
HEALTH_MIN_SOURCE_H = 6.0    # the backup's own cadence is hourly, but the box refresh is every 4 h: never alert sooner
HEALTH_GRACE_H = 2.0         # a problem that disappears and comes back within this window is the same problem
_GIT_ARTIFACT = "not pushed to origin/main"


def _parse_ts(s) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
    except (TypeError, ValueError):
        return None
    return t if t.tzinfo else t.replace(tzinfo=dt.timezone.utc)


def _pt_clock(t: dt.datetime | None, now: dt.datetime) -> str:
    if t is None:
        return ""
    t = t.astimezone(PT)
    same_day = t.date() == now.astimezone(PT).date()
    return t.strftime("%-I:%M %p PT" if same_day else "%b %-d, %-I:%M %p PT")


def _health_last_ok(text, now: dt.datetime) -> str | None:
    try:
        t = dt.datetime.strptime(f"{now.astimezone(PT).year} " + str(text).replace(" PT", ""), "%Y %b %d, %I:%M %p") \
            .replace(tzinfo=PT)
    except ValueError:
        return None
    if t > now + dt.timedelta(days=1):
        t = t.replace(year=t.year - 1)
    return t.isoformat()


def _engine_file(repo: Path, rel: str) -> Path:
    """repo/engine/<rel> in the data repo checkout (Actions), else <betting-model>/<rel> (box layout)."""
    p = repo / "engine" / rel
    return p if p.exists() or (repo / "engine").is_dir() else ROOT / rel


def source_problems(repo: Path, now: dt.datetime) -> tuple[dict, bool]:
    """Failing data sources -> {key: problem}. Second value: the source status could be read at all."""
    import watchdog
    from betting_model import health
    st = _load(_engine_file(repo, "history/source_status.json"), None)
    hdoc = _load(repo / "health.json", None)
    readable = isinstance(st, dict)
    if not readable and isinstance(hdoc, dict):
        # fallback only: rebuild last_ok from health.json "last_ok" (PT text like "Dec 8, 8:37 PM PT", current year)
        st = {}
        for x in hdoc.get("sources", []):
            if isinstance(x, dict) and x.get("name") in health.SOURCES and x.get("status") != "unavailable":
                st[x["name"]] = {"last_ok": _health_last_ok(x.get("last_ok"), now)}
        readable = bool(st)
    st = health.migrate_status(dict(st)) if isinstance(st, dict) else {}
    out = {}
    for name in health.SOURCES:
        s = st.get(name) or {}
        ok = _parse_ts(s.get("last_ok"))
        lim = max(next((h for k, h in watchdog.SOURCE_MAX_HOURS.items() if k.lower() in name.lower()), 36),
                  HEALTH_MIN_SOURCE_H)
        age_h = (now - ok).total_seconds() / 3600 if ok else None
        failing = (name in st and ok is None) or (age_h is not None and age_h > lim)
        if not failing:
            continue
        short = health._short_source(name)
        if ok is None:
            text = f"Betting Edge: {short} has no successful fetch recorded."
        else:
            text = f"Betting Edge: {short} has failed since {_pt_clock(ok, now)}."
        text += " The site is using the last good data. locksAI will fix it when back online."
        out[f"source|{name}"] = {"type": "source", "name": short, "text": text,
                                 "recovered": f"Betting Edge: {short} is working again."}
    return out, readable


def watchdog_problems(repo: Path, now: dt.datetime) -> tuple[dict, bool]:
    """watchdog CRITICAL items -> {key: problem}. Second value: watchdog ran without error."""
    import watchdog
    watchdog.NOW = now
    items: list[dict] = []
    ok = True
    try:
        docs = watchdog.check_feeds(repo, items)
    except Exception as e:
        print(f"ntfy health: watchdog feed check failed ({type(e).__name__})")
        docs, ok = {}, False
    # each check on its own: one crashing check must not hide CRITICAL items found by the others
    checks = [lambda: watchdog.check_names(docs, items), lambda: watchdog.check_content(docs, items),
              lambda: watchdog.check_git(repo, items), lambda: watchdog.check_sources(items),
              lambda: watchdog.check_tracking(items), lambda: watchdog.check_calibration(items),
              lambda: watchdog.check_monitor(items), lambda: watchdog.check_learning(items),
              lambda: watchdog.check_repo_size(repo, items)]
    for c in checks:
        try:
            c()
        except Exception as e:
            ok = False
            print(f"ntfy health: a watchdog check failed ({type(e).__name__})")
    out = {}
    for i in items:
        if i.get("level") != "CRITICAL" or _GIT_ARTIFACT in str(i.get("msg", "")):
            continue
        msg = str(i.get("msg", ""))
        stable = re.sub(r"\d+(\.\d+)?", "#", msg)[:120]
        plain = re.sub(r"\s*\((?:last known origin state|4-hour refresh[^)]*)\)", "", msg)
        out[f"watchdog|{i.get('area')}|{stable}"] = {
            "type": "watchdog", "name": plain,
            "text": f"Betting Edge: watchdog critical: {plain}. locksAI will check it when back online.",
            "recovered": f"Betting Edge: watchdog critical cleared: {plain}."}
    return out, ok


def plan_health(current: dict, state: dict, now: dt.datetime, checked: dict) -> list[dict]:
    """Ordered pushes: new problems first, then recoveries. Pure: returns the plan, does not change state.

    state[key] = {"type", "name", "recovered", "alerted": bool, "alerted_at", "cleared_since" (only while absent)}.
    A problem that is absent for less than HEALTH_GRACE_H keeps its entry, so a flap does not push again.
    """
    plan = []
    for key, p in current.items():
        prev = state.get(key)
        if prev and prev.get("alerted"):
            continue
        plan.append({"key": key, "event": "problem", "title": "Betting Edge: data problem", "body": p["text"],
                     "priority": "high", "tags": "warning"})
    for key, prev in state.items():
        if key in current or not prev.get("alerted"):
            continue
        kind = prev.get("type", key.split("|")[0])
        if not checked.get(kind, False):
            continue   # could not check this kind this run: do not claim it recovered
        cleared = _parse_ts(prev.get("cleared_since"))
        if cleared is None or (now - cleared).total_seconds() / 3600 < HEALTH_GRACE_H:
            continue   # only just cleared: wait to see if it stays fixed
        plan.append({"key": key, "event": "recovered", "title": "Betting Edge: data problem recovered",
                     "body": prev.get("recovered") or f"Betting Edge: {prev.get('name', key)} is working again.",
                     "priority": "default", "tags": "white_check_mark"})
    return plan


def run_health(repo: Path, now: dt.datetime, topic: str | None, dry: bool = False, http=None,
               sleep=time.sleep) -> dict:
    res = {"kind": "health", "pushed": 0, "skipped": "", "keys": [], "pending": 0, "state_changed": False}
    if not topic and not dry:
        res["skipped"] = "NTFY_TOPIC not set"
        return res
    allowed, why = push_allowed(repo, now)
    if not allowed:
        res["skipped"] = why   # no state change: a problem that starts now is pushed once the box is quiet
        return res
    src, src_ok = source_problems(repo, now)
    wd, wd_ok = watchdog_problems(repo, now)
    current = {**src, **wd}
    checked = {"source": src_ok, "watchdog": wd_ok}
    state = _load(HEALTH_STATE, {})
    state = state if isinstance(state, dict) else {}
    now_s = now.astimezone(PT).isoformat(timespec="minutes")
    before = json.dumps(state, sort_keys=True)
    plan = plan_health(current, state, now, checked)
    sent = 0
    for m in plan:
        if sent >= HEALTH_MAX_PUSHES:
            break
        if dry:
            print(f"--- would push [{m['priority']}] {m['title']}\n{m['body']}")
            sent += 1
            continue
        if push(topic, m["title"], m["body"], m["priority"], m["tags"], http=http, sleep=sleep):
            sent += 1
            res["keys"].append(m["key"])
            if m["event"] == "problem":
                p = current[m["key"]]
                state[m["key"]] = {"type": p["type"], "name": p["name"], "recovered": p["recovered"],
                                   "alerted": True, "alerted_at": now_s}
            else:
                state.pop(m["key"], None)
    res["pushed"] = sent
    res["pending"] = max(0, len(plan) - sent)
    if dry:
        # a dry run must not change what the next real run pushes
        res["state_changed"] = False
        return res
    for key, p in current.items():
        e = state.setdefault(key, {"alerted": False})
        e.update({"type": p["type"], "name": p["name"], "recovered": p["recovered"]})
        e.pop("cleared_since", None)   # failing (again): a flap within the grace window keeps "alerted"
    for key in list(state):
        if key in current:
            continue
        e = state[key]
        kind = e.get("type", key.split("|")[0])
        if not checked.get(kind, False):
            continue
        if e.get("alerted"):
            e.setdefault("cleared_since", now_s)   # recovered push goes out once this is HEALTH_GRACE_H old
            continue
        cleared = _parse_ts(e.get("cleared_since"))
        if cleared is None:
            e["cleared_since"] = now_s
        elif (now - cleared).total_seconds() / 3600 >= HEALTH_GRACE_H:
            state.pop(key, None)   # never pushed (cap) and gone: forget it
    if json.dumps(state, sort_keys=True) != before:
        ALERTS.mkdir(exist_ok=True)
        HEALTH_STATE.write_text(json.dumps(state, indent=2, sort_keys=True) + "\n")
        res["state_changed"] = True
    return res


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["alerts", "picks", "results", "retune", "health", "test"])
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "."))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        topic = os.environ.get("NTFY_TOPIC", "").strip() or None
        if a.kind == "health":
            res = run_health(Path(a.repo), dt.datetime.now(dt.timezone.utc), topic, a.dry_run)
        else:
            res = run(a.kind, Path(a.repo), dt.datetime.now(dt.timezone.utc), topic, a.force, a.dry_run)
        extra = f"; {res['pending']} more waiting for the next run" if res.get("pending") else ""
        print(f"ntfy {a.kind}: {res['pushed']} pushed" + (f"; skipped: {res['skipped']}" if res["skipped"] else "") + extra)
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"pushed_n={res['pushed']}\n")
                if a.kind == "health":   # state changed without a push (e.g. a problem cleared inside the grace window)
                    f.write(f"state_changed={'true' if res.get('state_changed') else 'false'}\n")
    except Exception as e:   # never fail the workflow
        print(f"ntfy {a.kind}: error {type(e).__name__}, nothing more pushed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
