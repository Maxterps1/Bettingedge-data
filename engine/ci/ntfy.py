#!/usr/bin/env python3
"""Phone push notifications (ntfy.sh) for the GitHub Actions backup. Backup only: nothing is pushed while locksAI is
active, so the owner never gets the same alert twice (once in chat from locksAI, once on the phone).

  python ci/ntfy.py alerts  [--repo DATA_REPO]   BET ALERTS raised by THIS backup run (alerts/new_bet_alerts.json)
  python ci/ntfy.py picks   [--repo DATA_REPO]   today's backup picks card (picks.json "source": "github-backup")
  python ci/ntfy.py results [--repo DATA_REPO]   short daily results after the backup's nightly grading
  python ci/ntfy.py test                          one test push ("Betting Edge test: backup alerts are set up")
  common: [--force] skips the box-quiet check (not actions_mode off); [--dry-run] prints instead of sending

Topic: env NTFY_TOPIC (GitHub Actions secret). Missing -> every push is skipped quietly. The topic is never printed.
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
SITE = "https://bettingedge.grok.me"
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
    if not picks:
        return title, ("No play passed the rules today, so no picks. That is a normal result.\n" + FOOTER)
    lines = [f"{len(picks)} automatic pick{'s' if len(picks) != 1 else ''} (no human review):"]
    for i, p in enumerate(picks, 1):
        lines.append(f"{i}) {p['sport']} {p['pick']} {p['price']} at {p['book']}, {_tip_text(p['tip_time'])}. "
                     f"Confidence {p['confidence']}.")
        lines.append(f"   {p['game']}. {p['edge']}")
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


def main(argv=None) -> int:
    ap = argparse.ArgumentParser(description=__doc__.split("\n")[0])
    ap.add_argument("kind", choices=["alerts", "picks", "results", "retune", "test"])
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "."))
    ap.add_argument("--force", action="store_true")
    ap.add_argument("--dry-run", action="store_true")
    a = ap.parse_args(argv)
    try:
        res = run(a.kind, Path(a.repo), dt.datetime.now(dt.timezone.utc), os.environ.get("NTFY_TOPIC", "").strip() or None,
                  a.force, a.dry_run)
        print(f"ntfy {a.kind}: {res['pushed']} pushed" + (f"; skipped: {res['skipped']}" if res["skipped"] else ""))
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"pushed_n={res['pushed']}\n")
    except Exception as e:   # never fail the workflow
        print(f"ntfy {a.kind}: error {type(e).__name__}, nothing more pushed")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
