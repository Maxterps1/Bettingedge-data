#!/usr/bin/env python3
"""Box catch-up after the GitHub Actions backup ran while locksAI was offline. Runs on the box only, from
ci/box_pre.sh right after `engine_sync.py adopt` (which already unions the alert logs, dedupe state and push log,
merges history/tracking.sqlite by key and copies the backup's picks-log cards).

  python ci/catch_up.py [--repo DATA_REPO] [--no-grade] [--force]

1. Merge: the backup's line snapshots (engine/history/backup_lines.json.gz) into history/lines.sqlite (INSERT OR
   IGNORE), so move history, move samples and backtests have no gap; tracking.sqlite / picks logs come from adopt.
2. Grade: import every picks-log card (backup cards keep origin "github-backup"), bet alerts, totals leans and flagged
   plays into tracking.sqlite, then settle every finished game (tracking.settle). Records can be split by origin.
3. Write alerts/catch_up_summary.json for locksAI: offline window, backup picks / alerts and phone pushes sent, items
   still open (game not started) to re-check, results graded, data gaps and failed sources, training-data coverage.
4. Training data: weekly_retune.py and backtest.py refit from the full re-fetched game history (no box dependency);
   the move playbook, live move samples and recalibration read tracking.sqlite, which now holds the backup's plays.
   The summary's "training_data" block lists the counts so the next retune can be checked against them.

Idempotent: history/catch_up_state.json remembers the last window handled; --force redoes it. Always exits 0.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import sqlite3
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(Path(__file__).resolve().parent))

PT = ZoneInfo("America/Los_Angeles")
ACTIONS_AUTHOR = "locksAI bot"
ALERTS_DIR = ROOT / "alerts"
HIST_DIR = ROOT / "history"
SUMMARY = ALERTS_DIR / "catch_up_summary.json"
STATE = HIST_DIR / "catch_up_state.json"
GAP_H = 2.5            # no backup refresh for longer than this inside the window = data gap
SOURCE_STALE_H = 3.0   # a source whose last success is this much older than the window end = failed source
DEFAULT_REPO = os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo")


def _load(p: Path, default):
    try:
        return json.loads(p.read_text())
    except Exception:
        return default


def _pt(t: dt.datetime | None) -> str:
    return t.astimezone(PT).strftime("%b %-d, %-I:%M %p PT") if t else ""


def _ts(s) -> dt.datetime | None:
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=PT)
    except ValueError:
        return None


# ------------------------------------------------------------------------------------------------ window
def offline_window(repo: Path) -> dict | None:
    """Newest run of backup commits on top of the last box commit: {start (last box commit), end, runs[]}."""
    out = subprocess.run(["git", "-C", str(repo), "log", "-n", "300", "--format=%ct%x09%an%x09%s"],
                         capture_output=True, text=True).stdout
    runs, start = [], None
    for line in out.splitlines():
        ts, author, subj = (line.split("\t", 2) + ["", ""])[:3]
        t = dt.datetime.fromtimestamp(int(ts), dt.timezone.utc)
        if author.strip() == ACTIONS_AUTHOR:
            runs.append({"at": t, "message": subj})
        else:
            start = t
            break
    if not runs:
        return None
    runs.reverse()
    return {"start": start, "end": runs[-1]["at"], "runs": runs}


# ------------------------------------------------------------------------------------------------ steps
def merge_lines(repo: Path) -> dict:
    import lines_backup
    try:
        return lines_backup.import_rows(repo / "engine" / "history" / "backup_lines.json.gz")
    except Exception as e:
        return {"cons": 0, "snaps": 0, "error": repr(e)[:160]}


def grade(today: dt.date, settle=True) -> dict:
    from betting_model import tracking
    tracking.BET_ALERT_LOG = ALERTS_DIR / "bet_alerts_log.json"
    out = {"imported": {}, "settled": 0}
    try:
        out["imported"]["picks"] = tracking.import_picks(today)
        out["imported"]["bet_alerts"] = tracking.import_bet_alerts()
        out["imported"]["totals_leans"] = tracking.import_totals_leans()
        from betting_model import props_under
        out["imported"]["props_under"] = props_under.import_rows()
        from betting_model import spotlight_leans
        out["imported"]["spotlight"] = spotlight_leans.import_rows()
        try:
            out["imported"]["flags"] = tracking.import_flags()
        except Exception as e:
            out["imported"]["flags_error"] = repr(e)[:120]
        if settle:
            out["settled"] = tracking.settle(today)
    except Exception as e:
        out["error"] = repr(e)[:200]
    return out


def _tracked() -> dict:
    from betting_model import tracking
    con = tracking.connect()
    con.row_factory = sqlite3.Row
    rows = {r["key"]: dict(r) for r in con.execute("SELECT * FROM tracked")}
    con.close()
    return rows


def _rec(rows: list[dict]) -> dict:
    w = sum(r["result"] == "W" for r in rows)
    l_ = sum(r["result"] == "L" for r in rows)
    p = sum(r["result"] == "P" for r in rows)
    u = sum(float(r["units"] or 0) for r in rows)
    return {"wins": w, "losses": l_, "pushes": p, "units": f"{u:+.2f}"}


def backup_picks(win: dict, picks_dir: Path) -> list[dict]:
    d0 = (win["start"] or win["runs"][0]["at"]).astimezone(PT).date()
    d1 = win["end"].astimezone(PT).date()
    out = []
    for f in sorted(picks_dir.glob("*.auto.json")) if picks_dir.exists() else []:
        doc = _load(f, {})
        try:
            d = dt.date.fromisoformat(str(doc.get("date")))
        except ValueError:
            continue
        if d0 <= d <= d1:
            for p in doc.get("picks", []):
                out.append({"date": doc["date"], "card": doc.get("card", ""), "sport": p.get("sport"), "game": p.get("game"),
                            "tip_time": p.get("tip_time"), "pick": p.get("pick"), "price": p.get("price"),
                            "book": p.get("book"), "confidence": p.get("confidence"), "origin": "github-backup"})
    return out


def data_gaps(win: dict, lines: dict, sources: dict) -> list[str]:
    gaps = []
    times = ([win["start"]] if win["start"] else []) + [r["at"] for r in win["runs"]]
    for a, b in zip(times, times[1:]):
        h = (b - a).total_seconds() / 3600
        if h > GAP_H:
            gaps.append(f"no backup refresh for {h:.1f} h ({_pt(a)} to {_pt(b)}); GitHub delayed or skipped scheduled runs")
    snaps = [t for t in (_ts(x) for x in lines.get("snapshot_times") or []) if t]
    if snaps:
        for a, b in zip(snaps, snaps[1:]):
            h = (b - a).total_seconds() / 3600
            if h > GAP_H:
                gaps.append(f"no line snapshots for {h:.1f} h ({_pt(a)} to {_pt(b)})")
    elif win["runs"]:
        gaps.append("the backup sent no line snapshots for this window (backup_lines.json.gz missing or empty): "
                    "line-move history has a gap for it")
    for name, s in (sources or {}).items():
        t = _ts((s or {}).get("last_ok"))
        if t is None or (win["end"] - t).total_seconds() / 3600 > SOURCE_STALE_H:
            gaps.append(f"source failed or stale during the window: {name} (last ok {s.get('last_ok_pt') or 'never'})")
    return gaps


def run(repo: Path, now: dt.datetime | None = None, do_grade: bool = True, force: bool = False,
        picks_dir: Path | None = None) -> dict | None:
    now = now or dt.datetime.now(dt.timezone.utc)
    win = offline_window(repo)
    if not win:
        print("catch_up: no backup commits since the last box commit, nothing to catch up")
        return None
    st = _load(STATE, {})
    end_s = win["end"].strftime("%Y-%m-%dT%H:%M:%SZ")
    if not force and st.get("last_end", "") >= end_s:
        print(f"catch_up: window ending {_pt(win['end'])} already handled")
        return None
    from betting_model import tracking
    picks_dir = picks_dir or tracking.PICKS_LOG
    lines = merge_lines(repo)
    before = _tracked()
    g = grade(now.astimezone(PT).date(), settle=do_grade)
    after = _tracked()
    graded = [r for k, r in after.items() if r.get("result") in ("W", "L", "P")
              and (k not in before or before[k].get("result") not in ("W", "L", "P"))]
    backup_rows = [r for r in after.values() if r.get("origin") == "github-backup"]
    log = _load(ALERTS_DIR / "bet_alerts_log.json", {})
    w0 = win["start"] or win["runs"][0]["at"]
    alerts = [dict(a, id=k) for k, a in log.items() if isinstance(a, dict) and a.get("origin") == "github-backup"
              and (_ts(a.get("alerted_at")) or now) >= w0]
    pushes = [dict(v, key=k) for k, v in _load(ALERTS_DIR / "push_log.json", {}).items()
              if (_ts(v.get("at")) or now) >= w0]
    picks = backup_picks(win, picks_dir)
    open_items = ([{"type": "bet_alert", "sport": a["sport"], "game": a["game"], "tip_time": a["tip_time"],
                    "bet": a["bet"], "price": a["price"], "book": a["book"]} for a in alerts
                   if (_ts(a.get("tip_time")) or now) > now] +
                  [{"type": "backup_pick", "sport": p["sport"], "game": p["game"], "tip_time": p["tip_time"],
                    "bet": p["pick"], "price": p["price"], "book": p["book"]} for p in picks
                   if (_ts(p.get("tip_time")) or now) > now])
    sources = _load(HIST_DIR / "source_status.json", {})
    doc = {
        "generated_at": now.strftime("%Y-%m-%dT%H:%M:%SZ"),
        "offline_window": {"start": w0.strftime("%Y-%m-%dT%H:%M:%SZ"), "end": end_s, "start_pt": _pt(w0),
                           "end_pt": _pt(win["end"]), "hours": round((win["end"] - w0).total_seconds() / 3600, 1),
                           "backup_runs": len(win["runs"]),
                           "runs": [{"at_pt": _pt(r["at"]), "message": r["message"]} for r in win["runs"]]},
        "phone_pushes_sent": pushes,
        "backup_picks": picks,
        "backup_alerts": [{k: a.get(k) for k in ("id", "sport", "game", "tip_time", "bet", "price", "book", "confidence",
                                                  "kind", "alerted_at")} for a in alerts],
        "open_to_recheck": open_items,
        "results_graded": {"count": len(graded),
                           "rows": [{k: r.get(k) for k in ("date", "source", "origin", "sport", "game", "side_text", "result",
                                                           "units")} for r in graded][:60],
                           "record_this_catch_up": _rec(graded),
                           "backup_record_all_time": _rec([r for r in backup_rows if r.get("result") in ("W", "L", "P")]),
                           "grading": g},
        "data_gaps": data_gaps(win, lines, sources),
        "training_data": {"line_rows_imported": {"cons": lines.get("cons", 0), "snaps": lines.get("snaps", 0)},
                          "line_import_error": lines.get("error", ""),
                          "tracked_rows_from_backup": len(backup_rows),
                          "note": ("weekly_retune.py and backtest.py refit from the re-fetched game history, so the "
                                   "offline days are included; the move playbook, live move samples and "
                                   "recalibration read tracking.sqlite, which now includes the backup's plays.")},
        "for_locksai": ("Re-check every open_to_recheck item (line, price, injuries, goalies) before mentioning it. The "
                        "owner already got phone_pushes_sent on the phone: do not resend them as new; summarize the "
                        "offline period and the graded results in one message."),
    }
    SUMMARY.parent.mkdir(exist_ok=True)
    SUMMARY.write_text(json.dumps(doc, indent=2, default=str) + "\n")
    STATE.write_text(json.dumps({"last_end": end_s, "at": doc["generated_at"]}) + "\n")
    print(f"catch_up: window {_pt(w0)} to {_pt(win['end'])}, {len(win['runs'])} backup runs, {len(picks)} backup picks, "
          f"{len(alerts)} backup alerts, {len(pushes)} phone pushes, {len(open_items)} open, {len(graded)} graded, "
          f"{lines.get('snaps', 0)} line rows merged, {len(doc['data_gaps'])} gaps -> {SUMMARY}")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--no-grade", action="store_true")
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    try:
        run(Path(a.repo), do_grade=not a.no_grade, force=a.force)
    except Exception as e:
        print(f"catch_up failed (box routine continues): {e!r}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
