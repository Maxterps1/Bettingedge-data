#!/usr/bin/env python3
"""Pregame recheck (added 2026-12-15): ~45 minutes before tip, re-pull NHL starting goalies and NBA late scratches for
today's picks and mark each pick ok / pulled / downgraded in pregame.json (a separate feed; picks.json is never touched).

  python pregame_recheck.py --repo DATA_REPO [--window 45] [--due]
    --due   stdlib only: print run=true|false (and write it to $GITHUB_OUTPUT) when a NBA/NHL pick tips within the window

Baseline = injuries.json as it was when picks.json was last committed (git show <sha>:injuries.json), i.e. the injury and
goalie picture the pick was made with. Fresh data (free, no login): NHL Daily Faceoff starting goalies (goalies.py),
NBA official injury report PDF (nba_official.py) plus ESPN's injury report (injuries.espn_reports).
Rules:
  NHL: the projected/confirmed starter on the picked team changed -> pulled; on the other team, or on either team for a
       total -> downgraded (the line may move); a starter still not Confirmed/Likely -> downgraded.
  NBA: a key player (|impact| >= 1.0 pts in the baseline) newly Out/Doubtful on the picked team -> pulled; on the other
       team or in a total -> downgraded; any other player newly ruled Out -> downgraded (impact not measured).
  Anything else -> ok. A source outage never pulls a pick; it says "recheck could not reach <source>" with status ok.
Runs from .github/workflows/locksai-pregame.yml every 15 minutes (GitHub Actions on the public repo: no paid usage); it
exits in seconds when no pick is due.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import re
import subprocess
import sys
from pathlib import Path
from zoneinfo import ZoneInfo


def _atomic_write(path, text):
    """Write via a temp file and rename, so a crash or a concurrent reader never sees a half-written feed."""
    import os as _os
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    _os.replace(tmp, path)

ROOT = Path(__file__).resolve().parent
PT = ZoneInfo('America/Los_Angeles')
SPORTS = ("NBA", "NHL")
KEY_IMPACT_NBA = 1.0
OUT_STATUSES = ("out", "doubtful")


def _ts(s):
    try:
        t = dt.datetime.fromisoformat(str(s).replace("Z", "+00:00"))
        return t if t.tzinfo else t.replace(tzinfo=PT)
    except ValueError:
        return None


def _norm(s: str) -> str:
    return " ".join(re.sub(r"[^a-z0-9 ]", " ", str(s).lower()).split())


def due_picks(picks_doc: dict, now: dt.datetime, window_min: int) -> list[dict]:
    out = []
    for p in list(picks_doc.get("picks") or []) + list(picks_doc.get("moneylines") or []):
        tip = _ts(p.get("tip_time"))
        if str(p.get("sport", "")).upper() in SPORTS and tip and dt.timedelta(0) < tip - now <= dt.timedelta(minutes=window_min):
            out.append(p)
    return out


def baseline_injuries(repo: Path) -> dict:
    """injuries.json at the commit that last changed picks.json; falls back to the current file."""
    try:
        sha = subprocess.run(["git", "-C", str(repo), "log", "-1", "--format=%H", "--", "picks.json"],
                             capture_output=True, text=True, timeout=30).stdout.strip()
        if sha:
            txt = subprocess.run(["git", "-C", str(repo), "show", f"{sha}:injuries.json"], capture_output=True, text=True,
                                 timeout=30).stdout
            if txt:
                return json.loads(txt)
    except Exception:
        pass
    try:
        return json.loads((repo / "injuries.json").read_text())
    except Exception:
        return {}


def _teams(game: str) -> tuple[str, str]:
    away, _, home = str(game).replace(" @ ", " at ").partition(" at ")
    return away.strip(), home.strip()


def _same_team(a: str, b: str) -> bool:
    a, b = _norm(a), _norm(b)
    return bool(a and b) and (a == b or a in b or b in a or a.split()[-1] == b.split()[-1])


def _last(name: str) -> str:
    n = _norm(re.sub(r"\(G\)", "", str(name)))
    return n.split()[-1] if n else ""


def picked_team(p: dict) -> str:
    """Team the pick backs ('' for a total)."""
    pick = str(p.get("pick", ""))
    if re.match(r"(?i)^(over|under)\b", pick):
        return ""
    away, home = _teams(p.get("game", ""))
    for t in (home, away):
        if t and _norm(pick).startswith(_norm(t)):
            return t
    return ""


def check_nhl(p: dict, base_row: dict | None, dfo_rows: list[dict] | None) -> tuple[str, str]:
    if dfo_rows is None:
        return "ok", "Recheck could not reach Daily Faceoff; goalies not rechecked"
    away, home = _teams(p["game"])
    mine = picked_team(p)
    base = {}
    for n in (base_row or {}).get("notes", []):
        if "(G)" in str(n.get("player", "")) and "starter" in str(n.get("status", "")).lower():
            base[_norm(n.get("team", ""))] = n["player"]
    worst, why = "ok", []
    for team in (away, home):
        now_row = next((r for r in dfo_rows if _same_team(r.get("team", ""), team)), None)
        if not now_row or not now_row.get("goalie"):
            continue
        was = next((g for t, g in base.items() if _same_team(t, team)), None)
        status = str(now_row.get("status") or "")
        if was and _last(was) != _last(now_row["goalie"]):
            hit = "pulled" if (mine and _same_team(team, mine)) else "downgraded"
            why.append(f"{team} goalie changed: {re.sub(r' \(G\)', '', was)} -> {now_row['goalie']} ({status})")
            worst = "pulled" if hit == "pulled" or worst == "pulled" else "downgraded"
        elif status.lower() not in ("confirmed", "likely"):
            why.append(f"{team} starter {now_row['goalie']} still {status or 'unconfirmed'}")
            worst = worst if worst == "pulled" else "downgraded"
    return worst, "; ".join(why) or "Starting goalies unchanged since the pick"


def check_nba(p: dict, base_row: dict | None, fresh: list[dict] | None) -> tuple[str, str]:
    if fresh is None:
        return "ok", "Recheck could not reach the NBA injury reports; scratches not rechecked"
    away, home = _teams(p["game"])
    mine = picked_team(p)
    base = {}
    for n in (base_row or {}).get("notes", []):
        m = re.search(r"([+-]?\d+(?:\.\d+)?)", str(n.get("impact", "")))
        base[_norm(n.get("player", ""))] = (str(n.get("status", "")).lower(), abs(float(m.group(1))) if m else 0.0)
    worst, why = "ok", []
    for r in fresh:
        team = r.get("team", "")
        if not (_same_team(team, away) or _same_team(team, home)):
            continue
        st = str(r.get("status", "")).lower()
        if not any(s in st for s in OUT_STATUSES):
            continue
        was_st, impact = base.get(_norm(r.get("player", "")), ("", 0.0))
        if "out" in was_st or "injured reserve" in was_st or "suspension" in was_st:
            continue                                    # already out when the pick was made
        if impact >= KEY_IMPACT_NBA:
            hit = "pulled" if (mine and _same_team(team, mine)) else "downgraded"
            why.append(f"key player {r['player']} ({team}) now {r['status']} (was {was_st or 'not listed'}, about {impact:.1f} pts)")
        else:
            hit = "downgraded"
            why.append(f"late scratch {r['player']} ({team}) now {r['status']}")
        worst = "pulled" if hit == "pulled" or worst == "pulled" else hit
    return worst, "; ".join(why[:3]) or "No new late scratches since the pick"


def fetch_nhl(date: str):
    sys.path.insert(0, str(ROOT))
    from betting_model import goalies
    df = goalies.daily_faceoff(date)
    return None if df is None or df.empty else df.to_dict("records")


def fetch_nba(today: dt.date):
    sys.path.insert(0, str(ROOT))
    from betting_model import injuries, nba_official
    rows = []
    try:
        off, _ = nba_official.report(today)
        rows += off
    except Exception:
        off = []
    try:
        rows += injuries.espn_reports("nba")
    except Exception:
        pass
    return rows if rows else None


def read_feed(repo: Path) -> dict:
    try:
        d = json.loads((repo / "pregame.json").read_text())
        if (isinstance(d, dict) and isinstance(d.get("checks"), list)
                and all(isinstance(c, dict) and "game" in c and "pick" in c for c in d["checks"])):
            return d
    except (OSError, ValueError):
        pass
    return {"checks": []}


def valid_check(p: dict, checks: list, today: str, now: dt.datetime, window: int = 45) -> tuple[bool, str]:
    """Whether a pick has a successful check made before tip, within the recheck window."""
    tip = _ts(p.get("tip_time"))
    if tip is None:
        return False, "missing"
    for c in reversed(checks):
        if not isinstance(c, dict):
            continue
        if (c.get("date") != today or c.get("game") != p.get("game") or c.get("pick") != p.get("pick")
                or str(c.get("sport", "")).upper() != str(p.get("sport", "")).upper()):
            continue
        if _ts(c.get("tip_time")) != tip:
            continue
        if str(c.get("reason", "")).lower().startswith("recheck could not reach"):
            return False, str(c["reason"])
        try:
            clock = dt.datetime.strptime(str(c.get("checked_at", "")), "%I:%M %p PT").time()
            checked = dt.datetime.combine(dt.date.fromisoformat(today), clock, tzinfo=PT)
        except ValueError:
            return False, "invalid check time"
        # checked_at is stored to the minute.
        if (checked > now.astimezone(PT) or checked > tip
                or checked + dt.timedelta(minutes=1) < tip - dt.timedelta(minutes=window)):
            return False, "check is outside the pregame window"
        return True, ""
    return False, "missing"


def run(repo: Path, now: dt.datetime, window: int, fetchers: dict | None = None, only_needed: bool = False) -> dict:
    picks = json.loads((repo / "picks.json").read_text())
    out_path = repo / "pregame.json"
    old = read_feed(repo)
    today = now.astimezone(PT).date().isoformat()
    keep = {(c["game"], c["pick"]): c for c in old.get("checks", []) if c.get("date") == today}
    due = due_picks(picks, now, window)
    if only_needed:
        due = [p for p in due if str(picks.get("date")) == today
               and not valid_check(p, old["checks"], today, now, window)[0]]
    fetchers = fetchers or {}
    if due:
        inj = {_norm(g.get("game", "")): g for g in baseline_injuries(repo).get("games", [])}
        nhl = nba = "unset"
        for p in due:
            base_row = inj.get(_norm(p["game"]))
            if p["sport"].upper() == "NHL":
                if nhl == "unset":
                    nhl = (fetchers.get("nhl") or fetch_nhl)(today)
                status, why = check_nhl(p, base_row, nhl)
            else:
                if nba == "unset":
                    nba = (fetchers.get("nba") or fetch_nba)(now.astimezone(PT).date())
                status, why = check_nba(p, base_row, nba)
            keep[(p["game"], p["pick"])] = {"date": today, "sport": p["sport"].upper(), "game": p["game"], "pick": p["pick"],
                                            "tip_time": p["tip_time"], "status": status, "reason": why[:280],
                                            "checked_at": now.astimezone(PT).strftime("%-I:%M %p PT")}
    doc = {"updated_at": now.astimezone(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
           "checks": sorted(keep.values(), key=lambda c: c["tip_time"])[:60]}
    def _day(stamp):
        try:
            return dt.datetime.fromisoformat(str(stamp).replace("Z", "+00:00")).astimezone(PT).date().isoformat()
        except ValueError:
            return None
    # Refresh the timestamp at least once per Pacific day even when there is nothing to check, so an empty
    # pregame.json does not look abandoned (it stayed at Dec 15 while checks were empty).
    new_day = _day(old.get("updated_at")) != today
    if due or not out_path.exists() or old.get("checks") != doc["checks"] or new_day or not old.get("updated_at"):
        _atomic_write(out_path, json.dumps(doc, indent=1, ensure_ascii=False) + "\n")
    return doc


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--repo", default=os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo"))
    ap.add_argument("--window", type=int, default=45)
    ap.add_argument("--due", action="store_true")
    ap.add_argument("--if-needed", action="store_true", help="fallback: daily refresh and only missing or failed checks")
    a = ap.parse_args()
    repo, now = Path(a.repo), dt.datetime.now(dt.timezone.utc)
    if a.due:
        try:
            picks = json.loads((repo / "picks.json").read_text())
        except Exception:
            picks = {}
        today = now.astimezone(PT).date().isoformat()
        n = len(due_picks(picks, now, a.window)) if str(picks.get("date")) == today else 0
        # also clear yesterday's checks once a day, or repair a missing/corrupt feed
        pg = read_feed(repo)
        stale = any(c.get("date") != today for c in pg["checks"])
        updated = _ts(pg.get("updated_at"))
        stale = stale or updated is None or updated.astimezone(PT).date().isoformat() != today
        flag = "true" if (n or stale) else "false"
        print(f"run={flag} ({n} NBA/NHL picks tip within {a.window} min)")
        if os.environ.get("GITHUB_OUTPUT"):
            with open(os.environ["GITHUB_OUTPUT"], "a") as f:
                f.write(f"run={flag}\n")
        return 0
    doc = run(repo, now, a.window, only_needed=a.if_needed)
    if a.if_needed:
        print(f"pregame fallback: {len(doc['checks'])} check(s)")
        return 0
    for c in doc["checks"]:
        print(f"{c['status']:10} {c['sport']} {c['game']}: {c['pick']} | {c['reason']}")
    if not doc["checks"]:
        print("no NBA/NHL picks due for a pregame recheck")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
