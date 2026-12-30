"""health.json: source status, data coverage, history size, CLV and recent algorithm changes (plain text)."""
from __future__ import annotations

import datetime as dt
import json
import re
from pathlib import Path
from zoneinfo import ZoneInfo

from .config import REPORTS, ROOT
from .fetch import FAILURES, SUCCESSES

TZ = ZoneInfo("America/Los_Angeles")
STATE = ROOT / "history" / "source_status.json"
CHANGELOG = ROOT / "CHANGELOG.md"
# display name -> substrings of fetch source labels that belong to it
SOURCES = {
    "ESPN scoreboards and scores": ["scoreboard"],
    "ESPN injury reports (NBA, NHL, NFL, NCAAF)": ["injuries"],
    "ESPN box scores (player minutes)": ["box score"],
    "ESPN game summaries (goalie stats, BPI)": ["summary", "BPI"],
    "Action Network odds, openers and public splits": ["Action Network"],
    "Action Network player props page": ["Action Network props"],
    "Daily Faceoff starting goalies": ["Daily Faceoff"],
    "NHL official API": ["NHL official", "nhl_api"],
    "MoneyPuck expected goals": ["MoneyPuck"],
    "BartTorvik T-Rank": ["T-Rank", "BartTorvik", "barttorvik"],
    "bettingedge.grok.me public pages": ["bettingedge"],
    "FanDuel Sportsbook direct (lines and props)": ["FanDuel Sportsbook direct"],
    "NBA official injury report": ["NBA official injury"],
    "stats.nba.com (NBA pace and efficiency)": ["stats.nba.com"],
    "ScoresAndOdds public splits (cross-check)": ["ScoresAndOdds"],
    "Open-Meteo weather and geocoding (football)": ["Open-Meteo"],
    "ESPN UFC fight cards and results": ["ESPN UFC"],
}
# fetch labels containing one of these words do not count for that display name (they have their own entry)
EXCLUDE = {"Action Network odds, openers and public splits": ["props"]}
# Earlier display names -> current name. Their saved status is carried over, then the old key is removed.
LEGACY_NAMES = {"ESPN injury reports (NBA, NHL)": "ESPN injury reports (NBA, NHL, NFL, NCAAF)"}
# Intentionally unused (blocked, paid, or not depended on). Status is 'unavailable'
# so the site only alerts on degraded/down for sources we actually need.
ALWAYS_DOWN = {"Caesars Sportsbook direct feed": "Not needed: Caesars blocks scripts (HTTP 403, rechecked Dec 15, 2026); Caesars lines come via Action Network",
               "DraftKings Sportsbook direct feed": "Not needed: DraftKings blocks scripts (HTTP 403, rechecked Dec 15, 2026); DraftKings lines come via Action Network and ESPN",
               "VSIN DraftKings betting splits": "Not needed: VSIN's splits page blocks scripts (HTTP 403, rechecked Dec 15, 2026); public bet and money splits come from Action Network and ScoresAndOdds",
               }
ODDS_API_NAME = "The Odds API (Pinnacle + US books)"


def _now_pt() -> str:
    return dt.datetime.now(TZ).strftime("%b %-d, %-I:%M %p PT")


def migrate_status(st: dict) -> dict:
    """Carry a renamed source's saved status to its new name and drop never-used leftovers. Without this a
    stale empty entry from an older name made watchdog warn "no successful fetch recorded" forever."""
    for old, new in LEGACY_NAMES.items():
        if old in st:
            o = st.pop(old)
            cur = st.setdefault(new, {})
            if o.get("last_ok") and (not cur.get("last_ok") or o["last_ok"] > cur["last_ok"]):
                cur.update({k: v for k, v in o.items() if v})
    for name in [n for n, v in st.items() if n not in SOURCES and n not in ALWAYS_DOWN and not v]:
        del st[name]   # empty placeholder from a source name that no longer exists
    return st


def update_status(extra_ok: list[str] = (), extra_fail: dict[str, str] | None = None) -> dict:
    """Merge this run's fetch successes/failures into history/source_status.json."""
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    now_iso = dt.datetime.now(dt.timezone.utc).isoformat(timespec="seconds")
    st = migrate_status(st)
    oks = list(SUCCESSES) + list(extra_ok)
    fails = [(f["source"], str(f["error"])) for f in FAILURES] + list((extra_fail or {}).items())
    for name, keys in SOURCES.items():
        s = st.setdefault(name, {})
        ex = [x.lower() for x in EXCLUDE.get(name, [])]

        def _hit(src: str) -> bool:
            sl = src.lower()
            return any(k.lower() in sl for k in keys) and not any(x in sl for x in ex)
        hit_ok = any(_hit(o) for o in oks)
        hit_fail = [err for src, err in fails if _hit(src)]
        if hit_ok:
            s["last_ok"], s["last_ok_pt"] = now_iso, _now_pt()
        if hit_fail:
            s["last_fail"], s["last_error"] = now_iso, hit_fail[0][:80]
        elif hit_ok:
            s.pop("last_error", None)
    STATE.parent.mkdir(parents=True, exist_ok=True)
    STATE.write_text(json.dumps(st, indent=1))
    return st


USING_SAVED = "Using saved data"
CACHED_FALLBACK_FRESH_H = 24   # a failed fetch with a saved copy this recent is not a site "Data issue"


def _short_source(name: str) -> str:
    return str(name or "the source").split(" (")[0].strip() or "the source"


def failure_phrase(err: str) -> str:
    """Plain words for a fetch error (never the raw Python exception text, which broke the phone layout)."""
    e = str(err or "").lower()
    if "timeout" in e or "timed out" in e:
        return "was slow"
    if "403" in e or "401" in e or "bot check" in e:
        return "refused the request"
    if "non-json" in e:
        return "sent an unexpected response"
    if any(k in e for k in ("connection", "resolve", "dns", "network", "unreachable")):
        return "could not be reached"
    return "did not respond"


def _status(s: dict, name: str = "") -> tuple[str, str]:
    now = dt.datetime.now(dt.timezone.utc)
    ok = s.get("last_ok")
    age_h = (now - dt.datetime.fromisoformat(ok)).total_seconds() / 3600 if ok else None
    failed_last = s.get("last_fail") and (not ok or s["last_fail"] >= ok)
    if age_h is None:
        return "down", "no successful fetch recorded yet"
    if failed_last:
        short, why = _short_source(name), failure_phrase(s.get("last_error", ""))
        if age_h < CACHED_FALLBACK_FRESH_H:   # saved copy is fresh, but the source itself failed its latest fetch
            return USING_SAVED, f"{short} {why}; using the last saved copy"
        return "down", f"{short} {why}; the last saved copy is more than a day old"
    if age_h > 36:
        return "degraded", "not refreshed in the last 36 hours"
    return "ok", "cached between runs; refreshed when stale"


def changes(limit: int = 10) -> list[dict]:
    """CHANGELOG.md lines of the form '- YYYY-MM-DD | change | reason', newest first."""
    out = []
    if CHANGELOG.exists():
        for line in CHANGELOG.read_text().splitlines():
            m = re.match(r"^- (\d{4}-\d{2}-\d{2}) \| (.+?) \| (.+)$", line.strip())
            if m:
                c, r = plain_change(_clean(m.group(2)), _clean(m.group(3)))
                out.append({"date": m.group(1), "change": c, "reason": r})
    return sorted(out, key=lambda c: c["date"], reverse=True)[:limit]

def _apply_fallback_notes(sources: list[dict]) -> None:
    """Dec 21 2026: when a primary source is down but an automatic backup supplied fresh data this run, say so
    (status ok) instead of showing the source as broken or stale."""
    by = {x["name"]: x for x in sources}
    try:   # NBA pace / efficiency from ESPN box scores while stats.nba.com times out
        from .nba_stats import fallback_state
        fb = fallback_state()
        row = by.get("stats.nba.com (NBA pace and efficiency)")
        if row is not None and fb.get("active") and time_fresh(fb.get("built_at"), 12):
            when = dt.datetime.fromtimestamp(float(fb["built_at"]), TZ).strftime("%b %-d, %-I:%M %p PT")
            latest = fb.get("latest_game") or ""
            try:
                latest = dt.date.fromisoformat(latest).strftime("%b %-d")
            except ValueError:
                pass
            row["status"] = "degraded"
            row["note"] = _clean(f"ESPN fallback active: NBA pace and efficiency computed from ESPN box scores "
                                 f"({fb.get('teams', 0)} teams, {fb.get('games', 0)} games, latest {latest}; built {when}) "
                                 "while stats.nba.com is not responding")
    except Exception:
        pass
    try:   # NCAAB ratings backup while BartTorvik refuses requests
        from .ncaab_backup import backup_state
        bb = backup_state()
        row = by.get("BartTorvik T-Rank")
        if row is not None and bb.get("active") and time_fresh(bb.get("built_at"), 12):
            row["status"] = "degraded"
            row["note"] = _clean(bb.get("note") or "Backup college ratings in use while BartTorvik is unavailable")
    except Exception:
        pass
    try:   # props from FanDuel direct while the Action Network props page fails or has not posted
        from .fanduel import props_fallback_state
        pf = props_fallback_state()
        row = by.get("Action Network player props page")
        normal_partial = (row is not None and row["status"] == "ok" and pf.get("an_lines")
                          and pf.get("an_problem") == "had not posted lines for this date yet")
        if normal_partial:
            row["note"] = _clean("Action Network is supplying player prop lines; some later dates have not posted lines yet")
        elif row is not None and pf.get("fanduel_lines") and time_fresh(pf.get("built_at"), 12) \
                and (row["status"] != "ok" or pf.get("an_problem")):
            row["status"] = "degraded"
            row["note"] = _clean(f"FanDuel direct is supplying player prop lines ({pf['fanduel_lines']} lines this run)"
                                 + ("; the Action Network props page " + pf["an_problem"] if pf.get("an_problem") else ""))
    except Exception:
        pass



def _pt(iso: str) -> str:
    try:
        return dt.datetime.fromisoformat(str(iso).replace("Z", "+00:00")).astimezone(TZ).strftime("%b %-d, %-I:%M %p PT")
    except Exception:
        return ""



ODDS_API_NAME_PREFIX = "The Odds API"
_BUDGET_RE = re.compile(r"Free tier: (\d+|\?) of 500 monthly requests left; budget guard (\d+)/(\d+) credits used today")


def _health_git_roots() -> list[Path]:
    """Folders that may be the data repo checkout holding health.json (box: sibling repo; Actions: parent of engine/)."""
    import os
    roots = []
    env = os.environ.get("BE_DATA_REPO")
    if env:
        roots.append(Path(env))
    roots += [ROOT.parent, ROOT.parent / "bettingedge-data-repo"]
    return [r for r in roots if (r / ".git").exists() and (r / "health.json").exists()]


def published_budget(now: dt.datetime | None = None) -> dict:
    """Real Odds API budget for a runner without the key or without data_cache/odds_api_budget.json (GitHub Actions
    backup, Dec 22 2026: health.json said "0/15 credits used today" and "? of 500" while the budget was 15/15 and 473
    left). Reads the Odds API row of the published health.json history (git log, newest first, last 3 Pacific days):
    daily_used = the newest truthful count written on today's Pacific date (0 if none yet today); remaining = the newest
    truthful monthly count from this calendar month. Never calls the API. Returns {} when nothing is found."""
    import subprocess
    now_pt = (now or dt.datetime.now(dt.timezone.utc)).astimezone(TZ)
    today = now_pt.date()
    for repo in _health_git_roots():
        try:
            log = subprocess.run(["git", "-C", str(repo), "log", "--format=%H %cI", "-n", "80", "--since",
                                  (today - dt.timedelta(days=3)).isoformat(), "--", "health.json"],
                                 capture_output=True, text=True, timeout=20).stdout.split("\n")
        except Exception:
            continue
        out: dict = {}
        for line in log:
            parts = line.split()
            if len(parts) != 2:
                continue
            sha, when = parts
            try:
                day = dt.datetime.fromisoformat(when).astimezone(TZ).date()
            except ValueError:
                continue
            try:
                doc = json.loads(subprocess.run(["git", "-C", str(repo), "show", f"{sha}:health.json"],
                                                capture_output=True, text=True, timeout=20).stdout or "{}")
            except Exception:
                continue
            for s in doc.get("sources", []) if isinstance(doc, dict) else []:
                if not str(s.get("name", "")).startswith(ODDS_API_NAME_PREFIX):
                    continue
                m = _BUDGET_RE.search(str(s.get("note", "")))
                if not m or m.group(1) == "?":
                    continue
                if "remaining" not in out and day.year == today.year and day.month == today.month:
                    out["remaining"] = int(m.group(1))
                if "daily_used" not in out and day == today:
                    out["daily_used"] = int(m.group(2))
            if "remaining" in out and "daily_used" in out:
                break
        if out:
            out.setdefault("daily_used", 0)
            return out
    return {}


def _budget_for_note(b: dict, st: dict):
    """(remaining, daily_used) for the Odds API health note; falls back to published_budget() when this runner has no
    budget file (backup runner)."""
    from . import odds_api
    rem = b.get("remaining", st.get("remaining"))
    daily_used = b.get("daily_used")
    # The daily count is only known here when this runner has the budget file. A missing file makes budget() return
    # daily_used 0, and the saved status can still carry the monthly remaining, so neither proves today's count.
    budget_known = odds_api.BUDGET.exists() and daily_used is not None
    if not budget_known:
        st_daily = st.get("daily_used")
        if st_daily is not None and _status_is_today(st):
            daily_used, budget_known = st_daily, True
    if not budget_known or rem is None:
        pub = published_budget()
        if rem is None and pub.get("remaining") is not None:
            rem = pub["remaining"]
        if not budget_known and pub.get("daily_used") is not None:
            daily_used = pub["daily_used"]
    return rem, (daily_used or 0)


def _status_is_today(st: dict) -> bool:
    """True when the saved Odds API status was written on today's Pacific date."""
    try:
        ts = st.get("updated_epoch")
        if ts:
            return dt.datetime.fromtimestamp(float(ts), dt.timezone.utc).astimezone(TZ).date() == dt.datetime.now(dt.timezone.utc).astimezone(TZ).date()
    except Exception:
        pass
    return False


def _kenpom_next_try(kenpom) -> str:
    """Say honestly when KenPom will be contacted again (the 12 h refusal pause and the once-a-day limit)."""
    try:
        nxt = kenpom.next_attempt_epoch()
    except Exception:
        nxt = None
    if nxt:
        return (f"KenPom is contacted at most about once a day; the next refresh attempt is no earlier than {_pt_epoch(nxt)}. "
                "Newer ratings saved by the daily 5:15 AM PT GitHub backup are picked up automatically.")
    return ("KenPom is contacted at most about once a day; the next scheduled refresh will try again, and newer ratings "
            "saved by the daily 5:15 AM PT GitHub backup are picked up automatically.")


def _pt_epoch(ts: float) -> str:
    try:
        return dt.datetime.fromtimestamp(float(ts), dt.timezone.utc).astimezone(TZ).strftime("%b %-d, %-I:%M %p PT")
    except Exception:
        return "later"


def _paid_source_rows() -> list[dict]:
    """KenPom and The Odds API rows (Dec 22 2026), from their saved status files in data_cache. Never raises."""
    rows = []
    try:
        from . import kenpom
        st = kenpom.status()
        doc = kenpom.cached()
        a = kenpom.age_h(doc)
        if doc.get("teams") and kenpom.refresh_failed(st, doc):
            why = failure_phrase(st.get("error") or "")
            when = _pt(st.get("last_fail", ""))
            saved = _pt(doc.get("updated_at", ""))
            origin = "saved by the backup run" if doc.get("copied_from") == "shared backup" else "saved"
            note = (f"KenPom {why}" + (f" on {when}" if when else "") +
                    f"; using saved ratings for {len(doc['teams'])} D-I teams" +
                    (f", {origin} {saved}" if saved else "") +
                    ". KenPom is still used in the college basketball rating blend trial. "
                    + _kenpom_next_try(kenpom))
            rows.append({"name": "KenPom", "status": USING_SAVED, "last_ok": saved, "note": _clean(note)})
        elif doc.get("teams") and a is not None and a < 36:
            login = "logged in" if doc.get("logged_in") else "public ratings table, no login needed"
            note = (f"KenPom ratings cached: {len(doc['teams'])} D-I teams ({login}); used in the NCAAB rating blend "
                    "trial (KenPom 35%, BartTorvik 35%, ESPN BPI 15%, Haslametrics 15%)")
            if a >= kenpom.TTL_H:
                note += f"; saved copy is {a:.0f} hours old"
            rows.append({"name": "KenPom", "status": "ok", "last_ok": _pt(doc.get("updated_at", "")), "note": _clean(note)})
        elif not kenpom.configured():
            rows.append({"name": "KenPom", "status": "unavailable", "last_ok": "",
                         "note": "KenPom login is not set up on this runner; free college ratings (BartTorvik, ESPN BPI, "
                                  "Haslametrics) are used instead"})
        else:
            rows.append({"name": "KenPom", "status": "degraded", "last_ok": _pt(st.get("last_ok", "")),
                         "note": _clean("KenPom ratings not cached" + (f" ({st.get('error')})" if st.get("error") else ""))
                                 if not doc.get("teams") else "KenPom saved copy is more than 36 hours old"})
    except Exception:
        rows.append({"name": "KenPom", "status": "unavailable", "last_ok": "", "note": "KenPom status not available"})
    try:
        from . import odds_api
        st = odds_api.status()
        b = odds_api.budget()
        if not odds_api.configured() and not st.get("sports"):
            rows.append({"name": ODDS_API_NAME, "status": "not_configured", "last_ok": "",
                         "note": "The Odds API key is not set up on this runner; Pinnacle lines come from the free "
                                  "public Pinnacle reference feed instead"})
        else:
            sps = st.get("sports") or {}
            games = sum(int(v.get("events", 0)) for v in sps.values())
            pin = sum(int(v.get("with_pinnacle", 0)) for v in sps.values())
            fresh = time_fresh(st.get("updated_epoch"), 36)
            rem, daily_used = _budget_for_note(b, st)
            parts = ", ".join(f"{k.upper()} {v.get('events', 0)}" for k, v in sps.items())
            note = (f"{games} games fetched ({parts}); {pin} with Pinnacle lines. Free tier: {rem if rem is not None else '?'} "
                    f"of 500 monthly requests left; budget guard {daily_used}/{odds_api.DAILY_CREDIT_CAP} credits "
                    f"used today, reserve floor {odds_api.RESERVE_FLOOR}")
            status = "ok" if sps and fresh else ("degraded" if sps else "down")
            failed_sports = [k.upper() for k, v in sps.items() if isinstance(v, dict)
                             and str(v.get("note") or "").startswith("error")]
            if failed_sports and games:
                status = USING_SAVED
                note = ("The latest odds refresh failed for " + ", ".join(failed_sports) +
                        "; using saved data where available. " + note)
            if not odds_api.configured():
                note += "; key not set on this runner, showing the last saved pull"
            rows.append({"name": ODDS_API_NAME, "status": status, "last_ok": _pt(st.get("last_fetch") or ""),
                         "note": _clean(note)})
    except Exception:
        rows.append({"name": ODDS_API_NAME, "status": "not_configured", "last_ok": "", "note": "Odds API status not available"})
    return rows


def _covers_ncaab_row() -> dict | None:
    """Covers NCAAB injury report row (Dec 22 2026), from the saved page in data_cache. Shown only while a saved copy
    from the last 36 h parses into real injury rows (never a down/degraded row for a supplement with ESPN-style
    fallback to missed-game estimates). Never raises."""
    try:
        import gzip
        import time as _t
        from . import covers_injuries as C
        f = C.CACHE_FILE
        if not f.exists():
            return None
        age_h = (_t.time() - f.stat().st_mtime) / 3600
        with gzip.open(f, "rt") as fh:
            text = fh.read()
        rows = C.parse_html(text) if C.page_is_report(text) else []
        if not rows or age_h >= 36:
            return None
        teams = len({r["team_slug"] for r in rows})
        note = (f"{len(rows)} NCAAB injury listings across {teams} teams; used as the NCAAB injury report in the "
                "player injury adjustment, injuries.json and the injury check (stale notes dropped when the player "
                "has played since); missed-game estimates fill in otherwise")
        stamp = dt.datetime.fromtimestamp(f.stat().st_mtime, dt.timezone.utc).isoformat()
        return {"name": "Covers NCAAB injury report", "status": "ok", "last_ok": _pt(stamp), "note": _clean(note)}
    except Exception:
        return None



def time_fresh(ts, hours: float) -> bool:
    try:
        return (dt.datetime.now(dt.timezone.utc).timestamp() - float(ts)) < hours * 3600
    except (TypeError, ValueError):
        return False


FEED_WORDS = {"games": "the games feed", "model": "the model feed", "results": "the results feed",
              "ufc": "the UFC feed", "football_week": "the football week feed", "odds_check": "the odds check feed",
              "picks": "the picks feed", "moves": "the line moves feed", "public": "the public money feed",
              "injuries": "the injuries feed", "player_props": "the player props feed", "health": "the health feed",
              "status": "the status feed", "manifest": "the manifest", "calibration": "the calibration file"}


# Plain-language versions of CHANGELOG entries for the site's "Recent model changes" list. Matched on a distinctive
# phrase of the (file-name cleaned) change text. CHANGELOG.md itself keeps the developer detail.
PLAIN_CHANGES = [
    ('The Odds API free credits now go to the sharpest times of day',
     'The Odds API free credits now go to the sharpest times of day',
     'Live sweeps only run in two Pacific windows, 8:00-11:30 AM PT (morning lines) and 3:00-5:30 PM PT (pre-tip Pinnacle lines); every other run (midnight early picks, nightly rebuilds, midday and evening checks) reuses the saved rows for 0 credits. A sport with no game still to start on today\'s Pacific slate (checked on the free ESPN scoreboard, saved Odds API rows from today as fallback, otherwise assumed to have games) is skipped as "skipped: no games today". The morning window keeps a pre-tip reserve of 3 credits per active sport, and sports are swept ncaab, nba, nhl, nfl. Daily cap raised from 12 to 15 with a monthly pace guard: min(15, ceil((remaining - 40) / Pacific days left in the month)), and the 40-credit reserve floor is unchanged. A forced refresh can run outside these windows and use the morning reserve, but never exceeds the limits. The site now receives the schedule for updating odds.'),
    ('Week-ahead tracking: monitor',
     "locksAI now tracks games later in the week (NFL 7 days, NCAAF 21, NBA 5, NHL 4, NCAAB 5) and UFC fights up to 28 days ahead, starting when a line is posted. These projections are shown separately from today's games. If a game has already moved when first seen, it is listed without an alert; later moves can trigger alerts. Football weather projections reuse the same day's forecasts.",
     'Vikings at Patriots entered the slate after its total had already moved from 43.5 to 39.5, and there was no locksAI projection for future games. No betting rules or picks changed.'),
    ("gains six optional edge fields",
     "Games now show an edge score and rank: where locksAI differs most from the market, in our direction.",
     "The score starts from the model's edge over the market and is lowered for huge spreads, very large gaps, "
     "mismatched team quality, injury or goalie uncertainty, model Overs (which have not paid in testing) and lines where "
     "the books disagree. The home page lists the best edges first within each tip time."),
    ("totals_leans",
     "Added a Totals leans list (NCAAB Unders where the locksAI total is 4 to 10 points below the market), marked "
     "unproven, tracking only.",
     "In testing, NCAAB Unders with a model gap of 4 or more points won 51.9% (1,223 games over two seasons) and 51.4% "
     "out of sample (383 games), below the 52.4% needed to break even. NBA showed no pattern and model Overs lost. No "
     "pick or alert rule changed."),
    ("NFL line-move alerts",
     "NFL line-move alerts now fire on a spread move of 2 or more points or a total move of 3 or more, plus any smaller "
     "NFL spread move that crosses 3 or 7.",
     "Chosen by the site owner on Dec 8. Other sports are unchanged."),
    ("bet alerts: playbook alerts",
     "Added bet alerts: playbook alerts (a move type with 100 or more past samples and a 55% or better follow or fade rate "
     "that beats the current price's break-even by 2 points) and value alerts (3% or more expected value at the best "
     "current price, medium confidence).",
     "Every threshold comes from past data, so bet alerts keep their own record and are not added to the main record."),
    ("Feed fixes from the live site check",
     "Feed fixes after a live site check (no model change): results now show a record for each category, started games "
     "drop off every hour, win chances stay between 2% and 98%, public splits follow the board's away and home order, "
     "and the odds check notes when one book differs from the consensus.",
     "The site had shown mismatched records, old games, 100% chances and swapped home and away splits. No thresholds or "
     "ratings changed."),
    ("Feed hygiene",
     "Cleaner feed text: plain-English playbook labels, and hockey puck-line side flips are no longer counted as moves.",
     "A site audit found raw labels, false 3-goal puck-line moves and a coverage count that did not match the board."),
    ("NFL and NCAAF added",
     "NFL and NCAAF added to locksAI (team ratings plus home field).",
     "The closing market beat the model on every test measure, so football projections lean on the market."),
    ("NFL factors ADOPTED",
     "NFL: rest, bye weeks and time-zone shifts are used for the margin; wind, cold and rain or snow for the total.",
     "2026-27 test, 179 games: small gains in margin and total accuracy. Travel and quarterback changes were tested and "
     "not used."),
    ("NCAAF factors ADOPTED",
     "NCAAF: time-zone shifts are used for the margin and cold weather for the total.",
     "2026-27 test, 891 games: small gains. Rest, bye weeks, travel, wind and rain were tested and not used."),
    ("UFC model and",
     "UFC model added (fighter ratings from ESPN results since 2008, odds from Action Network).",
     "In 2026 testing the market beat the UFC model and its flagged plays lost money, so UFC picks are paper only."),
]


def plain_change(change: str, reason: str) -> tuple[str, str]:
    for key, c, r in PLAIN_CHANGES:
        if key in change:
            return c, r
    # unknown entries: drop rollback notes and developer phrasing, keep the rest
    reason = re.sub(r"\s*Rollback:.*$", "", reason).strip()
    reason = re.sub(r"\bOwner (wants|asked for|chose)\b", "Requested:", reason)
    return change, reason


def no_file_names(s: str) -> str:
    """Replace internal file and script names (games.json, betting_model/edge_rank.py, best_bets.py) with plain words.
    health.json is shown on the site's health page."""
    s = re.sub(r"\b(?:[\w.-]+/)*(\w+)\.json\b", lambda m: FEED_WORDS.get(m.group(1).lower(), "the data feed"), s)
    s = re.sub(r"\b(?:betting_model|ci|tests|history|alerts|bets|inputs|reports|engine)/", "", s)   # code folder prefixes
    s = re.sub(r"\b(\w+)\.py\b", lambda m: m.group(1).replace("_", " "), s)
    s = re.sub(r"\b(?:[\w-]+/)*(\w+)\.sqlite\b", "the tracking database", s)
    s = re.sub(r"\bthe the\b", "the", s)
    for k, w in FEED_WORDS.items():          # bare 'odds_check notes' style mentions of a feed
        if "_" in k:
            s = re.sub(rf"\b{k}\b(?!\.\w)(?!\s+(?:feed|money))", w, s)
    return s


def _clean(s: str) -> str:
    from .feed import plain
    s = no_file_names(s)
    s = s.replace("->", "to").replace(">=", "at least ").replace("<", "under ").replace(">", "over ")
    s = s.replace("not-a-number", "a missing number").replace("NaN", "a missing number")
    s = re.sub(r"\bpandas\b", "the data table", s, flags=re.I)
    return plain(s)


def _coverage_block(coverage: dict) -> dict:
    from .feed import plain
    n = int(coverage.get("games_total", 0) or 0)
    note = coverage.get("note") or (
        f"{n} games in games.json (today and tomorrow, Pacific). "
        "The other counts are how many of those games have each kind of data.")
    out = {k: int(coverage.get(k, 0) or 0) for k in
           ("games_total", "games_with_injury_data", "games_with_opening_line",
            "games_with_public_split", "games_with_goalie_or_lineup_info")}
    out["note"] = plain(no_file_names(note))
    return out


def backtest_games() -> tuple[int, str]:
    n = 0
    files = sorted(REPORTS.glob("backtest_*.json"))
    if files:
        res = json.loads(files[-1].read_text()).get("results", {})
        for r in res.values():
            for k in ("tuning_season", "test_season"):
                v = r.get(k, {})
                n += int(v.get("games", v.get("n", 0)) or 0) if isinstance(v, dict) else 0
    if n == 0:
        files = sorted(REPORTS.glob("injury_backtest_*.json"))
        if files:
            for r in json.loads(files[-1].read_text()).values():
                if isinstance(r, dict) and "train_without" in r:
                    n += r["train_without"]["n"] + r["test_without"]["n"]
    return n, "2025-26 (tuning) and 2026-27 to date (out-of-sample test)"


def _mark_saved_sources(sources: list[dict], st: dict) -> None:
    """Distinguish a failed refresh that still serves this source's saved data from normal cache reuse."""
    alternatives = ("ESPN fallback active", "FanDuel direct is supplying player prop lines", "Backup college ratings")
    for row in sources:
        name = row.get("name")
        if name in SOURCES:
            s = st.get(name, {})
            ok, fail = s.get("last_ok"), s.get("last_fail")
            note = str(row.get("note") or "")
            if ok and fail and fail >= ok and not any(x in note for x in alternatives):
                original, _ = _status(s, name)
                alt = False
                try:
                    if name == "BartTorvik T-Rank":
                        from .ncaab_backup import backup_state
                        bb = backup_state()
                        alt = bool(bb.get("active") and time_fresh(bb.get("built_at"), 12))
                except Exception:
                    pass
                if not alt and original in (USING_SAVED, "down"):
                    row["status"], text = _status(s, name)
                    row["note"] = _clean(text if original != "down" else
                                         text + "; only older saved data is available")
        elif name == BTV_PLAYERS_NAME:
            try:
                from . import barttorvik_players as BP
                b = BP.status()
                if b.get("last_error") and (not b.get("last_ok") or
                        str(b.get("last_error_at") or "") >= str(b.get("last_ok") or "")):
                    row["status"] = USING_SAVED
                    row["note"] = _clean("BartTorvik player stats " + failure_phrase(b["last_error"]) +
                                         "; using the last saved copy. " + row["note"])
            except Exception:
                pass
        elif name == WX_NAME:
            try:
                from . import weather
                w = weather.status()
                err, ok = w.get("last_error"), w.get("last_ok")
                if err and ok and str(w.get("last_error_at") or "") >= str(ok):
                    row["status"] = USING_SAVED
                    # Remove raw error text appended by the weather row.
                    text = str(row.get("note") or "")
                    text = text.replace(" Last error: " + _clean(str(err)) + ".", "")
                    row["note"] = _clean("Open-Meteo " + failure_phrase(err) + "; using the last saved copy. " + text)
            except Exception:
                pass


def public_status(rows: list[dict]) -> None:
    """Publish degraded for consumers while displaying why: the source is using saved data."""
    for row in rows:
        if row.get("status") == USING_SAVED:
            row["status"] = "degraded"
            row["status_label"] = USING_SAVED
            note = str(row.get("note") or "")
            if not note.startswith(USING_SAVED + ":"):
                row["note"] = _clean(f"{USING_SAVED}: {note}")


def _pinnacle_snapshot_rows() -> list[dict]:
    """Health rows for the pregame near-close free Pinnacle snapshots and the Dec 30-31 Odds API boost."""
    import os
    rows = []
    cands = [ROOT / "history" / "pinnacle_snapshot_status.json",
             Path(os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo")) / "engine" / "history" / "pinnacle_snapshot_status.json"]
    doc = {}
    for c in cands:
        try:
            if c.exists():
                d = json.loads(c.read_text())
                for k, v in d.items():
                    if k not in doc or str(v.get("at", "")) > str(doc[k].get("at", "")):
                        doc[k] = v
        except Exception:
            continue
    labels = {"near_close_free_pinnacle": "Near-close Pinnacle snapshots (free public feed)",
              "odds_api_boost": "Extra Odds API Pinnacle sweeps (Dec 30-31 trial)"}
    for key, name in labels.items():
        v = doc.get(key)
        if not v:
            continue
        res = v.get("result")
        note = json.dumps(res, sort_keys=True)[:300] if not isinstance(res, str) else res[:300]
        rows.append({"name": name, "status": "degraded" if v.get("failed") else "ok",
                     "last_ok": _pt(v.get("last_ok") or ""), "note": _clean(f"Last pregame run {_pt(v.get('at') or '')}: {note}")})
    return rows


def build(coverage: dict, summary: dict, next_improvements: list[str]) -> dict:
    st = json.loads(STATE.read_text()) if STATE.exists() else {}
    sources = []
    for name in SOURCES:
        status, note = _status(st.get(name, {}), name)
        sources.append({"name": name, "status": status, "last_ok": st.get(name, {}).get("last_ok_pt", ""), "note": _clean(note)})
    _apply_fallback_notes(sources)
    # ALWAYS_DOWN sources stay recorded in backend (ALWAYS_DOWN above) and are omitted from public health.json.
    sources.extend(_paid_source_rows())
    _cov = _covers_ncaab_row()
    if _cov:
        sources.append(_cov)
    _wx = _open_meteo_outdoor_row()
    if _wx:
        sources.append(_wx)
    _btvp = _barttorvik_players_row()
    if _btvp:
        sources.append(_btvp)
    try:
        from . import integrity
        sources.append(integrity.health_row(repo_dir=None))
    except Exception as e:
        sources.append({"name": "Record integrity check", "status": "degraded", "last_ok": "",
                        "note": f"Record integrity check could not run: {type(e).__name__}"})
    try:  # 2026-12-29 audit: near-close free Pinnacle snapshots and the temporary Dec 30-31 Odds API boost
        sources.extend(_pinnacle_snapshot_rows())
    except Exception:
        pass
    _mark_saved_sources(sources, st)
    public_status(sources)
    bt, seasons = backtest_games()
    clv_n = int(summary.get("clv_samples", 0))
    return {
        "updated_at": dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ"),
        "sources": sources,
        "coverage": _coverage_block(coverage),
        "history": {"backtest_games": int(bt), "seasons": seasons, "settled_picks": int(summary.get("n_settled_plays", 0)),
                    "settled_moves": int(summary.get("n_settled_signals", 0))},
        "clv": {"avg": str(summary.get("clv_avg", "")), "samples": clv_n,
                "note": ("No settled plays with a closing line yet." if clv_n == 0 else
                         "Average closing line value by bet type: spreads and totals in points, moneylines in percent. "
                         + (str(summary.get("clv_rate_note") or "") + " " if summary.get("clv_rate_note") else "")
                         + ("Needs a few hundred samples before it means much." if clv_n < 300 else "")).strip()},
        "changes": changes(10),
        "next_improvements": [_clean(x) for x in next_improvements][:8],
    }



BTV_PLAYERS_NAME = "BartTorvik NCAAB player stats"


def _barttorvik_players_row() -> dict | None:
    """BartTorvik NCAAB player stats row (Dec 22 2026), from data_cache/barttorvik_players written by
    betting_model/barttorvik_players.py. Never raises."""
    try:
        import gzip
        import time as _t
        from . import barttorvik_players as BP
        from . import injuries
        f = BP._cache_file(BP.SEASON_YEAR)
        if not f.exists():
            return None
        age_h = (_t.time() - f.stat().st_mtime) / 3600
        with gzip.open(f, "rt") as fh:
            rows = BP.parse_csv(fh.read())
        if not rows:
            return None
        src = injuries.LAST_SOURCES.get("ncaab", {}) if isinstance(injuries.LAST_SOURCES, dict) else {}
        bp = src.get("barttorvik_players") or {}
        teams = len({r["team"] for r in rows})
        note = (f"{len(rows)} D-I players across {teams} teams, 2026-27 season (year {BP.SEASON_YEAR}), 18 h cache: minutes %, "
                "usage and player performance ratings. Used by the college basketball player injuries trial to price injured NCAAB "
                "players by replacement value (previous injury adjustment kept as control)")
        if bp:
            note += f"; last run source: {bp.get('source')}"
        note += "."
        st = BP.status()
        if age_h <= 36 and not (bp.get("source") == "none"):
            status = "ok"
        elif age_h <= 24 * 7:
            status = "degraded"
            note += f" Saved copy is {age_h:.0f} h old."
        else:
            status = "down"
        if st.get("last_error") and status != "ok":
            note += f" Last error: {st.get('last_error')}."
        stamp = dt.datetime.fromtimestamp(f.stat().st_mtime, dt.timezone.utc)
        return {"name": BTV_PLAYERS_NAME, "status": status,
                "last_ok": stamp.astimezone(TZ).strftime("%b %-d, %-I:%M %p PT"), "note": _clean(note)}
    except Exception:
        return None


WX_NAME = "Open-Meteo outdoor weather"


def _open_meteo_outdoor_row() -> dict | None:
    """Open-Meteo outdoor weather row (Dec 22 2026), from data_cache/open_meteo_outdoor_status.json written by
    betting_model/weather.py on every live forecast fetch. Never raises."""
    try:
        from . import weather
        st = weather.status()
        if not st:
            return None

        def age_h(iso):
            if not iso:
                return None
            t = dt.datetime.fromisoformat(str(iso).replace("Z", "+00:00"))
            if t.tzinfo is None:
                t = t.replace(tzinfo=dt.timezone.utc)
            return (dt.datetime.now(dt.timezone.utc) - t).total_seconds() / 3600
        ok_age = age_h(st.get("last_ok"))
        err_age = age_h(st.get("last_error_at"))
        sps = st.get("sports") or {}
        parts = []
        for sp in ("nfl", "ncaaf"):
            c = sps.get(sp)
            if c:
                parts.append(f"{sp.upper()} {c.get('games', 0)} games: {c.get('outdoor', 0)} outdoor "
                             f"({c.get('outdoor_with_forecast', 0)} with a kickoff forecast), {c.get('indoor', 0)} indoor, "
                             f"{c.get('adjusted', 0)} with a weather total adjustment")
        note = "Hourly kickoff forecast (wind, gusts, rain, snow, temperature) for outdoor NFL/NCAAF stadiums, 3 h cache; "
        note += "; ".join(parts) if parts else "no football slate checked yet"
        note += ". Used by the outdoor weather totals trial (live totals, pre-weather control tracked)."
        if ok_age is not None and ok_age <= 36 and not (st.get("last_error") and err_age is not None and err_age < ok_age):
            status = "ok"
        elif ok_age is not None and ok_age <= 72:
            status = "degraded"
            note += f" Last error: {st.get('last_error')}." if st.get("last_error") else ""
        else:
            status = "down" if st.get("last_error") else "degraded"
            note += f" Last error: {st.get('last_error')}." if st.get("last_error") else ""
        last = ""
        if st.get("last_ok"):
            t = dt.datetime.fromisoformat(st["last_ok"])
            if t.tzinfo is None:
                t = t.replace(tzinfo=dt.timezone.utc)
            last = t.astimezone(TZ).strftime("%b %-d, %-I:%M %p PT")
        return {"name": WX_NAME, "status": status, "last_ok": last, "note": _clean(note)}
    except Exception:
        return None
