#!/usr/bin/env python3
"""Guard for the GitHub Actions backup: never publish a feed that is older than, or lost a whole sport from, the one
already on origin/main. Runs inside engine/ci/actions_commit.sh right before staging (GitHub Actions only).

  python ci/guard_feeds.py [--ref origin/main] [--repo .]

Rules, per feed:
  1. If the working copy's updated_at is older than the copy on <ref> (e.g. the box pushed a newer one while this job
     ran), restore the <ref> copy.
  2. games.json, football_week.json, public.json: if <ref> lists upcoming games of a sport and the working copy has none
     of that sport (a source failed on the runner), put that sport's upcoming games from <ref> back. For public.json,
     fully blank rows (no split posted) are never put back: since Dec 8 2026 public.json leaves them out on purpose.
  3. model.json flags and moves.json moves / opening_value: same per-sport restore (by the row's sport).
  4. games.json, football_week.json: per sport AND Pacific tip date. If <ref> has upcoming games of a sport on a date and
     the working copy has fewer of them (e.g. run_daily.py wrote a today-only games.json, Dec 8 2026 10:26 AM PT: 55
     games vs 96 on origin), put the missing (sport, date) games from <ref> back.
  5. model.json: if the working copy lost the totals_leans section that <ref> has, copy it back from <ref>.
  6. health.json history (backtest_games, seasons, settled_picks, settled_moves) and clv (samples, avg), and the
     results.json / model.json records: a run without the local backtest reports or tracking history (the GitHub Actions
     backup runner: reports/ is not committed) must not replace a non-empty stat with 0 or empty. The <ref> value is
     carried over. Dec 8 2026: backtest_games 10,644 -> 0 from the 10:19 AM PT backup.
  7. health.json sources: a source marked degraded only because its latest fetch failed while a recent saved copy was
     used is shown as ok with a plain-language note (the site's yellow "Data issue" nav link fires on any degraded/down
     source), and raw Python exception text in a note is replaced with plain words.
Used by the GitHub Actions backup (actions_commit.sh) and by the box (box_push.sh, before validation and commit).
Prints what it restored. Never runs git writes other than reading <ref>.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import subprocess
import re
import sys
from pathlib import Path
from zoneinfo import ZoneInfo


def _atomic_write(path, text):
    """Write via a temp file and rename, so a crash or a concurrent reader never sees a half-written feed."""
    import os as _os
    tmp = Path(str(path) + ".tmp")
    tmp.write_text(text)
    _os.replace(tmp, path)

PT = ZoneInfo("America/Los_Angeles")
DAY_LISTS = {"games": ["games"], "football_week": ["games"]}

FEEDS = ["games", "football_week", "lookahead", "odds_check", "injuries", "player_props", "model", "ufc", "moves", "public",
         "results", "health", "picks", "pregame"]
SPORT_LISTS = {"games": ["games"], "football_week": ["games"], "lookahead": ["games", "ufc"], "public": ["games"], "model": ["flags"],
               "moves": ["moves", "opening_value"]}


LIST_CAPS = {("moves", "moves"): 40, ("moves", "opening_value"): 20}   # same as betting_model.feed.CAPS


def ts(doc) -> dt.datetime | None:
    try:
        return dt.datetime.fromisoformat(str(doc.get("updated_at")).replace("Z", "+00:00"))
    except Exception:
        return None


def _flag_key(sport, game) -> tuple[str, str]:
    return str(sport or "").upper(), re.sub(r"\s+", " ", str(game or "").replace(" @ ", " at ")).strip().lower()


def _board_keys(repo: Path):
    keys = set()
    found = False
    for name in ("games.json", "football_week.json"):
        p = Path(repo) / name
        try:
            doc = json.loads(p.read_text())
        except Exception:
            continue
        found = True
        keys |= {_flag_key(g.get("sport"), g.get("game")) for g in doc.get("games") or [] if isinstance(g, dict)}
    return keys if found else None


def upcoming(row: dict, now: dt.datetime) -> bool:
    t = row.get("tip_time")
    if not t:
        return True
    try:
        return dt.datetime.fromisoformat(str(t).replace("Z", "+00:00")) > now
    except Exception:
        pass
    m = re.match(r"\w{3} (\w{3}) (\d{1,2}), (\d{1,2}:\d{2} [AP]M) PT", str(t))   # moves/opening_value text: "Mon Dec 14, 5:15 PM PT"
    if m:
        try:
            for yr in (now.astimezone(PT).year, now.astimezone(PT).year + 1):
                cand = dt.datetime.strptime(f"{yr} {m.group(1)} {m.group(2)} {m.group(3)}", "%Y %b %d %I:%M %p").replace(tzinfo=PT)
                if abs((cand - now).days) < 200:
                    return cand > now
        except Exception:
            pass
    return True


def ref_doc(repo: Path, ref: str, name: str):
    r = subprocess.run(["git", "-C", str(repo), "show", f"{ref}:{name}"], capture_output=True, text=True)
    if r.returncode != 0:
        return None, None
    try:
        return json.loads(r.stdout), r.stdout
    except Exception:
        return None, None


def pt_day(row: dict) -> str:
    """Pacific calendar date of a row's ISO tip_time, or '' when missing / not ISO."""
    t = str(row.get("tip_time") or "")
    try:
        d = dt.datetime.fromisoformat(t.replace("Z", "+00:00"))
    except ValueError:
        return ""
    if d.tzinfo is None:
        d = d.replace(tzinfo=PT)
    return d.astimezone(PT).date().isoformat()


def row_key(row: dict) -> tuple:
    game = re.sub(r"\s+", " ", str(row.get("game", "")).replace(" @ ", " at ")).strip().lower()
    return str(row.get("sport", "")).upper(), game, pt_day(row)


def _rescheduled(old: dict, rows: list[dict]) -> bool:
    """The newer board already lists this matchup on a nearby date (the game was moved)."""
    try:
        day = dt.date.fromisoformat(pt_day(old))
    except ValueError:
        return False
    key = row_key(old)[:2]
    for r in rows:
        if row_key(r)[:2] == key and pt_day(r) and pt_day(r) != pt_day(old):
            if abs((dt.date.fromisoformat(pt_day(r)) - day).days) <= 2:
                return True
    return False


def restore_missing_days(name: str, key: str, new: dict, old: dict, ref: str, now: dt.datetime) -> bool:
    """Rule 4: put back upcoming <ref> games of any (sport, Pacific date) the working copy has fewer of."""
    rows_new = [r for r in (new.get(key) or []) if isinstance(r, dict)]
    rows_old = [r for r in (old.get(key) or []) if isinstance(r, dict)]
    have = {row_key(r) for r in rows_new}
    count_new: dict = {}
    for r in rows_new:
        if upcoming(r, now):
            sd = (str(r.get("sport", "")).upper(), pt_day(r))
            count_new[sd] = count_new.get(sd, 0) + 1
    groups_old: dict = {}
    for r in rows_old:
        if upcoming(r, now) and pt_day(r):
            groups_old.setdefault((str(r.get("sport", "")).upper(), pt_day(r)), []).append(r)
    add, lost = [], []
    for sd, rows in sorted(groups_old.items()):
        if len(rows) > count_new.get(sd, 0):
            missing = [r for r in rows if row_key(r) not in have and not _rescheduled(r, rows_new)]
            if missing:
                add += missing
                lost.append(f"{sd[0]} {sd[1]}: {count_new.get(sd, 0)} -> {count_new.get(sd, 0) + len(missing)}")
    if not add:
        return False
    merged = rows_new + add
    merged.sort(key=lambda r: _tip_sort(r))
    new[key] = merged
    print(f"guard: {name}.json {key} lost upcoming games by sport and date ({'; '.join(lost)}); "
          f"restored {len(add)} from {ref}")
    return True


def _tip_sort(row: dict):
    try:
        d = dt.datetime.fromisoformat(str(row.get("tip_time") or "").replace("Z", "+00:00"))
        if d.tzinfo is None:
            d = d.replace(tzinfo=PT)
        return (0, d.timestamp())
    except ValueError:
        return (1, 0.0)


def _empty(v) -> bool:
    if v is None:
        return True
    if isinstance(v, bool):
        return False
    if isinstance(v, (int, float)):
        return v == 0
    if isinstance(v, str):
        return v.strip() in ("", "0", "0.0", "+0.00", "-0.00")
    if isinstance(v, (list, dict)):
        return len(v) == 0
    return False


def _num(v) -> float | None:
    try:
        return float(str(v).replace("+", "").replace("%", "").strip())
    except (TypeError, ValueError):
        return None


HEALTH_STATS = [("history", "backtest_games"), ("history", "seasons"), ("history", "settled_picks"),
                ("history", "settled_moves"), ("clv", "samples"), ("clv", "avg")]
RECORD_COUNT_KEYS = ("wins", "losses", "pushes", "plays")


def _record_total(rec) -> float:
    if not isinstance(rec, dict):
        return 0.0
    return sum(_num(rec.get(k)) or 0 for k in RECORD_COUNT_KEYS)


def carry_stats(name: str, new: dict, old: dict, ref: str) -> bool:
    """Rule 6: carry non-empty backtest / track-record stats from <ref> when the working copy has 0 or empty."""
    changed = False
    if name == "health":
        for sect, key in HEALTH_STATS:
            n_s, o_s = new.get(sect), old.get(sect)
            if (sect, key) == ("clv", "avg") and isinstance(o_s, dict) and isinstance(n_s, dict) \
                    and "by bet type" not in str(o_s.get("note") or ""):
                continue   # never restore the old average that mixed points and percentages
            if isinstance(n_s, dict) and isinstance(o_s, dict) and key in o_s and _empty(n_s.get(key)) \
                    and not _empty(o_s.get(key)):
                was = n_s.get(key)
                n_s[key] = o_s[key]
                changed = True
                print(f"guard: health.json {sect}.{key} was {was!r}; carried {o_s[key]!r} from {ref}")
    if name in ("results", "model"):
        for sect in ("record", "last7"):
            n_s, o_s = new.get(sect), old.get(sect)
            if isinstance(o_s, dict) and _record_total(o_s) > 0 and _record_total(n_s) == 0:
                new[sect] = o_s
                changed = True
                print(f"guard: {name}.json {sect} was empty/0; carried the {ref} record")
        if name == "results":
            n_r, o_r = new.get("records"), old.get("records")
            if isinstance(o_r, dict):
                if not isinstance(n_r, dict):
                    if o_r:
                        new["records"] = o_r
                        changed = True
                        print(f"guard: results.json records section missing; carried it from {ref}")
                else:
                    for cat, o_c in o_r.items():
                        if _record_total(o_c) > 0 and _record_total(n_r.get(cat)) == 0:
                            n_r[cat] = o_c
                            changed = True
                            print(f"guard: results.json records.{cat} was empty/0; carried it from {ref}")
            for key in ("recent", "move_playbook"):
                if _empty(new.get(key)) and not _empty(old.get(key)):
                    new[key] = old[key]
                    changed = True
                    print(f"guard: results.json {key} was empty; carried {len(old[key])} rows from {ref}")
    return changed


RAW_ERROR = re.compile(r"(\w*(Error|Exception)\b|Traceback|HTTPSConnectionPool|urllib3|Errno)")


def saved_copy_age_h(last_ok_pt, now: dt.datetime) -> float | None:
    """Hours since a health.json 'last_ok' text like 'Dec 8, 8:05 AM PT' (no year: nearest year to now)."""
    txt = str(last_ok_pt or "").replace(" PT", "").strip()
    now_pt = now.astimezone(PT)
    t = None
    for year in (now_pt.year, now_pt.year - 1, now_pt.year + 1):
        try:
            t = dt.datetime.strptime(f"{year} {txt}", "%Y %b %d, %I:%M %p")
            break
        except ValueError:
            continue
    if t is None:
        return None
    best = None
    for year in (now_pt.year - 1, now_pt.year, now_pt.year + 1):
        try:
            c = t.replace(year=year, tzinfo=PT)
        except ValueError:
            continue
        if best is None or abs((now_pt - c).total_seconds()) < abs((now_pt - best).total_seconds()):
            best = c
    return (now_pt - best).total_seconds() / 3600 if best else None


def fix_source_notes(new: dict, now: dt.datetime) -> bool:
    """Rule 7: plain-language source notes; cached-fallback with a fresh saved copy is ok, not degraded."""
    try:
        from betting_model.health import CACHED_FALLBACK_FRESH_H, _short_source, failure_phrase
    except Exception:  # guard must never fail the commit
        CACHED_FALLBACK_FRESH_H = 24

        def _short_source(n):
            return str(n or "the source").split(" (")[0].strip()

        def failure_phrase(e):
            return "was slow" if "timeout" in str(e).lower() else "did not respond"
    changed = False
    for s in new.get("sources") or []:
        if not isinstance(s, dict):
            continue
        note = str(s.get("note") or "")
        legacy = s.get("status") == "Using saved data"
        if legacy:
            s["status"] = "degraded"
            s["status_label"] = "Using saved data"
            if not note.startswith("Using saved data:"):
                s["note"] = "Using saved data: " + note
            note = s["note"]
            changed = True
        cached_fallback = s.get("status") == "degraded" and "cached copy used" in note
        if not (cached_fallback or RAW_ERROR.search(note)):
            continue
        m = re.search(r"latest fetch failed \((.*)\); cached copy used", note)
        err = m.group(1) if m else note
        short = _short_source(s.get("name", ""))
        age_h = saved_copy_age_h(s.get("last_ok", ""), now)
        if cached_fallback and age_h is not None and -24 <= age_h < CACHED_FALLBACK_FRESH_H:
            s["status"] = "degraded"   # the saved copy is usable, but the source itself failed: do not report ok
            s["status_label"] = "Using saved data"
            s["note"] = f"Using saved data: {short} {failure_phrase(err)}; using the last saved copy"
        elif cached_fallback:
            s["status"] = "down"
            s["note"] = f"{short} {failure_phrase(err)}; the last saved copy is more than a day old"
        elif s.get("status_label") == "Using saved data":
            s["note"] = f"Using saved data: {short} {failure_phrase(err)}; using the last saved copy"
        else:
            s["note"] = f"{short} {failure_phrase(err)}"
        if s["note"] != note or cached_fallback:
            changed = True
            print(f"guard: health.json source '{s.get('name')}' -> {s.get('status')}: {s['note']}")
    return changed



PUBLIC_SPLIT_KEYS = ("spread_tickets_home", "spread_money_home", "ml_tickets_home", "ml_money_home",
                     "total_over_tickets", "total_over_money")


def public_row_blank(row: dict) -> bool:
    """True when a public.json row has none of its six split fields posted."""
    for k in PUBLIC_SPLIT_KEYS:
        v = str(row.get(k) or "").strip().rstrip("%").strip()
        if not v:
            continue
        try:
            if float(v) != 0:
                return False
        except ValueError:
            return False
    return True

BACKUP_SOURCES = ("github-backup", "auto (github-actions)")


def keep_posted_picks(old: dict, new: dict) -> bool:
    """True when the picks.json already on <ref> must not be replaced by the working copy (Dec 15 2026 audit): a backup
    job that started before the box posted a card, or a slow job, must never overwrite the box's card for the same day,
    a backup midnight card must not replace the backup 10 AM card, and an older date never replaces a newer one.
    The box itself (no backup source) is never blocked by a backup card."""
    od, nd = str(old.get("date") or ""), str(new.get("date") or "")
    if od and nd and nd < od:
        return True
    if od and od == nd:
        old_backup = str(old.get("source", "locksai-box")) in BACKUP_SOURCES
        new_backup = str(new.get("source", "locksai-box")) in BACKUP_SOURCES
        if new_backup and not old_backup:
            return True
        if new_backup and old_backup and old.get("card") == "10am" and new.get("card") == "midnight":
            return True
    return False


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("--ref", default="origin/main")
    ap.add_argument("--repo", default=".")
    a = ap.parse_args()
    repo = Path(a.repo)
    # GUARD_NOW: fixed clock for the regression tests (their sample games are dated Dec 2026)
    now = (dt.datetime.fromisoformat(os.environ['GUARD_NOW'].replace('Z', '+00:00')) if os.environ.get('GUARD_NOW')
           else dt.datetime.now(dt.timezone.utc))
    for name in FEEDS:
        p = repo / f"{name}.json"
        old, old_raw = ref_doc(repo, a.ref, f"{name}.json")
        if old is None or not p.exists():
            continue
        try:
            new = json.loads(p.read_text())
        except Exception:
            _atomic_write(p, old_raw)
            print(f"guard: {name}.json unreadable, restored {a.ref} copy")
            continue
        if name == "picks" and keep_posted_picks(old, new):
            _atomic_write(p, old_raw)
            print(f"guard: picks.json on {a.ref} ({old.get('source', 'locksai-box')} card {old.get('card', '')} for {old.get('date')}) "
                  f"outranks this run's ({new.get('source', 'locksai-box')} card {new.get('card', '')} for {new.get('date')}); restored")
            continue
        to, tn = ts(old), ts(new)
        if to and tn and tn < to:
            _atomic_write(p, old_raw)
            print(f"guard: {name}.json is older ({new.get('updated_at')}) than {a.ref} ({old.get('updated_at')}); restored")
            continue
        changed = False
        for key in SPORT_LISTS.get(name, []):
            rows_new = new.get(key) or []
            rows_old = old.get(key) or []
            sports_new = {str(r.get("sport", "")).upper() for r in rows_new if isinstance(r, dict)}
            add = [r for r in rows_old if isinstance(r, dict) and str(r.get("sport", "")).upper() not in sports_new
                   and upcoming(r, now)]
            if name == "model" and key == "flags" and add:
                # Dec 22 2026: model flags carry no tip time, so upcoming() is always True for them. When the prune had
                # removed the last NBA flag (Dallas Mavericks @ Golden State Warriors, started 7:30 PM PT) the sport looked
                # lost and the started game's flag came back, so watchdog kept warning about it. Only restore flags whose
                # game is still on the working board (games.json / football_week.json).
                board = _board_keys(repo)
                if board is not None:
                    add = [r for r in add if str(r.get("sport", "")).upper() == "UFC"
                           or _flag_key(r.get("sport"), r.get("game")) in board]
            if name == "public":
                # public.json leaves out games with no split at all (Dec 8 2026): a sport whose only rows on <ref> are
                # fully blank was not lost, so do not put those blank rows back.
                add = [r for r in add if not public_row_blank(r)]
            cap = LIST_CAPS.get((name, key))
            if add and cap and len(rows_new) >= cap:
                # A newer, full top-ranked list can legitimately drop a sport from its selection.
                add = []
            if add:
                lost = sorted({str(r.get("sport", "")).upper() for r in add})
                new[key] = rows_new + add
                cap = LIST_CAPS.get((name, key))
                if cap and len(new[key]) > cap:   # restored rows must not push a list over validate_feeds' cap (Dec 12-13: opening_value 21 > 20, 18 backup runs failed validation)
                    new[key] = new[key][:cap]
                changed = True
                print(f"guard: {name}.json {key} lost {lost} ({len(add)} upcoming rows); restored them from {a.ref}")
        for key in DAY_LISTS.get(name, []):
            if restore_missing_days(name, key, new, old, a.ref, now):
                changed = True
        if carry_stats(name, new, old, a.ref):
            changed = True
        if name == "health" and fix_source_notes(new, now):
            changed = True
        if name == "model" and "totals_leans" in old and "totals_leans" not in new:
            new["totals_leans"] = old["totals_leans"]
            if "totals_leans_note" in old:
                new["totals_leans_note"] = old["totals_leans_note"]
            changed = True
            print(f"guard: model.json lost its totals_leans section; restored it from {a.ref}")
        if changed:
            _atomic_write(p, json.dumps(new, indent=2, ensure_ascii=False) + "\n")
    # Last check before publishing, including feeds restored from an older copy.
    sys.path.insert(0, str(Path(__file__).resolve().parent.parent))
    from betting_model.feed import fix_moves_public_text
    from betting_model.source_merge import reconcile_published_odds
    fixed = fix_moves_public_text(repo)
    op = repo / "odds_check.json"
    if op.exists():
        raw = op.read_text()
        doc = json.loads(raw)
        n = reconcile_published_odds(doc)
        if n:
            m = re.search(r"\n( +)\"", raw)
            _atomic_write(op, json.dumps(doc, indent=len(m.group(1)) if m else 1, ensure_ascii=False) +
                          ("\n" if raw.endswith("\n") else ""))
            fixed += n
    if fixed:
        print(f"guard: corrected {fixed} move explanations or odds checks")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
