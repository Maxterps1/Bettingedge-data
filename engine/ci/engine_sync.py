#!/usr/bin/env python3
"""Keep the GitHub Actions fallback copy of locksAI (<data repo>/engine/) in step with the box. Runs on the box only.

  python ci/engine_sync.py export [--repo DATA_REPO]   box -> repo: code, tracking state, picks log (files only, no git)
  python ci/engine_sync.py adopt  [--repo DATA_REPO]   repo -> box: if GitHub Actions wrote newer tracking state while the
                                                       box was out, back up the box copy and take the Actions copy
  python ci/engine_sync.py status [--repo DATA_REPO]

engine/state_stamp.json says who wrote the tracking state last ({"source": "locksai-box"|"github-actions", "at": ...}).
Run `adopt` right after `git pull --rebase` at the START of every box routine, and `export` just before the commit.
"""
from __future__ import annotations

import argparse
import datetime as dt
import json
import os
import shutil
import sys
import sqlite3
from pathlib import Path

BOX = Path(__file__).resolve().parent.parent              # /workspace/betting-model
BOX_PICKS = Path(os.environ.get("BE_PICKS_LOG", "/workspace/betting-picks-log"))
DEFAULT_REPO = os.environ.get("BE_DATA_REPO", "/workspace/bettingedge-data-repo")
STAMP = "state_stamp.json"
LOCAL_STAMP = BOX / "history" / "engine_sync.json"

CODE_GLOBS = ["*.py", "betting_model/*.py", "ci/*.py", "ci/*.sh", "ci/*.txt", "ci/*.md", "tests/*.py", "requirements.txt", "README.md",
              "CHANGELOG.md", "SOURCES.md", "PICKS_FORMAT.md", "calibration.json", "calibration_ufc.json",
              "calibration_nba_stats.json", "inputs/*.csv", "history/move_samples_backfill.jsonl"]
# written by the scheduled jobs; these move in both directions (adopt / export)
STATE = ["history/tracking.sqlite", "bets/bets.sqlite", "bets/ufc_paper.json", "alerts/bet_alerts_log.json",
         "alerts/bet_alerts_state.json", "alerts/totals_leans_log.json", "alerts/sent_state.json", "alerts/push_log.json", "alerts/source_health_state.json",
         "history/source_status.json",
         "history/last_coverage.json", "history/playbook.json",
         # weekly retune decision log (rollback guard reads it) and last-run status: kept across box resets
         "history/retune_log.jsonl", "history/weekly_retune_status.json", "history/weekly_retune_summary.txt",
         # self-learning rules (pick_gates 'learned' gate) and their decision log (rollback reads it)
         "history/learned_rules.json", "history/learn_log.jsonl", "history/trials_state.json", "history/market_rules.json",
         # 2026-12-15 model upgrade trials: shadow-control logs, logged sharp lines, book report, player values
         # injury / weather trial shadow control (trial_guard.py, Dec 14 2026)
         "history/trial_shadow.csv", "history/trial_log.jsonl",
         "history/trial_model_log.sqlite", "history/nba_context_shadow.sqlite", "history/pick_signals.sqlite", "history/sharp_lines.sqlite",
         "history/book_intel.json", "history/player_value.json", "history/calibration_fit.json", "history/calibration_block.json",
         "history/pinnacle_anchor.json", "history/weak_markets.json",
         # 2026-12-22: Pinnacle closes / US book moves from saved Odds API rows + CLV vs Pinnacle close
         "history/odds_api_tracking.json",
         # 2026-12-29: shared Odds API credit ledger, near-close free Pinnacle rows, boost rows
         "history/odds_api_ledger.json",
         # 2026-12-29: append-only graded-results ledger and durable integrity alerts (unioned, never overwritten)
         "history/results_ledger.json", "history/integrity_alerts.json",
         # player-prop Under log (props_under.py) and the per-sport totals Under backtest rules (totals_under_backtest.py)
         "alerts/props_under_log.json", "history/totals_lean_rules.json",
         "alerts/totals_spotlight_log.json", "history/spotlight_rules.json", "history/spotlight_trial_state.json",
         # model parameters: only the weekly retune (box or backup) changes them; the box adopts a backup retune
         "calibration.json", "CHANGELOG.md", "history/move_samples_backfill.jsonl"]
GITIGNORE = """# rebuilt on every run; never committed (the Actions cache keeps them between runs)
data_cache/
reports/
history/lines.sqlite
history/versions/
history/sandbox/
alerts/latest.md
alerts/new_alerts.json
alerts/new_bet_alerts.json
__pycache__/
.pytest_cache/
*.tmp
*.bak
ci/.last_message
"""


JSONL_UNION = {"history/retune_log.jsonl", "history/learn_log.jsonl"}


def _union_jsonl(ours: str, theirs: str) -> str:
    seen, lines = set(), []
    for text in (ours, theirs):
        for l in text.splitlines():
            if l.strip() and l not in seen:
                seen.add(l)
                lines.append(l)

    def key(l: str):
        try:
            e = json.loads(l)
            return str(e.get("asof") or e.get("ts") or "")
        except Exception:
            return ""
    lines.sort(key=key)   # stable: same-date lines keep their original order
    return "".join(l + "\n" for l in lines)


def now_iso() -> str:
    return dt.datetime.now(dt.timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


def _same(a: Path, b: Path) -> bool:
    return b.exists() and a.stat().st_size == b.stat().st_size and a.read_bytes() == b.read_bytes()


def _copy(src: Path, dst: Path) -> bool:
    """Copy if different; sqlite files through the backup API (safe while another process has them open)."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    tmp = dst.with_name(dst.name + ".sync.tmp")
    if src.suffix == ".sqlite":
        s, d = sqlite3.connect(src), sqlite3.connect(tmp)
        with d:
            s.backup(d)
        s.close(), d.close()
    else:
        shutil.copyfile(src, tmp)
    if _same(tmp, dst):
        tmp.unlink()
        return False
    os.replace(tmp, dst)
    return True


def _picks_files(d: Path) -> list[Path]:
    out = []
    for p in sorted(d.glob("*.json")) if d.exists() else []:
        try:
            if isinstance(json.loads(p.read_text()), dict):
                out.append(p)
        except Exception:
            pass
    return out


JSON_UNION = {"alerts/bet_alerts_log.json", "alerts/bet_alerts_state.json", "alerts/sent_state.json", "alerts/push_log.json"}


def _merge_tracking(box_copy: Path, target: Path) -> int:
    """Add rows that only the box copy has (by key) to the adopted tracking DB; keeps box-only plays."""
    if not box_copy.exists():
        return 0
    con = sqlite3.connect(target)
    con.execute("ATTACH DATABASE ? AS box", (str(box_copy),))
    # explicit shared columns: the two copies may differ by a newer column (e.g. "origin")
    mine = [r[1] for r in con.execute("PRAGMA main.table_info(tracked)")]
    theirs = {r[1] for r in con.execute("PRAGMA box.table_info(tracked)")}
    cols = ",".join(c for c in mine if c in theirs)
    if not cols:
        con.close()
        return 0
    n = con.execute(f"INSERT OR IGNORE INTO tracked ({cols}) SELECT {cols} FROM box.tracked").rowcount
    con.commit()
    con.execute("DETACH DATABASE box")
    con.close()
    return n


LEDGER_STATE = {"history/results_ledger.json": "plays", "history/integrity_alerts.json": None}


def _merge_ledger_state(rel: str, a: Path, b: Path, dest: Path) -> None:
    """Union append-only ledger / durable alert files so neither the box nor a backup copy loses entries."""
    def load(p):
        try:
            return json.loads(p.read_text()) if p.exists() else None
        except Exception:
            return None
    da, db = load(a), load(b)
    if rel.endswith("results_ledger.json"):
        pa = (da or {}).get("plays") if isinstance(da, dict) else None
        pb = (db or {}).get("plays") if isinstance(db, dict) else None
        pa = pa if isinstance(pa, dict) else {}
        pb = pb if isinstance(pb, dict) else {}
        merged = dict(pa)
        for k, v in pb.items():
            if k not in merged:
                merged[k] = v
            elif isinstance(merged[k], dict) and isinstance(v, dict) and merged[k].get("trial_keep") is None and v.get("trial_keep") is not None:
                merged[k] = v
        base = da if isinstance(da, dict) else (db if isinstance(db, dict) else {})
        doc = dict(base, plays=dict(sorted(merged.items())), count=len(merged))
    else:
        la = da if isinstance(da, list) else []
        lb = db if isinstance(db, list) else []
        by = {}
        for item in la + lb:
            if not isinstance(item, dict):
                continue
            m = str(item.get("message"))
            prev = by.get(m)
            if prev is None or str(item.get("last_seen", "")) >= str(prev.get("last_seen", "")):
                if prev is not None:
                    item = dict(item, first_seen=min(str(prev.get("first_seen", "")), str(item.get("first_seen", ""))))
                by[m] = item
        doc = list(by.values())
    dest.parent.mkdir(parents=True, exist_ok=True)
    tmp = dest.with_name(dest.name + ".sync.tmp")
    tmp.write_text(json.dumps(doc, indent=1) + "\n")
    os.replace(tmp, dest)


def read_stamp(repo: Path) -> dict:
    try:
        return json.loads((repo / "engine" / STAMP).read_text())
    except Exception:
        return {}


def _union_sharp(box_db: Path, repo_db: Path) -> bool:
    """Make repo_db = union of repo_db and box_db (rows keyed by primary key). Returns True if repo_db changed."""
    import hashlib
    before = hashlib.sha1(repo_db.read_bytes()).hexdigest()
    tmp = repo_db.with_name(repo_db.name + ".union.tmp")
    src, d = sqlite3.connect(box_db), sqlite3.connect(tmp)
    try:
        sqlite3.connect(repo_db).backup(d)
        d.close()
        s2 = sqlite3.connect(tmp)
        s2.execute("ATTACH DATABASE ? AS b", (str(box_db),))
        for (t,) in s2.execute("SELECT name FROM b.sqlite_master WHERE type='table'").fetchall():
            try:
                ddl = s2.execute("SELECT sql FROM b.sqlite_master WHERE type='table' AND name=?", (t,)).fetchone()
                if ddl and ddl[0]:
                    s2.execute(ddl[0].replace("CREATE TABLE ", "CREATE TABLE IF NOT EXISTS ", 1))
                s2.execute(f"INSERT OR IGNORE INTO main.{t} SELECT * FROM b.{t}")
            except sqlite3.Error:
                pass
        s2.commit()
        s2.close()
    finally:
        src.close()
    if hashlib.sha1(tmp.read_bytes()).hexdigest() == before:
        tmp.unlink()
        return False
    os.replace(tmp, repo_db)
    return True


def _union_ledger_file(box_p: Path, repo_p: Path) -> bool:
    try:
        sys.path.insert(0, str(BOX / "ci"))
        import merge_odds_ledger as mol
        repo = json.loads(repo_p.read_text())
        box = json.loads(box_p.read_text()) if box_p.exists() else {}
        merged = mol.merge(repo, box)
        text = json.dumps(merged, indent=1, sort_keys=True) + "\n"
        if repo_p.read_text() == text:
            return False
        repo_p.write_text(text)
        return True
    except Exception as e:
        print(f"engine export: ledger union failed ({type(e).__name__}); keeping repo ledger")
        return False


def export(repo: Path) -> list[str]:
    eng = repo / "engine"
    changed = []
    for g in CODE_GLOBS:
        for src in sorted(BOX.glob(g)):
            if src.is_file() and "__pycache__" not in src.parts and _copy(src, eng / src.relative_to(BOX)):
                changed.append(str(src.relative_to(BOX)))
    for rel in STATE:
        if rel in LEDGER_STATE and ((BOX / rel).exists() or (eng / rel).exists()):
            before = (eng / rel).read_text() if (eng / rel).exists() else None
            _merge_ledger_state(rel, eng / rel, BOX / rel, eng / rel)
            if (eng / rel).read_text() != before:
                changed.append(rel)
            continue
        if rel == "history/sharp_lines.sqlite" and (BOX / rel).exists() and (eng / rel).exists():
            # 2026-12-29 audit: union instead of overwrite, so snapshots the pregame job committed (near-close free
            # Pinnacle rows, Dec 30-31 Odds API boost rows) are never dropped by a box copy that has not adopted them.
            if _union_sharp(BOX / rel, eng / rel):
                changed.append(rel)
            continue
        if rel == "history/odds_api_ledger.json" and (eng / rel).exists():
            # 2026-12-29 audit: the boost ledger is written by GitHub Actions; keep the union of both copies.
            if _union_ledger_file(BOX / rel, eng / rel):
                changed.append(rel)
            continue
        if (BOX / rel).exists() and _copy(BOX / rel, eng / rel):
            changed.append(rel)
    for p in _picks_files(BOX_PICKS):
        if p.name.endswith("_locksai_parlay.json"):
            try:
                doc = json.loads(p.read_text())
                note = doc.get("note")
                if isinstance(note, str):
                    if str(BOX) not in sys.path:
                        sys.path.insert(0, str(BOX))
                    from betting_model.display_copy import plain_parlay_note
                    cleaned = plain_parlay_note(note)
                    if cleaned != note:
                        doc["note"] = cleaned
                        tmp = p.with_suffix(".json.tmp")
                        tmp.write_text(json.dumps(doc, indent=2) + "\n")
                        os.replace(tmp, p)
            except (OSError, ValueError):
                pass
        if _copy(p, eng / "picks-log" / p.name):
            changed.append(f"picks-log/{p.name}")
    try:
        import sys as _sys
        if str(BOX) not in _sys.path:
            _sys.path.insert(0, str(BOX))
        from betting_model import kenpom
        if kenpom.export_shared(repo):
            changed.append(str(kenpom.SHARED_REL))
    except Exception as e:
        print(f"engine export: KenPom sharing failed ({type(e).__name__}); continuing")
    gi = eng / ".gitignore"
    if not gi.exists() or gi.read_text() != GITIGNORE:
        gi.write_text(GITIGNORE)
        changed.append(".gitignore")
    if changed or read_stamp(repo).get("source") != "locksai-box":
        stamp = {"source": "locksai-box", "at": now_iso(), "note": "who last wrote engine/ tracking state"}
        (eng / STAMP).write_text(json.dumps(stamp, indent=1) + "\n")
        LOCAL_STAMP.parent.mkdir(parents=True, exist_ok=True)
        LOCAL_STAMP.write_text(json.dumps({"last_export": stamp["at"]}) + "\n")
        changed.append(STAMP)
    return changed


def adopt(repo: Path, force: bool = False) -> list[str]:
    taken_kp = []
    try:
        import sys as _sys
        if str(BOX) not in _sys.path:
            _sys.path.insert(0, str(BOX))
        from betting_model import kenpom
        if kenpom.import_shared(repo=repo):
            taken_kp.append("KenPom ratings (newer saved backup copy)")
    except Exception as e:
        print(f"engine adopt: KenPom sharing failed ({type(e).__name__}); continuing")
    return taken_kp + _adopt(repo, force)


def _adopt(repo: Path, force: bool = False) -> list[str]:
    st = read_stamp(repo)
    if st.get("source") != "github-actions" and not force:
        return []
    try:
        loc = json.loads(LOCAL_STAMP.read_text())
    except Exception:
        loc = {}
    last = str(loc.get("last_export", ""))
    seen = max(last, str(loc.get("adopted_actions_state_at") or ""))
    if str(st.get("at", "")) <= seen and not force:
        return []
    eng = repo / "engine"
    bak = BOX / "history" / "versions" / f"pre_adopt_{dt.datetime.now(dt.timezone.utc):%Y%m%dT%H%M%SZ}"
    taken = []
    missed = {"bet_alerts": [], "move_alert_keys": []}
    for rel in STATE:
        src = eng / rel
        if not src.exists():
            continue
        mine = BOX / rel
        if mine.exists():
            (bak / rel).parent.mkdir(parents=True, exist_ok=True)
            shutil.copy2(mine, bak / rel)
        if rel in LEDGER_STATE:
            _merge_ledger_state(rel, mine, src, mine)
            taken.append(f"{rel} (union)")
            continue
        if rel in JSON_UNION and mine.exists():
            # alert logs and dedupe state: union, so nothing either side raised is lost or raised twice
            try:
                theirs, ours = json.loads(src.read_text()), json.loads(mine.read_text())
                new_keys = [k for k in theirs if k not in ours]
                if rel.endswith("bet_alerts_log.json"):
                    missed["bet_alerts"] += [dict(theirs[k], id=k) for k in new_keys if isinstance(theirs[k], dict)]
                elif rel.endswith("sent_state.json"):
                    missed["move_alert_keys"] += new_keys
                merged = {**ours, **theirs}
                tmp = mine.with_name(mine.name + ".sync.tmp")
                tmp.write_text(json.dumps(merged, indent=2) + "\n")
                os.replace(tmp, mine)
                taken.append(f"{rel} (+{len(new_keys)} new)")
                continue
            except Exception as e:
                print(f"adopt: union of {rel} failed ({e!r}); taking the Actions copy")
        if rel in JSONL_UNION and mine.exists():
            # append-only logs (weekly retune decisions): keep every line either side has, in time order
            merged = _union_jsonl(mine.read_text(), src.read_text())
            if merged != mine.read_text():
                tmp = mine.with_name(mine.name + ".sync.tmp")
                tmp.write_text(merged)
                os.replace(tmp, mine)
                taken.append(f"{rel} (union)")
            continue
        if rel == "history/tracking.sqlite" and mine.exists():
            keep = bak / "history" / "tracking.sqlite"      # box copy, backed up above
            if _copy(src, mine):
                taken.append(rel)
            _merge_tracking(keep, mine)
            continue
        if _copy(src, mine):
            taken.append(rel)
    if missed["bet_alerts"] or missed["move_alert_keys"]:
        missed["adopted_at"] = now_iso()
        (BOX / "alerts" / "adopted_while_away.json").write_text(json.dumps(missed, indent=2) + "\n")
        taken.append(f"alerts/adopted_while_away.json ({len(missed['bet_alerts'])} bet alerts, {len(missed['move_alert_keys'])} move alerts the owner has NOT been messaged about)")
    BOX_PICKS.mkdir(parents=True, exist_ok=True)
    for p in _picks_files(eng / "picks-log"):
        dst = BOX_PICKS / p.name
        # never overwrite a card the box wrote; backup cards (<date>.auto.json) belong to the backup, so take its latest
        if not dst.exists() or (p.name.endswith(".auto.json") and p.read_bytes() != dst.read_bytes()):
            shutil.copyfile(p, dst)
            taken.append(f"picks-log/{p.name}")
    LOCAL_STAMP.write_text(json.dumps({"last_export": last, "adopted_actions_state_at": st.get("at"),
                                       "backup": str(bak)}) + "\n")
    return taken


def main() -> int:
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=["export", "adopt", "status"])
    ap.add_argument("--repo", default=DEFAULT_REPO)
    ap.add_argument("--force", action="store_true")
    a = ap.parse_args()
    repo = Path(a.repo)
    if a.cmd == "export":
        ch = export(repo)
        print(f"engine export: {len(ch)} changed" + (": " + ", ".join(ch[:20]) if ch else ""))
    elif a.cmd == "adopt":
        t = adopt(repo, a.force)
        print("adopted GitHub Actions state: " + ", ".join(t) if t else "adopt: nothing to take (box state is current)")
    else:
        print(json.dumps({"repo_stamp": read_stamp(repo), "box": json.loads(LOCAL_STAMP.read_text()) if LOCAL_STAMP.exists() else {}}))
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
